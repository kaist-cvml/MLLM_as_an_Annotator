"""The MLLM annotator process (Sec. 3.3): Qwen3-VL with one LoRA, trained with GRPO, in its own environment
(.venv-worker). Each process holds the model on annotator_model.gpus_per_worker GPUs and serves
annotator_model.ranks_per_worker student ranks, student rank r on port annotator_model.port_base + r.

Requests: generate (candidate annotations for one video), grpo (the backward of one group), step (all-reduce over the
workers, gradient clipping, AdamW), save and current_step; with self_teacher.remote also self_teacher_generate and
self_teacher_logps, which run the self-teacher (the base model with the LoRA off) on the student's encoding of a
self-teacher prompt.

  CUDA_VISIBLE_DEVICES=4 .venv-worker/bin/torchrun --nproc_per_node 1 -m mllm_annotator.annotator_worker \\
      --config configs/qwen3vl_4b.yaml --run-dir runs/qwen3vl_4b

Checkpoints: <run-dir>/ckpt/annotator/{step_N.pt, latest.pt, step_N_peft/}; a relaunch resumes from latest.pt.
"""
import argparse
import copy
import os
import time
import traceback
from multiprocessing.connection import Listener, wait

import torch
import torch.distributed as dist

from . import config
from .annotator_client import AUTH


def build_annotator(cfg, device, gpus):
    """The base model in bf16 (device_map auto over `gpus` when the worker spans several) with a fresh LoRA."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model_cfg = cfg["annotator_model"]
    device_map = {"": device.index} if len(gpus) == 1 else "auto"
    max_memory = None if device_map != "auto" else {g: model_cfg.get("max_memory_per_gpu", "44GiB") for g in gpus}
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        model_cfg["path"], revision=model_cfg["revision"], dtype=getattr(torch, model_cfg["dtype"]),
        device_map=device_map, max_memory=max_memory, attn_implementation=model_cfg.get("attn_implementation", "sdpa"))
    base.requires_grad_(False)
    lora = model_cfg["lora"]
    torch.manual_seed(cfg["seed"] + 1)
    annotator = get_peft_model(base, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                                target_modules=lora["targets"], bias="none",
                                                exclude_modules=r".*visual.*"),
                               adapter_name="annotator")
    for n, p in annotator.named_parameters():
        p.requires_grad_("lora_" in n)
    annotator.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = AutoProcessor.from_pretrained(model_cfg["path"], revision=model_cfg["revision"])
    processor.tokenizer.padding_side = "left"
    return annotator, processor


def encode_prompt(processor, cfg, text, frames, meta):
    turn = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    chat = processor.apply_chat_template(turn, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=cfg["annotator_model"].get("enable_thinking", False))
    e = processor(text=[chat], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                  size=cfg["frames"]["processor_size"], return_tensors="pt")
    return {k: e[k] for k in ("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values_videos",
                              "video_grid_thw") if k in e}


def sample_next(logits, sampling):
    """Temperature, top-k (0 = off), top-p, multinomial (as in model.generate)."""
    if sampling["temperature"] != 1.0:
        logits = logits / sampling["temperature"]
    if sampling["top_k"]:
        kth = torch.topk(logits, min(sampling["top_k"], logits.shape[-1]))[0][..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if sampling["top_p"] < 1.0:
        sl, si = torch.sort(logits, descending=False)
        drop = sl.softmax(-1).cumsum(-1) <= 1 - sampling["top_p"]
        drop[..., -1:] = False
        logits = logits.masked_fill(drop.scatter(1, si, drop), float("-inf"))
    return torch.multinomial(logits.softmax(-1), 1)[:, 0]


def generate_samples(model, enc, n, sampling, eos_ids, pad_id, device, chunk):
    """n samples of one prompt: one batch-1 prefill whose cache is copied to the (at most chunk) rows of each decode
    batch. Returns the token lists, up to and including EOS."""
    prefill = model(**{k: v.to(device) for k, v in enc.items()}, use_cache=True, logits_to_keep=1)
    logits_device = prefill.logits.device
    eos = torch.tensor(sorted(eos_ids), device=logits_device)
    samples = []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        kv = prefill.past_key_values if s + m >= n else copy.deepcopy(prefill.past_key_values)
        kv.reorder_cache(torch.zeros(m, dtype=torch.long, device=device))
        logits = prefill.logits[:, -1].float().repeat(m, 1)
        done = torch.zeros(m, dtype=torch.bool, device=logits_device)
        tokens = []
        for i in range(sampling["max_new_tokens"]):
            nxt = sample_next(logits, sampling).masked_fill(done, pad_id)
            tokens.append(nxt)
            done |= torch.isin(nxt, eos)
            if i + 1 == sampling["max_new_tokens"] or done.all():
                break
            logits = model(input_ids=nxt[:, None], past_key_values=kv, use_cache=True).logits[:, -1].float()
        for row in torch.stack(tokens, 1).tolist():
            samples.append(row[:next((j + 1 for j, t in enumerate(row) if t in eos_ids), len(row))])
        del kv
    return samples


def completion_logits(model, enc, completion, device):
    """Logits predicting each completion token (the prompt and the completion in one forward)."""
    c = torch.tensor(completion, device=device)
    ids = torch.cat([enc["input_ids"][0].to(device), c])[None]
    kw = {}
    if "mm_token_type_ids" in enc:
        kw["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0].to(device), torch.zeros_like(c)])[None]
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                pixel_values_videos=enc["pixel_values_videos"].to(device),
                video_grid_thw=enc["video_grid_thw"].to(device), logits_to_keep=len(completion) + 1, **kw)
    return out.logits[0, :-1]


def token_logps(logits, completion):
    lp = torch.log_softmax(logits.float(), -1)
    return lp.gather(-1, torch.tensor(completion, device=lp.device)[:, None])[:, 0]


def check_in_sync(params, what, device):
    """All workers must hold the same LoRA."""
    total = torch.stack([p.detach().double().sum().to(device) for p in params]).sum()[None]
    got = [torch.zeros_like(total) for _ in range(dist.get_world_size())]
    dist.all_gather(got, total)
    vals = [g.item() for g in got]
    assert all(v == vals[0] for v in vals), f"annotator LoRA differs across workers ({what}): {vals}"


def across_workers(tensors, device, op):
    """One NCCL call for tensors that may live on several GPUs of this worker: all_reduce (sum) or broadcast from 0."""
    buf = torch.cat([t.detach().reshape(-1).to(device, torch.float32) for t in tensors])
    if op == "sum":
        dist.all_reduce(buf)
    else:
        dist.broadcast(buf, 0)
    o = 0
    for t in tensors:
        n = t.numel()
        t.copy_(buf[o:o + n].view_as(t).to(t.device, t.dtype))
        o += n


class AnnotatorWorker:
    def __init__(self, cfg, run_dir):
        self.cfg = cfg
        model_cfg, train_cfg = cfg["annotator_model"], cfg["train"]
        dist.init_process_group("nccl")
        self.rank = dist.get_rank()
        local = int(os.environ["LOCAL_RANK"])
        g = model_cfg.get("gpus_per_worker", 1)
        self.gpus = list(range(local * g, local * g + g))
        self.device = torch.device("cuda", self.gpus[0])
        torch.cuda.set_device(self.device)
        r = model_cfg.get("ranks_per_worker", 1)
        self.student_ranks = [self.rank * r + j for j in range(r)]
        self.port_base, self.chunk = model_cfg["port_base"], model_cfg.get("gen_chunk", 12)

        t0 = time.time()
        self.annotator, self.processor = build_annotator(cfg, self.device, self.gpus)
        self.tokenizer = self.processor.tokenizer
        eos = self.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        self.eos_ids = {i for i in eos if i is not None}
        self.pad_id = self.tokenizer.pad_token_id
        self.video_pad = self.tokenizer.convert_tokens_to_ids("<|video_pad|>")
        self.params = [p for n, p in self.annotator.named_parameters() if "lora_" in n]
        self.optim = torch.optim.AdamW(self.params, lr=train_cfg["lr_annotator"],
                                       weight_decay=train_cfg["weight_decay"], betas=(0.9, 0.999), eps=1e-8)
        n_steps = max(1, train_cfg["steps"])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.optim, lambda s: 1 - min(s, n_steps) / n_steps)
        self.ckpt_dir = os.path.join(config.path(run_dir), "ckpt", "annotator")
        self.step = 0
        latest = os.path.join(self.ckpt_dir, "latest.pt")
        if os.path.exists(latest):
            state = torch.load(latest, map_location="cpu", weights_only=False)
            named = {n: p for n, p in self.annotator.named_parameters() if "lora_" in n}
            for n, v in state["lora"].items():
                named[n].data.copy_(v.to(named[n].device))
            self.optim.load_state_dict(state["optim"])
            self.sched.load_state_dict(state["sched"])
            self.step = state["step"]
        with torch.no_grad():
            across_workers([p.data for p in self.params], self.device, "broadcast")
        check_in_sync(self.params, f"start, step {self.step}", self.device)
        self.prompts, self.pixels = {}, {}            # per step: annotator prompt encodings, self-teacher pixel values
        self.say(f"ready in {time.time() - t0:.0f}s on GPUs {self.gpus}, student ranks {self.student_ranks}, step "
                 f"{self.step}, LoRA {sum(p.numel() for p in self.params) / 1e6:.2f}M")

    def say(self, *a):
        print(f"[annotator_worker {self.rank}] " + " ".join(str(x) for x in a), flush=True)

    # ------------------------------------------------------------ requests of one student rank
    def current_step(self, req):
        return {"step": self.step}

    def generate(self, req):
        """req["n"] candidate annotations for one video, sampled with req["seed"]."""
        frames = torch.frombuffer(bytearray(req["frames"]), dtype=torch.uint8).reshape(req["shape"])
        enc = self.prompts[req["key"]] = encode_prompt(self.processor, self.cfg, req["prompt"], frames, req["meta"])
        torch.manual_seed(req["seed"])
        self.annotator.eval()
        with torch.no_grad():
            samples = generate_samples(self.annotator, enc, req["n"], req["sampling"], self.eos_ids, self.pad_id,
                                       self.device, self.chunk)
        return {"outs": [{"ids": s, "text": self.tokenizer.decode(s, skip_special_tokens=True)} for s in samples]}

    def grpo(self, req):
        """The GRPO backward of one group, with the advantages of Eq. (8). Per candidate: the reference is the base
        model (LoRA off), ratio = exp(logp - logp.detach()), loss = (clipped policy term + kl_coef * k3).mean() / M,
        divided by the number of groups with a learning signal over all ranks."""
        enc = self.prompts[req["key"]]
        self.annotator.train()
        kls, M = [], len(req["ids"])
        for ids, adv in zip(req["ids"], req["advantages"]):
            with torch.no_grad(), self.annotator.disable_adapter():
                ref_logps = token_logps(completion_logits(self.annotator, enc, ids, self.device), ids)
            logps = token_logps(completion_logits(self.annotator, enc, ids, self.device), ids)
            ratio = torch.exp(logps - logps.detach())
            clipped = torch.clamp(ratio, 1 - req["clip_eps"], 1 + req["clip_eps"])
            policy = -torch.minimum(ratio * adv, clipped * adv)
            d = ref_logps - logps
            k3 = torch.exp(d) - d - 1
            loss = (policy + req["kl_coef"] * k3).mean() / M
            (loss / max(req["n_groups"], 1.0)).backward()
            kls.append(k3.mean().item())
        return {"kl": kls}

    def self_teacher_input(self, req):
        """The student's encoding of a self-teacher prompt, or None while its pixel values have not been sent."""
        if req.get("pix") is not None:
            self.pixels[req["pix_key"]] = torch.frombuffer(bytearray(req["pix"]), dtype=torch.int16).view(
                torch.bfloat16).reshape(req["pix_shape"])
        if req["pix_key"] not in self.pixels:
            return None
        ids = torch.tensor([req["ids"]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": (ids == self.video_pad).int() * 2,
                "pixel_values_videos": self.pixels[req["pix_key"]], "video_grid_thw": torch.tensor(req["grid"])}

    def self_teacher_generate(self, req):
        enc = self.self_teacher_input(req)
        if enc is None:
            return {"need_pix": True}
        self.annotator.eval()
        with torch.no_grad(), self.annotator.disable_adapter():
            torch.manual_seed(req["seed"])
            return {"outs": generate_samples(self.annotator, enc, req["n"], req["sampling"], self.eos_ids, self.pad_id,
                                             self.device, self.chunk)}

    def self_teacher_logps(self, req):
        enc = self.self_teacher_input(req)
        if enc is None:
            return {"need_pix": True}
        self.annotator.eval()
        with torch.no_grad(), self.annotator.disable_adapter():
            lp = token_logps(completion_logits(self.annotator, enc, req["completion"], self.device), req["completion"])
            return {"logp": lp.cpu().numpy().tobytes()}

    # ------------------------------------------------------------ requests that all workers run together
    def optimizer_step(self, req):
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        across_workers([p.grad for p in self.params], self.device, "sum")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, req["max_grad_norm"]).item()
        self.optim.step()
        self.sched.step()
        self.optim.zero_grad(set_to_none=True)
        self.prompts.clear()
        self.pixels.clear()
        self.step += 1
        return {"grad_norm": grad_norm, "lr": self.sched.get_last_lr()[0]}

    def save(self, req):
        check_in_sync(self.params, f"save, step {req['step']}", self.device)
        assert req["step"] == self.step, f"student step {req['step']} != annotator step {self.step}"
        if self.rank == 0:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            state = {"lora": {n: p.detach().cpu() for n, p in self.annotator.named_parameters() if "lora_" in n},
                     "optim": self.optim.state_dict(), "sched": self.sched.state_dict(), "step": self.step}
            torch.save(state, os.path.join(self.ckpt_dir, f"step_{self.step}.pt"))
            torch.save(state, os.path.join(self.ckpt_dir, "latest.pt.tmp"))
            os.replace(os.path.join(self.ckpt_dir, "latest.pt.tmp"), os.path.join(self.ckpt_dir, "latest.pt"))
            self.annotator.save_pretrained(os.path.join(self.ckpt_dir, f"step_{self.step}_peft"),
                                           selected_adapters=["annotator"])
        dist.barrier()
        return {"saved": self.step}

    # ------------------------------------------------------------ serving
    def handle(self, handler, req):
        try:
            return handler(req)
        except Exception:
            out = {"error": traceback.format_exc()}
            self.say("ERROR in", req["op"], out["error"])
            return out

    def unknown(self, req):
        raise ValueError(f"unknown request {req['op']}")

    def serve(self):
        """Answers the student ranks until all of them have closed. A step or save request runs once all of this
        worker's ranks have sent it (all workers then take part)."""
        listeners = [Listener(("127.0.0.1", self.port_base + r), authkey=AUTH) for r in self.student_ranks]
        conns = [lst.accept() for lst in listeners]
        alive = set(conns)
        single = {"current_step": self.current_step, "generate": self.generate, "grpo": self.grpo,
                  "self_teacher_generate": self.self_teacher_generate, "self_teacher_logps": self.self_teacher_logps}
        together = {"step": self.optimizer_step, "save": self.save}
        pending = {op: {} for op in together}
        while alive:
            for conn in wait(list(alive)):
                try:
                    req = conn.recv()
                except EOFError:
                    alive.discard(conn)
                    continue
                op = req["op"]
                if op == "bye":
                    alive.discard(conn)
                    continue
                if op in together:
                    pending[op][conn] = req
                    if len(pending[op]) < len(conns):
                        continue
                    out = self.handle(together[op], req)
                    for c in pending[op]:
                        c.send(out)
                    pending[op] = {}
                    continue
                conn.send(self.handle(single.get(op, self.unknown), req))
        for c in conns:
            c.close()
        for lst in listeners:
            lst.close()
        dist.barrier()
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--set", nargs="*", action="extend", default=[],
                    help="config overrides, e.g. train.save_every=5 (--set may be repeated)")
    args = ap.parse_args()
    AnnotatorWorker(config.load(config.path(args.config), args.set), args.run_dir).serve()


if __name__ == "__main__":
    main()
