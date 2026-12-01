"""MLLM-as-an-Annotator training (Sec. 3 of the paper). In every optimizer step, each student rank handles its scheduled
visits (data/schedule.jsonl: a video, the question kind and type, a seed):
  1. Annotation: the MLLM annotator (annotator_worker.py) samples candidate annotations Q / C / A / P / R until a block
     of M = annotator.group_size consecutive samples has at least annotator.min_parsed valid ones (the group).
  2. Teacher-Answer gate (Sec. 3.1): the self-teacher reads the student's clip, P and the question and answers
     N = gate.samples times; a candidate is retained only if all N answers are its pseudo-answer A.
  3. Student update (Sec. 3.2): the student answers each retained question G = student.rollouts times. When its answers
     disagree, each rollout is trained with the direction from the pseudo-answer and the per-token magnitude from the
     self-teacher reading P + R (L_dist); looping answers get the unlikelihood loss on their repeated n-grams (L_rep).
  4. Annotator update (Sec. 3.3): the learnability reward 4 r (1 - r), with r the share of the rollouts that match the
     pseudo-answer, advantages within each group, and one GRPO step on the annotator workers.

  torchrun --nproc_per_node 4 -m mllm_annotator.train --config configs/qwen3vl_4b.yaml --run-dir runs/qwen3vl_4b
(scripts/train.sh also starts the annotator workers.)
"""
import argparse
import datetime
import json
import os
import random
import shutil
import time

import torch
import torch.distributed as dist

from . import config, losses, models, prompts
from .annotation import parse_annotation
from .annotator_client import AnnotatorClient
from .answers import LETTERS, extract_answer
from .generation import PromptEncoder, completion_logits, generate, generate_in_chunks, select_row, token_logps
from .self_teacher import LocalSelfTeacher, RemoteSelfTeacher
from .video import uniform_indices


def load_schedule(cfg, world):
    """Per step and student rank: the visits (video, question kind, question type, seed)."""
    videos = {v["video_id"]: v for v in map(json.loads, open(config.path(cfg["data"]["videos"])))}
    schedule = [json.loads(line) for line in open(config.path(cfg["data"]["schedule"]))]
    assert len(schedule) == cfg["train"]["steps"], \
        f"train.steps {cfg['train']['steps']} != {len(schedule)} scheduled steps"
    assert all(len(s["ranks"]) == world for s in schedule), f"the schedule is not for {world} student ranks"
    return [[[(videos[v["video_id"]], v["kind"], v.get("qtype"), v["vseed"]) for v in visits] for visits in s["ranks"]]
            for s in schedule]


def loops(stats):
    """An answer that hit the token limit or repeats itself; it gets the unlikelihood loss instead of L_dist."""
    return bool(stats) and bool(stats["hit_limit"] or stats["looping"])


def set_directions_and_reward(c):
    """Eq. (3) and (7) for one valid candidate: the match rate r of its rollouts; the direction of each rollout, +1 if
    it matches the pseudo-answer and -1 if not (0 for all if the rollouts agree or the gate rejected the candidate); and
    the learnability reward 4 r (1 - r) (0 if rejected)."""
    r = [float(s["correct"]) for s in c["rollouts_stats"]]
    match_rate = sum(r) / len(r)
    c["match_rate"] = match_rate
    c["directions"] = [0 if not c["gate"] or max(r) == min(r) else (1 if x > match_rate else -1) for x in r]
    c["reward"] = c["gate"] * (4 * match_rate * (1 - match_rate))


def annotator_advantages(rewards, group, grpo_cfg):
    """Eq. (8): the rewards of the candidates retained by the gate, normalized over them (0 if fewer than two or all
    equal); grpo.adv_rejected for a candidate the gate rejected, grpo.adv_invalid for an invalid annotation. None when
    the group has nothing to learn."""
    r = torch.tensor(rewards)
    retained = [i for i, c in enumerate(group) if c["ok"] and c["gate"]]
    adv = [0.0 if c["ok"] and c["gate"] else grpo_cfg["adv_rejected"] if c["ok"] else grpo_cfg["adv_invalid"]
           for c in group]
    v = r[retained]
    if len(retained) >= 2 and v.std(unbiased=False) >= 1e-8:
        for i, x in zip(retained, ((v - v.mean()) / (v.std(unbiased=False) + grpo_cfg["adv_eps"])).tolist()):
            adv[i] = x
    return adv if any(x != 0 for x in adv) else None


def candidate_record(c):
    """A candidate annotation in candidates.rank*.jsonl."""
    out = {"ok": c["ok"], "text": c["text"], "reward": round(c["reward"], 6), "adv": c.get("adv"), "kl": c.get("kl")}
    if not c["ok"]:
        return dict(out, reason=c["reason"])
    return dict(out, question=c["question"], choices=c.get("choices"), answer=c["answer"],
                pseudo_answer=c["pseudo_answer"], order=c["order"], p_desc=c["p_desc"], p_reason=c["p_reason"],
                gate_preds=c["gate_preds"], gate=c["gate"], match_rate=c["match_rate"], directions=c["directions"],
                rollout_text=c["rollout_text"], rollouts_stats=c["rollouts_stats"], greedy_stats=c["greedy_stats"])


class Trainer:
    """One student rank: the student, the self-teacher, and the connection to the rank's annotator worker."""

    def __init__(self, cfg, run_dir, rank, world, device):
        from transformers import AutoProcessor
        self.cfg, self.run_dir, self.rank, self.world, self.device = cfg, run_dir, rank, world, device
        processor = AutoProcessor.from_pretrained(cfg["model"]["path"], revision=cfg["model"]["revision"])
        processor.tokenizer.padding_side = "left"
        self.tokenizer = processor.tokenizer
        self.eos_ids = set(self.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
        self.pad_id = self.tokenizer.pad_token_id
        self.encoder = PromptEncoder(cfg, processor)
        annotator_model = cfg["annotator_model"]
        self.annotator = AnnotatorClient(annotator_model["port_base"] + rank)
        remote = cfg["self_teacher"].get("remote")
        if remote:
            assert (annotator_model["path"], annotator_model["revision"]) == (cfg["model"]["path"],
                                                                              cfg["model"]["revision"]), \
                "self_teacher.remote: the annotator's base model must be the student's initial model"
        student = models.build_student(cfg, device)
        local_self_teacher = None if remote else models.build_self_teacher(cfg, device, student)
        self.student = models.deepspeed_engine(student, cfg, world)
        self.visual_cache = models.VisualCache(self.student.module.model.visual)
        self.max_rows = cfg["train"]["max_generate_rows"]
        self.self_teacher = RemoteSelfTeacher(self.annotator, device) if remote else LocalSelfTeacher(
            local_self_teacher, self.visual_cache, device, self.eos_ids, self.pad_id, self.max_rows)
        self.padding_input = torch.tensor([[self.pad_id] * 4], device=device)    # for the zero-loss micro-steps

    # ------------------------------------------------------------ 1-2. annotation, Teacher-Answer gate, rollouts
    def visit(self, video, kind, qtype, vseed, key):
        """Annotation, the Teacher-Answer gate and the student's rollouts for one video: (record, group), group None if
        the annotator wrote too few valid annotations."""
        idx = uniform_indices(video["frames"], self.cfg["frames"]["n_student"])
        rec = {"video_id": video["video_id"], "source": video["source"], "kind": kind, "qtype": qtype, "vseed": vseed,
               "student_idx": idx, "key": key, "n_sampled": 0, "n_parse_ok": 0, "parse_reasons": {}}
        group = self.annotate(video, kind, qtype, vseed, key, rec)
        if group is None:
            return rec, None
        valid = self.present(group, kind, vseed)
        frames, meta = self.encoder.decode(video, idx)
        clip_key = (video["video_id"], tuple(idx))                          # the student's clip in the visual cache
        pixel_key = f"{self.rank}/{video['video_id']}/{','.join(map(str, idx))}"   # ... on a remote self-teacher
        self.first_answers(valid, frames, meta, clip_key, vseed)
        self.teacher_answer_gate(valid, frames, meta, clip_key, pixel_key, vseed)
        self.more_rollouts([c for c in valid if c["gate"]], frames, meta, clip_key, vseed)
        return rec, group

    def annotate(self, video, kind, qtype, vseed, key, rec):
        """The annotator samples annotator.oversample candidate annotations per round (at most annotator.max_rounds);
        the group is the first block of M = annotator.group_size consecutive ones with at least annotator.min_parsed
        valid annotations. Counts the samples in rec; returns the group or None."""
        cfg = self.cfg["annotator"]
        idx = uniform_indices(video["frames"], self.cfg["annotator_model"]["frames"])
        frames, meta = self.encoder.decode(video, idx)
        prompt = prompts.annotator_prompt(kind, video["duration"], self.cfg, video["source"], qtype)
        group = None
        for _ in range(cfg["max_rounds"]):
            samples = self.annotator.generate(key, frames, meta, prompt, cfg["oversample"], vseed + rec["n_sampled"],
                                              cfg["sampling"])
            block = []
            for s in samples:
                rec["n_sampled"] += 1
                c, why = parse_annotation(s["text"], kind, cfg["n_choices"], cfg["p_min_chars"])
                if c is None:
                    reason = why.split(":")[0]
                    rec["parse_reasons"][reason] = rec["parse_reasons"].get(reason, 0) + 1
                    c = {"ok": False, "reason": why}
                else:
                    rec["n_parse_ok"] += 1
                    c["ok"] = True
                c.update(ids=s["ids"], text=s["text"])
                block.append(c)
                if len(block) == cfg["group_size"]:
                    if group is None and sum(x["ok"] for x in block) >= cfg["min_parsed"]:
                        group = block
                    block = []
            if group is not None:
                return group
        return None

    def present(self, group, kind, vseed):
        """The valid candidates, each with its options shuffled into a presentation order (multiple choice), the
        pseudo-answer as the student must give it (the letter of the correct option, or the number) and the question
        prompt. Invalid candidates get gate 0 and reward 0."""
        n_choices = self.cfg["annotator"]["n_choices"]
        for c in group:
            if not c["ok"]:
                c["gate"], c["reward"] = 0, 0.0
        valid = [c for c in group if c["ok"]]
        rng = random.Random(vseed)
        for c in valid:
            if kind == "mcq":
                c["order"] = list(range(n_choices))
                rng.shuffle(c["order"])
                c["pseudo_answer"] = LETTERS[c["order"].index(c["answer_index"])]
            else:
                c["order"], c["pseudo_answer"] = None, c["answer_value"]
            c["question_prompt"] = prompts.question_prompt(c, c["order"], self.cfg)
        return valid

    def answer_stats(self, ids, c):
        """A student answer to candidate c: its text, and its token count, whether it hit the token limit or loops, the
        extracted answer and whether that is the pseudo-answer."""
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        pred = extract_answer(c["kind"], text, self.cfg["annotator"]["n_choices"])
        hit_limit = len(ids) >= self.cfg["student"]["sampling"]["max_new_tokens"] and ids[-1] not in self.eos_ids
        return text, {"n_tokens": len(ids), "hit_limit": hit_limit,
                      "looping": losses.repetition_rate(ids) > losses.LOOP_THRESHOLD, "pred": pred,
                      "correct": pred == c["pseudo_answer"]}

    def first_answers(self, valid, frames, meta, clip_key, vseed):
        """The student answers each valid question once sampled (its first rollout) and once greedily (a looping greedy
        answer gets the unlikelihood loss)."""
        sampling = self.cfg["student"]["sampling"]
        enc = self.encoder.batch([c["question_prompt"] for c in valid], [frames] * len(valid), [meta] * len(valid))
        self.visual_cache.clip_keys = [clip_key]
        torch.manual_seed(vseed + 7)
        sampled = generate(self.student.module, enc, self.device, sampling, 1, self.eos_ids, self.pad_id)
        self.visual_cache.clip_keys = [clip_key]
        greedy = generate(self.student.module, enc, self.device, dict(sampling, greedy=True), 1, self.eos_ids,
                          self.pad_id)
        for i, c in enumerate(valid):
            c["student_enc"] = select_row(enc, i)
            text, stats = self.answer_stats(sampled[i], c)
            c["rollouts"], c["rollouts_stats"], c["rollout_text"] = [sampled[i]], [stats], text
            c["greedy"], c["greedy_stats"] = greedy[i], self.answer_stats(greedy[i], c)[1]

    def teacher_answer_gate(self, valid, frames, meta, clip_key, pixel_key, vseed):
        """Sec. 3.1: the self-teacher reads the student's clip, P and the question and answers N = gate.samples times; a
        candidate is retained (gate 1) only if the share of answers that are its pseudo-answer reaches gate.threshold.
        Also encodes the self-teacher's prompt with P + R for the student update."""
        gate = self.cfg["gate"]
        n = len(valid)
        self_teacher_enc = self.encoder.batch(None, [frames] * n, [meta] * n, messages=[
            prompts.self_teacher_messages(c, self.cfg, gate=False) for c in valid])
        gate_enc = self.encoder.batch(None, [frames] * n, [meta] * n, messages=[
            prompts.self_teacher_messages(c, self.cfg, gate=True) for c in valid])
        torch.manual_seed(vseed + 11)
        answers = self.self_teacher.answer(gate_enc, clip_key, pixel_key, gate["samples"], vseed + 11, gate["sampling"])
        for i, c in enumerate(valid):
            c["self_teacher_enc"] = select_row(self_teacher_enc, i)
            mine = answers[i * gate["samples"]:(i + 1) * gate["samples"]]
            c["gate_preds"] = [extract_answer(c["kind"], self.tokenizer.decode(x, skip_special_tokens=True),
                                              self.cfg["annotator"]["n_choices"]) for x in mine]
            c["gate"] = int(sum(p is not None and p == c["pseudo_answer"] for p in c["gate_preds"]) / len(mine)
                            >= gate["threshold"])

    def more_rollouts(self, retained, frames, meta, clip_key, vseed):
        """The student's other G - 1 answers to each retained question (G = student.rollouts)."""
        n = self.cfg["student"]["rollouts"] - 1
        if not retained or n <= 0:
            return
        enc = self.encoder.batch([c["question_prompt"] for c in retained], [frames] * len(retained),
                                 [meta] * len(retained))
        torch.manual_seed(vseed + 17)
        rollouts = generate_in_chunks(self.student.module, self.visual_cache, [clip_key] * (len(retained) * n), enc,
                                      self.device, self.cfg["student"]["sampling"], n, self.eos_ids, self.pad_id,
                                      self.max_rows)
        for j, c in enumerate(retained):
            for ids in rollouts[j * n:(j + 1) * n]:
                c["rollouts"].append(ids)
                c["rollouts_stats"].append(self.answer_stats(ids, c)[1])

    # ------------------------------------------------------------ 3. student update
    def update_student(self, groups):
        """Sec. 3.2. Sets the directions and rewards of all valid candidates, then runs one micro-step per loss term:
        L_dist on each rollout with a direction, the unlikelihood loss on each looping rollout and looping greedy
        answer. ZeRO-2 communicates on every micro-step, so every rank runs the same number of micro-steps (the largest
        over the ranks, padded with zero-loss passes); the last one is the accumulation boundary. Returns the step's
        L_dist per retained candidate."""
        unlikelihood = self.cfg["student"]["unlikelihood"]
        candidates = [c for _, group, _ in groups for c in group if c["ok"]]
        for c in candidates:
            set_directions_and_reward(c)
        terms = lambda c: [k for k, d in enumerate(c["directions"]) if d or loops(c["rollouts_stats"][k])]
        n_retained = torch.tensor(float(sum(c["gate"] for c in candidates)), device=self.device)
        dist.all_reduce(n_retained)
        norm = n_retained.clamp(min=1)
        n_terms = sum(len(terms(c)) + loops(c["greedy_stats"]) for c in candidates)
        max_terms = torch.tensor(float(n_terms), device=self.device)
        dist.all_reduce(max_terms, op=dist.ReduceOp.MAX)
        max_terms, done = max(1, int(max_terms.item())), [0]

        def backward(loss):
            self.student.set_gradient_accumulation_boundary(done[0] + 1 == max_terms)
            self.student.backward(loss * self.world, scale_wrt_gas=False)   # ZeRO-2 averages over ranks; we sum
            done[0] += 1

        distill_sum = 0.0
        self.student.train()
        for rec, group, visual_store in groups:
            self.visual_cache.store = visual_store
            clip_key = (rec["video_id"], tuple(rec["student_idx"]))
            pixel_key = f"{self.rank}/{rec['video_id']}/{','.join(map(str, rec['student_idx']))}"
            for c in group:
                if not c["ok"]:
                    continue
                n_rollouts = len(c["rollouts"])
                for k in terms(c):
                    rollout, direction = c["rollouts"][k], c["directions"][k]
                    self_teacher_logps = self.self_teacher.logps(c["self_teacher_enc"], clip_key, pixel_key, rollout)
                    self.visual_cache.clip_keys = [clip_key]
                    student_logits = completion_logits(self.student, c["student_enc"], rollout, self.device)
                    keep = torch.ones(len(rollout), device=self.device)
                    loss = 0
                    if loops(c["rollouts_stats"][k]):          # repeated n-grams: unlikelihood instead of L_dist
                        repeated = losses.repeated_positions(rollout, unlikelihood["ngram"])
                        mask = torch.tensor(repeated, device=self.device)
                        keep = keep * (~mask).float()
                        rep = losses.unlikelihood_loss(student_logits, rollout, mask).mean()
                        loss = loss + unlikelihood["weight"] * rep / (n_rollouts if c["gate"] else 1)
                    if direction:
                        distill = losses.distillation_loss(token_logps(student_logits, rollout, self.device),
                                                           self_teacher_logps, direction, keep) / n_rollouts
                        distill_sum += distill.item()
                        loss = loss + distill
                    backward(loss / norm)
                    del student_logits, loss
                if loops(c["greedy_stats"]):
                    repeated = losses.repeated_positions(c["greedy"], unlikelihood["ngram"])
                    mask = torch.tensor(repeated, device=self.device)
                    self.visual_cache.clip_keys = [clip_key]
                    greedy_logits = completion_logits(self.student, c["student_enc"], c["greedy"], self.device)
                    rep = losses.unlikelihood_loss(greedy_logits, c["greedy"], mask).mean()
                    backward(unlikelihood["weight"] * rep / norm)
                    del greedy_logits
        assert done[0] == n_terms, (done[0], n_terms)
        while done[0] < max_terms:
            backward(self.student(input_ids=self.padding_input).logits.float().sum() * 0.0)
        total = torch.tensor([distill_sum], device=self.device, dtype=torch.float64)
        dist.all_reduce(total)
        return total.item() / max(1.0, n_retained.item())

    # ------------------------------------------------------------ 4. annotator update
    def update_annotator(self, groups):
        """Sec. 3.3: the advantages of each group (Eq. 8), the GRPO backward of the groups with a learning signal on the
        workers, then one optimizer step there. Returns the workers' {"grad_norm", "lr"}."""
        grpo = self.cfg["grpo"]
        advantages = []
        for rec, group, _ in groups:
            rec["rewards"] = [round(x, 6) for x in torch.tensor([c["reward"] for c in group]).tolist()]
            advantages.append(annotator_advantages(rec["rewards"], group, grpo))
            rec["group_ok"] = advantages[-1] is not None
        n_groups = torch.tensor(float(sum(rec["group_ok"] for rec, _, _ in groups)), device=self.device)
        dist.all_reduce(n_groups)
        for (rec, group, _), adv in zip(groups, advantages):
            if rec["group_ok"]:
                kls = self.annotator.grpo(rec["key"], [c["ids"] for c in group], adv, float(n_groups.item()),
                                          grpo["kl_coef"], grpo["clip_eps"])
                for c, a, kl in zip(group, adv, kls):
                    c["adv"], c["kl"] = a, kl
        return self.annotator.step(self.cfg["train"]["max_grad_norm"]["annotator"])

    # ------------------------------------------------------------ training loop
    def train(self, max_steps=None):
        t = self.cfg["train"]
        schedule = load_schedule(self.cfg, self.world)
        step, ckpt = 0, os.path.join(self.run_dir, "ckpt", "latest.pt")
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.student.load_checkpoint(os.path.join(self.run_dir, "ckpt"), tag=state["ds_tag"])
            step = state["step"]
        annotator_step = self.annotator.current_step()
        assert annotator_step == step, f"annotator worker at step {annotator_step}, student at step {step}"
        steps = min(t["steps"], max_steps) if max_steps else t["steps"]
        if self.rank == 0:
            json.dump({"config": self.cfg, "world": self.world, "resumed_from_step": step,
                       "versions": {m: __import__(m).__version__ for m in ("torch", "transformers", "deepspeed")}},
                      open(os.path.join(self.run_dir, "run_meta.json"), "w"), indent=1)
        candidates_log = open(os.path.join(self.run_dir, f"candidates.rank{self.rank}.jsonl"), "a")
        metrics_log = open(os.path.join(self.run_dir, "metrics.jsonl"), "a") if self.rank == 0 else None

        while step < steps:
            torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.time()
            self.student.eval()
            groups, recs = [], []
            for video, kind, qtype, vseed in schedule[step][self.rank]:
                self.visual_cache.clear()
                rec, group = self.visit(video, kind, qtype, vseed, f"{step}/{self.rank}/{video['video_id']}/{vseed}")
                recs.append(rec)
                if group is not None:
                    groups.append((rec, group, self.visual_cache.store.copy()))
            distill_loss = self.update_student(groups)
            annotator_out = self.update_annotator(groups)
            self.student.step()
            student_grad_norm = float(self.student.get_global_grad_norm() or 0.0)
            step += 1
            self.log(step, recs, groups, candidates_log, metrics_log, time.time() - t0, distill_loss,
                     student_grad_norm, annotator_out)
            if step % t["save_every"] == 0 or step == steps:
                self.annotator.save(step)
                self.save(step, export=step % t["export_every"] == 0 or step == steps)

    def log(self, step, recs, groups, candidates_log, metrics_log, sec, distill_loss, student_grad_norm, annotator_out):
        """Every visit with its candidates to candidates.rank*.jsonl; the step's metrics (rank 0) to metrics.jsonl."""
        mine = []
        for rec in recs:
            group = next((g for r, g, _ in groups if r is rec), None)
            out = dict(rec, step=step, candidates=[candidate_record(c) for c in group or []])
            mine.append(out)
            candidates_log.write(json.dumps(out) + "\n")
        candidates_log.flush()
        gathered = [None] * self.world
        dist.all_gather_object(gathered, {"recs": mine, "mem": torch.cuda.max_memory_allocated(self.device) / 2 ** 30})
        if self.rank != 0:
            return
        recs = [r for g in gathered for r in g["recs"]]
        members = [c for r in recs for c in r["candidates"]]
        valid = [c for c in members if c["ok"]]
        retained = [c for c in valid if c["gate"]]
        rollouts = [s for c in retained for s in c["rollouts_stats"]]
        mean = lambda xs: round(sum(xs) / len(xs), 5) if xs else None
        metrics = {
            "step": step, "sec": round(sec, 1),
            "lr": {"student": self.student.get_lr()[0], "annotator": annotator_out["lr"]},
            "grad_norm": {"student": round(student_grad_norm, 5), "annotator": round(annotator_out["grad_norm"], 5)},
            "peak_alloc_gib": [round(g["mem"], 2) for g in gathered],
            "visits": len(recs), "groups": sum(1 for r in recs if r["candidates"]),
            "groups_scored": sum(1 for r in recs if r.get("group_ok")),
            "annotator_parse_rate": round(sum(r["n_parse_ok"] for r in recs)
                                          / max(1, sum(r["n_sampled"] for r in recs)), 4),
            "parse_reasons": {k: sum(r["parse_reasons"].get(k, 0) for r in recs)
                              for k in sorted({k for r in recs for k in r["parse_reasons"]})},
            "gate_pass_rate": mean([c["gate"] for c in valid]),
            "reward_mean": mean([c["reward"] for c in members]),
            "annotator_kl": mean([c["kl"] for c in members if c["kl"] is not None]),
            "greedy_loop_rate": mean([c["greedy_stats"]["hit_limit"] or c["greedy_stats"]["looping"] for c in valid]),
            "distill": {"loss": round(distill_loss, 6), "retained": len(retained),
                        "with_signal": sum(any(c["directions"]) for c in retained), "rollouts": len(rollouts),
                        "accuracy": mean([s["correct"] for s in rollouts])}}
        metrics_log.write(json.dumps(metrics) + "\n")
        metrics_log.flush()
        print(json.dumps({k: metrics[k] for k in ("step", "sec", "grad_norm", "groups_scored", "annotator_parse_rate",
                                                  "gate_pass_rate", "reward_mean", "distill")}), flush=True)

    def save(self, step, export):
        """Every rank writes its ZeRO-2 partition (tag ds_step_N); rank 0 also the student in Hugging Face format
        (step_N_hf) when export, and latest.pt last, so that a crash during a save resumes from the previous one. Only
        the newest ZeRO-2 tag is kept."""
        d = os.path.join(self.run_dir, "ckpt")
        os.makedirs(d, exist_ok=True)
        self.student.save_checkpoint(d, tag=f"ds_step_{step}", save_latest=False)
        if self.rank == 0:
            if export:
                from transformers import AutoProcessor
                out, tmp = os.path.join(d, f"step_{step}_hf"), os.path.join(d, f"step_{step}_hf.tmp")
                for x in (out, tmp):
                    if os.path.exists(x):
                        shutil.rmtree(x)
                self.student.module.save_pretrained(tmp, safe_serialization=True)
                AutoProcessor.from_pretrained(self.cfg["model"]["path"], revision=self.cfg["model"]["revision"]
                                              ).save_pretrained(tmp)
                os.replace(tmp, out)
            torch.save({"step": step, "ds_tag": f"ds_step_{step}"}, os.path.join(d, "latest.pt.tmp"))
            os.replace(os.path.join(d, "latest.pt.tmp"), os.path.join(d, "latest.pt"))
        dist.barrier()
        if self.rank == 0:
            for x in os.listdir(d):
                if x.startswith("ds_step_") and x != f"ds_step_{step}":
                    shutil.rmtree(os.path.join(d, x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop after this step; the learning-rate schedules still run over train.steps")
    ap.add_argument("--set", nargs="*", action="extend", default=[],
                    help="config overrides, e.g. train.save_every=5 (--set may be repeated)")
    args = ap.parse_args()
    cfg = config.load(config.path(args.config), args.set)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    run_dir = config.path(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    trainer = Trainer(cfg, run_dir, rank, world, device)
    trainer.train(args.max_steps)
    dist.barrier()
    trainer.annotator.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
