#!/usr/bin/env python3
"""COLAB-TILDA-4B-SELF-DISTILL-PILOT-1 (cap <= 5 G4-h / <= 62 CU).

TILDA (arithmetic-mixture target) vs SDPO (lambda=1) vs GRPO on
Qwen/Qwen3-4B-Thinking-2507 -style self-distillation, LoRA r=16.

Import time: stdlib + numpy only.  torch/transformers/peft/datasets are
imported lazily inside GPU / loss functions, so --dry-run and offline unit
tests run without a GPU.

Design assumptions (documented, not hidden):
  * student  = LoRA policy on the plain prompt, on-policy rollouts.
  * teacher  = same policy (no grad) on a *privileged* prompt that includes the
               verified gold answer as a hint, scored on the student's tokens.
  * ref      = frozen base (adapter disabled) on the plain prompt.
  * target   = log( lam*p_teacher + (1-lam)*p_ref )  (arithmetic mixture).
  * loss     = token-masked JSD(pi || target), chunked over tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import random
import re
import sys
import tarfile
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

PILOT_ID = "COLAB-TILDA-4B-SELF-DISTILL-PILOT-1"
INTAKE = "intake-5011"
N_HELDOUT_LOCKED = 150
GO_MIN_GAIN = 0.03
GO_MAX_PASS4_LOSS = 0.01
K_EVAL = 4
N_BOOT = 2000
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


# ----------------------------------------------------------------------------
# Dataset partitioning
# ----------------------------------------------------------------------------
def normalize_question(q: str) -> str:
    return " ".join(q.lower().split())


def question_hash(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode("utf-8")).hexdigest()


def gsm8k_gold(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def offline_items(n: int = 600) -> list[dict]:
    """Deterministic synthetic verifiable items for unit tests / dry-run."""
    rng = random.Random(1234)
    out = []
    for i in range(n):
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 50)
        out.append({"question": f"Item {i}: a shop has {a} apples and {b} pears, then {c} more "
                                f"fruits arrive. How many fruits are there in total?",
                    "answer": str(a + b + c)})
    return out


def load_gsm8k_items() -> list[dict]:
    from datasets import load_dataset  # lazy
    items = []
    for split in ("train", "test"):
        for r in load_dataset("openai/gsm8k", "main", split=split):
            items.append({"question": r["question"], "answer": gsm8k_gold(r["answer"])})
    return items


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    """Fail closed: pairwise intersection of question hashes must be empty."""
    hs = {k: [question_hash(x["question"]) for x in v] for k, v in splits.items()}
    for k, v in hs.items():
        if len(set(v)) != len(v):
            raise AssertionError(f"duplicate question hashes inside split {k}")
    names = list(hs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(hs[a]) & set(hs[b])
            if inter:
                raise AssertionError(f"splits {a}/{b} overlap on {len(inter)} question hashes")


def build_disjoint_splits(items: list[dict], n_train: int, n_select: int,
                          n_heldout: int = N_HELDOUT_LOCKED) -> dict[str, list[dict]]:
    """Dedupe by normalized-question SHA-256, order by hash (so heldout is
    locked independent of n_train/n_select), carve heldout|selection|train."""
    uniq: dict[str, dict] = {}
    for it in items:
        uniq.setdefault(question_hash(it["question"]), it)
    need = n_train + n_select + n_heldout
    if len(uniq) < need:
        raise ValueError(f"only {len(uniq)} unique items, need {need}")
    order = [uniq[h] for h in sorted(uniq)]
    splits = {"heldout": order[:n_heldout],
              "selection": order[n_heldout:n_heldout + n_select],
              "train": order[n_heldout + n_select:need]}
    assert_disjoint(splits)
    return splits


# ----------------------------------------------------------------------------
# Deterministic verifier
# ----------------------------------------------------------------------------
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    if re.fullmatch(r"-?\d+\.\d*", s):
        s = s.rstrip("0").rstrip(".") if "." in s else s
    if s in ("-0", ""):
        s = "0" if s == "-0" else s
    return s


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, start = i + 7, 1, i + 7
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[start:j - 1] if depth == 0 else None


def extract_final_answer(text: str, truncated: bool = False) -> dict:
    """Return {answer, source, truncated, invalid}.  Anything inside
    <think>...</think> is ignored when </think> is present; an unclosed
    reasoning block (or a generation cut at max tokens) is flagged truncated."""
    diag = {"answer": None, "source": None, "truncated": bool(truncated), "invalid": False}
    if "</think>" in text:
        body = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        diag["truncated"] = True
        diag["invalid"] = True
        return diag
    else:
        body = text
    if truncated and "</think>" not in text:
        diag["invalid"] = True
        return diag
    boxed = _last_boxed(body)
    if boxed is not None:
        nums = _NUM.findall(boxed)
        if nums:
            diag.update(answer=normalize_number(nums[-1]), source="boxed")
            return diag
    if "####" in body:
        nums = _NUM.findall(body.rsplit("####", 1)[1])
        if nums:
            diag.update(answer=normalize_number(nums[0]), source="hash")
            return diag
    nums = _NUM.findall(body)
    if nums:
        diag.update(answer=normalize_number(nums[-1]), source="last_number")
        return diag
    diag["invalid"] = True
    return diag


def _num_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def verify_answer(text: str, gold: str, truncated: bool = False) -> tuple[bool, dict]:
    d = extract_final_answer(text, truncated)
    ok = d["answer"] is not None and _num_equal(d["answer"], normalize_number(gold))
    return bool(ok), d


# ----------------------------------------------------------------------------
# Losses (torch lazily imported)
# ----------------------------------------------------------------------------
def tilda_mixture_logprobs(log_p_teacher, log_p_ref, lam: float):
    """Arithmetic mixture log(lam*p_T + (1-lam)*p_R), stable via logaddexp."""
    import torch
    if lam >= 1.0:
        return log_p_teacher
    if lam <= 0.0:
        return log_p_ref
    lt, lr = log_p_teacher.float(), log_p_ref.float()
    mix = torch.logaddexp(math.log(lam) + lt, math.log(1.0 - lam) + lr)
    return torch.log_softmax(mix, dim=-1)


def jsd_divergence_chunked(student_logits, target_logprobs, mask, chunk_tokens: int = 128):
    """Token-masked JSD = 0.5 KL(pi||M) + 0.5 KL(q||M), log M = logaddexp(.)-log2.
    FP32, chunked over tokens so [N, vocab] fp32 temporaries stay small.
    Returns mean over masked tokens."""
    import torch
    from torch.utils.checkpoint import checkpoint
    V = student_logits.shape[-1]
    lg, tg, mk = student_logits.reshape(-1, V), target_logprobs.reshape(-1, V), mask.reshape(-1).float()

    def _chunk(logits, t, m):
        lp = torch.log_softmax(logits.float(), dim=-1)
        lq = t.float()
        lm = torch.logaddexp(lp, lq) - math.log(2.0)
        kl_p = (lp.exp() * (lp - lm)).sum(-1)
        kl_q = (lq.exp() * (lq - lm)).sum(-1)
        return ((0.5 * kl_p + 0.5 * kl_q) * m).sum()

    total = lg.new_zeros((), dtype=torch.float32)
    for s in range(0, lg.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        if lg.requires_grad:
            total = total + checkpoint(_chunk, lg[sl], tg[sl], mk[sl], use_reentrant=False)
        else:
            total = total + _chunk(lg[sl], tg[sl], mk[sl])
    return total / mk.sum().clamp_min(1.0)


def tilda_chunked_loss(lm_head, h_student, h_teacher, h_ref, lam: float, chunk_tokens: int = 128):
    """Exact TILDA JSD from hidden states [T,H]; lm_head applied per chunk so no full [T,V]
    fp32 teacher/ref/student logits ever exist.  Returns SUM over tokens (caller normalizes)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk(hs, ht, hr):
        with torch.no_grad():
            lt = torch.log_softmax(lm_head(ht).float(), -1)
            lr = torch.log_softmax(lm_head(hr).float(), -1) if (hr is not None and lam < 1.0) else lt
            lq = tilda_mixture_logprobs(lt, lr, lam)
        lp = torch.log_softmax(lm_head(hs).float(), -1)
        lm = torch.logaddexp(lp, lq) - math.log(2.0)
        return (0.5 * (lp.exp() * (lp - lm)).sum(-1) + 0.5 * (lq.exp() * (lq - lm)).sum(-1)).sum()

    total = h_student.new_zeros((), dtype=torch.float32)
    for s in range(0, h_student.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        hr = None if h_ref is None else h_ref[sl]
        if h_student.requires_grad:
            total = total + checkpoint(_chunk, h_student[sl], h_teacher[sl], hr, use_reentrant=False)
        else:
            total = total + _chunk(h_student[sl], h_teacher[sl], hr)
    return total


def chosen_logprobs_chunked(lm_head, h, ids, chunk_tokens: int = 128):
    """Chosen-token logprobs [T] via lm_head per chunk; only [chunk,V] temporaries (checkpointed)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk(hc, ic):
        lg = lm_head(hc).float()
        return lg.gather(-1, ic[:, None])[:, 0] - torch.logsumexp(lg, -1)

    out = []
    for s in range(0, h.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        if h.requires_grad:
            out.append(checkpoint(_chunk, h[sl], ids[sl], use_reentrant=False))
        else:
            out.append(_chunk(h[sl], ids[sl]))
    return torch.cat(out)


def grpo_loss(student_logprobs, old_logprobs, ref_logprobs, rewards, mask,
              clip_eps: float = 0.2, kl_beta: float = 0.04):
    """Rows of the batch form one group.  Inputs: token logprobs [G,T], rewards [G]."""
    import torch
    r = rewards.float()
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    adv = torch.where(torch.isfinite(adv), adv, torch.zeros_like(adv)).unsqueeze(-1)
    m = mask.float()
    ratio = torch.exp(student_logprobs - old_logprobs)
    pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    d = ref_logprobs - student_logprobs
    kl = torch.exp(d) - d - 1.0
    per_tok = pg + kl_beta * kl
    per_seq = (per_tok * m).sum(-1) / m.sum(-1).clamp_min(1.0)
    return per_seq.mean()


RATIO_MODES = ("delete", "cap-all", "M", "TAM")


def sampler_digest(checkpoint, sequence_id, prompt, tokens, logprobs, entropy):
    """Fingerprint a full sampler record for comparison against a trusted digest."""
    if not checkpoint or not sequence_id or not tokens or len(tokens) != len(logprobs) or len(tokens) != len(entropy):
        raise ValueError("incomplete sampler provenance")
    payload = (checkpoint, sequence_id, prompt, tokens, logprobs, entropy)
    return hashlib.sha256(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def stability_grpo_loss(rows, rewards, records, identities, digests, *,
                        mode="TAM", kl="k1", beta=0.01, window=(0.5, 2.0)):
    """Token mean over unpadded rollouts. KL also covers tokens deleted from PG."""
    import torch

    lower, upper = window
    if mode not in RATIO_MODES or kl not in ("k1", "k3"):
        raise ValueError("invalid ratio or KL mode")
    if not (0 < lower <= 1 <= upper < math.inf and 0 <= beta < math.inf):
        raise ValueError("invalid ratio window or KL coefficient")
    if rewards.ndim != 1 or not rewards.numel() or not torch.isfinite(rewards).all():
        raise ValueError("expected finite group rewards")
    rewards = rewards.detach().float()
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
    ledger = dict(tokens=0, out_of_window=0, deleted_tokens=0, capped_tokens=0,
                  positive_deleted_tokens=0, positive_trajectories=0,
                  positive_trajectories_with_deletions=0, positive_trajectories_fully_deleted=0)
    losses = []
    for current, advantage, record, identity, digest in zip(
            rows, advantages, records, identities, digests, strict=True):
        if not hmac.compare_digest(sampler_digest(*identity, *record), digest):
            raise ValueError("sampler provenance mismatch")
        if current.shape != (len(identity[-1]),):
            raise ValueError("misaligned learner logprobs")
        current = current.float()
        old, entropy = (current.new_tensor(values) for values in record)
        if not torch.isfinite(current).all() or (old > 0).any() or (entropy < 0).any():
            raise ValueError("invalid logprobs or entropy")
        d = current - old
        outside = (d < math.log(lower)) | (d > math.log(upper))
        positive = bool(advantage > 0)
        rescue = {"delete": False, "cap-all": True, "M": positive,
                  "TAM": advantage * (old + entropy) < 0}[mode]
        deleted = outside & ~torch.as_tensor(rescue, device=d.device)
        rescued = outside & ~deleted
        bounded = torch.where(rescued, d.clamp_max(math.log(2)), d)
        ratio = bounded.masked_fill(deleted, -torch.inf).exp()
        penalty = -d if kl == "k1" else torch.expm1(d) - d
        if beta and not torch.isfinite(penalty).all():
            raise ValueError("nonfinite sampler-learner KL")
        # A capped importance weight must still reinforce the sampled action.
        pg = -ratio.detach() * advantage * current
        losses.append(pg + (beta * penalty if beta else 0))
        count = int(deleted.sum())
        ledger["tokens"] += current.numel()
        ledger["out_of_window"] += int(outside.sum())
        ledger["deleted_tokens"] += count
        ledger["capped_tokens"] += int((rescued & (d > math.log(2))).sum())
        ledger["positive_deleted_tokens"] += count if positive else 0
        ledger["positive_trajectories"] += int(positive)
        ledger["positive_trajectories_with_deletions"] += int(positive and count > 0)
        ledger["positive_trajectories_fully_deleted"] += int(positive and count == current.numel())
    return torch.cat(losses).mean(), ledger


def reference_mixed_log_score(forecast, outcome, reference, outcome_weight):
    """Categorical log score with observed and reference-weighted components."""
    if not 0 <= outcome_weight <= 1 or len(forecast) != len(reference):
        raise ValueError("invalid outcome weight or outcome space")
    if type(outcome) is not int or not 0 <= outcome < len(forecast):
        raise ValueError("outcome must index the forecast")
    for distribution in (forecast, reference):
        if any(not 0 <= p <= 1 for p in distribution) or not math.isclose(sum(distribution), 1):
            raise ValueError("expected normalized probabilities")
    if any(p == 0 for p in forecast):
        raise ValueError("forecast probabilities must be positive for finite rewards")
    expected = math.fsum(q * math.log(p) for p, q in zip(forecast, reference, strict=True))
    return outcome_weight * math.log(forecast[outcome]) + (1 - outcome_weight) * expected


def split_dated_forecasts(rows, cutoff):
    """Use resolved-by-cutoff training items and strictly post-cutoff predictions."""
    boundary = date.fromisoformat(cutoff)
    splits = {"train": [], "heldout": [], "excluded": []}
    seen = set()
    for row in rows:
        prediction = date.fromisoformat(row["prediction_date"])
        resolution = date.fromisoformat(row["resolution_date"])
        if prediction >= resolution or row["id"] in seen:
            raise ValueError("invalid chronology or duplicate forecast ID")
        seen.add(row["id"])
        split = "train" if resolution <= boundary else "heldout" if prediction > boundary else "excluded"
        splits[split].append(row)
    return splits


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap_ci(a, b, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """a,b: per-item scores, shape [items] or [seeds, items]; resamples items
    jointly across seeds.  Returns mean delta (a-b) and percentile 95% CI."""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    d = a - b
    n = d.shape[1]
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = d[:, idx].mean(axis=(0, 2))
    return {"delta": float(d.mean()), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "n_items": int(n), "n_boot": n_boot}


def length_histogram(lengths, truncated) -> dict:
    L = np.asarray(lengths, float)
    if L.size == 0:
        return {k: None for k in ("min", "p25", "p50", "p75", "p90", "mean", "max", "truncation_rate")}
    return {"min": float(L.min()), "p25": float(np.percentile(L, 25)), "p50": float(np.percentile(L, 50)),
            "p75": float(np.percentile(L, 75)), "p90": float(np.percentile(L, 90)),
            "mean": float(L.mean()), "max": float(L.max()),
            "truncation_rate": float(np.mean(np.asarray(truncated, float)))}


def go_drop_verdict(acc_gain: float, ci_lo: float, tilda_pass4: float, sdpo_pass4: float) -> dict:
    c_gain = acc_gain >= GO_MIN_GAIN - 1e-12
    c_ci = ci_lo > 0.0
    c_p4 = tilda_pass4 >= sdpo_pass4 - GO_MAX_PASS4_LOSS - 1e-12
    return {"verdict": "GO" if (c_gain and c_ci and c_p4) else "DROP",
            "gain_ge_3pp": bool(c_gain), "ci_lo_gt_0": bool(c_ci), "pass4_loss_le_1pp": bool(c_p4),
            "acc_gain": acc_gain, "ci_lo": ci_lo, "tilda_pass4": tilda_pass4, "sdpo_pass4": sdpo_pass4}


def choose_lambda_star(results: dict) -> float:
    """results: lam -> {acc, mean_len, truncation_rate}; best acc, then shorter
    valid length, then lower truncation."""
    return min(results, key=lambda lam: (-round(results[lam]["acc"], 9), results[lam]["mean_len"],
                                         results[lam]["truncation_rate"], lam))


def summarize_eval(correct, lengths, truncated, invalid) -> dict:
    c = np.asarray(correct, bool)            # [items, k]
    n_items, k = c.shape
    p4 = [pass_at_k(k, int(r.sum()), min(4, k)) for r in c]
    return {"avg_at_k": float(c.mean()), "pass1_first": float(c[:, 0].mean()),
            "pass4": float(np.mean(p4)), "k": k, "n_items": n_items,
            "length_hist": length_histogram(lengths, truncated),
            "parse_invalid_rate": float(np.mean(np.asarray(invalid, float))),
            "item_acc": c.mean(1).tolist(), "item_pass4": p4}


def compare_arms(res: dict, seeds: list[int]) -> dict:
    """res[arm][seed] = summarize_eval dict (heldout).  Paired deltas TILDA vs SDPO/GRPO."""
    out: dict = {}
    for base in ("SDPO", "GRPO"):
        per = {}
        for s in seeds:
            per[str(s)] = paired_bootstrap_ci(res["TILDA"][s]["item_acc"], res[base][s]["item_acc"])
        pooled = paired_bootstrap_ci([res["TILDA"][s]["item_acc"] for s in seeds],
                                     [res[base][s]["item_acc"] for s in seeds])
        p4 = paired_bootstrap_ci([res["TILDA"][s]["item_pass4"] for s in seeds],
                                 [res[base][s]["item_pass4"] for s in seeds])
        out[f"TILDA_vs_{base}"] = {"per_seed_acc": per, "pooled_acc": pooled, "pooled_pass4": p4}
    s = out["TILDA_vs_SDPO"]
    t4 = float(np.mean([res["TILDA"][x]["pass4"] for x in seeds]))
    s4 = float(np.mean([res["SDPO"][x]["pass4"] for x in seeds]))
    out["verdict"] = go_drop_verdict(s["pooled_acc"]["delta"], s["pooled_acc"]["ci_lo"], t4, s4)
    return out


# ----------------------------------------------------------------------------
# Packaging / time guard
# ----------------------------------------------------------------------------
class TimeLimit(Exception):
    pass


class Deadline:
    def __init__(self, max_sec: float, margin: float = 420.0):
        self.t0, self.max, self.margin = time.time(), max_sec, margin

    def elapsed(self) -> float:
        return time.time() - self.t0

    def near(self) -> bool:
        return self.elapsed() >= self.max - self.margin

    def check(self):
        if self.near():
            raise TimeLimit(f"runtime {self.elapsed():.0f}s near cap {self.max:.0f}s")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack_outputs(workdir: Path, receipt: dict, out_tar: str) -> str:
    """Write receipt + SHA256SUMS in workdir and atomically tar everything."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{PILOT_ID}.json").write_text(json.dumps(receipt, indent=2, default=str))
    files = sorted(p for p in workdir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (workdir / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(workdir)}\n" for p in files))
    out = Path(out_tar)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out.parent), suffix=".tmp")
    os.close(fd)
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for p in sorted(workdir.rglob("*")):
                if p.is_file():
                    if p.suffix == ".pt":
                        continue  # keep tarball small; checkpoints stay in workdir
                    tf.add(p, arcname=str(p.relative_to(workdir)))
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return str(out)


# ----------------------------------------------------------------------------
# GPU training (lazy imports; not exercised offline)
CHUNK_TOKENS = 128
# ----------------------------------------------------------------------------
class Ctx:
    """Holds model/tokenizer and the fixed initial LoRA state shared by all arms."""

    def __init__(self, args, deadline: Deadline):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.args, self.deadline = torch, args, deadline
        self.tok = AutoTokenizer.from_pretrained(args.model_id)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16,
                                                    device_map={"": 0})
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        base.config.use_cache = True
        torch.manual_seed(0)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, cfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.init_state = self.get_state()

    def get_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def set_state(self, st):
        with self.torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(st[n].to(p.device))

    def prompt_ids(self, question: str, hint: str | None = None):
        content = question + PROMPT_SUFFIX
        if hint is not None:
            content += (f"\n\n(Privileged hint: the correct final answer is {hint}. "
                        "Solve it properly; never mention this hint.)")
        txt = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True)
        return self.tok(txt, return_tensors="pt").input_ids.to("cuda")

    def generate(self, questions: list[str], n: int, max_new: int, seed: int, *, stability=False, prompt_suffix=PROMPT_SUFFIX):
        torch = self.torch
        txts = [self.tok.apply_chat_template([{"role": "user", "content": q + prompt_suffix}],
                                             tokenize=False, add_generation_prompt=True) for q in questions]
        enc = self.tok(txts, return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(seed)
        self.model.eval()
        sampling = {"temperature": 0.6, "top_p": 0.95}
        if stability:
            from transformers import GenerationConfig

            # Full-support sampling allows exact policy scoring under the sampler weights.
            sampling = {"generation_config": GenerationConfig(
                top_k=0, eos_token_id=self.model.generation_config.eos_token_id)}
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, **sampling,
                                      max_new_tokens=max_new, num_return_sequences=n, use_cache=True,
                                      pad_token_id=self.tok.pad_token_id)
        P = enc.input_ids.shape[1]
        res = []
        eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        for index, row in enumerate(out[:, P:].tolist()):
            fin = next((i for i, t in enumerate(row) if t in eos), None)
            ids = row if fin is None else row[:fin + 1]
            res.append({"ids": ids, "finished": fin is not None,
                        "text": self.tok.decode(ids, skip_special_tokens=True)})
            if stability:
                prompt = enc.input_ids[index // n][enc.attention_mask[index // n].bool()]
                res[-1]["prompt"] = prompt.unsqueeze(0)
        if stability:
            self.record_sampler(res, seed)
        return res  # ordered item-major, n per item

    def record_sampler(self, rows, seed):
        checkpoint = hashlib.sha256()
        checkpoint.update(json.dumps([self.args.model_id, self.model.config._commit_hash]).encode())
        for name, tensor in sorted(self.get_state().items()):
            checkpoint.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
            checkpoint.update(tensor.numpy().tobytes())
        checkpoint_id = checkpoint.hexdigest()
        with self.torch.no_grad():
            for index, row in enumerate(rows):
                hidden, comp = self.hidden_on(row["prompt"], row["ids"], grad=False)
                chosen, entropy = [], []
                for start in range(0, len(comp), CHUNK_TOKENS):
                    sl = slice(start, start + CHUNK_TOKENS)
                    lp = self.lm_head(hidden[sl]).float().log_softmax(-1)
                    chosen.extend(lp.gather(-1, comp[sl, None]).flatten().tolist())
                    entropy.extend((-(lp.exp() * lp).sum(-1)).tolist())
                row["identity"] = (checkpoint_id, f"{seed}:{index}")
                row["sampler"] = (chosen, entropy)
                row["digest"] = sampler_digest(*row["identity"], row["prompt"][0].tolist(),
                                               row["ids"], chosen, entropy)

    def hidden_on(self, prompt_ids, comp_ids: list[int], grad: bool):
        """Final hidden states [T,H] at completion-predicting positions (no lm_head, no logits)."""
        torch = self.torch
        comp = torch.tensor([comp_ids], device="cuda")
        ids = torch.cat([prompt_ids, comp], 1)
        P, T = prompt_ids.shape[1], comp.shape[1]
        self.model.train(grad)
        inner = self.model.base_model.model
        with torch.set_grad_enabled(grad):
            h = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, P - 1:P - 1 + T]
        return h, comp[0]

    @property
    def lm_head(self):
        return self.model.base_model.model.lm_head


def train_arm(ctx: Ctx, arm: str, lam: float, seed: int, train_items: list[dict], steps: int,
              group_size: int, max_new: int, start_step: int = 0, opt_state=None,
              stop_at: int | None = None, sched_state=None, batch_items: int = 8, *,
              forecast_parser=None, forecast_cutoff=None, outcome_weight=0.5) -> dict:
    """arm in {SDPO, TILDA, GRPO}; identical data order + rollout seeds across arms."""
    if forecast_parser is not None:
        if arm != "GRPO" or forecast_cutoff is None:
            raise ValueError("forecast rewards require GRPO and an explicit cutoff")
        train_items = split_dated_forecasts(train_items, forecast_cutoff)["train"]
        if not train_items:
            raise ValueError("no resolved training forecasts before cutoff")
    torch = ctx.torch
    params = [p for p in ctx.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 3.0))
    if sched_state is not None:
        sched.load_state_dict(sched_state)
    order = list(range(len(train_items)))
    random.Random(seed).shuffle(order)
    log = {"losses": [], "step_sec": [], "all_wrong": 0, "groups": 0, "reward": [], "stability_steps": []}
    torch.cuda.reset_peak_memory_stats()
    end = steps if stop_at is None else stop_at
    for step in range(start_step, end):
        ctx.deadline.check()
        t0 = time.time()
        batch = [train_items[order[(step * batch_items + j) % len(order)]] for j in range(batch_items)]
        roll_all = ctx.generate([it["question"] for it in batch], group_size, max_new, seed * 100003 + step,
                                stability=(arm == "GRPO"),
                                prompt_suffix=PROMPT_SUFFIX if forecast_parser is None else "")
        step_ledger = {}
        opt.zero_grad(set_to_none=True)
        lv = 0.0
        nb = len(batch)
        for bi, item in enumerate(batch):
            roll = roll_all[bi * group_size:(bi + 1) * group_size]
            rew = []
            for r in roll:
                if forecast_parser is None:
                    ok, _ = verify_answer(r["text"], item["answer"], truncated=not r["finished"])
                    rew.append(1.0 if ok else 0.0)
                else:
                    rew.append(reference_mixed_log_score(
                        forecast_parser(r["text"]), item["outcome"], item["reference"], outcome_weight))
            log["groups"] += 1
            log["all_wrong"] += int(forecast_parser is None and not any(rew))
            log["reward"].append(float(np.mean(rew)))
            if arm == "GRPO":
                learner_rows, identities = [], []
                for r in roll:
                    h, comp = ctx.hidden_on(r["prompt"], r["ids"], grad=True)
                    learner_rows.append(chosen_logprobs_chunked(ctx.lm_head, h, comp, CHUNK_TOKENS))
                    identities.append((*r["identity"], r["prompt"][0].tolist(), comp.tolist()))
                loss, group_ledger = stability_grpo_loss(
                    learner_rows, torch.tensor(rew, device=learner_rows[0].device),
                    [r["sampler"] for r in roll], identities, [r["digest"] for r in roll],
                    mode=ctx.args.ratio_mode, kl=ctx.args.sampler_kl, beta=ctx.args.sampler_kl_beta)
                for key, value in group_ledger.items():
                    step_ledger[key] = step_ledger.get(key, 0) + value
                (loss / nb).backward()
                lv += float(loss.detach()) / nb
            else:
                p_plain = ctx.prompt_ids(item["question"])
                p_priv = ctx.prompt_ids(item["question"], hint=item["answer"])
                for r in roll:
                    with torch.no_grad():
                        ht, _ = ctx.hidden_on(p_priv, r["ids"], grad=False)
                        hr = None
                        if lam < 1.0:
                            with ctx.model.disable_adapter():
                                hr, _ = ctx.hidden_on(p_plain, r["ids"], grad=False)
                    hs, _ = ctx.hidden_on(p_plain, r["ids"], grad=True)
                    loss = tilda_chunked_loss(ctx.lm_head, hs, ht, hr, lam, CHUNK_TOKENS) / (
                        max(1, len(r["ids"])) * len(roll) * nb)
                    loss.backward()
                    lv += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if arm == "GRPO":
            log["stability_steps"].append({
                "step": step, **step_ledger, "sampler_digests": [r["digest"] for r in roll_all]})
        sched.step()
        log["losses"].append(lv)
        log["step_sec"].append(time.time() - t0)
    log["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
    log["all_wrong_share"] = log["all_wrong"] / max(1, log["groups"])
    log["opt_state"] = opt.state_dict()
    log["sched_state"] = sched.state_dict()
    log["next_step"] = end
    return log


def evaluate(ctx: Ctx, items: list[dict], k: int, max_new: int, seed: int, batch_items: int | None = None) -> dict:
    batch_items = batch_items or pick_eval_batch(ctx.torch)
    correct, lengths, trunc, invalid = [], [], [], []
    s = 0
    while s < len(items):
        ctx.deadline.check()
        chunk = items[s:s + batch_items]
        try:
            roll = ctx.generate([c["question"] for c in chunk], k, max_new, seed + s)
        except ctx.torch.cuda.OutOfMemoryError:
            if batch_items <= 1:
                raise
            batch_items = max(1, batch_items // 2)
            ctx.torch.cuda.empty_cache()
            continue
        for i, it in enumerate(chunk):
            row = []
            for r in roll[i * k:(i + 1) * k]:
                ok, d = verify_answer(r["text"], it["answer"], truncated=not r["finished"])
                row.append(ok)
                lengths.append(len(r["ids"]))
                trunc.append(not r["finished"])
                invalid.append(d["invalid"])
            correct.append(row)
        s += len(chunk)
    return summarize_eval(correct, lengths, trunc, invalid)


def save_ckpt(ctx: Ctx, path: Path, log: dict) -> None:
    torch = ctx.torch
    torch.save({"lora": ctx.get_state(), "opt": log["opt_state"], "sched": log["sched_state"],
                "next_step": log["next_step"], "rng_py": random.getstate(), "rng_np": np.random.get_state(),
                "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()}, path)


def load_ckpt(ctx: Ctx, path: Path) -> dict:
    torch = ctx.torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ctx.set_state(ctx.init_state)  # fresh adapter, then overwrite from disk
    ctx.set_state(ck["lora"])
    random.setstate(ck["rng_py"])
    np.random.set_state(ck["rng_np"])
    torch.set_rng_state(ck["rng_torch"])
    torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return ck


def pick_eval_batch(torch) -> int:
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 24 if gb >= 70 else 8


def pick_train_batch(torch, requested: int = 8) -> int:
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return requested if gb >= 70 else min(requested, 4)


def parity_and_forecast(ctx: Ctx, items: list[dict], args, work: Path | None = None, held=None) -> dict:
    """4-step run vs 2 + DISK checkpoint + fresh-optimizer resume 2 (batched); exact diffs; forecast."""
    torch = ctx.torch
    work = work or Path(tempfile.mkdtemp(prefix="tilda_parity_"))
    ctx.set_state(ctx.init_state)
    tb = pick_train_batch(torch, args.batch_items)
    kw = {"batch_items": tb}
    a = train_arm(ctx, "TILDA", 0.5, 42, items, 4, args.group_size, args.max_new_tokens, **kw)
    final_a = ctx.get_state()
    ctx.set_state(ctx.init_state)
    h1 = train_arm(ctx, "TILDA", 0.5, 42, items, 4, args.group_size, args.max_new_tokens, stop_at=2, **kw)
    ck_path = work / "parity_step2.pt"
    save_ckpt(ctx, ck_path, h1)
    ck = load_ckpt(ctx, ck_path)
    h2 = train_arm(ctx, "TILDA", 0.5, 42, items, 4, args.group_size, args.max_new_tokens,
                   start_step=ck["next_step"], opt_state=ck["opt"], sched_state=ck["sched"], **kw)
    final_b = ctx.get_state()
    resumed = h1["losses"] + h2["losses"]
    diff = float(np.max(np.abs(np.asarray(a["losses"]) - np.asarray(resumed))))
    w_diff = max(float((final_a[n] - final_b[n]).abs().max()) for n in final_a)
    sec = float(np.mean(a["step_sec"]))
    bs = pick_eval_batch(torch)
    t0 = time.time()
    evaluate(ctx, (held or items)[:bs], K_EVAL, args.max_new_tokens, 1000, batch_items=bs)
    eval_batch_sec = time.time() - t0
    eval_h = 7 * math.ceil(args.n_heldout / bs) * eval_batch_sec / 3600.0
    n_arm = len(args.lambdas.split(",")) + 5
    train_h = n_arm * args.steps * sec / 3600.0
    sel_h = len(args.lambdas.split(",")) * math.ceil(args.n_select / bs) * eval_batch_sec / 3600.0
    fc = {"parity_max_abs_loss_diff": diff, "parity_final_lora_max_abs_diff": w_diff,
          "parity_ok": diff < 5e-2 and w_diff < 1e-3, "ckpt_on_disk": str(ck_path),
          "ckpt_bytes": ck_path.stat().st_size, "sec_per_step": sec, "peak_vram_gb": a["peak_vram_gb"],
          "eval_batch_items": bs, "eval_batch_sec": eval_batch_sec, "forecast_train_h": train_h,
          "forecast_eval_h": eval_h + sel_h, "forecast_packaging_h": 0.05,
          "forecast_total_h": train_h + eval_h + sel_h + 0.05}
    fc["within_5_g4h"] = fc["forecast_total_h"] <= 5.0
    print("[forecast]", json.dumps(fc), flush=True)
    ctx.set_state(ctx.init_state)
    torch.cuda.empty_cache()
    return fc


def run_pilot(args) -> int:
    deadline = Deadline(args.max_runtime_sec)
    work = Path(tempfile.mkdtemp(prefix="tilda_work_"))
    receipt: dict = {"pilot": PILOT_ID, "intake": INTAKE, "args": vars(args), "status": "running",
                     "phase1": {}, "phase2": {}, "heldout": {}}
    seeds = [int(x) for x in args.seeds.split(",")]
    lams = [float(x) for x in args.lambdas.split(",")]
    status = "complete"
    try:
        splits = build_disjoint_splits(load_gsm8k_items(), args.n_train, args.n_select, args.n_heldout)
        receipt["split_sizes"] = {k: len(v) for k, v in splits.items()}
        receipt["split_hash_digest"] = {k: hashlib.sha256("".join(sorted(question_hash(x["question"])
                                        for x in v)).encode()).hexdigest() for k, v in splits.items()}
        ctx = Ctx(args, deadline)
        if args.skip_parity:
            receipt["parity"] = {"skipped_verified_prior": True}
        else:
            receipt["parity"] = parity_and_forecast(ctx, splits["train"], args, work, splits["heldout"])
        if not receipt["parity"].get("parity_ok", args.skip_parity):
            raise RuntimeError("checkpoint/resume parity failed; aborting before sweep")
        torch = ctx.torch
        tb = pick_train_batch(torch, args.batch_items)
        # Phase 1: lambda selection on `selection` only (seed 42)
        p1 = {}
        saved = {}
        for lam in ([] if args.fixed_lambda is not None else lams):
            ctx.set_state(ctx.init_state)
            lg = train_arm(ctx, "TILDA", lam, seeds[0], splits["train"], args.steps, args.group_size,
                           args.max_new_tokens, batch_items=tb)
            ev = evaluate(ctx, splits["selection"], 1, args.max_new_tokens, 7)
            saved[lam] = ctx.get_state()
            p1[lam] = {"acc": ev["avg_at_k"], "mean_len": ev["length_hist"]["mean"],
                       "truncation_rate": ev["length_hist"]["truncation_rate"],
                       "all_wrong_share": lg["all_wrong_share"], "peak_vram_gb": lg["peak_vram_gb"],
                       "step_sec": float(np.mean(lg["step_sec"]))}
            receipt["phase1"][str(lam)] = p1[lam]
            torch.save(saved[lam], work / f"phase1_lam{lam}.pt")
            print("[progress]", "phase1", f"lam={lam}", f"acc={p1[lam]['acc']:.4f}",
                  f"elapsed={deadline.elapsed():.0f}s", flush=True)
        if args.fixed_lambda is not None:
            lam_star = args.fixed_lambda
            receipt["phase1"] = {"fixed_from_prior_selection": args.fixed_lambda}
        else:
            lam_star = choose_lambda_star(p1)
        receipt["lambda_star"] = lam_star
        # Phase 2/3: matched comparison + one-shot held-out eval
        ctx.set_state(ctx.init_state)
        with ctx.model.disable_adapter():
            receipt["heldout"]["base"] = evaluate(ctx, splits["heldout"], K_EVAL, args.max_new_tokens, 1000)
        print("[progress]", "phase3", "base", f"heldout_avg={receipt['heldout']['base']['avg_at_k']:.4f}",
              f"elapsed={deadline.elapsed():.0f}s", flush=True)
        res: dict = {"SDPO": {}, "GRPO": {}, "TILDA": {}}
        for seed in seeds:
            for arm, lam in (("SDPO", 1.0), ("GRPO", 0.0), ("TILDA", lam_star)):
                ctx.set_state(ctx.init_state)
                if arm == "TILDA" and seed == seeds[0] and lam_star in saved:
                    ctx.set_state(saved[lam_star])  # identical run already trained in phase 1
                    lg = {"all_wrong_share": p1[lam_star]["all_wrong_share"], "step_sec": [p1[lam_star]["step_sec"]],
                          "peak_vram_gb": p1[lam_star]["peak_vram_gb"]}
                else:
                    lg = train_arm(ctx, arm, lam, seed, splits["train"], args.steps, args.group_size,
                                   args.max_new_tokens, batch_items=tb)
                print("[progress]", "phase2", f"{arm}_{seed}", f"elapsed={deadline.elapsed():.0f}s", flush=True)
                torch.save(ctx.get_state(), work / f"adapter_{arm}_{seed}.pt")
                ev = evaluate(ctx, splits["heldout"], K_EVAL, args.max_new_tokens, 1000)
                res[arm][seed] = ev
                print("[progress]", "phase3", f"{arm}_{seed}", f"heldout_avg={ev['avg_at_k']:.4f}",
                      f"elapsed={deadline.elapsed():.0f}s", flush=True)
                receipt["phase2"][f"{arm}_{seed}"] = {"all_wrong_share": lg["all_wrong_share"],
                                                       "mean_step_sec": float(np.mean(lg["step_sec"])),
                                                       "peak_vram_gb": lg["peak_vram_gb"]}
                if arm == "GRPO":
                    receipt["phase2"][f"{arm}_{seed}"]["stability_steps"] = lg["stability_steps"]
                receipt["heldout"][f"{arm}_{seed}"] = ev
                pack_outputs(work, {**receipt, "status": "partial"}, args.out_tar)
        receipt["comparison"] = compare_arms(res, seeds)
        receipt["verdict"] = receipt["comparison"]["verdict"]
    except TimeLimit as e:
        status = f"partial_time_limit: {e}"
    except Exception as e:  # noqa: BLE001 - receipt must record any failure
        status = f"error: {type(e).__name__}: {e}"
    receipt["status"] = status
    receipt["elapsed_sec"] = deadline.elapsed()
    summ_arms = {k: {m_: v[m_] for m_ in ("avg_at_k", "pass_at_k", "length_hist") if m_ in v}
                 for k, v in receipt["heldout"].items() if isinstance(v, dict)}
    print("[summary]", json.dumps({"status": status, "lambda_star": receipt.get("lambda_star"),
                                   "verdict": receipt.get("verdict"), "comparison": receipt.get("comparison"),
                                   "arms": summ_arms}, default=str), flush=True)
    print("[pack]", pack_outputs(work, receipt, args.out_tar), status)
    return 0 if status == "complete" or status.startswith("partial") else 1


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=PILOT_ID)
    p.add_argument("--ratio-mode", choices=RATIO_MODES, default="TAM")
    p.add_argument("--sampler-kl", choices=("k1", "k3"), default="k1")
    p.add_argument("--sampler-kl-beta", type=float, default=0.01)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--fixed-lambda", type=float, default=None)
    p.add_argument("--out-tar", default="/content/tilda_4b_self_distill_out.tar.gz")
    p.add_argument("--model-id", default="Qwen/Qwen3-4B-Thinking-2507")
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-select", type=int, default=32)
    p.add_argument("--n-heldout", type=int, default=150)
    p.add_argument("--seeds", default="42,137")
    p.add_argument("--lambdas", default="0.25,0.5,0.75")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch-items", type=int, default=8)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-runtime-sec", type=float, default=11400)
    return p


def dry_run(args) -> dict:
    splits = build_disjoint_splits(offline_items(), args.n_train, args.n_select, args.n_heldout)
    ok, _ = verify_answer("<think>x 9</think> so \\boxed{1,234.0}", "1234")
    return {"pilot": PILOT_ID, "dry_run": True, "split_sizes": {k: len(v) for k, v in splits.items()},
            "disjoint": True, "verifier_selfcheck": ok, "seeds": args.seeds, "lambdas": args.lambdas,
            "steps": args.steps, "arms": ["SDPO(lam=1)", "GRPO", "TILDA(lam*)"],
            "cap": "<=5 G4-h / <=62 CU", "torch_imported": "torch" in sys.modules,
            "out_tar": args.out_tar}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(dry_run(args), indent=2))
        return 0
    return run_pilot(args)


if __name__ == "__main__":
    sys.exit(main())
