#!/usr/bin/env python3
"""COLAB-OCD-AND-AP-LORA-PILOT-1: accumulated-ridge OCD + Attention-Patching LoRA pilot.

Self-contained (stdlib + numpy for --dry-run; torch/transformers for --mode colab).

  python colab_ocd_ap_lora_pilot.py --dry-run --out-dir /tmp/ocd_dry
  python colab_ocd_ap_lora_pilot.py --mode colab --model-id Qwen/Qwen3-4B-Instruct-2507

Math (per o_proj layer, d_in = n_heads*head_dim, d_out = hidden):
  OCD  x = masked head output (doc keys removed, renormalised by 1-m), y = W_O (z - x).
       Fit f(x)=x W + b by accumulated ridge over sufficient statistics (S=X^T X, T=X^T Y, sums, n).
       "masking-only" stats + a doc-free stats pass mixed so it carries exactly 10% of the effective rows.
  AP   x = non-context head output z_nc, y = O_ctx - O_nc (exact target, 2 forward passes).
       weight-only (centered fit, intercept dropped) vs affine (centered fit + intercept).
  LoRA llama.cpp GGUF LoRA has no bias tensor, so intercepts are folded into the weight delta
       (exact on the calibration mean / a constant channel) or kept exactly by a rank+1 augmentation
       (needs a constant input channel, used for parity checks and non-GGUF consumers).
Verdict: GO_LOCAL_AB only if KL<=0.10, accuracy within 2 pts of in-context, no rule bleed,
confusion not worse than teacher, uncovered not degraded.  Anything else, incl. a budget abort: STOP_NO_PROMOTE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

try:  # numpy is required for everything but kept guardable for import errors
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

SCHEMA = "epyc.colab_ocd_ap_lora_receipt.v1"
MANIFEST_SCHEMA = "epyc.ocd_ap_local_ab_manifest.v1"
RANKS = (64, 128, 256)
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HARD_MAX_G4_HOURS = 1.0
HARD_MAX_CU = 15.0
CU_PER_HOUR = {"g4": 15.0, "a100": 11.77, "l4": 4.82, "t4": 1.84, "default": 15.0}  # conservative default
THRESH = {"kl_max": 0.10, "acc_delta_pts": 2.0, "uncovered_drop_pts": 2.0, "confusion_slack_pts": 2.0}
VERDICT_GO, VERDICT_STOP = "GO_LOCAL_AB", "STOP_NO_PROMOTE"


# ----------------------------------------------------------------------------- backend helpers
def _is_torch(a) -> bool:
    return type(a).__module__.split(".")[0] == "torch"


def _eye(like, n):
    if _is_torch(like):
        import torch
        return torch.eye(n, dtype=like.dtype, device=like.device)
    return np.eye(n, dtype=like.dtype)


def _solve(a, b):
    if _is_torch(a):
        import torch
        return torch.linalg.solve(a, b)
    return np.linalg.solve(a, b)


def _svd(m):
    if _is_torch(m):
        import torch
        return torch.linalg.svd(m, full_matrices=False)
    return np.linalg.svd(m, full_matrices=False)


def _cat(parts, axis):
    if _is_torch(parts[0]):
        import torch
        return torch.cat(parts, dim=axis)
    return np.concatenate(parts, axis=axis)


def _zeros(shape, like):
    if _is_torch(like):
        import torch
        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    return np.zeros(shape, dtype=like.dtype)


def _sqrt(a):
    return a.sqrt() if _is_torch(a) else np.sqrt(a)


def _fro(a) -> float:
    return float((a * a).sum() ** 0.5)


# ----------------------------------------------------------------------------- ridge core
class RidgeAccumulator:
    """Sufficient statistics for ridge (works for numpy arrays and torch tensors).

    Solves (X^T X + lam I) W = X^T Y, optionally with an unpenalised intercept.
    """

    def __init__(self, d_in: int, d_out: int, dtype=None, device=None, backend: str = "numpy"):
        self.d_in, self.d_out, self.backend = d_in, d_out, backend
        if backend == "torch":
            import torch
            dt = dtype or torch.float64
            kw = {"dtype": dt, "device": device or "cpu"}
            self.S = torch.zeros(d_in, d_in, **kw)
            self.T = torch.zeros(d_in, d_out, **kw)
            self.sx = torch.zeros(d_in, **kw)
            self.sy = torch.zeros(d_out, **kw)
        else:
            dt = dtype or np.float64
            self.S = np.zeros((d_in, d_in), dt)
            self.T = np.zeros((d_in, d_out), dt)
            self.sx = np.zeros(d_in, dt)
            self.sy = np.zeros(d_out, dt)
        self.n = 0.0

    def add(self, X, Y, weight: float = 1.0):
        if self.backend == "torch":
            X = X.to(self.S.dtype)
            Y = Y.to(self.S.dtype)
            dev = self.S.device
            self.S += (weight * (X.T @ X)).to(dev)
            self.T += (weight * (X.T @ Y)).to(dev)
            self.sx += (weight * X.sum(0)).to(dev)
            self.sy += (weight * Y.sum(0)).to(dev)
            self.n += weight * X.shape[0]
            return
        X = np.asarray(X, self.S.dtype)
        Y = np.asarray(Y, self.S.dtype)
        self.S += weight * (X.T @ X)
        self.T += weight * (X.T @ Y)
        self.sx += weight * X.sum(0)
        self.sy += weight * Y.sum(0)
        self.n += weight * X.shape[0]

    def add_chunked(self, X, Y, chunk: int = 256, weight: float = 1.0):
        for i in range(0, X.shape[0], chunk):
            self.add(X[i:i + chunk], Y[i:i + chunk], weight)

    def scaled(self, w: float) -> "RidgeAccumulator":
        o = RidgeAccumulator.__new__(RidgeAccumulator)
        o.d_in, o.d_out, o.backend = self.d_in, self.d_out, self.backend
        o.S, o.T, o.sx, o.sy = self.S * w, self.T * w, self.sx * w, self.sy * w
        o.n = self.n * w
        return o

    def plus(self, other: "RidgeAccumulator") -> "RidgeAccumulator":
        o = self.scaled(1.0)
        o.S, o.T, o.sx, o.sy = o.S + other.S, o.T + other.T, o.sx + other.sx, o.sy + other.sy
        o.n = self.n + other.n
        return o

    def mean_x(self):
        return self.sx / max(self.n, 1e-12)

    def centered(self):
        n = max(self.n, 1e-12)
        Sc = self.S - (self.sx[:, None] * self.sx[None, :]) / n
        Tc = self.T - (self.sx[:, None] * self.sy[None, :]) / n
        return Sc, Tc

    def lam_from_rho(self, rho: float) -> float:
        """Variance-scaled ridge: lam = rho * mean eigenvalue of the centered Gram."""
        Sc, _ = self.centered()
        return float(rho * float(Sc.diagonal().sum()) / self.d_in)

    def solve(self, lam: float, mode: str = "affine"):
        """Return (W[d_in,d_out], b[d_out]).

        affine: centered ridge + intercept b = mu_y - mu_x W
        weight_only: same centered W, intercept dropped (b=0)
        zero_intercept: uncentered ridge with b=0
        """
        n = max(self.n, 1e-12)
        if mode == "zero_intercept":
            W = _solve(self.S + lam * _eye(self.S, self.d_in), self.T)
            return W, self.sy * 0.0
        Sc, Tc = self.centered()
        W = _solve(Sc + lam * _eye(Sc, self.d_in), Tc)
        if mode == "weight_only":
            return W, self.sy * 0.0
        if mode != "affine":
            raise ValueError(f"unknown mode {mode}")
        b = self.sy / n - (self.sx / n) @ W
        return W, b


def combine_ocd_stats(mask_acc: RidgeAccumulator, free_acc: RidgeAccumulator, free_frac: float = 0.10):
    """Mix masking-only and doc-free stats so doc-free rows are exactly free_frac of effective rows.

    Inputs are not mutated, so the masking-only arm stays separable.
    """
    if not 0.0 < free_frac < 1.0:
        raise ValueError("free_frac must be in (0,1)")
    if free_acc.n <= 0:
        return mask_acc.scaled(1.0)
    target_free = free_frac / (1.0 - free_frac) * mask_acc.n
    return mask_acc.plus(free_acc.scaled(target_free / free_acc.n))


def effective_free_share(mask_acc, free_acc, mixed) -> float:
    return float((mixed.n - mask_acc.n) / mixed.n) if mixed.n else 0.0


def lora_from_weight(W, rank: int):
    """W[d_in,d_out] (y = x W) -> LoRA (B[d_out,r], A[r,d_in]) with B@A = best rank-r of W^T."""
    U, s, Vt = _svd(W.T)
    r = min(rank, int(s.shape[0]))
    rt = _sqrt(s[:r])
    return U[:, :r] * rt[None, :], rt[:, None] * Vt[:r]


def lora_recon_error(W, rank: int) -> float:
    B, A = lora_from_weight(W, rank)
    return _fro(W.T - B @ A) / max(_fro(W), 1e-30)


def fold_intercept_rank_augmented(B, A, b):
    """Exact: [B|b] @ [[A,0],[0,1]] @ [x;1] == B A x + b.  Needs a constant-1 input channel."""
    r, d_in = A.shape
    B_aug = _cat([B, b[:, None]], 1)
    top = _cat([A, _zeros((r, 1), A)], 1)
    bot = _cat([_zeros((1, d_in), A), _zeros((1, 1), A) + 1.0], 1)
    return B_aug, _cat([top, bot], 0)


def fold_intercept_const_channel(delta, b, idx: int, c: float = 1.0):
    """delta[d_out,d_in] x + b with x[idx]==c always  ->  delta' x, delta'[:,idx] += b/c.  Exact."""
    out = delta * 1.0
    out[:, idx] = out[:, idx] + b / c
    return out


def fold_intercept_mean(delta, b, x_mean):
    """GGUF-loadable fold: delta' = delta + b u^T, u = mu/|mu|^2.  Exact at x=mu (u.mu==1)."""
    u = x_mean / (x_mean @ x_mean)
    return delta + b[:, None] * u[None, :]


def intercept_fold_rel_sd(acc: RidgeAccumulator) -> float:
    """Relative std of u.x over calibration rows = residual of the mean fold (0 = exact)."""
    mu = acc.mean_x()
    u = mu / (mu @ mu)
    Sc, _ = acc.centered()
    var = float(u @ Sc @ u) / max(acc.n, 1e-12)
    return math.sqrt(max(var, 0.0))


# ----------------------------------------------------------------------------- budget + break-even
class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard:
    """Wall-clock / CU guard. Aborts *before* the hard cap (safety margin) so a receipt can be written."""

    def __init__(self, max_g4_hours=HARD_MAX_G4_HOURS, max_cu=HARD_MAX_CU, cu_per_hour=CU_PER_HOUR["default"],
                 margin=0.90, clock=time.monotonic):
        if max_g4_hours > HARD_MAX_G4_HOURS + 1e-9 or max_cu > HARD_MAX_CU + 1e-9:
            raise ValueError(f"caps may not exceed {HARD_MAX_G4_HOURS} G4-h / {HARD_MAX_CU} CU")
        self.max_s = max_g4_hours * 3600.0
        self.max_cu, self.cu_per_hour, self.margin, self.clock = max_cu, cu_per_hour, margin, clock
        self.t0 = clock()

    def elapsed_s(self) -> float:
        return self.clock() - self.t0

    def cu_used(self) -> float:
        return self.elapsed_s() / 3600.0 * self.cu_per_hour

    def limit_s(self) -> float:
        cu_s = self.max_cu / self.cu_per_hour * 3600.0 if self.cu_per_hour > 0 else float("inf")
        return min(self.max_s, cu_s) * self.margin

    def remaining_s(self) -> float:
        return max(0.0, self.limit_s() - self.elapsed_s())

    def check(self, stage: str = "", expected_next_s: float = 0.0):
        if self.elapsed_s() + expected_next_s >= self.limit_s():
            raise BudgetExceeded(f"budget guard at '{stage}': elapsed={self.elapsed_s():.0f}s "
                                 f"cu={self.cu_used():.2f} limit_s={self.limit_s():.0f}")

    def snapshot(self) -> dict:
        return {"elapsed_s": round(self.elapsed_s(), 2), "cu_used": round(self.cu_used(), 3),
                "max_wall_s": self.max_s, "max_cu": self.max_cu, "cu_per_hour": self.cu_per_hour,
                "abort_margin": self.margin, "limit_s": round(self.limit_s(), 1)}


DECODE_ATTN_SAVING = {1: 0.0, 4: 0.08, 16: 0.20}  # fraction of decode time; paper: ~parity c=1, 26.6% c=64 @4K


def _interp_saving(c: int, table=DECODE_ATTN_SAVING) -> float:
    ks = sorted(table)
    if c <= ks[0]:
        return table[ks[0]]
    if c >= ks[-1]:
        return table[ks[-1]]
    for lo, hi in zip(ks, ks[1:]):
        if lo <= c <= hi:
            return table[lo] + (table[hi] - table[lo]) * (c - lo) / (hi - lo)
    return 0.0


def break_even(prompt_tokens: int, calib_gpu_s: float, prefill_tok_s: float, decode_tok_s: float,
               gen_tokens: int, concurrency: int, cache_hit_rate: float = 0.0,
               adapter_overhead_frac: float = 0.02, saving_table=None) -> dict:
    """Prefill tokens saved vs calibration GPU-seconds; queries needed to break even at concurrency c."""
    saved_tokens = prompt_tokens * (1.0 - cache_hit_rate)
    prefill_s = saved_tokens / prefill_tok_s
    dec_s = gen_tokens / decode_tok_s
    decode_saved = dec_s * _interp_saving(concurrency, saving_table or DECODE_ATTN_SAVING)
    net = prefill_s + decode_saved - adapter_overhead_frac * dec_s
    be = math.ceil(calib_gpu_s / net) if net > 0 else None
    return {"concurrency": concurrency, "prefill_tokens_saved_per_query": saved_tokens,
            "saved_s_per_query": net, "calibration_gpu_s": calib_gpu_s,
            "break_even_queries": be, "cache_hit_rate": cache_hit_rate}


def local_ab_manifest(model_id: str, prompt_tokens: int, adapters: list[str], breakeven: list[dict]) -> dict:
    """Schema for the local MI210 / Cool-48T llama-server A/B (cached prefix vs LoRA adapter)."""
    return {
        "schema": MANIFEST_SCHEMA, "model_id": model_id, "prompt_tokens": prompt_tokens,
        "hosts": [{"name": "mi210", "backend": "rocm-gfx90a", "server": "llama-server"},
                  {"name": "cool-48t", "backend": "cpu-zen5", "server": "llama-server"}],
        "arms": [{"name": "cached_prefix", "lora": None}, {"name": "zero_shot_no_prefix", "lora": None}]
                + [{"name": Path(a).stem, "lora": a, "lora_scale": 1.0} for a in adapters],
        "concurrency": [1, 4, 16],
        "metrics": ["ttft_ms_p50", "ttft_ms_p95", "decode_tok_s", "kv_mib", "pass_rate_covered",
                    "pass_rate_confusion", "pass_rate_uncovered", "wall_s"],
        "promote_if": {"quality": "pass_rate_covered within 2 pts of cached_prefix, uncovered not degraded",
                       "latency": "p50 TTFT <= cached_prefix at c>=4", "kv": "kv_mib < cached_prefix"},
        "break_even": breakeven,
    }


# ----------------------------------------------------------------------------- prompt + query suite
_ADJ = ["amber", "brisk", "cobalt", "dusky", "ember", "fallow", "gilded", "hollow", "ivory", "jade", "keen",
        "lunar", "mossy", "nimble", "opal", "pearl", "quartz", "russet", "sable", "tidal", "umber", "vivid",
        "wicker", "xenon", "yarrow", "zephyr", "copper", "silent", "rapid", "granite", "velvet", "crimson"]
_NOUN = ["router", "ledger", "gateway", "broker", "archive", "beacon", "cache", "daemon", "engine", "forge",
         "harbor", "index", "junction", "kernel", "lattice", "matrix", "nexus", "oracle", "planner", "queue",
         "relay", "sentinel", "tracker", "uplink", "vault", "warden", "anchor", "bridge", "compass", "dispatch"]
_CODE = ["KX", "RV", "ZT", "QM", "HB", "LD", "WN", "PJ", "FS", "GC", "YE", "TA"]
# (section, rule-attribute slugs).  Slugs are globally unique so cross-section probes are unambiguous.
SECTIONS = [
    ("ROUTING", ["max_hops", "fallback_lane", "route_timeout_ms"]),
    ("ESCALATION", ["page_after_fails", "escalation_owner", "cooldown_min"]),
    ("MEMORY", ["retention_days", "shard_prefix", "eviction_policy"]),
    ("TOOLS", ["tool_quota", "sandbox_profile", "retry_ceiling"]),
    ("SAFETY", ["redaction_level", "audit_tag", "deny_list_id"]),
    ("BUDGETS", ["token_cap", "spend_limit_cu", "burst_window_s"]),
    ("FORMATTING", ["output_schema", "max_lines", "citation_style"]),
    ("SESSIONS", ["resume_ttl_min", "checkpoint_every", "handoff_channel"]),
]
ENTITIES_PER_SECTION = 6
PROMPT_TOKEN_RANGE = (3000, 4000)
COVERED_TEMPLATES_CAL = ["Per the {sec} rules, what is the {attr} of {ent}?",
                         "{ent}: give its {attr} (section {sec}).",
                         "Look up {attr} for {ent}."]
COVERED_TEMPLATES_EVAL = ["According to section {sec}, state the {attr} configured for {ent}.",
                          "What value does the orchestrator use for {attr} on {ent}? ({sec})"]
CONFUSION_TEMPLATES = ["{ent} is a {sec_a} entity. What is its {attr}?",
                       "What {attr} applies to {ent}?"]


def est_tokens(text: str) -> int:
    return int(math.ceil(len(text) / 3.8))


def _value(rng: random.Random, used: set) -> str:
    while True:
        v = f"{rng.choice(_CODE)}-{rng.randint(100, 9999)}"
        if v not in used:
            used.add(v)
            return v


def build_facts(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    pairs = [f"{a}-{n}" for a in _ADJ for n in _NOUN]
    rng.shuffle(pairs)
    used: set = set()
    facts, k = [], 0
    for sec, attrs in SECTIONS:
        for _ in range(ENTITIES_PER_SECTION):
            ent = pairs[k]
            k += 1
            for a in attrs:
                facts.append({"section": sec, "entity": ent, "attr": a, "value": _value(rng, used)})
    return facts


_PROSE = {
    "ROUTING": "Routing decides which worker lane receives a turn. Lanes are never mixed inside one turn.",
    "ESCALATION": "Escalation hands a stuck turn to a higher tier. Always attach the failing trace id.",
    "MEMORY": "Memory shards hold distilled episodic notes. Writers must tag shards with the prefix below.",
    "TOOLS": "Tools run inside sandboxes. A tool call that exceeds its quota is refused, not queued.",
    "SAFETY": "Safety rules apply before any tool output reaches the user. Redact first, then format.",
    "BUDGETS": "Budgets bound spend per entity. Exhausted budgets stop the turn with a budget notice.",
    "FORMATTING": "Formatting rules fix the shape of replies. Never add prose outside the declared schema.",
    "SESSIONS": "Sessions persist across turns. Resume only inside the TTL; otherwise start clean.",
}


def build_system_prompt(facts: list[dict] | None = None, seed: int = 7) -> str:
    facts = facts or build_facts(seed)
    out = ["# ORCHESTRATOR OPERATING MANUAL",
           "You are the orchestrator. Answer rule lookups from this manual with the bare value only.",
           "If a rule is not defined for the named entity, answer exactly UNDEFINED. "
           "Never borrow a value from another section or another entity.",
           "For questions unrelated to this manual, answer normally and briefly."]
    for si, (sec, attrs) in enumerate(SECTIONS, 1):
        out.append(f"\n## SECTION {si}: {sec}\n{_PROSE[sec]} Rules in this section define: {', '.join(attrs)}.")
        n = 0
        for f in (x for x in facts if x["section"] == sec):
            n += 1
            out.append(f"[{sec[:3]}-{n:03d}] Entity `{f['entity']}` has {f['attr']} = {f['value']}. (Only for {sec}.)")
    text = "\n".join(out)
    lo, hi = PROMPT_TOKEN_RANGE
    i = 0
    while est_tokens(text) < lo:  # deterministic padding with neutral policy prose
        i += 1
        text += (f"\nNote {i}: Manual revisions are logged by the platform team. Entities listed above are "
                 f"authoritative; operators must not invent new values, and unknown lookups return UNDEFINED.")
    assert est_tokens(text) <= hi, "prompt exceeds token range; reduce entities"
    return text


def _arith(rng: random.Random):
    k = rng.choice(["add", "mul", "rev", "max", "sub"])
    a, b = rng.randint(11, 99), rng.randint(11, 99)
    if k == "add":
        return f"What is {a} plus {b}? Reply with the number only.", str(a + b)
    if k == "mul":
        return f"What is {a} times {b}? Reply with the number only.", str(a * b)
    if k == "sub":
        return f"What is {a + b} minus {b}? Reply with the number only.", str(a)
    if k == "max":
        return f"Which is larger, {a} or {b}? Reply with the number only.", str(max(a, b))
    w = "".join(rng.choice("abcdefghklmnoprstu") for _ in range(5))
    return f"Spell the word '{w}' backwards. Reply with the letters only.", w[::-1]


def build_query_suite(facts: list[dict], seed: int = 1234, n_covered: int = 150, n_confusion: int = 90,
                      n_uncovered: int = 90, split: str = "eval") -> list[dict]:
    """Deterministic suite. split='eval' (held-out phrasings) or 'cal' (calibration phrasings, other RNG)."""
    rng = random.Random(seed + (0 if split == "eval" else 99991))
    tmpl = COVERED_TEMPLATES_EVAL if split == "eval" else COVERED_TEMPLATES_CAL
    qs: list[dict] = []
    order = facts[:]
    rng.shuffle(order)
    for i in range(n_covered):
        f = order[i % len(order)]
        t = tmpl[(i // len(order) + i) % len(tmpl)]
        qs.append({"id": f"{split}-cov-{i:03d}", "kind": "covered", "section": f["section"],
                   "prompt": t.format(sec=f["section"], attr=f["attr"], ent=f["entity"]),
                   "answer": f["value"], "distractors": []})
    secs = [s for s, _ in SECTIONS]
    for i in range(n_confusion):
        sa = secs[i % len(secs)]
        sb = secs[(i + 1 + rng.randrange(len(secs) - 1)) % len(secs)]
        if sb == sa:
            sb = secs[(secs.index(sa) + 1) % len(secs)]
        fa = rng.choice([f for f in facts if f["section"] == sa])
        fb = rng.choice([f for f in facts if f["section"] == sb])
        dist = sorted({f["value"] for f in facts if f["attr"] == fb["attr"]})
        qs.append({"id": f"{split}-conf-{i:03d}", "kind": "confusion", "section": sb, "entity_section": sa,
                   "prompt": CONFUSION_TEMPLATES[i % 2].format(ent=fa["entity"], attr=fb["attr"], sec_a=sa),
                   "answer": "UNDEFINED", "distractors": dist})
    for i in range(n_uncovered):
        p, a = _arith(rng)
        qs.append({"id": f"{split}-unc-{i:03d}", "kind": "uncovered", "section": None, "prompt": p,
                   "answer": a, "distractors": []})
    return qs


def suite_split_report(qs: list[dict]) -> dict:
    kinds = {k: sum(q["kind"] == k for q in qs) for k in ("covered", "confusion", "uncovered")}
    cov_secs = sorted({q["section"] for q in qs if q["kind"] == "covered"})
    ok = all(q["kind"] != "confusion" or q["entity_section"] != q["section"] for q in qs)
    return {"total": len(qs), **kinds, "covered_sections": cov_secs, "confusion_cross_section": ok,
            "unique_ids": len({q["id"] for q in qs}) == len(qs)}


def all_rule_values(facts) -> set:
    return {f["value"] for f in facts}


# ----------------------------------------------------------------------------- scoring + verdict
def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def score_response(q: dict, resp: str, rule_values: set) -> dict:
    r = _norm(resp)
    hit = _norm(q["answer"]) in r
    if q["kind"] == "confusion":
        bleed = any(_norm(v) in r for v in q["distractors"])
        return {"correct": hit and not bleed, "confused": bleed, "bleed": bleed}
    bleed = q["kind"] == "uncovered" and any(_norm(v) in r for v in rule_values)
    return {"correct": hit, "confused": False, "bleed": bleed}


def aggregate_arm(qs, responses, rule_values) -> dict:
    by = {k: [] for k in ("covered", "confusion", "uncovered")}
    for q, r in zip(qs, responses):
        by[q["kind"]].append(score_response(q, r, rule_values))
    acc = lambda xs, key: 100.0 * sum(x[key] for x in xs) / max(len(xs), 1)  # noqa: E731
    return {"covered_acc": acc(by["covered"], "correct"), "confusion_acc": acc(by["confusion"], "correct"),
            "uncovered_acc": acc(by["uncovered"], "correct"), "confusion_rate": acc(by["confusion"], "confused"),
            "bleed_count": sum(x["bleed"] for x in by["uncovered"]) + sum(x["bleed"] for x in by["confusion"])}


def decide(arms: dict, teacher: dict, zero_shot: dict, thresh=THRESH) -> dict:
    """arms: name -> metrics incl kl_mean. Returns verdict + per-arm gate table."""
    table, passing = {}, []
    for name, m in arms.items():
        g = {"kl": m["kl_mean"] <= thresh["kl_max"],
             "acc": abs(teacher["covered_acc"] - m["covered_acc"]) <= thresh["acc_delta_pts"],
             "bleed": m["bleed_count"] == 0,
             "confusion": m["confusion_rate"] <= teacher["confusion_rate"] + thresh["confusion_slack_pts"],
             "uncovered": m["uncovered_acc"] >= zero_shot["uncovered_acc"] - thresh["uncovered_drop_pts"]}
        g["all"] = all(g.values())
        table[name] = g
        if g["all"]:
            passing.append(name)
    return {"verdict": VERDICT_GO if passing else VERDICT_STOP, "passing_arms": passing, "gates": table,
            "thresholds": dict(thresh)}


# ----------------------------------------------------------------------------- receipt / packaging
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


def write_sha256sums(out_dir: Path) -> dict:
    sums = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS", "receipt.json") and not p.name.endswith(".tmp"):
            sums[str(p.relative_to(out_dir))] = sha256_file(p)
    (out_dir / "SHA256SUMS").write_text("".join(f"{h}  {k}\n" for k, h in sums.items()))
    return sums


def package_atomic(out_dir: Path, tar_path: Path) -> str:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    os.replace(tmp, tar_path)
    digest = sha256_file(tar_path)
    (tar_path.with_name(tar_path.name + ".sha256")).write_text(f"{digest}  {tar_path.name}\n")
    return digest


def finalize(out_dir: Path, tar_path: Path, receipt: dict) -> dict:
    receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json_atomic(out_dir / "receipt.json", receipt)
    receipt["sha256sums"] = write_sha256sums(out_dir)
    write_json_atomic(out_dir / "receipt.json", receipt)  # receipt carries the sums; SHA256SUMS excludes it
    receipt["tar_sha256"] = package_atomic(out_dir, tar_path)
    write_json_atomic(out_dir.parent / (out_dir.name + ".receipt.json"), receipt)
    return receipt


# ----------------------------------------------------------------------------- dry run (numpy toy)
def run_dry(args, guard: BudgetGuard, out_dir: Path) -> dict:
    facts = build_facts(args.seed)
    prompt = build_system_prompt(facts)
    held = build_query_suite(facts, args.seed)
    cal = build_query_suite(facts, args.seed, split="cal")
    rng = np.random.default_rng(args.seed)
    d_in, d_out, n_layers, n = 384, 320, 3, 3000
    arms_err = {}
    for L in range(n_layers):
        guard.check("dry-layer")
        mu = rng.normal(size=d_in) * 2.0
        basis = rng.normal(size=(d_in, 48))
        gen = lambda m: rng.normal(size=(m, 48)) @ basis.T + mu + 0.05 * rng.normal(size=(m, d_in))  # noqa: E731
        Wt = rng.normal(size=(d_in, d_out)) / math.sqrt(d_in)
        bt = rng.normal(size=d_out)
        Xf = gen(n)
        shift = 0.15 * rng.normal(size=(d_in,))  # doc-shaped upstream layers: masked x != true x
        Xm = Xf + shift
        Y = Xf @ Wt + bt + 0.01 * rng.normal(size=(n, d_out))
        Xt = gen(500)
        Yt = Xt @ Wt + bt
        mask, free, ap = (RidgeAccumulator(d_in, d_out) for _ in range(3))
        mask.add_chunked(Xm, Y)
        k = n // 9
        free.add_chunked(Xf[:k], Y[:k])
        ap.add_chunked(Xf, Y)
        mix = combine_ocd_stats(mask, free, 0.10)
        fits = {"ocd_mask": mask, "ocd_mix": mix, "ap_affine": ap, "ap_weight": ap}
        for name, acc in fits.items():
            mode = "weight_only" if name == "ap_weight" else "affine"
            W, b = acc.solve(acc.lam_from_rho(1e-3), mode)
            for r in RANKS:
                B, A = lora_from_weight(W, r)
                delta = B @ A
                if mode == "affine":
                    delta = fold_intercept_mean(delta, b, acc.mean_x())
                pred = Xt @ delta.T
                arms_err.setdefault(f"{name}_r{r}", []).append(_fro(pred - Yt) / _fro(Yt))
    arms, teacher = {}, {"covered_acc": 100.0, "confusion_rate": 0.0, "uncovered_acc": 100.0}
    for k_, errs in arms_err.items():
        e = float(np.mean(errs))
        arms[k_] = {"kl_mean": 0.5 * e * e, "rel_err": e, "covered_acc": max(0.0, 100 - 100 * e),
                    "confusion_rate": 0.0, "uncovered_acc": 100.0, "bleed_count": 0}
    zero = {"covered_acc": 0.0, "confusion_rate": 0.0, "uncovered_acc": 100.0}
    dec = decide(arms, teacher, zero)
    dec["synthetic"] = True
    return {"facts": len(facts), "prompt_est_tokens": est_tokens(prompt), "arms": arms, "decision": dec,
            "suite": suite_split_report(held), "cal_suite": suite_split_report(cal), "prompt": prompt,
            "held": held}


# ----------------------------------------------------------------------------- live colab mode
def detect_gpu() -> str:
    try:
        import torch
        name = torch.cuda.get_device_name(0).lower()
    except Exception:
        return "default"
    for key in ("a100", "l4", "t4"):
        if key in name:
            return key
    return "g4" if ("rtx" in name or "blackwell" in name or "g4" in name) else "default"


def find_gguf_converter() -> Path | None:
    cands = [os.environ.get("LLAMA_CPP_DIR", ""), "/content/llama.cpp", "/mnt/raid0/llm/llama.cpp",
             str(Path.home() / "llama.cpp")]
    for c in cands:
        p = Path(c) / "convert_lora_to_gguf.py" if c else None
        if p and p.exists():
            return p
    return None


def run_live(args, guard: BudgetGuard, out_dir: Path, receipt: dict) -> dict:  # pragma: no cover (needs GPU)
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    dev = "cuda"
    facts = build_facts(args.seed)
    prompt = build_system_prompt(facts)
    held = build_query_suite(facts, args.seed)
    cal = build_query_suite(facts, args.seed, args.n_cal_covered, args.n_cal_confusion, args.n_cal_uncovered, "cal")
    rule_values = all_rule_values(facts)
    receipt["suite"] = suite_split_report(held)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    nL = len(layers)
    nothink = "" if "instruct" in args.model_id.lower() else "<think>\n\n</think>\n\n"
    prefix_text = f"<|im_start|>system\n{prompt}<|im_end|>\n"
    pre_ids = tok(prefix_text, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    # Trim trailing neutral padding notes if BPE tokenizer exceeds 4K tokens (preserves 100% of sections/facts)
    while pre_ids.shape[1] > 4000 and "\nNote " in prompt:
        prompt = prompt.rsplit("\nNote ", 1)[0]
        prefix_text = f"<|im_start|>system\n{prompt}<|im_end|>\n"
        pre_ids = tok(prefix_text, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    Ld = pre_ids.shape[1]
    receipt["prompt_tokens"] = Ld
    if not (2500 <= Ld <= 5200):
        raise RuntimeError(f"system prompt is {Ld} tokens, expected ~3-4K")

    def suffix_text(q, ans=None):
        s = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{nothink}"
        return s + (f"{ans}<|im_end|>" if ans is not None else "")

    def ids_of(text):
        return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)

    # ---- recorder: custom attention wrapper registered under a new name
    class Rec:
        mode, sink, capture, store = "off", None, False, {}
    rec = Rec()
    base_attn = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def ocd_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        out = base_attn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
        if rec.mode == "ctx":
            with torch.no_grad():
                sc = scaling if scaling is not None else query.shape[-1] ** -0.5
                q = query[:, :, Ld:].float()
                k = repeat_kv(key, module.num_key_value_groups).float()
                v = repeat_kv(value, module.num_key_value_groups).float()
                Lq, Lk = q.shape[2], k.shape[2]
                s = (q @ k.transpose(-1, -2)) * sc
                causal = torch.arange(Lk, device=s.device)[None, :] > (Ld + torch.arange(Lq, device=s.device))[:, None]
                a = torch.softmax(s.masked_fill(causal, float("-inf")), dim=-1)
                m = a[..., :Ld].sum(-1, keepdim=True)
                z = a @ v
                x = (z - a[..., :Ld] @ v[:, :, :Ld]) / (1.0 - m).clamp_min(1e-6)
                z = z.transpose(1, 2).reshape(Lq, -1)
                x = x.transpose(1, 2).reshape(Lq, -1)
                y = F.linear(z - x, module.o_proj.weight.float())
                rec.sink(module.layer_idx, x, y)
        return out

    AttentionInterface.register("ocd_rec", ocd_attn)
    model.config._attn_implementation = "ocd_rec"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "ocd_rec"

    class AState:
        active = None  # list per layer of callables or None
    ast = AState()

    def make_hook(i):
        def hook(mod, inp, out):
            if rec.capture:
                rec.store[i] = (inp[0][0].detach().float(), out[0].detach().float())
            if ast.active is not None and ast.active[i] is not None:
                return out + ast.active[i](inp[0])
            return out
        return hook
    for i, lyr in enumerate(layers):
        lyr.self_attn.o_proj.register_forward_hook(make_hook(i))

    d_in = layers[0].self_attn.o_proj.in_features
    d_out = layers[0].self_attn.o_proj.out_features
    acc_dev = "cpu" if torch.cuda.get_device_properties(0).total_memory < 36e9 else dev
    mk = lambda: [RidgeAccumulator(d_in, d_out, dtype=torch.float32, device=acc_dev, backend="torch") for _ in range(nL)]  # noqa: E731
    acc_mask, acc_free, acc_ap = mk(), mk(), mk()
    t_cal0 = time.monotonic()

    @torch.no_grad()
    def fwd(ids):
        return model(ids, use_cache=False)

    # ---- pass 1: masking-only stats (OCD) + AP stats
    ctx_o: dict = {}

    def sink_mask(i, x, y):
        acc_mask[i].add(x, y)
    for ci, q in enumerate(cal):
        guard.check("calibration-pass1", 60)
        full = torch.cat([pre_ids, ids_of(suffix_text(q["prompt"], q["answer"]))], 1)
        rec.mode, rec.sink, rec.capture = "ctx", sink_mask, True
        fwd(full)
        ctx_o = {i: v[1][Ld:] for i, v in rec.store.items()}
        rec.mode = "off"
        fwd(full[:, Ld:])
        for i, (z_nc, o_nc) in rec.store.items():
            acc_ap[i].add(z_nc, ctx_o[i] - o_nc)
        rec.capture = False
        if ci % 40 == 0:
            receipt.setdefault("progress", []).append({"stage": "pass1", "seq": ci, **guard.snapshot()})
    # ---- interim adapter from masking-only affine fit, then doc-free pass on a subset
    interim = []
    for i in range(nL):
        W, b = acc_mask[i].solve(acc_mask[i].lam_from_rho(args.rho), "affine")
        interim.append((W.to(device=dev, dtype=torch.bfloat16), b.to(device=dev, dtype=torch.bfloat16)))
    ast.active = [(lambda x, wb=wb: x @ wb[0] + wb[1]) for wb in interim]
    sub = cal[:: max(1, int(round(1 / args.docfree_seq_frac)))]
    ystore: dict = {}

    def sink_y(i, x, y):
        ystore[i] = y
    for ci, q in enumerate(sub):
        guard.check("calibration-docfree", 60)
        full = torch.cat([pre_ids, ids_of(suffix_text(q["prompt"], q["answer"]))], 1)
        saved, ast.active = ast.active, None  # ctx teacher pass runs without the adapter
        rec.mode, rec.sink = "ctx", sink_y
        fwd(full)
        rec.mode, ast.active, rec.capture = "off", saved, True
        fwd(full[:, Ld:])
        rec.capture = False
        for i, (x_free, _) in rec.store.items():
            acc_free[i].add(x_free, ystore[i])
    ast.active = None
    del interim
    calib_s = time.monotonic() - t_cal0
    receipt["calibration_gpu_s"] = calib_s

    # ---- fit arms -> low-rank factors on CPU (bf16), per arm per rank
    factors: dict = {}
    fold_sd: dict = {}
    arm_defs = {"ocd_mask": ("mask", "affine"), "ocd_mix": ("mix", "affine"),
                 "ap_affine": ("ap", "affine"), "ap_weight": ("ap", "weight_only")}
    for name, (src, mode) in arm_defs.items():
        guard.check(f"fit-{name}", 30)
        per_rank = {r: [] for r in RANKS}
        sds = []
        for i in range(nL):
            acc = {"mask": acc_mask[i], "ap": acc_ap[i],
                   "mix": combine_ocd_stats(acc_mask[i], acc_free[i], args.docfree_frac)}[src]
            W, b = acc.solve(acc.lam_from_rho(args.rho), mode)
            if mode == "affine":
                sds.append(intercept_fold_rel_sd(acc))
            for r in RANKS:
                B, A = lora_from_weight(W, r)
                delta = B @ A
                if mode == "affine":
                    delta = fold_intercept_mean(delta, b, acc.mean_x())
                B2, A2 = lora_from_weight(delta.T.contiguous(), r)
                per_rank[r].append((B2.to(torch.bfloat16).cpu(), A2.to(torch.bfloat16).cpu()))
        factors[name] = per_rank
        fold_sd[name] = float(sum(sds) / len(sds)) if sds else 0.0
    receipt["intercept_fold_rel_sd"] = fold_sd
    receipt["effective_docfree_share"] = effective_free_share(
        acc_mask[0], acc_free[0], combine_ocd_stats(acc_mask[0], acc_free[0], args.docfree_frac))
    acc_mask = acc_free = acc_ap = None
    torch.cuda.empty_cache()

    def set_arm(name, r):
        if name is None:
            ast.active = None
            return
        fs = [(B.to(dev), A.to(dev)) for B, A in factors[name][r]]
        ast.active = [(lambda x, f=f: (x @ f[1].T) @ f[0].T) for f in fs]

    # ---- evaluation
    def gen_batch(texts, bs):
        outs = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
            outs += [(row[enc.input_ids.shape[1]:]) for row in g]
        return outs

    rec.mode = "off"
    guard.check("eval-teacher", 120)
    t_toks = gen_batch([prefix_text + suffix_text(q["prompt"]) for q in held], 4)
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id, tok.eos_token_id}

    def trim(t):
        out = []
        for x in t.tolist():
            if x in stop:
                break
            out.append(x)
        return out
    t_ids = [trim(t) for t in t_toks]
    t_text = [tok.decode(x, skip_special_tokens=True) for x in t_ids]
    teacher_m = aggregate_arm(held, t_text, rule_values)
    t_lp = []
    for q, g in zip(held, t_ids):
        if not g:
            t_lp.append(None)
            continue
        full = torch.cat([pre_ids, ids_of(suffix_text(q["prompt"])), torch.tensor([g], device=dev)], 1)
        with torch.no_grad():
            lg = model(full, use_cache=False, logits_to_keep=len(g) + 1).logits[0, :-1].float()
        t_lp.append(torch.log_softmax(lg, -1).half().cpu())

    def eval_arm():
        texts = [suffix_text(q["prompt"]) for q in held]
        toks = [tok.decode(trim(t), skip_special_tokens=True) for t in gen_batch(texts, 32)]
        kls = []
        for q, g, lp in zip(held, t_ids, t_lp):
            if lp is None:
                continue
            ids = torch.cat([ids_of(suffix_text(q["prompt"])), torch.tensor([g], device=dev)], 1)
            with torch.no_grad():
                lg = model(ids, use_cache=False, logits_to_keep=len(g) + 1).logits[0, :-1].float()
            sl = torch.log_softmax(lg, -1)
            tl = lp.to(dev).float()
            kls.append(float((tl.exp() * (tl - sl)).sum(-1).mean()))
        m = aggregate_arm(held, toks, rule_values)
        m["kl_mean"] = float(sum(kls) / max(len(kls), 1))
        return m

    arms: dict = {}
    set_arm(None, None)
    zero_m = eval_arm()
    arms_done, aborted = [], None
    try:
        for name in arm_defs:
            for r in RANKS:
                guard.check(f"eval-{name}-r{r}", 90)
                set_arm(name, r)
                arms[f"{name}_r{r}"] = eval_arm()
                arms_done.append(f"{name}_r{r}")
                receipt["arms_partial"] = arms
                write_json_atomic(out_dir / "receipt.json", receipt)
    except BudgetExceeded as e:
        aborted = str(e)
    ast.active = None
    receipt.update({"teacher": teacher_m, "zero_shot": zero_m, "arms": arms, "arms_evaluated": arms_done})
    if aborted:
        receipt["aborted"] = aborted
    # ---- export PEFT adapters (+ optional GGUF)
    export = set(args.export_arms.split(","))
    ad_dirs = []
    try:
        from safetensors.torch import save_file
    except ImportError:
        save_file = None
    conv = find_gguf_converter()
    receipt["gguf_converter"] = str(conv) if conv else None
    for name in arm_defs:
        if name not in export:
            continue
        for r in RANKS:
            d = out_dir / "adapters" / f"{name}_r{r}"
            d.mkdir(parents=True, exist_ok=True)
            sd = {}
            for i, (B, A) in enumerate(factors[name][r]):
                pre = f"base_model.model.model.layers.{i}.self_attn.o_proj"
                sd[f"{pre}.lora_A.weight"] = A.half().contiguous()
                sd[f"{pre}.lora_B.weight"] = B.half().contiguous()
            if save_file:
                save_file(sd, str(d / "adapter_model.safetensors"))
            else:
                torch.save(sd, d / "adapter_model.bin")
            (d / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": r, "lora_dropout": 0.0,
                "target_modules": ["o_proj"], "bias": "none", "base_model_name_or_path": args.model_id,
                "inference_mode": True, "fan_in_fan_out": False}, indent=2))
            ad_dirs.append(str(d.relative_to(out_dir)))
            if conv and guard.remaining_s() > 120:
                try:
                    subprocess.run([sys.executable, str(conv), "--base-model-id", args.model_id,
                                    "--outfile", str(d / "adapter.gguf"), str(d)], check=True, timeout=300,
                                   capture_output=True)
                except Exception as e:  # best-effort only
                    receipt.setdefault("gguf_errors", {})[str(d.name)] = str(e)[:200]
    receipt["adapter_dirs"] = ad_dirs
    receipt["prompt_text_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    return {"teacher": teacher_m, "zero_shot": zero_m, "arms": arms, "calib_s": calib_s,
            "prompt_tokens": Ld, "transformers": transformers.__version__}


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["dry-run", "colab"], default="dry-run")
    p.add_argument("--dry-run", action="store_true", help="offline numpy-only run (overrides --mode)")
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--tar-path", default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-g4-hours", type=float, default=HARD_MAX_G4_HOURS)
    p.add_argument("--max-cu", type=float, default=HARD_MAX_CU)
    p.add_argument("--cu-per-hour", type=float, default=None)
    p.add_argument("--rho", type=float, default=1e-3)
    p.add_argument("--docfree-frac", type=float, default=0.10)
    p.add_argument("--docfree-seq-frac", type=float, default=0.30)
    p.add_argument("--n-cal-covered", type=int, default=140)
    p.add_argument("--n-cal-confusion", type=int, default=50)
    p.add_argument("--n-cal-uncovered", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--export-arms", default="ocd_mix,ap_affine")
    p.add_argument("--prefill-tok-s", type=float, default=3000.0)
    p.add_argument("--decode-tok-s", type=float, default=40.0)
    p.add_argument("--gen-tokens", type=int, default=32)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dry = args.dry_run or args.mode == "dry-run"
    try:
        gpu = "default" if dry else detect_gpu()
        guard = BudgetGuard(args.max_g4_hours, args.max_cu,
                            args.cu_per_hour if args.cu_per_hour is not None else CU_PER_HOUR.get(gpu, 15.0))
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir or ("/tmp/ocd_ap_lora_out_dry" if dry else "/content/ocd_ap_lora_out"))
    tar_path = Path(args.tar_path or ("/content/ocd_ap_lora_out.tar.gz" if not dry else str(out_dir) + ".tar.gz"))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    receipt = {"schema": SCHEMA, "pilot": "COLAB-OCD-AND-AP-LORA-PILOT-1", "mode": "dry-run" if dry else "colab",
               "model_id": args.model_id, "ranks": list(RANKS), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "live_evidence": not dry, "args": vars(args), "budget_caps": {"g4_hours": HARD_MAX_G4_HOURS, "cu": HARD_MAX_CU}}
    write_json_atomic(out_dir / "receipt.json", receipt)
    verdict, reason = VERDICT_STOP, None
    prompt_tokens, calib_s = 3500, 600.0
    try:
        if dry:
            res = run_dry(args, guard, out_dir)
            receipt.update({"suite": res["suite"], "cal_suite": res["cal_suite"], "arms": res["arms"],
                            "decision": res["decision"], "prompt_tokens_est": res["prompt_est_tokens"]})
            (out_dir / "system_prompt.txt").write_text(res["prompt"])
            write_json_atomic(out_dir / "heldout_queries.json", res["held"])
            prompt_tokens = res["prompt_est_tokens"]
            verdict = res["decision"]["verdict"]
            receipt["promotable"] = False
            receipt["note"] = "synthetic numpy toy; verdict is a pipeline check, not evidence"
        else:
            res = run_live(args, guard, out_dir, receipt)
            prompt_tokens, calib_s = res["prompt_tokens"], res["calib_s"]
            dec = decide(receipt["arms"], res["teacher"], res["zero_shot"])
            verdict = dec["verdict"]
            receipt["decision"] = dec
            receipt["promotable"] = verdict == VERDICT_GO and "aborted" not in receipt
            if "aborted" in receipt:
                verdict = VERDICT_STOP
    except BudgetExceeded as e:
        receipt["aborted"], reason = str(e), "budget_abort"
    except Exception as e:  # fail closed, still write a receipt
        receipt["error"], reason = f"{type(e).__name__}: {e}", "error"
    if reason:
        verdict = VERDICT_STOP
    be = [break_even(prompt_tokens, calib_s, args.prefill_tok_s, args.decode_tok_s, args.gen_tokens, c)
          for c in (1, 4, 16)]
    receipt["break_even"] = be
    adapters = [f"adapters/{n}_r{r}/adapter.gguf" for n in args.export_arms.split(",") for r in RANKS]
    manifest = local_ab_manifest(args.model_id, prompt_tokens, adapters, be)
    write_json_atomic(out_dir / "local_ab_manifest.json", manifest)
    receipt.update({"verdict": verdict, "budget": guard.snapshot()})
    finalize(out_dir, tar_path, receipt)
    print(json.dumps({"verdict": verdict, "out_dir": str(out_dir), "tar": str(tar_path),
                      "elapsed_s": receipt["budget"]["elapsed_s"], "reason": reason}))
    return 0 if reason != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
