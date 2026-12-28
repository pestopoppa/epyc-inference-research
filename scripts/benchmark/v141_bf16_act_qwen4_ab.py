#!/usr/bin/env python3
"""V141-BF16-ACT-QWEN4-GFX90A-AB-1: single-MI210 (gfx90a) ABBA + full-vocab FP64 KL runner.

Identities (spec: research/deep-dives/intake-20261228-dec28/k0_tundra_bf16.md, intake-4894):
  ref_v14   sealed v14 binary (integration sanity arm, not part of paired statistics)
  cand_f32  experimental candidate, --act-type omitted / f32   (ABBA arm A)
  cand_bf16 experimental candidate, --act-type bf16            (ABBA arm B)

Contracts enforced here:
  * The BF16 arm aborts unless ``llama_context::resolve_act_type`` logs
    ``resolve_act_type: act_type = bf16`` with no fallback line and a gfx90a device line
    (no silent F32 fallback).
  * Negative fallback matrix: every case must fall back to f32 with its declared reason;
    a case resolving bf16 is a contract failure.
  * Full-vocab KL D_KL(p_F32 || p_BF16) in nats via FP64 log-sum-exp; streaming evaluation aborts on
    the first chunk breaching max KL or containing a nonfinite value; mean/p95 checked at the end.
  * Balanced ABBA blocks (A,B,B,A) paired per (cell, block); Student-t 95% CI; gates: cold-prefill
    gain >= 5% with positive CI lower bound, decode regression <= 2%.

Pure stdlib + numpy.  ``--dry-run`` prints the plan JSON and executes nothing; ``--self-test`` runs
offline synthetic checks.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

TASK_ID = "V141-BF16-ACT-QWEN4-GFX90A-AB-1"
SPEC = "research/deep-dives/intake-20261228-dec28/k0_tundra_bf16.md#intake-4894"

DEFAULT_REF_BIN = Path("/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-bench")
DEFAULT_CAND_BIN = Path("/mnt/raid0/llm/builds/v14.1-bf16-act-qwen4-hip/bin/llama-bench")
DEFAULT_CAND_SRC = Path("/mnt/raid0/llm/builds/v14.1-bf16-act-qwen4-src")
DEFAULT_REF_SRC = Path("/mnt/raid0/llm/llama.cpp")
DEFAULT_MODEL = Path("/mnt/raid0/llm/models/Qwen4-IQ3_XXS.gguf")
DEFAULT_UNSUPPORTED_ARCH_MODEL = Path("/mnt/raid0/llm/models/Qwen2.5-0.5B-Instruct-f16.gguf")
DEFAULT_OUT = Path("/mnt/raid0/llm/tmp/v141_bf16_act_qwen4/V141-BF16-ACT-QWEN4-GFX90A-AB-1.json")

# ----------------------------------------------------------------------------------------------- gates
KL_MEAN_MAX = 0.005
KL_P95_MAX = 0.02
KL_MAX_MAX = 0.10
PREFILL_GAIN_MIN = 0.05
DECODE_REGRESSION_MAX = 0.02
EARLY_STOP_PREFILL_LOSS = 0.05

GATES = {
    "kl_mean_nats_max": KL_MEAN_MAX,
    "kl_p95_nats_max": KL_P95_MAX,
    "kl_max_nats_max": KL_MAX_MAX,
    "kl_nonfinite_allowed": 0,
    "prefill_gain_min": PREFILL_GAIN_MIN,
    "prefill_gain_ci95_lower_must_be_positive": True,
    "decode_regression_max": DECODE_REGRESSION_MAX,
    "early_stop_prefill_loss_after_first_block": EARLY_STOP_PREFILL_LOSS,
}

# ------------------------------------------------------------------------------------------------ grid
GRID_PROMPTS = (2048, 8192)
GRID_DECODE = 256
GRID_NP = (1, 4)
GRID_UBATCH = (128, 512)
ABBA_ORDER = ("A", "B", "B", "A")
ARM_OF = {"A": "cand_f32", "B": "cand_bf16"}


class RunnerAbort(RuntimeError):
    """Hard stop (invalid output, resolver contract violation, missing device...)."""


class ResolverAbort(RunnerAbort):
    """BF16 arm did not provably resolve to bf16."""


class KLBreach(RunnerAbort):
    """Quality budget breached (max/nonfinite immediately; mean/p95 at finalize)."""


# ====================================================================================== resolver parser
_RE_FALLBACK = re.compile(
    r"resolve_act_type:\s*act_type\s*=\s*(?P<req>\w+)\s+is not used,\s*(?P<reason>.+?)\s+-\s+using\s+(?P<eff>\w+)\s*$"
)
_RE_SUCCESS = re.compile(r"resolve_act_type:\s*act_type\s*=\s*(?P<eff>\w+)\s*$")
_RE_DEVICE = re.compile(r"Device\s+(?P<idx>\d+):\s*(?P<desc>.*)$")
_RE_GFX = re.compile(r"\bgfx[0-9a-f]+\b")


@dataclass
class ResolverResult:
    resolved_type: str | None  # effective type ("bf16"/"f32") or None if no resolver line
    reason: str | None  # fallback reason, None on success
    requested_type: str | None = None
    n_success_lines: int = 0
    n_fallback_lines: int = 0
    devices: list[str] = field(default_factory=list)
    gfx_archs: list[str] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return self.n_fallback_lines > 0

    @property
    def has_gfx90a(self) -> bool:
        return "gfx90a" in self.gfx_archs


def parse_resolver_log(text: str) -> ResolverResult:
    """Parse ``resolve_act_type`` lines and ggml_cuda_init device lines from llama.cpp stderr.

    Any fallback line wins over success lines (re-reservation may flip the outcome; a fallback anywhere
    means the BF16 timing cell is not a BF16 result).  Otherwise the last success line is the result.
    """
    res = ResolverResult(resolved_type=None, reason=None)
    last_success: str | None = None
    first_fallback: tuple[str, str, str] | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        m = _RE_FALLBACK.search(line)
        if m:
            res.n_fallback_lines += 1
            if first_fallback is None:
                first_fallback = (m.group("req"), m.group("reason").strip(), m.group("eff"))
            continue
        m = _RE_SUCCESS.search(line)
        if m:
            res.n_success_lines += 1
            last_success = m.group("eff")
            continue
        m = _RE_DEVICE.search(line)
        if m:
            res.devices.append(line.strip())
            res.gfx_archs.extend(_RE_GFX.findall(m.group("desc")))
    if first_fallback is not None:
        res.requested_type, res.reason, res.resolved_type = first_fallback
    elif last_success is not None:
        res.resolved_type = last_success
        res.requested_type = last_success
    return res


def require_bf16(text: str, *, require_gfx90a: bool = True) -> ResolverResult:
    """Abort unless the log proves an effective BF16 graph on gfx90a (no silent F32 fallback)."""
    res = parse_resolver_log(text)
    if res.fell_back:
        raise ResolverAbort(f"BF16 arm fell back to {res.resolved_type}: {res.reason}")
    if res.n_success_lines == 0:
        raise ResolverAbort("no 'resolve_act_type: act_type = bf16' line in log (silent fallback?)")
    if res.resolved_type != "bf16":
        raise ResolverAbort(f"resolver reported act_type = {res.resolved_type}, expected bf16")
    if require_gfx90a and not res.has_gfx90a:
        raise ResolverAbort(f"no gfx90a device line in log (devices={res.devices})")
    return res


# ================================================================================ negative fallback matrix
@dataclass(frozen=True)
class FallbackCase:
    name: str
    extra_args: tuple[str, ...]
    reason_substring: str  # literal, or regex if is_regex
    is_regex: bool = False
    binary: str = "probe"  # "probe" | "eval_callback"
    model: str = "main"  # "main" | "unsupported_arch"
    requires: str | None = None  # CLI artifact the case needs (e.g. lora)


def fallback_cases(lora_path: str | None = None, moe_cache_args: tuple[str, ...] = ("--moe-cache-mib", "1024")) -> list[FallbackCase]:
    return [
        FallbackCase("tensor_split", ("-sm", "tensor"), "the tensor split mode is not supported"),
        FallbackCase("lora", ("--lora", lora_path or "<LORA_PATH>"), "LoRA adapters are not supported", requires="lora"),
        FallbackCase("moe_cache", tuple(moe_cache_args), "the MoE cache is not supported"),
        FallbackCase("eval_callback", (), "eval callbacks are not supported", binary="eval_callback"),
        FallbackCase("cpu_layer", ("-ngl", "0"), r"layer \d+ is on the CPU", is_regex=True),
        FallbackCase("kv_not_offloaded", ("-nkvo",), "the KV cache must be offloaded"),
        FallbackCase("unsupported_arch", (), "the model architecture is not supported", model="unsupported_arch"),
    ]


def check_fallback_case(case: FallbackCase, log_text: str) -> dict:
    """Contract: case must fall back to f32 with its reason. Resolving bf16 is a contract failure."""
    res = parse_resolver_log(log_text)
    out = {"case": case.name, "resolved_type": res.resolved_type, "reason": res.reason, "pass": False}
    if res.resolved_type == "bf16" and not res.fell_back:
        out["failure"] = "contract_failure_resolved_bf16"
        return out
    if not res.fell_back:
        out["failure"] = "no_fallback_line"
        return out
    if res.resolved_type != "f32":
        out["failure"] = f"fallback_to_{res.resolved_type}_not_f32"
        return out
    reason = res.reason or ""
    hit = re.search(case.reason_substring, reason) if case.is_regex else case.reason_substring in reason
    if not hit:
        out["failure"] = f"reason_mismatch: expected {case.reason_substring!r}"
        return out
    out["pass"] = True
    return out


def evaluate_fallback_matrix(results: list[dict], cases: list[FallbackCase]) -> dict:
    by_name = {r["case"]: r for r in results}
    missing = [c.name for c in cases if c.name not in by_name]
    failed = [r["case"] for r in results if not r.get("pass") and not r.get("skipped")]
    skipped = [r["case"] for r in results if r.get("skipped")]
    contract_failures = [r["case"] for r in results if r.get("failure") == "contract_failure_resolved_bf16"]
    return {
        "complete": not missing and not skipped,
        "pass": not missing and not skipped and not failed,
        "failed": failed,
        "skipped": skipped,
        "missing": missing,
        "contract_failures": contract_failures,
    }


# ========================================================================================== FP64 KL
def log_softmax_fp64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    lse = np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
    return z - lse


def kl_per_position(logits_p: np.ndarray, logits_q: np.ndarray) -> np.ndarray:
    """D_KL(p || q) in nats per row, FP64 log-sum-exp normalisation; p = F32 reference, q = BF16."""
    lp = log_softmax_fp64(logits_p)
    lq = log_softmax_fp64(logits_q)
    with np.errstate(invalid="ignore", over="ignore"):
        return np.sum(np.exp(lp) * (lp - lq), axis=-1)


def _p95(values: np.ndarray) -> float:
    return float(np.percentile(values, 95.0, method="linear")) if values.size else float("nan")


@dataclass
class KLReport:
    n_positions: int
    mean: float
    p95: float
    max: float
    n_nonfinite: int
    top1_changes: int
    gates: dict
    passed: bool
    breaches: list[str]


class StreamingKL:
    """Chunked evaluator: raise KLBreach on the first chunk breaching max/nonfinite; mean/p95 at end."""

    def __init__(self, mean_max: float = KL_MEAN_MAX, p95_max: float = KL_P95_MAX, max_max: float = KL_MAX_MAX):
        self.mean_max, self.p95_max, self.max_max = mean_max, p95_max, max_max
        self._kl: list[np.ndarray] = []
        self.n_positions = 0
        self.top1_changes = 0
        self.chunks = 0

    def update(self, chunk_p: np.ndarray, chunk_q: np.ndarray) -> np.ndarray:
        p = np.asarray(chunk_p)
        q = np.asarray(chunk_q)
        if p.ndim != 2 or p.shape != q.shape:
            raise RunnerAbort(f"logit chunk shape mismatch: {p.shape} vs {q.shape}")
        start = self.n_positions
        self.chunks += 1
        bad_p = ~np.isfinite(p).all(axis=-1)
        bad_q = ~np.isfinite(q).all(axis=-1)
        if bad_p.any() or bad_q.any():
            pos = start + int(np.flatnonzero(bad_p | bad_q)[0])
            raise KLBreach(f"nonfinite logits at position {pos} (chunk {self.chunks}, side={'p' if bad_p.any() else 'q'})")
        kl = kl_per_position(p, q)
        nf = ~np.isfinite(kl)
        if nf.any():
            raise KLBreach(f"nonfinite KL at position {start + int(np.flatnonzero(nf)[0])} (chunk {self.chunks})")
        cmax = float(kl.max()) if kl.size else 0.0
        if cmax > self.max_max:
            raise KLBreach(
                f"max KL {cmax:.6g} > {self.max_max} at position {start + int(np.argmax(kl))} (chunk {self.chunks})"
            )
        self.top1_changes += int(np.count_nonzero(np.argmax(p, axis=-1) != np.argmax(q, axis=-1)))
        self._kl.append(kl)
        self.n_positions += kl.shape[0]
        return kl

    def values(self) -> np.ndarray:
        return np.concatenate(self._kl) if self._kl else np.zeros(0, dtype=np.float64)

    def finalize(self, raise_on_fail: bool = True) -> KLReport:
        v = self.values()
        mean = float(v.mean()) if v.size else float("nan")
        p95 = _p95(v)
        mx = float(v.max()) if v.size else float("nan")
        breaches = []
        if v.size == 0:
            breaches.append("no positions evaluated")
        if not mean <= self.mean_max:
            breaches.append(f"mean KL {mean:.6g} > {self.mean_max}")
        if not p95 <= self.p95_max:
            breaches.append(f"p95 KL {p95:.6g} > {self.p95_max}")
        if not mx <= self.max_max:
            breaches.append(f"max KL {mx:.6g} > {self.max_max}")
        rep = KLReport(
            n_positions=int(v.size), mean=mean, p95=p95, max=mx, n_nonfinite=0, top1_changes=self.top1_changes,
            gates={"mean_max": self.mean_max, "p95_max": self.p95_max, "max_max": self.max_max},
            passed=not breaches, breaches=breaches,
        )
        if breaches and raise_on_fail:
            raise KLBreach("; ".join(breaches))
        return rep


def kl_from_arrays(logits_f32: np.ndarray, logits_bf16: np.ndarray, chunk_rows: int = 256,
                   raise_on_fail: bool = True) -> KLReport:
    a, b = np.asarray(logits_f32), np.asarray(logits_bf16)
    if a.shape != b.shape or a.ndim != 2:
        raise RunnerAbort(f"logit arrays must be identical [n_pos, n_vocab]: {a.shape} vs {b.shape}")
    s = StreamingKL()
    for i in range(0, a.shape[0], max(1, chunk_rows)):
        s.update(a[i:i + chunk_rows], b[i:i + chunk_rows])
    return s.finalize(raise_on_fail=raise_on_fail)


def kl_from_npy(path_f32: Path, path_bf16: Path, chunk_rows: int = 256) -> KLReport:
    a = np.load(path_f32, mmap_mode="r")
    b = np.load(path_bf16, mmap_mode="r")
    for name, arr in (("f32", a), ("bf16", b)):
        if arr.dtype != np.float32:
            raise RunnerAbort(f"{name} logits dump must be float32 (exported interface), got {arr.dtype}")
    return kl_from_arrays(a, b, chunk_rows=chunk_rows)


# =================================================================================== ABBA + statistics
# two-sided 95% Student t critical values, df = 1..30
_T975 = (
    12.7062047, 4.3026527, 3.1824463, 2.7764451, 2.5705818, 2.4469119, 2.3646243, 2.3060041, 2.2621572,
    2.2281389, 2.2009852, 2.1788128, 2.1603687, 2.1447867, 2.1314495, 2.1199053, 2.1098155, 2.1009220,
    2.0930241, 2.0859634, 2.0796138, 2.0738731, 2.0686576, 2.0638986, 2.0595386, 2.0555294, 2.0518305,
    2.0484071, 2.0452296, 2.0422725,
)
_Z975 = 1.959963984540054


def t_crit_95(df: int) -> float:
    """Two-sided 95% t critical value; exact table to df=30, Cornish-Fisher expansion beyond."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if df <= len(_T975):
        return _T975[df - 1]
    z = _Z975
    g1 = (z**3 + z) / 4.0
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96.0
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384.0
    return z + g1 / df + g2 / df**2 + g3 / df**3


def mean_ci95(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": [None, None], "t_crit": None}
    mean = math.fsum(values) / n
    if n < 2:
        return {"n": 1, "mean": mean, "sd": None, "ci95": [None, None], "t_crit": None}
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    t = t_crit_95(n - 1)
    half = t * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "ci95": [mean - half, mean + half], "t_crit": t}


@dataclass(frozen=True)
class Cell:
    n_prompt: int
    n_gen: int
    n_parallel: int
    n_ubatch: int

    @property
    def key(self) -> str:
        return f"p{self.n_prompt}_n{self.n_gen}_np{self.n_parallel}_ub{self.n_ubatch}"


def grid_cells() -> list[Cell]:
    return [Cell(p, GRID_DECODE, npar, ub) for p, npar, ub in itertools.product(GRID_PROMPTS, GRID_NP, GRID_UBATCH)]


def abba_schedule(cells: list[Cell], n_blocks: int = 2, ref_sanity: bool = True) -> list[dict]:
    """Ordered launches. Per cell: optional ref_v14 sanity launch, then n_blocks x (A,B,B,A)."""
    sched: list[dict] = []
    for cell in cells:
        if ref_sanity:
            sched.append({"cell": cell.key, "block": None, "slot": None, "arm": "ref_v14", "role": "sanity"})
        for blk in range(n_blocks):
            for slot, letter in enumerate(ABBA_ORDER):
                sched.append({"cell": cell.key, "block": blk, "slot": slot, "arm": ARM_OF[letter], "role": letter})
    return sched


def check_abba_balance(schedule: list[dict]) -> bool:
    blocks: dict[tuple, list[str]] = {}
    for s in schedule:
        if s["block"] is not None:
            blocks.setdefault((s["cell"], s["block"]), []).append(s["role"])
    return bool(blocks) and all(tuple(v) == ABBA_ORDER for v in blocks.values())


def block_pair(a_vals: list[float], b_vals: list[float]) -> dict:
    """Paired block difference: relative change of mean(B) over mean(A)."""
    if len(a_vals) != 2 or len(b_vals) != 2:
        raise RunnerAbort(f"incomplete ABBA block: A={a_vals} B={b_vals}")
    if not all(math.isfinite(v) and v > 0 for v in (*a_vals, *b_vals)):
        raise RunnerAbort(f"invalid throughput in block: A={a_vals} B={b_vals}")
    ma, mb = (a_vals[0] + a_vals[1]) / 2.0, (b_vals[0] + b_vals[1]) / 2.0
    return {"mean_a": ma, "mean_b": mb, "rel_gain": mb / ma - 1.0}


def pair_blocks(observations: list[dict]) -> list[dict]:
    """observations: {cell, block, role in A/B, prefill_ts, decode_ts}. Returns per (cell, block) pairs."""
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    for o in observations:
        if o.get("block") is None:
            continue
        grouped.setdefault((o["cell"], o["block"]), {"A": [], "B": []})[o["role"]].append(o)
    pairs = []
    for (cell, blk), d in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        pf = block_pair([o["prefill_ts"] for o in d["A"]], [o["prefill_ts"] for o in d["B"]])
        dc = block_pair([o["decode_ts"] for o in d["A"]], [o["decode_ts"] for o in d["B"]])
        pairs.append({
            "cell": cell, "block": blk,
            "prefill_gain": pf["rel_gain"], "decode_regression": -dc["rel_gain"],
            "prefill_a": pf["mean_a"], "prefill_b": pf["mean_b"],
            "decode_a": dc["mean_a"], "decode_b": dc["mean_b"],
        })
    return pairs


def evaluate_perf_gates(pairs: list[dict]) -> dict:
    pf = mean_ci95([p["prefill_gain"] for p in pairs])
    dc = mean_ci95([p["decode_regression"] for p in pairs])
    reasons = []
    if pf["mean"] is None:
        reasons.append("no paired blocks")
    else:
        if pf["mean"] < PREFILL_GAIN_MIN:
            reasons.append(f"prefill gain {pf['mean']:.4%} < {PREFILL_GAIN_MIN:.0%}")
        if pf["ci95"][0] is None or pf["ci95"][0] <= 0.0:
            reasons.append(f"prefill gain CI95 lower bound {pf['ci95'][0]} not positive")
        if dc["mean"] > DECODE_REGRESSION_MAX:
            reasons.append(f"decode regression {dc['mean']:.4%} > {DECODE_REGRESSION_MAX:.0%}")
    per_cell: dict[str, list[dict]] = {}
    for p in pairs:
        per_cell.setdefault(p["cell"], []).append(p)
    return {
        "prefill_gain": pf,
        "prefill_gain_ci95_lower": pf["ci95"][0],
        "decode_regression": dc,
        "per_cell": {
            k: {"prefill_gain": mean_ci95([p["prefill_gain"] for p in v]),
                "decode_regression": mean_ci95([p["decode_regression"] for p in v])}
            for k, v in sorted(per_cell.items())
        },
        "pass": not reasons,
        "fail_reasons": reasons,
    }


def early_stop_first_block(pairs: list[dict], cell: str | None = None) -> bool:
    """Stop after a first balanced block whose prefill loss exceeds 5% (one cell, or pooled if cell=None)."""
    first = [p["prefill_gain"] for p in pairs if p["block"] == 0 and (cell is None or p["cell"] == cell)]
    return bool(first) and (math.fsum(first) / len(first)) < -EARLY_STOP_PREFILL_LOSS


# ============================================================================= llama-bench integration
def parse_bench_json(stdout: str) -> dict:
    """Extract prefill/decode avg_ts from llama-bench ``-o json`` output (list of test records)."""
    start = stdout.find("[")
    if start < 0:
        raise RunnerAbort("no JSON array in llama-bench output")
    try:
        recs = json.loads(stdout[start:stdout.rfind("]") + 1])
    except json.JSONDecodeError as e:
        raise RunnerAbort(f"invalid llama-bench JSON: {e}") from e
    pre = [r for r in recs if int(r.get("n_prompt", 0)) > 0 and int(r.get("n_gen", 0)) == 0]
    dec = [r for r in recs if int(r.get("n_gen", 0)) > 0 and int(r.get("n_prompt", 0)) == 0]
    if len(pre) != 1 or len(dec) != 1:
        raise RunnerAbort(f"expected one pp and one tg record, got pp={len(pre)} tg={len(dec)}")
    out = {}
    for name, r in (("prefill", pre[0]), ("decode", dec[0])):
        ts = float(r["avg_ts"])
        if not (math.isfinite(ts) and ts > 0):
            raise RunnerAbort(f"invalid {name} throughput {ts}")
        out[f"{name}_ts"] = ts
        out[f"{name}_samples_ts"] = [float(x) for x in r.get("samples_ts", [])]
    out["act_type_field"] = pre[0].get("act_type", pre[0].get("type_act"))
    return out


@dataclass
class Config:
    ref_bin: Path
    cand_bin: Path
    probe_bin: Path
    eval_callback_bin: Path
    model: Path
    unsupported_arch_model: Path
    ref_src: Path
    cand_src: Path
    out: Path
    device: str
    cpu_list: str
    n_blocks: int
    reps: int
    ctk: str
    ctv: str
    np_flag: str
    act_flag: str
    lora: str | None
    moe_cache_args: tuple[str, ...]
    kl_f32: Path | None
    kl_bf16: Path | None
    kl_chunk_rows: int
    ref_sanity: bool
    skip_fallback_matrix: bool


def bench_cmd(cfg: Config, arm: str, cell: Cell) -> list[str]:
    binary = cfg.ref_bin if arm == "ref_v14" else cfg.cand_bin
    cmd = [
        str(binary), "-m", str(cfg.model),
        "-p", str(cell.n_prompt), "-n", str(cell.n_gen),
        "-b", "2048", "-ub", str(cell.n_ubatch),
        cfg.np_flag, str(cell.n_parallel),
        "-ngl", "999", "-sm", "none", "-mg", "0",
        "-ctk", cfg.ctk, "-ctv", cfg.ctv, "-fa", "1",
        "-r", str(cfg.reps), "-o", "json", "-v",
    ]
    if arm == "cand_bf16":
        cmd += [cfg.act_flag, "bf16"]
    return cmd


def probe_cmd(cfg: Config, case: FallbackCase | None) -> list[str]:
    binary = cfg.probe_bin
    model = cfg.model
    extra: tuple[str, ...] = ()
    if case is not None:
        binary = cfg.eval_callback_bin if case.binary == "eval_callback" else cfg.probe_bin
        model = cfg.unsupported_arch_model if case.model == "unsupported_arch" else cfg.model
        extra = case.extra_args
    base = [str(binary), "-m", str(model), "-c", "4096", "-n", "1", "-p", "Hello", "-sm", "none", "-mg", "0",
            "-ngl", "999", "--act-type", "bf16"]
    # later options override earlier ones in common/arg.cpp, so case args go last
    return base + list(extra)


def pinned(cfg: Config, cmd: list[str]) -> list[str]:
    return ["taskset", "-c", cfg.cpu_list, *cmd]


def run_env(cfg: Config) -> dict[str, str]:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = cfg.device  # exactly one MI210
    env.pop("LLAMA_ARG_ACT_TYPE", None)  # arm selection only via explicit flag
    return env


# ================================================================================ manifest / identity
def sha256_file(path: Path, chunk: int = 1 << 22) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def read_git_rev(path: Path) -> dict:
    """Resolve HEAD by reading .git files directly (no subprocess)."""
    p = path.resolve() if path.exists() else path
    for d in [p, *p.parents]:
        g = d / ".git"
        if g.is_file():
            txt = g.read_text().strip()
            if txt.startswith("gitdir:"):
                g = (d / txt.split(":", 1)[1].strip()).resolve()
        if not g.is_dir():
            continue
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return {"repo": str(d), "ref": None, "rev": head}
        ref = head.split(":", 1)[1].strip()
        common = g
        cd = g / "commondir"
        if cd.is_file():
            common = (g / cd.read_text().strip()).resolve()
        for base in (g, common):
            rf = base / ref
            if rf.is_file():
                return {"repo": str(d), "ref": ref, "rev": rf.read_text().strip()}
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return {"repo": str(d), "ref": ref, "rev": line.split()[0]}
        return {"repo": str(d), "ref": ref, "rev": None}
    return {"repo": None, "ref": None, "rev": None}


def file_identity(path: Path, do_hash: bool, hash_libs: bool = False) -> dict:
    info: dict = {"path": str(path), "exists": path.is_file()}
    if info["exists"]:
        st = path.stat()
        info.update(size=st.st_size, mtime=st.st_mtime, sha256=sha256_file(path) if do_hash else None)
        if hash_libs:
            info["libs"] = {lib.name: sha256_file(lib) for lib in sorted(path.parent.glob("lib*.so*")) if lib.is_file()}
    return info


def build_manifest(cfg: Config, *, hash_bins: bool, hash_libs: bool, hash_models: bool) -> dict:
    return {
        "task_id": TASK_ID,
        "spec": SPEC,
        "created_unix": time.time(),
        "identities": {
            "ref_v14": {"binary": file_identity(cfg.ref_bin, hash_bins, hash_libs), "source": read_git_rev(cfg.ref_src),
                        "act_type": "f32 (no flag)"},
            "cand_f32": {"binary": file_identity(cfg.cand_bin, hash_bins, hash_libs), "source": read_git_rev(cfg.cand_src),
                         "act_type": "f32 (flag omitted)"},
            "cand_bf16": {"binary": file_identity(cfg.cand_bin, hash_bins, hash_libs), "source": read_git_rev(cfg.cand_src),
                          "act_type": f"bf16 ({cfg.act_flag} bf16)"},
        },
        "probe_binaries": {"probe": file_identity(cfg.probe_bin, hash_bins),
                           "eval_callback": file_identity(cfg.eval_callback_bin, hash_bins)},
        "models": {"main": file_identity(cfg.model, hash_models),
                   "unsupported_arch": file_identity(cfg.unsupported_arch_model, hash_models)},
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "env": {"HIP_VISIBLE_DEVICES": cfg.device, "cpu_list": cfg.cpu_list},
    }


def build_plan(cfg: Config) -> dict:
    cells = grid_cells()
    cmap = {c.key: c for c in cells}
    sched = abba_schedule(cells, cfg.n_blocks, cfg.ref_sanity)
    cases = fallback_cases(cfg.lora, cfg.moe_cache_args)
    return {
        "task_id": TASK_ID,
        "mode": "plan",
        "gates": GATES,
        "grid": {"prompts": list(GRID_PROMPTS), "decode": GRID_DECODE, "np": list(GRID_NP),
                 "ubatch": list(GRID_UBATCH), "batch": 2048, "cells": [asdict(c) for c in cells]},
        "abba": {"order": list(ABBA_ORDER), "A": ARM_OF["A"], "B": ARM_OF["B"], "n_blocks": cfg.n_blocks,
                 "reps_per_launch": cfg.reps, "balanced": check_abba_balance(sched),
                 "pairing": "per (cell, block): rel gain = mean(B)/mean(A) - 1; Student-t 95% CI over pairs"},
        "preflight": {
            "help_check": pinned(cfg, [str(cfg.cand_bin), "--help"]),
            "bf16_resolver_probe": pinned(cfg, probe_cmd(cfg, None)),
            "requires": ["resolve_act_type: act_type = bf16", "no fallback line", "gfx90a device line"],
        },
        "fallback_matrix": [
            {"case": c.name, "expect": f"f32 fallback, reason ~ {c.reason_substring!r}",
             "cmd": pinned(cfg, probe_cmd(cfg, c)), "requires": c.requires}
            for c in cases
        ],
        "launches": [
            {**s, "cmd": pinned(cfg, bench_cmd(cfg, s["arm"], cmap[s["cell"]]))} for s in sched
        ],
        "kl": {"f32_npy": str(cfg.kl_f32) if cfg.kl_f32 else None, "bf16_npy": str(cfg.kl_bf16) if cfg.kl_bf16 else None,
               "chunk_rows": cfg.kl_chunk_rows, "definition": "D_KL(p_F32 || p_BF16), nats, FP64 log-sum-exp"},
        "env": {"HIP_VISIBLE_DEVICES": cfg.device},
        "out": str(cfg.out),
    }


# ======================================================================================= execution
def _run(cfg: Config, cmd: list[str], log_path: Path) -> subprocess.CompletedProcess:
    proc = subprocess.run(pinned(cfg, cmd), env=run_env(cfg), capture_output=True, text=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"$ {shlex.join(cmd)}\n# rc={proc.returncode}\n--- stdout\n{proc.stdout}\n--- stderr\n{proc.stderr}")
    return proc


def execute(cfg: Config) -> dict:
    logs = cfg.out.parent / "logs"
    receipt: dict = {"task_id": TASK_ID, "manifest": build_manifest(cfg, hash_bins=True, hash_libs=True, hash_models=False),
                     "gates": GATES, "verdict": "incomplete"}

    def finish(verdict: str, **kw) -> dict:
        receipt.update(verdict=verdict, **kw)
        cfg.out.parent.mkdir(parents=True, exist_ok=True)
        cfg.out.write_text(json.dumps(receipt, indent=2, default=str))
        return receipt

    try:
        helptext = _run(cfg, [str(cfg.cand_bin), "--help"], logs / "cand_help.log")
        if "act-type" not in (helptext.stdout + helptext.stderr):
            raise RunnerAbort("candidate llama-bench --help does not mention act-type")
        p = _run(cfg, probe_cmd(cfg, None), logs / "probe_bf16.log")
        receipt["preflight_resolver"] = asdict(require_bf16(p.stdout + p.stderr))

        if not cfg.skip_fallback_matrix:
            cases = fallback_cases(cfg.lora, cfg.moe_cache_args)
            results = []
            for c in cases:
                if c.requires == "lora" and not cfg.lora:
                    results.append({"case": c.name, "skipped": True, "pass": False, "failure": "no --lora artifact"})
                    continue
                pr = _run(cfg, probe_cmd(cfg, c), logs / f"fallback_{c.name}.log")
                results.append(check_fallback_case(c, pr.stdout + pr.stderr))
            receipt["fallback_matrix"] = {"results": results, "summary": evaluate_fallback_matrix(results, cases)}
            if receipt["fallback_matrix"]["summary"]["contract_failures"]:
                raise RunnerAbort(f"fallback contract failure: {receipt['fallback_matrix']['summary']['contract_failures']}")

        cells = {c.key: c for c in grid_cells()}
        sched = abba_schedule(list(cells.values()), cfg.n_blocks, cfg.ref_sanity)
        obs: list[dict] = []
        receipt["observations"] = obs
        for i, s in enumerate(sched):
            cell = cells[s["cell"]]
            proc = _run(cfg, bench_cmd(cfg, s["arm"], cell), logs / f"bench_{i:03d}_{s['cell']}_{s['arm']}.log")
            if proc.returncode != 0:
                raise RunnerAbort(f"launch {i} ({s['arm']} {s['cell']}) failed rc={proc.returncode}")
            rec = {**s, **parse_bench_json(proc.stdout)}
            if s["arm"] == "cand_bf16":
                rec["resolver"] = asdict(require_bf16(proc.stderr))
            obs.append(rec)
            # early stop right after a cell's first balanced block
            if s["block"] == 0 and s["slot"] == len(ABBA_ORDER) - 1:
                if early_stop_first_block(pair_blocks(obs), s["cell"]):
                    receipt["perf"] = evaluate_perf_gates(pair_blocks(obs))
                    return finish("stop_prefill_loss_gt_5pct_after_first_block")
        receipt["perf"] = evaluate_perf_gates(pair_blocks(obs))

        if cfg.kl_f32 and cfg.kl_bf16:
            receipt["kl"] = asdict(kl_from_npy(cfg.kl_f32, cfg.kl_bf16, cfg.kl_chunk_rows))
        else:
            receipt["kl"] = {"status": "not_run", "reason": "no --kl-f32/--kl-bf16 dumps"}
    except KLBreach as e:
        return finish("abort_kl_breach", abort=str(e))
    except RunnerAbort as e:
        return finish("abort", abort=str(e))

    ok = receipt["perf"]["pass"] and isinstance(receipt["kl"], dict) and receipt["kl"].get("passed") is True
    fm = receipt.get("fallback_matrix", {}).get("summary", {})
    if not cfg.skip_fallback_matrix and not fm.get("pass"):
        ok = False
    return finish("pass" if ok else ("inconclusive" if receipt["kl"].get("status") == "not_run" else "fail"))


# ======================================================================================== self test
def self_test() -> dict:
    rng = np.random.default_rng(1234)
    checks = {}
    ok_log = "ggml_cuda_init: found 1 ROCm devices:\n  Device 0: AMD Instinct MI210, gfx90a:sramecc+:xnack- (0x90a)\n" \
             "llama_context: resolve_act_type: act_type = bf16\n"
    checks["resolver_ok"] = require_bf16(ok_log).resolved_type == "bf16"
    try:
        require_bf16(ok_log + "llama_context: resolve_act_type: act_type = bf16 is not used, the MoE cache is not supported - using f32\n")
        checks["resolver_fallback_abort"] = False
    except ResolverAbort:
        checks["resolver_fallback_abort"] = True
    a = rng.standard_normal((64, 1000)).astype(np.float32)
    b = (a + rng.standard_normal(a.shape).astype(np.float32) * 0.01).astype(np.float32)
    rep = kl_from_arrays(a, b, chunk_rows=16)
    checks["kl_small_pass"] = rep.passed
    checks["kl_identical_zero"] = kl_from_arrays(a, a).max == 0.0
    cells = grid_cells()
    checks["abba_balanced"] = check_abba_balance(abba_schedule(cells, 2))
    obs = []
    for c in cells:
        for blk in range(2):
            for slot, letter in enumerate(ABBA_ORDER):
                base = 1000.0 * (1.10 if letter == "B" else 1.0)
                obs.append({"cell": c.key, "block": blk, "slot": slot, "role": letter,
                            "prefill_ts": base * (1 + 0.003 * rng.standard_normal()),
                            "decode_ts": 50.0 * (1 + 0.003 * rng.standard_normal())})
    checks["perf_gate_synthetic_pass"] = evaluate_perf_gates(pair_blocks(obs))["pass"]
    return {"task_id": TASK_ID, "mode": "self_test", "checks": checks, "pass": all(checks.values())}


# ============================================================================================== CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=f"{TASK_ID}: single-MI210 ABBA + FP64 KL runner")
    ap.add_argument("--ref-bin", type=Path, default=DEFAULT_REF_BIN, help="sealed v14 llama-bench (ref_v14)")
    ap.add_argument("--cand-bin", type=Path, default=DEFAULT_CAND_BIN, help="candidate llama-bench (cand_f32/cand_bf16)")
    ap.add_argument("--probe-bin", type=Path, default=None, help="candidate llama-completion (default: next to --cand-bin)")
    ap.add_argument("--eval-callback-bin", type=Path, default=None, help="candidate llama-eval-callback")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--unsupported-arch-model", type=Path, default=DEFAULT_UNSUPPORTED_ARCH_MODEL)
    ap.add_argument("--ref-src", type=Path, default=DEFAULT_REF_SRC)
    ap.add_argument("--cand-src", type=Path, default=DEFAULT_CAND_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="0", help="HIP_VISIBLE_DEVICES for the single MI210")
    ap.add_argument("--cpu-list", default="48-95")
    ap.add_argument("--blocks", type=int, default=2, choices=(1, 2), help="ABBA blocks per cell (spec max 2)")
    ap.add_argument("--reps", type=int, default=3, help="timed requests per launch (llama-bench -r)")
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--np-flag", default="-np", help="llama-bench parallel-sequence flag")
    ap.add_argument("--act-flag", default="-at", choices=("-at", "--act-type"))
    ap.add_argument("--lora", default=None, help="LoRA adapter for the lora fallback case")
    ap.add_argument("--moe-cache-args", default="--moe-cache-mib 1024")
    ap.add_argument("--kl-f32", type=Path, default=None, help="F32 logits .npy [n_pos, n_vocab] float32")
    ap.add_argument("--kl-bf16", type=Path, default=None, help="BF16 logits .npy [n_pos, n_vocab] float32")
    ap.add_argument("--kl-chunk-rows", type=int, default=256)
    ap.add_argument("--kl-only", action="store_true", help="only evaluate KL from --kl-f32/--kl-bf16")
    ap.add_argument("--no-ref-sanity", action="store_true")
    ap.add_argument("--skip-fallback-matrix", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print plan JSON, execute nothing")
    ap.add_argument("--self-test", action="store_true", help="offline synthetic checks")
    return ap.parse_args(argv)


def config_from_args(ns: argparse.Namespace) -> Config:
    bindir = ns.cand_bin.parent
    return Config(
        ref_bin=ns.ref_bin, cand_bin=ns.cand_bin,
        probe_bin=ns.probe_bin or bindir / "llama-completion",
        eval_callback_bin=ns.eval_callback_bin or bindir / "llama-eval-callback",
        model=ns.model, unsupported_arch_model=ns.unsupported_arch_model,
        ref_src=ns.ref_src, cand_src=ns.cand_src, out=ns.out, device=ns.device, cpu_list=ns.cpu_list,
        n_blocks=ns.blocks, reps=ns.reps, ctk=ns.ctk, ctv=ns.ctv, np_flag=ns.np_flag, act_flag=ns.act_flag,
        lora=ns.lora, moe_cache_args=tuple(shlex.split(ns.moe_cache_args)),
        kl_f32=ns.kl_f32, kl_bf16=ns.kl_bf16, kl_chunk_rows=ns.kl_chunk_rows,
        ref_sanity=not ns.no_ref_sanity, skip_fallback_matrix=ns.skip_fallback_matrix,
    )


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    cfg = config_from_args(ns)
    if ns.self_test:
        res = self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["pass"] else 1
    if ns.dry_run:
        plan = build_plan(cfg)
        plan["manifest"] = build_manifest(cfg, hash_bins=False, hash_libs=False, hash_models=False)
        print(json.dumps(plan, indent=2, default=str))
        return 0
    if ns.kl_only:
        if not (cfg.kl_f32 and cfg.kl_bf16):
            print("--kl-only requires --kl-f32 and --kl-bf16", file=sys.stderr)
            return 2
        try:
            rep = kl_from_npy(cfg.kl_f32, cfg.kl_bf16, cfg.kl_chunk_rows)
        except KLBreach as e:
            print(json.dumps({"task_id": TASK_ID, "kl": "breach", "abort": str(e)}, indent=2))
            return 3
        print(json.dumps({"task_id": TASK_ID, "kl": asdict(rep)}, indent=2))
        return 0
    receipt = execute(cfg)
    print(json.dumps({"verdict": receipt["verdict"], "out": str(cfg.out), "abort": receipt.get("abort")}, indent=2))
    return 0 if receipt["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
