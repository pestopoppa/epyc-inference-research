#!/usr/bin/env python3
"""Read-only upstream llama.cpp HIP benchmark canary and AB/BA permutation comparator.

Polls the public Hugging Face Storage Bucket ``ggml-org/install.sh-benches-data``
(zero authentication, read-only, zero GPU compute) for the latest two builds on
upstream RDNA runners (``gfx1151`` Strix Halo APU and ``gfx1201`` Radeon R9700S),
extracts served-analog model metrics (Qwen3.8/3.5-27B and Qwen3.6/3.5-35B-A3B
at Q8_0 / Q4_K_M), computes build-to-build percent deltas, and flags lockstep
``>= +2.0%`` or ``<= -2.0%`` jumps across both RDNA GPUs.

Also provides a hardened paired AB/BA sign-permutation test
(``ab_ba_sign_perm_test``) with exact meet-in-the-middle enumeration for
``n <= 20``, deterministic seeded Monte Carlo for ``n > 20``, finite-positive
sample validation, optional residency/thermal metadata gating, and
Holm-Bonferroni multiple-testing correction (``holm_bonferroni``).
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

BUCKET_TREE_API = "https://huggingface.co/api/buckets/ggml-org/install.sh-benches-data/tree"
BUCKET_RESOLVE_BASE = "https://huggingface.co/buckets/ggml-org/install.sh-benches-data/resolve"

DEFAULT_GPUS: tuple[str, ...] = ("gfx1151", "gfx1201")
DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen3.8-27B",
    "Qwen3.5-27B",
    "Qwen3.6-35B-A3B",
    "Qwen3.5-35B-A3B",
)
DEFAULT_QUANTS: tuple[str, ...] = ("Q8_0", "Q4_K_M")
DEFAULT_LOCKSTEP_THRESHOLD_PCT = 2.0
EXACT_MAX_N = 20

CDNA2_BLIND_SPOT = (
    "RDNA canary blind to CDNA2 MFMA / wave64 DPP / q8_0-KV / spec verify"
)

_BUILD_RE = re.compile(r"^b(\d+)$")
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_USER_AGENT = "epyc-upstream-hip-canary/1.0"


# ---------------------------------------------------------------------------
# Hardened Paired AB/BA Permutation Test & Holm-Bonferroni Correction
# ---------------------------------------------------------------------------


def _is_finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def _coerce_pair_values(
    samples: Sequence[Any],
    *,
    label: str,
    drop_sample0: bool = False,
) -> list[float]:
    """Validate and coerce paired arm samples to strictly positive finite floats.

    Each element may be either a single positive finite number or a non-empty
    sequence of positive finite numbers (e.g. raw ``samples_ns`` or
    ``samples_ts`` for one round), which is reduced by median (optionally
    dropping warmup sample 0 when at least 2 raw samples are present).
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise ValueError(f"{label} must be a non-empty sequence of positive finite numbers")
    if len(samples) == 0:
        raise ValueError(f"{label} must not be empty")

    out: list[float] = []
    for idx, item in enumerate(samples):
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            if len(item) == 0:
                raise ValueError(f"{label}[{idx}] raw sample sequence must not be empty")
            raw_vals: list[float] = []
            for j, v in enumerate(item):
                if not _is_finite_positive(v):
                    raise ValueError(
                        f"{label}[{idx}][{j}] must be finite and strictly positive, got {v!r}"
                    )
                raw_vals.append(float(v))
            effective = raw_vals[1:] if (drop_sample0 and len(raw_vals) >= 2) else raw_vals
            out.append(float(statistics.median(effective)))
        else:
            if not _is_finite_positive(item):
                raise ValueError(
                    f"{label}[{idx}] must be finite and strictly positive, got {item!r}"
                )
            out.append(float(item))
    return out


def validate_residency_thermal_metadata(
    metadata: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    arm_label: str = "run",
    max_temp_c: float = 85.0,
    min_vram_mb: float = 1.0,
) -> dict[str, Any]:
    """Validate optional GPU residency and thermal witness metadata.

    Accepts either a single metadata dict or a sequence of per-round dicts.
    Recognized keys:
      - ``vram_mb`` / ``vram_used_mb``: must be finite and ``>= min_vram_mb``
      - ``kfd_procs``: must be an int ``>= 1``
      - ``ggml_linkage_ok`` / ``residency_verified``: must not be ``False``
      - ``temp_c`` / ``gpu_temp_c`` / ``junction_temp_c`` / ``dimm_temp_c``:
        must be finite and ``<= max_temp_c``
      - ``throttled``: must not be ``True``
    """
    if metadata is None:
        return {"checked": False, "passed": True, "reasons": []}

    records: list[Mapping[str, Any]]
    if isinstance(metadata, Mapping):
        records = [metadata]
    elif isinstance(metadata, Sequence) and not isinstance(metadata, (str, bytes)):
        records = list(metadata)
    else:
        return {
            "checked": True,
            "passed": False,
            "reasons": [f"{arm_label}: invalid metadata container {type(metadata).__name__}"],
        }

    if not records:
        return {
            "checked": True,
            "passed": False,
            "reasons": [f"{arm_label}: empty metadata sequence"],
        }

    reasons: list[str] = []
    temp_keys = ("temp_c", "gpu_temp_c", "junction_temp_c", "dimm_temp_c")
    vram_keys = ("vram_mb", "vram_used_mb")

    for idx, rec in enumerate(records):
        prefix = f"{arm_label}[{idx}]" if len(records) > 1 else arm_label
        if not isinstance(rec, Mapping):
            reasons.append(f"{prefix}: metadata entry must be a mapping")
            continue

        for vk in vram_keys:
            if vk in rec and rec[vk] is not None:
                val = rec[vk]
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or val < min_vram_mb
                ):
                    reasons.append(
                        f"{prefix}: {vk}={val!r} below min_vram_mb={min_vram_mb}"
                    )

        if "kfd_procs" in rec and rec["kfd_procs"] is not None:
            kp = rec["kfd_procs"]
            if isinstance(kp, bool) or not isinstance(kp, int) or kp < 1:
                reasons.append(f"{prefix}: kfd_procs={kp!r} must be >= 1")

        for bk in ("ggml_linkage_ok", "residency_verified"):
            if bk in rec and rec[bk] is not None:
                if rec[bk] is not True:
                    reasons.append(f"{prefix}: {bk}={rec[bk]!r} failed")

        if rec.get("throttled") is True:
            reasons.append(f"{prefix}: thermal/power throttling flagged")

        for tk in temp_keys:
            if tk in rec and rec[tk] is not None:
                tval = rec[tk]
                if (
                    isinstance(tval, bool)
                    or not isinstance(tval, (int, float))
                    or not math.isfinite(tval)
                    or tval > max_temp_c
                ):
                    reasons.append(
                        f"{prefix}: {tk}={tval!r} exceeds max_temp_c={max_temp_c}"
                    )

    return {"checked": True, "passed": len(reasons) == 0, "reasons": reasons}


def _signed_subset_sums(values: Sequence[float]) -> list[float]:
    """Generate all 2^k signed sums (+/- v_i) for a slice of length k."""
    sums = [0.0]
    for v in values:
        sums = [s + v for s in sums] + [s - v for s in sums]
    return sums


def _exact_sign_perm_pvalue(diffs: Sequence[float], alternative: str) -> tuple[float, int, int]:
    """Exact sign-permutation p-value via meet-in-the-middle in O(2^(n/2) * n).

    Bit-exact equivalent to enumerating all 2^n sign vectors in {-1, +1}^n
    for n <= 20, while running ~100x faster at n = 20.
    """
    n = len(diffs)
    total = 1 << n
    obs_sum = math.fsum(diffs)
    eps = 1e-12 * max(1.0, abs(obs_sum), math.fsum(abs(d) for d in diffs))

    if alternative == "two-sided" and abs(obs_sum) <= eps:
        return 1.0, total, total

    mid = n // 2
    left = _signed_subset_sums(diffs[:mid])
    right = sorted(_signed_subset_sums(diffs[mid:]))
    n_right = len(right)

    exceed = 0
    if alternative == "two-sided":
        thresh = abs(obs_sum) - eps
        for lv in left:
            # Disjoint tails because thresh > 0
            exceed += (n_right - bisect_left(right, thresh - lv))
            exceed += bisect_right(right, -thresh - lv)
    elif alternative == "greater":
        thresh = obs_sum - eps
        for lv in left:
            exceed += (n_right - bisect_left(right, thresh - lv))
    elif alternative == "less":
        thresh = obs_sum + eps
        for lv in left:
            exceed += bisect_right(right, thresh - lv)
    else:
        raise ValueError(f"unsupported alternative: {alternative!r}")

    return exceed / total, exceed, total


def _mc_sign_perm_pvalue(
    diffs: Sequence[float],
    alternative: str,
    *,
    n_mc: int,
    seed: int,
) -> tuple[float, int, int]:
    """Deterministic seeded Monte Carlo sign-permutation p-value (Phipson-Smyth)."""
    n = len(diffs)
    obs_sum = math.fsum(diffs)
    eps = 1e-12 * max(1.0, abs(obs_sum), math.fsum(abs(d) for d in diffs))

    if alternative == "two-sided" and abs(obs_sum) <= eps:
        return 1.0, n_mc, n_mc

    rng = random.Random(seed)
    total_pos = math.fsum(diffs)
    two_diffs = [2.0 * d for d in diffs]
    abs_obs_minus = abs(obs_sum) - eps
    obs_minus = obs_sum - eps
    obs_plus = obs_sum + eps

    exceed = 0
    # Signed sum = sum(d_i) - 2 * sum(d_i for flipped bits)
    for _ in range(n_mc):
        bits = rng.getrandbits(n)
        neg_sum = 0.0
        b = bits
        while b:
            lsb = b & -b
            neg_sum += two_diffs[lsb.bit_length() - 1]
            b ^= lsb
        perm_sum = total_pos - neg_sum
        if alternative == "two-sided":
            if abs(perm_sum) >= abs_obs_minus:
                exceed += 1
        elif alternative == "greater":
            if perm_sum >= obs_minus:
                exceed += 1
        elif alternative == "less":
            if perm_sum <= obs_plus:
                exceed += 1
        else:
            raise ValueError(f"unsupported alternative: {alternative!r}")

    # Phipson-Smyth (2010): (exceed + 1) / (n_mc + 1) guarantees valid Type I control
    return (exceed + 1) / (n_mc + 1), exceed, n_mc


def ab_ba_sign_perm_test(
    pairs_a: Sequence[Any],
    pairs_b: Sequence[Any],
    *,
    alpha: float = 0.05,
    n_mc: int = 20000,
    seed: int = 0,
    alternative: str = "two-sided",
    drop_sample0: bool = False,
    metadata_a: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    metadata_b: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    max_temp_c: float = 85.0,
    min_vram_mb: float = 1.0,
    strict_metadata: bool = False,
) -> dict[str, Any]:
    """Hardened paired AB/BA sign-permutation test.

    Computes ``diffs = [b - a for a, b in zip(pairs_a, pairs_b)]``.
      - For ``n <= 20``: exact sign-permutation test over all ``2**n`` sign flips.
      - For ``n > 20``: deterministic seeded Monte Carlo with ``n_mc`` draws
        using Phipson-Smyth ``(exceed + 1) / (n_mc + 1)``.
      - Fail-closed validation: enforces equal non-empty lengths, strictly
        positive finite samples, valid ``alpha`` and ``n_mc``, and optional
        GPU residency/thermal metadata gates.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 < alpha < 1.0)
    ):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    if isinstance(n_mc, bool) or not isinstance(n_mc, int) or n_mc < 1:
        raise ValueError(f"n_mc must be a positive integer, got {n_mc!r}")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(
            f"alternative must be 'two-sided', 'greater', or 'less', got {alternative!r}"
        )

    vals_a = _coerce_pair_values(pairs_a, label="pairs_a", drop_sample0=drop_sample0)
    vals_b = _coerce_pair_values(pairs_b, label="pairs_b", drop_sample0=drop_sample0)
    if len(vals_a) != len(vals_b):
        raise ValueError(
            f"pairs_a and pairs_b must have equal length ({len(vals_a)} != {len(vals_b)})"
        )

    gate_a = validate_residency_thermal_metadata(
        metadata_a, arm_label="arm_a", max_temp_c=max_temp_c, min_vram_mb=min_vram_mb
    )
    gate_b = validate_residency_thermal_metadata(
        metadata_b, arm_label="arm_b", max_temp_c=max_temp_c, min_vram_mb=min_vram_mb
    )
    gate_checked = gate_a["checked"] or gate_b["checked"]
    gate_reasons = gate_a["reasons"] + gate_b["reasons"]
    gate_passed = gate_a["passed"] and gate_b["passed"]
    metadata_gate = {
        "checked": gate_checked,
        "passed": gate_passed,
        "reasons": gate_reasons,
    }
    if strict_metadata and not gate_passed:
        raise ValueError("residency/thermal metadata gate failed: " + "; ".join(gate_reasons))

    n = len(vals_a)
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    mean_a = statistics.fmean(vals_a)
    mean_b = statistics.fmean(vals_b)
    median_a = statistics.median(vals_a)
    median_b = statistics.median(vals_b)
    mean_diff = statistics.fmean(diffs)
    pct_delta = ((mean_b - mean_a) / mean_a) * 100.0
    median_pct_delta = ((median_b - median_a) / median_a) * 100.0

    if n <= EXACT_MAX_N:
        p_value, exceed, n_perms = _exact_sign_perm_pvalue(diffs, alternative)
        method = "exact"
        used_seed: int | None = None
    else:
        p_value, exceed, n_perms = _mc_sign_perm_pvalue(
            diffs, alternative, n_mc=n_mc, seed=seed
        )
        method = "monte_carlo"
        used_seed = seed

    valid = gate_passed
    return {
        "n": n,
        "method": method,
        "n_permutations": n_perms,
        "exceed_count": exceed,
        "seed": used_seed,
        "alternative": alternative,
        "alpha": float(alpha),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "median_a": median_a,
        "median_b": median_b,
        "mean_diff": mean_diff,
        "pct_delta": pct_delta,
        "median_pct_delta": median_pct_delta,
        "p_value": p_value,
        "significant": bool(valid and p_value <= alpha),
        "valid": valid,
        "metadata_gate": metadata_gate,
    }


def holm_bonferroni(
    pvals: Sequence[float] | Mapping[str, float],
) -> list[float] | dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input container shape.

    For sorted p-values ``p_(0) <= ... <= p_(m-1)``, computes
    ``adj_(i) = min(1.0, max(adj_(i-1), (m - i) * p_(i)))``.
    Accepts either a sequence of p-values (returns ``list[float]``) or a mapping
    of ``label -> p_value`` (returns ``dict[str, float]``).
    """
    is_mapping = isinstance(pvals, Mapping)
    if is_mapping:
        keys = list(pvals.keys())
        raw = [pvals[k] for k in keys]
    elif isinstance(pvals, Sequence) and not isinstance(pvals, (str, bytes)):
        keys = None
        raw = list(pvals)
    else:
        raise ValueError("pvals must be a sequence or mapping of floats in [0, 1]")

    m = len(raw)
    if m == 0:
        return {} if is_mapping else []

    validated: list[float] = []
    for idx, p in enumerate(raw):
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (0.0 <= p <= 1.0)
        ):
            raise ValueError(f"pvals[{idx}] must be finite in [0, 1], got {p!r}")
        validated.append(float(p))

    order = sorted(range(m), key=lambda i: validated[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * validated[orig_idx]
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = running_max

    if is_mapping:
        assert keys is not None
        return {k: adjusted[i] for i, k in enumerate(keys)}
    return adjusted


def holm_bonferroni_decide(
    pvals: Sequence[float] | Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Return Holm-Bonferroni adjusted p-values alongside boolean reject decisions."""
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 < alpha < 1.0)
    ):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    adjusted = holm_bonferroni(pvals)
    if isinstance(adjusted, dict):
        rejected = {k: (v <= alpha) for k, v in adjusted.items()}
    else:
        rejected = [v <= alpha for v in adjusted]
    return {"alpha": float(alpha), "adjusted_pvals": adjusted, "rejected": rejected}


# ---------------------------------------------------------------------------
# Upstream Hugging Face Bucket Canary Poller
# ---------------------------------------------------------------------------


def _metric_key(record: Mapping[str, Any]) -> str:
    n_prompt = int(record.get("n_prompt") or 0)
    n_gen = int(record.get("n_gen") or 0)
    n_depth = int(record.get("n_depth") or 0)
    fa = int(record.get("flash_attn") or 0)
    if n_prompt > 0 and n_gen == 0:
        base = f"pp{n_prompt}/fa{fa}"
    elif n_gen > 0 and n_prompt == 0:
        base = f"tg{n_gen}/fa{fa}"
    else:
        base = f"pp{n_prompt}_tg{n_gen}/fa{fa}"
    return f"{base}@d{n_depth}" if n_depth > 0 else base


def parse_bench_jsonl(
    payload: str | Sequence[Mapping[str, Any]],
    *,
    drop_sample0: bool = True,
) -> dict[str, dict[str, Any]]:
    """Parse llama-bench JSONL payload into per-metric summary entries.

    Prefers raw ``samples_ns`` converted to tok/s (``n_tokens * 1e9 / ns``)
    over ``samples_ts`` over ``avg_ts``, dropping warmup sample 0 by default
    when ``>= 2`` raw samples are present.
    """
    records: list[Mapping[str, Any]] = []
    if isinstance(payload, str):
        for line_no, raw_line in enumerate(payload.splitlines(), 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL on line {line_no}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"expected JSON object on line {line_no}")
            records.append(obj)
    elif isinstance(payload, Sequence):
        for idx, obj in enumerate(payload):
            if not isinstance(obj, Mapping):
                raise ValueError(f"expected mapping at record index {idx}")
            records.append(obj)
    else:
        raise ValueError("payload must be JSONL text or a sequence of mappings")

    metrics: dict[str, dict[str, Any]] = {}
    for rec in records:
        key = _metric_key(rec)
        n_tokens = int(rec.get("n_prompt") or 0) + int(rec.get("n_gen") or 0)

        samples_tok_s: list[float] = []
        source_field = "avg_ts"
        raw_ns = rec.get("samples_ns")
        raw_ts = rec.get("samples_ts")
        if (
            n_tokens > 0
            and isinstance(raw_ns, Sequence)
            and not isinstance(raw_ns, (str, bytes))
            and len(raw_ns) > 0
            and all(_is_finite_positive(x) for x in raw_ns)
        ):
            samples_tok_s = [(n_tokens * 1e9) / float(x) for x in raw_ns]
            source_field = "samples_ns"
        elif (
            isinstance(raw_ts, Sequence)
            and not isinstance(raw_ts, (str, bytes))
            and len(raw_ts) > 0
            and all(_is_finite_positive(x) for x in raw_ts)
        ):
            samples_tok_s = [float(x) for x in raw_ts]
            source_field = "samples_ts"
        elif _is_finite_positive(rec.get("avg_ts")):
            samples_tok_s = [float(rec["avg_ts"])]
            source_field = "avg_ts"
        else:
            continue

        dropped = bool(drop_sample0 and len(samples_tok_s) >= 2)
        used = samples_tok_s[1:] if dropped else samples_tok_s
        med = float(statistics.median(used))
        mean = float(statistics.fmean(used))
        cv_pct = (
            (statistics.stdev(used) / mean) * 100.0 if len(used) >= 2 and mean > 0 else 0.0
        )

        metrics[key] = {
            "tok_s": med,
            "mean_tok_s": mean,
            "raw_avg_ts": float(rec["avg_ts"]) if _is_finite_positive(rec.get("avg_ts")) else None,
            "cv_pct": round(cv_pct, 4),
            "sample_count": len(used),
            "raw_sample_count": len(samples_tok_s),
            "dropped_sample0": dropped,
            "sample_source": source_field,
            "build_commit": str(rec.get("build_commit") or ""),
            "build_number": rec.get("build_number"),
            "gpu_info": str(rec.get("gpu_info") or ""),
            "type_k": str(rec.get("type_k") or ""),
            "type_v": str(rec.get("type_v") or ""),
        }
    return metrics


def extract_sorted_builds(tree_entries: Sequence[Mapping[str, Any]]) -> list[str]:
    """Extract unique ``b<N>`` build IDs sorted numerically ascending."""
    found: dict[int, str] = {}
    for entry in tree_entries:
        path = str(entry.get("path") or "").strip("/")
        if not path:
            continue
        top = path.split("/", 1)[0]
        match = _BUILD_RE.fullmatch(top)
        if match:
            num = int(match.group(1))
            found[num] = top
    return [found[num] for num in sorted(found)]


def select_latest_two_builds(
    builds: Sequence[str],
    override_builds: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Select ``(prev_build, curr_build)`` from numerically sorted build names."""
    if override_builds:
        if len(override_builds) != 2:
            raise ValueError("builds override must contain exactly two build IDs")
        return str(override_builds[0]), str(override_builds[1])
    ordered = sorted(
        set(builds),
        key=lambda b: int(_BUILD_RE.fullmatch(b).group(1)) if _BUILD_RE.fullmatch(b) else -1,
    )
    if len(ordered) < 2:
        raise ValueError(f"need at least 2 builds to diff, found {ordered!r}")
    return ordered[-2], ordered[-1]


def compute_bucket_deltas(
    prev_build: str,
    curr_build: str,
    parsed_files: Mapping[tuple[str, str, str, str], Mapping[str, Mapping[str, Any]]],
    *,
    target_gpus: Sequence[str] = DEFAULT_GPUS,
    threshold_pct: float = DEFAULT_LOCKSTEP_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Compute per-GPU percent deltas and dual-GPU lockstep jump flags.

    ``parsed_files`` maps ``(build, gpu, model, quant) -> {metric_key: parsed_metric}``.
    A lockstep jump requires ALL ``target_gpus`` (default ``gfx1151`` and ``gfx1201``)
    to report finite deltas in the same direction with ``delta_pct >= +threshold_pct``
    or ``delta_pct <= -threshold_pct``.
    """
    if threshold_pct <= 0.0 or not math.isfinite(threshold_pct):
        raise ValueError(f"threshold_pct must be finite and positive, got {threshold_pct!r}")

    combos = sorted(
        {
            (gpu, model, quant)
            for (build, gpu, model, quant) in parsed_files
            if build in (prev_build, curr_build) and gpu in target_gpus
        }
    )

    deltas: list[dict[str, Any]] = []
    commits_by_build: dict[str, set[str]] = {prev_build: set(), curr_build: set()}

    for gpu, model, quant in combos:
        prev_metrics = parsed_files.get((prev_build, gpu, model, quant))
        curr_metrics = parsed_files.get((curr_build, gpu, model, quant))
        if not prev_metrics or not curr_metrics:
            continue
        common_metrics = sorted(set(prev_metrics) & set(curr_metrics))
        for metric in common_metrics:
            pm = prev_metrics[metric]
            cm = curr_metrics[metric]
            prev_val = pm["tok_s"]
            curr_val = cm["tok_s"]
            if not (_is_finite_positive(prev_val) and _is_finite_positive(curr_val)):
                continue
            delta_pct = ((curr_val - prev_val) / prev_val) * 100.0
            if pm.get("build_commit"):
                commits_by_build[prev_build].add(str(pm["build_commit"]))
            if cm.get("build_commit"):
                commits_by_build[curr_build].add(str(cm["build_commit"]))
            deltas.append(
                {
                    "gpu": gpu,
                    "model": model,
                    "quant": quant,
                    "metric": metric,
                    "prev_build": prev_build,
                    "curr_build": curr_build,
                    "prev_commit": pm.get("build_commit") or None,
                    "curr_commit": cm.get("build_commit") or None,
                    "prev_tok_s": round(prev_val, 6),
                    "curr_tok_s": round(curr_val, 6),
                    "delta_pct": round(delta_pct, 4),
                    "prev_cv_pct": pm.get("cv_pct"),
                    "curr_cv_pct": cm.get("cv_pct"),
                    "dropped_sample0": bool(
                        pm.get("dropped_sample0") and cm.get("dropped_sample0")
                    ),
                }
            )

    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in deltas:
        k = (row["model"], row["quant"], row["metric"])
        grouped.setdefault(k, {})[row["gpu"]] = row

    lockstep_jumps: list[dict[str, Any]] = []
    single_gpu_jumps: list[dict[str, Any]] = []
    required_gpus = tuple(target_gpus)

    for (model, quant, metric), by_gpu in sorted(grouped.items()):
        has_all_gpus = len(required_gpus) >= 2 and all(g in by_gpu for g in required_gpus)
        gpu_deltas = {g: by_gpu[g]["delta_pct"] for g in sorted(by_gpu)}
        if has_all_gpus:
            vals = [by_gpu[g]["delta_pct"] for g in required_gpus]
            if all(v >= threshold_pct for v in vals):
                lockstep_jumps.append(
                    {
                        "model": model,
                        "quant": quant,
                        "metric": metric,
                        "direction": "gain",
                        "gpus": list(required_gpus),
                        "delta_pct_by_gpu": gpu_deltas,
                        "min_abs_delta_pct": round(min(abs(v) for v in vals), 4),
                        "threshold_pct": threshold_pct,
                        "cdna2_blind_spot": CDNA2_BLIND_SPOT,
                    }
                )
            elif all(v <= -threshold_pct for v in vals):
                lockstep_jumps.append(
                    {
                        "model": model,
                        "quant": quant,
                        "metric": metric,
                        "direction": "regression",
                        "gpus": list(required_gpus),
                        "delta_pct_by_gpu": gpu_deltas,
                        "min_abs_delta_pct": round(min(abs(v) for v in vals), 4),
                        "threshold_pct": threshold_pct,
                        "cdna2_blind_spot": CDNA2_BLIND_SPOT,
                    }
                )
            elif any(abs(v) >= threshold_pct for v in vals):
                single_gpu_jumps.append(
                    {
                        "model": model,
                        "quant": quant,
                        "metric": metric,
                        "gpus_present": sorted(by_gpu),
                        "delta_pct_by_gpu": gpu_deltas,
                        "reason": "no_dual_gpu_consensus",
                        "threshold_pct": threshold_pct,
                    }
                )
        else:
            if any(abs(v) >= threshold_pct for v in gpu_deltas.values()):
                single_gpu_jumps.append(
                    {
                        "model": model,
                        "quant": quant,
                        "metric": metric,
                        "gpus_present": sorted(by_gpu),
                        "delta_pct_by_gpu": gpu_deltas,
                        "reason": "single_gpu_only",
                        "threshold_pct": threshold_pct,
                    }
                )

    return {
        "prev_build": prev_build,
        "curr_build": curr_build,
        "commits_by_build": {
            b: sorted(c) for b, c in commits_by_build.items()
        },
        "deltas": deltas,
        "lockstep_jumps": lockstep_jumps,
        "single_gpu_jumps": single_gpu_jumps,
        "summary": {
            "delta_count": len(deltas),
            "lockstep_jump_count": len(lockstep_jumps),
            "lockstep_gain_count": sum(1 for j in lockstep_jumps if j["direction"] == "gain"),
            "lockstep_regression_count": sum(
                1 for j in lockstep_jumps if j["direction"] == "regression"
            ),
            "single_gpu_jump_count": len(single_gpu_jumps),
        },
    }


def _http_get_bytes(url: str, *, timeout_s: float = 4.0) -> tuple[bytes, dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.read(), headers


def _fetch_tree_entries(
    base_tree_url: str,
    subpath: str = "",
    *,
    recursive: bool = False,
    timeout_s: float = 4.0,
) -> tuple[list[dict[str, Any]], int]:
    suffix = f"/{subpath.lstrip('/')}" if subpath else ""
    sep = "&" if "?" in base_tree_url else "?"
    url: str | None = f"{base_tree_url.rstrip('/')}{suffix}{sep}recursive={'true' if recursive else 'false'}"
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    seen_urls: set[str] = set()

    while url and url not in seen_urls:
        seen_urls.add(url)
        raw, headers = _http_get_bytes(url, timeout_s=timeout_s)
        total_bytes += len(raw)
        page = json.loads(raw.decode("utf-8"))
        if not isinstance(page, list):
            raise ValueError(f"unexpected bucket tree response type: {type(page).__name__}")
        entries.extend(page)
        link = headers.get("link", "")
        nxt = _LINK_NEXT_RE.search(link)
        url = nxt.group(1) if nxt else None

    return entries, total_bytes


def poll_live_bucket(
    *,
    tree_url: str = BUCKET_TREE_API,
    resolve_base: str = BUCKET_RESOLVE_BASE,
    target_gpus: Sequence[str] = DEFAULT_GPUS,
    target_models: Sequence[str] = DEFAULT_MODELS,
    target_quants: Sequence[str] = DEFAULT_QUANTS,
    override_builds: Sequence[str] | None = None,
    threshold_pct: float = DEFAULT_LOCKSTEP_THRESHOLD_PCT,
    drop_sample0: bool = True,
    timeout_s: float = 4.0,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Read-only poll of the Hugging Face upstream HIP bench bucket."""
    t0 = time.monotonic()
    bytes_fetched = 0

    root_entries, n_bytes = _fetch_tree_entries(tree_url, recursive=False, timeout_s=timeout_s)
    bytes_fetched += n_bytes
    builds = extract_sorted_builds(root_entries)
    prev_build, curr_build = select_latest_two_builds(builds, override_builds=override_builds)

    # Discover available target models per (build, gpu) with lightweight non-recursive listings.
    model_set = set(target_models)
    listing_jobs = [
        (build, gpu) for build in (prev_build, curr_build) for gpu in target_gpus
    ]

    def _list_gpu_models(job: tuple[str, str]) -> tuple[str, str, list[str], int]:
        build, gpu = job
        try:
            items, nb = _fetch_tree_entries(
                tree_url, f"{build}/{gpu}", recursive=False, timeout_s=timeout_s
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return build, gpu, [], 0
            raise
        models = []
        for item in items:
            p = str(item.get("path") or "").strip("/")
            name = p.rsplit("/", 1)[-1]
            if name in model_set:
                models.append(name)
        return build, gpu, sorted(set(models)), nb

    file_jobs: list[tuple[str, str, str, str]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(listing_jobs)))) as pool:
        for build, gpu, models, nb in pool.map(_list_gpu_models, listing_jobs):
            bytes_fetched += nb
            for model in models:
                for quant in target_quants:
                    file_jobs.append((build, gpu, model, quant))

    def _download_jsonl(
        job: tuple[str, str, str, str],
    ) -> tuple[tuple[str, str, str, str], dict[str, dict[str, Any]] | None, int]:
        build, gpu, model, quant = job
        rel = f"{build}/{gpu}/{model}/{quant}.jsonl"
        url = f"{resolve_base.rstrip('/')}/{urllib.parse.quote(rel, safe='/')}"
        try:
            raw, _ = _http_get_bytes(url, timeout_s=timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return job, None, 0
            raise
        parsed = parse_bench_jsonl(raw.decode("utf-8"), drop_sample0=drop_sample0)
        return job, parsed, len(raw)

    parsed_files: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(file_jobs)))) as pool:
        for job, parsed, nb in pool.map(_download_jsonl, file_jobs):
            bytes_fetched += nb
            if parsed:
                parsed_files[job] = parsed

    diff = compute_bucket_deltas(
        prev_build,
        curr_build,
        parsed_files,
        target_gpus=target_gpus,
        threshold_pct=threshold_pct,
    )
    return {
        "schema_version": "epyc.upstream_hip_canary.v1",
        "status": "ok",
        "ok": True,
        "mode": "live",
        "source": tree_url,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "bytes_fetched": bytes_fetched,
        "builds_discovered": len(builds),
        "target_gpus": list(target_gpus),
        "target_models": list(target_models),
        "target_quants": list(target_quants),
        "lockstep_threshold_pct": threshold_pct,
        "drop_sample0": drop_sample0,
        "cdna2_blind_spot": CDNA2_BLIND_SPOT,
        **diff,
    }


def poll_offline_fixture(
    fixture_path: str | Path,
    *,
    target_gpus: Sequence[str] = DEFAULT_GPUS,
    target_models: Sequence[str] = DEFAULT_MODELS,
    target_quants: Sequence[str] = DEFAULT_QUANTS,
    override_builds: Sequence[str] | None = None,
    threshold_pct: float = DEFAULT_LOCKSTEP_THRESHOLD_PCT,
    drop_sample0: bool = True,
    mode: str = "offline_fixture",
) -> dict[str, Any]:
    """Run the canary comparator against a local JSON fixture or directory tree."""
    t0 = time.monotonic()
    path = Path(fixture_path)
    if not path.exists():
        raise FileNotFoundError(f"offline fixture not found: {path}")

    gpu_set = set(target_gpus)
    model_set = set(target_models)
    quant_set = set(target_quants)

    raw_files: dict[str, str | Sequence[Mapping[str, Any]]] = {}
    tree_entries: list[Mapping[str, Any]] = []
    bytes_read = 0

    if path.is_dir():
        for fp in sorted(path.rglob("*.jsonl")):
            rel = fp.relative_to(path).as_posix()
            text = fp.read_text(encoding="utf-8")
            bytes_read += len(text.encode("utf-8"))
            raw_files[rel] = text
            tree_entries.append({"type": "file", "path": rel})
    else:
        raw_text = path.read_text(encoding="utf-8")
        bytes_read = len(raw_text.encode("utf-8"))
        doc = json.loads(raw_text)
        if not isinstance(doc, Mapping):
            raise ValueError("JSON offline fixture must be an object")
        files_obj = doc.get("files")
        if not isinstance(files_obj, Mapping):
            raise ValueError("JSON offline fixture must contain a 'files' mapping")
        for rel, content in files_obj.items():
            raw_files[str(rel).lstrip("/")] = content
        if isinstance(doc.get("tree"), Sequence):
            tree_entries = [e for e in doc["tree"] if isinstance(e, Mapping)]
        else:
            tree_entries = [{"type": "file", "path": rel} for rel in raw_files]

    builds = extract_sorted_builds(tree_entries) or extract_sorted_builds(
        [{"path": rel} for rel in raw_files]
    )
    prev_build, curr_build = select_latest_two_builds(builds, override_builds=override_builds)

    parsed_files: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    for rel, content in raw_files.items():
        parts = rel.strip("/").split("/")
        if len(parts) != 4 or not parts[3].endswith(".jsonl"):
            continue
        build, gpu, model, fname = parts
        quant = fname[: -len(".jsonl")]
        if (
            build not in (prev_build, curr_build)
            or gpu not in gpu_set
            or model not in model_set
            or quant not in quant_set
        ):
            continue
        parsed = parse_bench_jsonl(content, drop_sample0=drop_sample0)
        if parsed:
            parsed_files[(build, gpu, model, quant)] = parsed

    diff = compute_bucket_deltas(
        prev_build,
        curr_build,
        parsed_files,
        target_gpus=target_gpus,
        threshold_pct=threshold_pct,
    )
    return {
        "schema_version": "epyc.upstream_hip_canary.v1",
        "status": "ok" if mode == "offline_fixture" else "offline_fallback",
        "ok": True,
        "mode": mode,
        "source": str(path.resolve()),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "bytes_fetched": bytes_read,
        "builds_discovered": len(builds),
        "target_gpus": list(target_gpus),
        "target_models": list(target_models),
        "target_quants": list(target_quants),
        "lockstep_threshold_pct": threshold_pct,
        "drop_sample0": drop_sample0,
        "cdna2_blind_spot": CDNA2_BLIND_SPOT,
        **diff,
    }


def _offline_unavailable_report(
    *,
    source: str,
    error: str,
    elapsed_s: float,
    target_gpus: Sequence[str],
    target_models: Sequence[str],
    target_quants: Sequence[str],
    threshold_pct: float,
    drop_sample0: bool,
) -> dict[str, Any]:
    return {
        "schema_version": "epyc.upstream_hip_canary.v1",
        "status": "offline_unavailable",
        "ok": False,
        "mode": "offline_fallback",
        "source": source,
        "error": error,
        "elapsed_s": round(elapsed_s, 3),
        "bytes_fetched": 0,
        "builds_discovered": 0,
        "target_gpus": list(target_gpus),
        "target_models": list(target_models),
        "target_quants": list(target_quants),
        "lockstep_threshold_pct": threshold_pct,
        "drop_sample0": drop_sample0,
        "cdna2_blind_spot": CDNA2_BLIND_SPOT,
        "prev_build": None,
        "curr_build": None,
        "commits_by_build": {},
        "deltas": [],
        "lockstep_jumps": [],
        "single_gpu_jumps": [],
        "summary": {
            "delta_count": 0,
            "lockstep_jump_count": 0,
            "lockstep_gain_count": 0,
            "lockstep_regression_count": 0,
            "single_gpu_jump_count": 0,
        },
    }


def _parse_csv(raw: str | None, default: Sequence[str]) -> tuple[str, ...]:
    if not raw:
        return tuple(default)
    vals = tuple(x.strip() for x in raw.split(",") if x.strip())
    return vals or tuple(default)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only upstream llama.cpp HIP canary poller over the public HF "
            "bucket ggml-org/install.sh-benches-data."
        )
    )
    parser.add_argument(
        "--tree-url",
        default=BUCKET_TREE_API,
        help=f"HF bucket tree API URL (default: {BUCKET_TREE_API})",
    )
    parser.add_argument(
        "--resolve-base",
        default=BUCKET_RESOLVE_BASE,
        help=f"HF bucket resolve base URL (default: {BUCKET_RESOLVE_BASE})",
    )
    parser.add_argument(
        "--offline-fixture",
        type=Path,
        default=None,
        help="Read bucket data from a local JSON fixture or directory instead of the network.",
    )
    parser.add_argument(
        "--fallback-fixture",
        type=Path,
        default=None,
        help="Fallback offline fixture if live network polling fails.",
    )
    parser.add_argument(
        "--gpus",
        default=",".join(DEFAULT_GPUS),
        help=f"Comma-separated RDNA GPU runners (default: {','.join(DEFAULT_GPUS)})",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=f"Comma-separated served-analog models (default: {','.join(DEFAULT_MODELS)})",
    )
    parser.add_argument(
        "--quants",
        default=",".join(DEFAULT_QUANTS),
        help=f"Comma-separated quants (default: {','.join(DEFAULT_QUANTS)})",
    )
    parser.add_argument(
        "--builds",
        default=None,
        help="Optional explicit pair PREV,CURR (e.g. b12765,b12826); default is latest two builds.",
    )
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=DEFAULT_LOCKSTEP_THRESHOLD_PCT,
        help=f"Lockstep jump threshold in percent (default: {DEFAULT_LOCKSTEP_THRESHOLD_PCT})",
    )
    parser.add_argument(
        "--keep-sample0",
        action="store_true",
        help="Retain warmup sample 0 instead of dropping it when >= 2 samples exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=4.0,
        help="Per-request HTTP timeout in seconds (default: 4.0).",
    )
    parser.add_argument(
        "--strict-network",
        action="store_true",
        help="Exit non-zero (2) if live network polling fails without a fallback fixture.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the JSON report to this path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    target_gpus = _parse_csv(args.gpus, DEFAULT_GPUS)
    target_models = _parse_csv(args.models, DEFAULT_MODELS)
    target_quants = _parse_csv(args.quants, DEFAULT_QUANTS)
    override_builds = _parse_csv(args.builds, ()) if args.builds else None
    drop_sample0 = not args.keep_sample0

    t0 = time.monotonic()
    exit_code = 0

    if args.offline_fixture is not None:
        report = poll_offline_fixture(
            args.offline_fixture,
            target_gpus=target_gpus,
            target_models=target_models,
            target_quants=target_quants,
            override_builds=override_builds,
            threshold_pct=args.threshold_pct,
            drop_sample0=drop_sample0,
        )
    else:
        try:
            report = poll_live_bucket(
                tree_url=args.tree_url,
                resolve_base=args.resolve_base,
                target_gpus=target_gpus,
                target_models=target_models,
                target_quants=target_quants,
                override_builds=override_builds,
                threshold_pct=args.threshold_pct,
                drop_sample0=drop_sample0,
                timeout_s=args.timeout,
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if args.fallback_fixture is not None and args.fallback_fixture.exists():
                print(
                    f"warning: live poll failed ({exc}); using fallback fixture {args.fallback_fixture}",
                    file=sys.stderr,
                )
                report = poll_offline_fixture(
                    args.fallback_fixture,
                    target_gpus=target_gpus,
                    target_models=target_models,
                    target_quants=target_quants,
                    override_builds=override_builds,
                    threshold_pct=args.threshold_pct,
                    drop_sample0=drop_sample0,
                    mode="offline_fallback",
                )
                report["live_error"] = str(exc)
            else:
                print(
                    f"warning: live poll unavailable ({exc}); emitting graceful offline fallback JSON",
                    file=sys.stderr,
                )
                report = _offline_unavailable_report(
                    source=args.tree_url,
                    error=str(exc),
                    elapsed_s=time.monotonic() - t0,
                    target_gpus=target_gpus,
                    target_models=target_models,
                    target_quants=target_quants,
                    threshold_pct=args.threshold_pct,
                    drop_sample0=drop_sample0,
                )
                if args.strict_network:
                    exit_code = 2

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
