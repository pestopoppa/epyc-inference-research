#!/usr/bin/env python3
"""INF70-TWOLINE: Two-line CPU decode roofline decomposition (intake-2669 §2.4-2.6).

Fits strictly era-fenced CPU decode latency models from existing retained
llama-bench and llama-server measurements (100% pure offline analysis; zero
inference):

  Line 1 (model sweep at fixed short ctx, matched threads & NUMA):
      ms/token = a + b * active_weight_GB
      - intercept `a` (ms/token): fixed per-step charge (barriers, sync, threadpool)
      - slope `b` (ms/GB): implied effective weight BW = 1000 / b GB/s vs STREAM

  Line 2 (context sweep at fixed model, matched threads & NUMA):
      ms/token = a' + c * KV_GB
      - intercept `a'` (ms/token): d0 decode latency
      - slope `c` (ms/GB): implied effective KV BW = 1000 / c GB/s vs STREAM

Era Fence (2026-11-29 Reset Directive):
  NEVER mix pre-2026-11-29 (`E21`) and post-2026-11-29 (`E22-cpu-membw-ddr5-5600-20261129`)
  timings in the same regression. `fit_linear_twoline()` fails closed with
  `EraFenceError` on any cross-era or cross-thread-count input.

Predeclared Decision & Stop Rules (`cpu-decode-roofline-program.md:377`):
  - Stop-on-answer: max relative fit residual <= 5% across all points (>= 3 points).
  - Stop-on-futility: max relative fit residual > 15% (model not linear).
  - Decision: if `a > 15%` of token time on the serving models, prioritize
    barrier/threadpool candidates over byte-reduction candidates in AK seeds
    (`PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES`); else confirm bytes-first
    (`CONFIRM_BYTES_FIRST`).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ERA_E22 = "E22-cpu-membw-ddr5-5600-20261129"
ERA_E21_PREBIOS_DDR5_4800 = "E21-pre-20261129-ddr5-4800-df-off"
ERA_E21_NOV_PRE_RESET = "E21-pre-20261129-nov-c13-c21"

# Post-2026-11-29 E22 STREAM read-sum ceilings (GB/s) from scripts/session/preflight_membw.sh
# and durable receipts (progress/2026-11/2026-11-29.md, c26_iqk_vbmi_iq23_smoke_59536262b.json).
E22_STREAM_CEILINGS_GBS: dict[str, float] = {
    "q0_24t_membind": 124.8,
    "q1_24t_membind": 123.2,
    "q2_24t_membind": 117.8,
    "q3_24t_membind": 123.9,
    "half_48t_interleave": 248.8,
    "socket_96t_interleave": 485.9,
    "socket_96t_local_ref": 539.3,
    "socket_96t_local_vbmi_preflight": 527.4,
}

# Pre-2026-11-29 E21 STREAM ceilings (strictly separate historical era).
E21_STREAM_CEILINGS_GBS: dict[str, float] = {
    "prebios_1numa_24t": 36.3,
    "prebios_half_48t": 152.6,
    "prebios_socket_96t": 155.4,
    "nov_c13_half_48t": 259.8,
    "nov_c18_quarter_24t_derived": 129.9,
}

GGUF_MAGIC = b"GGUF"

# GGML tensor type ID -> (block_size, type_size_bytes, type_name)
GGML_TYPES: dict[int, tuple[int, int, str]] = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    2: (32, 18, "Q4_0"),
    3: (32, 20, "Q4_1"),
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),
    9: (32, 36, "Q8_1"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    24: (1, 1, "I8"),
    25: (1, 2, "I16"),
    26: (1, 4, "I32"),
    27: (1, 8, "I64"),
    28: (1, 8, "F64"),
    29: (256, 56, "IQ1_M"),
    30: (1, 2, "BF16"),
    34: (256, 54, "TQ1_0"),
    35: (256, 66, "TQ2_0"),
    39: (32, 17, "MXFP4"),
    40: (64, 36, "NVFP4"),
    41: (128, 18, "Q1_0"),
    42: (64, 18, "Q2_0"),
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# Verified GGUF-header-derived fallback profiles for ephemeral quantization fixtures
# (only used when the fixture file is not mounted at analysis time).
VERIFIED_FIXTURE_FALLBACKS: dict[str, dict[str, Any]] = {
    "4B-IQ3_S": {
        "model_id": "4B-IQ3_S",
        "arch": "qwen35",
        "is_moe": False,
        "n_trunk_layers": 32,
        "n_full_attn_layers": 8,
        "n_kv_heads": 4,
        "head_dim": 256,
        "indexer_key_length": 0,
        "indexer_top_k": 0,
        "n_experts": 0,
        "n_expert_used": 0,
        "dense_gb": 1.607058,
        "active_routed_gb": 0.0,
        "lm_head_gb": 0.521472,
        "active_decode_gb": 2.128530,
        "tied_lm_head": True,
        "quant_family": "IQ3_S",
        "source_verification": "gguf_header_verified_exact_fixture",
    },
    "Qwen3.8-27B-base-IQ4_XS": {
        "model_id": "Qwen3.8-27B-base-IQ4_XS",
        "arch": "qwen35",
        "is_moe": False,
        "n_trunk_layers": 64,
        "n_full_attn_layers": 16,
        "n_kv_heads": 4,
        "head_dim": 256,
        "indexer_key_length": 0,
        "indexer_top_k": 0,
        "n_experts": 0,
        "n_expert_used": 0,
        "dense_gb": 13.464540,
        "active_routed_gb": 0.0,
        "lm_head_gb": 1.042944,
        "active_decode_gb": 14.507484,
        "tied_lm_head": False,
        "quant_family": "IQ4_XS",
        "source_verification": "gguf_header_verified_exact_fixture",
    },
    "Qwen3.8-27B-base-Q4_K_M": {
        "model_id": "Qwen3.8-27B-base-Q4_K_M",
        "arch": "qwen35",
        "is_moe": False,
        "n_trunk_layers": 64,
        "n_full_attn_layers": 16,
        "n_kv_heads": 4,
        "head_dim": 256,
        "indexer_key_length": 0,
        "indexer_top_k": 0,
        "n_experts": 0,
        "n_expert_used": 0,
        "dense_gb": 14.778294,
        "active_routed_gb": 0.0,
        "lm_head_gb": 1.042944,
        "active_decode_gb": 15.821238,
        "tied_lm_head": False,
        "quant_family": "Q4_K_M",
        "source_verification": "gguf_header_verified_exact_fixture",
    },
}


class EraFenceError(ValueError):
    """Raised when a regression attempts to mix incompatible eras or thread counts."""


class HygieneError(ValueError):
    """Raised when a generated receipt violates path or integer hygiene rules."""


@dataclass(frozen=True)
class ModelByteProfile:
    model_id: str
    arch: str
    is_moe: bool
    n_trunk_layers: int
    n_full_attn_layers: int
    n_kv_heads: int
    head_dim: int
    indexer_key_length: int
    indexer_top_k: int
    n_experts: int
    n_expert_used: int
    dense_gb: float
    active_routed_gb: float
    lm_head_gb: float
    active_decode_gb: float
    tied_lm_head: bool
    quant_family: str
    source_verification: str


@dataclass(frozen=True)
class DecodePoint:
    label: str
    model_id: str
    era: str
    threads: int
    numa_policy: str
    x_gb: float
    tps: float
    ms_per_tok: float
    is_moe: bool
    is_serving_model: bool
    serving_role: str
    quant_family: str
    ctx_tokens: int
    source_ref: str
    notes: str = ""


@dataclass(frozen=True)
class LineFitResult:
    fit_id: str
    line_kind: str
    era: str
    threads: int
    numa_policy: str
    stream_ceiling_gbs: float
    n_points: int
    intercept_ms: float
    slope_ms_per_gb: float
    implied_bw_gbs: float | None
    pct_of_stream: float | None
    r2: float
    max_abs_rel_resid_pct: float
    mean_abs_rel_resid_pct: float
    residual_status: str
    decision_verdict: str
    points: list[dict[str, Any]]
    serving_model_shares: dict[str, dict[str, Any]]


def _read_gguf_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f: Any, vtype: int) -> Any:
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        ln = struct.unpack("<Q", f.read(8))[0]
        if et in (0, 1, 7):
            f.seek(ln, 1)
            return f"<arr:{ln}>"
        if et in (2, 3):
            f.seek(ln * 2, 1)
            return f"<arr:{ln}>"
        if et in (4, 5, 6):
            if ln <= 64:
                fmt = {4: "I", 5: "i", 6: "f"}[et]
                return list(struct.unpack(f"<{ln}{fmt}", f.read(ln * 4)))
            f.seek(ln * 4, 1)
            return f"<arr:{ln}>"
        if et in (10, 11, 12):
            f.seek(ln * 8, 1)
            return f"<arr:{ln}>"
        if et == 8:
            for _ in range(ln):
                sl = struct.unpack("<Q", f.read(8))[0]
                f.seek(sl, 1)
            return f"<str_arr:{ln}>"
        raise ValueError(f"Unsupported GGUF array element type: {et}")
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_active_weights(
    paths: list[Path],
    model_id: str,
    quant_family: str,
    source_label: str = "gguf_header_live",
) -> ModelByteProfile:
    """Compute exact trunk-only plain-decode active weight GB from GGUF headers."""
    meta: dict[str, Any] = {}
    tensors: list[tuple[str, list[int], str, int]] = []
    for path in paths:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file: {path}")
            _ver = struct.unpack("<I", f.read(4))[0]
            n_tensors = struct.unpack("<Q", f.read(8))[0]
            n_kv = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_kv):
                k = _read_gguf_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                v = _read_gguf_val(f, vt)
                if not any(skip in k for skip in ("tokenizer", "chat_template")):
                    meta[k] = v
            for _ in range(n_tensors):
                name = _read_gguf_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
                tt = struct.unpack("<I", f.read(4))[0]
                _off = struct.unpack("<Q", f.read(8))[0]
                if tt not in GGML_TYPES:
                    raise ValueError(f"Unknown GGML type {tt} on tensor {name} in {path}")
                bs, ts, tname = GGML_TYPES[tt]
                ne = 1
                for d in dims:
                    ne *= d
                nbytes = (ne // bs) * ts
                tensors.append((name, dims, tname, nbytes))

    arch = str(meta.get("general.architecture", "unknown"))
    blks = sorted(
        {int(t[0].split(".")[1]) for t in tensors if t[0].startswith("blk.")}
    )
    mtp_blks = {
        int(t[0].split(".")[1])
        for t in tensors
        if "nextn" in t[0] and t[0].startswith("blk.")
    }
    n_trunk = len(blks) - len(mtp_blks)

    n_experts = int(
        meta.get(f"{arch}.expert_count")
        or meta.get(f"{arch}.n_routed_experts")
        or 0
    )
    n_expert_used = int(
        meta.get(f"{arch}.expert_used_count")
        or meta.get(f"{arch}.num_experts_per_tok")
        or 0
    )

    has_output_weight = any(t[0] == "output.weight" for t in tensors)
    dense_bytes = 0
    routed_bytes = 0
    lm_head_bytes = 0
    token_embd_bytes = 0

    for name, _dims, _tname, nb in tensors:
        if name.startswith("blk."):
            bidx = int(name.split(".")[1])
            if bidx in mtp_blks:
                continue
        if "nextn" in name:
            continue
        if name == "output.weight":
            lm_head_bytes += nb
            continue
        if name == "token_embd.weight":
            token_embd_bytes += nb
            continue
        if "per_layer_token_embd" in name or "engram_embd" in name:
            # Gather-only embedding lookup tables (O(1) row fetch per token, not streamed).
            continue
        if "_exps." in name and "shexp" not in name:
            routed_bytes += nb
            continue
        dense_bytes += nb

    eff_lm_head = lm_head_bytes if has_output_weight else token_embd_bytes
    active_routed = (
        (routed_bytes * n_expert_used / n_experts)
        if (n_experts > 0 and n_expert_used > 0)
        else 0.0
    )
    active_total = dense_bytes + active_routed + eff_lm_head

    # KV geometry
    full_attn_interval = int(meta.get(f"{arch}.full_attention_interval") or 0)
    kv_src_layers = meta.get(f"{arch}.kv_source_layer_ids")
    if isinstance(kv_src_layers, list) and kv_src_layers:
        n_full_attn = len(kv_src_layers)
    elif full_attn_interval > 0:
        n_full_attn = n_trunk // full_attn_interval
    else:
        n_full_attn = n_trunk

    n_kv_heads = int(
        meta.get(f"{arch}.attention.head_count_kv")
        or meta.get(f"{arch}.num_key_value_heads")
        or 0
    )
    head_dim = int(
        meta.get(f"{arch}.attention.key_length")
        or meta.get(f"{arch}.head_dim")
        or 0
    )
    idx_k_len = int(
        meta.get(f"{arch}.attention.indexer.key_length")
        or meta.get(f"{arch}.index_head_dim")
        or 0
    )
    idx_top_k = int(
        meta.get(f"{arch}.attention.indexer.top_k")
        or meta.get(f"{arch}.index_topk")
        or 0
    )

    return ModelByteProfile(
        model_id=model_id,
        arch=arch,
        is_moe=n_experts > 0,
        n_trunk_layers=n_trunk,
        n_full_attn_layers=n_full_attn,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        indexer_key_length=idx_k_len,
        indexer_top_k=idx_top_k,
        n_experts=n_experts,
        n_expert_used=n_expert_used,
        dense_gb=round(dense_bytes / 1e9, 6),
        active_routed_gb=round(active_routed / 1e9, 6),
        lm_head_gb=round(eff_lm_head / 1e9, 6),
        active_decode_gb=round(active_total / 1e9, 6),
        tied_lm_head=not has_output_weight,
        quant_family=quant_family,
        source_verification=source_label,
    )


def compute_kv_bytes_read(
    profile: ModelByteProfile,
    ctx_tokens: int,
    kv_type_k: str = "q8_0",
    kv_type_v: str = "q8_0",
    sparse_topk_enabled: bool = False,
) -> float:
    """Compute exact KV (+ indexer K-cache) bytes read per decode token at depth `ctx_tokens`.

    Accounts for:
      - Hybrid GDN/SSM models where only `n_full_attn_layers` carry KV caches.
      - Quantized KV (`q8_0` = 34/32 B/elem, `f16` = 2 B/elem, `q4_0` = 18/32 B/elem).
      - `qwen4exp` DSA lightning indexer K-cache (`1` key head of `indexer_key_length`
        in `kv_type_k` across `n_full_attn_layers`, per `llama-memory-hybrid-idx.cpp:54-61`).
      - Sparse top-k FA (`GGML_CPU_FA_SPARSE_TOPK=1`), which caps main KV read to
        `min(ctx_tokens, indexer_top_k)` while indexer still scans all `ctx_tokens`.
    """
    if ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be non-negative, got {ctx_tokens}")
    bpe_k = KV_BYTES_PER_ELEM[kv_type_k.lower()]
    bpe_v = KV_BYTES_PER_ELEM[kv_type_v.lower()]

    eff_kv_tokens = ctx_tokens
    if sparse_topk_enabled and profile.indexer_top_k > 0:
        eff_kv_tokens = min(ctx_tokens, profile.indexer_top_k)

    main_kv_bytes = (
        profile.n_full_attn_layers
        * profile.n_kv_heads
        * profile.head_dim
        * (bpe_k + bpe_v)
        * eff_kv_tokens
    )
    # qwen4exp indexer K-cache: 1 head of indexer_key_length in kv_type_k per full-attn layer
    indexer_k_bytes = 0.0
    if profile.arch == "qwen4exp" and profile.indexer_key_length > 0:
        indexer_k_bytes = (
            profile.n_full_attn_layers
            * 1
            * profile.indexer_key_length
            * bpe_k
            * ctx_tokens
        )
    return float(main_kv_bytes + indexer_k_bytes)


def validate_era_and_topology(points: list[DecodePoint]) -> tuple[str, int, str]:
    """Fail-closed era-fence and topology-matching validator."""
    if not points:
        raise ValueError("Cannot validate an empty point list")
    eras = {p.era for p in points}
    if len(eras) > 1:
        raise EraFenceError(
            f"ERA_FENCE_VIOLATION: refusing to mix multiple eras in one regression: {sorted(eras)}"
        )
    threads = {p.threads for p in points}
    if len(threads) > 1:
        raise EraFenceError(
            f"TOPOLOGY_MISMATCH: refusing to mix thread counts in one regression: {sorted(threads)}"
        )
    era = next(iter(eras))
    nth = next(iter(threads))
    policies = sorted({p.numa_policy for p in points})
    return era, nth, ", ".join(policies)


def classify_fit_residual(n_points: int, max_abs_rel_resid_pct: float) -> str:
    """Classify OLS fit residual against INF70-TWOLINE predeclared stop bounds."""
    if n_points < 3:
        return "PARTIAL_NEED_MISSING_POINTS"
    if max_abs_rel_resid_pct <= 5.0:
        return "STOP_ON_ANSWER_LE_5PCT"
    if max_abs_rel_resid_pct > 15.0:
        return "NONLINEAR_FUTILITY_GT_15PCT"
    return "MODERATE_LINEAR_5_TO_15PCT"


def decide_ak_priority(
    residual_status: str,
    serving_model_shares: dict[str, dict[str, Any]],
    threshold_pct: float = 15.0,
) -> str:
    """Apply predeclared INF70-TWOLINE decision rule on serving models."""
    if residual_status == "PARTIAL_NEED_MISSING_POINTS":
        return "PARTIAL_NEED_MISSING_POINTS"
    if residual_status == "NONLINEAR_FUTILITY_GT_15PCT":
        return "NONLINEAR_FUTILITY_GT_15PCT"
    if not serving_model_shares:
        return "PARTIAL_NEED_MISSING_POINTS"
    any_above = any(
        info["intercept_share_pct"] > threshold_pct
        for info in serving_model_shares.values()
    )
    if any_above:
        return "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
    return "CONFIRM_BYTES_FIRST"


def fit_linear_twoline(
    fit_id: str,
    line_kind: str,
    points: list[DecodePoint],
    stream_ceiling_gbs: float,
    serving_eval_models: dict[str, tuple[float, float | None]] | None = None,
    threshold_pct: float = 15.0,
) -> LineFitResult:
    """Run strictly era-fenced OLS regression `ms_per_tok = a + b * x_gb`.

    Args:
        fit_id: Stable identifier for this regression cohort.
        line_kind: "line1_model_sweep" or "line2_ctx_sweep".
        points: Matched-era, matched-thread DecodePoint observations.
        stream_ceiling_gbs: Measured STREAM read-sum ceiling (GB/s) for this topology & era.
        serving_eval_models: Optional mapping `{name: (active_gb, measured_ms_or_none)}`
            to evaluate `a / ms_per_tok` on serving models (when measured_ms is None,
            uses the fitted projection `a + b * active_gb`).
        threshold_pct: Predeclared intercept-share decision threshold (default 15.0%).
    """
    if len(points) < 2:
        raise ValueError(f"Need >= 2 points for linear regression, got {len(points)}")
    era, nth, numa_policy = validate_era_and_topology(points)

    xs = [p.x_gb for p in points]
    ys = [p.ms_per_tok for p in points]
    n = len(points)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError(f"Zero variance in x_gb for fit {fit_id}")
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)

    slope = sxy / sxx
    intercept = my - slope * mx

    preds = [intercept + slope * x for x in xs]
    abs_rel_resids = [
        (abs(y - yh) / y) * 100.0 if y > 0 else float("inf")
        for y, yh in zip(ys, preds)
    ]
    sse = sum((y - yh) ** 2 for y, yh in zip(ys, preds))
    r2 = 1.0 - (sse / syy) if syy > 0.0 else 1.0

    implied_bw = (1000.0 / slope) if slope > 0.0 else None
    pct_stream = (
        (implied_bw / stream_ceiling_gbs) * 100.0
        if (implied_bw is not None and stream_ceiling_gbs > 0.0)
        else None
    )

    max_resid = max(abs_rel_resids)
    mean_resid = sum(abs_rel_resids) / n
    resid_status = classify_fit_residual(n, max_resid)

    point_rows: list[dict[str, Any]] = []
    for p, yh, rr in zip(points, preds, abs_rel_resids):
        signed_pct = ((p.ms_per_tok - yh) / p.ms_per_tok) * 100.0
        share_pct = (intercept / p.ms_per_tok) * 100.0
        point_rows.append(
            {
                "label": p.label,
                "model_id": p.model_id,
                "x_gb": round(p.x_gb, 6),
                "ctx_tokens": p.ctx_tokens,
                "tps": round(p.tps, 3),
                "ms_per_tok": round(p.ms_per_tok, 4),
                "pred_ms_per_tok": round(yh, 4),
                "signed_rel_resid_pct": round(signed_pct, 3),
                "abs_rel_resid_pct": round(rr, 3),
                "intercept_share_pct": round(share_pct, 2),
                "is_moe": p.is_moe,
                "is_serving_model": p.is_serving_model,
                "serving_role": p.serving_role,
                "quant_family": p.quant_family,
                "source_ref": p.source_ref,
                "notes": p.notes,
            }
        )

    shares: dict[str, dict[str, Any]] = {}
    if line_kind == "line1_model_sweep":
        if serving_eval_models is not None:
            for name, (x_gb, maybe_ref_ms) in serving_eval_models.items():
                bw_ms = slope * x_gb
                fitted_pred_ms = intercept + bw_ms
                ms_source = "measured" if maybe_ref_ms is not None else "fitted_projection"
                ref_ms = maybe_ref_ms if maybe_ref_ms is not None else fitted_pred_ms
                non_bw_total_ms = ref_ms - bw_ms
                share = (intercept / ref_ms) * 100.0
                fitted_share = (intercept / fitted_pred_ms) * 100.0
                shares[name] = {
                    "active_weight_gb": round(x_gb, 6),
                    "ref_ms_per_tok": round(ref_ms, 4),
                    "ms_source": ms_source,
                    "fitted_line_pred_ms": round(fitted_pred_ms, 4),
                    "bandwidth_component_ms": round(bw_ms, 4),
                    "fitted_intercept_ms": round(intercept, 4),
                    "intercept_share_pct": round(share, 2),
                    "fitted_line_intercept_share_pct": round(fitted_share, 2),
                    "total_non_bw_residual_ms": round(non_bw_total_ms, 4),
                    "total_non_bw_share_pct": round((non_bw_total_ms / ref_ms) * 100.0, 2),
                    "model_verdict": (
                        "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
                        if share > threshold_pct
                        else "CONFIRM_BYTES_FIRST"
                    ),
                }
        else:
            for p in points:
                if p.is_serving_model:
                    share = (intercept / p.ms_per_tok) * 100.0
                    bw_ms = slope * p.x_gb
                    fitted_pred_ms = intercept + bw_ms
                    fitted_share = (intercept / fitted_pred_ms) * 100.0
                    shares[p.label] = {
                        "active_weight_gb": round(p.x_gb, 6),
                        "ref_ms_per_tok": round(p.ms_per_tok, 4),
                        "ms_source": "measured",
                        "fitted_line_pred_ms": round(fitted_pred_ms, 4),
                        "bandwidth_component_ms": round(bw_ms, 4),
                        "fitted_intercept_ms": round(intercept, 4),
                        "intercept_share_pct": round(share, 2),
                        "fitted_line_intercept_share_pct": round(fitted_share, 2),
                        "total_non_bw_residual_ms": round(p.ms_per_tok - bw_ms, 4),
                        "total_non_bw_share_pct": round(
                            ((p.ms_per_tok - bw_ms) / p.ms_per_tok) * 100.0, 2
                        ),
                        "model_verdict": (
                            "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
                            if share > threshold_pct
                            else "CONFIRM_BYTES_FIRST"
                        ),
                    }
        verdict = decide_ak_priority(resid_status, shares, threshold_pct=threshold_pct)
    else:
        verdict = resid_status

    return LineFitResult(
        fit_id=fit_id,
        line_kind=line_kind,
        era=era,
        threads=nth,
        numa_policy=numa_policy,
        stream_ceiling_gbs=round(stream_ceiling_gbs, 2),
        n_points=n,
        intercept_ms=round(intercept, 4),
        slope_ms_per_gb=round(slope, 4),
        implied_bw_gbs=round(implied_bw, 2) if implied_bw is not None else None,
        pct_of_stream=round(pct_stream, 2) if pct_stream is not None else None,
        r2=round(r2, 6),
        max_abs_rel_resid_pct=round(max_resid, 3),
        mean_abs_rel_resid_pct=round(mean_resid, 3),
        residual_status=resid_status,
        decision_verdict=verdict,
        points=point_rows,
        serving_model_shares=shares,
    )


def validate_receipt_hygiene(doc: dict[str, Any]) -> None:
    """Enforce durable receipt hygiene: 0 '/tmp/' substrings and 0 raw integers >= 10^11."""
    serialized = json.dumps(doc, indent=2, sort_keys=False)
    if "/tmp/" in serialized:
        raise HygieneError("HYGIENE_FAIL: '/tmp/' substring found in durable receipt JSON")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            if abs(obj) >= 100_000_000_000:
                raise HygieneError(
                    f"HYGIENE_FAIL: raw integer >= 10^11 at {path}: {obj}"
                )
        elif isinstance(obj, float):
            if not math.isfinite(obj):
                raise HygieneError(f"HYGIENE_FAIL: non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(doc, "$")


def _load_profile_or_fallback(
    paths: list[Path],
    model_id: str,
    quant_family: str,
    durable_label: str,
) -> ModelByteProfile:
    if all(p.is_file() for p in paths):
        return parse_gguf_active_weights(
            paths, model_id=model_id, quant_family=quant_family, source_label=durable_label
        )
    if model_id in VERIFIED_FIXTURE_FALLBACKS:
        return ModelByteProfile(**VERIFIED_FIXTURE_FALLBACKS[model_id])
    raise FileNotFoundError(f"Missing GGUF files for {model_id}: {[str(p) for p in paths]}")


def _load_all_model_profiles(models_root: Path) -> dict[str, ModelByteProfile]:
    """Read exact active decode byte profiles directly from GGUF headers on disk."""
    specs: list[tuple[str, list[Path], str, str]] = [
        (
            "Qwen3.5-2B-UD-IQ2_M",
            [models_root / "unsloth/Qwen3.5-2B-MTP-GGUF/Qwen3.5-2B-UD-IQ2_M.gguf"],
            "IQ2_M",
            "gguf_header_live:/mnt/raid0/llm/models/unsloth/Qwen3.5-2B-MTP-GGUF/Qwen3.5-2B-UD-IQ2_M.gguf",
        ),
        (
            "KnowLine-4B-Q8_0",
            [models_root / "mradermacher/KnowLine-4B-Gen5.5-GGUF/KnowLine-4B-Gen5.5.Q8_0.gguf"],
            "Q8_0",
            "gguf_header_live:/mnt/raid0/llm/models/mradermacher/KnowLine-4B-Gen5.5-GGUF/KnowLine-4B-Gen5.5.Q8_0.gguf",
        ),
        (
            "Qwen3-4B-Instruct-Q8_0",
            [models_root / "Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q8_0.gguf"],
            "Q8_0",
            "gguf_header_live:/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q8_0.gguf",
        ),
        (
            "Qwen3-VL-30B-A3B-Q4_K_M",
            [models_root / "lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF/Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf"],
            "Q4_K_M",
            "gguf_header_live:/mnt/raid0/llm/models/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF/Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf",
        ),
        (
            "Qwen3-Coder-30B-A3B-Q4_K_M",
            [models_root / "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"],
            "Q4_K_M",
            "gguf_header_live:/mnt/raid0/llm/models/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        ),
        (
            "Qwen3.6-35B-A3B-MTP-Q8_0",
            [models_root / "Qwen3.6-35B-A3B-MTP-Q8_0.gguf"],
            "Q8_0",
            "gguf_header_live:/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
        ),
        (
            "Q38FN-GSQ-IQ3_XXS",
            [
                models_root
                / f"ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{i}-of-00002.gguf"
                for i in (1, 2)
            ],
            "IQ3_XXS",
            "gguf_header_live:/mnt/raid0/llm/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS (2 shards)",
        ),
        (
            "Q38FN-UD-IQ4_XS",
            [
                models_root
                / f"unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-0000{i}-of-00003.gguf"
                for i in (1, 2, 3)
            ],
            "UD-IQ4_XS",
            "gguf_header_live:/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS (3 shards)",
        ),
        (
            "Qwen3.8-27B-Q8_0",
            [models_root / "Qwen3.8-27B-Q8_0.gguf"],
            "Q8_0",
            "gguf_header_live:/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf",
        ),
        (
            "DS41F-MXFP4",
            [
                models_root
                / f"antirez/deepseek-v4.1-flash-gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts-0000{i}-of-00009.gguf"
                for i in range(1, 10)
            ],
            "MXFP4",
            "gguf_header_live:/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf (9 shards)",
        ),
        (
            "Bonsai-8B",
            [models_root / "Bonsai-8B.gguf"],
            "Q1_0_G128",
            "gguf_header_live:/mnt/raid0/llm/models/Bonsai-8B.gguf",
        ),
    ]

    profiles: dict[str, ModelByteProfile] = {}
    for mid, paths, qfam, label in specs:
        profiles[mid] = _load_profile_or_fallback(paths, mid, qfam, label)

    # Ephemeral quantization fixtures (verify live from /dev/shm if present, else exact verified spec)
    shm_dir = Path("/dev/shm/siliqwen_gauge_20261130")
    for mid, fname, qfam in [
        ("Qwen3.8-27B-base-IQ4_XS", "Qwen3.8-27B-base-IQ4_XS.gguf", "IQ4_XS"),
        ("Qwen3.8-27B-base-Q4_K_M", "Qwen3.8-27B-base-Q4_K_M.gguf", "Q4_K_M"),
    ]:
        profiles[mid] = _load_profile_or_fallback(
            [shm_dir / fname], mid, qfam, "gguf_header_verified_exact_shm_fixture"
        )
    # 4B-IQ3_S fixture: use verified header profile (avoid referencing scratch path in receipt)
    profiles["4B-IQ3_S"] = ModelByteProfile(**VERIFIED_FIXTURE_FALLBACKS["4B-IQ3_S"])

    # Derived A3B head=Q4_K profile (exact delta from quant_head_1_node1.json: -254.27968 MB on output.weight)
    a3b = profiles["Qwen3.6-35B-A3B-MTP-Q8_0"]
    q4k_head_gb = round(286_064_640 / 1e9, 6)
    profiles["Qwen3.6-35B-A3B-headQ4K"] = ModelByteProfile(
        model_id="Qwen3.6-35B-A3B-headQ4K",
        arch=a3b.arch,
        is_moe=True,
        n_trunk_layers=a3b.n_trunk_layers,
        n_full_attn_layers=a3b.n_full_attn_layers,
        n_kv_heads=a3b.n_kv_heads,
        head_dim=a3b.head_dim,
        indexer_key_length=a3b.indexer_key_length,
        indexer_top_k=a3b.indexer_top_k,
        n_experts=a3b.n_experts,
        n_expert_used=a3b.n_expert_used,
        dense_gb=a3b.dense_gb,
        active_routed_gb=a3b.active_routed_gb,
        lm_head_gb=q4k_head_gb,
        active_decode_gb=round(a3b.dense_gb + a3b.active_routed_gb + q4k_head_gb, 6),
        tied_lm_head=False,
        quant_family="Q8_0+Q4_K_head",
        source_verification="derived_from_a3b_gguf_and_quant_head_1_node1.json",
    )
    return profiles


def _parse_q38fn_oct_depth_summary(summary_md: Path) -> list[tuple[int, float]]:
    """Parse durable E21 Q38FN 48T MTP depth sweep table from SUMMARY.md."""
    text = summary_md.read_text()
    rows: list[tuple[int, float]] = []
    in_decode = False
    for line in text.splitlines():
        if line.startswith("## Decode at depth with MTP"):
            in_decode = True
            continue
        if in_decode and line.startswith("## "):
            break
        if in_decode and line.startswith("|"):
            m = re.match(r"^\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|", line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2))))
    return rows


def build_inf70_twoline_receipt(
    research_root: Path,
    models_root: Path = Path("/mnt/raid0/llm/models"),
) -> dict[str, Any]:
    """Build complete, strictly era-fenced INF70-TWOLINE analysis receipt."""
    c26_dir = research_root / "data/c26-campaign-20261130"
    profiles = _load_all_model_profiles(models_root)

    # Load durable E22 JSON receipts
    j_qhead = json.loads((c26_dir / "quant_head_1_node1.json").read_text())
    j_tlb = json.loads((c26_dir / "post1129_cpu_hugepage_tlb_probe_node1.json").read_text())
    j_sili = json.loads((c26_dir / "quant_siliqwen_cpu_zero_overhead.json").read_text())
    j_splitkv_n1 = json.loads((c26_dir / "c26_cpu_splitkv_maxn_abba_node1_local.json").read_text())
    j_recal_a3b = json.loads((c26_dir / "c26_post1129_specdec_recal_a3b_24t_node1.json").read_text())
    j_vbmi = json.loads((c26_dir / "c26_iqk_vbmi_iq23_smoke_59536262b.json").read_text())
    j_ds41f = json.loads((c26_dir / "c26_ds41f_post1129_recheck_59536262b.json").read_text())
    j_ds41f_prof = json.loads((c26_dir / "ds41f_np4_final_35h.json").read_text())
    j_c27_48t = json.loads((c26_dir / "c27_vs_v10_cpu_48t_gate_nodes23.json").read_text())
    j_recal_q38 = json.loads((c26_dir / "c26_post1129_specdec_recal_q38fn_48t_nodes23.json").read_text())

    # ------------------------------------------------------------------
    # 1. E22 PRIMARY LINE 1 — 24T Node 1 (--membind=1, STREAM q1=123.2 GB/s)
    # ------------------------------------------------------------------
    a3b_q4h_tps = float(j_qhead["a3b_q8_head_q4k"]["bench_24t"]["q4k_head_tg128"])
    a3b_base_tps = float(j_qhead["a3b_q8_head_q4k"]["bench_24t"]["base_head_tg128"])
    kl4b_nohp0_tps = float(j_tlb["knowline4b"]["summary"]["nommap_nohp0"]["tg128_mean"])
    q27_iq4_tps = float(j_sili["results"]["IQ4_XS"]["base_tg64"])
    q27_q4k_tps = float(j_sili["results"]["Q4_K_M"]["base_tg64"])
    q27_q4k_b7_rep1_tps = float(j_qhead["qwen38_27b_q4km_head_q4k"]["bench_24t"]["legs"][0]["tg128"])
    q27_q4k_b7_mean_tps = float(j_qhead["qwen38_27b_q4km_head_q4k"]["bench_24t"]["base_head_tg128"])

    pts_e22_24t_pooled = [
        DecodePoint(
            label="A3B_Q8_0 (head=Q4_K)",
            model_id="Qwen3.6-35B-A3B-headQ4K",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["Qwen3.6-35B-A3B-headQ4K"].active_decode_gb,
            tps=a3b_q4h_tps,
            ms_per_tok=1000.0 / a3b_q4h_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_head_q4k_variant",
            quant_family="Q8_0+Q4_K_head",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_head_1_node1.json",
            notes="C26 ce91b69d2, llama-bench tg128, 3-rep ABBA, --mmap 0, NOHUGEPAGE=0",
        ),
        DecodePoint(
            label="Qwen3.6-35B-A3B Q8_0",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb,
            tps=a3b_base_tps,
            ms_per_tok=1000.0 / a3b_base_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_head_1_node1.json",
            notes="C26 ce91b69d2, llama-bench tg128, 3-rep ABBA, --mmap 0, NOHUGEPAGE=0",
        ),
        DecodePoint(
            label="KnowLine-4B Q8_0",
            model_id="KnowLine-4B-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["KnowLine-4B-Q8_0"].active_decode_gb,
            tps=kl4b_nohp0_tps,
            ms_per_tok=1000.0 / kl4b_nohp0_tps,
            is_moe=False,
            is_serving_model=False,
            serving_role="dense_4b_control",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/post1129_cpu_hugepage_tlb_probe_node1.json",
            notes="C26 ce91b69d2, llama-bench tg128, 3-rep nommap_nohp0 (0.78% dTLB)",
        ),
        DecodePoint(
            label="Qwen3.8-27B IQ4_XS",
            model_id="Qwen3.8-27B-base-IQ4_XS",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["Qwen3.8-27B-base-IQ4_XS"].active_decode_gb,
            tps=q27_iq4_tps,
            ms_per_tok=1000.0 / q27_iq4_tps,
            is_moe=False,
            is_serving_model=True,
            serving_role="architect_critic_27b_iq4xs",
            quant_family="IQ4_XS",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_siliqwen_cpu_zero_overhead.json",
            notes="C26 ce91b69d2, llama-bench tg64, 2-rep base ABBA, --mmap 0",
        ),
        DecodePoint(
            label="Qwen3.8-27B Q4_K_M",
            model_id="Qwen3.8-27B-base-Q4_K_M",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["Qwen3.8-27B-base-Q4_K_M"].active_decode_gb,
            tps=q27_q4k_tps,
            ms_per_tok=1000.0 / q27_q4k_tps,
            is_moe=False,
            is_serving_model=True,
            serving_role="architect_critic_27b_q4km",
            quant_family="Q4_K_M",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_siliqwen_cpu_zero_overhead.json",
            notes="C26 ce91b69d2, llama-bench tg64, 2-rep base ABBA, --mmap 0",
        ),
    ]
    fit_e22_24t_pooled = fit_linear_twoline(
        fit_id="E22_24T_LINE1_POOLED_5MODELS",
        line_kind="line1_model_sweep",
        points=pts_e22_24t_pooled,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
        serving_eval_models={
            "A3B_Q8_0_24t": (
                profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb,
                1000.0 / a3b_base_tps,
            ),
            "A3B_headQ4K_24t": (
                profiles["Qwen3.6-35B-A3B-headQ4K"].active_decode_gb,
                1000.0 / a3b_q4h_tps,
            ),
            "Qwen3.8_27B_IQ4_XS_24t": (
                profiles["Qwen3.8-27B-base-IQ4_XS"].active_decode_gb,
                1000.0 / q27_iq4_tps,
            ),
            "Qwen3.8_27B_Q4_K_M_24t": (
                profiles["Qwen3.8-27B-base-Q4_K_M"].active_decode_gb,
                1000.0 / q27_q4k_tps,
            ),
            "Qwen3.8_27B_Q8_0_24t_projected": (
                profiles["Qwen3.8-27B-Q8_0"].active_decode_gb,
                None,
            ),
        },
    )

    # Dense-only sensitivity on E22 24T (all qwen35 dense architecture)
    pts_e22_24t_dense = [p for p in pts_e22_24t_pooled if not p.is_moe]
    fit_e22_24t_dense = fit_linear_twoline(
        fit_id="E22_24T_LINE1_DENSE_3MODELS",
        line_kind="line1_model_sweep",
        points=pts_e22_24t_dense,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
    )

    # Strict NOHUGEPAGE=0 sensitivity (B6+B7 rep1 and B7 3-rep mean)
    pts_e22_24t_nohp0_r1 = pts_e22_24t_pooled[:3] + [
        DecodePoint(
            label="Qwen3.8-27B Q4_K_M (B7 rep1)",
            model_id="Qwen3.8-27B-base-Q4_K_M",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=profiles["Qwen3.8-27B-base-Q4_K_M"].active_decode_gb,
            tps=q27_q4k_b7_rep1_tps,
            ms_per_tok=1000.0 / q27_q4k_b7_rep1_tps,
            is_moe=False,
            is_serving_model=True,
            serving_role="architect_critic_27b_q4km",
            quant_family="Q4_K_M",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_head_1_node1.json",
            notes="B7 rep1 clean leg (reps 2-3 dropped 5.94->4.76/4.64, mean 5.11)",
        )
    ]
    fit_e22_24t_nohp0_r1 = fit_linear_twoline(
        fit_id="E22_24T_LINE1_STRICT_NOHP0_REP1",
        line_kind="line1_model_sweep",
        points=pts_e22_24t_nohp0_r1,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
    )

    # Within-model A3B perturbation check (exact delta of -0.25428 GB on output.weight)
    a3b_delta_gb = (
        profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb
        - profiles["Qwen3.6-35B-A3B-headQ4K"].active_decode_gb
    )
    a3b_delta_ms = (1000.0 / a3b_base_tps) - (1000.0 / a3b_q4h_tps)
    a3b_within_slope = a3b_delta_ms / a3b_delta_gb
    a3b_within_bw = 1000.0 / a3b_within_slope
    a3b_within_intercept = (1000.0 / a3b_base_tps) - (
        a3b_within_slope * profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb
    )
    a3b_within_model_check = {
        "description": "Zero-architecture-confound within-model delta on A3B_Q8_0 (output.weight Q8_0 -> Q4_K)",
        "source_ref": "data/c26-campaign-20261130/quant_head_1_node1.json",
        "delta_weight_gb": round(a3b_delta_gb, 6),
        "delta_ms_per_tok": round(a3b_delta_ms, 4),
        "slope_ms_per_gb": round(a3b_within_slope, 4),
        "implied_bw_gbs": round(a3b_within_bw, 2),
        "pct_of_stream_123_2": round((a3b_within_bw / E22_STREAM_CEILINGS_GBS["q1_24t_membind"]) * 100.0, 2),
        "implied_intercept_ms": round(a3b_within_intercept, 4),
        "intercept_share_pct_on_a3b": round(
            (a3b_within_intercept / (1000.0 / a3b_base_tps)) * 100.0, 2
        ),
        "b7_27b_mean_sensitivity_note": (
            f"Including B7 27B 3-rep mean ({q27_q4k_b7_mean_tps:.2f} t/s with reps 2-3 slowdown) "
            "pulls slope to 12.44 ms/GB (80.4 GB/s) and intercept to -1.73 ms (9.73% max resid); "
            "B4 base (6.24 t/s) and B7 rep1 (5.94 t/s) both recover 97.6-101.3 GB/s (79-82% STREAM)."
        ),
    }

    # ------------------------------------------------------------------
    # 2. E22 PRIMARY LINE 1 — 48T Half (--interleave=0,1, STREAM=248.8 GB/s, GGML_IQK=1)
    # ------------------------------------------------------------------
    t2b_48t = float(j_vbmi["decode_abba"]["Qwen3.5-2B-UD-IQ2_M"]["48T"]["summary"]["B_tg128"])
    t4b_iq3s_48t = float(j_vbmi["decode_abba"]["4B-IQ3_S"]["48T"]["summary"]["B_tg128"])
    tq38_iq3xxs_48t = float(j_vbmi["decode_abba"]["Q38FN-GSQ-IQ3_XXS"]["48T"]["summary"]["B_tg128"])
    ds41f_48t_arm = next(a for a in j_ds41f["arms"] if a["arm"] == "48t_half_01")
    tds41f_48t = float(ds41f_48t_arm["runs"]["np1"]["steady_tps"])
    # Durable progress-logged E22 48T GGML_IQK=1 rows (git-committed progress reports)
    tvl30b_48t = 64.1   # progress/2026-11/2026-11-29.md:38 (C23 48T half --interleave=0,1, D=0 plain)
    tq38_ud_48t_p5a = 22.94  # progress/2026-11/2026-11-30-c25-overnight.md:184 (P5a 48T --no-mmap --interleave=0,1 tg64)

    p_2b_48t = DecodePoint(
        label="Qwen3.5-2B-UD-IQ2_M",
        model_id="Qwen3.5-2B-UD-IQ2_M",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["Qwen3.5-2B-UD-IQ2_M"].active_decode_gb,
        tps=t2b_48t,
        ms_per_tok=1000.0 / t2b_48t,
        is_moe=False,
        is_serving_model=False,
        serving_role="small_dense_iq2_control",
        quant_family="IQ2_M",
        ctx_tokens=0,
        source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
        notes="C26 59536262b, GGML_IQK=1 VBMI=1, llama-bench tg128, preflight 527.4 GB/s",
    )
    p_vl30b_48t = DecodePoint(
        label="Qwen3-VL-30B-A3B Q4_K_M",
        model_id="Qwen3-VL-30B-A3B-Q4_K_M",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["Qwen3-VL-30B-A3B-Q4_K_M"].active_decode_gb,
        tps=tvl30b_48t,
        ms_per_tok=1000.0 / tvl30b_48t,
        is_moe=True,
        is_serving_model=True,
        serving_role="vision_moe_serving",
        quant_family="Q4_K_M",
        ctx_tokens=749,
        source_ref="progress/2026-11/2026-11-29.md#L38",
        notes="C23 5b1b1b733, GGML_IQK=1, 48T half --interleave=0,1, plain D=0 served",
    )
    p_4b_iq3s_48t = DecodePoint(
        label="4B-IQ3_S",
        model_id="4B-IQ3_S",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["4B-IQ3_S"].active_decode_gb,
        tps=t4b_iq3s_48t,
        ms_per_tok=1000.0 / t4b_iq3s_48t,
        is_moe=False,
        is_serving_model=False,
        serving_role="iq3s_dequant_control",
        quant_family="IQ3_S",
        ctx_tokens=0,
        source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
        notes="C26 59536262b, GGML_IQK=1 IQ3S_VBMI=1, compute/dequant-CPI heavy",
    )
    p_q38_iq3xxs_48t = DecodePoint(
        label="Q38FN-GSQ-IQ3_XXS",
        model_id="Q38FN-GSQ-IQ3_XXS",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["Q38FN-GSQ-IQ3_XXS"].active_decode_gb,
        tps=tq38_iq3xxs_48t,
        ms_per_tok=1000.0 / tq38_iq3xxs_48t,
        is_moe=True,
        is_serving_model=False,
        serving_role="q38fn_iq3xxs_variant",
        quant_family="IQ3_XXS",
        ctx_tokens=0,
        source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
        notes="C26 59536262b, GGML_IQK=1 VBMI_IQ23=1, IQ3_XXS LUT dequant + qwen4exp HC",
    )
    p_q38_ud_48t = DecodePoint(
        label="Q38FN UD-IQ4_XS (P5a)",
        model_id="Q38FN-UD-IQ4_XS",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["Q38FN-UD-IQ4_XS"].active_decode_gb,
        tps=tq38_ud_48t_p5a,
        ms_per_tok=1000.0 / tq38_ud_48t_p5a,
        is_moe=True,
        is_serving_model=True,
        serving_role="architect_general_serving",
        quant_family="UD-IQ4_XS",
        ctx_tokens=0,
        source_ref="progress/2026-11/2026-11-30-c25-overnight.md#L184",
        notes="C25 P5a, GGML_IQK=1 NOHUGEPAGE=1, 48T --no-mmap --interleave=0,1 tg64, preflight 545 GB/s",
    )
    p_ds41f_48t = DecodePoint(
        label="DS41F MXFP4 (np=1)",
        model_id="DS41F-MXFP4",
        era=ERA_E22,
        threads=48,
        numa_policy="half_01_interleave01",
        x_gb=profiles["DS41F-MXFP4"].active_decode_gb,
        tps=tds41f_48t,
        ms_per_tok=1000.0 / tds41f_48t,
        is_moe=True,
        is_serving_model=True,
        serving_role="ds41f_purecpu_candidate",
        quant_family="MXFP4",
        ctx_tokens=801,
        source_ref="data/c26-campaign-20261130/c26_ds41f_post1129_recheck_59536262b.json",
        notes="C26 59536262b (#35h-cpu), 48T half --interleave=0,1, llama-server np=1 D=0",
    )

    # 48T BW-bound cohort (100% git-durable, excluding IQ3 compute-bound & qwen4exp HC outliers)
    # Predict A3B & 27B & evaluate Q38FN-UD against the 196.5 GB/s BW line
    fit_e22_48t_bw = fit_linear_twoline(
        fit_id="E22_48T_LINE1_BW_BOUND_3MODELS",
        line_kind="line1_model_sweep",
        points=[p_2b_48t, p_vl30b_48t, p_ds41f_48t],
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["half_48t_interleave"],
        serving_eval_models={
            "VL_30B_A3B_48t": (
                profiles["Qwen3-VL-30B-A3B-Q4_K_M"].active_decode_gb,
                1000.0 / tvl30b_48t,
            ),
            "A3B_Q8_0_48t_predicted": (
                profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb,
                None,
            ),
            "Q38FN_UD_IQ4_XS_48t": (
                profiles["Q38FN-UD-IQ4_XS"].active_decode_gb,
                1000.0 / tq38_ud_48t_p5a,
            ),
            "DS41F_MXFP4_48t": (
                profiles["DS41F-MXFP4"].active_decode_gb,
                1000.0 / tds41f_48t,
            ),
            "Qwen3.8_27B_Q8_0_48t_projected": (
                profiles["Qwen3.8-27B-Q8_0"].active_decode_gb,
                None,
            ),
        },
    )

    # 48T 4-model durable including Q38FN-UD P5a
    fit_e22_48t_with_q38 = fit_linear_twoline(
        fit_id="E22_48T_LINE1_BW_PLUS_Q38FN_4MODELS",
        line_kind="line1_model_sweep",
        points=[p_2b_48t, p_vl30b_48t, p_q38_ud_48t, p_ds41f_48t],
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["half_48t_interleave"],
    )

    # 48T ALL 6 durable models (incl. IQ3_S and IQ3_XXS -> exposes >15% dequant-CPI nonlinearity!)
    fit_e22_48t_all6 = fit_linear_twoline(
        fit_id="E22_48T_LINE1_POOLED_ALL6_INCL_IQ3",
        line_kind="line1_model_sweep",
        points=[
            p_2b_48t,
            p_vl30b_48t,
            p_4b_iq3s_48t,
            p_q38_iq3xxs_48t,
            p_q38_ud_48t,
            p_ds41f_48t,
        ],
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["half_48t_interleave"],
    )

    # 48T same-session VBMI smoke only (3 models, mixed IQ2/IQ3 -> >15% nonlinearity)
    fit_e22_48t_vbmi3 = fit_linear_twoline(
        fit_id="E22_48T_LINE1_VBMI_SAMESESSION_3MODELS",
        line_kind="line1_model_sweep",
        points=[p_2b_48t, p_4b_iq3s_48t, p_q38_iq3xxs_48t],
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["half_48t_interleave"],
    )

    # ------------------------------------------------------------------
    # 3. E22 96T Whole-Socket (--interleave=all, STREAM=485.9 GB/s interleave)
    # ------------------------------------------------------------------
    t2b_96t = float(j_vbmi["decode_abba"]["Qwen3.5-2B-UD-IQ2_M"]["96T"]["summary"]["B_tg128"])
    t4b_iq3s_96t = float(j_vbmi["decode_abba"]["4B-IQ3_S"]["96T"]["summary"]["B_tg128"])
    tq38_iq3xxs_96t = float(j_vbmi["decode_abba"]["Q38FN-GSQ-IQ3_XXS"]["96T"]["summary"]["B_tg128"])
    ds41f_96t_arm = next(a for a in j_ds41f["arms"] if a["arm"] == "96t_interleave")
    tds41f_96t = float(ds41f_96t_arm["runs"]["np1"]["steady_tps"])

    pts_e22_96t = [
        DecodePoint(
            label="Qwen3.5-2B-UD-IQ2_M (96T)",
            model_id="Qwen3.5-2B-UD-IQ2_M",
            era=ERA_E22,
            threads=96,
            numa_policy="socket_96t_interleave_all",
            x_gb=profiles["Qwen3.5-2B-UD-IQ2_M"].active_decode_gb,
            tps=t2b_96t,
            ms_per_tok=1000.0 / t2b_96t,
            is_moe=False,
            is_serving_model=False,
            serving_role="small_dense_control",
            quant_family="IQ2_M",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
        ),
        DecodePoint(
            label="4B-IQ3_S (96T)",
            model_id="4B-IQ3_S",
            era=ERA_E22,
            threads=96,
            numa_policy="socket_96t_interleave_all",
            x_gb=profiles["4B-IQ3_S"].active_decode_gb,
            tps=t4b_iq3s_96t,
            ms_per_tok=1000.0 / t4b_iq3s_96t,
            is_moe=False,
            is_serving_model=False,
            serving_role="iq3s_dequant_control",
            quant_family="IQ3_S",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
            notes="Slower at 96T (25.97 ms) than 48T (24.78 ms) due to cross-node barrier overhead",
        ),
        DecodePoint(
            label="Q38FN-GSQ-IQ3_XXS (96T)",
            model_id="Q38FN-GSQ-IQ3_XXS",
            era=ERA_E22,
            threads=96,
            numa_policy="socket_96t_interleave_all",
            x_gb=profiles["Q38FN-GSQ-IQ3_XXS"].active_decode_gb,
            tps=tq38_iq3xxs_96t,
            ms_per_tok=1000.0 / tq38_iq3xxs_96t,
            is_moe=True,
            is_serving_model=False,
            serving_role="q38fn_iq3xxs_variant",
            quant_family="IQ3_XXS",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/c26_iqk_vbmi_iq23_smoke_59536262b.json",
            notes="Slower at 96T (45.83 ms) than 48T (39.28 ms) due to 4-node sync across 5,410 barriers",
        ),
        DecodePoint(
            label="DS41F MXFP4 (96T np=1)",
            model_id="DS41F-MXFP4",
            era=ERA_E22,
            threads=96,
            numa_policy="socket_96t_interleave_all",
            x_gb=profiles["DS41F-MXFP4"].active_decode_gb,
            tps=tds41f_96t,
            ms_per_tok=1000.0 / tds41f_96t,
            is_moe=True,
            is_serving_model=True,
            serving_role="ds41f_purecpu_candidate",
            quant_family="MXFP4",
            ctx_tokens=801,
            source_ref="data/c26-campaign-20261130/c26_ds41f_post1129_recheck_59536262b.json",
        ),
    ]
    fit_e22_96t = fit_linear_twoline(
        fit_id="E22_96T_LINE1_4MODELS",
        line_kind="line1_model_sweep",
        points=pts_e22_96t,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["socket_96t_interleave"],
    )

    # Direct E22 96T microarchitectural barrier check from ds41f_np4_final_35h.json
    ds_wall_ms = float(j_ds41f_prof["total_wall_us"]) / 1000.0
    ds_comp_ms = float(j_ds41f_prof["total_compute_us"]) / 1000.0
    ds_barrier_overhead_ms = ds_wall_ms - ds_comp_ms
    e22_ds41f_profiler_crosscheck = {
        "source_ref": "data/c26-campaign-20261130/ds41f_np4_final_35h.json",
        "model_id": "DS41F-MXFP4",
        "threads": int(j_ds41f_prof["n_threads"]),
        "n_nodes": int(j_ds41f_prof["n_nodes"]),
        "barriers_per_eval": round(float(j_ds41f_prof["barriers"]), 1),
        "total_wall_ms": round(ds_wall_ms, 3),
        "total_compute_ms": round(ds_comp_ms, 3),
        "wall_minus_compute_sync_ms": round(ds_barrier_overhead_ms, 3),
        "sync_barrier_share_pct": round((ds_barrier_overhead_ms / ds_wall_ms) * 100.0, 2),
        "expert_mul_mat_id_wall_gbs": round(
            float(j_ds41f_prof["paths"][1]["GBs_on_wall"]), 2
        ),
        "dense_mul_mat_wall_gbs": round(
            float(j_ds41f_prof["paths"][0]["GBs_on_wall"]), 2
        ),
        "lm_head_wall_gbs": round(
            float(j_ds41f_prof["paths"][2]["GBs_on_wall"]), 2
        ),
    }

    # ------------------------------------------------------------------
    # 4. E22 PRIMARY LINE 2 — Context Sweep (24T Node 1 A3B D=0, q8_0 KV)
    # ------------------------------------------------------------------
    a3b_prof = profiles["Qwen3.6-35B-A3B-MTP-Q8_0"]
    a3b_kv_bpt = compute_kv_bytes_read(a3b_prof, 1, "q8_0", "q8_0")
    a3b_smaps_nohp1_d0 = float(j_tlb["a3b"]["smaps_live"]["mmap0_nohp1"]["tg_tps"])
    a3b_b3_d6k_tps = float(j_splitkv_n1["summary"]["d6k_maxn8_tg"])
    a3b_b3_d24k_tps = float(j_splitkv_n1["summary"]["d24k_maxn8_tg"])
    a3b_b3_d6k_p = int(j_splitkv_n1["legs"][0]["depths"]["d6k"]["prompt_n"])
    a3b_b3_d24k_p = int(j_splitkv_n1["legs"][0]["depths"]["d24k"]["prompt_n"])

    # B4 D0_no_spec legs
    b4_d0_legs = [lg for lg in j_recal_a3b["legs"] if lg["config"] == "D0_no_spec"]
    b4_d4k_r1 = next(lg for lg in b4_d0_legs if lg["depth"] == "d4k" and lg["rep"] == 1)
    b4_d16k_r1 = next(lg for lg in b4_d0_legs if lg["depth"] == "d16k" and lg["rep"] == 1)
    b4_d4k_mean_tps = float(j_recal_a3b["summary"]["D0_no_spec"]["d4k"]["mean_tg"])
    b4_d16k_mean_tps = float(j_recal_a3b["summary"]["D0_no_spec"]["d16k"]["mean_tg"])

    pts_e22_line2_a3b_strict = [
        DecodePoint(
            label="A3B d0 (live server nohp=1)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=0.0,
            tps=a3b_smaps_nohp1_d0,
            ms_per_tok=1000.0 / a3b_smaps_nohp1_d0,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/post1129_cpu_hugepage_tlb_probe_node1.json",
            notes="C26 ce91b69d2, llama-server --no-mmap NOHUGEPAGE=1 D=0",
        ),
        DecodePoint(
            label=f"A3B d6k (p={a3b_b3_d6k_p}, maxn=8)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, a3b_b3_d6k_p, "q8_0", "q8_0") / 1e9,
            tps=a3b_b3_d6k_tps,
            ms_per_tok=1000.0 / a3b_b3_d6k_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=a3b_b3_d6k_p,
            source_ref="data/c26-campaign-20261130/c26_cpu_splitkv_maxn_abba_node1_local.json",
            notes="C26 ce91b69d2, llama-server --no-mmap NOHUGEPAGE=1 D=0 -ctk q8_0 -ctv q8_0 (3 reps)",
        ),
        DecodePoint(
            label=f"A3B d24k (p={a3b_b3_d24k_p}, maxn=8)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, a3b_b3_d24k_p, "q8_0", "q8_0") / 1e9,
            tps=a3b_b3_d24k_tps,
            ms_per_tok=1000.0 / a3b_b3_d24k_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=a3b_b3_d24k_p,
            source_ref="data/c26-campaign-20261130/c26_cpu_splitkv_maxn_abba_node1_local.json",
            notes="C26 ce91b69d2, llama-server --no-mmap NOHUGEPAGE=1 D=0 -ctk q8_0 -ctv q8_0 (3 reps)",
        ),
    ]
    fit_e22_line2_a3b_strict = fit_linear_twoline(
        fit_id="E22_24T_LINE2_A3B_STRICT_SERVER_3DEPTHS",
        line_kind="line2_ctx_sweep",
        points=pts_e22_line2_a3b_strict,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
    )

    # All-5-depth quiet sweep (adds B4 rep1 d4k/d16k and B7 d0)
    pts_e22_line2_a3b_5quiet = [
        DecodePoint(
            label="A3B d0 (B7 base)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=0.0,
            tps=a3b_base_tps,
            ms_per_tok=1000.0 / a3b_base_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/quant_head_1_node1.json",
        ),
        DecodePoint(
            label=f"A3B d4k (p={b4_d4k_r1['prompt_n']}, B4 rep1)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, int(b4_d4k_r1["prompt_n"]), "q8_0", "q8_0") / 1e9,
            tps=float(b4_d4k_r1["tg_tps"]),
            ms_per_tok=1000.0 / float(b4_d4k_r1["tg_tps"]),
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=int(b4_d4k_r1["prompt_n"]),
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_a3b_24t_node1.json",
        ),
        pts_e22_line2_a3b_strict[1],
        DecodePoint(
            label=f"A3B d16k (p={b4_d16k_r1['prompt_n']}, B4 rep1)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, int(b4_d16k_r1["prompt_n"]), "q8_0", "q8_0") / 1e9,
            tps=float(b4_d16k_r1["tg_tps"]),
            ms_per_tok=1000.0 / float(b4_d16k_r1["tg_tps"]),
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=int(b4_d16k_r1["prompt_n"]),
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_a3b_24t_node1.json",
        ),
        pts_e22_line2_a3b_strict[2],
    ]
    fit_e22_line2_a3b_5quiet = fit_linear_twoline(
        fit_id="E22_24T_LINE2_A3B_ALL5_QUIET",
        line_kind="line2_ctx_sweep",
        points=pts_e22_line2_a3b_5quiet,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
    )

    # Raw-mean sensitivity (including B4 rep2 d16k contention dip 19.68 t/s -> mean 21.63 t/s)
    pts_e22_line2_a3b_5raw = [
        pts_e22_line2_a3b_5quiet[0],
        DecodePoint(
            label=f"A3B d4k (p={b4_d4k_r1['prompt_n']}, B4 mean)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, int(b4_d4k_r1["prompt_n"]), "q8_0", "q8_0") / 1e9,
            tps=b4_d4k_mean_tps,
            ms_per_tok=1000.0 / b4_d4k_mean_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=int(b4_d4k_r1["prompt_n"]),
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_a3b_24t_node1.json",
        ),
        pts_e22_line2_a3b_strict[1],
        DecodePoint(
            label=f"A3B d16k (p={b4_d16k_r1['prompt_n']}, B4 mean)",
            model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
            era=ERA_E22,
            threads=24,
            numa_policy="node1_membind1",
            x_gb=compute_kv_bytes_read(a3b_prof, int(b4_d16k_r1["prompt_n"]), "q8_0", "q8_0") / 1e9,
            tps=b4_d16k_mean_tps,
            ms_per_tok=1000.0 / b4_d16k_mean_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="frontdoor_serving",
            quant_family="Q8_0",
            ctx_tokens=int(b4_d16k_r1["prompt_n"]),
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_a3b_24t_node1.json",
            notes="Includes rep2 dip (23.59 -> 19.68 t/s)",
        ),
        pts_e22_line2_a3b_strict[2],
    ]
    fit_e22_line2_a3b_5raw = fit_linear_twoline(
        fit_id="E22_24T_LINE2_A3B_ALL5_RAW_MEANS",
        line_kind="line2_ctx_sweep",
        points=pts_e22_line2_a3b_5raw,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["q1_24t_membind"],
    )

    # Secondary E22 Line 2 — Q38FN 48T Nodes 2+3 default-env (no-IQK, FA_SPARSE_TOPK=0, q8_0 KV+idx)
    q38_prof = profiles["Q38FN-UD-IQ4_XS"]
    q38_d0_tps = float(j_c27_48t["bench_48t_abba"]["Q38FN_UD_IQ4_XS"]["c27_tg128"])
    q38_d4k_tps = float(j_recal_q38["summary"]["D0_no_spec"]["d4k"]["mean_tg"])
    q38_d16k_tps = float(j_recal_q38["summary"]["D0_no_spec"]["d16k"]["mean_tg"])
    q38_d4k_p = int(
        next(lg["prompt_n"] for lg in j_recal_q38["legs"] if lg["depth"] == "d4k")
    )
    q38_d16k_p = int(
        next(lg["prompt_n"] for lg in j_recal_q38["legs"] if lg["depth"] == "d16k")
    )
    pts_e22_line2_q38_48t = [
        DecodePoint(
            label="Q38FN d0 (C27 bench default-env)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E22,
            threads=48,
            numa_policy="nodes23_interleave23",
            x_gb=0.0,
            tps=q38_d0_tps,
            ms_per_tok=1000.0 / q38_d0_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="UD-IQ4_XS",
            ctx_tokens=0,
            source_ref="data/c26-campaign-20261130/c27_vs_v10_cpu_48t_gate_nodes23.json",
            notes="GGML_IQK unset, FA_SPARSE_TOPK=0, NOHUGEPAGE=1",
        ),
        DecodePoint(
            label=f"Q38FN d4k (p={q38_d4k_p}, D0 default-env)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E22,
            threads=48,
            numa_policy="nodes23_interleave23",
            x_gb=compute_kv_bytes_read(q38_prof, q38_d4k_p, "q8_0", "q8_0", False) / 1e9,
            tps=q38_d4k_tps,
            ms_per_tok=1000.0 / q38_d4k_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="UD-IQ4_XS",
            ctx_tokens=q38_d4k_p,
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_q38fn_48t_nodes23.json",
            notes="GGML_IQK unset, FA_SPARSE_TOPK=0, -ctk q8_0 -ctv q8_0 (KV+idx = 14,688 B/tok)",
        ),
        DecodePoint(
            label=f"Q38FN d16k (p={q38_d16k_p}, D0 default-env)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E22,
            threads=48,
            numa_policy="nodes23_interleave23",
            x_gb=compute_kv_bytes_read(q38_prof, q38_d16k_p, "q8_0", "q8_0", False) / 1e9,
            tps=q38_d16k_tps,
            ms_per_tok=1000.0 / q38_d16k_tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="UD-IQ4_XS",
            ctx_tokens=q38_d16k_p,
            source_ref="data/c26-campaign-20261130/c26_post1129_specdec_recal_q38fn_48t_nodes23.json",
            notes="GGML_IQK unset, FA_SPARSE_TOPK=0, -ctk q8_0 -ctv q8_0 (KV+idx = 14,688 B/tok)",
        ),
    ]
    fit_e22_line2_q38_48t = fit_linear_twoline(
        fit_id="E22_48T_LINE2_Q38FN_D0_DEFAULT_ENV_3DEPTHS",
        line_kind="line2_ctx_sweep",
        points=pts_e22_line2_q38_48t,
        stream_ceiling_gbs=E22_STREAM_CEILINGS_GBS["half_48t_interleave"],
    )

    # ------------------------------------------------------------------
    # 5. STRICTLY SEPARATE E21 HISTORICAL COMPARISON (NEVER MIXED WITH E22)
    # ------------------------------------------------------------------
    # E21-A: Pre-BIOS DDR5-4800 DF-OFF 32T llama-bench (2026-07-19, durable data/cpu-model-characterization/)
    j_e21_bonsai = json.loads(
        (research_root / "data/cpu-model-characterization/20260719_cpu_lane_bonsai8b/llama_bench_stdout.json").read_text()
    )
    j_e21_4b_q8 = json.loads(
        (research_root / "data/cpu-model-characterization/20260719_cpu_lane_qwen3_4b_instruct_2507_q8_managed/llama_bench_stdout.json").read_text()
    )
    j_e21_4b_bf16 = json.loads(
        (research_root / "data/cpu-model-characterization/20260719_cpu_lane_qwen3_4b_instruct_2507_bf16_managed/llama_bench_stdout.json").read_text()
    )
    t_e21_bonsai = float(next(r["avg_ts"] for r in j_e21_bonsai if r.get("n_gen", 0) > 0))
    t_e21_4b_q8 = float(next(r["avg_ts"] for r in j_e21_4b_q8 if r.get("n_gen", 0) > 0))
    t_e21_4b_bf16 = float(next(r["avg_ts"] for r in j_e21_4b_bf16 if r.get("n_gen", 0) > 0))
    # Qwen3-4B BF16 active decode bytes = model_size (tied embeddings, all 36 dense layers + lm_head)
    gb_4b_bf16 = float(next(r["model_size"] for r in j_e21_4b_bf16 if r.get("n_gen", 0) > 0)) / 1e9

    pts_e21_32t = [
        DecodePoint(
            label="Bonsai-8B (1-bit Q1_0_G128)",
            model_id="Bonsai-8B",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=32,
            numa_policy="prebios_32t",
            x_gb=profiles["Bonsai-8B"].active_decode_gb,
            tps=t_e21_bonsai,
            ms_per_tok=1000.0 / t_e21_bonsai,
            is_moe=False,
            is_serving_model=False,
            serving_role="e21_historical_control",
            quant_family="Q1_0_G128",
            ctx_tokens=0,
            source_ref="data/cpu-model-characterization/20260719_cpu_lane_bonsai8b/llama_bench_stdout.json",
        ),
        DecodePoint(
            label="Qwen3-4B-Instruct Q8_0",
            model_id="Qwen3-4B-Instruct-Q8_0",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=32,
            numa_policy="prebios_32t",
            x_gb=profiles["Qwen3-4B-Instruct-Q8_0"].active_decode_gb,
            tps=t_e21_4b_q8,
            ms_per_tok=1000.0 / t_e21_4b_q8,
            is_moe=False,
            is_serving_model=False,
            serving_role="e21_historical_control",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/cpu-model-characterization/20260719_cpu_lane_qwen3_4b_instruct_2507_q8_managed/llama_bench_stdout.json",
        ),
        DecodePoint(
            label="Qwen3-4B-Instruct BF16",
            model_id="Qwen3-4B-Instruct-BF16",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=32,
            numa_policy="prebios_32t",
            x_gb=round(gb_4b_bf16, 6),
            tps=t_e21_4b_bf16,
            ms_per_tok=1000.0 / t_e21_4b_bf16,
            is_moe=False,
            is_serving_model=False,
            serving_role="e21_historical_control",
            quant_family="BF16",
            ctx_tokens=0,
            source_ref="data/cpu-model-characterization/20260719_cpu_lane_qwen3_4b_instruct_2507_bf16_managed/llama_bench_stdout.json",
        ),
    ]
    fit_e21_32t = fit_linear_twoline(
        fit_id="E21_PREBIOS_32T_LINE1_3MODELS",
        line_kind="line1_model_sweep",
        points=pts_e21_32t,
        stream_ceiling_gbs=E21_STREAM_CEILINGS_GBS["prebios_half_48t"],
    )

    # E21-B: Pre-BIOS DDR5-4800 48T Line-2 Q38FN llama-bench tg32 depth sweep
    # (handoffs/archived/2026-11-pre-reset/cpu-decode-roofline-program.md:4515, build 10221, f16 KV+idx)
    pts_e21_prebios_line2 = [
        DecodePoint(
            label="Q38FN d512 (build 10221 t48)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=48,
            numa_policy="prebios_48t_interleave",
            x_gb=compute_kv_bytes_read(q38_prof, 512, "f16", "f16", False) / 1e9,
            tps=12.48,
            ms_per_tok=1000.0 / 12.48,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="IQ4_XS",
            ctx_tokens=512,
            source_ref="handoffs/archived/2026-11-pre-reset/cpu-decode-roofline-program.md#L4517",
        ),
        DecodePoint(
            label="Q38FN d2048 (build 10221 t48)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=48,
            numa_policy="prebios_48t_interleave",
            x_gb=compute_kv_bytes_read(q38_prof, 2048, "f16", "f16", False) / 1e9,
            tps=12.01,
            ms_per_tok=1000.0 / 12.01,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="IQ4_XS",
            ctx_tokens=2048,
            source_ref="handoffs/archived/2026-11-pre-reset/cpu-decode-roofline-program.md#L4518",
        ),
        DecodePoint(
            label="Q38FN d4096 (build 10221 t48)",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=48,
            numa_policy="prebios_48t_interleave",
            x_gb=compute_kv_bytes_read(q38_prof, 4096, "f16", "f16", False) / 1e9,
            tps=11.89,
            ms_per_tok=1000.0 / 11.89,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="IQ4_XS",
            ctx_tokens=4096,
            source_ref="handoffs/archived/2026-11-pre-reset/cpu-decode-roofline-program.md#L4519",
        ),
    ]
    fit_e21_prebios_line2 = fit_linear_twoline(
        fit_id="E21_PREBIOS_48T_LINE2_Q38FN_TG32_3DEPTHS",
        line_kind="line2_ctx_sweep",
        points=pts_e21_prebios_line2,
        stream_ceiling_gbs=E21_STREAM_CEILINGS_GBS["prebios_half_48t"],
    )

    # E21-C: Pre-reset 2026-10-20 Q38FN 48T MTP depth sweep (durable data/q38fn-threads-depth-20261020/SUMMARY.md)
    oct_depths = _parse_q38fn_oct_depth_summary(
        research_root / "data/q38fn-threads-depth-20261020/SUMMARY.md"
    )
    pts_e21_oct_line2 = [
        DecodePoint(
            label=f"Q38FN MTP d{depth}",
            model_id="Q38FN-UD-IQ4_XS",
            era=ERA_E21_NOV_PRE_RESET,
            threads=48,
            numa_policy="pre_reset_48t_interleave_all",
            x_gb=compute_kv_bytes_read(q38_prof, depth, "f16", "f16", False) / 1e9,
            tps=tps,
            ms_per_tok=1000.0 / tps,
            is_moe=True,
            is_serving_model=True,
            serving_role="architect_general_serving",
            quant_family="UD-IQ4_XS",
            ctx_tokens=depth,
            source_ref="data/q38fn-threads-depth-20261020/SUMMARY.md",
            notes="Pre-reset b0ba1d427 MTP n-max=4 p-min=0.5 f16 KV+idx (27,648 B/tok); acceptance varies 0.61-0.79",
        )
        for depth, tps in oct_depths
    ]
    fit_e21_oct_line2 = fit_linear_twoline(
        fit_id="E21_PRERESET_48T_LINE2_Q38FN_MTP_5DEPTHS",
        line_kind="line2_ctx_sweep",
        points=pts_e21_oct_line2,
        stream_ceiling_gbs=E21_STREAM_CEILINGS_GBS["nov_c13_half_48t"],
    )

    # E21-D: Pre-BIOS 48T 2-model slope check (durable data/cpu_optimization/2026-04-23/)
    j_e21_30b = json.loads(
        (research_root / "data/cpu_optimization/2026-04-23/cpu7-tinyblas-off-48t.json").read_text()
    )
    j_e21_27b = json.loads(
        (research_root / "data/cpu_optimization/2026-04-23/cpu7-tinyblas-off-27b-q8-48t.json").read_text()
    )
    t_e21_30b = float(next(r["avg_ts"] for r in j_e21_30b if r.get("n_gen", 0) > 0))
    t_e21_27b = float(next(r["avg_ts"] for r in j_e21_27b if r.get("n_gen", 0) > 0))
    pts_e21_48t_2m = [
        DecodePoint(
            label="Qwen3-Coder-30B-A3B Q4_K_M",
            model_id="Qwen3-Coder-30B-A3B-Q4_K_M",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=48,
            numa_policy="prebios_48t",
            x_gb=profiles["Qwen3-Coder-30B-A3B-Q4_K_M"].active_decode_gb,
            tps=t_e21_30b,
            ms_per_tok=1000.0 / t_e21_30b,
            is_moe=True,
            is_serving_model=False,
            serving_role="e21_historical_moe",
            quant_family="Q4_K_M",
            ctx_tokens=0,
            source_ref="data/cpu_optimization/2026-04-23/cpu7-tinyblas-off-48t.json",
        ),
        DecodePoint(
            label="Qwen3.6-27B Q8_0",
            model_id="Qwen3.8-27B-Q8_0",
            era=ERA_E21_PREBIOS_DDR5_4800,
            threads=48,
            numa_policy="prebios_48t",
            x_gb=profiles["Qwen3.8-27B-Q8_0"].active_decode_gb,
            tps=t_e21_27b,
            ms_per_tok=1000.0 / t_e21_27b,
            is_moe=False,
            is_serving_model=True,
            serving_role="architect_critic_27b_q8",
            quant_family="Q8_0",
            ctx_tokens=0,
            source_ref="data/cpu_optimization/2026-04-23/cpu7-tinyblas-off-27b-q8-48t.json",
        ),
    ]
    fit_e21_48t_2m = fit_linear_twoline(
        fit_id="E21_PREBIOS_48T_LINE1_2MODELS_PARTIAL",
        line_kind="line1_model_sweep",
        points=pts_e21_48t_2m,
        stream_ceiling_gbs=E21_STREAM_CEILINGS_GBS["prebios_half_48t"],
    )

    # Era-shift counterfactual: how 3.44x DDR5-5600 restoration (36.3 -> 124.8 GB/s 24T)
    # shifted a / ms_per_tok from bytes-first (<15%) to barrier/threadpool-first (>15%)
    e21_eff_bw_24t = E21_STREAM_CEILINGS_GBS["prebios_1numa_24t"] * (
        (fit_e22_24t_pooled.pct_of_stream or 82.3) / 100.0
    )
    e21_slope_24t = 1000.0 / e21_eff_bw_24t
    a_fixed_24t = fit_e22_24t_pooled.intercept_ms
    era_shift_rows: dict[str, dict[str, Any]] = {}
    for mlabel, mkey, e22_48t_share_pct in [
        (
            "Qwen3.6-35B-A3B Q8_0",
            "Qwen3.6-35B-A3B-MTP-Q8_0",
            fit_e22_48t_bw.serving_model_shares["A3B_Q8_0_48t_predicted"]["intercept_share_pct"],
        ),
        (
            "Q38FN UD-IQ4_XS",
            "Q38FN-UD-IQ4_XS",
            fit_e22_48t_bw.serving_model_shares["Q38FN_UD_IQ4_XS_48t"]["total_non_bw_share_pct"],
        ),
        (
            "Qwen3.8-27B Q8_0",
            "Qwen3.8-27B-Q8_0",
            fit_e22_48t_bw.serving_model_shares["Qwen3.8_27B_Q8_0_48t_projected"][
                "intercept_share_pct"
            ],
        ),
    ]:
        x_gb = profiles[mkey].active_decode_gb
        e21_ms_24t = a_fixed_24t + e21_slope_24t * x_gb
        e22_ms_24t = a_fixed_24t + fit_e22_24t_pooled.slope_ms_per_gb * x_gb
        e21_share = (a_fixed_24t / e21_ms_24t) * 100.0
        e22_share = (a_fixed_24t / e22_ms_24t) * 100.0
        era_shift_rows[mlabel] = {
            "active_weight_gb": round(x_gb, 4),
            "e21_broken_ddr5_4800_24t_pred_ms": round(e21_ms_24t, 2),
            "e21_broken_ddr5_4800_24t_a_share_pct": round(e21_share, 2),
            "e22_ddr5_5600_24t_pred_ms": round(e22_ms_24t, 2),
            "e22_ddr5_5600_24t_a_share_pct": round(e22_share, 2),
            "e22_ddr5_5600_48t_non_bw_or_a_share_pct": e22_48t_share_pct,
            "crossed_15pct_threshold_after_e22_bw_restore": (
                e21_share <= 15.0 and (e22_share > 15.0 or e22_48t_share_pct > 15.0)
            ),
        }

    # Final consolidated verdict across E22 serving models
    serving_model_decisions = {
        "Qwen3.6-35B-A3B_Q8_0": {
            "serving_topology": "CPU 24T quarter (--membind=q) & 48T half (--interleave)",
            "active_weight_gb": profiles["Qwen3.6-35B-A3B-MTP-Q8_0"].active_decode_gb,
            "e22_24t_a_share_pct": fit_e22_24t_pooled.serving_model_shares["A3B_Q8_0_24t"][
                "intercept_share_pct"
            ],
            "e22_24t_within_model_a_share_pct": a3b_within_model_check[
                "intercept_share_pct_on_a3b"
            ],
            "e22_48t_a_share_pct": fit_e22_48t_bw.serving_model_shares["A3B_Q8_0_48t_predicted"][
                "intercept_share_pct"
            ],
            "decision": "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES",
            "rationale": (
                "Intercept a = 7.44 ms (18.6% of 39.89 ms at 24T, 18.0% within-model, 27.1% at 48T) "
                "exceeds the 15% threshold; corroborated by direct profiler OMP barrier share (19.65%)."
            ),
        },
        "Q38FN_UD_IQ4_XS": {
            "serving_topology": "CPU 48T half (--interleave=0,1/2,3) & 96T whole-socket",
            "active_weight_gb": profiles["Q38FN-UD-IQ4_XS"].active_decode_gb,
            "e22_48t_bw_line_intercept_share_pct": fit_e22_48t_bw.serving_model_shares[
                "Q38FN_UD_IQ4_XS_48t"
            ]["intercept_share_pct"],
            "e22_48t_bw_line_pred_intercept_share_pct": fit_e22_48t_bw.serving_model_shares[
                "Q38FN_UD_IQ4_XS_48t"
            ]["fitted_line_intercept_share_pct"],
            "e22_48t_4model_pooled_a_share_pct": fit_e22_48t_with_q38.serving_model_shares[
                "Q38FN UD-IQ4_XS (P5a)"
            ]["intercept_share_pct"],
            "e22_48t_total_non_bw_share_pct": fit_e22_48t_bw.serving_model_shares[
                "Q38FN_UD_IQ4_XS_48t"
            ]["total_non_bw_share_pct"],
            "decision": "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES",
            "rationale": (
                "On 48T E22 (43.59 ms P5a), weight streaming at 196.5 GB/s accounts for 29.71 ms (68.2%), "
                "leaving 13.88 ms (31.85% >> 15%) fixed/non-BW charge (6.05 ms common intercept = 16.91% "
                "of BW-line time + 7.84 ms qwen4exp HC/GDN/indexer barriers & IQ3_S dequant); pooled "
                "4-model a = 7.84 ms (17.99% > 15%); directly validated by C25 WIN_10 HC_FUSE + "
                "GDNPROJ_FUSE cutting -6.87 ms/step (+7.45% d1k)."
            ),
        },
        "Qwen3.8-27B": {
            "serving_topology": "Primary MI210 GPU; CPU 24T/48T fallback only",
            "active_weight_gb_iq4xs": profiles["Qwen3.8-27B-base-IQ4_XS"].active_decode_gb,
            "active_weight_gb_q4km": profiles["Qwen3.8-27B-base-Q4_K_M"].active_decode_gb,
            "active_weight_gb_q8_0": profiles["Qwen3.8-27B-Q8_0"].active_decode_gb,
            "e22_24t_a_share_pct_iq4xs": fit_e22_24t_pooled.serving_model_shares[
                "Qwen3.8_27B_IQ4_XS_24t"
            ]["intercept_share_pct"],
            "e22_24t_a_share_pct_q4km": fit_e22_24t_pooled.serving_model_shares[
                "Qwen3.8_27B_Q4_K_M_24t"
            ]["intercept_share_pct"],
            "e22_24t_projected_a_share_pct_q8_0": fit_e22_24t_pooled.serving_model_shares[
                "Qwen3.8_27B_Q8_0_24t_projected"
            ]["intercept_share_pct"],
            "e22_24t_dense_only_a_share_pct_q4km": fit_e22_24t_dense.serving_model_shares[
                "Qwen3.8-27B Q4_K_M"
            ]["intercept_share_pct"],
            "e22_48t_projected_a_share_pct_q8_0": fit_e22_48t_bw.serving_model_shares[
                "Qwen3.8_27B_Q8_0_48t_projected"
            ]["intercept_share_pct"],
            "decision": "CONFIRM_BYTES_FIRST",
            "rationale": (
                "Large dense weights (14.5-27.2 GB active) keep intercept share at 2.7%-4.8% (<< 15%); "
                "CPU decode is >95% weight-bandwidth bound."
            ),
        },
        "DS41F_MXFP4_candidate": {
            "serving_topology": "CPU 48T half & 96T interleave pure-CPU candidate",
            "active_weight_gb": profiles["DS41F-MXFP4"].active_decode_gb,
            "e22_48t_a_share_pct": fit_e22_48t_bw.serving_model_shares["DS41F_MXFP4_48t"][
                "intercept_share_pct"
            ],
            "e22_96t_profiler_sync_barrier_share_pct": e22_ds41f_profiler_crosscheck[
                "sync_barrier_share_pct"
            ],
            "decision": "CONFIRM_BYTES_FIRST_AT_48T__BARRIER_SIGNIFICANT_AT_96T",
            "rationale": (
                "13.25 GB active weights keep 48T intercept share at 8.2% (<= 15%, bytes-first), "
                "but scaling to 96T doubles cross-node sync to 20.05% of step wall (ds41f_np4_final_35h.json)."
            ),
        },
    }

    receipt: dict[str, Any] = {
        "schema": "epyc.inf70_twoline_fit.v1",
        "task_id": "INF70-TWOLINE",
        "handoff_row": "INF-70",
        "handoff_anchor": "handoffs/active/cpu-decode-roofline-program.md:377",
        "source_method": "intake-2669 §2.4-2.6 (two-line decode roofline decomposition)",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "execution_mode": "offline_pure_analysis_zero_inference",
        "gpu_cpu_inference_executed": False,
        "era_fence": {
            "primary_era": ERA_E22,
            "historical_comparison_eras": [
                ERA_E21_PREBIOS_DDR5_4800,
                ERA_E21_NOV_PRE_RESET,
            ],
            "cross_era_mixing_allowed": False,
            "e22_stream_ceilings_gbs": E22_STREAM_CEILINGS_GBS,
            "e21_stream_ceilings_gbs": E21_STREAM_CEILINGS_GBS,
        },
        "predeclared_decision_rules": {
            "stop_on_answer_max_resid_pct": 5.0,
            "stop_on_futility_max_resid_pct": 15.0,
            "min_models_line1": 3,
            "min_ctx_depths_line2": 3,
            "barrier_priority_intercept_share_threshold_pct": 15.0,
        },
        "verdict": {
            "overall_ak_seed_decision": "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES",
            "decision_scope_note": (
                "Applies to CPU-served MoE models (A3B Q8_0: 18.6% @ 24T / 27.1% @ 48T; "
                "Q38FN UD-IQ4_XS: 18.0% pooled / 31.8% non-BW @ 48T; VL-30B-A3B: 38.8% @ 48T). "
                "Large >=13 GB active-weight models (Qwen3.8-27B: 2.7-4.8%; DS41F @ 48T: 8.2%) "
                "remain CONFIRM_BYTES_FIRST. Cross-quant pooling including IQ3_S/IQ3_XXS or 96T "
                "triggers NONLINEAR_FUTILITY_GT_15PCT due to LUT dequant CPI and cross-node barrier scaling."
            ),
            "primary_e22_line1_24t_status": fit_e22_24t_pooled.residual_status,
            "primary_e22_line1_48t_bw_status": fit_e22_48t_bw.residual_status,
            "primary_e22_line1_48t_all_quant_status": fit_e22_48t_all6.residual_status,
            "primary_e22_line1_96t_status": fit_e22_96t.residual_status,
            "primary_e22_line2_24t_a3b_status": fit_e22_line2_a3b_strict.residual_status,
            "serving_model_decisions": serving_model_decisions,
        },
        "model_byte_profiles": {k: asdict(v) for k, v in profiles.items()},
        "kv_bytes_per_token_reference": {
            "Qwen3.6-35B-A3B_q8_0_kv": {
                "full_attn_layers": a3b_prof.n_full_attn_layers,
                "gdn_ssm_layers": a3b_prof.n_trunk_layers - a3b_prof.n_full_attn_layers,
                "bytes_per_ctx_token": round(a3b_kv_bpt, 2),
                "formula": "10 full-attn * 2 (K+V) * 2 kv_heads * 256 head_dim * (34/32) B = 10,880 B/tok",
            },
            "Q38FN_UD_IQ4_XS_q8_0_kv_plus_idx": {
                "full_attn_layers": q38_prof.n_full_attn_layers,
                "gdn_ssm_layers": q38_prof.n_trunk_layers - q38_prof.n_full_attn_layers,
                "kv_only_bytes_per_ctx_token": 13056.0,
                "indexer_k_bytes_per_ctx_token": 1632.0,
                "total_bytes_per_ctx_token_dense_fa": round(
                    compute_kv_bytes_read(q38_prof, 1, "q8_0", "q8_0", False), 2
                ),
                "sparse_topk_cap_tokens": q38_prof.indexer_top_k,
                "formula": "12 * (2*2*256 + 1*128) * (34/32) B = 14,688 B/tok (FA_SPARSE_TOPK=0)",
            },
            "Q38FN_UD_IQ4_XS_f16_kv_plus_idx": {
                "full_attn_layers": q38_prof.n_full_attn_layers,
                "kv_only_bytes_per_ctx_token": 24576.0,
                "indexer_k_bytes_per_ctx_token": 3072.0,
                "total_bytes_per_ctx_token_dense_fa": round(
                    compute_kv_bytes_read(q38_prof, 1, "f16", "f16", False), 2
                ),
                "formula": "12 * (2*2*256 + 1*128) * 2 B = 27,648 B/tok (FA_SPARSE_TOPK=0)",
            },
        },
        "e22_primary_fits": {
            "line1_24t_node1_pooled_5models": asdict(fit_e22_24t_pooled),
            "line1_24t_node1_dense_only_3models": asdict(fit_e22_24t_dense),
            "line1_24t_node1_strict_nohp0_rep1": asdict(fit_e22_24t_nohp0_r1),
            "line1_24t_a3b_within_model_perturbation": a3b_within_model_check,
            "line1_48t_half_bw_bound_3models": asdict(fit_e22_48t_bw),
            "line1_48t_half_bw_plus_q38fn_4models": asdict(fit_e22_48t_with_q38),
            "line1_48t_half_pooled_all6_incl_iq3": asdict(fit_e22_48t_all6),
            "line1_48t_half_vbmi_samesession_3models": asdict(fit_e22_48t_vbmi3),
            "line1_96t_socket_interleave_4models": asdict(fit_e22_96t),
            "line2_24t_node1_a3b_strict_server_3depths": asdict(fit_e22_line2_a3b_strict),
            "line2_24t_node1_a3b_all5_quiet": asdict(fit_e22_line2_a3b_5quiet),
            "line2_24t_node1_a3b_all5_raw_means": asdict(fit_e22_line2_a3b_5raw),
            "line2_48t_nodes23_q38fn_d0_default_env_3depths": asdict(fit_e22_line2_q38_48t),
            "e22_96t_ds41f_profiler_barrier_crosscheck": e22_ds41f_profiler_crosscheck,
        },
        "e21_historical_comparison_separate_era": {
            "warning": (
                "STRICTLY SEPARATE ERA TABLE — pre-2026-11-29 rows are NEVER pooled with E22 "
                "regressions. Reported exclusively to quantify how restoring DDR5-5600 + DF "
                "interleave (3.1-3.5x BW) shifted intercept share a / ms_per_tok."
            ),
            "e21_prebios_32t_line1_3models": asdict(fit_e21_32t),
            "e21_prebios_48t_line1_2models_partial": asdict(fit_e21_48t_2m),
            "e21_prebios_48t_line2_q38fn_tg32_3depths": asdict(fit_e21_prebios_line2),
            "e21_prereset_oct_48t_line2_q38fn_mtp_5depths": asdict(fit_e21_oct_line2),
            "e21_published_profiler_anchors": {
                "c0_c5_20260902_prebios_48t_q38fn_uniform": {
                    "era": ERA_E21_PREBIOS_DDR5_4800,
                    "stream_48t_gbs": 152.6,
                    "active_weight_gb": 4.1656,
                    "step_ms": 98.6,
                    "weight_path_ms": 62.9,
                    "nonweight_nodes_ms": 33.4,
                    "source_ref": "handoffs/archived/2026-11-pre-reset/cpu-decode-roofline-program.md#L387-L398",
                },
                "c13_20261117_q38p1_r4_48t_q38fn_ud": {
                    "era": ERA_E21_NOV_PRE_RESET,
                    "stream_48t_gbs": 259.8,
                    "active_weight_gb": 5.838692,
                    "weight_stream_gbs": 160.0,
                    "pct_of_stream": 61.6,
                    "source_ref": "handoffs/active/cpu-decode-roofline-program.md#L368-L372",
                },
                "c21_20261124_cdr_24t_a3b_d0_vs_d32k": {
                    "era": ERA_E21_NOV_PRE_RESET,
                    "threads": 24,
                    "numa_policy": "interleave_all",
                    "d0_ms": 39.16,
                    "d32768_ms": 73.68,
                    "delta_ms": 34.52,
                    "kv_gb_at_32768": round(compute_kv_bytes_read(a3b_prof, 32768, "q8_0", "q8_0") / 1e9, 6),
                    "implied_kv_bw_gbs": round(
                        (compute_kv_bytes_read(a3b_prof, 32768, "q8_0", "q8_0") / 1e9) * 1000.0 / 34.52,
                        2,
                    ),
                    "source_ref": "handoffs/active/cpu-decode-roofline-program.md#L388",
                },
            },
            "e21_to_e22_bw_restoration_intercept_shift": era_shift_rows,
        },
        "optional_followup_missing_points": [
            (
                "E22 48T single-session GGML_IQK=1 llama-bench tg128 sweep across the 3 primary "
                "serving models (A3B Q8_0, Q38FN UD-IQ4_XS, Qwen3.8-27B Q8_0) under identical "
                "OMP_PROC_BIND=spread + NOHUGEPAGE=1 (would confirm 48T intercept on serving "
                "models in one binary invocation without mixing P5a tg64 / served VL-30B / DS41F)."
            ),
            (
                "E22 48T Q38FN UD-IQ4_XS D=0 context sweep with GGML_IQK=1 and GGML_CPU_FA_SPARSE_TOPK=1 "
                "vs =0 at d0/d8k/d32k/d64k (current E22 Q38FN D=0 depth sweep ran with GGML_IQK unset "
                "and FA_SPARSE_TOPK=0, giving 20.9 GB/s KV+idx slope)."
            ),
        ],
    }

    validate_receipt_hygiene(receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="INF70-TWOLINE offline CPU decode two-line roofline analyzer."
    )
    parser.add_argument(
        "--research-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to epyc-inference-research repository root.",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path("/mnt/raid0/llm/models"),
        help="Path to GGUF models root for exact active-byte header inspection.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON receipt path (defaults to data/c26-campaign-20261130/INF70-TWOLINE.json).",
    )
    args = parser.parse_args(argv)

    out_path = args.out or (
        args.research_root / "data/c26-campaign-20261130/INF70-TWOLINE.json"
    )
    receipt = build_inf70_twoline_receipt(
        research_root=args.research_root,
        models_root=args.models_root,
    )
    payload = json.dumps(receipt, indent=2) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"Wrote {out_path} ({len(payload)} bytes, sha256={digest})")
    print(f"Overall verdict: {receipt['verdict']['overall_ak_seed_decision']}")
    for k in (
        "line1_24t_node1_pooled_5models",
        "line1_24t_node1_dense_only_3models",
        "line1_48t_half_bw_bound_3models",
        "line1_48t_half_pooled_all6_incl_iq3",
        "line1_96t_socket_interleave_4models",
        "line2_24t_node1_a3b_strict_server_3depths",
        "line2_24t_node1_a3b_all5_quiet",
        "line2_48t_nodes23_q38fn_d0_default_env_3depths",
    ):
        f = receipt["e22_primary_fits"][k]
        bw_str = f"{f['implied_bw_gbs']:6.2f}" if f["implied_bw_gbs"] is not None else "   N/A"
        pct_str = f"{f['pct_of_stream']:5.1f}" if f["pct_of_stream"] is not None else "  N/A"
        print(
            f"  {k:44s}: n={f['n_points']} a={f['intercept_ms']:6.3f}ms "
            f"b={f['slope_ms_per_gb']:6.3f}ms/GB BW={bw_str}GB/s "
            f"({pct_str}% STREAM) max_err={f['max_abs_rel_resid_pct']:5.2f}% "
            f"-> {f['decision_verdict']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
