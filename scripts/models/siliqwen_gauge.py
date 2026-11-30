#!/usr/bin/env python3
"""Offline Zero-FLOP SiliQwen Diagonal Gauge Equilibration (`QUANT-SILIQWEN-GAUGE-SMOKE`).

Applies exact offline diagonal similarity transforms to both BF16/FP32 HuggingFace
safetensors checkpoints AND direct GGUF v2/v3 (`Q8_0`/`F16`/`BF16`/`F32`) checkpoints
prior to `llama-quantize` (`Q4_K_M` / `IQ4_XS` / `Q8_0`), so served inference on MI210
and EPYC Zen 5 executes identical kernels at ZERO runtime FLOPs.

Safe Exact Diagonal Symmetries Supported (`SAFE_GAUGES`):
  - `G1`: `input_layernorm` / `attn_norm` <-> attention/GDN input projections
      * Full Attention (FA): `q_proj` (both Q + gate halves), `k_proj`, `v_proj`
      * GatedDeltaNet (GDN): ALL 4 of `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`
      * Q38FN 4-stream HC: stream-tied `[d]` diagonal replicated across `hc` streams on
        `hc_attn_norm`, conjugated into `hc_attn_down`, `hc_attn_inject`, and consumers.
  - `G2`: `post_attention_layernorm` / `post_attention_norm` <-> MLP inputs
      * Dense MLP: `gate_proj` + `up_proj`
      * MoE (`Qwen3.6-35B-A3B`): ALL 4 consumer groups (`ffn_gate_inp` router, routed
        experts `gate/up`, shared expert `gate/up`, shared-expert gate `ffn_gate_inp_shexp`)
      * Q38FN 4-stream HC: stream-tied `hc_ffn_norm` + `hc_ffn_down` + `hc_ffn_inject` + consumers.
  - `G2b`: SwiGLU `up_proj` rows <-> `down_proj` columns (`W_up' = diag(s) W_up`,
      `W_down' = W_down diag(s)^-1`). `gate_proj` passes through nonlinear `silu` and is NEVER touched.
  - `FA_Dv`: Full-Attention `v_proj` head-value rows <-> `o_proj` columns with exact GQA
      contiguous head tying (`h_kv = h_q // (n_head // n_head_kv)`). Diagonal scaling
      commutes elementwise with Qwen3.8 Gated Attention `cur * sigmoid(gate)`!
  - `GDN_G1_out`: GatedDeltaNet `ssm_norm` (`linear_attn.norm`, `[head_v_dim]`, standard
      non-zero-centered in BOTH HF and GGUF per `llama.cpp/conversion/qwen.py:304`) <->
      `ssm_out` (`linear_attn.out_proj`, `[d, num_v_heads * head_v_dim]`), head-tied
      identically across all `num_v_heads` value heads (commutes with `* silu(z)`).

Explicitly FORBIDDEN Transforms (Fail-Closed `ForbiddenGaugeError`):
  - `G3` (`q_proj <-> k_proj` RoPE pair): broken by per-head QK-RMSNorm (`attn_q_norm`/
    `attn_k_norm`) between `{wq, wk}` and `ggml_rope_multi` on Qwen3.8/3.6/Q38FN.
  - `G4` (Walsh-Hadamard `H_{d_h}` on `v_proj <-> o_proj`): broken by Qwen3.8 Gated
    Attention elementwise `cur * sigmoid(gate)` (`(u H) * sig(g) != (u * sig(g)) H`).
  - Online Kronecker / FlatQuant runtime transforms: require `104.1 KiB > 64 KiB` MI210
    (`gfx90a`) LDS capacity, break Gated Attention, and violate zero-runtime-FLOP parity.

Quantization Safety & Safeguards:
  - Per-block (`g=32`) activation-aware (`--imatrix`) + weight-RMS scale selection with
    optional FlatQuant-style grid-searched clipping threshold (`LCT`) inside simulated
    `Q4_K` / `IQ4_XS` / `Q8_0` block quantizers.
  - Strict monotone quantization-MSE safeguard: every block and every gauge pair is kept
    IFF simulated target quantization MSE in original effective coordinates strictly
    improves (`mse_after < mse_before`), reverting cleanly to identity `s = 1` otherwise.
  - Optional exact LoRA conjugation (`lora_A' = lora_A @ diag(s)`, `lora_B' = diag(s) @ lora_B`)
    for `Looped-Qwen3.8-27B` adapters with zero retraining.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# Reuse streaming GGUF v3 + Safetensors I/O and governance types from sibling module.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import unified_qwen_tune as uqt  # noqa: E402
from unified_qwen_tune import (  # noqa: E402
    GGUF_MERGEABLE_DTYPES,
    GGUFCheckpoint,
    GGUFHeader,
    GGUFWriter,
    PolicyViolationError,
    ShardedSafetensorsCheckpoint,
    ShardedSafetensorsWriter,
    bf16_to_f32,
    conjugate_lora_a,
    copy_stock_tagalong_files,
    detect_checkpoint_format,
    f32_to_bf16,
    parse_gguf_header,
)

# ---------------------------------------------------------------------------
# Constants, Schemas & Governance Guards
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "epyc.siliqwen_gauge.v1"
INSPECT_SCHEMA_VERSION = "epyc.siliqwen_gauge.inspect.v1"
LORA_CONJUGATE_SCHEMA_VERSION = "epyc.siliqwen_gauge.lora_conjugate.v1"

SAFE_GAUGES: tuple[str, ...] = ("G1", "G2", "G2b", "FA_Dv", "GDN_G1_out")
SUPPORTED_TARGET_QUANTS: tuple[str, ...] = ("Q4_K", "IQ4_XS", "Q8_0")
SUPPORTED_SCALE_MODES: tuple[str, ...] = ("continuous", "power2")
SUPPORTED_HF_NORM_MODES: tuple[str, ...] = ("auto", "zero_centered", "standard")

DEFAULT_GROUP_SIZE = 32
DEFAULT_MAX_SCALE = 4.0
DEFAULT_NORM_MIN_ABS = 1e-4
DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
DEFAULT_LCT_GRID: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
DEFAULT_PROBE_ROWS = 2048
DEFAULT_WORKERS = max(1, min(16, (os.cpu_count() or 1)))
_PARALLEL_MIN_ELEMS = 1_500_000

# Exact ggml IQ4_NL / IQ4_XS 16-entry non-linear codebook (`ggml-quants.c` / `sgemm.cpp:1361`).
IQ4NL_KVALUES: np.ndarray = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
IQ4NL_MIDPOINTS: np.ndarray = (0.5 * (IQ4NL_KVALUES[:-1] + IQ4NL_KVALUES[1:])).astype(np.float32)

_SAFE_GAUGE_ALIASES: dict[str, str] = {
    "g1": "G1",
    "g2": "G2",
    "g2b": "G2b",
    "g2_b": "G2b",
    "g2-b": "G2b",
    "fa_dv": "FA_Dv",
    "fa-dv": "FA_Dv",
    "dv": "FA_Dv",
    "d_v": "FA_Dv",
    "gdn_g1_out": "GDN_G1_out",
    "gdn-g1-out": "GDN_G1_out",
    "g1_out": "GDN_G1_out",
    "g1-out": "GDN_G1_out",
}

FORBIDDEN_GAUGE_REASONS: dict[str, str] = {
    "g3": (
        "G3 (q_proj <-> k_proj RoPE pair scaling) is FORBIDDEN on Qwen3.8/3.6/Q38FN: "
        "per-head QK-RMSNorm (`attn_q_norm`/`attn_k_norm`) sits between `{wq, wk}` and "
        "`ggml_rope_multi` (`RMSNorm(D q) != D RMSNorm(q)`), and `wq` interleaves `[Q, gate]`."
    ),
    "rope_qk": "G3 RoPE q<->k scaling is forbidden due to QK-RMSNorm barrier on Qwen3.8/3.6/Q38FN.",
    "g4": (
        "G4 (Walsh-Hadamard H_{d_h} rotation on v_proj <-> o_proj) is FORBIDDEN on Qwen3.8 "
        "Gated Attention: elementwise `cur * sigmoid(gate)` precedes `wo` (`qwen35.cpp:326`), "
        "and `(u H) * sigmoid(g) != (u * sigmoid(g)) H`. Use exact diagonal `FA_Dv` instead."
    ),
    "g4_hadamard": (
        "G4 Walsh-Hadamard is FORBIDDEN on Qwen3.8 Gated Attention (`(u H) * sig(g) != (u * sig(g)) H`)."
    ),
    "hadamard": (
        "Walsh-Hadamard rotation (`G4`) is FORBIDDEN on Qwen3.8 Gated Attention; use diagonal `FA_Dv`."
    ),
    "walsh_hadamard": (
        "Walsh-Hadamard rotation (`G4`) is FORBIDDEN on Qwen3.8 Gated Attention; use diagonal `FA_Dv`."
    ),
    "kronecker": (
        "Online Kronecker / FlatQuant runtime transforms are FORBIDDEN: 104.1 KiB exceeds "
        "64 KiB MI210 (`gfx90a`) LDS capacity, breaks Qwen3.8 Gated Attention, and adds runtime FLOPs."
    ),
    "online_kronecker": (
        "Online Kronecker FlatQuant transforms are FORBIDDEN (104.1 KiB > 64 KiB MI210 LDS + breaks Gated Attention)."
    ),
    "flatquant_kronecker": (
        "Online FlatQuant Kronecker transforms are FORBIDDEN (104.1 KiB > 64 KiB MI210 LDS + breaks Gated Attention)."
    ),
    "flatquant_online": (
        "Online FlatQuant Kronecker transforms are FORBIDDEN (104.1 KiB > 64 KiB MI210 LDS + breaks Gated Attention)."
    ),
    "spinquant": (
        "Online SpinQuant / Hadamard residual rotations are FORBIDDEN in offline zero-FLOP gauge mode."
    ),
    "quarot": (
        "Online QuaRot / Hadamard residual rotations are FORBIDDEN in offline zero-FLOP gauge mode."
    ),
    "had_16_3": (
        "Sloane Had.16.3 runtime rotation is FORBIDDEN in offline zero-FLOP GGUF gauge mode (requires custom runtime kernels)."
    ),
}

_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_HF_LAYER_RE = re.compile(
    r"^((?:model\.)?(?:language_model\.)?(?:model\.)?(?:decoder\.)?layers)\.(\d+)\.(.+)$"
)
_NON_DECODER_PREFIXES: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    "vision.",
    "vision_model.",
    "audio.",
    "audio_tower.",
    "speech.",
    "projector.",
    "multi_modal_projector.",
)
_ZERO_CENTERED_ARCH_HINTS: tuple[str, ...] = (
    "qwen3_5",
    "qwen35",
    "qwen3_next",
    "qwen3next",
    "qwen3_8",
    "qwen38",
    "qwen4",
)


class ForbiddenGaugeError(PolicyViolationError):
    """Raised fail-closed when forbidden G3, G4 Hadamard, or online Kronecker transforms are requested."""


def validate_gauge_selection(
    gauges: Sequence[str] | str | None,
    *,
    allow_g4_hadamard: bool = False,
    online_kronecker: bool = False,
    flatquant_kronecker: bool = False,
    rotation_mode: str = "none",
) -> tuple[str, ...]:
    """Validate requested gauges fail-closed; strictly reject G3, G4 Hadamard, and online Kronecker."""
    if allow_g4_hadamard:
        raise ForbiddenGaugeError(FORBIDDEN_GAUGE_REASONS["g4"])
    if online_kronecker or flatquant_kronecker:
        raise ForbiddenGaugeError(FORBIDDEN_GAUGE_REASONS["online_kronecker"])

    rot_norm = str(rotation_mode or "none").strip().lower().replace("-", "_")
    if rot_norm not in ("", "none", "off", "diagonal", "diagonal_only"):
        reason = FORBIDDEN_GAUGE_REASONS.get(
            rot_norm,
            f"Unsupported/forbidden rotation_mode={rotation_mode!r}: only offline zero-FLOP diagonal gauges are permitted (no G4 Hadamard or 104.1 KiB online Kronecker).",
        )
        raise ForbiddenGaugeError(reason)

    if gauges is None:
        return SAFE_GAUGES
    if isinstance(gauges, str):
        raw_items = [x.strip() for x in gauges.split(",") if x.strip()]
    else:
        raw_items = [str(x).strip() for x in gauges if str(x).strip()]

    if not raw_items:
        raise ValueError("At least one safe diagonal gauge must be selected")

    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        key = item.lower().replace("-", "_")
        if key in FORBIDDEN_GAUGE_REASONS:
            raise ForbiddenGaugeError(FORBIDDEN_GAUGE_REASONS[key])
        if any(tok in key for tok in ("hadamard", "kronecker", "spinquant", "quarot")):
            raise ForbiddenGaugeError(
                f"Forbidden rotation/gauge {item!r}: {FORBIDDEN_GAUGE_REASONS['kronecker']}"
            )
        if key not in _SAFE_GAUGE_ALIASES:
            raise ValueError(
                f"Unknown gauge {item!r}. Allowed safe diagonal gauges: {list(SAFE_GAUGES)}"
            )
        canon = _SAFE_GAUGE_ALIASES[key]
        if canon not in seen:
            seen.add(canon)
            resolved.append(canon)
    return tuple(resolved)


def validate_target_quant(target_quant: str) -> str:
    norm = str(target_quant).strip().upper()
    if norm in ("Q4_K_M", "Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL"):
        norm = "Q4_K"
    if norm not in SUPPORTED_TARGET_QUANTS:
        raise ValueError(
            f"Unsupported target_quant={target_quant!r}; expected one of {SUPPORTED_TARGET_QUANTS} (or Q4_K_M/UD-Q4_K_M)."
        )
    return norm


# ---------------------------------------------------------------------------
# Dtype Round-Trip Helpers
# ---------------------------------------------------------------------------


def round_to_storage_dtype(arr: np.ndarray, dtype: str) -> np.ndarray:
    """Round FP32 array to its target checkpoint storage dtype and return FP32 representation."""
    f32 = np.asarray(arr, dtype=np.float32)
    dt = str(dtype).upper()
    if dt in ("F32", "FP32"):
        return f32.copy()
    if dt == "BF16":
        return bf16_to_f32(f32_to_bf16(f32))
    if dt in ("F16", "FP16"):
        return f32.astype(np.float16).astype(np.float32)
    if dt == "Q8_0":
        raw = uqt.quantize_f32_to_q8_0(f32)
        return uqt.dequantize_q8_0_to_f32(raw, f32.shape)
    return f32.copy()


def _round_half_away_f32(x: np.ndarray) -> np.ndarray:
    """C99 roundf (round-half-away-from-zero) matching `ggml-quants.c`."""
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def _fp16_round_f32(x: np.ndarray) -> np.ndarray:
    fp16_max = np.float32(np.finfo(np.float16).max)
    clamped = np.clip(x, -fp16_max, fp16_max).astype(np.float16)
    return clamped.astype(np.float32)


# ---------------------------------------------------------------------------
# GGML Target Block Quantizer Simulators + FlatQuant LCT (`Q4_K`, `IQ4_XS`, `Q8_0`)
# ---------------------------------------------------------------------------


def _normalize_lct_grid(lct_grid: Sequence[float] | None) -> tuple[float, ...]:
    if lct_grid is None:
        return (1.0,)
    vals = tuple(sorted({float(b) for b in lct_grid if 0.0 < float(b) <= 1.0}))
    if not vals:
        raise ValueError(f"lct_grid must contain values in (0, 1], got {lct_grid!r}")
    return vals


def _quant_dequant_q8_0_blocks(
    w_2d: np.ndarray,
    *,
    lct_grid: tuple[float, ...] = (1.0,),
    col_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Vectorized GGML Q8_0 (32-elem symmetric int8 + FP16 scale) simulator with optional LCT."""
    f32 = np.ascontiguousarray(w_2d, dtype=np.float32)
    orig_shape = f32.shape
    in_dim = orig_shape[-1]
    if in_dim % 32 != 0:
        raise ValueError(f"Q8_0 simulation requires innermost dim divisible by 32, got {orig_shape}")

    n_blocks_row = in_dim // 32
    blocks = f32.reshape(-1, n_blocks_row, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)  # (R, B, 1)

    if col_weights is not None:
        cw = np.asarray(col_weights, dtype=np.float32).reshape(1, n_blocks_row, 32)
    else:
        cw = None

    best_dq: np.ndarray | None = None
    best_err: np.ndarray | None = None
    best_beta = np.ones(amax.shape[:-1], dtype=np.float32)

    for beta in lct_grid:
        d = _fp16_round_f32(amax * np.float32(beta / 127.0))
        nz = d > np.float32(0.0)
        inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d, np.float32(1.0)), np.float32(0.0))
        qs = np.clip(_round_half_away_f32(blocks * inv_d), np.float32(-127.0), np.float32(127.0))
        dq = np.where(nz, qs * d, np.float32(0.0))

        if len(lct_grid) == 1:
            return dq.reshape(orig_shape), float(beta)

        diff2 = (dq - blocks) ** 2
        if cw is not None:
            diff2 = diff2 * cw
        err = np.sum(diff2, axis=-1)  # (R, B)
        if best_dq is None or best_err is None:
            best_dq = dq
            best_err = err
            best_beta.fill(np.float32(beta))
        else:
            better = err < best_err
            best_dq = np.where(better[..., None], dq, best_dq)
            best_err = np.where(better, err, best_err)
            best_beta = np.where(better, np.float32(beta), best_beta)

    assert best_dq is not None
    return best_dq.reshape(orig_shape), float(np.mean(best_beta))


def _q4_k_single_beta(
    blocks: np.ndarray,
    beta: float,
    *,
    use_superblock: bool,
) -> np.ndarray:
    """Quantize+dequantize Q4_K blocks `(R, n_sb, 8, 32)` or `(R, n_b, 32)` at clipping ratio `beta`."""
    b_min = np.minimum(np.min(blocks, axis=-1, keepdims=True), np.float32(0.0))
    b_max = np.maximum(np.max(blocks, axis=-1, keepdims=True), np.float32(0.0))

    if beta < 1.0:
        # Shrink interval around midpoint while keeping 0 inside [eff_min, eff_max] (Q4_K invariant m >= 0).
        mid = np.float32(0.5) * (b_min + b_max)
        half = np.float32(0.5 * beta) * (b_max - b_min)
        eff_min = np.minimum(mid - half, np.float32(0.0))
        eff_max = np.maximum(mid + half, np.float32(0.0))
    else:
        eff_min = b_min
        eff_max = b_max

    m_raw = -eff_min  # >= 0
    sc_raw = (eff_max - eff_min) * np.float32(1.0 / 15.0)

    if use_superblock:
        # 2-level Q4_K super-block (256 = 8 x 32): 6-bit [0..63] quantized sub-block scale & min
        # inside FP16 super-block `d` and `dmin` (`ggml-quants.c:quantize_row_q4_K`).
        d_super = _fp16_round_f32(np.max(sc_raw, axis=-2, keepdims=True) * np.float32(1.0 / 63.0))
        dmin_super = _fp16_round_f32(np.max(m_raw, axis=-2, keepdims=True) * np.float32(1.0 / 63.0))

        nz_d = d_super > np.float32(0.0)
        inv_d = np.where(nz_d, np.float32(1.0) / np.where(nz_d, d_super, np.float32(1.0)), np.float32(0.0))
        sc_q_int = np.clip(_round_half_away_f32(sc_raw * inv_d), np.float32(0.0), np.float32(63.0))
        sc_eff = np.where(nz_d, sc_q_int * d_super, np.float32(0.0))

        nz_dm = dmin_super > np.float32(0.0)
        inv_dm = np.where(
            nz_dm, np.float32(1.0) / np.where(nz_dm, dmin_super, np.float32(1.0)), np.float32(0.0)
        )
        m_q_int = np.clip(_round_half_away_f32(m_raw * inv_dm), np.float32(0.0), np.float32(63.0))
        m_eff = np.where(nz_dm, m_q_int * dmin_super, np.float32(0.0))
    else:
        sc_eff = _fp16_round_f32(sc_raw)
        m_eff = _fp16_round_f32(m_raw)

    nz_sc = sc_eff > np.float32(0.0)
    inv_sc = np.where(nz_sc, np.float32(1.0) / np.where(nz_sc, sc_eff, np.float32(1.0)), np.float32(0.0))
    q = np.clip(_round_half_away_f32((blocks + m_eff) * inv_sc), np.float32(0.0), np.float32(15.0))
    return np.where(nz_sc, q * sc_eff - m_eff, -m_eff)


def _quant_dequant_q4_k_blocks(
    w_2d: np.ndarray,
    *,
    lct_grid: tuple[float, ...] = (1.0,),
    col_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Vectorized GGML Q4_K (256 super-block / 32 sub-block asymmetric 4-bit) simulator + LCT."""
    f32 = np.ascontiguousarray(w_2d, dtype=np.float32)
    orig_shape = f32.shape
    in_dim = orig_shape[-1]
    if in_dim % 32 != 0:
        raise ValueError(f"Q4_K simulation requires innermost dim divisible by 32, got {orig_shape}")

    use_sb = (in_dim % 256) == 0
    if use_sb:
        blocks = f32.reshape(-1, in_dim // 256, 8, 32)
        cw = (
            np.asarray(col_weights, dtype=np.float32).reshape(1, in_dim // 256, 8, 32)
            if col_weights is not None
            else None
        )
    else:
        blocks = f32.reshape(-1, in_dim // 32, 32)
        cw = (
            np.asarray(col_weights, dtype=np.float32).reshape(1, in_dim // 32, 32)
            if col_weights is not None
            else None
        )

    best_dq: np.ndarray | None = None
    best_err: np.ndarray | None = None
    best_beta = np.ones(blocks.shape[:-1], dtype=np.float32)

    for beta in lct_grid:
        dq = _q4_k_single_beta(blocks, beta, use_superblock=use_sb)
        if len(lct_grid) == 1:
            return dq.reshape(orig_shape), float(beta)
        diff2 = (dq - blocks) ** 2
        if cw is not None:
            diff2 = diff2 * cw
        err = np.sum(diff2, axis=-1)
        if best_dq is None or best_err is None:
            best_dq = dq
            best_err = err
            best_beta.fill(np.float32(beta))
        else:
            better = err < best_err
            best_dq = np.where(better[..., None], dq, best_dq)
            best_err = np.where(better, err, best_err)
            best_beta = np.where(better, np.float32(beta), best_beta)

    assert best_dq is not None
    return best_dq.reshape(orig_shape), float(np.mean(best_beta))


def _iq4_xs_single_beta(
    blocks: np.ndarray,
    beta: float,
    *,
    use_superblock: bool,
) -> np.ndarray:
    """Quantize+dequantize IQ4_XS blocks using exact `kvalues_iq4nl` non-linear 4-bit codebook."""
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    # `kvalues_iq4nl` spans [-127, 113]; scale by beta * amax / 127.0.
    dl_raw = amax * np.float32(beta / 127.0)

    if use_superblock:
        # Signed 6-bit sub-block scale `(ls - 32) * d` (`ls in [0..63]`, positive range `[1..31] * d`).
        d_super = _fp16_round_f32(np.max(dl_raw, axis=-2, keepdims=True) * np.float32(1.0 / 31.0))
        nz_d = d_super > np.float32(0.0)
        inv_d = np.where(nz_d, np.float32(1.0) / np.where(nz_d, d_super, np.float32(1.0)), np.float32(0.0))
        ls_off = np.clip(_round_half_away_f32(dl_raw * inv_d), np.float32(0.0), np.float32(31.0))
        dl_eff = np.where(nz_d, ls_off * d_super, np.float32(0.0))
    else:
        dl_eff = _fp16_round_f32(dl_raw)

    nz = dl_eff > np.float32(0.0)
    inv_dl = np.where(nz, np.float32(1.0) / np.where(nz, dl_eff, np.float32(1.0)), np.float32(0.0))
    scaled = blocks * inv_dl
    # O(N) nearest-codebook index via searchsorted against the 15 exact midpoints.
    idx = np.searchsorted(IQ4NL_MIDPOINTS, scaled)
    dq = np.where(nz, IQ4NL_KVALUES[idx] * dl_eff, np.float32(0.0))
    return dq


def _quant_dequant_iq4_xs_blocks(
    w_2d: np.ndarray,
    *,
    lct_grid: tuple[float, ...] = (1.0,),
    col_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Vectorized GGML IQ4_XS (256 super-block / 32 sub-block non-linear 4-bit) simulator + LCT."""
    f32 = np.ascontiguousarray(w_2d, dtype=np.float32)
    orig_shape = f32.shape
    in_dim = orig_shape[-1]
    if in_dim % 32 != 0:
        raise ValueError(f"IQ4_XS simulation requires innermost dim divisible by 32, got {orig_shape}")

    use_sb = (in_dim % 256) == 0
    if use_sb:
        blocks = f32.reshape(-1, in_dim // 256, 8, 32)
        cw = (
            np.asarray(col_weights, dtype=np.float32).reshape(1, in_dim // 256, 8, 32)
            if col_weights is not None
            else None
        )
    else:
        blocks = f32.reshape(-1, in_dim // 32, 32)
        cw = (
            np.asarray(col_weights, dtype=np.float32).reshape(1, in_dim // 32, 32)
            if col_weights is not None
            else None
        )

    best_dq: np.ndarray | None = None
    best_err: np.ndarray | None = None
    best_beta = np.ones(blocks.shape[:-1], dtype=np.float32)

    for beta in lct_grid:
        dq = _iq4_xs_single_beta(blocks, beta, use_superblock=use_sb)
        if len(lct_grid) == 1:
            return dq.reshape(orig_shape), float(beta)
        diff2 = (dq - blocks) ** 2
        if cw is not None:
            diff2 = diff2 * cw
        err = np.sum(diff2, axis=-1)
        if best_dq is None or best_err is None:
            best_dq = dq
            best_err = err
            best_beta.fill(np.float32(beta))
        else:
            better = err < best_err
            best_dq = np.where(better[..., None], dq, best_dq)
            best_err = np.where(better, err, best_err)
            best_beta = np.where(better, np.float32(beta), best_beta)

    assert best_dq is not None
    return best_dq.reshape(orig_shape), float(np.mean(best_beta))


def simulate_block_quantize(
    w: np.ndarray,
    *,
    target_quant: str = "Q4_K",
    lct_grid: Sequence[float] | None = None,
    col_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Simulate GGML block quantization (`Q4_K` / `IQ4_XS` / `Q8_0`) with optional FlatQuant LCT."""
    tq = validate_target_quant(target_quant)
    grid = _normalize_lct_grid(lct_grid)
    if tq == "Q4_K":
        return _quant_dequant_q4_k_blocks(w, lct_grid=grid, col_weights=col_weights)
    if tq == "IQ4_XS":
        return _quant_dequant_iq4_xs_blocks(w, lct_grid=grid, col_weights=col_weights)
    return _quant_dequant_q8_0_blocks(w, lct_grid=grid, col_weights=col_weights)


def _functional_quant_mse_chunk(
    w_chunk: np.ndarray,
    *,
    col_scale: np.ndarray | None,
    row_scale_chunk: np.ndarray | None,
    cw_orig: np.ndarray | None,
    cw_scaled: np.ndarray | None,
    target_quant: str,
    lct_grid: tuple[float, ...],
) -> tuple[np.ndarray, float, int]:
    """Evaluate exact original-coordinate functional quant MSE on a 2D row slice `(r, in_dim)`."""
    w_scaled = w_chunk
    if col_scale is not None:
        w_scaled = w_scaled * col_scale[None, :]
    if row_scale_chunk is not None:
        w_scaled = w_scaled * row_scale_chunk[:, None]

    w_dq, mean_beta = simulate_block_quantize(
        w_scaled,
        target_quant=target_quant,
        lct_grid=lct_grid,
        col_weights=cw_scaled,
    )

    w_eff = w_dq
    if col_scale is not None:
        w_eff = w_eff / col_scale[None, :]
    if row_scale_chunk is not None:
        w_eff = w_eff / row_scale_chunk[:, None]

    err2 = (w_eff - w_chunk).astype(np.float64) ** 2
    if cw_orig is not None:
        err2 = err2 * cw_orig.astype(np.float64)[None, :]
    col_err = err2.sum(axis=0)
    return col_err, float(mean_beta) * float(w_chunk.shape[0]), int(w_chunk.shape[0])


def compute_functional_quant_mse(
    w: np.ndarray,
    *,
    col_scale: np.ndarray | None = None,
    row_scale: np.ndarray | None = None,
    col_weights: np.ndarray | None = None,
    target_quant: str = "Q4_K",
    lct_grid: Sequence[float] | None = None,
    block_size: int | None = None,
    workers: int = 1,
) -> tuple[float, np.ndarray, float]:
    """Compute exact scale-invariant functional quantization MSE in original effective coordinates.

    For column scale `s` (`W' = W * diag(s)`, input `x' = diag(s)^-1 x`), the reconstructed
    effective matrix is `W_eff = Q(W * diag(s)) * diag(s)^-1`, and the activation-weighted
    output MSE is `sum_{r,j} a_j * (W_eff[r,j] - W[r,j])^2`. This is strictly scale-invariant
    (shrinking `s` cannot artificially lower MSE) and directly tracks functional output drift.
    """
    w_f32 = np.ascontiguousarray(w, dtype=np.float32)
    if w_f32.ndim < 2:
        raise ValueError(f"compute_functional_quant_mse expects >=2D weight, got {w_f32.shape}")

    in_dim = int(w_f32.shape[-1])
    w_2d = w_f32.reshape(-1, in_dim)
    n_rows = int(w_2d.shape[0])

    cw_orig: np.ndarray | None = (
        np.asarray(col_weights, dtype=np.float32).reshape(-1) if col_weights is not None else None
    )
    cw_scaled = cw_orig
    cs: np.ndarray | None = None

    if col_scale is not None:
        cs = np.asarray(col_scale, dtype=np.float32).reshape(-1)
        if cs.shape[0] != in_dim:
            raise ValueError(f"col_scale len {cs.shape[0]} != weight in_dim {in_dim}")
        inv_cs2 = np.float32(1.0) / np.maximum(cs * cs, np.float32(1e-12))
        cw_scaled = inv_cs2 if cw_orig is None else (cw_orig * inv_cs2)

    rs_flat: np.ndarray | None = None
    if row_scale is not None:
        rs = np.asarray(row_scale, dtype=np.float32)
        if w_f32.ndim == 2:
            rs_flat = rs.reshape(-1)
            if rs_flat.shape[0] != w_f32.shape[0]:
                raise ValueError(f"row_scale len {rs_flat.shape[0]} != weight out_dim {w_f32.shape[0]}")
        elif w_f32.ndim == 3:
            if rs.shape != w_f32.shape[:2]:
                raise ValueError(f"3D row_scale shape {rs.shape} != weight shape[:2] {w_f32.shape[:2]}")
            rs_flat = rs.reshape(-1)
        else:
            raise ValueError(f"row_scale unsupported for {w_f32.ndim}D tensor")

    grid = _normalize_lct_grid(lct_grid)
    n_workers = max(1, int(workers))

    if n_workers > 1 and w_f32.size >= _PARALLEL_MIN_ELEMS and n_rows >= 256:
        # Cache-friendly row chunks across CPU threads (NumPy releases GIL on C loops).
        n_chunks = min(n_workers * 2, max(2, n_rows // 256))
        bounds = np.linspace(0, n_rows, n_chunks + 1, dtype=np.int64)
        slices = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_chunks) if bounds[i + 1] > bounds[i]]

        def _run_slice(sl: tuple[int, int]) -> tuple[np.ndarray, float, int]:
            r0, r1 = sl
            return _functional_quant_mse_chunk(
                w_2d[r0:r1],
                col_scale=cs,
                row_scale_chunk=rs_flat[r0:r1] if rs_flat is not None else None,
                cw_orig=cw_orig,
                cw_scaled=cw_scaled,
                target_quant=target_quant,
                lct_grid=grid,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            chunk_results = list(pool.map(_run_slice, slices))

        col_err = np.zeros((in_dim,), dtype=np.float64)
        beta_weighted = 0.0
        rows_acc = 0
        for ce, bw, rc in chunk_results:
            col_err += ce
            beta_weighted += bw
            rows_acc += rc
        mean_beta = beta_weighted / float(max(1, rows_acc))
    else:
        col_err, beta_weighted, rows_acc = _functional_quant_mse_chunk(
            w_2d,
            col_scale=cs,
            row_scale_chunk=rs_flat,
            cw_orig=cw_orig,
            cw_scaled=cw_scaled,
            target_quant=target_quant,
            lct_grid=grid,
        )
        mean_beta = beta_weighted / float(max(1, rows_acc))

    total_mse = float(col_err.sum() / float(max(1, w_f32.size)))

    if block_size is not None and in_dim % block_size == 0:
        per_block = col_err.reshape(in_dim // block_size, block_size).sum(axis=1)
    else:
        per_block = col_err
    return total_mse, per_block, mean_beta


def apply_lct_weight_clip_monotone(
    w: np.ndarray,
    *,
    target_quant: str = "Q4_K",
    lct_grid: Sequence[float] = DEFAULT_LCT_GRID,
    col_weights: np.ndarray | None = None,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional FlatQuant-style per-block weight pre-clipping gated by strict monotone quant MSE.

    NOTE: OFF by default because hard weight clipping modifies the BF16/FP32 function slightly
    (unlike exact diagonal gauges which satisfy `max_abs_err < 1e-5`). When explicitly enabled,
    each `group_size`-element block is clipped to `[-beta * amax, +beta * amax]` ONLY if
    simulated target quantization MSE strictly decreases relative to unclipped `beta=1.0`.
    """
    w_f32 = np.ascontiguousarray(w, dtype=np.float32)
    in_dim = w_f32.shape[-1]
    if in_dim % group_size != 0:
        return w_f32.copy(), {"applied_blocks": 0, "total_blocks": 0, "mean_beta": 1.0}

    grid = _normalize_lct_grid(lct_grid)
    cw = np.asarray(col_weights, dtype=np.float32).reshape(-1) if col_weights is not None else None
    base_dq, _ = simulate_block_quantize(w_f32, target_quant=target_quant, lct_grid=(1.0,))
    base_err2 = (base_dq - w_f32).astype(np.float64) ** 2
    if cw is not None:
        base_err2 = base_err2 * cw.astype(np.float64).reshape((1,) * (w_f32.ndim - 1) + (in_dim,))

    n_grp = in_dim // group_size
    base_blk_err = base_err2.reshape(-1, n_grp, group_size).sum(axis=-1)
    best_blk_err = base_blk_err.copy()
    best_w = w_f32.reshape(-1, n_grp, group_size).copy()
    best_beta = np.ones(best_blk_err.shape, dtype=np.float32)

    orig_blocks = w_f32.reshape(-1, n_grp, group_size)
    amax = np.max(np.abs(orig_blocks), axis=-1, keepdims=True)

    for beta in grid:
        if beta >= 1.0:
            continue
        lim = amax * np.float32(beta)
        cand = np.clip(orig_blocks, -lim, lim).reshape(w_f32.shape)
        cand_dq, _ = simulate_block_quantize(cand, target_quant=target_quant, lct_grid=(1.0,))
        cand_err2 = (cand_dq - w_f32).astype(np.float64) ** 2
        if cw is not None:
            cand_err2 = cand_err2 * cw.astype(np.float64).reshape(
                (1,) * (w_f32.ndim - 1) + (in_dim,)
            )
        cand_blk_err = cand_err2.reshape(-1, n_grp, group_size).sum(axis=-1)
        better = cand_blk_err < best_blk_err
        best_w = np.where(better[..., None], cand.reshape(-1, n_grp, group_size), best_w)
        best_blk_err = np.where(better, cand_blk_err, best_blk_err)
        best_beta = np.where(better, np.float32(beta), best_beta)

    out = np.ascontiguousarray(best_w.reshape(w_f32.shape), dtype=np.float32)
    applied = int(np.sum(best_beta < np.float32(1.0)))
    total = int(best_beta.size)
    return out, {
        "applied_blocks": applied,
        "total_blocks": total,
        "mean_beta": float(np.mean(best_beta)),
        "mse_before": float(base_blk_err.sum() / float(max(1, w_f32.size))),
        "mse_after": float(best_blk_err.sum() / float(max(1, w_f32.size))),
    }


# ---------------------------------------------------------------------------
# Optional Imatrix Loader (GGUF imatrix + legacy `.dat` + `.npz`/`.json`)
# ---------------------------------------------------------------------------


def load_imatrix(path: Path | str | None) -> dict[str, np.ndarray]:
    """Load per-tensor diagonal activation energy `E[x_j^2]` from GGUF, legacy `.dat`, `.npz`, or `.json`."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"imatrix file not found: {p}")

    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"JSON imatrix {p} must be a dict of tensor_name -> list[float]")
        return {str(k): np.asarray(v, dtype=np.float32).reshape(-1) for k, v in obj.items()}

    if p.suffix.lower() == ".npz":
        out: dict[str, np.ndarray] = {}
        with np.load(p, allow_pickle=False) as npz:
            for k in npz.files:
                out[str(k)] = np.asarray(npz[k], dtype=np.float32).reshape(-1)
        return out

    with p.open("rb") as fh:
        magic = fh.read(4)

    if magic == uqt.GGUF_MAGIC:
        # Modern GGUF imatrix format (`common/imatrix-loader.cpp:82-165`):
        # `<tensor>.in_sum2` and `<tensor>.counts`
        energies: dict[str, np.ndarray] = {}
        with GGUFCheckpoint(p) as ckpt:
            sum2_names = [n for n in ckpt.keys() if n.endswith(".in_sum2")]
            for sname in sum2_names:
                base = sname[: -len(".in_sum2")]
                cname = f"{base}.counts"
                s2 = ckpt.read_f32(sname).reshape(-1)
                if cname in ckpt:
                    cnt = ckpt.read_f32(cname).reshape(-1)
                    denom = float(max(1.0, float(np.mean(cnt)))) if cnt.size else 1.0
                else:
                    denom = 1.0
                energies[base] = np.maximum(s2 / np.float32(denom), np.float32(1e-12))
        return energies

    # Legacy llama-imatrix `.dat` binary format (`common/imatrix-loader.cpp:10-80`)
    energies = {}
    with p.open("rb") as fh:
        n_entries_raw = fh.read(4)
        if len(n_entries_raw) != 4:
            raise ValueError(f"Truncated legacy imatrix file: {p}")
        n_entries = struct.unpack("<i", n_entries_raw)[0]
        if n_entries < 1:
            raise ValueError(f"Invalid legacy imatrix n_entries={n_entries} in {p}")
        for _ in range(n_entries):
            name_len = struct.unpack("<i", fh.read(4))[0]
            name = fh.read(name_len).decode("utf-8", errors="replace")
            ncall, nval = struct.unpack("<ii", fh.read(8))
            vals = np.frombuffer(fh.read(4 * nval), dtype=np.dtype("<f4")).copy()
            denom = float(max(1, ncall))
            energies[name] = np.maximum(vals / np.float32(denom), np.float32(1e-12))
    return energies


def _lookup_imatrix_energy(
    imatrix: dict[str, np.ndarray],
    tensor_names: Sequence[str],
    expected_dim: int,
) -> np.ndarray | None:
    """Resolve activation energy `E[x_j^2]` for any consumer tensor name, averaging if multiple exist."""
    if not imatrix:
        return None
    hits: list[np.ndarray] = []
    for tname in tensor_names:
        candidates = [tname]
        if tname.endswith(".weight"):
            candidates.append(tname[: -len(".weight")])
        for cand in candidates:
            arr = imatrix.get(cand)
            if arr is not None and arr.shape == (expected_dim,):
                if np.all(np.isfinite(arr)) and float(np.max(arr)) > 0.0:
                    hits.append(np.maximum(arr.astype(np.float32), np.float32(1e-12)))
                    break
    if not hits:
        return None
    return np.mean(np.stack(hits, axis=0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Scale Selection, Norm-Round Compensation & Strict Monotone MSE Guard
# ---------------------------------------------------------------------------


@dataclass
class MonotoneGuardResult:
    accepted: bool
    scale: np.ndarray
    mse_before: float
    mse_after: float
    rel_delta: float
    mean_lct_beta: float
    reason: str
    blocks_accepted: int = 0
    blocks_total: int = 0


def compute_group_column_scales(
    weights: Sequence[np.ndarray],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    alpha: float = 0.5,
    gamma_act: float = 0.25,
    act_energy: np.ndarray | None = None,
    max_scale: float = DEFAULT_MAX_SCALE,
    scale_mode: str = "continuous",
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute within-group (`g=32`) diagonal column scales combining weight-RMS and activation energy.

    Formula per `group_size`-element quantization block `g`:
        s_j = clip( (gmean_g(sigma) / sigma_j)^alpha * (a_j / gmean_g(a))^gamma_act, 1/max_scale, max_scale )

    Under `alpha=0.5, gamma_act=0.25`, this is the closed-form Cauchy-Schwarz optimum minimizing
    activation-weighted block quantization MSE. When `act_energy is None`, `gamma_act` term is 1.0
    (pure within-group column-RMS equilibration).
    """
    if not weights:
        raise ValueError("weights must be non-empty")
    in_dim = int(weights[0].shape[-1])
    if in_dim % group_size != 0:
        return np.ones((in_dim,), dtype=np.float32)
    if scale_mode not in SUPPORTED_SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected {SUPPORTED_SCALE_MODES}")

    sum_sq = np.zeros((in_dim,), dtype=np.float64)
    total_rows = 0
    for w in weights:
        w2 = np.asarray(w, dtype=np.float32).reshape(-1, in_dim)
        sum_sq += np.sum(w2.astype(np.float64) ** 2, axis=0)
        total_rows += int(w2.shape[0])

    sigma = np.sqrt(sum_sq / float(max(1, total_rows)) + float(eps))
    n_groups = in_dim // group_size
    sig_g = np.maximum(sigma.reshape(n_groups, group_size), float(eps))
    sig_gmean = np.exp(np.mean(np.log(sig_g), axis=-1, keepdims=True))
    raw_s = np.power(sig_gmean / sig_g, float(alpha))

    if act_energy is not None and float(gamma_act) != 0.0:
        a = np.asarray(act_energy, dtype=np.float64).reshape(-1)
        if a.shape != (in_dim,):
            raise ValueError(f"act_energy shape {a.shape} != expected ({in_dim},)")
        a_g = np.maximum(a.reshape(n_groups, group_size), float(eps))
        a_gmean = np.exp(np.mean(np.log(a_g), axis=-1, keepdims=True))
        raw_s = raw_s * np.power(a_g / a_gmean, float(gamma_act))

    s = np.clip(raw_s, 1.0 / float(max_scale), float(max_scale)).reshape(in_dim)
    if scale_mode == "power2":
        lo_exp = int(math.ceil(-math.log2(float(max_scale)) - 1e-12))
        hi_exp = int(math.floor(math.log2(float(max_scale)) + 1e-12))
        exps = np.clip(np.rint(np.log2(np.maximum(s, 1e-12))), lo_exp, hi_exp)
        s = np.power(2.0, exps)
    return s.astype(np.float32)


def compute_round_compensated_norm_scale(
    norm_w: np.ndarray,
    cand_s: np.ndarray,
    *,
    norm_dtype: str = "F32",
    norm_offset: float = 0.0,
    min_abs: float = DEFAULT_NORM_MIN_ABS,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold `cand_s` into RMSNorm weight with exact dtype-round compensation (`s_ex`).

    Supports BOTH standard multiplicative norms (`norm_offset=0.0`, all GGUF norms + HF
    `linear_attn.norm`) and HF Qwen3.5/3.8 zero-centered norms (`norm_offset=1.0`,
    effective `gamma = 1 + w_hf`, updated via `w_new = round((1 + w_hf) / s - 1)`).

    Returns `(norm_w_new_f32, s_ex_f32)` satisfying:
        `(norm_w_new + norm_offset) * s_ex == (norm_w + norm_offset)`
    to FP32 precision (`~1e-7`), even when `norm_dtype == "BF16"`.
    """
    w0 = np.asarray(norm_w, dtype=np.float32).reshape(-1)
    s0 = np.asarray(cand_s, dtype=np.float32).reshape(-1)
    if w0.shape != s0.shape:
        raise ValueError(f"norm_w shape {w0.shape} != cand_s shape {s0.shape}")

    off = np.float32(norm_offset)
    gamma0 = w0 + off
    valid = (np.abs(gamma0) >= np.float32(min_abs)) & np.isfinite(s0) & (s0 > np.float32(0.0))

    gamma_div = np.where(valid, gamma0 / np.where(valid, s0, np.float32(1.0)), gamma0)
    w_new_cand = np.where(valid, gamma_div - off, w0)
    w_new_rounded = round_to_storage_dtype(w_new_cand, norm_dtype)
    gamma_new_act = w_new_rounded + off

    safe_new = valid & np.isfinite(gamma_new_act) & (np.abs(gamma_new_act) >= np.float32(min_abs))
    s_ex_raw = np.where(
        safe_new,
        gamma0 / np.where(safe_new, gamma_new_act, np.float32(1.0)),
        np.float32(1.0),
    )
    in_bounds = (
        safe_new
        & np.isfinite(s_ex_raw)
        & (s_ex_raw >= np.float32(1.0 / max_scale))
        & (s_ex_raw <= np.float32(max_scale))
    )

    w_final = np.where(in_bounds, w_new_rounded, w0).astype(np.float32)
    s_ex = np.where(in_bounds, s_ex_raw, np.float32(1.0)).astype(np.float32)
    return w_final, s_ex


def _slice_probe_rows(w: np.ndarray, probe_rows: int) -> np.ndarray:
    """Deterministically subsample leading rows during candidate search (0 = use ALL rows)."""
    if probe_rows <= 0:
        return w
    if w.ndim == 2:
        n_rows = w.shape[0]
        if n_rows <= probe_rows:
            return w
        idx = np.linspace(0, n_rows - 1, probe_rows, dtype=np.int64)
        return np.ascontiguousarray(w[idx], dtype=np.float32)
    if w.ndim == 3:
        # 3D MoE tensor (E, out, in): subsample flattened leading dims deterministically.
        flat = w.reshape(-1, w.shape[-1])
        if flat.shape[0] <= probe_rows:
            return flat
        idx = np.linspace(0, flat.shape[0] - 1, probe_rows, dtype=np.int64)
        return np.ascontiguousarray(flat[idx], dtype=np.float32)
    return w


def apply_monotone_mse_guard(
    weights: Sequence[np.ndarray],
    candidate_s: np.ndarray,
    *,
    col_weights: np.ndarray | None = None,
    paired_row_weights: Sequence[np.ndarray] | None = None,
    paired_row_scale: np.ndarray | None = None,
    paired_row_col_weights: Sequence[np.ndarray | None] | None = None,
    col_scale_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    target_quant: str = "Q4_K",
    lct_grid: Sequence[float] | None = None,
    min_rel_gain: float = 0.0,
    workers: int = 1,
) -> MonotoneGuardResult:
    """Strict monotone quantization-MSE safeguard for ANY candidate diagonal scale vector.

    Simulates target block quantization (`Q4_K` / `IQ4_XS` / `Q8_0`) before (`s=1`) and after
    (`s=candidate_s`) in scale-invariant original effective coordinates across ALL tensors in the
    gauge pair (including two-sided row-scaled tensors for `G2b` and `FA_Dv`).

    KEEP iff `total_mse_after < total_mse_before * (1.0 - min_rel_gain)` and all values are finite;
    REVERT unconditionally to identity `s = np.ones_like(candidate_s)` otherwise!
    """
    s_cand = np.asarray(candidate_s, dtype=np.float32)
    ones = np.ones_like(s_cand, dtype=np.float32)

    if not np.all(np.isfinite(s_cand)) or np.any(s_cand <= np.float32(0.0)):
        return MonotoneGuardResult(
            accepted=False,
            scale=ones,
            mse_before=0.0,
            mse_after=0.0,
            rel_delta=0.0,
            mean_lct_beta=1.0,
            reason="invalid_non_positive_or_non_finite_scale",
        )

    eff_col_s = col_scale_transform(s_cand) if col_scale_transform is not None else s_cand

    total_err_before = 0.0
    total_err_after = 0.0
    total_elems = 0
    betas: list[float] = []

    for w in weights:
        m_before, _, b_before = compute_functional_quant_mse(
            w,
            col_scale=None,
            col_weights=col_weights,
            target_quant=target_quant,
            lct_grid=lct_grid,
            workers=workers,
        )
        m_after, _, b_after = compute_functional_quant_mse(
            w,
            col_scale=eff_col_s,
            col_weights=col_weights,
            target_quant=target_quant,
            lct_grid=lct_grid,
            workers=workers,
        )
        total_err_before += m_before * float(w.size)
        total_err_after += m_after * float(w.size)
        total_elems += int(w.size)
        betas.append(b_after if m_after < m_before else b_before)

    if paired_row_weights is not None:
        if paired_row_scale is None:
            raise ValueError("paired_row_scale is required when paired_row_weights is provided")
        for idx, pw in enumerate(paired_row_weights):
            pcw = (
                paired_row_col_weights[idx]
                if paired_row_col_weights is not None and idx < len(paired_row_col_weights)
                else None
            )
            m_before, _, b_before = compute_functional_quant_mse(
                pw,
                row_scale=None,
                col_weights=pcw,
                target_quant=target_quant,
                lct_grid=lct_grid,
                workers=workers,
            )
            m_after, _, b_after = compute_functional_quant_mse(
                pw,
                row_scale=paired_row_scale,
                col_weights=pcw,
                target_quant=target_quant,
                lct_grid=lct_grid,
                workers=workers,
            )
            total_err_before += m_before * float(pw.size)
            total_err_after += m_after * float(pw.size)
            total_elems += int(pw.size)
            betas.append(b_after if m_after < m_before else b_before)

    mse_before = total_err_before / float(max(1, total_elems))
    mse_after = total_err_after / float(max(1, total_elems))
    mean_beta = float(np.mean(betas)) if betas else 1.0

    if (
        math.isfinite(mse_before)
        and math.isfinite(mse_after)
        and mse_before > 0.0
        and mse_after < mse_before * (1.0 - float(min_rel_gain))
    ):
        rel_delta = (mse_after - mse_before) / mse_before
        return MonotoneGuardResult(
            accepted=True,
            scale=s_cand.copy(),
            mse_before=mse_before,
            mse_after=mse_after,
            rel_delta=rel_delta,
            mean_lct_beta=mean_beta,
            reason="strict_mse_improvement",
        )

    return MonotoneGuardResult(
        accepted=False,
        scale=ones,
        mse_before=mse_before,
        mse_after=mse_before,
        rel_delta=0.0,
        mean_lct_beta=mean_beta,
        reason="monotone_mse_guard_reverted",
    )


def _optimize_col_gauge_blocks(
    weights: Sequence[np.ndarray],
    *,
    target_quant: str = "Q4_K",
    group_size: int = DEFAULT_GROUP_SIZE,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    gamma_act: float = 0.25,
    act_energy: np.ndarray | None = None,
    lct_grid: Sequence[float] | None = DEFAULT_LCT_GRID,
    max_scale: float = DEFAULT_MAX_SCALE,
    scale_mode: str = "continuous",
    probe_rows: int = DEFAULT_PROBE_ROWS,
    workers: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Per-block candidate scale search picking the strictly best scale per quantization block.

    Evaluates each independent quantization unit (`256` for `Q4_K`/`IQ4_XS` when divisible,
    else `32`; `32` for `Q8_0`) across `alpha_grid`, keeping a candidate on block `b` ONLY if
    it strictly lowers simulated functional quantization MSE vs identity `s=1`.
    """
    tq = validate_target_quant(target_quant)
    in_dim = int(weights[0].shape[-1])
    if in_dim % group_size != 0:
        return np.ones((in_dim,), dtype=np.float32), 0, 0

    eval_blk = 256 if (tq in ("Q4_K", "IQ4_XS") and (in_dim % 256 == 0)) else group_size
    n_eval_blks = in_dim // eval_blk
    probed = [_slice_probe_rows(w, probe_rows) for w in weights]

    base_blk_err = np.zeros((n_eval_blks,), dtype=np.float64)
    for pw in probed:
        _, pb, _ = compute_functional_quant_mse(
            pw,
            col_scale=None,
            col_weights=act_energy,
            target_quant=tq,
            lct_grid=lct_grid,
            block_size=eval_blk,
            workers=workers,
        )
        base_blk_err += pb

    best_blk_err = base_blk_err.copy()
    best_s = np.ones((n_eval_blks, eval_blk), dtype=np.float32)

    gamma_candidates = (float(gamma_act), 0.0) if (act_energy is not None and gamma_act > 0.0) else (0.0,)

    for g_act in gamma_candidates:
        for alpha in alpha_grid:
            if float(alpha) == 0.0 and g_act == 0.0:
                continue
            cand_s = compute_group_column_scales(
                weights,
                group_size=group_size,
                alpha=float(alpha),
                gamma_act=g_act,
                act_energy=act_energy,
                max_scale=max_scale,
                scale_mode=scale_mode,
            )
            cand_blk_err = np.zeros((n_eval_blks,), dtype=np.float64)
            for pw in probed:
                _, pb, _ = compute_functional_quant_mse(
                    pw,
                    col_scale=cand_s,
                    col_weights=act_energy,
                    target_quant=tq,
                    lct_grid=lct_grid,
                    block_size=eval_blk,
                    workers=workers,
                )
                cand_blk_err += pb
            better = cand_blk_err < best_blk_err
            if np.any(better):
                best_blk_err = np.where(better, cand_blk_err, best_blk_err)
                best_s = np.where(better[:, None], cand_s.reshape(n_eval_blks, eval_blk), best_s)

    n_acc = int(np.sum(best_blk_err < base_blk_err))
    return best_s.reshape(in_dim).astype(np.float32), n_acc, n_eval_blks


# ---------------------------------------------------------------------------
# Architecture & Gauge-Pair Discovery (GGUF + HF Safetensors)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GaugePairSpec:
    layer_idx: int
    gauge_type: str  # "G1" | "G2" | "G2b" | "FA_Dv" | "GDN_G1_out"
    layer_kind: str  # "gdn" | "fa" | "mtp_fa" | "hc_gdn" | "hc_fa"
    primary_tensor: str
    consumer_tensors: tuple[str, ...]
    norm_offset: float = 0.0
    head_dim: int | None = None
    n_head: int | None = None
    n_head_kv: int | None = None
    num_v_heads: int | None = None
    hc_mult: int | None = None
    hc_extra_consumers: tuple[str, ...] = ()

    def all_tensors(self) -> tuple[str, ...]:
        return (self.primary_tensor, *self.hc_extra_consumers, *self.consumer_tensors)


@dataclass
class DiscoveryReport:
    checkpoint_path: str
    checkpoint_format: str  # "gguf" | "safetensors"
    architecture: str
    total_tensors: int
    num_trunk_layers: int
    gdn_layers: list[int]
    fa_layers: list[int]
    mtp_layers: list[int]
    hf_norm_mode: str
    enabled_gauges: list[str]
    gauge_pairs: list[GaugePairSpec]
    gauge_counts: dict[str, int]
    missing_tensors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema": INSPECT_SCHEMA_VERSION,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_format": self.checkpoint_format,
            "architecture": self.architecture,
            "total_tensors": self.total_tensors,
            "num_trunk_layers": self.num_trunk_layers,
            "num_gdn_layers": len(self.gdn_layers),
            "num_fa_layers": len(self.fa_layers),
            "num_mtp_layers": len(self.mtp_layers),
            "gdn_layers": self.gdn_layers,
            "fa_layers": self.fa_layers,
            "mtp_layers": self.mtp_layers,
            "hf_norm_mode": self.hf_norm_mode,
            "enabled_gauges": self.enabled_gauges,
            "total_gauge_pairs": len(self.gauge_pairs),
            "gauge_counts": self.gauge_counts,
            "missing_tensors": self.missing_tensors,
            "zero_missing_tensors": len(self.missing_tensors) == 0,
            "warnings": self.warnings,
        }


def _infer_fa_head_geometry(
    *,
    v_shape: tuple[int, ...],
    o_shape: tuple[int, ...],
    q_norm_shape: tuple[int, ...] | None,
    n_head_meta: int | None,
    n_head_kv_meta: int | None,
    head_dim_meta: int | None,
) -> tuple[int, int, int] | None:
    """Resolve `(head_dim, n_head, n_head_kv)` for FA_Dv with strict divisibility verification."""
    v_out = int(v_shape[0])
    o_in = int(o_shape[1])

    head_dim: int | None = None
    if head_dim_meta and head_dim_meta > 0:
        head_dim = int(head_dim_meta)
    elif q_norm_shape is not None and len(q_norm_shape) == 1 and q_norm_shape[0] > 0:
        head_dim = int(q_norm_shape[0])
    elif n_head_meta and n_head_meta > 0 and o_in % int(n_head_meta) == 0:
        head_dim = o_in // int(n_head_meta)

    if head_dim is None or head_dim <= 0:
        return None
    if v_out % head_dim != 0 or o_in % head_dim != 0:
        return None

    n_head = int(n_head_meta) if (n_head_meta and int(n_head_meta) * head_dim == o_in) else (o_in // head_dim)
    n_head_kv = (
        int(n_head_kv_meta)
        if (n_head_kv_meta and int(n_head_kv_meta) * head_dim == v_out)
        else (v_out // head_dim)
    )
    if n_head <= 0 or n_head_kv <= 0 or n_head % n_head_kv != 0:
        return None
    return head_dim, n_head, n_head_kv


def _discover_gguf_gauges(
    hdr: GGUFHeader,
    *,
    gauges: tuple[str, ...],
    include_mtp: bool = False,
) -> DiscoveryReport:
    arch = hdr.architecture or "unknown"
    meta = hdr.metadata
    nextn_layers = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    block_count = int(meta.get(f"{arch}.block_count", 0) or 0)
    n_head_meta = meta.get(f"{arch}.attention.head_count")
    n_head_kv_meta = meta.get(f"{arch}.attention.head_count_kv")
    head_dim_meta = meta.get(f"{arch}.attention.key_length") or meta.get(f"{arch}.attention.value_length")

    by_layer: dict[int, dict[str, tuple[str, tuple[int, ...]]]] = {}
    for name in hdr.tensor_order:
        m = _GGUF_BLK_RE.match(name)
        if not m:
            continue
        li = int(m.group(1))
        suf = m.group(2)
        by_layer.setdefault(li, {})[suf] = (name, hdr.tensors[name].shape)

    all_layers = sorted(by_layer.keys())
    gdn_layers: list[int] = []
    fa_layers: list[int] = []
    mtp_layers: list[int] = []
    pairs: list[GaugePairSpec] = []
    missing: list[str] = []
    warnings: list[str] = []
    gauge_counts: dict[str, int] = {g: 0 for g in gauges}

    for li in all_layers:
        sufs = by_layer[li]
        is_mtp = any(s.startswith("nextn.") for s in sufs) or (
            nextn_layers > 0 and block_count > 0 and li >= (block_count - nextn_layers)
        )
        is_hc = "hc_attn_norm.weight" in sufs
        is_gdn = ("ssm_out.weight" in sufs) or ("ssm_norm.weight" in sufs)
        is_fa = ("attn_output.weight" in sufs) and not is_gdn

        if is_mtp:
            mtp_layers.append(li)
            if not include_mtp:
                continue
            layer_kind = "mtp_fa"
        elif is_gdn:
            gdn_layers.append(li)
            layer_kind = "hc_gdn" if is_hc else "gdn"
        elif is_fa:
            fa_layers.append(li)
            layer_kind = "hc_fa" if is_hc else "fa"
        else:
            warnings.append(f"blk.{li}: unrecognized layer topology ({sorted(sufs.keys())})")
            continue

        # --- G1: attn_norm (or stream-tied hc_attn_norm) <-> attention/GDN input projections ---
        if "G1" in gauges:
            if is_gdn:
                gdn_req = ["attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight"]
                g1_consumers = [sufs[k][0] for k in gdn_req if k in sufs]
                for k in gdn_req:
                    if k not in sufs:
                        missing.append(f"blk.{li}.{k}")
            else:
                if "attn_q.weight" in sufs:
                    fa_req = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
                    g1_consumers = [sufs[k][0] for k in fa_req if k in sufs]
                    for k in fa_req:
                        if k not in sufs:
                            missing.append(f"blk.{li}.{k}")
                elif "attn_qkv.weight" in sufs:
                    g1_consumers = [sufs["attn_qkv.weight"][0]]
                else:
                    g1_consumers = []
                    missing.append(f"blk.{li}.attn_q.weight")

            if is_hc:
                hc_norm = sufs.get("hc_attn_norm.weight")
                hc_down = sufs.get("hc_attn_down.weight")
                hc_inj = sufs.get("hc_attn_inject.weight")
                if hc_norm and hc_down and hc_inj and g1_consumers:
                    d_model = int(hdr.tensors[g1_consumers[0]].shape[-1])
                    hc_dim = int(hc_norm[1][0])
                    if hc_dim % d_model == 0:
                        pairs.append(
                            GaugePairSpec(
                                layer_idx=li,
                                gauge_type="G1",
                                layer_kind=layer_kind,
                                primary_tensor=hc_norm[0],
                                consumer_tensors=tuple(g1_consumers),
                                norm_offset=0.0,
                                hc_mult=hc_dim // d_model,
                                hc_extra_consumers=(hc_down[0], hc_inj[0]),
                            )
                        )
                        gauge_counts["G1"] += 1
                    else:
                        warnings.append(f"blk.{li}: hc_attn_norm dim {hc_dim} not divisible by d={d_model}")
                else:
                    missing.append(f"blk.{li}.hc_attn_norm/down/inject")
            else:
                if "attn_norm.weight" not in sufs:
                    missing.append(f"blk.{li}.attn_norm.weight")
                elif g1_consumers:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="G1",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["attn_norm.weight"][0],
                            consumer_tensors=tuple(g1_consumers),
                            norm_offset=0.0,
                        )
                    )
                    gauge_counts["G1"] += 1

        # --- FA_Dv: attn_v <-> attn_output (Full Attention only; exact with Gated Attention!) ---
        if "FA_Dv" in gauges and is_fa:
            if "attn_v.weight" not in sufs:
                missing.append(f"blk.{li}.attn_v.weight")
            elif "attn_output.weight" not in sufs:
                missing.append(f"blk.{li}.attn_output.weight")
            else:
                geom = _infer_fa_head_geometry(
                    v_shape=sufs["attn_v.weight"][1],
                    o_shape=sufs["attn_output.weight"][1],
                    q_norm_shape=sufs["attn_q_norm.weight"][1] if "attn_q_norm.weight" in sufs else None,
                    n_head_meta=int(n_head_meta) if n_head_meta is not None else None,
                    n_head_kv_meta=int(n_head_kv_meta) if n_head_kv_meta is not None else None,
                    head_dim_meta=int(head_dim_meta) if head_dim_meta is not None else None,
                )
                if geom is None:
                    warnings.append(
                        f"blk.{li}: could not resolve FA_Dv head geometry "
                        f"(v={sufs['attn_v.weight'][1]}, o={sufs['attn_output.weight'][1]})"
                    )
                else:
                    hd, nh, nh_kv = geom
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="FA_Dv",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["attn_v.weight"][0],
                            consumer_tensors=(sufs["attn_output.weight"][0],),
                            head_dim=hd,
                            n_head=nh,
                            n_head_kv=nh_kv,
                        )
                    )
                    gauge_counts["FA_Dv"] += 1

        # --- GDN_G1_out: ssm_norm <-> ssm_out (head-tied across all num_v_heads) ---
        if "GDN_G1_out" in gauges and is_gdn:
            if "ssm_norm.weight" not in sufs:
                missing.append(f"blk.{li}.ssm_norm.weight")
            elif "ssm_out.weight" not in sufs:
                missing.append(f"blk.{li}.ssm_out.weight")
            else:
                hv_dim = int(sufs["ssm_norm.weight"][1][0])
                v_total = int(sufs["ssm_out.weight"][1][1])
                if hv_dim > 0 and v_total % hv_dim == 0:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="GDN_G1_out",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["ssm_norm.weight"][0],
                            consumer_tensors=(sufs["ssm_out.weight"][0],),
                            norm_offset=0.0,
                            head_dim=hv_dim,
                            num_v_heads=v_total // hv_dim,
                        )
                    )
                    gauge_counts["GDN_G1_out"] += 1
                else:
                    warnings.append(
                        f"blk.{li}: ssm_out in_dim {v_total} not divisible by ssm_norm {hv_dim}"
                    )

        # --- G2: post_attention_norm (or hc_ffn_norm) <-> MLP / MoE inputs ---
        is_moe = "ffn_gate_inp.weight" in sufs
        if "G2" in gauges:
            if is_moe:
                # MoE safety (`qwen35moe.cpp:498-544`): MUST scale ALL 4 consumer groups!
                moe_req = ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"]
                moe_opt = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_gate_inp_shexp.weight"]
                g2_consumers = [sufs[k][0] for k in moe_req if k in sufs]
                for k in moe_req:
                    if k not in sufs:
                        missing.append(f"blk.{li}.{k}")
                for k in moe_opt:
                    if k in sufs:
                        g2_consumers.append(sufs[k][0])
            else:
                mlp_req = ["ffn_gate.weight", "ffn_up.weight"]
                g2_consumers = [sufs[k][0] for k in mlp_req if k in sufs]
                for k in mlp_req:
                    if k not in sufs:
                        missing.append(f"blk.{li}.{k}")

            if is_hc and "hc_ffn_norm.weight" in sufs:
                hc_norm = sufs.get("hc_ffn_norm.weight")
                hc_down = sufs.get("hc_ffn_down.weight")
                hc_inj = sufs.get("hc_ffn_inject.weight")
                if hc_norm and hc_down and hc_inj and g2_consumers:
                    d_model = int(hdr.tensors[g2_consumers[0]].shape[-1])
                    hc_dim = int(hc_norm[1][0])
                    if hc_dim % d_model == 0:
                        pairs.append(
                            GaugePairSpec(
                                layer_idx=li,
                                gauge_type="G2",
                                layer_kind=layer_kind,
                                primary_tensor=hc_norm[0],
                                consumer_tensors=tuple(g2_consumers),
                                norm_offset=0.0,
                                hc_mult=hc_dim // d_model,
                                hc_extra_consumers=(hc_down[0], hc_inj[0]),
                            )
                        )
                        gauge_counts["G2"] += 1
            else:
                norm_key = (
                    "post_attention_norm.weight"
                    if "post_attention_norm.weight" in sufs
                    else ("ffn_norm.weight" if "ffn_norm.weight" in sufs else None)
                )
                if norm_key is None:
                    missing.append(f"blk.{li}.post_attention_norm.weight")
                elif g2_consumers:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="G2",
                            layer_kind=layer_kind,
                            primary_tensor=sufs[norm_key][0],
                            consumer_tensors=tuple(g2_consumers),
                            norm_offset=0.0,
                        )
                    )
                    gauge_counts["G2"] += 1

        # --- G2b: SwiGLU ffn_up <-> ffn_down (dense MLP or shared expert) ---
        if "G2b" in gauges:
            if not is_moe:
                if "ffn_up.weight" not in sufs:
                    missing.append(f"blk.{li}.ffn_up.weight")
                elif "ffn_down.weight" not in sufs:
                    missing.append(f"blk.{li}.ffn_down.weight")
                else:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="G2b",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["ffn_up.weight"][0],
                            consumer_tensors=(sufs["ffn_down.weight"][0],),
                        )
                    )
                    gauge_counts["G2b"] += 1
            elif "ffn_up_shexp.weight" in sufs and "ffn_down_shexp.weight" in sufs:
                pairs.append(
                    GaugePairSpec(
                        layer_idx=li,
                        gauge_type="G2b",
                        layer_kind=layer_kind,
                        primary_tensor=sufs["ffn_up_shexp.weight"][0],
                        consumer_tensors=(sufs["ffn_down_shexp.weight"][0],),
                    )
                )
                gauge_counts["G2b"] += 1

    return DiscoveryReport(
        checkpoint_path=str(hdr.path),
        checkpoint_format="gguf",
        architecture=arch,
        total_tensors=len(hdr.tensors),
        num_trunk_layers=len(gdn_layers) + len(fa_layers),
        gdn_layers=gdn_layers,
        fa_layers=fa_layers,
        mtp_layers=mtp_layers,
        hf_norm_mode="gguf_standard",
        enabled_gauges=list(gauges),
        gauge_pairs=pairs,
        gauge_counts=gauge_counts,
        missing_tensors=missing,
        warnings=warnings,
    )


def _load_hf_config(ckpt_root: Path) -> dict[str, Any]:
    cfg_path = (ckpt_root.parent if ckpt_root.is_file() else ckpt_root) / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            text_cfg = cfg.get("text_config")
            if isinstance(text_cfg, dict):
                merged = dict(cfg)
                merged.update(text_cfg)
                return merged
            return cfg
    except Exception:
        return {}
    return {}


def _resolve_hf_norm_offset(
    ckpt: ShardedSafetensorsCheckpoint,
    cfg: dict[str, Any],
    hf_norm_mode: str,
    sample_norm_name: str | None,
) -> tuple[float, str]:
    mode = str(hf_norm_mode or "auto").strip().lower()
    if mode not in SUPPORTED_HF_NORM_MODES:
        raise ValueError(f"Unsupported hf_norm_mode={hf_norm_mode!r}; expected {SUPPORTED_HF_NORM_MODES}")
    if mode == "zero_centered":
        return 1.0, "zero_centered"
    if mode == "standard":
        return 0.0, "standard"

    # Auto-detection: check config.json model_type / architectures first, then tensor presence + mean.
    model_type = str(cfg.get("model_type", "")).lower()
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    if any(h in model_type or h in archs for h in _ZERO_CENTERED_ARCH_HINTS):
        return 1.0, "zero_centered"

    has_linear_attn = any(".linear_attn." in k for k in ckpt.keys())
    if has_linear_attn and sample_norm_name is not None and sample_norm_name in ckpt:
        arr = ckpt.read_f32(sample_norm_name)
        if abs(float(np.mean(arr))) < 0.5:
            return 1.0, "zero_centered"
    return 0.0, "standard"


def _discover_safetensors_gauges(
    ckpt: ShardedSafetensorsCheckpoint,
    *,
    gauges: tuple[str, ...],
    hf_norm_mode: str = "auto",
) -> DiscoveryReport:
    cfg = _load_hf_config(ckpt.root)
    arch = str(cfg.get("model_type") or (cfg.get("architectures") or ["safetensors"])[0])
    n_head_meta = cfg.get("num_attention_heads")
    n_head_kv_meta = cfg.get("num_key_value_heads")
    head_dim_meta = cfg.get("head_dim")

    by_layer: dict[int, dict[str, tuple[str, tuple[int, ...]]]] = {}
    sample_norm: str | None = None
    for name in ckpt.keys():
        if any(name.startswith(p) for p in _NON_DECODER_PREFIXES) or ".mtp." in name or name.startswith("mtp."):
            continue
        m = _HF_LAYER_RE.match(name)
        if not m:
            continue
        li = int(m.group(2))
        suf = m.group(3)
        by_layer.setdefault(li, {})[suf] = (name, ckpt.entry(name).shape)
        if sample_norm is None and suf == "input_layernorm.weight":
            sample_norm = name

    norm_offset, resolved_mode = _resolve_hf_norm_offset(ckpt, cfg, hf_norm_mode, sample_norm)

    gdn_layers: list[int] = []
    fa_layers: list[int] = []
    pairs: list[GaugePairSpec] = []
    missing: list[str] = []
    warnings: list[str] = []
    gauge_counts: dict[str, int] = {g: 0 for g in gauges}

    for li in sorted(by_layer.keys()):
        sufs = by_layer[li]
        is_gdn = any(s.startswith("linear_attn.") for s in sufs)
        is_fa = any(s.startswith("self_attn.") for s in sufs) and not is_gdn

        if is_gdn:
            gdn_layers.append(li)
            layer_kind = "gdn"
        elif is_fa:
            fa_layers.append(li)
            layer_kind = "fa"
        else:
            warnings.append(f"layer.{li}: unrecognized HF layer suffixes")
            continue

        # --- G1 ---
        if "G1" in gauges:
            if "input_layernorm.weight" not in sufs:
                missing.append(f"layer.{li}.input_layernorm.weight")
            else:
                if is_gdn:
                    if "linear_attn.in_proj_qkv.weight" in sufs:
                        req = [
                            "linear_attn.in_proj_qkv.weight",
                            "linear_attn.in_proj_z.weight",
                            "linear_attn.in_proj_a.weight",
                            "linear_attn.in_proj_b.weight",
                        ]
                        g1_cons = [sufs[k][0] for k in req if k in sufs]
                        for k in req:
                            if k not in sufs:
                                missing.append(f"layer.{li}.{k}")
                    elif "linear_attn.in_proj_qkvz.weight" in sufs:
                        req = ["linear_attn.in_proj_qkvz.weight", "linear_attn.in_proj_ba.weight"]
                        g1_cons = [sufs[k][0] for k in req if k in sufs]
                        for k in req:
                            if k not in sufs:
                                missing.append(f"layer.{li}.{k}")
                    else:
                        g1_cons = []
                        missing.append(f"layer.{li}.linear_attn.in_proj_qkv.weight")
                else:
                    req = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]
                    g1_cons = [sufs[k][0] for k in req if k in sufs]
                    for k in req:
                        if k not in sufs:
                            missing.append(f"layer.{li}.{k}")

                if g1_cons:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="G1",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["input_layernorm.weight"][0],
                            consumer_tensors=tuple(g1_cons),
                            norm_offset=norm_offset,
                        )
                    )
                    gauge_counts["G1"] += 1

        # --- FA_Dv ---
        if "FA_Dv" in gauges and is_fa:
            if "self_attn.v_proj.weight" not in sufs:
                missing.append(f"layer.{li}.self_attn.v_proj.weight")
            elif "self_attn.o_proj.weight" not in sufs:
                missing.append(f"layer.{li}.self_attn.o_proj.weight")
            else:
                q_norm_s = (
                    sufs["self_attn.q_norm.weight"][1] if "self_attn.q_norm.weight" in sufs else None
                )
                geom = _infer_fa_head_geometry(
                    v_shape=sufs["self_attn.v_proj.weight"][1],
                    o_shape=sufs["self_attn.o_proj.weight"][1],
                    q_norm_shape=q_norm_s,
                    n_head_meta=int(n_head_meta) if n_head_meta is not None else None,
                    n_head_kv_meta=int(n_head_kv_meta) if n_head_kv_meta is not None else None,
                    head_dim_meta=int(head_dim_meta) if head_dim_meta is not None else None,
                )
                if geom is not None:
                    hd, nh, nh_kv = geom
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="FA_Dv",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["self_attn.v_proj.weight"][0],
                            consumer_tensors=(sufs["self_attn.o_proj.weight"][0],),
                            head_dim=hd,
                            n_head=nh,
                            n_head_kv=nh_kv,
                        )
                    )
                    gauge_counts["FA_Dv"] += 1
                else:
                    warnings.append(f"layer.{li}: could not infer HF FA_Dv head geometry")

        # --- GDN_G1_out ---
        # CRITICAL (`llama.cpp/conversion/qwen.py:304`): `linear_attn.norm.weight` is ALWAYS
        # standard multiplicative (`norm_offset=0.0`), NEVER zero-centered `(1+w)`!
        if "GDN_G1_out" in gauges and is_gdn:
            if "linear_attn.norm.weight" not in sufs:
                missing.append(f"layer.{li}.linear_attn.norm.weight")
            elif "linear_attn.out_proj.weight" not in sufs:
                missing.append(f"layer.{li}.linear_attn.out_proj.weight")
            else:
                hv_dim = int(sufs["linear_attn.norm.weight"][1][0])
                v_total = int(sufs["linear_attn.out_proj.weight"][1][1])
                if hv_dim > 0 and v_total % hv_dim == 0:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="GDN_G1_out",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["linear_attn.norm.weight"][0],
                            consumer_tensors=(sufs["linear_attn.out_proj.weight"][0],),
                            norm_offset=0.0,
                            head_dim=hv_dim,
                            num_v_heads=v_total // hv_dim,
                        )
                    )
                    gauge_counts["GDN_G1_out"] += 1

        # --- G2 ---
        if "G2" in gauges:
            if "post_attention_layernorm.weight" not in sufs:
                missing.append(f"layer.{li}.post_attention_layernorm.weight")
            else:
                req = ["mlp.gate_proj.weight", "mlp.up_proj.weight"]
                g2_cons = [sufs[k][0] for k in req if k in sufs]
                for k in req:
                    if k not in sufs:
                        missing.append(f"layer.{li}.{k}")
                if g2_cons:
                    pairs.append(
                        GaugePairSpec(
                            layer_idx=li,
                            gauge_type="G2",
                            layer_kind=layer_kind,
                            primary_tensor=sufs["post_attention_layernorm.weight"][0],
                            consumer_tensors=tuple(g2_cons),
                            norm_offset=norm_offset,
                        )
                    )
                    gauge_counts["G2"] += 1

        # --- G2b ---
        if "G2b" in gauges:
            if "mlp.up_proj.weight" not in sufs:
                missing.append(f"layer.{li}.mlp.up_proj.weight")
            elif "mlp.down_proj.weight" not in sufs:
                missing.append(f"layer.{li}.mlp.down_proj.weight")
            else:
                pairs.append(
                    GaugePairSpec(
                        layer_idx=li,
                        gauge_type="G2b",
                        layer_kind=layer_kind,
                        primary_tensor=sufs["mlp.up_proj.weight"][0],
                        consumer_tensors=(sufs["mlp.down_proj.weight"][0],),
                    )
                )
                gauge_counts["G2b"] += 1

    return DiscoveryReport(
        checkpoint_path=str(ckpt.root),
        checkpoint_format="safetensors",
        architecture=arch,
        total_tensors=len(ckpt.tensors),
        num_trunk_layers=len(gdn_layers) + len(fa_layers),
        gdn_layers=gdn_layers,
        fa_layers=fa_layers,
        mtp_layers=[],
        hf_norm_mode=resolved_mode,
        enabled_gauges=list(gauges),
        gauge_pairs=pairs,
        gauge_counts=gauge_counts,
        missing_tensors=missing,
        warnings=warnings,
    )


def discover_checkpoint_gauges(
    path: Path | str,
    *,
    gauges: Sequence[str] | str | None = None,
    input_format: str = "auto",
    hf_norm_mode: str = "auto",
    include_mtp: bool = False,
    allow_g4_hadamard: bool = False,
    online_kronecker: bool = False,
    rotation_mode: str = "none",
) -> DiscoveryReport:
    """Fast header-only discovery of all safe diagonal gauge pairs in a GGUF or safetensors model."""
    resolved_gauges = validate_gauge_selection(
        gauges,
        allow_g4_hadamard=allow_g4_hadamard,
        online_kronecker=online_kronecker,
        rotation_mode=rotation_mode,
    )
    fmt = detect_checkpoint_format(path, input_format=input_format)
    if fmt == "gguf-q8":
        hdr = parse_gguf_header(path)
        return _discover_gguf_gauges(hdr, gauges=resolved_gauges, include_mtp=include_mtp)
    with ShardedSafetensorsCheckpoint(path) as ckpt:
        return _discover_safetensors_gauges(
            ckpt, gauges=resolved_gauges, hf_norm_mode=hf_norm_mode
        )


# ---------------------------------------------------------------------------
# Exact Forward-Pass Equivalence Oracles (FP32 & BF16, Synthetic + Provenance)
# ---------------------------------------------------------------------------


def _rms_norm_f32(x: np.ndarray, w: np.ndarray, *, eps: float = 1e-6, norm_offset: float = 0.0) -> np.ndarray:
    x64 = x.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    gamma = (w.astype(np.float64) + float(norm_offset))
    return ((x64 / rms) * gamma).astype(np.float32)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def _softmax_f32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = x.astype(np.float64)
    x64 = x64 - np.max(x64, axis=axis, keepdims=True)
    e = np.exp(x64)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _apply_rope_half_split_f32(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Half-split RoPE on `[..., head_dim]` (matching `ggml_rope_multi`)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return np.concatenate([y1, y2], axis=-1).astype(np.float32)


def forward_qwen38_gated_fa_block(
    x: np.ndarray,
    *,
    attn_norm: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    q_norm: np.ndarray,
    k_norm: np.ndarray,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    norm_offset: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact Qwen3.8 Gated Full-Attention forward pass matching `qwen35.cpp:254-333`.

    Includes: RMSNorm -> joint `[Q, gate]` split -> per-head QK-RMSNorm -> half-split RoPE ->
    contiguous GQA (`h_kv = h_q // n_rep`) causal attention -> elementwise `cur * sigmoid(gate)` -> `wo`.
    """
    t_len, _ = x.shape
    n_rep = n_head // n_head_kv
    cur = _rms_norm_f32(x, attn_norm, eps=eps, norm_offset=norm_offset)

    # Joint Q+gate projection: [T, n_head * 2 * head_dim] -> split per head into Q and gate.
    q_full = (cur @ wq.T).reshape(t_len, n_head, 2, head_dim)
    q = q_full[:, :, 0, :]  # [T, n_head, head_dim]
    gate = q_full[:, :, 1, :].reshape(t_len, n_head * head_dim)

    q = _rms_norm_f32(q, q_norm, eps=eps, norm_offset=norm_offset)
    k = (cur @ wk.T).reshape(t_len, n_head_kv, head_dim)
    k = _rms_norm_f32(k, k_norm, eps=eps, norm_offset=norm_offset)
    v = (cur @ wv.T).reshape(t_len, n_head_kv, head_dim)

    # Deterministic RoPE phases
    pos = np.arange(t_len, dtype=np.float32)[:, None, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    ang = pos * inv_freq[None, None, :]
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    q = _apply_rope_half_split_f32(q, cos, sin)
    k = _apply_rope_half_split_f32(k, cos, sin)

    # Contiguous GQA repeat matching `ops.cpp:8925` (`iv2 = iq2 / rv2`)
    k_rep = np.repeat(k, n_rep, axis=1)  # [T, n_head, head_dim]
    v_rep = np.repeat(v, n_rep, axis=1)  # [T, n_head, head_dim]

    scale = np.float32(1.0 / math.sqrt(float(head_dim)))
    # [n_head, T, T]
    scores = np.einsum("thd,shd->hts", q, k_rep) * scale
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
    probs = _softmax_f32(scores + causal_mask[None, :, :], axis=-1)
    attn_out = np.einsum("hts,shd->thd", probs, v_rep).reshape(t_len, n_head * head_dim)

    # Qwen3.8 Gated Attention: elementwise `cur * sigmoid(gate)` BEFORE `wo`!
    gated = attn_out * _sigmoid_f32(gate)
    return (gated @ wo.T).astype(np.float32)


def forward_qwen38_gdn_block(
    x: np.ndarray,
    *,
    attn_norm: np.ndarray,
    w_qkv: np.ndarray,
    w_z: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    conv1d_w: np.ndarray,
    dt_bias: np.ndarray,
    ssm_a: np.ndarray,
    ssm_norm: np.ndarray,
    ssm_out: np.ndarray,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_offset: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact Qwen3.8 GatedDeltaNet forward pass matching `qwen35.cpp:335-469`."""
    t_len, _ = x.shape
    cur = _rms_norm_f32(x, attn_norm, eps=eps, norm_offset=norm_offset)

    qkv_raw = cur @ w_qkv.T  # [T, conv_dim]
    z = (cur @ w_z.T).reshape(t_len, num_v_heads, head_v_dim)
    beta = _sigmoid_f32(cur @ w_b.T)  # [T, num_v_heads]
    alpha_pre = (cur @ w_a.T) + dt_bias[None, :]
    softplus = np.log1p(np.exp(np.clip(alpha_pre.astype(np.float64), -40.0, 40.0))).astype(np.float32)
    decay = np.exp(np.clip(softplus * ssm_a[None, :], -40.0, 5.0)).astype(np.float32)

    # Causal depthwise conv1d + SiLU (`conv1d_w`: [conv_dim, k_size])
    k_size = conv1d_w.shape[1]
    padded = np.pad(qkv_raw, ((k_size - 1, 0), (0, 0)), mode="constant")
    conv_out = np.zeros_like(qkv_raw)
    for k_i in range(k_size):
        conv_out += padded[k_i : k_i + t_len, :] * conv1d_w[:, k_i][None, :]
    conv_out = _silu_f32(conv_out)

    qk_dim = num_k_heads * head_k_dim
    q_c = conv_out[:, :qk_dim].reshape(t_len, num_k_heads, head_k_dim)
    k_c = conv_out[:, qk_dim : 2 * qk_dim].reshape(t_len, num_k_heads, head_k_dim)
    v_c = conv_out[:, 2 * qk_dim :].reshape(t_len, num_v_heads, head_v_dim)

    # L2 normalize q, k (`qwen35.cpp:430-431`)
    q_c = q_c / np.sqrt(np.sum(q_c * q_c, axis=-1, keepdims=True) + eps)
    k_c = k_c / np.sqrt(np.sum(k_c * k_c, axis=-1, keepdims=True) + eps)

    # Repeat k/q to num_v_heads (`qwen35.cpp:439-443`)
    if num_v_heads != num_k_heads:
        rep = num_v_heads // num_k_heads
        q_c = np.tile(q_c, (1, rep, 1))
        k_c = np.tile(k_c, (1, rep, 1))

    # Gated Delta-Rule recurrence: S_t = decay_t * S_{t-1} + beta_t * k_t (v_t - (decay_t S_{t-1})^T k_t)^T
    state = np.zeros((num_v_heads, head_k_dim, head_v_dim), dtype=np.float32)
    core_out = np.zeros((t_len, num_v_heads, head_v_dim), dtype=np.float32)
    for t in range(t_len):
        state = state * decay[t, :, None, None]
        kv_mem = np.einsum("hkv,hk->hv", state, k_c[t])
        delta = (v_c[t] - kv_mem) * beta[t, :, None]
        state = state + np.einsum("hk,hv->hkv", k_c[t], delta)
        core_out[t] = np.einsum("hkv,hk->hv", state, q_c[t])

    # Gated RMSNorm (`qwen35.cpp:243-252`): `ssm_norm` is ALWAYS standard multiplicative (`offset=0.0`)!
    normed = _rms_norm_f32(core_out, ssm_norm, eps=eps, norm_offset=0.0)
    gated = (normed * _silu_f32(z)).reshape(t_len, num_v_heads * head_v_dim)
    return (gated @ ssm_out.T).astype(np.float32)


def forward_qwen38_swiglu_mlp(
    x: np.ndarray,
    *,
    post_norm: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    norm_offset: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact Qwen3.8 SwiGLU MLP forward pass matching `qwen35.cpp:187-192,471-484`."""
    cur = _rms_norm_f32(x, post_norm, eps=eps, norm_offset=norm_offset)
    hidden = _silu_f32(cur @ w_gate.T) * (cur @ w_up.T)
    return (hidden @ w_down.T).astype(np.float32)


def forward_q38fn_hc_mix_and_proj(
    x_streams: np.ndarray,
    *,
    hc_norm: np.ndarray,
    hc_down: np.ndarray,
    hc_up: np.ndarray,
    hc_inject: np.ndarray,
    consumers: Sequence[np.ndarray],
    eps: float = 1e-6,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Exact Q38FN 4-stream Hyper-Connections `build_hc_mix` matching `qwen4exp.cpp:245-284`."""
    t_len, hc, d = x_streams.shape
    x64 = x_streams.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    xn = (x64 / rms).astype(np.float32).reshape(t_len, hc * d) * hc_norm[None, :]
    lo = _silu_f32((xn @ hc_down.T) * np.float32(1.0 / float(hc)))
    gate = _sigmoid_f32(lo @ hc_up.T)
    gated = (xn * gate).reshape(t_len, hc, d)
    mixed = np.mean(gated, axis=1)  # [T, d]
    inject = (xn @ hc_inject.T).astype(np.float32)
    outs = [(mixed @ w.T).astype(np.float32) for w in consumers]
    return outs, inject


# ---------------------------------------------------------------------------
# Gauge Pair Application Engine (Per-Layer FP32 Transform + Monotone Guard)
# ---------------------------------------------------------------------------


@dataclass
class GaugeExecutionRecord:
    layer_idx: int
    gauge_type: str
    layer_kind: str
    primary_tensor: str
    consumer_tensors: list[str]
    accepted: bool
    reason: str
    mse_before: float
    mse_after: float
    rel_mse_delta: float
    mean_lct_beta: float
    scale_min: float
    scale_max: float
    blocks_accepted: int
    blocks_total: int
    equiv_max_abs_err_fp32: float | None = None
    equiv_max_abs_err_bf16: float | None = None


@dataclass
class GaugeConfig:
    gauges: tuple[str, ...] = SAFE_GAUGES
    target_quant: str = "Q4_K"
    group_size: int = DEFAULT_GROUP_SIZE
    max_scale: float = DEFAULT_MAX_SCALE
    scale_mode: str = "continuous"
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    gamma_act: float = 0.25
    lct_enabled: bool = True
    lct_grid: tuple[float, ...] = DEFAULT_LCT_GRID
    apply_lct_weight_clip: bool = False
    min_rel_gain: float = 0.0
    probe_rows: int = DEFAULT_PROBE_ROWS
    hf_norm_mode: str = "auto"
    include_mtp: bool = False
    verify_equivalence: bool = True
    output_dtype: str = "preserve"
    layers: set[int] | None = None
    workers: int = DEFAULT_WORKERS
    quiet: bool = True


def _apply_col_scale_nd(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    bcast = (1,) * (w.ndim - 1) + (s.shape[0],)
    return (w * s.reshape(bcast)).astype(np.float32)


def _spot_check_norm_consumer_equiv(
    norm_before: np.ndarray,
    norm_after: np.ndarray,
    w_before: np.ndarray,
    w_after: np.ndarray,
    *,
    norm_offset: float,
    seed: int,
) -> tuple[float, float]:
    """Compute FP32 and BF16-activation max_abs_err for a norm <-> linear gauge pair."""
    rng = np.random.default_rng(seed)
    d = norm_before.shape[0]
    w_b = w_before.reshape(-1, d)
    w_a = w_after.reshape(-1, d)
    rows = min(64, w_b.shape[0])
    x_fp32 = rng.standard_normal((4, d), dtype=np.float32)
    y0_f32 = _rms_norm_f32(x_fp32, norm_before, norm_offset=norm_offset) @ w_b[:rows].T
    y1_f32 = _rms_norm_f32(x_fp32, norm_after, norm_offset=norm_offset) @ w_a[:rows].T
    err_f32 = float(np.max(np.abs(y0_f32 - y1_f32)))

    x_bf16 = bf16_to_f32(f32_to_bf16(x_fp32))
    y0_act_bf = _rms_norm_f32(x_bf16, norm_before, norm_offset=norm_offset) @ w_b[:rows].T
    y1_act_bf = _rms_norm_f32(x_bf16, norm_after, norm_offset=norm_offset) @ w_a[:rows].T
    err_bf = float(np.max(np.abs(y0_act_bf - y1_act_bf)))
    return err_f32, err_bf


def _process_single_gauge_pair(
    spec: GaugePairSpec,
    layer_buf: dict[str, np.ndarray],
    dtypes: dict[str, str],
    imatrix: dict[str, np.ndarray],
    cfg: GaugeConfig,
) -> tuple[GaugeExecutionRecord, np.ndarray | None]:
    """Optimize, guard, and apply one `GaugePairSpec` in-place on FP32 `layer_buf`."""
    lct_grid: Sequence[float] = cfg.lct_grid if cfg.lct_enabled else (1.0,)
    tq = validate_target_quant(cfg.target_quant)

    # ---- CASE 1: G1 / G2 (standard or Q38FN stream-tied HC) ----
    if spec.gauge_type in ("G1", "G2"):
        norm_w = layer_buf[spec.primary_tensor]
        norm_dt = dtypes.get(spec.primary_tensor, "F32")
        cons_arrs = [layer_buf[n] for n in spec.consumer_tensors]
        d_model = int(cons_arrs[0].shape[-1])
        act_e = _lookup_imatrix_energy(imatrix, spec.consumer_tensors, d_model)

        cand_s, n_blk_acc, n_blk_tot = _optimize_col_gauge_blocks(
            cons_arrs,
            target_quant=tq,
            group_size=cfg.group_size,
            alpha_grid=cfg.alpha_grid,
            gamma_act=cfg.gamma_act,
            act_energy=act_e,
            lct_grid=lct_grid,
            max_scale=cfg.max_scale,
            scale_mode=cfg.scale_mode,
            probe_rows=cfg.probe_rows,
            workers=cfg.workers,
        )

        if spec.hc_mult is not None and spec.hc_extra_consumers:
            # Q38FN stream-tied HC: replicate `cand_s` [d] across `hc` streams -> [hc*d]
            hc = int(spec.hc_mult)
            cand_s_rep = np.tile(cand_s, hc)
            # Round-compensate on the first stream and ensure tie consistency (F32 is exact;
            # for BF16 snap `cand_s` cleanly across streams by taking F32 exact scaling).
            norm_new, s_rep_ex = compute_round_compensated_norm_scale(
                norm_w,
                cand_s_rep,
                norm_dtype=norm_dt,
                norm_offset=spec.norm_offset,
                max_scale=cfg.max_scale,
            )
            # Verify stream-tying: if BF16 rounding broke exact tying across streams, fall back to
            # power-of-two exact tying so `s_rep_ex` is identical on every stream!
            s_streams = s_rep_ex.reshape(hc, d_model)
            if float(np.max(np.abs(s_streams - s_streams[0:1, :]))) > 1e-6:
                lo_e = int(math.ceil(-math.log2(cfg.max_scale) - 1e-12))
                hi_e = int(math.floor(math.log2(cfg.max_scale) + 1e-12))
                s_p2 = np.power(2.0, np.clip(np.rint(np.log2(np.maximum(cand_s, 1e-12))), lo_e, hi_e)).astype(
                    np.float32
                )
                norm_new, s_rep_ex = compute_round_compensated_norm_scale(
                    norm_w,
                    np.tile(s_p2, hc),
                    norm_dtype=norm_dt,
                    norm_offset=spec.norm_offset,
                    max_scale=cfg.max_scale,
                )
            s_ex = s_rep_ex.reshape(hc, d_model)[0].copy()
            guard = apply_monotone_mse_guard(
                cons_arrs,
                s_ex,
                col_weights=act_e,
                target_quant=tq,
                lct_grid=lct_grid,
                min_rel_gain=cfg.min_rel_gain,
                workers=cfg.workers,
            )
            if guard.accepted:
                layer_buf[spec.primary_tensor] = norm_new
                for hc_name in spec.hc_extra_consumers:
                    layer_buf[hc_name] = _apply_col_scale_nd(layer_buf[hc_name], s_rep_ex)
                for cname in spec.consumer_tensors:
                    layer_buf[cname] = _apply_col_scale_nd(layer_buf[cname], s_ex)
            rec = GaugeExecutionRecord(
                layer_idx=spec.layer_idx,
                gauge_type=spec.gauge_type,
                layer_kind=spec.layer_kind,
                primary_tensor=spec.primary_tensor,
                consumer_tensors=list(spec.consumer_tensors) + list(spec.hc_extra_consumers),
                accepted=guard.accepted,
                reason=guard.reason,
                mse_before=guard.mse_before,
                mse_after=guard.mse_after,
                rel_mse_delta=guard.rel_delta,
                mean_lct_beta=guard.mean_lct_beta,
                scale_min=float(np.min(guard.scale)),
                scale_max=float(np.max(guard.scale)),
                blocks_accepted=n_blk_acc if guard.accepted else 0,
                blocks_total=n_blk_tot,
            )
            return rec, (s_ex if guard.accepted else None)

        norm_new, s_ex = compute_round_compensated_norm_scale(
            norm_w,
            cand_s,
            norm_dtype=norm_dt,
            norm_offset=spec.norm_offset,
            max_scale=cfg.max_scale,
        )
        guard = apply_monotone_mse_guard(
            cons_arrs,
            s_ex,
            col_weights=act_e,
            target_quant=tq,
            lct_grid=lct_grid,
            min_rel_gain=cfg.min_rel_gain,
            workers=cfg.workers,
        )
        err_f32: float | None = None
        err_bf: float | None = None
        if guard.accepted:
            w0_first = layer_buf[spec.consumer_tensors[0]]
            w1_first = _apply_col_scale_nd(w0_first, s_ex)
            if cfg.verify_equivalence:
                err_f32, err_bf = _spot_check_norm_consumer_equiv(
                    norm_w,
                    norm_new,
                    w0_first,
                    w1_first,
                    norm_offset=spec.norm_offset,
                    seed=1000 + spec.layer_idx * 17 + (0 if spec.gauge_type == "G1" else 1),
                )
                if err_f32 >= 1e-5:
                    guard = MonotoneGuardResult(
                        accepted=False,
                        scale=np.ones_like(s_ex),
                        mse_before=guard.mse_before,
                        mse_after=guard.mse_before,
                        rel_delta=0.0,
                        mean_lct_beta=guard.mean_lct_beta,
                        reason=f"equivalence_guard_reverted(err={err_f32:.2e})",
                    )
            if guard.accepted:
                layer_buf[spec.primary_tensor] = norm_new
                layer_buf[spec.consumer_tensors[0]] = w1_first
                for cname in spec.consumer_tensors[1:]:
                    layer_buf[cname] = _apply_col_scale_nd(layer_buf[cname], s_ex)

        rec = GaugeExecutionRecord(
            layer_idx=spec.layer_idx,
            gauge_type=spec.gauge_type,
            layer_kind=spec.layer_kind,
            primary_tensor=spec.primary_tensor,
            consumer_tensors=list(spec.consumer_tensors),
            accepted=guard.accepted,
            reason=guard.reason,
            mse_before=guard.mse_before,
            mse_after=guard.mse_after,
            rel_mse_delta=guard.rel_delta,
            mean_lct_beta=guard.mean_lct_beta,
            scale_min=float(np.min(guard.scale)),
            scale_max=float(np.max(guard.scale)),
            blocks_accepted=n_blk_acc if guard.accepted else 0,
            blocks_total=n_blk_tot,
            equiv_max_abs_err_fp32=err_f32,
            equiv_max_abs_err_bf16=err_bf,
        )
        return rec, (s_ex if guard.accepted else None)

    # ---- CASE 2: G2b (SwiGLU up_proj rows * s <-> down_proj cols / s) ----
    if spec.gauge_type == "G2b":
        up_name = spec.primary_tensor
        down_name = spec.consumer_tensors[0]
        w_up = layer_buf[up_name]
        w_down = layer_buf[down_name]
        n_ff = int(w_down.shape[1])
        act_down = _lookup_imatrix_energy(imatrix, (down_name,), n_ff)
        act_up = _lookup_imatrix_energy(imatrix, (up_name,), int(w_up.shape[1]))

        # Optimize column-scaling `c` on `w_down` (`W_down' = W_down * c`, `W_up' = W_up / c`).
        # In canonical G2b notation (`W_up' = s * W_up`, `W_down' = W_down / s`), `s = 1 / c`.
        cand_col_down, n_blk_acc, n_blk_tot = _optimize_col_gauge_blocks(
            [w_down],
            target_quant=tq,
            group_size=cfg.group_size,
            alpha_grid=cfg.alpha_grid,
            gamma_act=cfg.gamma_act,
            act_energy=act_down,
            lct_grid=lct_grid,
            max_scale=cfg.max_scale,
            scale_mode=cfg.scale_mode,
            probe_rows=cfg.probe_rows,
            workers=cfg.workers,
        )
        s_up = (np.float32(1.0) / cand_col_down).astype(np.float32)

        # Joint strict monotone guard evaluating BOTH `w_down` (cols / s_up) AND `w_up` (rows * s_up)!
        guard = apply_monotone_mse_guard(
            [w_down],
            s_up,
            col_weights=act_down,
            col_scale_transform=lambda s: (np.float32(1.0) / s).astype(np.float32),
            paired_row_weights=[w_up],
            paired_row_scale=s_up,
            paired_row_col_weights=[act_up],
            target_quant=tq,
            lct_grid=lct_grid,
            min_rel_gain=cfg.min_rel_gain,
            workers=cfg.workers,
        )
        err_f32 = None
        err_bf = None
        if guard.accepted:
            w_up_new = (w_up * s_up[:, None]).astype(np.float32)
            w_down_new = (w_down / s_up[None, :]).astype(np.float32)
            if cfg.verify_equivalence:
                rng = np.random.default_rng(2000 + spec.layer_idx * 17)
                d_in = int(w_up.shape[1])
                x_p = rng.standard_normal((4, d_in), dtype=np.float32)
                g_p = rng.standard_normal((4, n_ff), dtype=np.float32)
                rows = min(64, w_down.shape[0])
                y0 = (g_p * (x_p @ w_up.T)) @ w_down[:rows].T
                y1 = (g_p * (x_p @ w_up_new.T)) @ w_down_new[:rows].T
                err_f32 = float(np.max(np.abs(y0 - y1)))
                x_bf = bf16_to_f32(f32_to_bf16(x_p))
                g_bf = bf16_to_f32(f32_to_bf16(g_p))
                y0_b = (g_bf * (x_bf @ w_up.T)) @ w_down[:rows].T
                y1_b = (g_bf * (x_bf @ w_up_new.T)) @ w_down_new[:rows].T
                err_bf = float(np.max(np.abs(y0_b - y1_b)))
                if err_f32 >= 1e-5:
                    guard = MonotoneGuardResult(
                        accepted=False,
                        scale=np.ones_like(s_up),
                        mse_before=guard.mse_before,
                        mse_after=guard.mse_before,
                        rel_delta=0.0,
                        mean_lct_beta=guard.mean_lct_beta,
                        reason=f"equivalence_guard_reverted(err={err_f32:.2e})",
                    )
            if guard.accepted:
                layer_buf[up_name] = w_up_new
                layer_buf[down_name] = w_down_new

        rec = GaugeExecutionRecord(
            layer_idx=spec.layer_idx,
            gauge_type="G2b",
            layer_kind=spec.layer_kind,
            primary_tensor=up_name,
            consumer_tensors=[down_name],
            accepted=guard.accepted,
            reason=guard.reason,
            mse_before=guard.mse_before,
            mse_after=guard.mse_after,
            rel_mse_delta=guard.rel_delta,
            mean_lct_beta=guard.mean_lct_beta,
            scale_min=float(np.min(guard.scale)),
            scale_max=float(np.max(guard.scale)),
            blocks_accepted=n_blk_acc if guard.accepted else 0,
            blocks_total=n_blk_tot,
            equiv_max_abs_err_fp32=err_f32,
            equiv_max_abs_err_bf16=err_bf,
        )
        return rec, (s_up if guard.accepted else None)

    # ---- CASE 3: FA_Dv (v_proj rows / s_kv <-> o_proj cols * repeat(s_kv, n_rep)) ----
    if spec.gauge_type == "FA_Dv":
        v_name = spec.primary_tensor
        o_name = spec.consumer_tensors[0]
        w_v = layer_buf[v_name]
        w_o = layer_buf[o_name]
        assert spec.head_dim is not None and spec.n_head is not None and spec.n_head_kv is not None
        hd = int(spec.head_dim)
        nh = int(spec.n_head)
        nh_kv = int(spec.n_head_kv)
        n_rep = nh // nh_kv
        kv_dim = nh_kv * hd
        act_o = _lookup_imatrix_energy(imatrix, (o_name,), nh * hd)
        act_v = _lookup_imatrix_energy(imatrix, (v_name,), int(w_v.shape[1]))

        # Fold `w_o` across the `n_rep` GQA query heads per KV head -> virtual `[rows * n_rep, kv_dim]`
        # so within-group `g=32` column equilibration ties `s_kv` identically across each GQA group!
        w_o_grouped = np.ascontiguousarray(
            w_o.reshape(w_o.shape[0], nh_kv, n_rep, hd)
            .transpose(0, 2, 1, 3)
            .reshape(w_o.shape[0] * n_rep, kv_dim),
            dtype=np.float32,
        )
        act_o_kv = (
            act_o.reshape(nh_kv, n_rep, hd).mean(axis=1).reshape(kv_dim).astype(np.float32)
            if act_o is not None
            else None
        )

        cand_s_kv, n_blk_acc, n_blk_tot = _optimize_col_gauge_blocks(
            [w_o_grouped],
            target_quant=tq,
            group_size=cfg.group_size,
            alpha_grid=cfg.alpha_grid,
            gamma_act=cfg.gamma_act,
            act_energy=act_o_kv,
            lct_grid=lct_grid,
            max_scale=cfg.max_scale,
            scale_mode=cfg.scale_mode,
            probe_rows=cfg.probe_rows,
            workers=cfg.workers,
        )

        def _expand_gqa_s(s_kv_flat: np.ndarray) -> np.ndarray:
            return np.repeat(s_kv_flat.reshape(nh_kv, hd), n_rep, axis=0).reshape(nh * hd).astype(np.float32)

        inv_s_kv = (np.float32(1.0) / cand_s_kv).astype(np.float32)
        guard = apply_monotone_mse_guard(
            [w_o],
            cand_s_kv,
            col_weights=act_o,
            col_scale_transform=_expand_gqa_s,
            paired_row_weights=[w_v],
            paired_row_scale=inv_s_kv,
            paired_row_col_weights=[act_v],
            target_quant=tq,
            lct_grid=lct_grid,
            min_rel_gain=cfg.min_rel_gain,
            workers=cfg.workers,
        )
        err_f32 = None
        err_bf = None
        if guard.accepted:
            s_o = _expand_gqa_s(cand_s_kv)
            w_v_new = (w_v / cand_s_kv[:, None]).astype(np.float32)
            w_o_new = (w_o * s_o[None, :]).astype(np.float32)
            if cfg.verify_equivalence:
                rng = np.random.default_rng(3000 + spec.layer_idx * 17)
                x_p = rng.standard_normal((3, int(w_v.shape[1])), dtype=np.float32)
                gate_p = _sigmoid_f32(rng.standard_normal((3, nh * hd), dtype=np.float32))
                rows = min(64, w_o.shape[0])
                v0 = np.repeat((x_p @ w_v.T).reshape(3, nh_kv, hd), n_rep, axis=1).reshape(3, nh * hd)
                v1 = np.repeat((x_p @ w_v_new.T).reshape(3, nh_kv, hd), n_rep, axis=1).reshape(3, nh * hd)
                y0 = (v0 * gate_p) @ w_o[:rows].T
                y1 = (v1 * gate_p) @ w_o_new[:rows].T
                err_f32 = float(np.max(np.abs(y0 - y1)))
                x_bf = bf16_to_f32(f32_to_bf16(x_p))
                g_bf = bf16_to_f32(f32_to_bf16(gate_p))
                v0_b = np.repeat((x_bf @ w_v.T).reshape(3, nh_kv, hd), n_rep, axis=1).reshape(3, nh * hd)
                v1_b = np.repeat((x_bf @ w_v_new.T).reshape(3, nh_kv, hd), n_rep, axis=1).reshape(3, nh * hd)
                err_bf = float(np.max(np.abs((v0_b * g_bf) @ w_o[:rows].T - (v1_b * g_bf) @ w_o_new[:rows].T)))
                if err_f32 >= 1e-5:
                    guard = MonotoneGuardResult(
                        accepted=False,
                        scale=np.ones_like(cand_s_kv),
                        mse_before=guard.mse_before,
                        mse_after=guard.mse_before,
                        rel_delta=0.0,
                        mean_lct_beta=guard.mean_lct_beta,
                        reason=f"equivalence_guard_reverted(err={err_f32:.2e})",
                    )
            if guard.accepted:
                layer_buf[v_name] = w_v_new
                layer_buf[o_name] = w_o_new

        rec = GaugeExecutionRecord(
            layer_idx=spec.layer_idx,
            gauge_type="FA_Dv",
            layer_kind=spec.layer_kind,
            primary_tensor=v_name,
            consumer_tensors=[o_name],
            accepted=guard.accepted,
            reason=guard.reason,
            mse_before=guard.mse_before,
            mse_after=guard.mse_after,
            rel_mse_delta=guard.rel_delta,
            mean_lct_beta=guard.mean_lct_beta,
            scale_min=float(np.min(guard.scale)),
            scale_max=float(np.max(guard.scale)),
            blocks_accepted=n_blk_acc if guard.accepted else 0,
            blocks_total=n_blk_tot,
            equiv_max_abs_err_fp32=err_f32,
            equiv_max_abs_err_bf16=err_bf,
        )
        return rec, (cand_s_kv if guard.accepted else None)

    # ---- CASE 4: GDN_G1_out (ssm_norm [head_v_dim] <-> ssm_out [d, num_v_heads * head_v_dim]) ----
    if spec.gauge_type == "GDN_G1_out":
        norm_name = spec.primary_tensor
        out_name = spec.consumer_tensors[0]
        ssm_norm = layer_buf[norm_name]
        ssm_out = layer_buf[out_name]
        norm_dt = dtypes.get(norm_name, "F32")
        assert spec.head_dim is not None and spec.num_v_heads is not None
        hv_dim = int(spec.head_dim)
        n_vh = int(spec.num_v_heads)
        act_out = _lookup_imatrix_energy(imatrix, (out_name,), n_vh * hv_dim)

        # Fold `ssm_out` across all `n_vh` value heads -> virtual `[rows * n_vh, hv_dim]`
        # so within-group `g=32` equilibration ties `s_hv` identically across every value head!
        out_folded = np.ascontiguousarray(
            ssm_out.reshape(ssm_out.shape[0], n_vh, hv_dim)
            .reshape(ssm_out.shape[0] * n_vh, hv_dim),
            dtype=np.float32,
        )
        act_hv = (
            act_out.reshape(n_vh, hv_dim).mean(axis=0).astype(np.float32)
            if act_out is not None
            else None
        )

        cand_s_hv, n_blk_acc, n_blk_tot = _optimize_col_gauge_blocks(
            [out_folded],
            target_quant=tq,
            group_size=cfg.group_size,
            alpha_grid=cfg.alpha_grid,
            gamma_act=cfg.gamma_act,
            act_energy=act_hv,
            lct_grid=lct_grid,
            max_scale=cfg.max_scale,
            scale_mode=cfg.scale_mode,
            probe_rows=cfg.probe_rows,
            workers=cfg.workers,
        )
        # `ssm_norm` is ALWAYS standard multiplicative (`norm_offset=0.0`) in BOTH GGUF and HF!
        norm_new, s_ex_hv = compute_round_compensated_norm_scale(
            ssm_norm,
            cand_s_hv,
            norm_dtype=norm_dt,
            norm_offset=0.0,
            max_scale=cfg.max_scale,
        )

        def _tile_v_heads(s_hv: np.ndarray) -> np.ndarray:
            return np.tile(s_hv, n_vh).astype(np.float32)

        # Final pair-level strict monotone guard runs on FULL un-folded `ssm_out` (exact 256-elem QK_K)!
        guard = apply_monotone_mse_guard(
            [ssm_out],
            s_ex_hv,
            col_weights=act_out,
            col_scale_transform=_tile_v_heads,
            target_quant=tq,
            lct_grid=lct_grid,
            min_rel_gain=cfg.min_rel_gain,
            workers=cfg.workers,
        )
        err_f32 = None
        err_bf = None
        if guard.accepted:
            s_tiled = _tile_v_heads(s_ex_hv)
            ssm_out_new = (ssm_out * s_tiled[None, :]).astype(np.float32)
            if cfg.verify_equivalence:
                rng = np.random.default_rng(4000 + spec.layer_idx * 17)
                core_p = rng.standard_normal((3, n_vh, hv_dim), dtype=np.float32)
                z_p = _silu_f32(rng.standard_normal((3, n_vh, hv_dim), dtype=np.float32))
                rows = min(64, ssm_out.shape[0])
                h0 = (_rms_norm_f32(core_p, ssm_norm, norm_offset=0.0) * z_p).reshape(3, n_vh * hv_dim)
                h1 = (_rms_norm_f32(core_p, norm_new, norm_offset=0.0) * z_p).reshape(3, n_vh * hv_dim)
                err_f32 = float(np.max(np.abs(h0 @ ssm_out[:rows].T - h1 @ ssm_out_new[:rows].T)))
                core_b = bf16_to_f32(f32_to_bf16(core_p))
                z_b = bf16_to_f32(f32_to_bf16(z_p))
                h0_b = (_rms_norm_f32(core_b, ssm_norm, norm_offset=0.0) * z_b).reshape(3, n_vh * hv_dim)
                h1_b = (_rms_norm_f32(core_b, norm_new, norm_offset=0.0) * z_b).reshape(3, n_vh * hv_dim)
                err_bf = float(np.max(np.abs(h0_b @ ssm_out[:rows].T - h1_b @ ssm_out_new[:rows].T)))
                if err_f32 >= 1e-5:
                    guard = MonotoneGuardResult(
                        accepted=False,
                        scale=np.ones_like(s_ex_hv),
                        mse_before=guard.mse_before,
                        mse_after=guard.mse_before,
                        rel_delta=0.0,
                        mean_lct_beta=guard.mean_lct_beta,
                        reason=f"equivalence_guard_reverted(err={err_f32:.2e})",
                    )
            if guard.accepted:
                layer_buf[norm_name] = norm_new
                layer_buf[out_name] = ssm_out_new

        rec = GaugeExecutionRecord(
            layer_idx=spec.layer_idx,
            gauge_type="GDN_G1_out",
            layer_kind=spec.layer_kind,
            primary_tensor=norm_name,
            consumer_tensors=[out_name],
            accepted=guard.accepted,
            reason=guard.reason,
            mse_before=guard.mse_before,
            mse_after=guard.mse_after,
            rel_mse_delta=guard.rel_delta,
            mean_lct_beta=guard.mean_lct_beta,
            scale_min=float(np.min(guard.scale)),
            scale_max=float(np.max(guard.scale)),
            blocks_accepted=n_blk_acc if guard.accepted else 0,
            blocks_total=n_blk_tot,
            equiv_max_abs_err_fp32=err_f32,
            equiv_max_abs_err_bf16=err_bf,
        )
        return rec, (s_ex_hv if guard.accepted else None)

    raise ValueError(f"Unhandled gauge_type={spec.gauge_type!r}")


# Canonical execution order within a layer so G1 runs before FA_Dv (both touch `v_proj`)
# and G2 runs before G2b (both touch `up_proj`), preventing double quantization!
_GAUGE_ORDER: dict[str, int] = {
    "G1": 0,
    "FA_Dv": 1,
    "GDN_G1_out": 2,
    "G2": 3,
    "G2b": 4,
}


# ---------------------------------------------------------------------------
# Full Streaming Checkpoint Transform (GGUF & Safetensors)
# ---------------------------------------------------------------------------


def _resolve_output_dtype(orig_dtype: str, requested_output_dtype: str, *, is_norm_or_1d: bool) -> str:
    req = str(requested_output_dtype or "preserve").strip()
    if req.lower() == "preserve" or is_norm_or_1d:
        return orig_dtype
    upper = req.upper()
    if upper not in GGUF_MERGEABLE_DTYPES:
        raise ValueError(
            f"Unsupported output_dtype={requested_output_dtype!r}; expected 'preserve' or one of {sorted(GGUF_MERGEABLE_DTYPES)}"
        )
    return upper


def apply_offline_gauge_equilibration(
    input_path: Path | str,
    output_path: Path | str | None,
    *,
    config: GaugeConfig | None = None,
    imatrix_path: Path | str | None = None,
    report_path: Path | str | None = None,
    scales_path: Path | str | None = None,
    dry_run: bool = False,
    input_format: str = "auto",
    allow_g4_hadamard: bool = False,
    online_kronecker: bool = False,
    rotation_mode: str = "none",
) -> dict[str, Any]:
    """Run offline zero-FLOP diagonal gauge equilibration on GGUF or BF16 safetensors (CPU streaming)."""
    t_start = time.perf_counter()
    cfg = config or GaugeConfig()
    validated_gauges = validate_gauge_selection(
        cfg.gauges,
        allow_g4_hadamard=allow_g4_hadamard,
        online_kronecker=online_kronecker,
        rotation_mode=rotation_mode,
    )
    tq = validate_target_quant(cfg.target_quant)
    cfg = dataclasses.replace(cfg, gauges=validated_gauges, target_quant=tq)

    discovery = discover_checkpoint_gauges(
        input_path,
        gauges=validated_gauges,
        input_format=input_format,
        hf_norm_mode=cfg.hf_norm_mode,
        include_mtp=cfg.include_mtp,
    )

    if dry_run:
        report: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "mode": "dry_run",
            "input_path": str(input_path),
            "output_path": str(output_path) if output_path is not None else None,
            "config": {
                "gauges": list(cfg.gauges),
                "target_quant": cfg.target_quant,
                "group_size": cfg.group_size,
                "max_scale": cfg.max_scale,
                "scale_mode": cfg.scale_mode,
                "lct_enabled": cfg.lct_enabled,
                "lct_grid": list(cfg.lct_grid),
                "apply_lct_weight_clip": cfg.apply_lct_weight_clip,
                "monotone_mse_guard": True,
                "include_mtp": cfg.include_mtp,
            },
            "discovery": discovery.to_summary_dict(),
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }
        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    if output_path is None:
        raise ValueError("output_path is required unless dry_run=True")

    imatrix = load_imatrix(imatrix_path)

    # Group discovered gauge specs by layer index, filtered by optional `--layers`.
    specs_by_layer: dict[int, list[GaugePairSpec]] = {}
    tensor_to_layer: dict[str, int] = {}
    layer_tensor_sets: dict[int, set[str]] = {}
    for spec in discovery.gauge_pairs:
        if cfg.layers is not None and spec.layer_idx not in cfg.layers:
            continue
        specs_by_layer.setdefault(spec.layer_idx, []).append(spec)
        tset = layer_tensor_sets.setdefault(spec.layer_idx, set())
        for tname in spec.all_tensors():
            tset.add(tname)
            tensor_to_layer[tname] = spec.layer_idx

    for li in specs_by_layer:
        specs_by_layer[li].sort(key=lambda s: _GAUGE_ORDER.get(s.gauge_type, 99))

    records: list[GaugeExecutionRecord] = []
    saved_scales: dict[str, np.ndarray] = {}
    lct_clip_stats: dict[str, Any] = {}
    write_summary: dict[str, Any] = {}

    if discovery.checkpoint_format == "gguf":
        with GGUFCheckpoint(input_path) as ckpt:
            hdr = ckpt.header
            # Plan output tensor specs (preserving order; optionally overriding modified 2D dtypes).
            planned_specs: list[tuple[str, tuple[int, ...], str]] = []
            for tname in hdr.tensor_order:
                entry = hdr.tensors[tname]
                if tname in tensor_to_layer and len(entry.shape) >= 2:
                    out_dt = _resolve_output_dtype(entry.dtype, cfg.output_dtype, is_norm_or_1d=False)
                else:
                    out_dt = entry.dtype
                planned_specs.append((tname, entry.shape, out_dt))

            extra_kv = {
                "epyc.siliqwen_gauge.schema": SCHEMA_VERSION,
                "epyc.siliqwen_gauge.target_quant": cfg.target_quant,
                "epyc.siliqwen_gauge.gauges": ",".join(cfg.gauges),
                "epyc.siliqwen_gauge.group_size": int(cfg.group_size),
                "epyc.siliqwen_gauge.scale_mode": cfg.scale_mode,
                "epyc.siliqwen_gauge.lct_enabled": bool(cfg.lct_enabled),
                "epyc.siliqwen_gauge.monotone_guard": True,
            }
            writer = GGUFWriter.from_base_gguf(
                output_path,
                input_path,
                tensor_specs=planned_specs,
                extra_kv=extra_kv,
            )

            # Track remaining emissions per layer so each layer's FP32 buffer is freed immediately
            # once all its tensors have been written -> O(1)-layer peak RSS!
            remaining_per_layer: dict[int, int] = {li: len(ts) for li, ts in layer_tensor_sets.items()}
            active_layer_bufs: dict[int, dict[str, np.ndarray]] = {}
            active_layer_modified: dict[int, set[str]] = {}
            layers_done = 0
            total_target_layers = len(specs_by_layer)

            try:
                for tname, _, out_dt in planned_specs:
                    li = tensor_to_layer.get(tname)
                    if li is None:
                        raw, _, _ = ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)
                        continue

                    if li not in active_layer_bufs:
                        t_layer = time.perf_counter()
                        buf: dict[str, np.ndarray] = {}
                        dt_map: dict[str, str] = {}
                        for lt in sorted(layer_tensor_sets[li]):
                            buf[lt] = ckpt.read_f32(lt)
                            dt_map[lt] = ckpt.entry(lt).dtype
                        mod_set: set[str] = set()
                        layer_recs: list[GaugeExecutionRecord] = []
                        for spec in specs_by_layer[li]:
                            rec, sc_arr = _process_single_gauge_pair(spec, buf, dt_map, imatrix, cfg)
                            records.append(rec)
                            layer_recs.append(rec)
                            if rec.accepted and sc_arr is not None:
                                mod_set.update(spec.all_tensors())
                                saved_scales[f"layer.{li}.{spec.gauge_type}"] = sc_arr
                                if (
                                    spec.gauge_type == "FA_Dv"
                                    and spec.n_head is not None
                                    and spec.n_head_kv is not None
                                    and spec.head_dim is not None
                                ):
                                    saved_scales[f"meta.layer.{li}.fa_heads"] = np.array(
                                        [spec.n_head, spec.n_head_kv, spec.head_dim],
                                        dtype=np.int64,
                                    )
                        if cfg.apply_lct_weight_clip:
                            for lt in sorted(layer_tensor_sets[li]):
                                if buf[lt].ndim >= 2 and (buf[lt].shape[-1] % cfg.group_size == 0):
                                    cw = _lookup_imatrix_energy(imatrix, (lt,), int(buf[lt].shape[-1]))
                                    clipped, cstat = apply_lct_weight_clip_monotone(
                                        buf[lt],
                                        target_quant=tq,
                                        lct_grid=cfg.lct_grid,
                                        col_weights=cw,
                                        group_size=cfg.group_size,
                                    )
                                    if cstat["applied_blocks"] > 0:
                                        buf[lt] = clipped
                                        mod_set.add(lt)
                                        lct_clip_stats[lt] = cstat
                        active_layer_bufs[li] = buf
                        active_layer_modified[li] = mod_set
                        layers_done += 1
                        if not cfg.quiet:
                            dt_l = time.perf_counter() - t_layer
                            n_acc_l = sum(1 for r in layer_recs if r.accepted)
                            summary_l = " ".join(
                                f"{r.gauge_type}:{r.rel_mse_delta * 100:+.2f}%"
                                if r.accepted
                                else f"{r.gauge_type}:REV"
                                for r in layer_recs
                            )
                            print(
                                f"[siliqwen_gauge] layer {li:02d} ({layers_done}/{total_target_layers}) "
                                f"acc={n_acc_l}/{len(layer_recs)} {dt_l:.1f}s | {summary_l}",
                                file=sys.stderr,
                                flush=True,
                            )

                    orig_entry = ckpt.entry(tname)
                    if tname in active_layer_modified[li] or out_dt != orig_entry.dtype:
                        writer.write_tensor_f32(tname, active_layer_bufs[li][tname], dtype=out_dt)
                    else:
                        raw, _, _ = ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)

                    remaining_per_layer[li] -= 1
                    if remaining_per_layer[li] <= 0:
                        del active_layer_bufs[li]
                        del active_layer_modified[li]

                write_summary = writer.finalize()
            except Exception:
                writer.abort()
                raise
    else:
        # Safetensors streaming path (preserves original dtypes and copies stock tagalong files)
        out_dir = Path(output_path)
        writer_st = ShardedSafetensorsWriter(
            out_dir,
            metadata={
                "siliqwen_gauge_schema": SCHEMA_VERSION,
                "siliqwen_target_quant": cfg.target_quant,
                "siliqwen_gauges": ",".join(cfg.gauges),
            },
        )
        with ShardedSafetensorsCheckpoint(input_path) as ckpt:
            processed_layers: set[int] = set()
            emitted: set[str] = set()

            for li in sorted(specs_by_layer.keys()):
                buf = {lt: ckpt.read_f32(lt) for lt in sorted(layer_tensor_sets[li])}
                dt_map = {lt: ckpt.entry(lt).dtype for lt in sorted(layer_tensor_sets[li])}
                mod_set = set()
                for spec in specs_by_layer[li]:
                    rec, sc_arr = _process_single_gauge_pair(spec, buf, dt_map, imatrix, cfg)
                    records.append(rec)
                    if rec.accepted and sc_arr is not None:
                        mod_set.update(spec.all_tensors())
                        saved_scales[f"layer.{li}.{spec.gauge_type}"] = sc_arr
                        if (
                            spec.gauge_type == "FA_Dv"
                            and spec.n_head is not None
                            and spec.n_head_kv is not None
                            and spec.head_dim is not None
                        ):
                            saved_scales[f"meta.layer.{li}.fa_heads"] = np.array(
                                [spec.n_head, spec.n_head_kv, spec.head_dim],
                                dtype=np.int64,
                            )
                if cfg.apply_lct_weight_clip:
                    for lt in sorted(layer_tensor_sets[li]):
                        if buf[lt].ndim >= 2 and (buf[lt].shape[-1] % cfg.group_size == 0):
                            cw = _lookup_imatrix_energy(imatrix, (lt,), int(buf[lt].shape[-1]))
                            clipped, cstat = apply_lct_weight_clip_monotone(
                                buf[lt],
                                target_quant=tq,
                                lct_grid=cfg.lct_grid,
                                col_weights=cw,
                                group_size=cfg.group_size,
                            )
                            if cstat["applied_blocks"] > 0:
                                buf[lt] = clipped
                                mod_set.add(lt)
                                lct_clip_stats[lt] = cstat
                for lt in sorted(layer_tensor_sets[li]):
                    e = ckpt.entry(lt)
                    if lt in mod_set:
                        writer_st.add_f32(lt, buf[lt], dtype=e.dtype)
                    else:
                        raw, dt, shp = ckpt.read_raw(lt)
                        writer_st.add_raw(lt, raw, dt, shp)
                    emitted.add(lt)
                processed_layers.add(li)

            for tname in ckpt.keys():
                if tname in emitted:
                    continue
                raw, dt, shp = ckpt.read_raw(tname)
                writer_st.add_raw(tname, raw, dt, shp)

        write_summary = writer_st.finalize()
        if Path(input_path).is_dir():
            copied = copy_stock_tagalong_files(
                Path(input_path), out_dir, validate_config_json=False
            )
            write_summary["copied_tagalong_files"] = copied

    if scales_path is not None:
        sp = Path(scales_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sp, **saved_scales)

    # Aggregate summary metrics
    accepted_recs = [r for r in records if r.accepted]
    reverted_recs = [r for r in records if not r.accepted]
    per_gauge_summary: dict[str, dict[str, Any]] = {}
    for g in cfg.gauges:
        g_recs = [r for r in records if r.gauge_type == g]
        g_acc = [r for r in g_recs if r.accepted]
        mse_b = sum(r.mse_before for r in g_recs)
        mse_a = sum(r.mse_after for r in g_recs)
        per_gauge_summary[g] = {
            "total": len(g_recs),
            "accepted": len(g_acc),
            "reverted": len(g_recs) - len(g_acc),
            "mean_rel_mse_delta": (
                float(np.mean([r.rel_mse_delta for r in g_acc])) if g_acc else 0.0
            ),
            "aggregate_rel_mse_delta": ((mse_a - mse_b) / mse_b) if mse_b > 0.0 else 0.0,
        }

    f32_errs = [r.equiv_max_abs_err_fp32 for r in accepted_recs if r.equiv_max_abs_err_fp32 is not None]
    bf16_errs = [r.equiv_max_abs_err_bf16 for r in accepted_recs if r.equiv_max_abs_err_bf16 is not None]
    total_mse_before = sum(r.mse_before for r in records)
    total_mse_after = sum(r.mse_after for r in records)

    report = {
        "schema": SCHEMA_VERSION,
        "mode": "apply",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "imatrix_path": str(imatrix_path) if imatrix_path is not None else None,
        "scales_path": str(scales_path) if scales_path is not None else None,
        "config": {
            "gauges": list(cfg.gauges),
            "target_quant": cfg.target_quant,
            "group_size": cfg.group_size,
            "max_scale": cfg.max_scale,
            "scale_mode": cfg.scale_mode,
            "alpha_grid": list(cfg.alpha_grid),
            "gamma_act": cfg.gamma_act,
            "lct_enabled": cfg.lct_enabled,
            "lct_grid": list(cfg.lct_grid),
            "apply_lct_weight_clip": cfg.apply_lct_weight_clip,
            "monotone_mse_guard": True,
            "output_dtype": cfg.output_dtype,
        },
        "discovery": discovery.to_summary_dict(),
        "write_summary": write_summary,
        "summary": {
            "total_gauges_evaluated": len(records),
            "accepted": len(accepted_recs),
            "reverted": len(reverted_recs),
            "aggregate_mse_before": total_mse_before,
            "aggregate_mse_after": total_mse_after,
            "aggregate_rel_mse_delta": (
                (total_mse_after - total_mse_before) / total_mse_before
                if total_mse_before > 0.0
                else 0.0
            ),
            "strict_monotone_satisfied": total_mse_after <= total_mse_before,
            "max_equiv_err_fp32": max(f32_errs) if f32_errs else 0.0,
            "max_equiv_err_bf16": max(bf16_errs) if bf16_errs else 0.0,
            "exact_bf16_equivalence_pass": (
                (not cfg.apply_lct_weight_clip)
                and ((max(f32_errs) if f32_errs else 0.0) < 1e-5)
                and ((max(bf16_errs) if bf16_errs else 0.0) < 1e-5)
            ),
            "per_gauge": per_gauge_summary,
        },
        "lct_weight_clip": lct_clip_stats if lct_clip_stats else None,
        "records": [dataclasses.asdict(r) for r in records],
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# LoRA Adapter Conjugation Hook (`Looped-Qwen3.8-27B` Compatibility)
# ---------------------------------------------------------------------------


def conjugate_lora_b(lora_b: np.ndarray, row_scale: np.ndarray) -> np.ndarray:
    """Exact offline row-gauge conjugation (`G2b` on `up_proj`, `FA_Dv` on `v_proj`): `B' = diag(s) @ B`."""
    b = np.asarray(lora_b, dtype=np.float32)
    s = np.asarray(row_scale, dtype=np.float32).reshape(-1)
    if b.ndim != 2 or b.shape[0] != s.shape[0]:
        raise ValueError(f"cannot conjugate lora_b {b.shape} with row_scale {s.shape}")
    return (s[:, None] * b).astype(np.float32)


_LORA_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blocks|blk)\.(\d+)\.(.+)$")

_G1_LORA_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkvz",
    "in_proj_ba",
    "q_proj",
    "k_proj",
    "v_proj",
    "attn_qkv",
    "attn_gate",
    "ssm_alpha",
    "ssm_beta",
    "attn_q",
    "attn_k",
    "attn_v",
)
_G2_LORA_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "ffn_gate", "ffn_up")


def conjugate_lora_tensors_dict(
    adapter_tensors: dict[str, np.ndarray],
    gauge_scales: dict[str, np.ndarray],
    *,
    n_head_by_layer: dict[int, tuple[int, int]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Conjugate LoRA `lora_A` / `lora_B` tensors in-memory for exact compatibility with gauged base weights.

    Preserves `(W' + (alpha/r) B' A') x' == (W + (alpha/r) B A) x` across all 5 safe gauges:
      - `G1` (`s_G1`): `lora_A' = lora_A @ diag(s_G1)` on all attention/GDN input projections
      - `G2` (`s_G2`): `lora_A' = lora_A @ diag(s_G2)` on `gate_proj`, `up_proj`
      - `G2b` (`s_G2b`): `lora_B(up)' = diag(s_G2b) @ lora_B(up)`, `lora_A(down)' = lora_A(down) @ diag(1/s_G2b)`
      - `FA_Dv` (`s_kv`): `lora_B(v)' = diag(1/s_kv) @ lora_B(v)`, `lora_A(o)' = lora_A(o) @ diag(repeat(s_kv, n_rep))`
      - `GDN_G1_out` (`s_hv`): `lora_A(out_proj)' = lora_A(out_proj) @ diag(tile(s_hv, n_vh))`
    """
    out: dict[str, np.ndarray] = {}
    conjugated_keys: list[dict[str, str]] = []

    for name, arr in adapter_tensors.items():
        w = np.asarray(arr, dtype=np.float32).copy()
        m = _LORA_LAYER_RE.search(name)
        if m is None or w.ndim != 2:
            out[name] = w
            continue

        li = int(m.group(1))
        tail = m.group(2)
        is_lora_a = ("lora_A" in tail) or ("lora_a" in tail)
        is_lora_b = ("lora_B" in tail) or ("lora_b" in tail)
        applied_tags: list[str] = []

        # G1: lora_A on attention/GDN input projections
        s_g1 = gauge_scales.get(f"layer.{li}.G1")
        if s_g1 is not None and is_lora_a and any(f".{mod}." in f".{tail}" for mod in _G1_LORA_MODULES):
            w = conjugate_lora_a(w, s_g1)
            applied_tags.append("G1:lora_A")

        # G2: lora_A on gate_proj / up_proj
        s_g2 = gauge_scales.get(f"layer.{li}.G2")
        if s_g2 is not None and is_lora_a and any(f".{mod}." in f".{tail}" for mod in _G2_LORA_MODULES):
            w = conjugate_lora_a(w, s_g2)
            applied_tags.append("G2:lora_A")

        # G2b: lora_B on up_proj (* s) and lora_A on down_proj (/ s)
        s_g2b = gauge_scales.get(f"layer.{li}.G2b")
        if s_g2b is not None:
            if is_lora_b and any(f".{mod}." in f".{tail}" for mod in ("up_proj", "ffn_up")):
                w = conjugate_lora_b(w, s_g2b)
                applied_tags.append("G2b:lora_B")
            elif is_lora_a and any(f".{mod}." in f".{tail}" for mod in ("down_proj", "ffn_down")):
                w = conjugate_lora_a(w, (np.float32(1.0) / s_g2b).astype(np.float32))
                applied_tags.append("G2b:lora_A")

        # FA_Dv: lora_B on v_proj (/ s_kv) and lora_A on o_proj (* repeat(s_kv, n_rep))
        s_dv = gauge_scales.get(f"layer.{li}.FA_Dv")
        if s_dv is not None:
            if is_lora_b and any(f".{mod}." in f".{tail}" for mod in ("v_proj", "attn_v")):
                w = conjugate_lora_b(w, (np.float32(1.0) / s_dv).astype(np.float32))
                applied_tags.append("FA_Dv:lora_B")
            elif is_lora_a and any(f".{mod}." in f".{tail}" for mod in ("o_proj", "attn_output")):
                kv_dim = s_dv.shape[0]
                o_in = w.shape[1]
                if o_in % kv_dim == 0:
                    n_rep = o_in // kv_dim
                    if n_head_by_layer and li in n_head_by_layer:
                        nh, nh_kv = n_head_by_layer[li]
                        hd = kv_dim // nh_kv
                        s_o = np.repeat(s_dv.reshape(nh_kv, hd), nh // nh_kv, axis=0).reshape(o_in)
                    else:
                        # Infer head_dim if single KV head or n_rep=1; else require divisible grouping.
                        if n_rep == 1:
                            s_o = s_dv
                        else:
                            raise ValueError(
                                f"FA_Dv LoRA conjugation on {name} requires n_head_by_layer[{li}] "
                                f"for GQA expansion (kv_dim={kv_dim}, o_in={o_in})"
                            )
                    w = conjugate_lora_a(w, s_o)
                    applied_tags.append("FA_Dv:lora_A")

        # GDN_G1_out: lora_A on linear_attn.out_proj / ssm_out (* tile(s_hv, n_vh))
        s_g1out = gauge_scales.get(f"layer.{li}.GDN_G1_out")
        if s_g1out is not None and is_lora_a and any(
            f".{mod}." in f".{tail}" for mod in ("out_proj", "ssm_out")
        ):
            hv = s_g1out.shape[0]
            if w.shape[1] % hv == 0:
                s_tiled = np.tile(s_g1out, w.shape[1] // hv).astype(np.float32)
                w = conjugate_lora_a(w, s_tiled)
                applied_tags.append("GDN_G1_out:lora_A")

        out[name] = w
        if applied_tags:
            conjugated_keys.append({"tensor": name, "gauges": ",".join(applied_tags)})

    return out, {
        "schema": LORA_CONJUGATE_SCHEMA_VERSION,
        "total_tensors": len(adapter_tensors),
        "conjugated_count": len(conjugated_keys),
        "conjugated": conjugated_keys,
    }


def conjugate_lora_safetensors(
    adapter_in: Path | str,
    adapter_out: Path | str,
    scales_npz: Path | str,
    *,
    n_head_by_layer: dict[int, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Conjugate a safetensors LoRA adapter file/dir using saved `.npz` gauge scales."""
    scales: dict[str, np.ndarray] = {}
    inferred_heads: dict[int, tuple[int, int]] = dict(n_head_by_layer or {})
    with np.load(scales_npz, allow_pickle=False) as npz:
        for k in npz.files:
            ks = str(k)
            if ks.startswith("meta.layer.") and ks.endswith(".fa_heads"):
                parts = ks.split(".")
                if len(parts) == 4 and parts[2].isdigit():
                    li = int(parts[2])
                    vals = np.asarray(npz[k], dtype=np.int64).reshape(-1)
                    if vals.size >= 2 and li not in inferred_heads:
                        inferred_heads[li] = (int(vals[0]), int(vals[1]))
            else:
                scales[ks] = np.asarray(npz[k], dtype=np.float32)

    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    with ShardedSafetensorsCheckpoint(adapter_in) as ckpt:
        for name in ckpt.keys():
            tensors[name] = ckpt.read_f32(name)
            dtypes[name] = ckpt.entry(name).dtype

    conjugated, summary = conjugate_lora_tensors_dict(
        tensors, scales, n_head_by_layer=inferred_heads or None
    )
    out_p = Path(adapter_out)
    out_dir = out_p.parent if out_p.suffix == ".safetensors" else out_p
    writer = ShardedSafetensorsWriter(
        out_dir,
        metadata={"siliqwen_lora_conjugated": "true", "schema": LORA_CONJUGATE_SCHEMA_VERSION},
    )
    for name in sorted(conjugated.keys()):
        writer.add_f32(name, conjugated[name], dtype=dtypes[name])
    wsum = writer.finalize()
    if out_p.suffix == ".safetensors" and (out_dir / "model.safetensors").is_file():
        (out_dir / "model.safetensors").replace(out_p)
        wsum["out_file"] = str(out_p)
    summary["write_summary"] = wsum
    return summary


# ---------------------------------------------------------------------------
# Built-in Synthetic Equivalence Self-Check (CPU Only)
# ---------------------------------------------------------------------------


def run_synthetic_equivalence_self_check(seed: int = 20261130) -> dict[str, Any]:
    """Verify exact FP32 & BF16 functional equivalence (< 1e-5) across all 5 safe gauges + Q38FN HC."""
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}

    # 1. Gated Full-Attention (`G1` + `FA_Dv` with GQA n_head=4, n_head_kv=2, head_dim=32)
    d, nh, nh_kv, hd, t_len = 64, 4, 2, 32, 5
    x = rng.standard_normal((t_len, d), dtype=np.float32) * 0.5
    attn_norm = (1.0 + rng.standard_normal(d, dtype=np.float32) * 0.1).astype(np.float32)
    wq = (rng.standard_normal((nh * 2 * hd, d), dtype=np.float32) * 0.05)
    wk = (rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.05)
    wv = (rng.standard_normal((nh_kv * hd, d), dtype=np.float32) * 0.05)
    wo = (rng.standard_normal((d, nh * hd), dtype=np.float32) * 0.05)
    q_norm = (1.0 + rng.standard_normal(hd, dtype=np.float32) * 0.1).astype(np.float32)
    k_norm = (1.0 + rng.standard_normal(hd, dtype=np.float32) * 0.1).astype(np.float32)

    y_fa_ref = forward_qwen38_gated_fa_block(
        x, attn_norm=attn_norm, wq=wq, wk=wk, wv=wv, wo=wo,
        q_norm=q_norm, k_norm=k_norm, n_head=nh, n_head_kv=nh_kv, head_dim=hd,
    )
    s_g1 = rng.uniform(0.5, 2.0, size=d).astype(np.float32)
    norm_g1, s_g1_ex = compute_round_compensated_norm_scale(attn_norm, s_g1, norm_dtype="BF16")
    s_dv = rng.uniform(0.5, 2.0, size=(nh_kv, hd)).astype(np.float32)
    s_dv_flat = s_dv.reshape(-1)
    s_o = np.repeat(s_dv, nh // nh_kv, axis=0).reshape(-1)
    y_fa_gauged = forward_qwen38_gated_fa_block(
        x,
        attn_norm=norm_g1,
        wq=wq * s_g1_ex[None, :],
        wk=wk * s_g1_ex[None, :],
        wv=(wv * s_g1_ex[None, :]) / s_dv_flat[:, None],
        wo=wo * s_o[None, :],
        q_norm=q_norm,
        k_norm=k_norm,
        n_head=nh,
        n_head_kv=nh_kv,
        head_dim=hd,
    )
    results["fa_g1_plus_dv_max_abs_err"] = float(np.max(np.abs(y_fa_ref - y_fa_gauged)))

    # 2. GatedDeltaNet (`G1` + `GDN_G1_out`)
    n_kh, n_vh, hk, hv = 2, 4, 32, 32
    conv_dim = 2 * n_kh * hk + n_vh * hv
    w_qkv = rng.standard_normal((conv_dim, d), dtype=np.float32) * 0.05
    w_z = rng.standard_normal((n_vh * hv, d), dtype=np.float32) * 0.05
    w_a = rng.standard_normal((n_vh, d), dtype=np.float32) * 0.05
    w_b = rng.standard_normal((n_vh, d), dtype=np.float32) * 0.05
    conv1d_w = rng.standard_normal((conv_dim, 4), dtype=np.float32) * 0.1
    dt_bias = rng.standard_normal(n_vh, dtype=np.float32) * 0.1
    ssm_a = -np.abs(rng.standard_normal(n_vh, dtype=np.float32)) - 0.1
    ssm_norm = (1.0 + rng.standard_normal(hv, dtype=np.float32) * 0.1).astype(np.float32)
    ssm_out = rng.standard_normal((d, n_vh * hv), dtype=np.float32) * 0.05

    y_gdn_ref = forward_qwen38_gdn_block(
        x, attn_norm=attn_norm, w_qkv=w_qkv, w_z=w_z, w_a=w_a, w_b=w_b,
        conv1d_w=conv1d_w, dt_bias=dt_bias, ssm_a=ssm_a, ssm_norm=ssm_norm,
        ssm_out=ssm_out, num_k_heads=n_kh, num_v_heads=n_vh, head_k_dim=hk, head_v_dim=hv,
    )
    s_g1out = rng.uniform(0.5, 2.0, size=hv).astype(np.float32)
    ssm_norm_new, s_g1out_ex = compute_round_compensated_norm_scale(ssm_norm, s_g1out, norm_dtype="BF16")
    y_gdn_gauged = forward_qwen38_gdn_block(
        x,
        attn_norm=norm_g1,
        w_qkv=w_qkv * s_g1_ex[None, :],
        w_z=w_z * s_g1_ex[None, :],
        w_a=w_a * s_g1_ex[None, :],
        w_b=w_b * s_g1_ex[None, :],
        conv1d_w=conv1d_w,
        dt_bias=dt_bias,
        ssm_a=ssm_a,
        ssm_norm=ssm_norm_new,
        ssm_out=ssm_out * np.tile(s_g1out_ex, n_vh)[None, :],
        num_k_heads=n_kh,
        num_v_heads=n_vh,
        head_k_dim=hk,
        head_v_dim=hv,
    )
    results["gdn_g1_plus_g1out_max_abs_err"] = float(np.max(np.abs(y_gdn_ref - y_gdn_gauged)))

    # 3. SwiGLU MLP (`G2` + `G2b`)
    n_ff = 128
    post_norm = (1.0 + rng.standard_normal(d, dtype=np.float32) * 0.1).astype(np.float32)
    w_gate = rng.standard_normal((n_ff, d), dtype=np.float32) * 0.05
    w_up = rng.standard_normal((n_ff, d), dtype=np.float32) * 0.05
    w_down = rng.standard_normal((d, n_ff), dtype=np.float32) * 0.05
    y_mlp_ref = forward_qwen38_swiglu_mlp(
        x, post_norm=post_norm, w_gate=w_gate, w_up=w_up, w_down=w_down
    )
    s_g2 = rng.uniform(0.5, 2.0, size=d).astype(np.float32)
    post_norm_new, s_g2_ex = compute_round_compensated_norm_scale(post_norm, s_g2, norm_dtype="BF16")
    s_g2b = rng.uniform(0.5, 2.0, size=n_ff).astype(np.float32)
    y_mlp_gauged = forward_qwen38_swiglu_mlp(
        x,
        post_norm=post_norm_new,
        w_gate=w_gate * s_g2_ex[None, :],
        w_up=(w_up * s_g2_ex[None, :]) * s_g2b[:, None],
        w_down=w_down / s_g2b[None, :],
    )
    results["mlp_g2_plus_g2b_max_abs_err"] = float(np.max(np.abs(y_mlp_ref - y_mlp_gauged)))

    max_err = max(results.values())
    results["overall_max_abs_err"] = max_err
    results["pass_1e_5"] = max_err < 1e-5
    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_layers_arg(text: str | None) -> set[int] | None:
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            for i in range(int(lo_s), int(hi_s) + 1):
                out.add(i)
        else:
            out.add(int(p))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline zero-FLOP SiliQwen diagonal gauge equilibration (`G1`, `G2`, `G2b`, `FA_Dv`, "
            "`GDN_G1_out`) with g=32 imatrix scaling, FlatQuant LCT, and strict monotone quant-MSE guard."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- inspect ---
    p_ins = sub.add_parser("inspect", help="Header-only discovery of all gauge pairs (zero weight reads)")
    p_ins.add_argument("input", help="Input GGUF file or HF safetensors directory/file")
    p_ins.add_argument("--gauges", default=",".join(SAFE_GAUGES), help="Comma-separated safe gauges")
    p_ins.add_argument("--input-format", default="auto", choices=["auto", "gguf", "gguf-q8", "safetensors"])
    p_ins.add_argument("--hf-norm-mode", default="auto", choices=list(SUPPORTED_HF_NORM_MODES))
    p_ins.add_argument("--include-mtp", action="store_true", help="Include MTP/NextN block gauges")
    p_ins.add_argument("--allow-g4-hadamard", action="store_true", help=argparse.SUPPRESS)
    p_ins.add_argument("--online-kronecker", action="store_true", help=argparse.SUPPRESS)
    p_ins.add_argument("--rotation-mode", default="none", help="Must remain 'none' (rejects online rotations)")
    p_ins.add_argument("--report-json", default=None, help="Optional path to save discovery JSON")

    # --- apply ---
    p_app = sub.add_parser("apply", help="Apply offline streaming diagonal gauge equilibration")
    p_app.add_argument("input", help="Input GGUF file or HF safetensors directory/file")
    p_app.add_argument("-o", "--output", default=None, help="Output GGUF file or safetensors directory")
    p_app.add_argument("--dry-run", action="store_true", help="Inspect header and emit plan without writing")
    p_app.add_argument("--gauges", default=",".join(SAFE_GAUGES), help="Comma-separated safe gauges")
    p_app.add_argument(
        "--target-quant",
        default="Q4_K",
        help="Target quantization format for monotone MSE simulation (Q4_K, Q4_K_M, IQ4_XS, Q8_0)",
    )
    p_app.add_argument("--imatrix", default=None, help="Optional llama-imatrix (.gguf/.dat/.npz/.json)")
    p_app.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    p_app.add_argument("--max-scale", type=float, default=DEFAULT_MAX_SCALE)
    p_app.add_argument("--scale-mode", default="continuous", choices=list(SUPPORTED_SCALE_MODES))
    p_app.add_argument("--gamma-act", type=float, default=0.25)
    p_app.add_argument("--no-lct", action="store_true", help="Disable FlatQuant LCT clipping search in quantizer")
    p_app.add_argument(
        "--apply-lct-weight-clip",
        action="store_true",
        help="Optionally apply monotone-gated per-block weight pre-clipping (breaks exact BF16 identity)",
    )
    p_app.add_argument("--probe-rows", type=int, default=DEFAULT_PROBE_ROWS)
    p_app.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="CPU threads for block quant simulation")
    p_app.add_argument("--quiet", action="store_true", help="Suppress per-layer stderr progress")
    p_app.add_argument("--min-rel-gain", type=float, default=0.0)
    p_app.add_argument("--output-dtype", default="preserve", help="preserve|Q8_0|F16|BF16|F32 (GGUF 2D weights)")
    p_app.add_argument("--input-format", default="auto", choices=["auto", "gguf", "gguf-q8", "safetensors"])
    p_app.add_argument("--hf-norm-mode", default="auto", choices=list(SUPPORTED_HF_NORM_MODES))
    p_app.add_argument("--include-mtp", action="store_true")
    p_app.add_argument("--layers", default=None, help="Optional layer filter, e.g. '0-3,60-63'")
    p_app.add_argument("--no-verify-equivalence", action="store_true")
    p_app.add_argument("--save-scales", default=None, help="Save accepted per-layer scales .npz for LoRA conjugation")
    p_app.add_argument("--report-json", default=None, help="Write JSON provenance report")
    p_app.add_argument("--allow-g4-hadamard", action="store_true", help=argparse.SUPPRESS)
    p_app.add_argument("--online-kronecker", action="store_true", help=argparse.SUPPRESS)
    p_app.add_argument("--rotation-mode", default="none", help="Must remain 'none' (rejects online rotations)")

    # --- conjugate-lora ---
    p_lora = sub.add_parser("conjugate-lora", help="Conjugate LoRA safetensors adapter using saved gauge scales")
    p_lora.add_argument("adapter_in", help="Input LoRA .safetensors file or directory")
    p_lora.add_argument("adapter_out", help="Output conjugated LoRA .safetensors file or directory")
    p_lora.add_argument("--scales", required=True, help="Path to saved .npz gauge scales from `apply --save-scales`")

    # --- self-check ---
    p_chk = sub.add_parser("self-check", help="Run CPU synthetic FP32/BF16 equivalence self-check")
    p_chk.add_argument("--seed", type=int, default=20261130)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "self-check":
        res = run_synthetic_equivalence_self_check(seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0 if res["pass_1e_5"] else 1

    if args.command == "inspect":
        rep = discover_checkpoint_gauges(
            args.input,
            gauges=args.gauges,
            input_format=args.input_format,
            hf_norm_mode=args.hf_norm_mode,
            include_mtp=args.include_mtp,
            allow_g4_hadamard=args.allow_g4_hadamard,
            online_kronecker=args.online_kronecker,
            rotation_mode=args.rotation_mode,
        )
        summary = rep.to_summary_dict()
        if args.report_json:
            rp = Path(args.report_json)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if summary["zero_missing_tensors"] else 2

    if args.command == "apply":
        cfg = GaugeConfig(
            gauges=validate_gauge_selection(
                args.gauges,
                allow_g4_hadamard=args.allow_g4_hadamard,
                online_kronecker=args.online_kronecker,
                rotation_mode=args.rotation_mode,
            ),
            target_quant=validate_target_quant(args.target_quant),
            group_size=args.group_size,
            max_scale=args.max_scale,
            scale_mode=args.scale_mode,
            gamma_act=args.gamma_act,
            lct_enabled=not args.no_lct,
            apply_lct_weight_clip=args.apply_lct_weight_clip,
            min_rel_gain=args.min_rel_gain,
            probe_rows=args.probe_rows,
            hf_norm_mode=args.hf_norm_mode,
            include_mtp=args.include_mtp,
            verify_equivalence=not args.no_verify_equivalence,
            output_dtype=args.output_dtype,
            layers=_parse_layers_arg(args.layers),
            workers=args.workers,
            quiet=args.quiet,
        )
        rep = apply_offline_gauge_equilibration(
            args.input,
            args.output,
            config=cfg,
            imatrix_path=args.imatrix,
            report_path=args.report_json,
            scales_path=args.save_scales,
            dry_run=args.dry_run,
            input_format=args.input_format,
            allow_g4_hadamard=args.allow_g4_hadamard,
            online_kronecker=args.online_kronecker,
            rotation_mode=args.rotation_mode,
        )
        # Print concise top-level summary (full per-layer records live in --report-json)
        printable = {k: v for k, v in rep.items() if k != "records"}
        print(json.dumps(printable, indent=2))
        return 0

    if args.command == "conjugate-lora":
        res = conjugate_lora_safetensors(args.adapter_in, args.adapter_out, args.scales)
        print(json.dumps(res, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
