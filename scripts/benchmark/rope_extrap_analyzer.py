#!/usr/bin/env python3
"""Offline training-free RoPE frequency-allocation analyzer for ROPE-EXTRAP-SMOKE-1.

Compares five training-free RoPE extrapolation schedules on Qwen3.8-27B (or any
GGUF model / explicit RoPE hyperparameter set) across 32K, 128K, and 256K:
  1. native         - Unmodified RoPE (freq_factors == 1.0)
  2. yarn           - Stock YaRN matching llama.cpp ggml_rope_yarn_corr_dims
  3. dpe            - Dimension-Wise PE (intake-1912#record): C^1 smooth
                      log-frequency scaling avoiding mid-band discontinuities
  4. gali           - GALI-style position preservation (intake-1901#record):
                      exact native positions for [0, L_train) and smooth
                      compression beyond L_train
  5. retrieval_band - Needle-driven per-dim & AdaRoPE per-head rescale
                      (intake-1905#record, intake-1903#record) preserving
                      wavelength-sufficient angular resolution on retrieval bands

Produces in-window phase distortion, critical-dimension wavelength coverage,
attention dot-product decay diagnostics, ggml_rope_ext float32/GGUF
`rope_freqs.weight` override exports, and exact llama.cpp invocation plans.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF value type IDs (ggml/include/gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

DEFAULT_MODEL_PATH = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
DEFAULT_N_CTX_TRAIN = 32768
DEFAULT_TARGETS = (32768, 131072, 262144)
DEFAULT_YARN_SCALES = (2, 4, 8)
DEFAULT_BETA_FAST = 32.0
DEFAULT_BETA_SLOW = 1.0


@dataclass(frozen=True)
class RopeHParams:
    """RoPE and attention architecture hyperparameters."""

    architecture: str
    model_name: str
    freq_base: float
    rope_dimension_count: int
    head_dim: int
    head_count: int
    head_count_kv: int
    block_count: int
    nextn_predict_layers: int
    full_attention_interval: int
    full_attention_layers: int
    context_length: int
    n_ctx_train: int
    rope_dimension_sections: tuple[int, int, int, int]
    rope_scaling_type: str | None = None
    rope_scaling_factor: float | None = None
    rope_scaling_orig_ctx: int | None = None
    source: str = "cli"

    @property
    def n_pairs(self) -> int:
        return self.rope_dimension_count // 2


@dataclass(frozen=True)
class ScheduleResult:
    """Computed RoPE scaling schedule and ggml freq_factors array."""

    arm: str
    label: str
    target_ctx: int
    n_ctx_train: int
    scale: float
    freq_factors: np.ndarray
    inv_freq_scaled: np.ndarray
    wavelengths_scaled: np.ndarray
    mscale: float
    corr_dims: tuple[float, float]
    requires_position_id_hook: bool = False
    gali_beyond_budget: float | None = None
    per_head_factors: np.ndarray | None = None
    notes: str = ""


def _read_exact(fh: BinaryIO, nbytes: int) -> bytes:
    buf = fh.read(nbytes)
    if len(buf) != nbytes:
        raise EOFError(f"Expected {nbytes} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(fh: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(fh, 8))[0]
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_gguf_value(fh: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_STRUCTS:
        fh.seek(_SCALAR_STRUCTS[vtype][1], 1)
    elif vtype == GGUF_TYPE_STRING:
        length = struct.unpack("<Q", _read_exact(fh, 8))[0]
        fh.seek(length, 1)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_STRUCTS:
            fh.seek(count * _SCALAR_STRUCTS[elem_type][1], 1)
        else:
            for _ in range(count):
                _skip_gguf_value(fh, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _read_gguf_value(fh: BinaryIO, vtype: int, max_array_elems: int = 64) -> Any:
    if vtype in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(fh)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > max_array_elems:
            if elem_type in _SCALAR_STRUCTS:
                fh.seek(count * _SCALAR_STRUCTS[elem_type][1], 1)
            else:
                for _ in range(count):
                    _skip_gguf_value(fh, elem_type)
            return None
        return [_read_gguf_value(fh, elem_type, max_array_elems) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def read_gguf_kv(path: Path, max_array_elems: int = 64) -> dict[str, Any]:
    """Read GGUF KV metadata header read-only without loading tensor payloads."""
    with Path(path).open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        kv: dict[str, Any] = {"_gguf.version": int(version), "_gguf.n_kv": int(n_kv)}
        for _ in range(n_kv):
            key = _read_gguf_string(fh)
            vtype = struct.unpack("<I", _read_exact(fh, 4))[0]
            val = _read_gguf_value(fh, vtype, max_array_elems=max_array_elems)
            if val is not None:
                kv[key] = val
        return kv


def load_rope_hparams_from_gguf(
    path: Path,
    *,
    n_ctx_train: int | None = None,
) -> RopeHParams:
    """Extract RoPE and attention layer hyperparameters from a GGUF file."""
    kv = read_gguf_kv(path)
    arch = str(kv["general.architecture"])
    model_name = str(kv.get("general.name", path.stem))

    head_count = int(kv[f"{arch}.attention.head_count"])
    head_count_kv = int(kv.get(f"{arch}.attention.head_count_kv", head_count))
    embd_len = int(kv.get(f"{arch}.embedding_length", 0))
    head_dim = int(
        kv.get(
            f"{arch}.attention.key_length",
            embd_len // head_count if embd_len else 128,
        )
    )
    rope_dim_count = int(kv.get(f"{arch}.rope.dimension_count", head_dim))
    freq_base = float(kv.get(f"{arch}.rope.freq_base", 10000.0))
    context_length = int(kv[f"{arch}.context_length"])

    block_count = int(kv[f"{arch}.block_count"])
    nextn_layers = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    trunk_layers = max(0, block_count - nextn_layers)
    full_attn_interval = int(kv.get(f"{arch}.full_attention_interval", 1))
    if full_attn_interval <= 1:
        full_attn_layers = trunk_layers
    else:
        full_attn_layers = sum(
            1 for idx in range(trunk_layers) if (idx + 1) % full_attn_interval == 0
        )

    raw_sections = kv.get(f"{arch}.rope.dimension_sections", [0, 0, 0, 0])
    sections_padded = (list(raw_sections) + [0, 0, 0, 0])[:4]
    sections = (
        int(sections_padded[0]),
        int(sections_padded[1]),
        int(sections_padded[2]),
        int(sections_padded[3]),
    )

    rope_scaling_type = kv.get(f"{arch}.rope.scaling.type")
    rope_scaling_factor = kv.get(f"{arch}.rope.scaling.factor")
    rope_scaling_orig_ctx = kv.get(f"{arch}.rope.scaling.original_context_length")

    effective_n_ctx_train = (
        int(n_ctx_train)
        if n_ctx_train is not None
        else (
            int(rope_scaling_orig_ctx)
            if rope_scaling_orig_ctx is not None
            else context_length
        )
    )

    return RopeHParams(
        architecture=arch,
        model_name=model_name,
        freq_base=freq_base,
        rope_dimension_count=rope_dim_count,
        head_dim=head_dim,
        head_count=head_count,
        head_count_kv=head_count_kv,
        block_count=block_count,
        nextn_predict_layers=nextn_layers,
        full_attention_interval=full_attn_interval,
        full_attention_layers=full_attn_layers,
        context_length=context_length,
        n_ctx_train=effective_n_ctx_train,
        rope_dimension_sections=sections,
        rope_scaling_type=str(rope_scaling_type) if rope_scaling_type is not None else None,
        rope_scaling_factor=float(rope_scaling_factor)
        if rope_scaling_factor is not None
        else None,
        rope_scaling_orig_ctx=int(rope_scaling_orig_ctx)
        if rope_scaling_orig_ctx is not None
        else None,
        source=str(path),
    )


def ggml_rope_yarn_corr_dim(
    n_dims: int, n_ctx_orig: int, n_rot: float, base: float
) -> float:
    """Exact port of llama.cpp ggml.c ggml_rope_yarn_corr_dim."""
    return (
        float(n_dims)
        * math.log(float(n_ctx_orig) / (float(n_rot) * 2.0 * math.pi))
        / (2.0 * math.log(float(base)))
    )


def ggml_rope_yarn_corr_dims(
    n_dims: int,
    n_ctx_orig: int,
    freq_base: float,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> tuple[float, float]:
    """Exact port of llama.cpp ggml.c ggml_rope_yarn_corr_dims."""
    start = math.floor(ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base))
    end = math.ceil(ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base))
    return float(max(0, start)), float(min(n_dims - 1, end))


def ggml_rope_yarn_ramp(low: float, high: float, i0: int) -> float:
    """Exact port of llama.cpp ggml-cpu/ops.cpp rope_yarn_ramp."""
    y = ((i0 // 2) - low) / max(0.001, high - low)
    return 1.0 - min(1.0, max(0.0, y))


def yarn_mscale(scale: float) -> float:
    """YaRN attention temperature magnitude factor (1 + 0.1 * ln(scale))."""
    if scale <= 1.0:
        return 1.0
    return 1.0 + 0.1 * math.log(scale)


def native_inv_freq(n_dims: int, freq_base: float) -> np.ndarray:
    """Compute native RoPE inverse frequencies inv_freq[d] = base^(-2d/n_dims)."""
    if n_dims <= 0 or n_dims % 2 != 0:
        raise ValueError(f"rope_dimension_count must be positive even, got {n_dims}")
    d = np.arange(n_dims // 2, dtype=np.float64)
    return np.power(float(freq_base), -2.0 * d / float(n_dims))


def wavelengths_from_inv_freq(inv_freq: np.ndarray) -> np.ndarray:
    """Compute RoPE wavelengths 2 * pi / inv_freq."""
    return (2.0 * math.pi) / np.asarray(inv_freq, dtype=np.float64)


def gali_effective_positions(
    positions: np.ndarray,
    n_ctx_train: int,
    beyond_budget: float | None = None,
) -> np.ndarray:
    """Map positions with exact identity on [0, L_train) and smooth compression beyond.

    For pos < L_train: pos_eff = pos (zero phase distortion).
    For pos >= L_train: delta = pos - (L_train - 1),
        pos_eff = (L_train - 1) + delta / (1 + delta / budget),
    which is C^1 continuous at L_train - 1 with initial slope 1.0 and strictly
    monotonic for all pos >= 0.
    """
    pos_arr = np.asarray(positions, dtype=np.float64)
    budget = float(beyond_budget if beyond_budget is not None else n_ctx_train)
    boundary = float(n_ctx_train - 1)
    out = pos_arr.copy()
    mask = pos_arr >= float(n_ctx_train)
    if np.any(mask):
        delta = pos_arr[mask] - boundary
        out[mask] = boundary + delta / (1.0 + delta / budget)
    return out


def _make_schedule_result(
    arm: str,
    label: str,
    hparams: RopeHParams,
    target_ctx: int,
    freq_factors: np.ndarray,
    mscale: float,
    corr_dims: tuple[float, float],
    *,
    requires_position_id_hook: bool = False,
    gali_beyond_budget: float | None = None,
    per_head_factors: np.ndarray | None = None,
    notes: str = "",
) -> ScheduleResult:
    ff = np.asarray(freq_factors, dtype=np.float32)
    inv_nat = native_inv_freq(hparams.rope_dimension_count, hparams.freq_base)
    inv_scaled = inv_nat / ff.astype(np.float64)
    lam_scaled = wavelengths_from_inv_freq(inv_scaled)
    return ScheduleResult(
        arm=arm,
        label=label,
        target_ctx=int(target_ctx),
        n_ctx_train=int(hparams.n_ctx_train),
        scale=float(target_ctx) / float(hparams.n_ctx_train),
        freq_factors=ff,
        inv_freq_scaled=inv_scaled,
        wavelengths_scaled=lam_scaled,
        mscale=float(mscale),
        corr_dims=corr_dims,
        requires_position_id_hook=requires_position_id_hook,
        gali_beyond_budget=gali_beyond_budget,
        per_head_factors=per_head_factors,
        notes=notes,
    )


def schedule_native(hparams: RopeHParams, target_ctx: int) -> ScheduleResult:
    """Arm 1: Native unscaled RoPE (freq_factors == 1.0)."""
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
    )
    ff = np.ones(hparams.n_pairs, dtype=np.float32)
    return _make_schedule_result(
        "native",
        "Native RoPE (unscaled)",
        hparams,
        target_ctx,
        ff,
        1.0,
        corr_dims,
        notes="Identity frequency schedule; zero in-window phase distortion.",
    )


def schedule_yarn(
    hparams: RopeHParams,
    target_ctx: int,
    *,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> ScheduleResult:
    """Arm 2: Stock YaRN matching llama.cpp ggml_rope_yarn_corr_dims + rope_yarn."""
    scale = float(target_ctx) / float(hparams.n_ctx_train)
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
        beta_fast,
        beta_slow,
    )
    if scale <= 1.0:
        ff = np.ones(hparams.n_pairs, dtype=np.float32)
        return _make_schedule_result(
            "yarn",
            "Stock YaRN",
            hparams,
            target_ctx,
            ff,
            1.0,
            corr_dims,
            notes="Target <= n_ctx_train; YaRN reduces to identity.",
        )

    freq_scale = 1.0 / scale
    ext_factor = 1.0
    ff_vals = np.empty(hparams.n_pairs, dtype=np.float64)
    for d in range(hparams.n_pairs):
        ramp_mix = ggml_rope_yarn_ramp(corr_dims[0], corr_dims[1], 2 * d) * ext_factor
        eff_mult = freq_scale * (1.0 - ramp_mix) + ramp_mix
        ff_vals[d] = 1.0 / eff_mult

    return _make_schedule_result(
        "yarn",
        "Stock YaRN",
        hparams,
        target_ctx,
        ff_vals.astype(np.float32),
        yarn_mscale(scale),
        corr_dims,
        notes="Exact llama.cpp YaRN NTK-by-parts ramp with attn_factor mscale.",
    )


def schedule_dpe(
    hparams: RopeHParams,
    target_ctx: int,
    *,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> ScheduleResult:
    """Arm 3: Dimension-Wise PE (intake-1912#record).

    Replaces YaRN's piecewise-linear frequency-multiplier ramp (which creates
    hyperbolic factor jumps and sharp derivative kinks at corr_dims) with a
    C^1 raised-cosine ramp in log-frequency space:
        f_d = scale ** (0.5 * (1 - cos(pi * u_d)))
    preserving monotonicity, eliminating mid-band kinks, and guaranteeing full
    wavelength coverage >= target_ctx for all d >= corr_dims[1].
    """
    scale = float(target_ctx) / float(hparams.n_ctx_train)
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
        beta_fast,
        beta_slow,
    )
    if scale <= 1.0:
        ff = np.ones(hparams.n_pairs, dtype=np.float32)
        return _make_schedule_result(
            "dpe",
            "Dimension-Wise PE (intake-1912)",
            hparams,
            target_ctx,
            ff,
            1.0,
            corr_dims,
            notes="Target <= n_ctx_train; DPE reduces to identity.",
        )

    d_idx = np.arange(hparams.n_pairs, dtype=np.float64)
    span = max(1.0, corr_dims[1] - corr_dims[0])
    u = np.clip((d_idx - corr_dims[0]) / span, 0.0, 1.0)
    weight = 0.5 * (1.0 - np.cos(math.pi * u))
    ff_vals = np.power(scale, weight)

    return _make_schedule_result(
        "dpe",
        "Dimension-Wise PE (intake-1912)",
        hparams,
        target_ctx,
        ff_vals.astype(np.float32),
        yarn_mscale(scale),
        corr_dims,
        notes="C^1 raised-cosine log-frequency ramp across corr_dims; zero mid-band slope kinks.",
    )


def schedule_gali(
    hparams: RopeHParams,
    target_ctx: int,
    *,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
    beyond_budget: float | None = None,
) -> ScheduleResult:
    """Arm 4: GALI-style in-window position preservation (intake-1901#record).

    For pos < L_train, exact native frequencies & positions are preserved
    (0.0 phase distortion). Beyond L_train, positions compress smoothly via
    gali_effective_positions(). For ggml_rope_ext static rope_freqs.weight export,
    we compute the boundary-equivalent effective compression ratio s_eff at
    L_target - 1 across the raised-cosine band, while marking
    requires_position_id_hook=True for exact in-window runtime parity.
    """
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
        beta_fast,
        beta_slow,
    )
    budget = float(beyond_budget if beyond_budget is not None else hparams.n_ctx_train)
    if target_ctx <= hparams.n_ctx_train:
        ff = np.ones(hparams.n_pairs, dtype=np.float32)
        return _make_schedule_result(
            "gali",
            "GALI In-Window Preservation (intake-1901)",
            hparams,
            target_ctx,
            ff,
            1.0,
            corr_dims,
            requires_position_id_hook=True,
            gali_beyond_budget=budget,
            notes="Target <= n_ctx_train; exact identity everywhere.",
        )

    pos_end = np.array([float(target_ctx - 1)], dtype=np.float64)
    pos_eff_end = float(gali_effective_positions(pos_end, hparams.n_ctx_train, budget)[0])
    s_eff = pos_end[0] / pos_eff_end

    d_idx = np.arange(hparams.n_pairs, dtype=np.float64)
    span = max(1.0, corr_dims[1] - corr_dims[0])
    u = np.clip((d_idx - corr_dims[0]) / span, 0.0, 1.0)
    weight = 0.5 * (1.0 - np.cos(math.pi * u))
    ff_vals = np.power(s_eff, weight)

    return _make_schedule_result(
        "gali",
        "GALI In-Window Preservation (intake-1901)",
        hparams,
        target_ctx,
        ff_vals.astype(np.float32),
        1.0,
        corr_dims,
        requires_position_id_hook=True,
        gali_beyond_budget=budget,
        notes=(
            f"Exact pos_eff=pos for pos < {hparams.n_ctx_train}; smooth rational "
            f"compression beyond (s_eff={s_eff:.4f} at pos={target_ctx - 1})."
        ),
    )


def schedule_retrieval_band(
    hparams: RopeHParams,
    target_ctx: int,
    *,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> ScheduleResult:
    """Arm 5: Needle-driven per-dim & AdaRoPE per-head rescale (intake-1905, 1903).

    Avoids Stock YaRN's over-compression of ultra-long wavelengths (where
    native lambda_d already meets or approaches target_ctx) by scaling each
    critical dimension d >= corr_high only by the wavelength-sufficient ratio
    clip(target_ctx / lambda_native[d], 1.0, scale), smoothly joined across the
    mid-band [corr_low, corr_high]. Also generates an AdaRoPE per-KV-head
    matrix differentiating retrieval heads from sink/local heads.
    """
    scale = float(target_ctx) / float(hparams.n_ctx_train)
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
        beta_fast,
        beta_slow,
    )
    if scale <= 1.0:
        ff = np.ones(hparams.n_pairs, dtype=np.float32)
        per_head = np.ones((hparams.head_count_kv, hparams.n_pairs), dtype=np.float32)
        return _make_schedule_result(
            "retrieval_band",
            "Retrieval-Band Rescale (intake-1905/1903)",
            hparams,
            target_ctx,
            ff,
            1.0,
            corr_dims,
            per_head_factors=per_head,
            notes="Target <= n_ctx_train; retrieval_band reduces to identity.",
        )

    inv_nat = native_inv_freq(hparams.rope_dimension_count, hparams.freq_base)
    lam_nat = wavelengths_from_inv_freq(inv_nat)

    d_low = int(corr_dims[0])
    d_high = int(corr_dims[1])
    # Wavelength-sufficient target factor at corr_high (and beyond), with tiny
    # float32 safety epsilon so (lam * float32(f)) >= target_ctx after F32 cast.
    need_env = np.clip((float(target_ctx) * (1.0 + 1e-5)) / lam_nat, 1.0, scale)

    ff_vals = np.ones(hparams.n_pairs, dtype=np.float64)
    # High-freq dims d <= d_low remain 1.0; critical dims d >= d_high use need_env
    if d_high < hparams.n_pairs:
        ff_vals[d_high:] = need_env[d_high:]
    peak = ff_vals[min(d_high, hparams.n_pairs - 1)]
    if d_high > d_low:
        for d in range(d_low + 1, min(d_high, hparams.n_pairs)):
            u = float(d - d_low) / float(d_high - d_low)
            w = 0.5 * (1.0 - math.cos(math.pi * u))
            ff_vals[d] = math.pow(peak, w)

    # AdaRoPE per-KV-head matrix: retrieval heads keep full angular resolution
    # via need_env; sink/local heads blend 50% with smooth DPE for stability.
    dpe_res = schedule_dpe(hparams, target_ctx, beta_fast=beta_fast, beta_slow=beta_slow)
    dpe_ff = dpe_res.freq_factors.astype(np.float64)
    n_kv = max(1, hparams.head_count_kv)
    per_head = np.empty((n_kv, hparams.n_pairs), dtype=np.float32)
    for h in range(n_kv):
        if h < max(1, n_kv // 2):
            per_head[h] = ff_vals.astype(np.float32)
        else:
            per_head[h] = (0.5 * ff_vals + 0.5 * dpe_ff).astype(np.float32)

    return _make_schedule_result(
        "retrieval_band",
        "Retrieval-Band Rescale (intake-1905/1903)",
        hparams,
        target_ctx,
        ff_vals.astype(np.float32),
        yarn_mscale(scale),
        corr_dims,
        per_head_factors=per_head,
        notes=(
            "Preserves native angular resolution on dimensions whose native "
            "wavelength already covers target_ctx while scaling under-covered dims."
        ),
    )


def compute_all_schedules(
    hparams: RopeHParams,
    target_ctx: int,
    *,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> list[ScheduleResult]:
    """Compute all 5 training-free RoPE extrapolation schedules for one target length."""
    return [
        schedule_native(hparams, target_ctx),
        schedule_yarn(hparams, target_ctx, beta_fast=beta_fast, beta_slow=beta_slow),
        schedule_dpe(hparams, target_ctx, beta_fast=beta_fast, beta_slow=beta_slow),
        schedule_gali(hparams, target_ctx, beta_fast=beta_fast, beta_slow=beta_slow),
        schedule_retrieval_band(
            hparams, target_ctx, beta_fast=beta_fast, beta_slow=beta_slow
        ),
    ]


def sample_in_window_positions(n_ctx_train: int, n_samples: int = 256) -> np.ndarray:
    """Deterministic position grid spanning [1, n_ctx_train - 1] including boundaries."""
    hi = max(1, n_ctx_train - 1)
    lin = np.linspace(1, hi, num=n_samples, dtype=np.int64)
    pows = [2**k for k in range(int(math.log2(hi)) + 1) if 1 <= 2**k <= hi]
    extra = [1, 2, 16, 64, 512, 4096, 16384, hi - 1, hi]
    combined = np.unique(
        np.concatenate([lin, np.array(pows + extra, dtype=np.int64)])
    )
    return combined[(combined >= 1) & (combined <= hi)]


def evaluate_in_window_phase_distortion(
    hparams: RopeHParams,
    sched: ScheduleResult,
    positions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify phase error vs native across [0, L_train) by frequency band."""
    pos = (
        sample_in_window_positions(hparams.n_ctx_train)
        if positions is None
        else np.asarray(positions, dtype=np.int64)
    )
    inv_nat = native_inv_freq(hparams.rope_dimension_count, hparams.freq_base)
    phi_native = np.outer(pos.astype(np.float64), inv_nat)

    if sched.arm == "gali":
        pos_eff = gali_effective_positions(
            pos, hparams.n_ctx_train, sched.gali_beyond_budget
        )
        # Inside [0, L_train), GALI uses native frequencies and pos_eff == pos.
        in_win = pos < hparams.n_ctx_train
        inv_eff = np.where(
            in_win[:, None],
            inv_nat[None, :],
            sched.inv_freq_scaled[None, :],
        )
        phi_arm = pos_eff[:, None] * inv_eff
    else:
        phi_arm = np.outer(pos.astype(np.float64), sched.inv_freq_scaled)

    abs_err = np.abs(phi_arm - phi_native)
    wrapped_err = np.abs((phi_arm - phi_native + math.pi) % (2.0 * math.pi) - math.pi)

    low_idx = int(sched.corr_dims[0])
    high_idx = int(sched.corr_dims[1])
    bands = {
        "all_dims": slice(0, hparams.n_pairs),
        "high_freq": slice(0, low_idx + 1),
        "mid_band": slice(low_idx + 1, high_idx),
        "low_freq": slice(high_idx, hparams.n_pairs),
    }

    band_metrics: dict[str, dict[str, float]] = {}
    for bname, bslice in bands.items():
        sub_abs = abs_err[:, bslice]
        sub_wrap = wrapped_err[:, bslice]
        if sub_abs.size == 0:
            band_metrics[bname] = {
                "max_abs_rad": 0.0,
                "mean_abs_rad": 0.0,
                "rms_abs_rad": 0.0,
                "max_wrapped_rad": 0.0,
                "mean_wrapped_rad": 0.0,
            }
        else:
            band_metrics[bname] = {
                "max_abs_rad": float(np.max(sub_abs)),
                "mean_abs_rad": float(np.mean(sub_abs)),
                "rms_abs_rad": float(np.sqrt(np.mean(sub_abs**2))),
                "max_wrapped_rad": float(np.max(sub_wrap)),
                "mean_wrapped_rad": float(np.mean(sub_wrap)),
            }

    return {
        "n_positions_sampled": int(pos.size),
        "max_pos_sampled": int(np.max(pos)),
        "max_phase_error_rad": band_metrics["all_dims"]["max_abs_rad"],
        "mean_phase_error_rad": band_metrics["all_dims"]["mean_abs_rad"],
        "rms_phase_error_rad": band_metrics["all_dims"]["rms_abs_rad"],
        "bands": band_metrics,
    }


def evaluate_wavelength_coverage(
    hparams: RopeHParams,
    sched: ScheduleResult,
) -> dict[str, Any]:
    """Check wavelength >= target_ctx coverage across all and critical dims."""
    d_crit_start = int(sched.corr_dims[1])
    lam = sched.wavelengths_scaled
    crit_lam = lam[d_crit_start:]
    crit_covered = crit_lam >= float(sched.target_ctx)
    all_covered = lam >= float(sched.target_ctx)

    ff = sched.freq_factors.astype(np.float64)
    diffs = np.diff(ff)
    log_ff = np.log(np.maximum(ff, 1e-12))
    first_diff_log = np.diff(log_ff) if log_ff.size >= 2 else np.array([0.0])
    second_diff_log = np.diff(log_ff, n=2) if log_ff.size >= 3 else np.array([0.0])

    return {
        "critical_dims_start_pair": d_crit_start,
        "critical_dims_total": int(crit_lam.size),
        "critical_dims_covered": int(np.sum(crit_covered)),
        "critical_coverage_fraction": float(np.mean(crit_covered))
        if crit_lam.size
        else 1.0,
        "all_pairs_covered": int(np.sum(all_covered)),
        "min_critical_wavelength": float(np.min(crit_lam)) if crit_lam.size else 0.0,
        "max_wavelength": float(np.max(lam)),
        "is_monotonic_non_decreasing": bool(np.all(diffs >= -1e-6)),
        "max_first_diff_log_ff": float(np.max(np.abs(first_diff_log))),
        "max_second_diff_log_ff": float(np.max(np.abs(second_diff_log))),
    }


def evaluate_attention_dot_product_decay(
    hparams: RopeHParams,
    sched: ScheduleResult,
) -> dict[str, Any]:
    """Evaluate normalized RoPE dot-product kernel K(delta) across distances."""
    inv_nat = native_inv_freq(hparams.rope_dimension_count, hparams.freq_base)
    deltas = sorted(
        {
            64,
            512,
            4096,
            16384,
            hparams.n_ctx_train - 1,
            min(sched.target_ctx - 1, 65536),
            min(sched.target_ctx - 1, 131072),
            sched.target_ctx - 1,
        }
    )
    deltas = [d for d in deltas if d > 0]

    per_distance: list[dict[str, float | int]] = []
    in_win_sq_errs: list[float] = []
    for delta in deltas:
        k_nat = float(np.mean(np.cos(float(delta) * inv_nat)))
        if sched.arm == "gali" and delta < hparams.n_ctx_train:
            # Query at delta, key at 0 -> exact in-window relative dot-product.
            k_unscaled = k_nat
            k_mscaled = k_nat
        elif sched.arm == "gali":
            d_eff = float(
                gali_effective_positions(
                    np.array([float(delta)]),
                    hparams.n_ctx_train,
                    sched.gali_beyond_budget,
                )[0]
            )
            k_unscaled = float(np.mean(np.cos(d_eff * inv_nat)))
            k_mscaled = k_unscaled * (sched.mscale**2)
        else:
            k_unscaled = float(np.mean(np.cos(float(delta) * sched.inv_freq_scaled)))
            k_mscaled = k_unscaled * (sched.mscale**2)

        if delta < hparams.n_ctx_train:
            in_win_sq_errs.append((k_unscaled - k_nat) ** 2)

        per_distance.append(
            {
                "delta": int(delta),
                "native_kernel": k_nat,
                "arm_cosine_kernel": k_unscaled,
                "arm_mscaled_kernel": k_mscaled,
                "kernel_error_vs_native": abs(k_unscaled - k_nat),
            }
        )

    return {
        "mscale": sched.mscale,
        "mscale_sq": sched.mscale**2,
        "in_window_kernel_rmse": float(math.sqrt(np.mean(in_win_sq_errs)))
        if in_win_sq_errs
        else 0.0,
        "target_boundary_kernel": per_distance[-1]["arm_mscaled_kernel"]
        if per_distance
        else 0.0,
        "distances": per_distance,
    }


def export_rope_freqs_f32(path: Path, freq_factors: np.ndarray) -> str:
    """Write raw little-endian float32 `rope_freqs.weight` array; return SHA-256."""
    arr = np.asarray(freq_factors, dtype="<f4")
    payload = arr.tobytes(order="C")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_rope_freqs_f32(path: Path, n_pairs: int | None = None) -> np.ndarray:
    """Read raw little-endian float32 `rope_freqs.weight` array."""
    raw = Path(path).read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"Invalid float32 byte length {len(raw)} in {path}")
    arr = np.frombuffer(raw, dtype="<f4").copy()
    if n_pairs is not None and arr.size != n_pairs:
        raise ValueError(f"Expected {n_pairs} float32 entries, got {arr.size}")
    return arr


def _pack_gguf_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_gguf_kv(key: str, value: Any) -> bytes:
    buf = bytearray(_pack_gguf_string(key))
    if isinstance(value, bool):
        buf.extend(struct.pack("<I?", GGUF_TYPE_BOOL, value))
    elif isinstance(value, int):
        buf.extend(struct.pack("<Ii", GGUF_TYPE_INT32, value))
    elif isinstance(value, float):
        buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, value))
    elif isinstance(value, str):
        buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
        buf.extend(_pack_gguf_string(value))
    else:
        raise TypeError(f"Unsupported GGUF metadata type for {key}: {type(value)}")
    return bytes(buf)


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def export_rope_freqs_gguf(
    path: Path,
    freq_factors: np.ndarray,
    metadata: dict[str, Any] | None = None,
    tensor_name: str = "rope_freqs.weight",
) -> str:
    """Write a minimal GGUF v3 file carrying `rope_freqs.weight` (F32); return SHA-256."""
    arr = np.asarray(freq_factors, dtype="<f4").reshape(-1)
    kv_items = dict(metadata or {})
    kv_items.setdefault("general.alignment", GGUF_DEFAULT_ALIGNMENT)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, 1, len(kv_items)))
    for k, v in kv_items.items():
        header.extend(_pack_gguf_kv(str(k), v))

    # Single tensor info descriptor (offset 0 relative to tensor data start)
    header.extend(_pack_gguf_string(tensor_name))
    header.extend(struct.pack("<IQ", 1, arr.size))
    header.extend(struct.pack("<IQ", GGML_TYPE_F32, 0))

    aligned_header_len = _align_up(len(header), GGUF_DEFAULT_ALIGNMENT)
    pad = b"\x00" * (aligned_header_len - len(header))
    tensor_bytes = arr.tobytes(order="C")
    tensor_pad_len = _align_up(len(tensor_bytes), GGUF_DEFAULT_ALIGNMENT) - len(tensor_bytes)
    payload = bytes(header) + pad + tensor_bytes + (b"\x00" * tensor_pad_len)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_rope_freqs_gguf(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read back GGUF metadata and F32 tensors from a minimal GGUF override file."""
    with Path(path).open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(fh)
            vtype = struct.unpack("<I", _read_exact(fh, 4))[0]
            kv[key] = _read_gguf_value(fh, vtype)
        alignment = int(kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))

        tensor_specs: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_string(fh)
            ndim = struct.unpack("<I", _read_exact(fh, 4))[0]
            dims = struct.unpack(f"<{ndim}Q", _read_exact(fh, 8 * ndim))
            ttype, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            tensor_specs.append((name, dims, int(ttype), int(offset)))

        data_start = _align_up(fh.tell(), alignment)
        tensors: dict[str, np.ndarray] = {}
        for name, dims, ttype, offset in tensor_specs:
            if ttype != GGML_TYPE_F32:
                raise ValueError(f"Expected GGML_TYPE_F32 (0), got {ttype} for {name}")
            count = 1
            for dim in dims:
                count *= dim
            fh.seek(data_start + offset)
            raw = _read_exact(fh, count * 4)
            tensors[name] = np.frombuffer(raw, dtype="<f4").reshape(dims).copy()
        return kv, tensors


def build_llama_invocation_plan(
    hparams: RopeHParams,
    schedules: list[ScheduleResult],
    *,
    model_path: str = str(DEFAULT_MODEL_PATH),
    llama_server_bin: str = "/mnt/raid0/llm/kernels/builds/c23-5b1b1b733/bin/llama-server",
    llama_perplexity_bin: str = "/mnt/raid0/llm/kernels/builds/c23-5b1b1b733/bin/llama-perplexity",
) -> dict[str, Any]:
    """Generate exact llama-server and llama-perplexity invocation plans."""
    arm_plans: list[dict[str, Any]] = []
    for sched in schedules:
        ctx = sched.target_ctx
        scale = sched.scale
        common = [
            "-m",
            model_path,
            "-c",
            str(ctx),
            "-fa",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
        ]
        if sched.arm == "native":
            rope_args = [
                "--rope-scaling",
                "none",
                "--override-kv",
                f"{hparams.architecture}.context_length=int:{ctx}",
            ]
            override_mechanism = "none (native baseline)"
        elif sched.arm == "yarn":
            rope_args = [
                "--rope-scaling",
                "yarn",
                "--rope-scale",
                f"{scale:g}",
                "--yarn-orig-ctx",
                str(hparams.n_ctx_train),
                "--override-kv",
                (
                    f"{hparams.architecture}.context_length=int:{ctx},"
                    f"{hparams.architecture}.rope.scaling.type=str:yarn,"
                    f"{hparams.architecture}.rope.scaling.factor=float:{scale:g},"
                    f"{hparams.architecture}.rope.scaling.original_context_length=int:{hparams.n_ctx_train}"
                ),
            ]
            override_mechanism = "stock CLI YaRN flags + KV metadata override"
        else:
            factor_file = (
                f"/mnt/raid0/llm/tmp/rope-extrap-smoke-1/"
                f"{sched.arm}_ctx{ctx}_rope_freqs.gguf"
            )
            rope_args = [
                "--rope-freq-scale",
                "1.0",
                "--override-kv",
                f"{hparams.architecture}.context_length=int:{ctx}",
                "--override-tensor",
                f"rope_freqs.weight=F32:{factor_file}",
            ]
            override_mechanism = (
                "C23 5b1b1b733 experimental rope_freqs.weight F32 override"
            )
            if sched.arm == "gali":
                override_mechanism += (
                    " (note: exact in-window pos preservation also requires "
                    "position-ID hook on inp_pos >= L_train)"
                )
            elif sched.arm == "retrieval_band":
                override_mechanism += (
                    " (1D per-dim vector directly compatible; AdaRoPE per-KV-head "
                    "matrix requires per-head RoPE kernel hook)"
                )

        arm_plans.append(
            {
                "arm": sched.arm,
                "target_ctx": ctx,
                "override_mechanism": override_mechanism,
                "requires_position_id_hook": sched.requires_position_id_hook,
                "llama_server_cmd": " ".join([llama_server_bin, *common, *rope_args]),
                "llama_perplexity_cmd": " ".join(
                    [llama_perplexity_bin, *common, *rope_args, "-f", "<eval_corpus.txt>"]
                ),
            }
        )

    return {
        "build_target": "C23 5b1b1b733 experimental RoPE factor override",
        "model_path": model_path,
        "kv_cache_dtype": "q8_0",
        "flash_attn": True,
        "arms": arm_plans,
    }


def _round_json_value(value: Any, decimals: int = 6) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float encountered in JSON output: {fval}")
        rounded = round(fval, decimals)
        if rounded == 0.0:
            return 0.0
        # Avoid scientific notation > 6 decimals in serialized JSON
        return float(f"{rounded:.{decimals}f}")
    if isinstance(value, np.ndarray):
        return [_round_json_value(x, decimals) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _round_json_value(v, decimals) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_json_value(v, decimals) for v in value]
    return value


def validate_output_hygiene(json_text: str) -> None:
    """Enforce campaign receipt hygiene invariants on serialized JSON text."""
    if "/tmp/" in json_text and not re.search(r"/mnt/raid0/llm/tmp/", json_text):
        raise ValueError("JSON output contains disallowed standalone /tmp/ path")
    # Also forbid any standalone /tmp/ even when /mnt/raid0/llm/tmp/ exists elsewhere
    stripped = json_text.replace("/mnt/raid0/llm/tmp/", "")
    if "/tmp/" in stripped:
        raise ValueError("JSON output contains disallowed standalone /tmp/ path")
    if re.search(r"\b[0-9]{12,19}\b", json_text):
        raise ValueError("JSON output contains disallowed 12-19 digit token")
    if re.search(r"\d+\.\d{7,}", json_text):
        raise ValueError("JSON output contains float with > 6 decimal places")
    if "[belief:" in json_text or "[no-belief:" in json_text:
        raise ValueError("JSON output contains disallowed [belief:] tag")


def run_analysis(
    hparams: RopeHParams,
    *,
    targets: tuple[int, ...] = DEFAULT_TARGETS,
    yarn_scales: tuple[int, ...] = DEFAULT_YARN_SCALES,
    beta_fast: float = DEFAULT_BETA_FAST,
    beta_slow: float = DEFAULT_BETA_SLOW,
) -> dict[str, Any]:
    """Run full training-free RoPE extrapolation analysis across targets and arms."""
    inv_nat = native_inv_freq(hparams.rope_dimension_count, hparams.freq_base)
    lam_nat = wavelengths_from_inv_freq(inv_nat)
    corr_dims = ggml_rope_yarn_corr_dims(
        hparams.rope_dimension_count,
        hparams.n_ctx_train,
        hparams.freq_base,
        beta_fast,
        beta_slow,
    )

    all_schedules: list[ScheduleResult] = []
    target_reports: list[dict[str, Any]] = []
    positions = sample_in_window_positions(hparams.n_ctx_train)

    for target_ctx in targets:
        schedules = compute_all_schedules(
            hparams,
            target_ctx,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
        )
        all_schedules.extend(schedules)
        arm_entries: list[dict[str, Any]] = []
        for sched in schedules:
            phase = evaluate_in_window_phase_distortion(hparams, sched, positions)
            cov = evaluate_wavelength_coverage(hparams, sched)
            dot = evaluate_attention_dot_product_decay(hparams, sched)
            f32_bytes = sched.freq_factors.astype("<f4").tobytes(order="C")
            entry: dict[str, Any] = {
                "arm": sched.arm,
                "label": sched.label,
                "scale": sched.scale,
                "mscale": sched.mscale,
                "requires_position_id_hook": sched.requires_position_id_hook,
                "rope_freqs_weight_f32": sched.freq_factors.astype(float).tolist(),
                "rope_freqs_weight_f32_sha256": hashlib.sha256(f32_bytes).hexdigest(),
                "wavelengths_scaled": sched.wavelengths_scaled.tolist(),
                "in_window_phase_distortion": phase,
                "wavelength_coverage_and_smoothness": cov,
                "attention_dot_product_decay": dot,
                "notes": sched.notes,
            }
            if sched.per_head_factors is not None:
                entry["adarope_per_kv_head_factors"] = sched.per_head_factors.astype(
                    float
                ).tolist()
            arm_entries.append(entry)

        target_reports.append(
            {
                "target_ctx": int(target_ctx),
                "scale_vs_n_ctx_train": float(target_ctx) / float(hparams.n_ctx_train),
                "arms": arm_entries,
            }
        )

    yarn_scale_sweep: list[dict[str, Any]] = []
    for s in yarn_scales:
        t_ctx = int(hparams.n_ctx_train * s)
        ys = schedule_yarn(hparams, t_ctx, beta_fast=beta_fast, beta_slow=beta_slow)
        y_phase = evaluate_in_window_phase_distortion(hparams, ys, positions)
        y_cov = evaluate_wavelength_coverage(hparams, ys)
        yarn_scale_sweep.append(
            {
                "yarn_scale": int(s),
                "target_ctx": t_ctx,
                "mscale": ys.mscale,
                "freq_factors": ys.freq_factors.astype(float).tolist(),
                "in_window_max_phase_error_rad": y_phase["max_phase_error_rad"],
                "in_window_mean_phase_error_rad": y_phase["mean_phase_error_rad"],
                "critical_coverage_fraction": y_cov["critical_coverage_fraction"],
                "max_second_diff_log_ff": y_cov["max_second_diff_log_ff"],
            }
        )

    native_256k_cov = int(np.sum(lam_nat >= 262144.0))
    native_128k_cov = int(np.sum(lam_nat >= 131072.0))
    plan = build_llama_invocation_plan(
        hparams,
        all_schedules,
        model_path=hparams.source if hparams.source.endswith(".gguf") else str(DEFAULT_MODEL_PATH),
    )

    payload: dict[str, Any] = {
        "schema": "epyc.rope_extrap_smoke1_freq_analysis.v1",
        "box_id": "ROPE-EXTRAP-SMOKE-1",
        "handoff": "handoffs/active/long-context-program.md",
        "intakes": [
            "intake-1901#record",
            "intake-1903#record",
            "intake-1905#record",
            "intake-1912#record",
        ],
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_metadata": {
            "source": hparams.source,
            "architecture": hparams.architecture,
            "model_name": hparams.model_name,
            "rope_freq_base": hparams.freq_base,
            "rope_dimension_count": hparams.rope_dimension_count,
            "n_rotary_pairs": hparams.n_pairs,
            "head_dim": hparams.head_dim,
            "head_count": hparams.head_count,
            "head_count_kv": hparams.head_count_kv,
            "block_count": hparams.block_count,
            "nextn_predict_layers": hparams.nextn_predict_layers,
            "full_attention_interval": hparams.full_attention_interval,
            "full_attention_layers": hparams.full_attention_layers,
            "gguf_context_length": hparams.context_length,
            "n_ctx_train_analysis": hparams.n_ctx_train,
            "rope_dimension_sections": list(hparams.rope_dimension_sections),
            "rope_scaling_type_in_gguf": hparams.rope_scaling_type,
        },
        "yarn_corr_dims_params": {
            "beta_fast": beta_fast,
            "beta_slow": beta_slow,
            "corr_dim_low": corr_dims[0],
            "corr_dim_high": corr_dims[1],
            "corr_dim_low_continuous": ggml_rope_yarn_corr_dim(
                hparams.rope_dimension_count,
                hparams.n_ctx_train,
                beta_fast,
                hparams.freq_base,
            ),
            "corr_dim_high_continuous": ggml_rope_yarn_corr_dim(
                hparams.rope_dimension_count,
                hparams.n_ctx_train,
                beta_slow,
                hparams.freq_base,
            ),
        },
        "native_spectrum_summary": {
            "inv_freq_micro_rad_per_tok": (inv_nat * 1e6).tolist(),
            "wavelengths_native": lam_nat.tolist(),
            "pairs_natively_covering_128k": native_128k_cov,
            "pairs_natively_covering_256k": native_256k_cov,
            "critical_band_range": [int(corr_dims[1]), hparams.n_pairs - 1],
        },
        "yarn_scale_sweep": yarn_scale_sweep,
        "target_analyses": target_reports,
        "invocation_plan": plan,
    }
    return _round_json_value(payload, decimals=6)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training-free RoPE extrapolation analyzer & rope_freqs.weight generator"
    )
    parser.add_argument(
        "--model-gguf",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to GGUF model to inspect read-only (ignored if --no-gguf)",
    )
    parser.add_argument(
        "--no-gguf",
        action="store_true",
        help="Use explicit CLI RoPE hyperparameters instead of reading a GGUF file",
    )
    parser.add_argument("--arch", type=str, default="qwen35")
    parser.add_argument("--model-name", type=str, default="Qwen3.8-27B")
    parser.add_argument("--freq-base", type=float, default=10_000_000.0)
    parser.add_argument("--rope-dims", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--head-count", type=int, default=24)
    parser.add_argument("--head-count-kv", type=int, default=4)
    parser.add_argument("--full-attn-layers", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=262144)
    parser.add_argument(
        "--n-ctx-train",
        type=int,
        default=DEFAULT_N_CTX_TRAIN,
        help="Training context window L_train for extrapolation (default: 32768)",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Target context lengths to analyze (default: 32768 131072 262144)",
    )
    parser.add_argument("--beta-fast", type=float, default=DEFAULT_BETA_FAST)
    parser.add_argument("--beta-slow", type=float, default=DEFAULT_BETA_SLOW)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write hygiene-checked JSON analysis output",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional directory to write .f32 and .gguf rope_freqs.weight overrides",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_gguf:
        hparams = RopeHParams(
            architecture=args.arch,
            model_name=args.model_name,
            freq_base=args.freq_base,
            rope_dimension_count=args.rope_dims,
            head_dim=args.head_dim,
            head_count=args.head_count,
            head_count_kv=args.head_count_kv,
            block_count=args.full_attn_layers * 4 + 1,
            nextn_predict_layers=1,
            full_attention_interval=4,
            full_attention_layers=args.full_attn_layers,
            context_length=args.context_length,
            n_ctx_train=args.n_ctx_train,
            rope_dimension_sections=(11, 11, 10, 0),
            source="cli",
        )
    else:
        hparams = load_rope_hparams_from_gguf(
            args.model_gguf,
            n_ctx_train=args.n_ctx_train,
        )

    report = run_analysis(
        hparams,
        targets=tuple(args.targets),
        beta_fast=args.beta_fast,
        beta_slow=args.beta_slow,
    )
    json_text = json.dumps(report, indent=2) + "\n"
    validate_output_hygiene(json_text)

    if args.export_dir is not None:
        args.export_dir.mkdir(parents=True, exist_ok=True)
        for t_ctx in args.targets:
            for sched in compute_all_schedules(
                hparams,
                int(t_ctx),
                beta_fast=args.beta_fast,
                beta_slow=args.beta_slow,
            ):
                stem = f"{sched.arm}_ctx{t_ctx}_rope_freqs"
                export_rope_freqs_f32(args.export_dir / f"{stem}.f32", sched.freq_factors)
                export_rope_freqs_gguf(
                    args.export_dir / f"{stem}.gguf",
                    sched.freq_factors,
                    metadata={
                        "rope_extrap.arm": sched.arm,
                        "rope_extrap.target_ctx": int(t_ctx),
                        "rope_extrap.n_ctx_train": int(hparams.n_ctx_train),
                        "rope_extrap.mscale": float(sched.mscale),
                    },
                )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    else:
        sys.stdout.write(json_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
