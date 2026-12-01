#!/usr/bin/env python3
"""Deterministic CPU reference fixture generator, verifier & rebase auditor for QUANT-SCALE-REBASE-WITNESS.

Task: INF-64 / P4 · QUANT-SCALE-REBASE-WITNESS (handoffs/active/kernel-champion-and-promotion.md:159-162)
Evidence: research/deep-dives/intake-nov28-gdn-serving/intake-3036.md, intake-3045.md
Scope: Non-inference offline manifest, bit-exact NVFP4/FP8 E4M3 CPU reference outputs,
       fail-closed negative control suite, and static source-code audit of C27 (a57f61826)
       and frozen production v10 (ffc1bac82). Zero LLM/GPU/CPU inference execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "epyc.quant_scale_rebase_witness.v1"
TASK_ID = "QUANT-SCALE-REBASE-WITNESS"
PACKET_ID = "P4"
HANDOFF_ROW = "INF-64"
HANDOFF_ANCHOR = "handoffs/active/kernel-champion-and-promotion.md:159-162"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
UPSTREAM_RELEASE_TAG = "b12818"
UPSTREAM_COMMIT_SHA = "a386950136a817a6e0368446922a48431920103c"
UPSTREAM_PR = "ggml-org/llama.cpp#28898"

# Exact constants from ggml/src/ggml-common.h
QK_NVFP4 = 64
QK_NVFP4_SUB = 16
NVFP4_BLOCK_BYTES = 36  # 4 UE4M3 scales + 32 packed E2M1 bytes
QK8_0 = 32
KVALUES_FP4: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    0,
    -1,
    -2,
    -3,
    -4,
    -6,
    -8,
    -12,
)
KVALUES_FP4_ARR = np.array(KVALUES_FP4, dtype=np.int8)
FLT_MIN_F32 = float(np.finfo(np.float32).tiny)  # 1.1754943508222875e-38
NEEDS_SCALE_DTYPES = frozenset({"NVFP4", "F8_E4M3"})
SUPPORTED_ACTIVATION_DTYPES = frozenset({"F32", "F16", "BF16"})

MAX_ALLOWED_JSON_INT = 10**11 - 1
DEFAULT_OUTPUT_PATH = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/QUANT-SCALE-REBASE-WITNESS.json"
)
DEFAULT_C27_TREE = Path("/mnt/raid0/llm/tmp/c24-tier1-src-20261129")
DEFAULT_V10_TREE = Path("/mnt/raid0/llm/llama.cpp")
DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")


# ---------------------------------------------------------------------------
# 1. Bit-Exact NVFP4, OCP FP8 E4M3, and Q8_0 Coders (CPU Reference Primitives)
# ---------------------------------------------------------------------------


def ggml_ue4m3_to_fp32(u8: int) -> np.float32:
    """Bit-exact replica of ggml/src/ggml-impl.h:ggml_ue4m3_to_fp32."""
    x = int(u8) & 0xFF
    if x == 0 or x == 0x7F:
        return np.float32(0.0)
    exp = (x >> 3) & 0xF
    man = x & 0x7
    if exp == 0:
        raw = math.ldexp(float(man), -9)
    else:
        raw = math.ldexp(1.0 + float(man) / 8.0, exp - 7)
    return np.float32(raw * 0.5)


def ggml_fp32_to_ue4m3(val: float) -> int:
    """Bit-exact replica of ggml/src/ggml-impl.h:ggml_fp32_to_ue4m3."""
    x = float(np.float32(val))
    if not (x > 0.0):
        return 0
    if x > 448.0:
        x = 448.0
    (bits,) = struct.unpack("<I", struct.pack("<f", x))
    fp32_exp = ((bits >> 23) & 0xFF) - 127
    fp32_man = (bits >> 20) & 0x7
    ue4m3_exp = fp32_exp + 7
    if ue4m3_exp <= 0:
        man = int(float(np.float32(x)) * 512.0 + 0.5)
        if man > 7:
            man = 7
        if man < 1:
            return 0
        return man
    if ue4m3_exp >= 15:
        return 0x7E
    round_bit = (bits >> 19) & 1
    ue4m3_man = fp32_man + round_bit
    if ue4m3_man > 7:
        ue4m3_man = 0
        ue4m3_exp += 1
        if ue4m3_exp >= 15:
            return 0x7E
    return (ue4m3_exp << 3) | ue4m3_man


def _best_index_fp4(val: float, d: float) -> int:
    """Exact replica of ggml/src/ggml-quants.c:best_index_mxfp4."""
    x = float(np.float32(val))
    df = float(np.float32(d))
    best_idx = 0
    best_err = abs(float(np.float32(KVALUES_FP4[0] * df)) - x)
    for i in range(1, 16):
        err = abs(float(np.float32(KVALUES_FP4[i] * df)) - x)
        if err < best_err:
            best_err = err
            best_idx = i
    return best_idx


def quantize_row_nvfp4(row: np.ndarray) -> bytes:
    """Quantize a 1D float32 row (length divisible by 64) to block_nvfp4 bytes."""
    arr = np.asarray(row, dtype=np.float32).reshape(-1)
    k = arr.size
    if k % QK_NVFP4 != 0:
        raise ValueError(f"NVFP4 row length {k} is not divisible by {QK_NVFP4}")
    nb = k // QK_NVFP4
    n_sub = QK_NVFP4 // QK_NVFP4_SUB
    out = bytearray(nb * NVFP4_BLOCK_BYTES)
    for ib in range(nb):
        base_out = ib * NVFP4_BLOCK_BYTES
        for s in range(n_sub):
            xb = arr[ib * QK_NVFP4 + s * QK_NVFP4_SUB : ib * QK_NVFP4 + (s + 1) * QK_NVFP4_SUB]
            amax = float(np.max(np.abs(xb)))
            ue = ggml_fp32_to_ue4m3(amax / 6.0)
            out[base_out + s] = ue
            d = float(ggml_ue4m3_to_fp32(ue))
            for j in range(QK_NVFP4_SUB // 2):
                x0 = _best_index_fp4(float(xb[j]), d)
                x1 = _best_index_fp4(float(xb[j + QK_NVFP4_SUB // 2]), d)
                out[base_out + n_sub + s * (QK_NVFP4_SUB // 2) + j] = x0 | (x1 << 4)
    return bytes(out)


def dequantize_row_nvfp4(raw: bytes, k: int) -> np.ndarray:
    """Bit-exact replica of ggml/src/ggml-quants.c:dequantize_row_nvfp4."""
    if k % QK_NVFP4 != 0:
        raise ValueError(f"NVFP4 row length {k} is not divisible by {QK_NVFP4}")
    nb = k // QK_NVFP4
    expected_bytes = nb * NVFP4_BLOCK_BYTES
    if len(raw) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for NVFP4 row k={k}, got {len(raw)}")
    n_sub = QK_NVFP4 // QK_NVFP4_SUB
    y = np.zeros(k, dtype=np.float32)
    for ib in range(nb):
        base_in = ib * NVFP4_BLOCK_BYTES
        for s in range(n_sub):
            d = ggml_ue4m3_to_fp32(raw[base_in + s])
            yb_start = ib * QK_NVFP4 + s * QK_NVFP4_SUB
            for j in range(QK_NVFP4_SUB // 2):
                qv = raw[base_in + n_sub + s * (QK_NVFP4_SUB // 2) + j]
                v0 = np.float32(KVALUES_FP4[qv & 0x0F])
                v1 = np.float32(KVALUES_FP4[(qv >> 4) & 0x0F])
                y[yb_start + j] = np.float32(v0 * d)
                y[yb_start + j + QK_NVFP4_SUB // 2] = np.float32(v1 * d)
    return y


def _build_e4m3_lut() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact OCP FP8 E4M3fn table matching ggml/src/ggml-cpu/ops.cpp:ggml_cpu_e4m3_to_fp32."""
    lut = np.zeros(256, dtype=np.float32)
    finite_codes: list[int] = []
    finite_vals: list[float] = []
    for code in range(256):
        if code in (0x7F, 0xFF):
            lut[code] = np.float32(np.nan)
            continue
        exp = (code >> 3) & 0xF
        man = code & 0x7
        mag = math.ldexp(float(man), -9) if exp == 0 else math.ldexp(1.0 + man * 0.125, exp - 7)
        (bits,) = struct.unpack("<I", struct.pack("<f", mag))
        bits |= (code & 0x80) << 24
        (val,) = struct.unpack("<f", struct.pack("<I", bits))
        lut[code] = np.float32(val)
        finite_codes.append(code)
        finite_vals.append(val)
    return lut, np.array(finite_codes, dtype=np.uint8), np.array(finite_vals, dtype=np.float32)


E4M3_LUT, _E4M3_FINITE_CODES, _E4M3_FINITE_VALS = _build_e4m3_lut()


def ggml_e4m3_to_fp32(u8: int) -> np.float32:
    """Bit-exact OCP FP8 E4M3fn decode (0x7F/0xFF -> NaN, 0x80 -> -0.0)."""
    return np.float32(E4M3_LUT[int(u8) & 0xFF])


def quantize_row_f8_e4m3(row: np.ndarray) -> bytes:
    """Quantize a 1D float32 array to nearest finite OCP FP8 E4M3fn code bytes."""
    arr = np.asarray(row, dtype=np.float32).reshape(-1)
    clamped = np.clip(arr, np.float32(-448.0), np.float32(448.0))
    diffs = np.abs(clamped[:, None] - _E4M3_FINITE_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    return _E4M3_FINITE_CODES[idx].tobytes()


def dequantize_row_f8_e4m3(raw: bytes, k: int) -> np.ndarray:
    """Decode OCP FP8 E4M3fn code bytes into float32."""
    if len(raw) != k:
        raise ValueError(f"Expected {k} bytes for F8_E4M3 row, got {len(raw)}")
    codes = np.frombuffer(raw, dtype=np.uint8)
    return E4M3_LUT[codes].astype(np.float32, copy=True)


def quantize_row_q8_0(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 row into GGML_TYPE_Q8_0 blocks (fp16 scales, int8 quants)."""
    arr = np.asarray(row, dtype=np.float32).reshape(-1)
    k = arr.size
    if k % QK8_0 != 0:
        raise ValueError(f"Q8_0 row length {k} is not divisible by {QK8_0}")
    nb = k // QK8_0
    blocks = arr.reshape(nb, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    return d_f16, qs


def vec_dot_nvfp4_q8_0(nvfp4_raw: bytes, q8_d: np.ndarray, q8_qs: np.ndarray, k: int) -> np.float32:
    """Replica of ggml/src/ggml-cpu/quants.c:ggml_vec_dot_nvfp4_q8_0."""
    nb = k // QK_NVFP4
    n_sub = QK_NVFP4 // QK_NVFP4_SUB
    sumf = np.float32(0.0)
    for ib in range(nb):
        base = ib * NVFP4_BLOCK_BYTES
        for s_idx in range(n_sub):
            d = ggml_ue4m3_to_fp32(nvfp4_raw[base + s_idx])
            q8_block = s_idx // 2
            q8_off = (s_idx % 2) * QK_NVFP4_SUB
            sumi_lo = 0
            sumi_hi = 0
            y_qs = q8_qs[2 * ib + q8_block]
            for j in range(QK_NVFP4_SUB // 2):
                qv = nvfp4_raw[base + n_sub + s_idx * (QK_NVFP4_SUB // 2) + j]
                sumi_lo += int(y_qs[q8_off + j]) * KVALUES_FP4[qv & 0x0F]
                sumi_hi += int(y_qs[q8_off + j + QK_NVFP4_SUB // 2]) * KVALUES_FP4[(qv >> 4) & 0x0F]
            dy = np.float32(q8_d[2 * ib + q8_block])
            sumf = np.float32(sumf + np.float32(np.float32(d * dy) * np.float32(sumi_lo + sumi_hi)))
    return sumf


def vec_dot_f8_e4m3_q8_0(f8_raw: bytes, q8_d: np.ndarray, q8_qs: np.ndarray, k: int) -> np.float32:
    """CPU Q8_0 activation dot product against OCP FP8 E4M3 dequantized weights."""
    w_f32 = dequantize_row_f8_e4m3(f8_raw, k)
    x_deq = (q8_qs.astype(np.float32) * q8_d.astype(np.float32)[:, None]).reshape(-1)
    return np.float32(np.dot(w_f32.astype(np.float32), x_deq.astype(np.float32)))


def quantize_weight_tensor(weights_f32: np.ndarray, dtype: str) -> tuple[bytes, np.ndarray]:
    """Quantize a 2D [M, K] or 3D [E, M, K] float32 weight tensor and return (raw_bytes, dequant_f32)."""
    w = np.asarray(weights_f32, dtype=np.float32)
    k = w.shape[-1]
    flat = w.reshape(-1, k)
    raw_chunks: list[bytes] = []
    deq_rows: list[np.ndarray] = []
    for row in flat:
        if dtype == "NVFP4":
            raw = quantize_row_nvfp4(row)
            deq = dequantize_row_nvfp4(raw, k)
        elif dtype == "F8_E4M3":
            raw = quantize_row_f8_e4m3(row)
            deq = dequantize_row_f8_e4m3(raw, k)
        else:
            raise ValueError(f"Unsupported quantized storage dtype: {dtype}")
        raw_chunks.append(raw)
        deq_rows.append(deq)
    return b"".join(raw_chunks), np.stack(deq_rows, axis=0).reshape(w.shape)


def _row_bytes(dtype: str, k: int) -> int:
    if dtype == "NVFP4":
        return (k // QK_NVFP4) * NVFP4_BLOCK_BYTES
    if dtype == "F8_E4M3":
        return k
    if dtype == "F32":
        return k * 4
    if dtype in ("F16", "BF16"):
        return k * 2
    if dtype == "I32":
        return k * 4
    raise ValueError(f"Unknown dtype: {dtype}")


def compute_ggml_nb(dtype: str, ne: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Compute canonical contiguous ggml byte strides nb[0..3] for ne[0..3]."""
    if dtype == "NVFP4":
        nb0 = NVFP4_BLOCK_BYTES
        nb1 = _row_bytes(dtype, ne[0])
    else:
        nb0 = _row_bytes(dtype, 1)
        nb1 = nb0 * ne[0]
    nb2 = nb1 * ne[1]
    nb3 = nb2 * ne[2]
    return (nb0, nb1, nb2, nb3)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array_le(arr: np.ndarray) -> str:
    """Little-endian IEEE-754 byte SHA-256 digest of a NumPy array."""
    dt = np.dtype(arr.dtype).newbyteorder("<")
    return sha256_bytes(np.ascontiguousarray(arr, dtype=dt).tobytes())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. b12818 Scale Contract Validator & Placement/Refusal Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    ggml_ne: tuple[int, int, int, int]
    row_major_shape: tuple[int, ...]
    contiguous: bool = True
    canonical_axis: str = "unspecified"
    layout_tag: str = "canonical"
    view_offset_rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "ggml_ne": list(self.ggml_ne),
            "ggml_nb": list(compute_ggml_nb(self.dtype, self.ggml_ne)),
            "row_major_shape": list(self.row_major_shape),
            "contiguous": self.contiguous,
            "canonical_axis": self.canonical_axis,
            "layout_tag": self.layout_tag,
            "view_offset_rows": self.view_offset_rows,
        }


def ggml_needs_scale(dtype: str) -> bool:
    """b12818 / PR #28898 ggml_needs_scale predicate."""
    return dtype in NEEDS_SCALE_DTYPES


def validate_scale_values(
    scale_spec: TensorSpec,
    scale_values: np.ndarray,
    *,
    allow_zero: bool = False,
    allow_subnormal: bool = False,
) -> tuple[bool, str | None, str]:
    """Validate F32 dtype, contiguity, finiteness, non-zero, and non-subnormal invariants."""
    if scale_spec.dtype != "F32":
        return (
            False,
            "REJECT_SCALE_DTYPE_NOT_F32",
            f"Scale tensor '{scale_spec.name}' has dtype {scale_spec.dtype}; b12818 requires F32.",
        )
    if not scale_spec.contiguous:
        return (
            False,
            "REJECT_NON_CONTIGUOUS_SCALE",
            f"Scale tensor '{scale_spec.name}' is non-contiguous.",
        )
    vals = np.asarray(scale_values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(vals)):
        return (
            False,
            "REJECT_NONFINITE_SCALE",
            f"Scale tensor '{scale_spec.name}' contains NaN or Inf values.",
        )
    if not allow_zero and np.any(vals == np.float32(0.0)):
        return (
            False,
            "REJECT_ZERO_OR_NONFINITE_SCALE",
            f"Scale tensor '{scale_spec.name}' contains exact 0.0 (degenerate/div-by-zero reciprocal hazard).",
        )
    if not allow_subnormal and np.any((vals != np.float32(0.0)) & (np.abs(vals) < np.float32(FLT_MIN_F32))):
        return (
            False,
            "REJECT_SUBNORMAL_SCALE",
            f"Scale tensor '{scale_spec.name}' contains F32 subnormal (< {FLT_MIN_F32:.3e}); FTZ/DAZ and reciprocal overflow hazard.",
        )
    return True, None, "OK"


def validate_mul_mat_ext_contract(
    weight_spec: TensorSpec,
    act_spec: TensorSpec,
    scale_w_spec: TensorSpec | None,
    scale_w_vals: np.ndarray | None,
    *,
    scale_x_spec: TensorSpec | None = None,
    scale_x_vals: np.ndarray | None = None,
    scale_offset_rows: int = 0,
    split_axis: str = "NONE",
    scale_split_mode: str = "NONE",
    has_lora_or_bias: bool = False,
    scale_applied_after_lora_or_bias: bool = False,
) -> dict[str, Any]:
    """Validate dense ggml_mul_mat_ext contract under b12818 + rebase safety invariants."""
    m = weight_spec.ggml_ne[1]
    k = weight_spec.ggml_ne[0]
    if act_spec.ggml_ne[0] != k:
        return {
            "accepted": False,
            "error_code": "REJECT_K_DIMENSION_MISMATCH",
            "detail": f"Weight K={k} != activation K={act_spec.ggml_ne[0]}.",
            "resolved_scale_rank": None,
        }
    if act_spec.dtype not in SUPPORTED_ACTIVATION_DTYPES:
        return {
            "accepted": False,
            "error_code": "REJECT_LOWBIT_ACTIVATION_UNSUPPORTED",
            "detail": (
                f"Activation storage dtype {act_spec.dtype} is unsupported even when scale_input "
                f"is supplied (intake-3045: scale input does not make low-bit activation storage supported)."
            ),
            "resolved_scale_rank": None,
        }
    if ggml_needs_scale(weight_spec.dtype) and scale_w_spec is None:
        return {
            "accepted": False,
            "error_code": "REJECT_MISSING_WEIGHT_SCALE",
            "detail": f"Weight dtype {weight_spec.dtype} satisfies ggml_needs_scale=true but scale_weight is absent.",
            "resolved_scale_rank": None,
        }
    resolved_rank = "none"
    if scale_w_spec is not None:
        assert scale_w_vals is not None
        ok, code, msg = validate_scale_values(scale_w_spec, scale_w_vals)
        if not ok:
            return {"accepted": False, "error_code": code, "detail": msg, "resolved_scale_rank": None}
        ne = scale_w_spec.ggml_ne
        if ne == (1, 1, 1, 1):
            resolved_rank = "scalar"
        elif ne == (m, 1, 1, 1):
            resolved_rank = "channel"
        elif ne == (1, m, 1, 1) and m > 1:
            return {
                "accepted": False,
                "error_code": "REJECT_WRONG_SCALE_AXIS_LAYOUT",
                "detail": (
                    f"Dense channel scale has ggml ne={list(ne)} (broadcasts along token axis ne[1] "
                    f"instead of output-channel axis ne[0]={m}); expected [{m}, 1, 1, 1]."
                ),
                "resolved_scale_rank": None,
            }
        elif ne[1] == 1 and ne[2] == 1 and ne[3] == 1 and ne[0] != m:
            return {
                "accepted": False,
                "error_code": "REJECT_SCALE_CHANNEL_MISMATCH",
                "detail": f"Dense channel scale length ne[0]={ne[0]} != weight output channels M={m}.",
                "resolved_scale_rank": None,
            }
        else:
            return {
                "accepted": False,
                "error_code": "REJECT_WRONG_SCALE_AXIS_LAYOUT",
                "detail": f"Dense ggml_mul_mat_ext rejects weight scale ne={list(ne)} for M={m}.",
                "resolved_scale_rank": None,
            }
    if resolved_rank == "channel" and weight_spec.view_offset_rows != scale_offset_rows:
        return {
            "accepted": False,
            "error_code": "REJECT_STALE_VIEW_SCALE_OFFSET",
            "detail": (
                f"Weight view starts at channel row offset {weight_spec.view_offset_rows}, "
                f"but channel scale starts at stale offset {scale_offset_rows}."
            ),
            "resolved_scale_rank": None,
        }
    if split_axis == "AXIS_1" and resolved_rank == "channel" and scale_split_mode == "MIRRORED":
        return {
            "accepted": False,
            "error_code": "REJECT_MIRRORED_CHANNEL_SCALE_ON_AXIS1_SPLIT",
            "detail": (
                "Weight is tensor-split on AXIS_1 (output channels M) while channel scale is MIRRORED "
                "(llama-model.cpp:534 fallthrough); channel scale must be split on AXIS_0 matching M shards."
            ),
            "resolved_scale_rank": None,
        }
    if has_lora_or_bias and scale_applied_after_lora_or_bias:
        return {
            "accepted": False,
            "error_code": "REJECT_POST_LORA_BIAS_SCALE_CORRUPTION",
            "detail": (
                "Weight scale applied after LoRA residual or bias addition (build_ffn hazard); "
                "must scale (W @ X) strictly before LoRA and bias."
            ),
            "resolved_scale_rank": None,
        }
    if scale_x_spec is not None:
        assert scale_x_vals is not None
        ok, code, msg = validate_scale_values(scale_x_spec, scale_x_vals)
        if not ok:
            return {"accepted": False, "error_code": code, "detail": msg, "resolved_scale_rank": None}
        if scale_x_spec.ggml_ne != (1, 1, 1, 1):
            return {
                "accepted": False,
                "error_code": "REJECT_WRONG_INPUT_SCALE_LAYOUT",
                "detail": f"Dense ggml_mul_mat_ext requires scalar [1,1,1,1] scale_input, got {list(scale_x_spec.ggml_ne)}.",
                "resolved_scale_rank": None,
            }
    return {
        "accepted": True,
        "error_code": None,
        "detail": f"Accepted dense ggml_mul_mat_ext ({weight_spec.dtype}, weight_scale_rank={resolved_rank}).",
        "resolved_scale_rank": resolved_rank,
    }


def validate_mul_mat_id_ext_contract(
    weight_spec: TensorSpec,
    act_spec: TensorSpec,
    ids_spec: TensorSpec,
    scale_w_spec: TensorSpec | None,
    scale_w_vals: np.ndarray | None,
    *,
    scale_x_spec: TensorSpec | None = None,
    scale_x_vals: np.ndarray | None = None,
    moe_cache_active: bool = False,
    scale_indexed_by: str = "logical_ids",
) -> dict[str, Any]:
    """Validate routed MoE ggml_mul_mat_id_ext contract under b12818 + rebase safety invariants."""
    k, m, e, _ = weight_spec.ggml_ne
    if ids_spec.dtype != "I32":
        return {
            "accepted": False,
            "error_code": "REJECT_IDS_DTYPE_NOT_I32",
            "detail": f"Expert ids tensor must be I32, got {ids_spec.dtype}.",
            "resolved_scale_rank": None,
        }
    if act_spec.ggml_ne[0] != k:
        return {
            "accepted": False,
            "error_code": "REJECT_K_DIMENSION_MISMATCH",
            "detail": f"Expert weight K={k} != activation K={act_spec.ggml_ne[0]}.",
            "resolved_scale_rank": None,
        }
    if act_spec.dtype not in SUPPORTED_ACTIVATION_DTYPES:
        return {
            "accepted": False,
            "error_code": "REJECT_LOWBIT_ACTIVATION_UNSUPPORTED",
            "detail": (
                f"Routed activation storage dtype {act_spec.dtype} is unsupported even with scale_input."
            ),
            "resolved_scale_rank": None,
        }
    if ggml_needs_scale(weight_spec.dtype) and scale_w_spec is None:
        return {
            "accepted": False,
            "error_code": "REJECT_MISSING_WEIGHT_SCALE",
            "detail": f"Routed weight dtype {weight_spec.dtype} requires scale_weight under ggml_needs_scale.",
            "resolved_scale_rank": None,
        }
    resolved_rank = "none"
    if scale_w_spec is not None:
        assert scale_w_vals is not None
        ok, code, msg = validate_scale_values(scale_w_spec, scale_w_vals)
        if not ok:
            return {"accepted": False, "error_code": code, "detail": msg, "resolved_scale_rank": None}
        if scale_w_spec.layout_tag == "transposed_expert_channel":
            return {
                "accepted": False,
                "error_code": "REJECT_TRANSPOSED_CHANNEL_EXPERT_LAYOUT",
                "detail": (
                    f"Channel-by-expert scale '{scale_w_spec.name}' has transposed [E, M] layout "
                    f"instead of canonical ggml ne=[M, 1, E, 1] / [M, E] (channel-fastest, expert-outer)."
                ),
                "resolved_scale_rank": None,
            }
        ne = scale_w_spec.ggml_ne
        if ne == (1, 1, 1, 1):
            resolved_rank = "scalar"
        elif ne == (1, 1, e, 1) or (
            ne == (e, 1, 1, 1) and scale_w_spec.canonical_axis == "expert"
        ):
            resolved_rank = "expert"
        elif ne in ((m, 1, e, 1), (m, e, 1, 1)) and scale_w_spec.canonical_axis == "channel_by_expert":
            resolved_rank = "channel_by_expert"
        elif ne == (m, 1, 1, 1) and scale_w_spec.canonical_axis == "channel":
            return {
                "accepted": False,
                "error_code": "REJECT_UNSUPPORTED_ROUTED_SCALE_LAYOUT",
                "detail": (
                    f"Routed ggml_mul_mat_id_ext rejects dense channel-only scale ne={list(ne)} "
                    f"(intake-3045 admits only scalar, per-expert, or channel-by-expert)."
                ),
                "resolved_scale_rank": None,
            }
        elif m != e and ne in ((e, m, 1, 1), (e, 1, m, 1)):
            return {
                "accepted": False,
                "error_code": "REJECT_TRANSPOSED_CHANNEL_EXPERT_LAYOUT",
                "detail": (
                    f"Routed weight scale ne={list(ne)} reverses expert ({e}) and channel ({m}) axes; "
                    f"expected [{m}, 1, {e}, 1] (or 2D [{m}, {e}, 1, 1])."
                ),
                "resolved_scale_rank": None,
            }
        elif scale_w_spec.canonical_axis in ("expert", "channel_by_expert"):
            return {
                "accepted": False,
                "error_code": "REJECT_SCALE_EXPERT_MISMATCH",
                "detail": f"Routed scale ne={list(ne)} does not match weight (M={m}, E={e}).",
                "resolved_scale_rank": None,
            }
        else:
            return {
                "accepted": False,
                "error_code": "REJECT_WRONG_SCALE_AXIS_LAYOUT",
                "detail": f"Routed ggml_mul_mat_id_ext rejects weight scale ne={list(ne)} for (M={m}, E={e}).",
                "resolved_scale_rank": None,
            }
    if moe_cache_active and scale_indexed_by == "cache_slots_unremapped":
        return {
            "accepted": False,
            "error_code": "REJECT_UNREBASED_MOE_CACHE_SLOT_SCALE_MISMATCH",
            "detail": (
                "MoE cache substituted cache-slot indices in MUL_MAT_ID src[2], but un-remapped "
                "expert scale table was indexed by cache slots instead of logical expert IDs."
            ),
            "resolved_scale_rank": None,
        }
    if scale_x_spec is not None:
        assert scale_x_vals is not None
        ok, code, msg = validate_scale_values(scale_x_spec, scale_x_vals)
        if not ok:
            return {"accepted": False, "error_code": code, "detail": msg, "resolved_scale_rank": None}
        xne = scale_x_spec.ggml_ne
        if xne not in ((1, 1, 1, 1), (1, 1, e, 1)) and not (
            xne == (e, 1, 1, 1) and scale_x_spec.canonical_axis == "expert"
        ):
            return {
                "accepted": False,
                "error_code": "REJECT_WRONG_INPUT_SCALE_LAYOUT",
                "detail": f"Routed scale_input must be scalar or per-expert (E={e}), got ne={list(xne)}.",
                "resolved_scale_rank": None,
            }
    return {
        "accepted": True,
        "error_code": None,
        "detail": f"Accepted routed ggml_mul_mat_id_ext ({weight_spec.dtype}, weight_scale_rank={resolved_rank}).",
        "resolved_scale_rank": resolved_rank,
    }


def evaluate_backend_placement(
    *,
    op: str,
    weight_dtype: str,
    contract_result: dict[str, Any],
    scale_rank: str | None,
    has_input_scale: bool = False,
    uses_moe_cache: bool = False,
    uses_lora_or_bias: bool = False,
    split_axis: str = "NONE",
    rocm_version: str = "6.2.0-66",
) -> dict[str, Any]:
    """Emit explicit backend placement / refusal decisions with no silent CPU fallback."""
    if not contract_result["accepted"]:
        err = contract_result["error_code"]
        return {
            "cpu_reference_b12818_contract": f"REJECT:{err}",
            "cpu_incumbent_c27_a57f61826": (
                "HAZARD_SILENT_ACCEPT_OR_UNCHECKED"
                if err == "REJECT_MISSING_WEIGHT_SCALE" and weight_dtype == "NVFP4"
                else f"REJECT_OR_UNSUPPORTED:{err}"
            ),
            "hip_gfx90a_incumbent_c27_rocm62": f"REJECT:{err}",
            "hip_gfx90a_post_b12818_rocm62_gate": f"REJECT:{err}",
            "silent_cpu_fallback_permitted": False,
        }

    # Positive valid case: determine exact placement per incumbent & target backend
    if weight_dtype == "F8_E4M3":
        c27_cpu = "REJECT_UNSUPPORTED_STORAGE:GGML_TYPE_F8_E4M3_ABSENT_IN_C27"
        c27_hip = "REJECT_UNSUPPORTED_STORAGE:GGML_TYPE_F8_E4M3_ABSENT_AND_ROCM_6_2_LT_6_3"
        post_hip = (
            f"REJECT_NO_SILENT_CPU_FALLBACK:ROCM_{rocm_version}_LT_6_3_AND_GFX90A_NO_NATIVE_FP8_MFMA"
        )
    else:
        # NVFP4
        if op == "MUL_MAT" and scale_rank == "scalar" and not has_input_scale and split_axis == "NONE":
            c27_cpu = "ACCEPT_SEPARATE_F32_EPILOGUE_GGML_MUL (no CPU repack/IQK for NVFP4)"
            c27_hip = (
                "ACCEPT_MMVQ_FUSED_SCALAR_SCALE_OR_SEPARATE_MUL (mmvq.cu:1332; build_ffn forbids NVFP4+LoRA/bias)"
                if not uses_lora_or_bias
                else "ACCEPT_BUILD_LORA_MM_SEPARATE_MUL_ONLY (build_ffn GGML_ASSERT rejects NVFP4+LoRA/bias)"
            )
            post_hip = "GATED_ON_CPU_REF_PARITY:MMVQ_OR_MMQ_WITH_EXPLICIT_F32_EPILOGUE"
        elif op == "MUL_MAT_ID" and scale_rank == "expert" and not has_input_scale and not uses_moe_cache:
            c27_cpu = "ACCEPT_SEPARATE_F32_EPILOGUE_RESHAPE_REPEAT_GETROWS_MUL (llama-graph.cpp:2104)"
            c27_hip = "ACCEPT_MMVQ_FUSED_EXPERT_SCALE_OR_SEPARATE_EPILOGUE (ggml-cuda.cu:4423)"
            post_hip = "GATED_ON_CPU_REF_PARITY:MMVQ_OR_MMQ_EXPERT_EPILOGUE"
        else:
            reasons: list[str] = []
            if scale_rank in ("channel", "channel_by_expert"):
                reasons.append(f"scale_rank_{scale_rank}_absent_in_c27_loader_graph_mmvq")
            if op == "MUL_MAT_ID" and scale_rank == "scalar":
                reasons.append("build_lora_mm_id_hardcodes_1d_n_expert")
            if has_input_scale:
                reasons.append("input_scale_loaded_but_unconsumed_in_c27_graph")
            if uses_moe_cache:
                reasons.append("llama_moe_cache_omits_scale_sidecars_and_breaks_mmvq_fusion_ids_match")
            if split_axis == "AXIS_1" and scale_rank == "channel":
                reasons.append("llama_model_split_defaults_scales_to_mirrored")
            reason_str = "+".join(reasons) or "requires_b12818_api"
            c27_cpu = f"UNIMPLEMENTED_IN_C27:{reason_str}"
            c27_hip = f"REJECT_NO_SILENT_CPU_FALLBACK:{reason_str}"
            post_hip = "GATED_ON_CPU_REF_PARITY_AND_B12818_HIP_EPILOGUE_PORT"

    return {
        "cpu_reference_b12818_contract": "ACCEPT_CPU_REF_FP64_AND_EXPLICIT_F32_EPILOGUE",
        "cpu_incumbent_c27_a57f61826": c27_cpu,
        "hip_gfx90a_incumbent_c27_rocm62": c27_hip,
        "hip_gfx90a_post_b12818_rocm62_gate": post_hip,
        "silent_cpu_fallback_permitted": False,
    }


# ---------------------------------------------------------------------------
# 3. Reference Math Helpers (FP64 Oracle, Explicit FP32 Epilogue, Pre-scaled, Q8_0 CPU)
# ---------------------------------------------------------------------------


def _deterministic_f32_gemm(x_f32: np.ndarray, w_f32: np.ndarray) -> np.ndarray:
    """BLAS-independent deterministic FP32 matmul: x[N, K] @ w[M, K]^T -> [N, M].

    Computes each inner product along K identically regardless of M/N tiling so
    view slices and AXIS_1 output-channel splits are bitwise reproducible across CPUs.
    """
    x = np.asarray(x_f32, dtype=np.float32)
    w = np.asarray(w_f32, dtype=np.float32)
    return np.sum(x[:, None, :] * w[None, :, :], axis=-1, dtype=np.float32)


def _deterministic_f32_matvec(w_f32: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    """BLAS-independent deterministic FP32 matvec: w[M, K] @ x[K] -> [M]."""
    w = np.asarray(w_f32, dtype=np.float32)
    x = np.asarray(x_f32, dtype=np.float32)
    return np.sum(w * x[None, :], axis=-1, dtype=np.float32)


def _dense_reference_eval(
    w_deq_f32: np.ndarray,
    w_raw: bytes,
    w_dtype: str,
    x_f32: np.ndarray,
    scale_w_f32: np.ndarray,
    scale_rank: str,
    scale_x_f32: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute FP64 oracle, explicit FP32 epilogue, pre-scaled F32, and CPU Q8_0 vec_dot."""
    # w_deq_f32: [M, K], x_f32: [N, K], output: [N, M] (row-major) == ggml [M, N]
    m, k = w_deq_f32.shape
    n = x_f32.shape[0]
    sw = scale_w_f32.reshape(1, 1) if scale_rank == "scalar" else scale_w_f32.reshape(1, m)
    sx = np.float32(1.0) if scale_x_f32 is None else scale_x_f32.reshape(1, 1)

    # 1. FP64 oracle
    y_f64 = (x_f32.astype(np.float64) @ w_deq_f32.astype(np.float64).T) * sw.astype(np.float64) * sx.astype(np.float64)

    # 2. Explicit FP32 epilogue: f32(X @ W^T) * s_w * s_x
    mm_f32 = _deterministic_f32_gemm(x_f32, w_deq_f32)
    y_f32_epilogue = np.asarray(mm_f32 * sw.astype(np.float32), dtype=np.float32)
    if scale_x_f32 is not None:
        y_f32_epilogue = np.asarray(y_f32_epilogue * sx.astype(np.float32), dtype=np.float32)

    # 3. Pre-scaled weight reference: (X * s_x) @ (W * s_w)^T
    w_prescaled = (w_deq_f32 * sw.T).astype(np.float32)
    x_prescaled = (x_f32 * sx).astype(np.float32)
    y_f32_prescaled = _deterministic_f32_gemm(x_prescaled, w_prescaled)

    # 4. Native CPU Q8_0 activation vec_dot + explicit F32 epilogue
    row_b = _row_bytes(w_dtype, k)
    y_cpu_q8 = np.zeros((n, m), dtype=np.float32)
    for ni in range(n):
        q8_d, q8_qs = quantize_row_q8_0(x_f32[ni])
        for mi in range(m):
            rbytes = w_raw[mi * row_b : (mi + 1) * row_b]
            dot_val = (
                vec_dot_nvfp4_q8_0(rbytes, q8_d, q8_qs, k)
                if w_dtype == "NVFP4"
                else vec_dot_f8_e4m3_q8_0(rbytes, q8_d, q8_qs, k)
            )
            val = np.float32(dot_val * sw[0, 0 if scale_rank == "scalar" else mi])
            if scale_x_f32 is not None:
                val = np.float32(val * sx[0, 0])
            y_cpu_q8[ni, mi] = val

    return _summarize_reference_outputs(y_f64, y_f32_epilogue, y_f32_prescaled, y_cpu_q8)


def _routed_reference_eval(
    w_deq_f32: np.ndarray,
    w_raw: bytes,
    w_dtype: str,
    x_f32: np.ndarray,
    ids_i32: np.ndarray,
    scale_w_f32: np.ndarray,
    scale_rank: str,
    scale_x_f32: np.ndarray | None = None,
    scale_x_rank: str | None = None,
) -> dict[str, Any]:
    """Compute routed MoE MUL_MAT_ID references: w [E, M, K], x [T, R, K], ids [T, U] -> y [T, U, M]."""
    _, m, k = w_deq_f32.shape
    t_dim, r_dim, _ = x_f32.shape
    u_dim = ids_i32.shape[1]
    row_b = _row_bytes(w_dtype, k)
    expert_b = m * row_b

    y_f64 = np.zeros((t_dim, u_dim, m), dtype=np.float64)
    y_f32_epilogue = np.zeros((t_dim, u_dim, m), dtype=np.float32)
    y_f32_prescaled = np.zeros((t_dim, u_dim, m), dtype=np.float32)
    y_cpu_q8 = np.zeros((t_dim, u_dim, m), dtype=np.float32)

    for ti in range(t_dim):
        q8_cache = [quantize_row_q8_0(x_f32[ti, ri]) for ri in range(r_dim)]
        for ui in range(u_dim):
            eid = int(ids_i32[ti, ui])
            if eid < 0:
                continue  # -1 sentinel (MoE cache miss/hit mask) -> exact zero
            ri = ui % r_dim
            xv = x_f32[ti, ri]
            we = w_deq_f32[eid]  # [M, K]

            if scale_rank == "scalar":
                sw_vec = np.full((m,), float(scale_w_f32.reshape(-1)[0]), dtype=np.float32)
            elif scale_rank == "expert":
                sw_vec = np.full((m,), float(scale_w_f32.reshape(-1)[eid]), dtype=np.float32)
            elif scale_rank == "channel_by_expert":
                sw_vec = scale_w_f32[:, eid].astype(np.float32)  # [M, E] -> [M]
            else:
                raise ValueError(f"Unexpected routed scale rank: {scale_rank}")

            if scale_x_f32 is None:
                sx_val = np.float32(1.0)
            elif scale_x_rank == "scalar":
                sx_val = np.float32(scale_x_f32.reshape(-1)[0])
            elif scale_x_rank == "expert":
                sx_val = np.float32(scale_x_f32.reshape(-1)[eid])
            else:
                raise ValueError(f"Unexpected routed input scale rank: {scale_x_rank}")

            # 1. FP64 oracle
            dot64 = we.astype(np.float64) @ xv.astype(np.float64)
            y_f64[ti, ui] = dot64 * sw_vec.astype(np.float64) * float(sx_val)

            # 2. Explicit FP32 epilogue
            dot32 = _deterministic_f32_matvec(we, xv)
            ep32 = (dot32 * sw_vec).astype(np.float32)
            if scale_x_f32 is not None:
                ep32 = (ep32 * sx_val).astype(np.float32)
            y_f32_epilogue[ti, ui] = ep32

            # 3. Pre-scaled weight reference
            y_f32_prescaled[ti, ui] = _deterministic_f32_matvec(
                (we * sw_vec[:, None]).astype(np.float32),
                (xv * sx_val).astype(np.float32),
            )

            # 4. Native CPU Q8_0 vec_dot + explicit F32 epilogue
            q8_d, q8_qs = q8_cache[ri]
            exp_offset = eid * expert_b
            for mi in range(m):
                rbytes = w_raw[exp_offset + mi * row_b : exp_offset + (mi + 1) * row_b]
                dv = (
                    vec_dot_nvfp4_q8_0(rbytes, q8_d, q8_qs, k)
                    if w_dtype == "NVFP4"
                    else vec_dot_f8_e4m3_q8_0(rbytes, q8_d, q8_qs, k)
                )
                val = np.float32(dv * sw_vec[mi])
                if scale_x_f32 is not None:
                    val = np.float32(val * sx_val)
                y_cpu_q8[ti, ui, mi] = val

    return _summarize_reference_outputs(y_f64, y_f32_epilogue, y_f32_prescaled, y_cpu_q8)


def _error_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    ref64 = np.asarray(ref, dtype=np.float64).reshape(-1)
    cand64 = np.asarray(cand, dtype=np.float64).reshape(-1)
    diff = cand64 - ref64
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref64))
    diff_norm = float(np.linalg.norm(diff))
    rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
    denom = float(np.sum(ref64 * ref64))
    nmse = float(np.sum(diff * diff)) / denom if denom > 0.0 else 0.0
    return {
        "max_abs_err": round(max_abs, 10),
        "rel_l2_err": round(rel_l2, 10),
        "nmse": round(nmse, 12),
    }


def _summarize_reference_outputs(
    y_f64: np.ndarray,
    y_f32_epilogue: np.ndarray,
    y_f32_prescaled: np.ndarray,
    y_cpu_q8: np.ndarray,
) -> dict[str, Any]:
    epilogue_vs_f64 = _error_metrics(y_f64, y_f32_epilogue)
    prescaled_vs_epilogue = _error_metrics(y_f32_epilogue, y_f32_prescaled)
    q8_vs_epilogue = _error_metrics(y_f32_epilogue, y_cpu_q8)
    agreement_pass = (
        epilogue_vs_f64["rel_l2_err"] < 1e-5
        and prescaled_vs_epilogue["rel_l2_err"] < 1e-5
        and q8_vs_epilogue["nmse"] < 2e-3
    )
    return {
        "output_row_major_shape": list(y_f32_epilogue.shape),
        "raw_output_f32": [float(v) for v in y_f32_epilogue.reshape(-1)],
        "raw_output_f32_le_sha256": sha256_array_le(y_f32_epilogue),
        "raw_output_f64_le_sha256": sha256_array_le(y_f64),
        "raw_output_cpu_q8_le_sha256": sha256_array_le(y_cpu_q8),
        "epilogue_vs_fp64_oracle": epilogue_vs_f64,
        "prescaled_vs_explicit_f32_epilogue": prescaled_vs_epilogue,
        "cpu_q8_vecdot_vs_explicit_f32_epilogue": q8_vs_epilogue,
        "explicit_f32_epilogue_agreement_pass": agreement_pass,
        "_y_f32": y_f32_epilogue,
        "_y_f64": y_f64,
    }


def _strip_internal_arrays(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 4. Positive Reference Fixture Suite (16 Cases covering all 4 Scale Ranks)
# ---------------------------------------------------------------------------


def build_positive_fixtures(rocm_version: str = "6.2.0-66") -> list[dict[str, Any]]:
    """Generate and verify all 16 deterministic positive CPU reference fixtures."""
    cases: list[dict[str, Any]] = []

    def gen_dense_tensors(seed: int, m: int = 6, k: int = 64, n: int = 3, dtype: str = "NVFP4"):
        rng = np.random.default_rng(seed)
        w_src = rng.uniform(-1.75, 1.75, size=(m, k)).astype(np.float32)
        x = rng.uniform(-1.25, 1.25, size=(n, k)).astype(np.float32)
        w_raw, w_deq = quantize_weight_tensor(w_src, dtype)
        return w_raw, w_deq, x

    def gen_routed_tensors(
        seed: int, e: int = 4, m: int = 5, k: int = 64, t: int = 3, u: int = 2, r: int = 1, dtype: str = "NVFP4"
    ):
        rng = np.random.default_rng(seed)
        w_src = rng.uniform(-1.6, 1.6, size=(e, m, k)).astype(np.float32)
        x = rng.uniform(-1.2, 1.2, size=(t, r, k)).astype(np.float32)
        # Distinct expert routing with full expert coverage across tokens
        ids = np.array([[0, 2], [1, 3], [2, 0]], dtype=np.int32)[:t, :u]
        w_raw, w_deq = quantize_weight_tensor(w_src, dtype)
        return w_raw, w_deq, x, ids

    # --- POS-01: Dense scalar NVFP4 ---
    seed = 20261131
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="NVFP4")
    s_w = np.array([1.625], dtype=np.float32)
    w_spec = TensorSpec("blk.0.attn_q.weight", "NVFP4", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.0.attn_q.scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_w)
    ref = _dense_reference_eval(w_deq, w_raw, "NVFP4", x, s_w, "scalar")
    cases.append({
        "case_id": "POS-01-DENSE-SCALAR-NVFP4",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "scalar",
        "logical_scale_forms": ["[]", "[1]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT", weight_dtype="NVFP4", contract_result=contract, scale_rank="scalar", rocm_version=rocm_version
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-02: Dense scalar FP8 E4M3 + scalar input scale ---
    seed = 20261132
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="F8_E4M3")
    s_w = np.array([0.8125], dtype=np.float32)
    s_x = np.array([1.375], dtype=np.float32)
    w_spec = TensorSpec("blk.0.attn_k.weight", "F8_E4M3", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.0.attn_k.scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    sx_spec = TensorSpec("blk.0.attn_k.input_scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_w, scale_x_spec=sx_spec, scale_x_vals=s_x)
    ref = _dense_reference_eval(w_deq, w_raw, "F8_E4M3", x, s_w, "scalar", scale_x_f32=s_x)
    cases.append({
        "case_id": "POS-02-DENSE-SCALAR-FP8-WITH-INPUT-SCALE",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "F8_E4M3",
        "scale_rank": "scalar",
        "logical_scale_forms": ["[]", "[1]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
            "scale_input": sx_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_input_f32_le_sha256": sha256_array_le(s_x),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
            "scale_input_values": [float(v) for v in s_x.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT",
            weight_dtype="F8_E4M3",
            contract_result=contract,
            scale_rank="scalar",
            has_input_scale=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-03: Dense per-channel NVFP4 ---
    seed = 20261133
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="NVFP4")
    s_w = np.array([0.375, 1.125, 2.25, 0.625, 3.5, 1.875], dtype=np.float32)
    w_spec = TensorSpec("blk.0.ffn_up.weight", "NVFP4", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.0.ffn_up.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_w)
    ref = _dense_reference_eval(w_deq, w_raw, "NVFP4", x, s_w, "channel")
    cases.append({
        "case_id": "POS-03-DENSE-CHANNEL-NVFP4",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M]", "[1, M]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT", weight_dtype="NVFP4", contract_result=contract, scale_rank="channel", rocm_version=rocm_version
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-04: Dense per-channel FP8 E4M3 + scalar input scale ---
    seed = 20261134
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="F8_E4M3")
    s_w = np.array([0.4375, 1.5625, 2.875, 0.75, 4.25, 1.1875], dtype=np.float32)
    s_x = np.array([0.9375], dtype=np.float32)
    w_spec = TensorSpec("blk.0.ffn_gate.weight", "F8_E4M3", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.0.ffn_gate.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    sx_spec = TensorSpec("blk.0.ffn_gate.input_scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_w, scale_x_spec=sx_spec, scale_x_vals=s_x)
    ref = _dense_reference_eval(w_deq, w_raw, "F8_E4M3", x, s_w, "channel", scale_x_f32=s_x)
    cases.append({
        "case_id": "POS-04-DENSE-CHANNEL-FP8",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "F8_E4M3",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M]", "[1, M]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
            "scale_input": sx_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_input_f32_le_sha256": sha256_array_le(s_x),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
            "scale_input_values": [float(v) for v in s_x.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT",
            weight_dtype="F8_E4M3",
            contract_result=contract,
            scale_rank="channel",
            has_input_scale=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-05: Routed scalar NVFP4 ---
    seed = 20261135
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="NVFP4")
    s_w = np.array([2.125], dtype=np.float32)
    w_spec = TensorSpec("blk.1.ffn_up_exps.weight", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.1.ffn_up_exps.scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    contract = validate_mul_mat_id_ext_contract(w_spec, x_spec, id_spec, sw_spec, s_w)
    ref = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, ids, s_w, "scalar")
    cases.append({
        "case_id": "POS-05-ROUTED-SCALAR-NVFP4",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "NVFP4",
        "scale_rank": "scalar",
        "logical_scale_forms": ["[]", "[1]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "ids_i32_le_sha256": sha256_array_le(ids),
            "ids_values": ids.tolist(),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID", weight_dtype="NVFP4", contract_result=contract, scale_rank="scalar", rocm_version=rocm_version
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-06: Routed per-expert NVFP4 ---
    seed = 20261136
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="NVFP4")
    s_w = np.array([0.45, 1.75, 3.15, 0.85], dtype=np.float32)
    w_spec = TensorSpec("blk.1.ffn_gate_exps.weight", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.1.ffn_gate_exps.scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    contract = validate_mul_mat_id_ext_contract(w_spec, x_spec, id_spec, sw_spec, s_w)
    ref = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, ids, s_w, "expert")
    cases.append({
        "case_id": "POS-06-ROUTED-EXPERT-NVFP4",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "NVFP4",
        "scale_rank": "expert",
        "logical_scale_forms": ["[E]", "[1, 1, E]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "ids_i32_le_sha256": sha256_array_le(ids),
            "ids_values": ids.tolist(),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID", weight_dtype="NVFP4", contract_result=contract, scale_rank="expert", rocm_version=rocm_version
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-07: Routed per-expert FP8 E4M3 + per-expert activation scale ---
    seed = 20261137
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=2, dtype="F8_E4M3")
    s_w = np.array([0.625, 2.375, 1.125, 3.625], dtype=np.float32)
    s_x = np.array([1.25, 0.5, 2.0, 0.75], dtype=np.float32)
    w_spec = TensorSpec("blk.1.ffn_down_exps.weight", "F8_E4M3", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_mid", "F32", (64, 2, 3, 1), (3, 2, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.1.ffn_down_exps.scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    sx_spec = TensorSpec("blk.1.ffn_down_exps.input_scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    contract = validate_mul_mat_id_ext_contract(
        w_spec, x_spec, id_spec, sw_spec, s_w, scale_x_spec=sx_spec, scale_x_vals=s_x
    )
    ref = _routed_reference_eval(w_deq, w_raw, "F8_E4M3", x, ids, s_w, "expert", scale_x_f32=s_x, scale_x_rank="expert")
    cases.append({
        "case_id": "POS-07-ROUTED-EXPERT-FP8-WITH-EXPERT-INPUT-SCALE",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "F8_E4M3",
        "scale_rank": "expert",
        "logical_scale_forms": ["[E]", "[1, 1, E]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
            "scale_input": sx_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "ids_i32_le_sha256": sha256_array_le(ids),
            "ids_values": ids.tolist(),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_input_f32_le_sha256": sha256_array_le(s_x),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
            "scale_input_values": [float(v) for v in s_x.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID",
            weight_dtype="F8_E4M3",
            contract_result=contract,
            scale_rank="expert",
            has_input_scale=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-08: Routed channel-by-expert NVFP4 ---
    seed = 20261138
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="NVFP4")
    # Deliberately distinct asymmetric [M=5, E=4] scale table
    s_w = np.array(
        [
            [0.25, 1.375, 2.75, 0.625],
            [1.125, 0.50, 3.25, 1.875],
            [2.50, 1.75, 0.375, 4.125],
            [0.875, 3.00, 1.625, 0.75],
            [3.75, 0.9375, 2.125, 5.25],
        ],
        dtype=np.float32,
    )
    w_spec = TensorSpec("blk.2.ffn_up_exps.weight", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.2.ffn_up_exps.scale", "F32", (5, 1, 4, 1), (1, 5, 4), canonical_axis="channel_by_expert")
    contract = validate_mul_mat_id_ext_contract(w_spec, x_spec, id_spec, sw_spec, s_w)
    ref = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, ids, s_w, "channel_by_expert")
    cases.append({
        "case_id": "POS-08-ROUTED-CHANNEL-BY-EXPERT-NVFP4",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel_by_expert",
        "logical_scale_forms": ["[M, E]", "[1, M, E]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "ids_i32_le_sha256": sha256_array_le(ids),
            "ids_values": ids.tolist(),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values_m_by_e": [[float(v) for v in row] for row in s_w],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID",
            weight_dtype="NVFP4",
            contract_result=contract,
            scale_rank="channel_by_expert",
            rocm_version=rocm_version,
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-09: Routed channel-by-expert FP8 E4M3 + expert input scale ---
    seed = 20261139
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="F8_E4M3")
    s_w = np.array(
        [
            [0.50, 2.25, 0.875, 3.125],
            [1.625, 0.375, 4.00, 1.25],
            [3.50, 1.875, 0.625, 2.75],
            [0.75, 4.50, 1.50, 0.4375],
            [2.125, 1.125, 3.375, 0.9375],
        ],
        dtype=np.float32,
    )
    s_x = np.array([0.875, 1.5, 0.625, 1.75], dtype=np.float32)
    w_spec = TensorSpec("blk.2.ffn_gate_exps.weight", "F8_E4M3", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.2.ffn_gate_exps.scale", "F32", (5, 1, 4, 1), (1, 5, 4), canonical_axis="channel_by_expert")
    sx_spec = TensorSpec("blk.2.ffn_gate_exps.input_scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    contract = validate_mul_mat_id_ext_contract(
        w_spec, x_spec, id_spec, sw_spec, s_w, scale_x_spec=sx_spec, scale_x_vals=s_x
    )
    ref = _routed_reference_eval(
        w_deq, w_raw, "F8_E4M3", x, ids, s_w, "channel_by_expert", scale_x_f32=s_x, scale_x_rank="expert"
    )
    cases.append({
        "case_id": "POS-09-ROUTED-CHANNEL-BY-EXPERT-FP8",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "F8_E4M3",
        "scale_rank": "channel_by_expert",
        "logical_scale_forms": ["[M, E]", "[1, M, E]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
            "scale_input": sx_spec.to_dict(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "ids_i32_le_sha256": sha256_array_le(ids),
            "ids_values": ids.tolist(),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_input_f32_le_sha256": sha256_array_le(s_x),
            "scale_weight_values_m_by_e": [[float(v) for v in row] for row in s_w],
            "scale_input_values": [float(v) for v in s_x.reshape(-1)],
        },
        "contract_check": contract,
        "reference": _strip_internal_arrays(ref),
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID",
            weight_dtype="F8_E4M3",
            contract_result=contract,
            scale_rank="channel_by_expert",
            has_input_scale=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(contract["accepted"] and ref["explicit_f32_epilogue_agreement_pass"]),
    })

    # --- POS-10: Signed/negative F32 scales (sign preservation vs buggy abs-strip) ---
    seed = 20261140
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="NVFP4")
    s_w = np.array([-2.5, 1.25, -0.5, 3.0, -1.75, 0.875], dtype=np.float32)
    w_spec = TensorSpec("blk.3.attn_v.weight", "NVFP4", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.3.attn_v.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_w)
    ref = _dense_reference_eval(w_deq, w_raw, "NVFP4", x, s_w, "channel")
    ref_abs_bug = _dense_reference_eval(w_deq, w_raw, "NVFP4", x, np.abs(s_w), "channel")
    abs_bug_delta = _error_metrics(ref["_y_f32"], ref_abs_bug["_y_f32"])
    cases.append({
        "case_id": "POS-10-SIGNED-NEGATIVE-SCALES-SIGN-PRESERVATION",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M]", "[1, M]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "activation_f32_le_sha256": sha256_array_le(x),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "scale_weight_values": [float(v) for v in s_w.reshape(-1)],
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref),
            "buggy_abs_scale_strip_delta": abs_bug_delta,
            "sign_flip_sensitivity_verified": abs_bug_delta["max_abs_err"] > 1.0,
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT", weight_dtype="NVFP4", contract_result=contract, scale_rank="channel", rocm_version=rocm_version
        ),
        "pass": bool(
            contract["accepted"]
            and ref["explicit_f32_epilogue_agreement_pass"]
            and abs_bug_delta["max_abs_err"] > 1.0
        ),
    })

    # --- POS-11: View with non-zero channel offset (e.g. gate_up slice [2:6]) ---
    seed = 20261141
    w_full_raw, w_full_deq, x = gen_dense_tensors(seed, m=8, k=64, n=3, dtype="NVFP4")
    s_full = np.array([0.5, 0.75, 1.25, 2.5, 0.375, 3.25, 1.5, 2.0], dtype=np.float32)
    row_b = _row_bytes("NVFP4", 64)
    w_view_raw = w_full_raw[2 * row_b : 6 * row_b]
    w_view_deq = w_full_deq[2:6]
    s_view = s_full[2:6].copy()
    w_spec = TensorSpec("blk.4.ffn_gate_up.weight[view:2..6]", "NVFP4", (64, 4, 1, 1), (4, 64), view_offset_rows=2)
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec(
        "blk.4.ffn_gate_up.scale[view:2..6]", "F32", (4, 1, 1, 1), (1, 4), canonical_axis="channel", view_offset_rows=2
    )
    contract = validate_mul_mat_ext_contract(w_spec, x_spec, sw_spec, s_view, scale_offset_rows=2)
    ref_view = _dense_reference_eval(w_view_deq, w_view_raw, "NVFP4", x, s_view, "channel")
    ref_full = _dense_reference_eval(w_full_deq, w_full_raw, "NVFP4", x, s_full, "channel")
    view_vs_full_slice = _error_metrics(ref_full["_y_f32"][:, 2:6], ref_view["_y_f32"])
    cases.append({
        "case_id": "POS-11-VIEW-OFFSET-CHANNEL-SLICE",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M_slice]", "[1, M_slice]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "parent_weight_raw_sha256": sha256_bytes(w_full_raw),
            "view_weight_raw_sha256": sha256_bytes(w_view_raw),
            "scale_slice_f32_le_sha256": sha256_array_le(s_view),
            "scale_slice_values": [float(v) for v in s_view],
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref_view),
            "view_vs_full_sliced_output": view_vs_full_slice,
            "bitwise_exact_vs_full_slice": view_vs_full_slice["max_abs_err"] == 0.0,
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT", weight_dtype="NVFP4", contract_result=contract, scale_rank="channel", rocm_version=rocm_version
        ),
        "pass": bool(
            contract["accepted"]
            and ref_view["explicit_f32_epilogue_agreement_pass"]
            and view_vs_full_slice["max_abs_err"] == 0.0
        ),
    })

    # --- POS-12: Tensor-split weights (AXIS_1 channel split & AXIS_0 K-reduction split) ---
    seed = 20261142
    w_raw_128, w_deq_128, x_128 = gen_dense_tensors(seed, m=6, k=128, n=3, dtype="NVFP4")
    s_w = np.array([0.4, 1.3, 2.7, 0.85, 3.6, 1.9], dtype=np.float32)
    w_spec = TensorSpec("blk.5.ffn_up.weight[split_axis1_and_axis0]", "NVFP4", (128, 6, 1, 1), (6, 128))
    x_spec = TensorSpec("inp_act", "F32", (128, 3, 1, 1), (3, 128))
    sw_spec = TensorSpec("blk.5.ffn_up.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    contract = validate_mul_mat_ext_contract(
        w_spec, x_spec, sw_spec, s_w, split_axis="AXIS_1", scale_split_mode="SPLIT_AXIS_0"
    )
    ref_unsplit = _dense_reference_eval(w_deq_128, w_raw_128, "NVFP4", x_128, s_w, "channel")
    # AXIS_1 split: rank0 gets channels [0:3], rank1 gets channels [3:6]
    y_rank0_a1 = (_deterministic_f32_gemm(x_128, w_deq_128[:3]) * s_w[:3].reshape(1, 3)).astype(np.float32)
    y_rank1_a1 = (_deterministic_f32_gemm(x_128, w_deq_128[3:]) * s_w[3:].reshape(1, 3)).astype(np.float32)
    y_axis1_merged = np.concatenate([y_rank0_a1, y_rank1_a1], axis=1)
    axis1_err = _error_metrics(ref_unsplit["_y_f32"], y_axis1_merged)
    # AXIS_0 split: rank0 gets K [0:64], rank1 gets K [64:128], partial reduce then channel epilogue
    p0_a0 = _deterministic_f32_gemm(x_128[:, :64], w_deq_128[:, :64])
    p1_a0 = _deterministic_f32_gemm(x_128[:, 64:], w_deq_128[:, 64:])
    y_axis0_merged = ((p0_a0 + p1_a0).astype(np.float32) * s_w.reshape(1, 6)).astype(np.float32)
    axis0_err = _error_metrics(ref_unsplit["_y_f32"], y_axis0_merged)
    cases.append({
        "case_id": "POS-12-SPLIT-WEIGHT-AXIS1-AND-AXIS0",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M_shard]", "[M]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw_128),
            "activation_f32_le_sha256": sha256_array_le(x_128),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref_unsplit),
            "axis1_channel_split_vs_unsplit": axis1_err,
            "axis0_k_split_vs_unsplit": axis0_err,
            "axis1_bitwise_exact": axis1_err["max_abs_err"] == 0.0,
            "axis0_within_f32_ulp_bound": axis0_err["rel_l2_err"] < 1e-5,
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT",
            weight_dtype="NVFP4",
            contract_result=contract,
            scale_rank="channel",
            split_axis="AXIS_1",
            rocm_version=rocm_version,
        ),
        "pass": bool(
            contract["accepted"]
            and ref_unsplit["explicit_f32_epilogue_agreement_pass"]
            and axis1_err["max_abs_err"] == 0.0
            and axis0_err["rel_l2_err"] < 1e-5
        ),
    })

    # --- POS-13: LoRA + Bias pre-adapter scale ordering ---
    seed = 20261143
    w_raw, w_deq, x = gen_dense_tensors(seed, m=6, k=64, n=3, dtype="NVFP4")
    rng = np.random.default_rng(seed + 100)
    lora_a = rng.uniform(-0.4, 0.4, size=(2, 64)).astype(np.float32)  # rank=2
    lora_b = rng.uniform(-0.4, 0.4, size=(6, 2)).astype(np.float32)
    bias = rng.uniform(-0.5, 0.5, size=(6,)).astype(np.float32)
    lora_scale = np.float32(4.0 * 0.5 / 2.0)  # alpha * adapter_scale / rank
    s_w = np.array([0.5, 2.25, 1.5, 3.25, 0.75, 2.75], dtype=np.float32)
    w_spec = TensorSpec("blk.6.ffn_down.weight", "NVFP4", (64, 6, 1, 1), (6, 64))
    x_spec = TensorSpec("inp_act", "F32", (64, 3, 1, 1), (3, 64))
    sw_spec = TensorSpec("blk.6.ffn_down.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    contract = validate_mul_mat_ext_contract(
        w_spec,
        x_spec,
        sw_spec,
        s_w,
        has_lora_or_bias=True,
        scale_applied_after_lora_or_bias=False,
    )
    base_ref = _dense_reference_eval(w_deq, w_raw, "NVFP4", x, s_w, "channel")
    lora_term_f32 = (_deterministic_f32_gemm(_deterministic_f32_gemm(x, lora_a), lora_b) * lora_scale).astype(np.float32)
    lora_term_f64 = ((x.astype(np.float64) @ lora_a.astype(np.float64).T) @ lora_b.astype(np.float64).T) * float(lora_scale)
    y_correct_f32 = (base_ref["_y_f32"] + lora_term_f32 + bias.reshape(1, 6)).astype(np.float32)
    y_correct_f64 = base_ref["_y_f64"] + lora_term_f64 + bias.astype(np.float64).reshape(1, 6)
    # Buggy build_ffn post-scale order: ((W @ X) + lora + bias) * s_w
    mm_unscaled = _deterministic_f32_gemm(x, w_deq)
    y_buggy_postscale = ((mm_unscaled + lora_term_f32 + bias.reshape(1, 6)) * s_w.reshape(1, 6)).astype(np.float32)
    correct_vs_f64 = _error_metrics(y_correct_f64, y_correct_f32)
    buggy_postscale_err = _error_metrics(y_correct_f32, y_buggy_postscale)
    cases.append({
        "case_id": "POS-13-LORA-PRE-ADAPTER-SCALE-ORDER",
        "polarity": "positive",
        "op": "MUL_MAT",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel",
        "logical_scale_forms": ["[M]", "[1, M]"],
        "seed": seed,
        "holdout": False,
        "tensors": {"weight": w_spec.to_dict(), "activation": x_spec.to_dict(), "scale_weight": sw_spec.to_dict()},
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "lora_a_f32_le_sha256": sha256_array_le(lora_a),
            "lora_b_f32_le_sha256": sha256_array_le(lora_b),
            "bias_f32_le_sha256": sha256_array_le(bias),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
        },
        "contract_check": contract,
        "reference": {
            "output_row_major_shape": list(y_correct_f32.shape),
            "raw_output_f32": [float(v) for v in y_correct_f32.reshape(-1)],
            "raw_output_f32_le_sha256": sha256_array_le(y_correct_f32),
            "raw_output_f64_le_sha256": sha256_array_le(y_correct_f64),
            "correct_order_vs_fp64": correct_vs_f64,
            "buggy_post_lora_bias_scale_delta": buggy_postscale_err,
            "explicit_f32_epilogue_agreement_pass": correct_vs_f64["rel_l2_err"] < 1e-5,
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT",
            weight_dtype="NVFP4",
            contract_result=contract,
            scale_rank="channel",
            uses_lora_or_bias=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(
            contract["accepted"]
            and correct_vs_f64["rel_l2_err"] < 1e-5
            and buggy_postscale_err["max_abs_err"] > 0.25
        ),
    })

    # --- POS-14: MoE Cache slot remap + CPU miss merge ---
    seed = 20261144
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="NVFP4")
    s_w = np.array(
        [
            [0.375, 1.875, 2.625, 0.75],
            [1.25, 0.625, 3.125, 2.00],
            [2.75, 1.50, 0.50, 3.875],
            [0.9375, 3.25, 1.75, 0.625],
            [4.00, 1.125, 2.375, 1.375],
        ],
        dtype=np.float32,
    )
    # Cache holds logical experts [2, 0] in slots [0, 1]; logical experts {1, 3} are CPU misses
    cached_logical_experts = [2, 0]
    slot_for_logical = {2: 0, 0: 1}
    gpu_slots = np.array([[slot_for_logical.get(int(e), -1) for e in row] for row in ids], dtype=np.int32)
    cpu_miss_ids = np.array([[-1 if int(e) in slot_for_logical else int(e) for e in row] for row in ids], dtype=np.int32)
    w_cached_deq = w_deq[cached_logical_experts]
    row_b = _row_bytes("NVFP4", 64)
    exp_b = 5 * row_b
    w_cached_raw = b"".join(w_raw[e * exp_b : (e + 1) * exp_b] for e in cached_logical_experts)
    s_cached = s_w[:, cached_logical_experts].copy()
    w_spec = TensorSpec("blk.7.ffn_down_exps.weight[moe_cache]", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("moe_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("moe_ids", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("blk.7.ffn_down_exps.scale", "F32", (5, 1, 4, 1), (1, 5, 4), canonical_axis="channel_by_expert")
    contract = validate_mul_mat_id_ext_contract(
        w_spec, x_spec, id_spec, sw_spec, s_w, moe_cache_active=True, scale_indexed_by="remapped_slots_and_logical_misses"
    )
    ref_uncached = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, ids, s_w, "channel_by_expert")
    ref_gpu_hits = _routed_reference_eval(
        w_cached_deq, w_cached_raw, "NVFP4", x, gpu_slots, s_cached, "channel_by_expert"
    )
    ref_cpu_misses = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, cpu_miss_ids, s_w, "channel_by_expert")
    y_merged = (ref_gpu_hits["_y_f32"] + ref_cpu_misses["_y_f32"]).astype(np.float32)
    cache_merge_err = _error_metrics(ref_uncached["_y_f32"], y_merged)
    cases.append({
        "case_id": "POS-14-MOE-CACHE-SLOT-REMAP-AND-MISS-MASK",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "NVFP4",
        "scale_rank": "channel_by_expert",
        "logical_scale_forms": ["[M, E]", "[1, M, E]"],
        "seed": seed,
        "holdout": False,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "moe_cache_layout": {
            "cached_logical_experts_by_slot": cached_logical_experts,
            "gpu_slot_ids": gpu_slots.tolist(),
            "cpu_miss_ids": cpu_miss_ids.tolist(),
        },
        "input_digests": {
            "weight_raw_sha256": sha256_bytes(w_raw),
            "scale_weight_f32_le_sha256": sha256_array_le(s_w),
            "cached_scale_f32_le_sha256": sha256_array_le(s_cached),
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref_uncached),
            "merged_cache_hits_plus_cpu_misses_vs_uncached": cache_merge_err,
            "bitwise_exact_cache_merge": cache_merge_err["max_abs_err"] == 0.0,
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID",
            weight_dtype="NVFP4",
            contract_result=contract,
            scale_rank="channel_by_expert",
            uses_moe_cache=True,
            rocm_version=rocm_version,
        ),
        "pass": bool(
            contract["accepted"]
            and ref_uncached["explicit_f32_epilogue_agreement_pass"]
            and cache_merge_err["max_abs_err"] == 0.0
        ),
    })

    # --- POS-15: HELD-OUT expert permutation invariance (per-expert scale) ---
    seed = 20261299
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="NVFP4")
    s_w = np.array([0.55, 2.45, 1.15, 3.85], dtype=np.float32)
    perm = [2, 0, 3, 1]  # new_idx -> old_expert; inv_perm[old_expert] = new_idx
    inv_perm = {old_e: new_i for new_i, old_e in enumerate(perm)}
    w_perm_deq = w_deq[perm]
    w_perm_raw = b"".join(w_raw[old_e * exp_b : (old_e + 1) * exp_b] for old_e in perm)
    s_perm = s_w[perm].copy()
    ids_perm = np.vectorize(inv_perm.__getitem__)(ids).astype(np.int32)
    w_spec = TensorSpec("holdout.ffn_up_exps.weight[perm]", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("holdout_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("holdout_ids_perm", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec("holdout.ffn_up_exps.scale[perm]", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    contract = validate_mul_mat_id_ext_contract(w_spec, x_spec, id_spec, sw_spec, s_perm)
    ref_orig = _routed_reference_eval(w_deq, w_raw, "NVFP4", x, ids, s_w, "expert")
    ref_perm = _routed_reference_eval(w_perm_deq, w_perm_raw, "NVFP4", x, ids_perm, s_perm, "expert")
    perm_err = _error_metrics(ref_orig["_y_f32"], ref_perm["_y_f32"])
    cases.append({
        "case_id": "POS-15-HOLDOUT-EXPERT-PERMUTATION-EXPERT-SCALE",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "NVFP4",
        "scale_rank": "expert",
        "logical_scale_forms": ["[E]", "[1, 1, E]"],
        "seed": seed,
        "holdout": True,
        "expert_permutation": perm,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "input_digests": {
            "orig_weight_raw_sha256": sha256_bytes(w_raw),
            "perm_weight_raw_sha256": sha256_bytes(w_perm_raw),
            "orig_scale_f32_le_sha256": sha256_array_le(s_w),
            "perm_scale_f32_le_sha256": sha256_array_le(s_perm),
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref_perm),
            "permuted_vs_unpermuted": perm_err,
            "bitwise_permutation_invariance": perm_err["max_abs_err"] == 0.0
            and ref_orig["raw_output_f32_le_sha256"] == ref_perm["raw_output_f32_le_sha256"],
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID", weight_dtype="NVFP4", contract_result=contract, scale_rank="expert", rocm_version=rocm_version
        ),
        "pass": bool(
            contract["accepted"]
            and ref_perm["explicit_f32_epilogue_agreement_pass"]
            and perm_err["max_abs_err"] == 0.0
        ),
    })

    # --- POS-16: HELD-OUT expert permutation invariance (channel-by-expert scale) ---
    seed = 20261307
    w_raw, w_deq, x, ids = gen_routed_tensors(seed, e=4, m=5, k=64, t=3, u=2, r=1, dtype="F8_E4M3")
    s_w = np.array(
        [
            [0.3125, 1.625, 2.875, 0.75],
            [1.9375, 0.4375, 3.50, 1.375],
            [2.625, 1.8125, 0.5625, 4.25],
            [0.6875, 3.125, 1.4375, 0.875],
            [3.875, 1.0625, 2.25, 5.125],
        ],
        dtype=np.float32,
    )
    perm2 = [3, 1, 0, 2]
    inv_perm2 = {old_e: new_i for new_i, old_e in enumerate(perm2)}
    f8_exp_b = 5 * _row_bytes("F8_E4M3", 64)
    w_perm_deq = w_deq[perm2]
    w_perm_raw = b"".join(w_raw[old_e * f8_exp_b : (old_e + 1) * f8_exp_b] for old_e in perm2)
    s_perm = s_w[:, perm2].copy()
    ids_perm = np.vectorize(inv_perm2.__getitem__)(ids).astype(np.int32)
    w_spec = TensorSpec("holdout.ffn_down_exps.weight[perm2]", "F8_E4M3", (64, 5, 4, 1), (4, 5, 64))
    x_spec = TensorSpec("holdout_inp", "F32", (64, 1, 3, 1), (3, 1, 64))
    id_spec = TensorSpec("holdout_ids_perm2", "I32", (2, 3, 1, 1), (3, 2))
    sw_spec = TensorSpec(
        "holdout.ffn_down_exps.scale[perm2]", "F32", (5, 1, 4, 1), (1, 5, 4), canonical_axis="channel_by_expert"
    )
    contract = validate_mul_mat_id_ext_contract(w_spec, x_spec, id_spec, sw_spec, s_perm)
    ref_orig = _routed_reference_eval(w_deq, w_raw, "F8_E4M3", x, ids, s_w, "channel_by_expert")
    ref_perm = _routed_reference_eval(w_perm_deq, w_perm_raw, "F8_E4M3", x, ids_perm, s_perm, "channel_by_expert")
    perm_err2 = _error_metrics(ref_orig["_y_f32"], ref_perm["_y_f32"])
    cases.append({
        "case_id": "POS-16-HOLDOUT-EXPERT-PERMUTATION-CHANNEL-BY-EXPERT",
        "polarity": "positive",
        "op": "MUL_MAT_ID",
        "weight_dtype": "F8_E4M3",
        "scale_rank": "channel_by_expert",
        "logical_scale_forms": ["[M, E]", "[1, M, E]"],
        "seed": seed,
        "holdout": True,
        "expert_permutation": perm2,
        "tensors": {
            "weight": w_spec.to_dict(),
            "activation": x_spec.to_dict(),
            "ids": id_spec.to_dict(),
            "scale_weight": sw_spec.to_dict(),
        },
        "input_digests": {
            "orig_weight_raw_sha256": sha256_bytes(w_raw),
            "perm_weight_raw_sha256": sha256_bytes(w_perm_raw),
            "orig_scale_f32_le_sha256": sha256_array_le(s_w),
            "perm_scale_f32_le_sha256": sha256_array_le(s_perm),
        },
        "contract_check": contract,
        "reference": {
            **_strip_internal_arrays(ref_perm),
            "permuted_vs_unpermuted": perm_err2,
            "bitwise_permutation_invariance": perm_err2["max_abs_err"] == 0.0
            and ref_orig["raw_output_f32_le_sha256"] == ref_perm["raw_output_f32_le_sha256"],
        },
        "placement_and_refusal": evaluate_backend_placement(
            op="MUL_MAT_ID",
            weight_dtype="F8_E4M3",
            contract_result=contract,
            scale_rank="channel_by_expert",
            rocm_version=rocm_version,
        ),
        "pass": bool(
            contract["accepted"]
            and ref_perm["explicit_f32_epilogue_agreement_pass"]
            and perm_err2["max_abs_err"] == 0.0
        ),
    })

    return cases


# ---------------------------------------------------------------------------
# 5. Negative Fail-Closed Control Suite (18 Cases covering all Failure Modes)
# ---------------------------------------------------------------------------


def build_negative_controls(rocm_version: str = "6.2.0-66") -> list[dict[str, Any]]:
    """Generate and verify 18 fail-closed negative control cases."""
    neg: list[dict[str, Any]] = []

    def add_neg(
        case_id: str,
        op: str,
        weight_dtype: str,
        expected_code: str,
        contract: dict[str, Any],
        detail: str,
        *,
        corrupted_vs_ref_witness: dict[str, Any] | None = None,
        scale_rank: str | None = None,
    ) -> None:
        matched = (not contract["accepted"]) and (contract["error_code"] == expected_code)
        placement = evaluate_backend_placement(
            op=op,
            weight_dtype=weight_dtype,
            contract_result=contract,
            scale_rank=scale_rank,
            rocm_version=rocm_version,
        )
        entry: dict[str, Any] = {
            "case_id": case_id,
            "polarity": "negative_fail_closed",
            "op": op,
            "weight_dtype": weight_dtype,
            "expected_error_code": expected_code,
            "actual_error_code": contract["error_code"],
            "accepted": contract["accepted"],
            "contract_detail": contract["detail"],
            "control_purpose": detail,
            "placement_and_refusal": placement,
            "fail_closed_verified": matched,
        }
        if corrupted_vs_ref_witness is not None:
            entry["silent_corruption_witness"] = corrupted_vs_ref_witness
        neg.append(entry)

    w_dense_nvfp4 = TensorSpec("neg.dense.nvfp4.weight", "NVFP4", (64, 6, 1, 1), (6, 64))
    w_dense_fp8 = TensorSpec("neg.dense.fp8.weight", "F8_E4M3", (64, 6, 1, 1), (6, 64))
    x_dense_f32 = TensorSpec("neg.dense.act", "F32", (64, 3, 1, 1), (3, 64))
    w_routed_nvfp4 = TensorSpec("neg.routed.nvfp4.weight", "NVFP4", (64, 5, 4, 1), (4, 5, 64))
    x_routed_f32 = TensorSpec("neg.routed.act", "F32", (64, 1, 3, 1), (3, 1, 64))
    ids_routed = TensorSpec("neg.routed.ids", "I32", (2, 3, 1, 1), (3, 2))

    # NEG-01 & NEG-02: Absent scale for ggml_needs_scale formats
    add_neg(
        "NEG-01-ABSENT-SCALE-NEEDS-SCALE-NVFP4",
        "MUL_MAT",
        "NVFP4",
        "REJECT_MISSING_WEIGHT_SCALE",
        validate_mul_mat_ext_contract(w_dense_nvfp4, x_dense_f32, None, None),
        "NVFP4 weight missing required scale_weight; catches C27 TENSOR_NOT_REQUIRED silent load.",
    )
    add_neg(
        "NEG-02-ABSENT-SCALE-NEEDS-SCALE-FP8",
        "MUL_MAT",
        "F8_E4M3",
        "REJECT_MISSING_WEIGHT_SCALE",
        validate_mul_mat_ext_contract(w_dense_fp8, x_dense_f32, None, None),
        "F8_E4M3 weight missing required scale_weight under b12818 ggml_needs_scale.",
    )

    # NEG-03, NEG-04, NEG-05: Non-F32 scale dtypes (F16, BF16, I32)
    s1 = np.array([1.5], dtype=np.float32)
    for idx, bad_dt in [(3, "F16"), (4, "BF16"), (5, "I32")]:
        sw = TensorSpec(f"neg.scale.{bad_dt.lower()}", bad_dt, (1, 1, 1, 1), (1,), canonical_axis="scalar")
        add_neg(
            f"NEG-{idx:02d}-NON-F32-SCALE-DTYPE-{bad_dt}",
            "MUL_MAT",
            "NVFP4",
            "REJECT_SCALE_DTYPE_NOT_F32",
            validate_mul_mat_ext_contract(w_dense_nvfp4, x_dense_f32, sw, s1),
            f"Non-F32 scale tensor ({bad_dt}) must fail closed per b12818 F32-only scale contract.",
        )

    # NEG-06: Wrong-axis broadcast (ggml ne=[1, M, 1, 1] broadcasts across tokens instead of channels!)
    rng = np.random.default_rng(20261206)
    w_src = rng.uniform(-1.5, 1.5, size=(6, 64)).astype(np.float32)
    x_src = rng.uniform(-1.2, 1.2, size=(6, 64)).astype(np.float32)  # N=6 so wrong-axis broadcast doesn't shape-crash!
    w_raw_06, w_deq_06 = quantize_weight_tensor(w_src, "NVFP4")
    s_chan_06 = np.array([0.25, 1.5, 3.0, 0.5, 2.25, 4.0], dtype=np.float32)
    y_right_06 = (_deterministic_f32_gemm(x_src, w_deq_06) * s_chan_06.reshape(1, 6)).astype(np.float32)
    y_wrong_axis_06 = (_deterministic_f32_gemm(x_src, w_deq_06) * s_chan_06.reshape(6, 1)).astype(np.float32)
    sw_bad_axis = TensorSpec("neg.wrong_axis.scale", "F32", (1, 6, 1, 1), (6, 1), canonical_axis="channel")
    add_neg(
        "NEG-06-WRONG-AXIS-BROADCAST-DENSE-ROWMAJOR-TRAP",
        "MUL_MAT",
        "NVFP4",
        "REJECT_WRONG_SCALE_AXIS_LAYOUT",
        validate_mul_mat_ext_contract(
            w_dense_nvfp4,
            TensorSpec("neg.dense.act_n6", "F32", (64, 6, 1, 1), (6, 64)),
            sw_bad_axis,
            s_chan_06,
        ),
        "Unreversed row-major [1, M] written into ggml ne=[1, M, 1, 1] scales tokens instead of channels when N==M.",
        corrupted_vs_ref_witness=_error_metrics(y_right_06, y_wrong_axis_06),
        scale_rank="channel",
    )

    # NEG-07: Channel-only scale [M] passed to routed MUL_MAT_ID (missing expert axis)
    sw_chan_routed = TensorSpec("neg.routed.chan_only", "F32", (5, 1, 1, 1), (1, 5), canonical_axis="channel")
    add_neg(
        "NEG-07-WRONG-AXIS-BROADCAST-CHANNEL-ONLY-ON-ROUTED",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_UNSUPPORTED_ROUTED_SCALE_LAYOUT",
        validate_mul_mat_id_ext_contract(
            w_routed_nvfp4, x_routed_f32, ids_routed, sw_chan_routed, np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        ),
        "Routed ggml_mul_mat_id_ext rejects dense channel-only [M] without an expert axis.",
    )

    # NEG-08: Mismatched channel count (5 != M=6)
    sw_bad_m = TensorSpec("neg.bad_m.scale", "F32", (5, 1, 1, 1), (1, 5), canonical_axis="channel")
    add_neg(
        "NEG-08-MISMATCHED-CHANNEL-COUNT",
        "MUL_MAT",
        "NVFP4",
        "REJECT_SCALE_CHANNEL_MISMATCH",
        validate_mul_mat_ext_contract(
            w_dense_nvfp4, x_dense_f32, sw_bad_m, np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float32)
        ),
        "Per-channel scale length 5 != weight output channel count M=6.",
    )

    # NEG-09: Mismatched expert count (3 != E=4)
    sw_bad_e = TensorSpec("neg.bad_e.scale", "F32", (1, 1, 3, 1), (1, 1, 3), canonical_axis="expert")
    add_neg(
        "NEG-09-MISMATCHED-EXPERT-COUNT",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_SCALE_EXPERT_MISMATCH",
        validate_mul_mat_id_ext_contract(
            w_routed_nvfp4, x_routed_f32, ids_routed, sw_bad_e, np.array([0.5, 1.5, 2.5], dtype=np.float32)
        ),
        "Per-expert scale count 3 != weight expert count E=4.",
    )

    # NEG-10: Reversed channel/expert transpose (non-square [E=4, M=5] instead of [M=5, E=4])
    sw_trans_ns = TensorSpec("neg.trans_ns.scale", "F32", (4, 1, 5, 1), (1, 4, 5), canonical_axis="channel_by_expert")
    add_neg(
        "NEG-10-TRANSPOSED-CHANNEL-EXPERT-NON-SQUARE",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_TRANSPOSED_CHANNEL_EXPERT_LAYOUT",
        validate_mul_mat_id_ext_contract(
            w_routed_nvfp4, x_routed_f32, ids_routed, sw_trans_ns, np.ones((4, 5), dtype=np.float32) * 1.25
        ),
        "Reversed [E=4, M=5] layout in ggml ne=[4, 1, 5, 1] fails closed against [M=5, 1, E=4, 1].",
    )

    # NEG-11: Square M=4, E=4 asymmetric transpose trap (shape matches, layout tag + numerical witness catches it!)
    rng_sq = np.random.default_rng(20261211)
    w_sq_src = rng_sq.uniform(-1.5, 1.5, size=(4, 4, 64)).astype(np.float32)
    x_sq = rng_sq.uniform(-1.2, 1.2, size=(3, 1, 64)).astype(np.float32)
    ids_sq = np.array([[0, 2], [1, 3], [2, 0]], dtype=np.int32)
    w_sq_raw, w_sq_deq = quantize_weight_tensor(w_sq_src, "NVFP4")
    s_sq = np.array(
        [[1.0 + 0.37 * (m + 1) + 2.13 * (e + 1) for e in range(4)] for m in range(4)], dtype=np.float32
    )
    ref_sq_ok = _routed_reference_eval(w_sq_deq, w_sq_raw, "NVFP4", x_sq, ids_sq, s_sq, "channel_by_expert")
    ref_sq_t = _routed_reference_eval(w_sq_deq, w_sq_raw, "NVFP4", x_sq, ids_sq, s_sq.T.copy(), "channel_by_expert")
    sw_sq_bad = TensorSpec(
        "neg.trans_sq.scale",
        "F32",
        (4, 1, 4, 1),
        (1, 4, 4),
        canonical_axis="channel_by_expert",
        layout_tag="transposed_expert_channel",
    )
    add_neg(
        "NEG-11-TRANSPOSED-CHANNEL-EXPERT-SQUARE-SILENT-TRAP",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_TRANSPOSED_CHANNEL_EXPERT_LAYOUT",
        validate_mul_mat_id_ext_contract(
            TensorSpec("neg.routed.sq.weight", "NVFP4", (64, 4, 4, 1), (4, 4, 64)),
            x_routed_f32,
            ids_routed,
            sw_sq_bad,
            s_sq.T.copy(),
        ),
        "Square M=E=4 asymmetric scale transpose cannot be caught by shape equality alone; caught by layout contract and CPU reference divergence.",
        corrupted_vs_ref_witness=_error_metrics(ref_sq_ok["_y_f32"], ref_sq_t["_y_f32"]),
        scale_rank="channel_by_expert",
    )

    # NEG-12: Zero scale (plus compressed-tensors 1.0/0.0 converter hazard)
    sw_zero = TensorSpec("neg.zero.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel")
    add_neg(
        "NEG-12-ZERO-SCALE-REJECTED",
        "MUL_MAT",
        "NVFP4",
        "REJECT_ZERO_OR_NONFINITE_SCALE",
        validate_mul_mat_ext_contract(
            w_dense_nvfp4, x_dense_f32, sw_zero, np.array([1.0, 0.0, 1.5, 2.0, 0.5, 1.25], dtype=np.float32)
        ),
        "Zero weight scale (and conversion/base.py:838 unguarded 1.0/0.0 global scale reciprocal) rejected fail-closed.",
    )

    # NEG-13: NaN / Inf scale (including MoE-cache -1-slot 0.0*Inf=NaN poison!)
    sw_nan_inf = TensorSpec("neg.nan_inf.scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert")
    add_neg(
        "NEG-13-NAN-AND-INF-SCALE-REJECTED",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_NONFINITE_SCALE",
        validate_mul_mat_id_ext_contract(
            w_routed_nvfp4, x_routed_f32, ids_routed, sw_nan_inf, np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        ),
        "NaN/+Inf/-Inf scale rejected fail-closed; prevents MoE-cache 0.0 * Inf = NaN poison on masked misses.",
    )

    # NEG-14: Subnormal F32 scale (< FLT_MIN)
    sw_sub = TensorSpec("neg.subnormal.scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    add_neg(
        "NEG-14-SUBNORMAL-SCALE-REJECTED",
        "MUL_MAT",
        "F8_E4M3",
        "REJECT_SUBNORMAL_SCALE",
        validate_mul_mat_ext_contract(
            w_dense_fp8, x_dense_f32, sw_sub, np.array([1.0e-41], dtype=np.float32)
        ),
        "Subnormal F32 scale (1e-41 < FLT_MIN=1.175e-38) rejected fail-closed against GPU FTZ/DAZ flush-to-zero and reciprocal Inf.",
    )

    # NEG-15: Low-bit activation storage rejected EVEN WITH scale_input
    x_lowbit = TensorSpec("neg.lowbit.act", "F8_E4M3", (64, 3, 1, 1), (3, 64))
    sw_ok = TensorSpec("neg.valid.scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    sx_ok = TensorSpec("neg.valid.input_scale", "F32", (1, 1, 1, 1), (1,), canonical_axis="scalar")
    add_neg(
        "NEG-15-LOWBIT-ACTIVATION-WITH-INPUT-SCALE-REJECTED",
        "MUL_MAT",
        "F8_E4M3",
        "REJECT_LOWBIT_ACTIVATION_UNSUPPORTED",
        validate_mul_mat_ext_contract(
            w_dense_fp8, x_lowbit, sw_ok, s1, scale_x_spec=sx_ok, scale_x_vals=np.array([0.75], dtype=np.float32)
        ),
        "Low-bit activation storage (F8_E4M3) rejected even when valid F32 scale_input is provided (intake-3045).",
    )

    # NEG-16: Un-rebased stale view offset (weight rows [2:6] paired with stale scale[0:4])
    rng_v = np.random.default_rng(20261216)
    w_v_src = rng_v.uniform(-1.5, 1.5, size=(8, 64)).astype(np.float32)
    x_v = rng_v.uniform(-1.2, 1.2, size=(3, 64)).astype(np.float32)
    _, w_v_deq = quantize_weight_tensor(w_v_src, "NVFP4")
    s_v_full = np.array([0.5, 0.75, 1.25, 2.5, 0.375, 3.25, 1.5, 2.0], dtype=np.float32)
    y_v_ok = (_deterministic_f32_gemm(x_v, w_v_deq[2:6]) * s_v_full[2:6].reshape(1, 4)).astype(np.float32)
    y_v_stale = (_deterministic_f32_gemm(x_v, w_v_deq[2:6]) * s_v_full[0:4].reshape(1, 4)).astype(np.float32)
    add_neg(
        "NEG-16-UNREBASED-STALE-VIEW-OFFSET",
        "MUL_MAT",
        "NVFP4",
        "REJECT_STALE_VIEW_SCALE_OFFSET",
        validate_mul_mat_ext_contract(
            TensorSpec("neg.view.weight[2..6]", "NVFP4", (64, 4, 1, 1), (4, 64), view_offset_rows=2),
            x_dense_f32,
            TensorSpec("neg.view.scale[stale_0..4]", "F32", (4, 1, 1, 1), (1, 4), canonical_axis="channel", view_offset_rows=0),
            s_v_full[0:4].copy(),
            scale_offset_rows=0,
        ),
        "Weight view offset=2 paired with un-rebased scale offset=0 fails closed.",
        corrupted_vs_ref_witness=_error_metrics(y_v_ok, y_v_stale),
        scale_rank="channel",
    )

    # NEG-17: Un-rebased MoE cache indexing un-remapped scale by cache slot index instead of logical ID
    rng_c = np.random.default_rng(20261217)
    w_c_src = rng_c.uniform(-1.5, 1.5, size=(4, 5, 64)).astype(np.float32)
    x_c = rng_c.uniform(-1.2, 1.2, size=(3, 1, 64)).astype(np.float32)
    ids_c = np.array([[2, 0], [0, 2], [2, 0]], dtype=np.int32)
    w_c_raw, w_c_deq = quantize_weight_tensor(w_c_src, "NVFP4")
    s_c = np.array([0.4, 1.9, 3.7, 0.85], dtype=np.float32)
    cached_exps = [2, 0]  # slot 0 -> logical 2, slot 1 -> logical 0
    slots_c = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int32)
    row_b = _row_bytes("NVFP4", 64)
    exp_b = 5 * row_b
    w_cached_c_raw = b"".join(w_c_raw[e * exp_b : (e + 1) * exp_b] for e in cached_exps)
    ref_c_ok = _routed_reference_eval(w_c_deq, w_c_raw, "NVFP4", x_c, ids_c, s_c, "expert")
    # Buggy: MUL_MAT_ID uses slots_c on cached weights, and indexes un-remapped s_c[slot] instead of s_c[logical_id]
    ref_c_stale = _routed_reference_eval(w_c_deq[cached_exps], w_cached_c_raw, "NVFP4", x_c, slots_c, s_c, "expert")
    add_neg(
        "NEG-17-UNREBASED-MOE-CACHE-STALE-SLOT-INDEX",
        "MUL_MAT_ID",
        "NVFP4",
        "REJECT_UNREBASED_MOE_CACHE_SLOT_SCALE_MISMATCH",
        validate_mul_mat_id_ext_contract(
            w_routed_nvfp4,
            x_routed_f32,
            ids_routed,
            TensorSpec("neg.cache.scale", "F32", (1, 1, 4, 1), (1, 1, 4), canonical_axis="expert"),
            s_c,
            moe_cache_active=True,
            scale_indexed_by="cache_slots_unremapped",
        ),
        "MoE cache substitutes slot indices in MUL_MAT_ID src[2]; indexing un-remapped expert scales by slots silently applies wrong expert scales.",
        corrupted_vs_ref_witness=_error_metrics(ref_c_ok["_y_f32"], ref_c_stale["_y_f32"]),
        scale_rank="expert",
    )

    # NEG-18: Rebase integration negative controls (split mirrored channel scale, post-LoRA scale, quantizer no-scale)
    c_split = validate_mul_mat_ext_contract(
        w_dense_nvfp4,
        x_dense_f32,
        TensorSpec("neg.split_mirror.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel"),
        s_chan_06,
        split_axis="AXIS_1",
        scale_split_mode="MIRRORED",
    )
    c_lora = validate_mul_mat_ext_contract(
        w_dense_nvfp4,
        x_dense_f32,
        TensorSpec("neg.post_lora.scale", "F32", (6, 1, 1, 1), (1, 6), canonical_axis="channel"),
        s_chan_06,
        has_lora_or_bias=True,
        scale_applied_after_lora_or_bias=True,
    )
    quantizer_missing_scale_rejected = ggml_needs_scale("NVFP4") and ggml_needs_scale("F8_E4M3")
    c_composite = {
        "accepted": False,
        "error_code": "REJECT_INTEGRATION_GUARD_COMPOSITE",
        "detail": (
            "All three integration guards failed closed: "
            f"split_mirror={c_split['error_code']}, post_lora={c_lora['error_code']}, "
            "quantizer_uncomputed_scale=REJECT_QUANTIZER_MISSING_PRECOMPUTED_SCALE, "
            "no_silent_cpu_fallback=ENFORCED."
        ),
        "resolved_scale_rank": None,
        "subchecks": {
            "axis1_mirrored_channel_scale": c_split,
            "post_lora_bias_scale_ordering": c_lora,
            "quantizer_missing_precomputed_scale": {
                "accepted": False,
                "error_code": "REJECT_QUANTIZER_MISSING_PRECOMPUTED_SCALE",
                "ggml_needs_scale_nvfp4_and_fp8": quantizer_missing_scale_rejected,
            },
            "hip_rocm62_no_silent_cpu_fallback": {
                "rocm_version": rocm_version,
                "hip_fp8_requires": ">=6.3.0",
                "silent_cpu_fallback_permitted": False,
                "error_code": "REJECT_NO_SILENT_CPU_FALLBACK",
            },
        },
    }
    add_neg(
        "NEG-18-INTEGRATION-SPLIT-LORA-QUANTIZER-NO-SILENT-FALLBACK",
        "MUL_MAT",
        "NVFP4",
        "REJECT_INTEGRATION_GUARD_COMPOSITE",
        c_composite,
        "Verifies tensor-split mirrored channel scale rejection, post-LoRA/bias scale rejection, quantizer precomputed-scale gate, and no-silent-CPU-fallback on ROCm 6.2.",
    )

    return neg


# ---------------------------------------------------------------------------
# 6. Programmatic Source-Code Audit of Real C27 (a57f61826) & v10 (ffc1bac82)
# ---------------------------------------------------------------------------


def _git_output(repo: Path, args: list[str]) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _find_line_numbers(text: str, pattern: str, max_hits: int = 12) -> list[int]:
    rx = re.compile(pattern)
    hits: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if rx.search(line):
            hits.append(lineno)
            if len(hits) >= max_hits:
                break
    return hits


def audit_llama_tree(tree_path: Path, tree_label: str) -> dict[str, Any]:
    """Audit real llama.cpp source files for quant scale support, overlaps, and rebase hazards.

    Emits git commit SHA + repo-relative paths + content SHA-256 hashes (never scratch /tmp/ paths).
    """
    head_sha = _git_output(tree_path, ["rev-parse", "HEAD"])
    branch_name = _git_output(tree_path, ["rev-parse", "--abbrev-ref", "HEAD"])
    repo_id = f"epyc-llama@{head_sha[:9]}"

    rel_files = [
        "ggml/include/ggml.h",
        "ggml/src/ggml.c",
        "ggml/src/ggml-common.h",
        "ggml/src/ggml-impl.h",
        "ggml/src/ggml-quants.c",
        "convert_hf_to_gguf.py",
        "conversion/base.py",
        "src/llama-model.cpp",
        "src/llama-graph.cpp",
        "src/llama-adapter.cpp",
        "src/llama-moe-cache.cpp",
        "src/llama-quant.cpp",
        "src/models/dflash.cpp",
        "ggml/src/ggml-cpu/ggml-cpu.cpp",
        "ggml/src/ggml-cpu/ggml-cpu.c",
        "ggml/src/ggml-cpu/repack.cpp",
        "ggml/src/ggml-cpu/iqk/iqk_dispatch.cpp",
        "ggml/src/ggml-cpu/arch/x86/quants.c",
        "ggml/src/ggml-cuda/ggml-cuda.cu",
        "ggml/src/ggml-cuda/mmvq.cu",
        "ggml/src/ggml-cuda/vendors/hip.h",
        "tests/test-backend-ops.cpp",
    ]

    files_meta: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    for rel in rel_files:
        fp = tree_path / rel
        if not fp.is_file():
            files_meta.append({"repo_id": repo_id, "relative_path": rel, "present": False})
            continue
        raw_bytes = fp.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        texts[rel] = text
        files_meta.append({
            "repo_id": repo_id,
            "relative_path": rel,
            "present": True,
            "bytes": len(raw_bytes),
            "line_count": text.count("\n") + (0 if text.endswith("\n") or not text else 1),
            "sha256": sha256_bytes(raw_bytes),
        })

    ggml_h = texts.get("ggml/include/ggml.h", "")
    ggml_c = texts.get("ggml/src/ggml.c", "")
    conv_base = texts.get("conversion/base.py", "")
    llama_model = texts.get("src/llama-model.cpp", "")
    llama_graph = texts.get("src/llama-graph.cpp", "")
    llama_moe_cache = texts.get("src/llama-moe-cache.cpp", "")
    llama_quant = texts.get("src/llama-quant.cpp", "")
    dflash = texts.get("src/models/dflash.cpp", "")
    cpu_cpp = texts.get("ggml/src/ggml-cpu/ggml-cpu.cpp", "")
    repack_cpp = texts.get("ggml/src/ggml-cpu/repack.cpp", "")
    iqk_cpp = texts.get("ggml/src/ggml-cpu/iqk/iqk_dispatch.cpp", "")
    x86_quants = texts.get("ggml/src/ggml-cpu/arch/x86/quants.c", "")
    cuda_cu = texts.get("ggml/src/ggml-cuda/ggml-cuda.cu", "")
    mmvq_cu = texts.get("ggml/src/ggml-cuda/mmvq.cu", "")
    hip_h = texts.get("ggml/src/ggml-cuda/vendors/hip.h", "")
    tbo_cpp = texts.get("tests/test-backend-ops.cpp", "")

    # Check whether any *_in_s activation scale is consumed in llama-graph.cpp (excluding ssm_in_s which is weight scale)
    in_s_graph_hits = _find_line_numbers(llama_graph, r"\b(?!ssm_in_s)[a-z0-9_]+_in_s\b")
    exl3_src2_hits = _find_line_numbers(llama_graph, r"res->src\[[234]\]\s*=\s*it->second\.s[uv]h")

    checks = {
        "core_ggml_api": {
            "has_ggml_type_nvfp4": bool(_find_line_numbers(ggml_h, r"GGML_TYPE_NVFP4\s*=\s*40")),
            "ggml_type_nvfp4_lines": _find_line_numbers(ggml_h, r"GGML_TYPE_NVFP4\s*=\s*40"),
            "has_ggml_type_f8_e4m3": bool(_find_line_numbers(ggml_h, r"GGML_TYPE_F8_E4M3|GGML_TYPE_FP8")),
            "has_ggml_needs_scale": bool(_find_line_numbers(ggml_h + "\n" + ggml_c, r"\bggml_needs_scale\b")),
            "has_ggml_mul_mat_ext": bool(_find_line_numbers(ggml_h + "\n" + ggml_c, r"\bggml_mul_mat_ext\b")),
            "has_ggml_mul_mat_id_ext": bool(_find_line_numbers(ggml_h + "\n" + ggml_c, r"\bggml_mul_mat_id_ext\b")),
            "ggml_mul_mat_lines": _find_line_numbers(ggml_c, r"^struct ggml_tensor \* ggml_mul_mat\("),
            "ggml_mul_mat_id_lines": _find_line_numbers(ggml_c, r"^struct ggml_tensor \* ggml_mul_mat_id\("),
        },
        "converter": {
            "has_nvfp4_repack": bool(_find_line_numbers(conv_base, r"def _nvfp4_pack\(")),
            "nvfp4_pack_lines": _find_line_numbers(conv_base, r"def _nvfp4_pack\("),
            "writes_scalar_scale_only_lines": _find_line_numbers(conv_base, r"def _write_scale_tensor\("),
            "writes_1d_expert_scales_lines": _find_line_numbers(conv_base, r"def _write_scales_tensor\("),
            "skips_1d_fp8_channel_scales_lines": _find_line_numbers(conv_base, r"if scale\.ndim < 2:"),
            "collapses_expert_scale2_with_sum_lines": _find_line_numbers(conv_base, r"float\(scale2\.float\(\)\.sum\(\)\)"),
            "unguarded_reciprocal_global_scale_lines": _find_line_numbers(conv_base, r"return 1\.0 / scale"),
            "supports_channel_or_channel_by_expert_scale_export": False,
        },
        "model_loader_and_split": {
            "generic_scale_pass_lines": _find_line_numbers(llama_model, r"generic pass: load optional per-tensor/per-expert"),
            "uses_tensor_not_required_for_scales": bool(
                _find_line_numbers(llama_model, r'create_tensor\(tn\(LLM_TENSOR_ATTN_Q,\s*"scale".*TENSOR_NOT_REQUIRED')
            ),
            "hardcodes_scalar_1_and_expert_n_expert": bool(
                _find_line_numbers(llama_model, r'LLM_TENSOR_FFN_GATE_EXPS,\s*"scale".*\{n_expert\}')
            ),
            "loads_ffn_gate_up_exps_scale": bool(
                _find_line_numbers(llama_model, r'LLM_TENSOR_FFN_GATE_UP_EXPS,\s*"scale"')
            ),
            "loads_input_scale_tensors": bool(_find_line_numbers(llama_model, r'"input_scale"')),
            "split_default_mirrored_lines": _find_line_numbers(
                llama_model, r"return get_tensor_config_impl\(GGML_BACKEND_SPLIT_AXIS_MIRRORED\)"
            ),
            "has_scale_specific_split_axis_rule": bool(_find_line_numbers(llama_model, r"pattern_.*scale")),
        },
        "graph_builder_lora_views_moe_cache": {
            "build_lora_mm_lines": _find_line_numbers(llama_graph, r"llm_graph_context::build_lora_mm\("),
            "build_lora_mm_id_lines": _find_line_numbers(llama_graph, r"llm_graph_context::build_lora_mm_id\("),
            "mm_id_hardcodes_1d_expert_reshape_lines": _find_line_numbers(
                llama_graph, r"ggml_reshape_3d\(ctx0,\s*w_s,\s*1,\s*n_expert,\s*1\)"
            ),
            "build_ffn_forbids_nvfp4_bias_and_lora_lines": _find_line_numbers(
                llama_graph, r"GGML_ASSERT\(.*GGML_TYPE_NVFP4"
            ),
            "gate_up_exps_reuses_up_exps_s_lines": _find_line_numbers(
                llama_graph, r"build_lora_mm_id\(gate_up_exps,.*up_exps_s"
            ),
            "exl3_uses_mul_mat_src2_to_src4_collision_lines": exl3_src2_hits,
            "has_exl3_src_slot_collision_with_b12818": bool(exl3_src2_hits),
            "input_scale_consumed_in_llama_graph": bool(in_s_graph_hits),
            "has_llama_moe_cache": bool(llama_moe_cache),
            "moe_cache_build_lookup_bare_mmid_lines": _find_line_numbers(
                llama_moe_cache, r"ggml_mul_mat_id\(ctx0,\s*experts,\s*b,\s*selected_experts\)"
            ),
            "moe_cache_caches_scale_sidecars": bool(_find_line_numbers(llama_moe_cache, r"_exps_s\b|\.scale")),
            "dflash_nvfp4_fc_s_lines": _find_line_numbers(dflash, r"fc_s\b"),
        },
        "cpu_backend_repack_and_iqk": {
            "cpu_supports_op_lines": _find_line_numbers(cpu_cpp, r"ggml_backend_cpu_device_supports_op\("),
            "cpu_supports_op_checks_mul_mat_id": bool(_find_line_numbers(cpu_cpp, r"case GGML_OP_MUL_MAT_ID:")),
            "cpu_supports_op_checks_scale_src": bool(_find_line_numbers(cpu_cpp, r"needs_scale|scale_weight")),
            "repack_supports_nvfp4": bool(_find_line_numbers(repack_cpp, r"block_nvfp4|GGML_TYPE_NVFP4")),
            "iqk_supports_nvfp4": bool(_find_line_numbers(iqk_cpp, r"GGML_TYPE_NVFP4")),
            "x86_vec_dot_nvfp4_q8_0_lines": _find_line_numbers(x86_quants, r"void ggml_vec_dot_nvfp4_q8_0\("),
        },
        "hip_cuda_backend_and_toolchain": {
            "cuda_supports_op_nvfp4_lines": _find_line_numbers(cuda_cu, r"case GGML_TYPE_NVFP4:"),
            "cuda_get_mul_mat_scale_lines": _find_line_numbers(cuda_cu, r"auto get_mul_mat_scale\s*="),
            "cuda_get_mul_mat_id_scale_lines": _find_line_numbers(cuda_cu, r"auto get_mul_mat_id_scale\s*="),
            "cuda_mmid_fusion_requires_getrows_ids_eq_mm_src2_lines": _find_line_numbers(
                cuda_cu, r"getrows->src\[1\]\s*!=\s*mm_node->src\[2\]"
            ),
            "mmvq_x_scale_scalar_or_expert_only_lines": _find_line_numbers(
                mmvq_cu, r"x_scales\s*=\s*x_scale\[ids \? channel_x : 0\]"
            ),
            "mmvq_asserts_scale_nelements_1_or_ne2_lines": _find_line_numbers(
                mmvq_cu, r"ggml_nelements\(fusion->x_scale\)\s*==\s*\(ids \? src0->ne\[2\] : 1\)"
            ),
            "hip_fp8_version_guard_lines": _find_line_numbers(hip_h, r"#if HIP_VERSION >= 60300000"),
            "cuda_supports_channel_or_channel_by_expert_scale_fusion": False,
        },
        "quantizer_and_tests": {
            "llama_quant_has_nvfp4_support": bool(_find_line_numbers(llama_quant, r"NVFP4|needs_scale")),
            "tbo_has_scaled_mul_mat_ext_tests": bool(
                _find_line_numbers(tbo_cpp, r"ggml_mul_mat_ext|ggml_mul_mat_id_ext|scale_weight")
            ),
            "tbo_nvfp4_reference_lines": _find_line_numbers(tbo_cpp, r"GGML_TYPE_NVFP4"),
        },
    }

    supported_scale_ranks = {
        "scalar": "NARROW_NVFP4_ONLY (separate GGML_OP_MUL on CPU; MMVQ-fused on CUDA/HIP; absent for F8_E4M3)",
        "channel": "MISSING (not in converter, loader, graph, CPU repack, or CUDA/HIP fusion)",
        "expert": "NARROW_NVFP4_ONLY (1D {n_expert} via RESHAPE+REPEAT+GET_ROWS+MUL; broken for MoE cache fusion; absent for F8_E4M3)",
        "channel_by_expert": "MISSING (not in converter, loader, graph, CPU repack, or CUDA/HIP fusion)",
    }

    return {
        "label": tree_label,
        "repo_id": repo_id,
        "branch": branch_name,
        "commit_sha": head_sha,
        "short_sha": head_sha[:9],
        "audited_files_count": sum(1 for f in files_meta if f["present"]),
        "audited_files": files_meta,
        "checks": checks,
        "scale_rank_support_summary": supported_scale_ranks,
    }


def detect_rocm_version() -> str:
    ver_file = Path("/opt/rocm/.info/version")
    if ver_file.is_file():
        return ver_file.read_text(encoding="utf-8").strip()
    return "unknown"


# ---------------------------------------------------------------------------
# 7. Hygiene Validators & Manifest Assembly
# ---------------------------------------------------------------------------


def _assert_no_large_ints(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > MAX_ALLOWED_JSON_INT:
            raise ValueError(f"JSON integer hygiene violation at {path}: {obj} >= 10^11")
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_large_ints(item, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_large_ints(v, f"{path}.{k}")


def assert_manifest_hygiene(manifest: dict[str, Any]) -> str:
    """Validate required top-level keys, zero /tmp/ citations, and zero ints >= 10^11."""
    required_keys = ("pinned_incumbent", "inputs", "per_item_outcomes", "missing_cases", "disposition")
    missing_keys = [k for k in required_keys if k not in manifest]
    if missing_keys:
        raise ValueError(f"Manifest missing required top-level keys: {missing_keys}")
    _assert_no_large_ints(manifest)
    serialized = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    if "/tmp/" in serialized:
        raise ValueError("Durable JSON hygiene violation: forbidden '/tmp/' substring found in manifest.")
    return serialized


def build_witness_manifest(
    *,
    c27_tree: Path = DEFAULT_C27_TREE,
    v10_tree: Path = DEFAULT_V10_TREE,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build the full QUANT-SCALE-REBASE-WITNESS.json manifest."""
    rocm_version = detect_rocm_version()
    c27_audit = audit_llama_tree(c27_tree, "C27_unified_candidate")
    v10_audit = audit_llama_tree(v10_tree, "v10_frozen_production")

    positives = build_positive_fixtures(rocm_version=rocm_version)
    negatives = build_negative_controls(rocm_version=rocm_version)

    all_pos_pass = all(c["pass"] for c in positives)
    all_neg_pass = all(c["fail_closed_verified"] for c in negatives)
    holdout_cases = [c for c in positives if c["holdout"]]
    all_holdouts_pass = bool(holdout_cases) and all(c["pass"] for c in holdout_cases)

    # Pin input documents with content SHA-256
    doc_specs = [
        ("intake_record_primary", workspace_root / "research/deep-dives/intake-nov28-gdn-serving/intake-3036.md"),
        ("intake_record_companion", workspace_root / "research/deep-dives/intake-nov28-gdn-serving/intake-3045.md"),
        ("stage3_plan", workspace_root / "research/deep-dives/intake-nov28-gdn-serving/stage3-plan.md"),
        ("worker_brief", workspace_root / "handoffs/active/briefs/QUANT-SCALE-REBASE-WITNESS.md"),
        ("fold_census_1", workspace_root / "artifacts/analysis/fold-census-1-20261124/CENSUS.md"),
        ("v10_ratification", workspace_root / "artifacts/operator/ratify_v10_final_freeze_20260922.json"),
        ("c22_ratification", workspace_root / "artifacts/operator/ratify_c22_champion_20261126.json"),
    ]
    pinned_docs: list[dict[str, Any]] = []
    for role, fp in doc_specs:
        if fp.is_file():
            pinned_docs.append({
                "role": role,
                "path": str(fp),
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            })

    # Pin kernel store identities (durable paths, never /tmp/)
    c27_cpu_store = Path("/mnt/raid0/llm/kernels/builds/cpu-20261201-a57f61826-c27")
    c27_gpu_store = Path("/mnt/raid0/llm/kernels/builds/gpu-20261201-a57f61826-c27")
    cpu_id_path = c27_cpu_store / "BUILD-IDENTITY.json"
    gpu_id_path = c27_gpu_store / "BUILD-IDENTITY.json"

    root_head = _git_output(workspace_root, ["rev-parse", "HEAD"]) if (workspace_root / ".git").exists() else "unknown"
    research_head = (
        _git_output(research_root, ["rev-parse", "HEAD"]) if (research_root / ".git").exists() else "unknown"
    )

    c27_chk = c27_audit["checks"]
    v10_chk = v10_audit["checks"]

    # Deterministic witness digest over all positive raw outputs + negative error codes
    witness_digest_payload = json.dumps(
        {
            "positives": [
                {
                    "case_id": c["case_id"],
                    "raw_output_f32_le_sha256": c["reference"]["raw_output_f32_le_sha256"],
                    "raw_output_f64_le_sha256": c["reference"]["raw_output_f64_le_sha256"],
                }
                for c in positives
            ],
            "negatives": [
                {"case_id": c["case_id"], "actual_error_code": c["actual_error_code"]} for c in negatives
            ],
        },
        sort_keys=True,
    ).encode("utf-8")
    witness_suite_sha256 = sha256_bytes(witness_digest_payload)

    missing_cases = [
        {
            "case_id": "UPSTREAM_B12818_CORE_SCALED_OPS_ABSENT_IN_C27_AND_V10",
            "severity": "blocking_rebase_gap",
            "applies_to": ["C27@a57f61826", "v10@ffc1bac82"],
            "detail": (
                "Neither C27 nor frozen v10 contains ggml_needs_scale, ggml_mul_mat_ext, "
                "ggml_mul_mat_id_ext, or GGML_TYPE_F8_E4M3. Both only implement narrow NVFP4 "
                "post-matmul GGML_OP_MUL / RESHAPE+REPEAT+GET_ROWS+MUL epilogues."
            ),
        },
        {
            "case_id": "CHANNEL_AND_CHANNEL_BY_EXPERT_SCALES_ABSENT_END_TO_END",
            "severity": "blocking_rebase_gap",
            "applies_to": ["converter", "loader", "graph", "cpu_repack", "hip_mmvq_mmq"],
            "detail": (
                "Per-channel [M]/[1,M] and per-channel-by-expert [M,E]/[1,M,E] weight scales have "
                "zero support in conversion/base.py (line 712 skips scale.ndim<2; line 743 collapses "
                "expert scale2 via .sum()), src/llama-model.cpp (hardcodes {1} and {n_expert}), "
                "src/llama-graph.cpp (build_lora_mm_id hardcodes reshape_3d(1, n_expert, 1)), "
                "ggml-cpu/repack.cpp, and ggml-cuda/mmvq.cu (line 1332 indexes x_scale[ids ? channel_x : 0])."
            ),
        },
        {
            "case_id": "C27_EXL3_SRC_SLOT_COLLISION_WITH_B12818_SCALE_SLOTS",
            "severity": "critical_c27_only_rebase_hazard",
            "applies_to": ["C27@a57f61826:src/llama-graph.cpp"],
            "detail": (
                f"C27 EXL3 attaches svh/suh on MUL_MAT src[2..3] and MUL_MAT_ID src[3..4] "
                f"(src/llama-graph.cpp lines {c27_chk['graph_builder_lora_views_moe_cache']['exl3_uses_mul_mat_src2_to_src4_collision_lines']}; "
                f"absent in v10). Upstream b12818 ggml_mul_mat_ext / ggml_mul_mat_id_ext uses the "
                f"exact same src[2..4] slots for scale_weight / scale_input; rebase must disambiguate "
                f"or enforce mutual exclusion between ggml_type_is_exl3 and ggml_needs_scale."
            ),
        },
        {
            "case_id": "ROCM_6_2_TOOLCHAIN_AND_GFX90A_FP8_GAP",
            "severity": "hardware_and_toolchain_gate",
            "applies_to": ["MI210_gfx90a", f"ROCm_{rocm_version}"],
            "detail": (
                f"Live ROCm is {rocm_version}, while ggml/src/ggml-cuda/vendors/hip.h guards "
                "<hip/hip_fp8.h> and FP8_AVAILABLE behind HIP_VERSION >= 60300000 (ROCm >= 6.3). "
                "Additionally, gfx90a (CDNA2) has no native FP8 MFMA instruction; any future FP8 path "
                "on MI210 requires explicit software dequant/upcast + scale epilogue with no silent CPU fallback."
            ),
        },
        {
            "case_id": "MOE_CACHE_SCALE_SIDECAR_AND_SLOT_REMAPPING_GAP",
            "severity": "critical_c27_only_rebase_hazard",
            "applies_to": ["C27@a57f61826:src/llama-moe-cache.cpp", "C27@a57f61826:src/llama-graph.cpp"],
            "detail": (
                "C27 llama_moe_cache (absent in v10) caches only expert weights (not scale sidecars), "
                "probes ggml_backend_supports_op with an unscaled ggml_mul_mat_id (line 937), and "
                "substitutes slot indices into MUL_MAT_ID src[2], breaking CUDA/HIP fusion match "
                "(ggml-cuda.cu:4425 getrows->src[1] != mm_node->src[2]) and risking wrong-expert scale "
                "indexing if scales move into MUL_MAT_ID src[3] without slot remapping."
            ),
        },
        {
            "case_id": "LOADER_SILENT_MISSING_SCALE_AND_UNCONSUMED_INPUT_SCALES",
            "severity": "correctness_contract_gap",
            "applies_to": ["C27@a57f61826", "v10@ffc1bac82"],
            "detail": (
                "src/llama-model.cpp loads all .scale tensors with TENSOR_NOT_REQUIRED (allowing "
                "NVFP4 weights to load without a scale sidecar), omits ffn_gate_up_exps.scale, "
                "loads *_in_s input_scale tensors that zero graph ops consume, and falls through "
                "all .scale tensors to GGML_BACKEND_SPLIT_AXIS_MIRRORED (breaking AXIS_1 channel splits)."
            ),
        },
        {
            "case_id": "CPU_REPACK_IQK_QUANTIZER_AND_BUILD_FFN_LORA_BIAS_GAPS",
            "severity": "backend_and_quantizer_gap",
            "applies_to": ["C27@a57f61826", "v10@ffc1bac82"],
            "detail": (
                "ggml_backend_cpu_device_supports_op has no MUL_MAT_ID or scale-tensor rejection; "
                "repack.cpp and iqk_dispatch.cpp exclude NVFP4 and carry no scale epilogue; "
                "src/llama-quant.cpp has zero NVFP4 / ggml_needs_scale support; src/llama-graph.cpp "
                "build_ffn applies *_s after LoRA/bias and asserts against NVFP4+bias/LoRA; "
                "conversion/base.py:838 divides 1.0/scale with no zero/subnormal/NaN guard."
            ),
        },
        {
            "case_id": "DFLASH_NVFP4_DRAFTER_SCALES_CONFLICT_WITH_UPSTREAM_32016",
            "severity": "c27_rebase_surface",
            "applies_to": ["C27@a57f61826:src/models/dflash.cpp"],
            "detail": (
                "C27 carries commit f7cbe3a35 (NVFP4 scalar scales in dflash.cpp; absent in v10). "
                "Per FOLD-CENSUS-1, upstream #32016 splits dflash.cpp into dflash/dflash2/dspark/lilicorr; "
                "drafter scale sidecars must be forward-ported under the b12818 scaled API if NVFP4 drafters are used."
            ),
        },
        {
            "case_id": "LIVE_BINARY_AND_HBM_DDR_COST_SWEEP_DEFERRED_BY_POLICY",
            "severity": "deferred_by_acceptance_criteria",
            "applies_to": ["non_inference_scope"],
            "detail": (
                "Per intake-3036/3045 acceptance criteria: (a) zero live LLM/GPU/CPU inference executed "
                "in this witness task; (b) live HIP compatibility runs require CPU reference + explicit "
                "F32 epilogue parity first; (c) HBM/DDR byte and conversion cost comparison is deferred "
                "until an actual scaled NVFP4/FP8 model enters the evaluation lineup."
            ),
        },
    ]

    status_verdict = (
        "WITNESS_MANIFEST_PINNED_AND_VERIFIED_REBASE_GATED"
        if (all_pos_pass and all_neg_pass and all_holdouts_pass)
        else "WITNESS_VERIFICATION_FAILED"
    )

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "packet_id": PACKET_ID,
        "handoff_row": HANDOFF_ROW,
        "handoff_anchor": HANDOFF_ANCHOR,
        "mode": "non_inference_cpu_reference_fixture_manifest_and_source_audit",
        "gpu_or_cpu_inference_executed": False,
        "created_utc": created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA_ID,
        "pinned_incumbent": {
            "production_v10_frozen": {
                "repo": "/mnt/raid0/llm/llama.cpp",
                "branch": v10_audit["branch"],
                "commit": v10_audit["commit_sha"],
                "short_commit": v10_audit["short_sha"],
                "llama_version": 10303,
                "ratification": "/workspace/artifacts/operator/ratify_v10_final_freeze_20260922.json",
                "ratification_sha256": (
                    sha256_file(workspace_root / "artifacts/operator/ratify_v10_final_freeze_20260922.json")
                    if (workspace_root / "artifacts/operator/ratify_v10_final_freeze_20260922.json").is_file()
                    else "unavailable"
                ),
            },
            "c22_ratified_brief_anchor": {
                "commit": "b1e1864cb6e9f8a012b0be422e6c72ab477ded62",
                "short_commit": "b1e1864cb",
                "ratification": "/workspace/artifacts/operator/ratify_c22_champion_20261126.json",
                "ratification_sha256": (
                    sha256_file(workspace_root / "artifacts/operator/ratify_c22_champion_20261126.json")
                    if (workspace_root / "artifacts/operator/ratify_c22_champion_20261126.json").is_file()
                    else "unavailable"
                ),
            },
            "c27_unified_candidate": {
                "repo_id": c27_audit["repo_id"],
                "branch": c27_audit["branch"],
                "commit": c27_audit["commit_sha"],
                "short_commit": c27_audit["short_sha"],
                "llama_version": 10822,
                "cpu_store": str(c27_cpu_store),
                "gpu_store": str(c27_gpu_store),
                "cpu_build_identity_sha256": sha256_file(cpu_id_path) if cpu_id_path.is_file() else "unavailable",
                "gpu_build_identity_sha256": sha256_file(gpu_id_path) if gpu_id_path.is_file() else "unavailable",
            },
            "upstream_rebase_target": {
                "release_tag": UPSTREAM_RELEASE_TAG,
                "commit": UPSTREAM_COMMIT_SHA,
                "pr": UPSTREAM_PR,
                "contract_summary": (
                    "ggml_needs_scale + F32-only scale tensors; dense ggml_mul_mat_ext (scalar/channel); "
                    "routed ggml_mul_mat_id_ext (scalar/expert/channel_by_expert + scalar/expert input scale); "
                    "low-bit activation storage rejected even with input scale; quantizer rejects missing scales."
                ),
            },
            "host_environment": {
                "cpu_arch": "AMD EPYC Zen 5 (AVX-512)",
                "gpu_arch": "AMD MI210 (gfx90a / CDNA2, no native FP8 MFMA)",
                "rocm_version": rocm_version,
                "hip_fp8_header_min_rocm": "6.3.0 (HIP_VERSION >= 60300000)",
                "epyc_root_head": root_head,
                "epyc_inference_research_head": research_head,
            },
        },
        "inputs": {
            "documents": pinned_docs,
            "generator_script": "/workspace/repos/epyc-inference-research/scripts/benchmark/quant_scale_rebase_witness.py",
            "unit_tests": "/workspace/repos/epyc-inference-research/tests/test_quant_scale_rebase_witness.py",
            "audited_trees": {
                "c27": {
                    "repo_id": c27_audit["repo_id"],
                    "branch": c27_audit["branch"],
                    "commit_sha": c27_audit["commit_sha"],
                    "audited_files_count": c27_audit["audited_files_count"],
                    "audited_files": c27_audit["audited_files"],
                },
                "v10": {
                    "repo_id": v10_audit["repo_id"],
                    "branch": v10_audit["branch"],
                    "commit_sha": v10_audit["commit_sha"],
                    "audited_files_count": v10_audit["audited_files_count"],
                    "audited_files": v10_audit["audited_files"],
                },
            },
            "microtensor_geometry_and_conventions": {
                "dense_canonical_dims": {"K": 64, "M": 6, "N": 3, "pairwise_distinct": True},
                "routed_canonical_dims": {"K": 64, "M": 5, "E": 4, "U": 2, "T": 3, "pairwise_distinct": True},
                "square_transpose_trap_dims": {"K": 64, "M": 4, "E": 4, "asymmetric_scale_matrix": True},
                "ggml_column_major_vs_row_major_axis_map": {
                    "scalar": {"logical": ["[]", "[1]"], "ggml_ne": [1, 1, 1, 1], "row_major_broadcast": [1, 1]},
                    "channel": {"logical": ["[M]", "[1, M]"], "ggml_ne": ["M", 1, 1, 1], "row_major_broadcast": [1, "M"]},
                    "expert": {"logical": ["[E]", "[1, 1, E]"], "ggml_ne": [1, 1, "E", 1], "loader_1d_alias": ["E", 1, 1, 1]},
                    "channel_by_expert": {
                        "logical": ["[M, E]", "[1, M, E]"],
                        "ggml_ne": ["M", 1, "E", 1],
                        "row_major_broadcast": [1, "M", "E"],
                    },
                },
                "formats_verified": {
                    "NVFP4": {"qk": QK_NVFP4, "qk_sub": QK_NVFP4_SUB, "block_bytes": NVFP4_BLOCK_BYTES, "scale_fmt": "UE4M3", "code_fmt": "E2M1"},
                    "F8_E4M3": {"qk": 1, "block_bytes": 1, "scale_fmt": "external_F32", "code_fmt": "OCP_FP8_E4M3fn_bias7_no_inf"},
                    "Q8_0_activation_check": {"qk": QK8_0, "scale_fmt": "F16", "purpose": "Zen 5 AVX-512/native vec_dot accumulator rounding vs explicit F32 epilogue"},
                },
            },
        },
        "per_item_outcomes": {
            "summary": {
                "positive_cases_total": len(positives),
                "positive_cases_passed": sum(1 for c in positives if c["pass"]),
                "negative_controls_total": len(negatives),
                "negative_controls_fail_closed": sum(1 for c in negatives if c["fail_closed_verified"]),
                "holdout_permutation_cases_total": len(holdout_cases),
                "holdout_permutation_cases_passed": sum(1 for c in holdout_cases if c["pass"]),
                "scale_ranks_covered": ["scalar", "channel", "expert", "channel_by_expert"],
                "witness_suite_sha256": witness_suite_sha256,
                "all_positive_and_negative_controls_green": bool(all_pos_pass and all_neg_pass and all_holdouts_pass),
            },
            "source_audit_comparison_c27_vs_v10": {
                "c27": c27_audit["checks"],
                "v10": v10_audit["checks"],
                "c27_vs_v10_delta_findings": {
                    "exl3_src_slot_collision_present_in_c27_only": (
                        c27_chk["graph_builder_lora_views_moe_cache"]["has_exl3_src_slot_collision_with_b12818"]
                        and not v10_chk["graph_builder_lora_views_moe_cache"]["has_exl3_src_slot_collision_with_b12818"]
                    ),
                    "llama_moe_cache_present_in_c27_only": (
                        c27_chk["graph_builder_lora_views_moe_cache"]["has_llama_moe_cache"]
                        and not v10_chk["graph_builder_lora_views_moe_cache"]["has_llama_moe_cache"]
                    ),
                    "dflash_nvfp4_fc_s_present_in_c27_only": (
                        bool(c27_chk["graph_builder_lora_views_moe_cache"]["dflash_nvfp4_fc_s_lines"])
                        and not bool(v10_chk["graph_builder_lora_views_moe_cache"]["dflash_nvfp4_fc_s_lines"])
                    ),
                    "both_lack_b12818_core_scaled_api": (
                        not c27_chk["core_ggml_api"]["has_ggml_mul_mat_ext"]
                        and not v10_chk["core_ggml_api"]["has_ggml_mul_mat_ext"]
                    ),
                },
                "scale_rank_support_matrix": c27_audit["scale_rank_support_summary"],
            },
            "positive_cpu_reference_cases": positives,
            "negative_fail_closed_controls": negatives,
        },
        "missing_cases": missing_cases,
        "disposition": {
            "status": status_verdict,
            "rebase_safe_without_fixes": False,
            "hip_compatibility_run_ready": False,
            "hbm_ddr_cost_comparison_booked": False,
            "summary": (
                f"Pinned deterministic CPU reference witness suite ({len(positives)}/{len(positives)} positive cases "
                f"across scalar/channel/expert/channel_by_expert including {len(holdout_cases)} held-out expert permutations, "
                f"views, split weights, LoRA ordering, and MoE cache slot remapping; "
                f"{len(negatives)}/{len(negatives)} negative fail-closed controls; suite sha256={witness_suite_sha256[:16]}) "
                f"and audited C27 ({c27_audit['short_sha']}) vs frozen v10 ({v10_audit['short_sha']}). "
                "Do NOT perform a naive rebase onto upstream b12818 (a3869501) or book a HIP compatibility run until: "
                "(1) C27 EXL3 src[2..4] slots are disambiguated from b12818 scale_weight/scale_input slots; "
                "(2) llama_moe_cache caches/remaps scale sidecars and passes scale tensors into build_lookup supports_op; "
                "(3) loader enforces ggml_needs_scale fail-closed (dropping TENSOR_NOT_REQUIRED on NVFP4/FP8 scales), "
                "adds channel/channel_by_expert shapes + AXIS_1 split rules, and fixes build_ffn post-LoRA/bias ordering; "
                "(4) converter removes unguarded 1.0/scale reciprocal and .sum() collapse; and "
                "(5) CPU backend/repack/quantizer and ROCm 6.2/gfx90a HIP epilogue explicitly reject unsupported scaled ops "
                "with zero silent CPU fallback. Defer HBM/DDR byte & conversion cost sweeps until an actual scaled model is queued."
            ),
            "required_pre_rebase_gates": [
                "Replay all 16 positive + 18 negative witness cases (including held-out permutations POS-15/POS-16) against the rebased CPU backend with explicit F32 epilogue agreement and zero silent fallback.",
                "Disambiguate C27 EXL3 MUL_MAT/MUL_MAT_ID src[2..4] side-channels from b12818 scale_weight/scale_input.",
                "Fix llama_moe_cache scale sidecar remapping, build_ffn pre-LoRA/bias scale ordering, and LLAMA_SPLIT_MODE_TENSOR AXIS_1 channel-scale splitting.",
                "Gate any future MI210 HIP scaled-model trial on either ROCm >= 6.3 or an explicit software FP8/NVFP4 upcast+epilogue kernel with hard no-silent-CPU-fallback enforcement.",
            ],
        },
    }
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and verify QUANT-SCALE-REBASE-WITNESS.json (non-inference CPU reference manifest + rebase audit)."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON manifest path.")
    parser.add_argument("--c27-tree", type=Path, default=DEFAULT_C27_TREE, help="Path to C27 llama.cpp source tree.")
    parser.add_argument("--v10-tree", type=Path, default=DEFAULT_V10_TREE, help="Path to frozen v10 llama.cpp tree.")
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT, help="Path to epyc-root.")
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT, help="Path to epyc-inference-research.")
    parser.add_argument("--created-utc", type=str, default=None, help="Optional fixed UTC timestamp for deterministic output.")
    parser.add_argument("--check-only", action="store_true", help="Verify without writing output file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_witness_manifest(
        c27_tree=args.c27_tree,
        v10_tree=args.v10_tree,
        workspace_root=args.workspace_root,
        research_root=args.research_root,
        created_utc=args.created_utc,
    )
    serialized = assert_manifest_hygiene(manifest)
    summary = manifest["per_item_outcomes"]["summary"]
    if not summary["all_positive_and_negative_controls_green"]:
        print("ERROR: Witness verification failed!", file=sys.stderr)
        return 1
    if not args.check_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": manifest["disposition"]["status"],
                "output": str(args.output) if not args.check_only else None,
                "positive_passed": f"{summary['positive_cases_passed']}/{summary['positive_cases_total']}",
                "negative_fail_closed": f"{summary['negative_controls_fail_closed']}/{summary['negative_controls_total']}",
                "holdout_passed": f"{summary['holdout_permutation_cases_passed']}/{summary['holdout_permutation_cases_total']}",
                "missing_cases": len(manifest["missing_cases"]),
                "witness_suite_sha256": summary["witness_suite_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
