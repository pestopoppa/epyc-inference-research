#!/usr/bin/env python3
"""Offline Activation-Rotation & SQ8 Quantization Probe (QUANT-ROT-1 + M1(a)).

Implements the non-inference backlog task **QUANT-ROT-1**
(`handoffs/active/quantization-and-low-bit.md:162-165`, `AK-QR-1`), linked
trigger **intake-kspec-1125 M1(a)** (`SQ8` per-output-channel INT8 after signed
`H_512` vs `Q8_0` per-32 scales, `intake-2957`), and the linked
**UNIFIED-TUNE-STAGE0-AND-LOOPCD-1** inverse-Hadamard MTP/DFlash2 tap boundary
invariant.

Core components (pure offline NumPy/SciPy CPU math, zero live inference):
1. Fast header-only GGUF v2/v3 tensor reader supporting `Q8_0`, `BF16`, `F16`,
   and `F32` row-slice extraction without loading multi-GB checkpoints into RAM.
2. Exact GGML quantizer simulators matching `ggml-quants.c`:
   - `Q4_K` (`quantize_row_q4_K_ref`: 256-superblock, 8x32 sub-blocks, weighted
     `make_qkx2_quants` 21-step search, 6-bit packed scales/mins + FP16 `d`/`dmin`).
   - `Q8_K` (`quantize_row_q8_K_ref`: signed-max `-127/max`, FP32 `d`, `bsums`,
     generalized to `g in {256, 128, 64, 32}` for the MambaQuant granularity curve).
   - `Q8_0` (`quantize_row_q8_0_ref`: 32-element symmetric INT8 + FP16 scale).
   - Exact integer-accumulated `ggml_vec_dot_q4_K_q8_K` verification.
3. All 4 pre-registered `QUANT-ROT-1` arms at fixed per-32-block budget:
   - `no_rotation` (control)
   - `hadamard_32` (exact orthogonal 32-wide Sylvester Walsh-Hadamard `H_32`)
   - `mag_sorted_perm` (calibration-fit descending-RMS channel permutation)
   - `klt_plus_hadamard` (calibration-fit exact per-32-block KLT `K_b` composed
     with `H_32`, verifying MambaQuant Eq. 13 intra-block variance equalization)
   Plus window-matched `g=256` reference diagnostics (`hadamard_256`,
   `klt_256_plus_h256`) for `Q8_K` superblock attribution.
4. Pre-registered MambaQuant hypothesis checks (`intake-2648#record`,
   `intake-2645#record`):
   - Rotation has a positive sign (reduces error vs `no_rotation` control).
   - Rotation effect shrinks as activation scale granularity narrows
     (`g = 256 -> 128 -> 64 -> 32`).
5. Linked Trigger `M1(a)` (`intake-2957`):
   - Compares `SQ8` (per-output-channel INT8 after signed `H_512`, `8.0 bpw`
     payload) against `Q8_0` (`8.5 bpw`, per-32 FP16 scales) on real
     `Qwen3.8-27B` rows (direct excess error vs `Q8_0`, sub-LSB dithered
     continuous-weight comparison, W8A8 with per-token INT8 vs `Q8_0 x Q8_0`,
     downstream `dKLD`, and optional native BF16 cross-check).
6. Linked Invariant (`UNIFIED-TUNE-STAGE0-AND-LOOPCD-1`):
   - Inverse-Hadamard MTP/DFlash2 tap boundary self-check and scope record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants & GGML Type Definitions
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

QK8_0 = 32
Q8_0_BLOCK_BYTES = 34
QK_K = 256

_Q8_0_BLOCK_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])

_GGUF_VTYPE_BOOL = 7
_GGUF_VTYPE_STRING = 8
_GGUF_VTYPE_ARRAY = 9

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<B", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

GRANULARITY_SWEEP: tuple[int, ...] = (256, 128, 64, 32)
PRIMARY_ARMS: tuple[str, ...] = (
    "no_rotation",
    "hadamard_32",
    "mag_sorted_perm",
    "klt_plus_hadamard",
)

DEFAULT_MODEL_PATH = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DEFAULT_BF16_CROSSCHECK_PATH = (
    "/mnt/raid0/llm/models/Qwen3.8-27B-DSpine-b16/Qwen3.8-27B-DSpine-b16-BF16.gguf"
)
DEFAULT_OUTPUT_JSON = (
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/QUANT-ROT-1.json"
)

DEFAULT_PROBE_TENSORS: tuple[str, ...] = (
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "blk.0.ssm_out.weight",
    "blk.3.attn_q.weight",
    "blk.3.attn_k.weight",
    "blk.3.attn_v.weight",
    "blk.3.attn_output.weight",
    "blk.3.ffn_down.weight",
    "blk.31.attn_q.weight",
    "blk.31.attn_output.weight",
    "blk.31.ffn_gate.weight",
    "blk.31.ffn_down.weight",
    "blk.32.ssm_out.weight",
    "blk.62.ssm_out.weight",
    "blk.62.ffn_down.weight",
    "blk.63.attn_q.weight",
    "blk.63.attn_output.weight",
    "blk.63.ffn_gate.weight",
    "blk.63.ffn_down.weight",
    "output.weight",
)

DEFAULT_BF16_TENSORS: tuple[str, ...] = (
    "blk.0.ffn_down.weight",
    "blk.0.ffn_gate.weight",
    "blk.0.attn_q.weight",
    "blk.0.attn_output.weight",
)

# ---------------------------------------------------------------------------
# Fast Header-Only GGUF Reader (zero full-file loads)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    gguf_dims: tuple[int, ...]  # (ne0, ne1, ...) where ne0 is fastest-varying (K)
    ggml_type: int
    data_offset: int  # absolute byte offset in file
    nbytes: int

    @property
    def shape_2d(self) -> tuple[int, int]:
        if len(self.gguf_dims) == 1:
            return (1, int(self.gguf_dims[0]))
        if len(self.gguf_dims) == 2:
            return (int(self.gguf_dims[1]), int(self.gguf_dims[0]))
        raise ValueError(f"Expected 1D/2D tensor for {self.name}, got dims={self.gguf_dims}")

    @property
    def row_nbytes(self) -> int:
        ne0 = int(self.gguf_dims[0])
        return _gguf_row_nbytes(ne0, self.ggml_type)


@dataclass(frozen=True)
class GGUFIndex:
    path: str
    version: int
    architecture: str
    alignment: int
    data_section_offset: int
    tensors: dict[str, GGUFTensorInfo]


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _gguf_row_nbytes(ne0: int, ggml_type: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return ne0 * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return ne0 * 2
    if ggml_type == GGML_TYPE_Q8_0:
        if ne0 % QK8_0 != 0:
            raise ValueError(f"Q8_0 ne0={ne0} not divisible by {QK8_0}")
        return (ne0 // QK8_0) * Q8_0_BLOCK_BYTES
    raise ValueError(f"Unsupported ggml_type={ggml_type} for row_nbytes")


def _gguf_tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int:
    if not dims:
        return 0
    ne0 = int(dims[0])
    n_rows = int(math.prod(dims[1:])) if len(dims) > 1 else 1
    if ggml_type in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0):
        return n_rows * _gguf_row_nbytes(ne0, ggml_type)
    # Unknown types are still indexed cleanly for headers we don't decode.
    return 0


def read_gguf_index(path: Path | str) -> GGUFIndex:
    """Parse a GGUF v2/v3 header & tensor directory without loading tensor payloads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 24:
        raise ValueError(f"Truncated GGUF header ({file_size} B): {p}")

    with p.open("rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", fh.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")

        def _read_exact(n: int) -> bytes:
            data = fh.read(n)
            if len(data) != n:
                raise ValueError(f"Unexpected EOF in {p} reading {n} bytes")
            return data

        def _read_str(*, decode: bool = True) -> str | None:
            slen = struct.unpack("<Q", _read_exact(8))[0]
            if slen > file_size - fh.tell():
                raise ValueError(f"Implausible string length {slen} in {p}")
            if decode and slen <= 262_144:
                return _read_exact(slen).decode("utf-8", errors="replace")
            fh.seek(slen, os.SEEK_CUR)
            return None

        def _read_or_skip(vtype: int, *, keep: bool) -> Any:
            if vtype in _GGUF_SCALAR_FORMATS:
                fmt, sz = _GGUF_SCALAR_FORMATS[vtype]
                val = struct.unpack(fmt, _read_exact(sz))[0]
                return (bool(val) if vtype == _GGUF_VTYPE_BOOL else val) if keep else None
            if vtype == _GGUF_VTYPE_STRING:
                return _read_str(decode=keep)
            if vtype == _GGUF_VTYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(12))
                if elem_type in _GGUF_SCALAR_FORMATS:
                    _, esz = _GGUF_SCALAR_FORMATS[elem_type]
                    fh.seek(count * esz, os.SEEK_CUR)
                elif elem_type == _GGUF_VTYPE_STRING:
                    for _ in range(count):
                        slen = struct.unpack("<Q", _read_exact(8))[0]
                        fh.seek(slen, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        _read_or_skip(elem_type, keep=False)
                return None
            raise ValueError(f"Unknown GGUF vtype={vtype} in {p}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(decode=True)
            vtype = struct.unpack("<I", _read_exact(4))[0]
            keep = key in ("general.architecture", "general.alignment")
            val = _read_or_skip(vtype, keep=keep)
            if keep and key is not None and val is not None:
                metadata[key] = val

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            tname = _read_str(decode=True)
            if tname is None:
                raise ValueError(f"Oversized tensor name in {p}")
            n_dims = struct.unpack("<I", _read_exact(4))[0]
            dims = tuple(int(d) for d in struct.unpack(f"<{n_dims}Q", _read_exact(8 * n_dims)))
            ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(12))
            raw_tensors.append((tname, dims, ggml_type, rel_offset))
        dir_end = fh.tell()

    data_offset = _align_up(dir_end, alignment)
    tensors: dict[str, GGUFTensorInfo] = {}
    for tname, dims, ggml_type, rel_offset in raw_tensors:
        tensors[tname] = GGUFTensorInfo(
            name=tname,
            gguf_dims=dims,
            ggml_type=ggml_type,
            data_offset=data_offset + rel_offset,
            nbytes=_gguf_tensor_nbytes(dims, ggml_type),
        )

    return GGUFIndex(
        path=str(p),
        version=int(version),
        architecture=str(metadata.get("general.architecture", "unknown")),
        alignment=alignment,
        data_section_offset=data_offset,
        tensors=tensors,
    )


def dequantize_q8_0_raw(
    raw: bytes | memoryview,
    n_rows: int,
    k: int,
    *,
    return_scales: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Dequantize raw GGML `Q8_0` bytes of shape `(n_rows, k)` into contiguous FP32."""
    if k % QK8_0 != 0:
        raise ValueError(f"Q8_0 k={k} must be divisible by {QK8_0}")
    n_blocks_row = k // QK8_0
    expected = n_rows * n_blocks_row * Q8_0_BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte mismatch: got {len(raw)}, expected {expected}")
    blocks = np.frombuffer(raw, dtype=_Q8_0_BLOCK_DTYPE).reshape(n_rows, n_blocks_row)
    scales = blocks["d"].astype(np.float32)  # (n_rows, n_blocks_row)
    qs = blocks["qs"].astype(np.float32)  # (n_rows, n_blocks_row, 32)
    out = np.where(scales[..., None] == 0.0, 0.0, scales[..., None] * qs).reshape(n_rows, k)
    out_f32 = np.ascontiguousarray(out, dtype=np.float32)
    if return_scales:
        return out_f32, np.ascontiguousarray(scales, dtype=np.float32)
    return out_f32


def decode_bf16_raw(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw IEEE-754 BF16 bytes to contiguous FP32."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return np.ascontiguousarray(u32.view(np.float32).reshape(shape), dtype=np.float32)


def read_gguf_rows(
    index: GGUFIndex,
    tensor_name: str,
    row_indices: Sequence[int] | None = None,
    *,
    return_q8_scales: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
    """Read selected rows (or all rows) of a GGUF tensor as FP32 `(R, K)` (or `(K,)` for 1D)."""
    if tensor_name not in index.tensors:
        raise KeyError(f"Tensor {tensor_name!r} not found in {index.path}")
    info = index.tensors[tensor_name]
    n_total_rows, k = info.shape_2d
    is_1d = len(info.gguf_dims) == 1

    if row_indices is None:
        selected = list(range(n_total_rows))
    else:
        selected = [int(i) for i in row_indices]
        if any(i < 0 or i >= n_total_rows for i in selected):
            raise IndexError(
                f"Row index out of range for {tensor_name} (n_rows={n_total_rows}): {selected[:5]}"
            )

    row_bytes = info.row_nbytes
    is_contiguous = (
        len(selected) > 0
        and selected[-1] - selected[0] + 1 == len(selected)
        and selected == list(range(selected[0], selected[-1] + 1))
    )

    with open(index.path, "rb") as fh:
        if is_contiguous:
            fh.seek(info.data_offset + selected[0] * row_bytes)
            raw = fh.read(len(selected) * row_bytes)
        else:
            chunks = []
            for ridx in selected:
                fh.seek(info.data_offset + ridx * row_bytes)
                chunks.append(fh.read(row_bytes))
            raw = b"".join(chunks)

    n_sel = len(selected)
    q8_scales: np.ndarray | None = None
    if info.ggml_type == GGML_TYPE_Q8_0:
        if return_q8_scales:
            arr, q8_scales = dequantize_q8_0_raw(raw, n_sel, k, return_scales=True)
        else:
            arr = dequantize_q8_0_raw(raw, n_sel, k, return_scales=False)
    elif info.ggml_type == GGML_TYPE_F32:
        arr = np.ascontiguousarray(np.frombuffer(raw, dtype="<f4").reshape(n_sel, k), dtype=np.float32)
    elif info.ggml_type == GGML_TYPE_F16:
        arr = np.ascontiguousarray(
            np.frombuffer(raw, dtype="<f2").reshape(n_sel, k).astype(np.float32), dtype=np.float32
        )
    elif info.ggml_type == GGML_TYPE_BF16:
        arr = decode_bf16_raw(raw, (n_sel, k))
    else:
        raise ValueError(f"Unsupported ggml_type={info.ggml_type} for {tensor_name}")

    if is_1d and row_indices is None:
        arr = arr.reshape(k)
    if return_q8_scales:
        return arr, q8_scales
    return arr


def load_imatrix_rms_profiles(imatrix_path: Path | str) -> tuple[dict[str, np.ndarray], str]:
    """Load per-input-channel activation RMS vectors `sqrt(in_sum2 / counts)` from a GGUF imatrix."""
    p = Path(imatrix_path)
    sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    idx = read_gguf_index(p)
    profiles: dict[str, np.ndarray] = {}
    for name in idx.tensors:
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        counts_name = base + ".counts"
        if counts_name not in idx.tensors:
            continue
        sum2 = read_gguf_rows(idx, name)
        counts = read_gguf_rows(idx, counts_name)
        assert isinstance(sum2, np.ndarray) and isinstance(counts, np.ndarray)
        denom = max(float(np.ravel(counts)[0]), 1.0)
        rms = np.sqrt(np.maximum(sum2.astype(np.float64) / denom, 1e-18)).astype(np.float32)
        profiles[base] = rms
    return profiles, sha256


# ---------------------------------------------------------------------------
# Exact Orthogonal Transforms (Walsh-Hadamard, Signed H_512, Permutation, KLT)
# ---------------------------------------------------------------------------


def hadamard_matrix(n: int) -> np.ndarray:
    """Construct exact orthonormal Sylvester Walsh-Hadamard matrix `H_n` (`H_n H_n^T = I_n`)."""
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard order n must be a power of 2 >= 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float64)


def fwht_blocks(x: np.ndarray, block_size: int) -> np.ndarray:
    """Apply exact orthonormal block-diagonal Walsh-Hadamard `I_{K/b} (x) H_b` along last axis."""
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2 >= 2, got {block_size}")
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    k = orig_shape[-1]
    if k % block_size != 0:
        raise ValueError(f"Last dimension {k} not divisible by block_size={block_size}")
    work = arr.reshape(-1, k // block_size, block_size).copy()
    step = 1
    while step < block_size:
        work = work.reshape(-1, k // block_size, block_size // (2 * step), 2, step)
        a = work[..., 0, :].copy()
        b = work[..., 1, :].copy()
        work[..., 0, :] = a + b
        work[..., 1, :] = a - b
        work = work.reshape(-1, k // block_size, block_size)
        step *= 2
    work /= math.sqrt(float(block_size))
    return work.reshape(orig_shape)


def generate_rademacher_signs(k: int, seed: int = 20261130) -> np.ndarray:
    """Generate deterministic Rademacher sign vector `s in {-1, +1}^k`."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=k)


def apply_signed_hadamard(x: np.ndarray, signs: np.ndarray, block_size: int = 512) -> np.ndarray:
    """Apply `x -> (x * signs) @ (I (x) H_block)` (orthonormal: `Q = diag(s) (I (x) H_b)`)."""
    arr = np.asarray(x, dtype=np.float64)
    return fwht_blocks(arr * signs, block_size=block_size)


def apply_signed_hadamard_inverse(
    y: np.ndarray, signs: np.ndarray, block_size: int = 512
) -> np.ndarray:
    """Exact inverse of `apply_signed_hadamard`: `y -> (y @ (I (x) H_b)) * signs`."""
    arr = np.asarray(y, dtype=np.float64)
    return fwht_blocks(arr, block_size=block_size) * signs


def fit_mag_sorted_perm(x_cal: np.ndarray) -> np.ndarray:
    """Fit descending channel-RMS permutation strictly on calibration activations `x_cal (T, K)`."""
    rms = np.sqrt(np.mean(np.asarray(x_cal, dtype=np.float64) ** 2, axis=0))
    return np.argsort(-rms, kind="mergesort").astype(np.int64)


def fit_block_klt_plus_hadamard(x_cal: np.ndarray, block_size: int = 32) -> dict[str, Any]:
    """Fit exact per-block KLT eigenbasis composed with `H_b` (`Q_b = K_b @ H_b`) on `x_cal`.

    Per MambaQuant Eq. 12-13 (`intake-2648#record`): for centered calibration
    block `X_b` with covariance `C_b = K_b Lambda_b K_b^T`, applying
    `X_b -> X_b K_b H_b` produces diagonal covariance entries
    `(H_b^T Lambda_b H_b)_ll = tr(C_b) / b` identically for every channel `l`
    within the block.
    """
    xc = np.asarray(x_cal, dtype=np.float64)
    t_cal, k = xc.shape
    if k % block_size != 0:
        raise ValueError(f"k={k} not divisible by block_size={block_size}")
    n_blocks = k // block_size
    h_blk = hadamard_matrix(block_size)

    centered = xc - np.mean(xc, axis=0, keepdims=True)
    denom = float(max(t_cal - 1, 1))
    # Batched covariance: (n_blocks, T, blk) -> (n_blocks, blk, blk)
    xb = centered.reshape(t_cal, n_blocks, block_size).transpose(1, 0, 2)
    cov = np.matmul(xb.transpose(0, 2, 1), xb) / denom

    # Batched symmetric eigendecomposition (ascending eigenvalues -> reverse to descending)
    _, eigvecs = np.linalg.eigh(cov)
    k_mat = eigvecs[:, :, ::-1]  # (n_blocks, blk, blk)

    # Canonicalize eigenvector signs (largest abs entry per column positive) for determinism.
    max_idx = np.argmax(np.abs(k_mat), axis=1)  # (n_blocks, blk)
    b_idx = np.arange(n_blocks)[:, None]
    c_idx = np.arange(block_size)[None, :]
    col_signs = np.where(k_mat[b_idx, max_idx, c_idx] >= 0.0, 1.0, -1.0)
    k_mat = k_mat * col_signs[:, None, :]

    q_blocks = np.matmul(k_mat, h_blk)  # (n_blocks, blk, blk)

    eye = np.eye(block_size, dtype=np.float64)[None, :, :]
    qtq = np.matmul(q_blocks.transpose(0, 2, 1), q_blocks)
    ortho_errs = np.linalg.norm(qtq - eye, ord="fro", axis=(1, 2))
    max_ortho_err = float(np.max(ortho_errs)) if ortho_errs.size else 0.0

    # Verify MambaQuant Eq. 13 variance equalization across all blocks (diagonal of Q^T C Q).
    # diag(A^T C A)_l = sum_i A_il (C A)_il
    cov_h = np.matmul(cov, h_blk)
    cov_plain_h_diag = np.sum(h_blk[None, :, :] * cov_h, axis=1)  # (n_blocks, blk)
    cov_q = np.matmul(cov, q_blocks)
    cov_klt_h_diag = np.sum(q_blocks * cov_q, axis=1)  # (n_blocks, blk)

    mean_v = np.mean(cov_klt_h_diag, axis=1)
    valid = mean_v > 1e-18
    if np.any(valid):
        rel_eq = (
            np.max(np.abs(cov_klt_h_diag[valid] - mean_v[valid, None]), axis=1) / mean_v[valid]
        )
        max_var_eq_rel_err = float(np.max(rel_eq))
        plain_mean = np.maximum(np.mean(cov_plain_h_diag[valid], axis=1), 1e-18)
        plain_cv = float(np.mean(np.std(cov_plain_h_diag[valid], axis=1) / plain_mean))
        klt_cv = float(np.mean(np.std(cov_klt_h_diag[valid], axis=1) / mean_v[valid]))
    else:
        max_var_eq_rel_err = 0.0
        plain_cv = 0.0
        klt_cv = 0.0

    return {
        "block_size": block_size,
        "q_blocks": q_blocks,
        "max_ortho_fro_err": max_ortho_err,
        "calibration_var_eq_max_rel_err": max_var_eq_rel_err,
        "calibration_plain_h_intra_block_var_cv": plain_cv,
        "calibration_klt_h_intra_block_var_cv": klt_cv,
    }


def apply_block_ortho(x: np.ndarray, q_blocks: np.ndarray) -> np.ndarray:
    """Apply block-diagonal orthogonal transform `y_b = x_b @ Q_b` along last axis."""
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    n_blocks, blk, _ = q_blocks.shape
    k = n_blocks * blk
    if orig_shape[-1] != k:
        raise ValueError(f"Last dim {orig_shape[-1]} != {k}")
    reshaped = arr.reshape(-1, n_blocks, blk).transpose(1, 0, 2)  # (n_blocks, N, blk)
    out = np.matmul(reshaped, q_blocks).transpose(1, 0, 2)
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Exact GGML Quantization Simulators (Q4_K, Q8_K, Q8_0, SQ8)
# ---------------------------------------------------------------------------


def _nearest_int_f32(x: np.ndarray) -> np.ndarray:
    """C99 roundf (round half away from zero), matching `ggml-quants.c`."""
    x32 = np.asarray(x, dtype=np.float32)
    return np.trunc(x32 + np.copysign(np.float32(0.5), x32))


def _fp16_round_f32(x: np.ndarray) -> np.ndarray:
    fp16_max = np.float32(np.finfo(np.float16).max)
    return np.clip(np.asarray(x, dtype=np.float32), -fp16_max, fp16_max).astype(np.float16).astype(
        np.float32
    )


def _make_qkx2_quants_vec(
    blocks: np.ndarray,
    weights: np.ndarray,
    *,
    nmax: int = 15,
    rmin: float = -1.0,
    rdelta: float = 0.1,
    nstep: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact `make_qkx2_quants` (`ggml-quants.c:799-878`) for shape `(..., 32)`."""
    x = np.asarray(blocks, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)

    b_min = np.minimum(np.min(x, axis=-1), np.float32(0.0))
    b_max = np.max(x, axis=-1)
    span = b_max - b_min
    nonzero = span > np.float32(0.0)
    safe_span = np.where(nonzero, span, np.float32(1.0))

    sum_w = np.sum(w, axis=-1)
    sum_x = np.sum(w * x, axis=-1)

    iscale0 = np.where(nonzero, np.float32(nmax) / safe_span, np.float32(0.0))
    scale = np.where(nonzero, safe_span / np.float32(nmax), np.float32(0.0))
    best_min = b_min.copy()

    l0 = np.clip(_nearest_int_f32(iscale0[..., None] * (x - b_min[..., None])), 0.0, float(nmax))
    diff0 = scale[..., None] * l0 + b_min[..., None] - x
    best_err = np.sum(w * (diff0 * diff0), axis=-1)

    for step in range(nstep + 1):
        iscale = np.where(
            nonzero,
            np.float32(rmin + rdelta * step + nmax) / safe_span,
            np.float32(0.0),
        )
        l_try = np.clip(
            _nearest_int_f32(iscale[..., None] * (x - b_min[..., None])),
            np.float32(0.0),
            np.float32(nmax),
        )
        wl = w * l_try
        sum_l = np.sum(wl, axis=-1)
        sum_l2 = np.sum(wl * l_try, axis=-1)
        sum_xl = np.sum(wl * x, axis=-1)

        det = sum_w * sum_l2 - sum_l * sum_l
        valid = nonzero & (det > np.float32(0.0))
        safe_det = np.where(valid, det, np.float32(1.0))

        this_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_det
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_det

        clamp_min = this_min > np.float32(0.0)
        safe_l2 = np.where(sum_l2 > np.float32(0.0), sum_l2, np.float32(1.0))
        this_scale = np.where(clamp_min, sum_xl / safe_l2, this_scale)
        this_min = np.where(clamp_min, np.float32(0.0), this_min)

        diff = this_scale[..., None] * l_try + this_min[..., None] - x
        cur_err = np.sum(w * (diff * diff), axis=-1)

        better = valid & (cur_err < best_err)
        best_err = np.where(better, cur_err, best_err)
        scale = np.where(better, this_scale, scale)
        best_min = np.where(better, this_min, best_min)

    the_min = np.where(nonzero, -best_min, -b_min)
    scale = np.where(nonzero, np.maximum(scale, np.float32(0.0)), np.float32(0.0))
    return scale.astype(np.float32), the_min.astype(np.float32)


@dataclass(frozen=True)
class Q4KQuantized:
    dequant: np.ndarray        # (R, K) float32
    d_super: np.ndarray        # (R, n_sb) float32 (FP16-rounded)
    dmin_super: np.ndarray     # (R, n_sb) float32 (FP16-rounded)
    sc_q: np.ndarray           # (R, n_sb, 8) uint8 in [0..63]
    m_q: np.ndarray            # (R, n_sb, 8) uint8 in [0..63]
    qs: np.ndarray             # (R, n_sb, 8, 32) uint8 in [0..15]


def quantize_q4_K(w_2d: np.ndarray) -> Q4KQuantized:
    """Exact vectorized GGML `quantize_row_q4_K_ref` (`ggml-quants.c:1457-1551`)."""
    f32 = np.ascontiguousarray(w_2d, dtype=np.float32)
    is_1d = f32.ndim == 1
    if is_1d:
        f32 = f32[None, :]
    n_rows, k = f32.shape
    if k % QK_K != 0:
        raise ValueError(f"Q4_K requires K divisible by {QK_K}, got K={k}")
    n_sb = k // QK_K

    blocks = f32.reshape(n_rows, n_sb, 8, 32)
    av_x = np.sqrt(np.mean(blocks * blocks, axis=-1, keepdims=True))
    weights = av_x + np.abs(blocks)

    scales, mins = _make_qkx2_quants_vec(blocks, weights, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20)
    max_scale = np.max(scales, axis=-1)  # (R, n_sb)
    max_min = np.max(mins, axis=-1)

    inv_scale = np.where(
        max_scale > np.float32(0.0),
        np.float32(63.0) / np.where(max_scale > np.float32(0.0), max_scale, np.float32(1.0)),
        np.float32(0.0),
    )
    inv_min = np.where(
        max_min > np.float32(0.0),
        np.float32(63.0) / np.where(max_min > np.float32(0.0), max_min, np.float32(1.0)),
        np.float32(0.0),
    )

    sc_q = np.clip(_nearest_int_f32(inv_scale[..., None] * scales), 0.0, 63.0).astype(np.uint8)
    m_q = np.clip(_nearest_int_f32(inv_min[..., None] * mins), 0.0, 63.0).astype(np.uint8)

    d_super = _fp16_round_f32(max_scale / np.float32(63.0))
    dmin_super = _fp16_round_f32(max_min / np.float32(63.0))

    d_eff = d_super[..., None] * sc_q.astype(np.float32)  # (R, n_sb, 8)
    dm_eff = dmin_super[..., None] * m_q.astype(np.float32)

    nz_d = d_eff > np.float32(0.0)
    safe_d = np.where(nz_d, d_eff, np.float32(1.0))
    qs_f = np.where(
        nz_d[..., None],
        np.clip(_nearest_int_f32((blocks + dm_eff[..., None]) / safe_d[..., None]), 0.0, 15.0),
        np.float32(0.0),
    )
    qs = qs_f.astype(np.uint8)
    dq = (d_eff[..., None] * qs.astype(np.float32) - dm_eff[..., None]).reshape(n_rows, k)
    if is_1d:
        dq = dq[0]
    return Q4KQuantized(
        dequant=np.ascontiguousarray(dq, dtype=np.float32),
        d_super=d_super,
        dmin_super=dmin_super,
        sc_q=sc_q,
        m_q=m_q,
        qs=qs,
    )


@dataclass(frozen=True)
class Q8KQuantized:
    dequant: np.ndarray     # (..., K) float32
    d: np.ndarray           # (..., n_blocks) float32
    qs: np.ndarray          # (..., n_blocks, group_size) int8
    amax: np.ndarray        # (..., n_blocks) float32
    group_size: int
    clip_beta: float


def quantize_q8_K(
    x: np.ndarray,
    *,
    group_size: int = QK_K,
    clip_beta: float = 1.0,
) -> Q8KQuantized:
    """Exact GGML `quantize_row_q8_K_ref` (`ggml-quants.c:2768-2816`) at block size `group_size`.

    At `group_size=256, clip_beta=1.0`, matches GGML `Q8_K` (`iscale = -127/max`,
    `qs = min(127, nearest_int(iscale * x))`, FP32 `d = 1/iscale`) bit-faithfully.
    """
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = f32.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Q8_K requires K={k} divisible by group_size={group_size}")
    n_blocks = k // group_size
    blocks = f32.reshape(-1, n_blocks, group_size)

    abs_blocks = np.abs(blocks)
    argmax = np.argmax(abs_blocks, axis=-1)
    idx_row = np.arange(blocks.shape[0])[:, None]
    idx_blk = np.arange(n_blocks)[None, :]
    signed_max = blocks[idx_row, idx_blk, argmax]
    amax = np.abs(signed_max)

    eff_max = signed_max * np.float32(clip_beta)
    nz = amax > np.float32(0.0)
    safe_eff = np.where(nz, eff_max, np.float32(1.0))
    iscale = np.where(nz, np.float32(-127.0) / safe_eff, np.float32(0.0))

    v = _nearest_int_f32(iscale[..., None] * blocks)
    # Clamp to [-127, 127] (when clip_beta == 1.0, v >= -127 already; when < 1.0, symmetric clip).
    qs = np.clip(v, np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    d = np.where(nz, np.float32(1.0) / np.where(nz, iscale, np.float32(1.0)), np.float32(0.0))
    dq = np.where(nz[..., None], d[..., None] * qs.astype(np.float32), np.float32(0.0))

    lead_shape = orig_shape[:-1]
    return Q8KQuantized(
        dequant=np.ascontiguousarray(dq.reshape(orig_shape), dtype=np.float32),
        d=d.reshape(*lead_shape, n_blocks).astype(np.float32),
        qs=qs.reshape(*lead_shape, n_blocks, group_size),
        amax=amax.reshape(*lead_shape, n_blocks).astype(np.float32),
        group_size=group_size,
        clip_beta=float(clip_beta),
    )


def vec_dot_q4_K_q8_K_exact(q4k: Q4KQuantized, q8k: Q8KQuantized) -> np.ndarray:
    """Exact integer-accumulated GGML `Q4_K x Q8_K` matvec (`(R, K) @ (T, K)^T -> (T, R)`)."""
    if q8k.group_size != QK_K:
        raise ValueError(f"vec_dot_q4_K_q8_K_exact requires Q8_K group_size={QK_K}")
    # q4k.qs: (R, n_sb, 8, 32) uint8; q8k.qs: (T, n_sb, 256) -> (T, n_sb, 8, 32) int8
    qs4 = q4k.qs.astype(np.int32)
    sc4 = q4k.sc_q.astype(np.int32)
    m4 = q4k.m_q.astype(np.int32)

    qs8 = q8k.qs
    if qs8.ndim == 2:
        qs8 = qs8[None, ...]
    t_dim, n_sb, _ = qs8.shape
    qs8_sub = qs8.reshape(t_dim, n_sb, 8, 32).astype(np.int32)
    # bsums: two 16-element sums per 32-subblock, summed to sub-block sum
    bsums_32 = np.sum(qs8_sub, axis=-1)  # (T, n_sb, 8) int32

    d8 = q8k.d.reshape(t_dim, n_sb)  # (T, n_sb) float32
    # Integer dot per sub-block: sum_l q4[r, s, j, l] * q8[t, s, j, l]
    sub_dot = np.einsum("rsjl,tsjl->trsj", qs4, qs8_sub, optimize=True)
    pos_int = np.sum(sub_dot * sc4[None, :, :, :], axis=-1)  # (T, R, n_sb) int64/int32
    neg_int = np.sum(bsums_32[:, None, :, :] * m4[None, :, :, :], axis=-1)  # (T, R, n_sb)

    scale_pos = q4k.d_super[None, :, :] * d8[:, None, :]
    scale_neg = q4k.dmin_super[None, :, :] * d8[:, None, :]
    out = np.sum(
        scale_pos * pos_int.astype(np.float32) - scale_neg * neg_int.astype(np.float32),
        axis=-1,
    )
    return out.astype(np.float32)


def quantize_q8_0(x: np.ndarray, *, clip_beta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact GGML `quantize_row_q8_0_ref` (`ggml-quants.c:276-299`), returning `(dequant, amax)`."""
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = f32.shape
    k = orig_shape[-1]
    if k % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires K={k} divisible by {QK8_0}")
    n_blocks = k // QK8_0
    blocks = f32.reshape(-1, n_blocks, QK8_0)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    d = _fp16_round_f32(amax * np.float32(clip_beta / 127.0))
    nz = d > np.float32(0.0)
    inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(_nearest_int_f32(blocks * inv_d), np.float32(-127.0), np.float32(127.0))
    dq = np.where(nz, qs * d, np.float32(0.0))
    return (
        np.ascontiguousarray(dq.reshape(orig_shape), dtype=np.float32),
        amax.reshape(*orig_shape[:-1], n_blocks).astype(np.float32),
    )


def quantize_per_row_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact symmetric per-row (per-output-channel / per-token) INT8 (`[-127, 127]`, FP32 scale)."""
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = f32.shape
    rows = f32.reshape(-1, orig_shape[-1])
    amax = np.max(np.abs(rows), axis=-1, keepdims=True)
    d = amax / np.float32(127.0)
    nz = d > np.float32(0.0)
    inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(_nearest_int_f32(rows * inv_d), np.float32(-127.0), np.float32(127.0))
    dq = np.where(nz, qs * d, np.float32(0.0))
    return (
        np.ascontiguousarray(dq.reshape(orig_shape), dtype=np.float32),
        d.reshape(orig_shape[:-1]).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Realistic Heavy-Tailed Correlated Activation Calibration & Statistics
# ---------------------------------------------------------------------------


def excess_kurtosis(x: np.ndarray, axis: int = -1) -> float:
    """Mean Fisher excess kurtosis (`normal = 0.0`) along `axis`."""
    arr = np.asarray(x, dtype=np.float64)
    mean = np.mean(arr, axis=axis, keepdims=True)
    centered = arr - mean
    m2 = np.mean(centered**2, axis=axis)
    m4 = np.mean(centered**4, axis=axis)
    valid = m2 > 1e-24
    if not np.any(valid):
        return 0.0
    kurt = np.where(valid, m4 / np.where(valid, m2 * m2, 1.0) - 3.0, 0.0)
    return float(np.mean(kurt[valid]))


def build_self_contained_channel_rms(
    w_rows: np.ndarray,
    *,
    seed: int,
    outlier_frac: float = 0.004,
    outlier_gain_range: tuple[float, float] = (15.0, 60.0),
) -> np.ndarray:
    """Build a realistic self-contained per-channel RMS profile from real weight norms + outliers."""
    w64 = np.asarray(w_rows, dtype=np.float64)
    k = w64.shape[-1]
    rng = np.random.default_rng(seed)

    # Empirical inverse-norm weighting captures real weight-activation compensation structure.
    col_rms = np.sqrt(np.mean(w64**2, axis=0))
    med_col = max(float(np.median(col_rms)), 1e-8)
    inv_comp = np.clip((med_col / np.maximum(col_rms, 1e-8)) ** 0.35, 0.4, 3.0)

    # Log-normal base channel spread (typical post-RMSNorm hidden distribution).
    base_spread = np.exp(rng.normal(0.0, 0.45, size=k))
    rms = inv_comp * base_spread

    # Persistent heavy outlier channels (matching real Qwen3.8-27B empirical sparsity).
    n_out = max(4, int(round(outlier_frac * k)))
    out_idx = rng.choice(k, size=n_out, replace=False)
    gains = np.exp(
        rng.uniform(math.log(outlier_gain_range[0]), math.log(outlier_gain_range[1]), size=n_out)
    )
    rms[out_idx] *= gains
    # Normalize median to ~0.35 (typical Qwen3.8 hidden RMS scale).
    rms = rms * (0.35 / max(float(np.median(rms)), 1e-12))
    return rms.astype(np.float32)


def synthesize_heavy_tailed_activations(
    w_rows: np.ndarray,
    channel_rms: np.ndarray,
    *,
    n_cal: int = 256,
    n_eval: int = 256,
    seed: int = 20261130,
    df_student_t: float = 4.0,
    intra_block_rho: float = 0.72,
    svd_rank: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated heavy-tailed `(X_cal, X_eval)` matching `channel_rms` & real `W` SVD.

    Combines three realistic LLM activation structures:
    1. Right-singular subspace of the real weight matrix `W` (low-rank manifold correlation).
    2. Intra-32-block correlated AR(1)/factor covariance (`rho = intra_block_rho`), creating
       genuine non-diagonal intra-block covariance where `KLT + H_32` differs from plain `H_32`.
    3. Heavy-tailed Student-t (`df = df_student_t`) per-token innovations scaled by `channel_rms`.
    """
    w64 = np.asarray(w_rows, dtype=np.float64)
    if w64.ndim == 1:
        w64 = w64[None, :]
    n_rows, k = w64.shape
    rms = np.asarray(channel_rms, dtype=np.float64)
    if rms.shape != (k,):
        raise ValueError(f"channel_rms shape {rms.shape} != ({k},)")

    n_total = n_cal + n_eval
    rng = np.random.default_rng(seed)

    # 1. Real weight right-singular subspace (fast float32 thin SVD on W: R x K where R <= 64).
    rank = min(svd_rank, n_rows, k)
    if rank >= 1 and float(np.linalg.norm(w64)) > 0.0:
        w32_svd = w64.astype(np.float32)
        _, _, vt = np.linalg.svd(w32_svd, full_matrices=False)
        v_top = vt[:rank, :].astype(np.float64)  # (rank, K)
        # Heavy-tailed low-rank token scores
        t_scores = rng.standard_t(df=df_student_t, size=(n_total, rank))
        z_svd = (t_scores @ v_top) * math.sqrt(float(k) / float(rank))
    else:
        z_svd = np.zeros((n_total, k), dtype=np.float64)

    # 2. Intra-32-block correlated AR(1) covariance (shared structure across cal/eval, disjoint samples).
    blk = 32
    idx = np.arange(blk)
    ar1_cov = intra_block_rho ** np.abs(idx[:, None] - idx[None, :])
    chol_t = np.ascontiguousarray(np.linalg.cholesky(ar1_cov).T, dtype=np.float64)  # (32, 32)
    n_blocks = k // blk
    raw_t = rng.standard_t(df=df_student_t, size=(n_total, n_blocks, blk))
    # Scale Student-t to unit variance: Var(t_df) = df / (df - 2).
    t_std = math.sqrt(df_student_t / max(df_student_t - 2.0, 0.5))
    raw_t /= t_std
    z_corr = (raw_t @ chol_t).reshape(n_total, k)

    # 3. Independent heavy-tailed residual.
    z_ind = rng.standard_t(df=df_student_t, size=(n_total, k)) / t_std

    # Mix components (0.35 SVD subspace + 0.75 intra-block correlated + 0.55 independent).
    z = 0.35 * z_svd + 0.75 * z_corr + 0.55 * z_ind
    # Match empirical per-channel RMS cleanly (using global scale per channel).
    col_emp_rms = np.sqrt(np.mean(z**2, axis=0))
    z = z / np.maximum(col_emp_rms, 1e-12)[None, :]
    x = (z * rms[None, :]).astype(np.float32)
    return x[:n_cal].copy(), x[n_cal:].copy()


def paired_bootstrap_stats(
    arm_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> dict[str, float]:
    """Paired bootstrap statistics for `improvement = ctrl_vals - arm_vals` (positive = arm beats ctrl)."""
    a = np.asarray(arm_vals, dtype=np.float64)
    c = np.asarray(ctrl_vals, dtype=np.float64)
    if a.shape != c.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape} vs {c.shape}")
    diff = c - a  # positive => arm has LOWER error than control
    mean_imp = float(np.mean(diff))
    ctrl_mean = float(np.mean(c))
    arm_mean = float(np.mean(a))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boot_imp = np.mean(diff[idx], axis=1)
    se = float(np.std(boot_imp, ddof=1))
    ci_lo = float(np.percentile(boot_imp, 2.5))
    ci_hi = float(np.percentile(boot_imp, 97.5))
    z_score = mean_imp / se if se > 1e-30 else (math.copysign(999.0, mean_imp) if abs(mean_imp) > 0 else 0.0)
    rel_red_pct = (100.0 * mean_imp / ctrl_mean) if abs(ctrl_mean) > 1e-30 else 0.0

    return {
        "arm_mean": arm_mean,
        "ctrl_mean": ctrl_mean,
        "improvement": mean_imp,
        "rel_reduction_pct": rel_red_pct,
        "paired_bootstrap_se": se,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "z_score": float(z_score),
        "beats_ctrl_gt_1sigma": bool(mean_imp > se and se > 0.0),
        "beats_ctrl_gt_2sigma": bool(mean_imp > 2.0 * se and ci_lo > 0.0),
    }


# ---------------------------------------------------------------------------
# Exact Forward KL Divergence (dKLD) Computation
# ---------------------------------------------------------------------------


def exact_forward_kld_per_token(logits_ref: np.ndarray, logits_cand: np.ndarray) -> np.ndarray:
    """Compute exact per-token forward KL divergence `D_KL(softmax(ref) || softmax(cand))` in nats."""
    lr = np.asarray(logits_ref, dtype=np.float64)
    lc = np.asarray(logits_cand, dtype=np.float64)
    if lr.shape != lc.shape or lr.ndim != 2:
        raise ValueError(f"Expected matching 2D logit matrices, got {lr.shape} vs {lc.shape}")

    lr_shift = lr - np.max(lr, axis=-1, keepdims=True)
    lc_shift = lc - np.max(lc, axis=-1, keepdims=True)

    log_zr = np.log(np.sum(np.exp(lr_shift), axis=-1, keepdims=True))
    log_zc = np.log(np.sum(np.exp(lc_shift), axis=-1, keepdims=True))

    log_pr = lr_shift - log_zr
    log_pc = lc_shift - log_zc
    pr = np.exp(log_pr)

    kld = np.sum(pr * (log_pr - log_pc), axis=-1)
    return np.maximum(kld, 0.0)


def reference_entropy_nats(logits_ref: np.ndarray) -> np.ndarray:
    lr = np.asarray(logits_ref, dtype=np.float64)
    lr_shift = lr - np.max(lr, axis=-1, keepdims=True)
    log_p = lr_shift - np.log(np.sum(np.exp(lr_shift), axis=-1, keepdims=True))
    p = np.exp(log_p)
    return np.maximum(-np.sum(p * log_p, axis=-1), 0.0)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    rms = np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + eps)
    return (x64 / rms) * w64[None, :]


def calibrate_logit_temperature(
    logits_raw: np.ndarray,
    target_entropy_nats: float = 2.2,
) -> float:
    """Find a positive scale factor so mean reference entropy matches realistic LLM entropy (~2.2 nats)."""
    lr = np.asarray(logits_raw, dtype=np.float64)
    std = float(np.std(lr))
    if std < 1e-12:
        return 1.0
    lo, hi = 0.05 / std, 25.0 / std
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        ent = float(np.mean(reference_entropy_nats(lr * mid)))
        if ent > target_entropy_nats:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------------------
# Core QUANT-ROT-1 Evaluation Engine
# ---------------------------------------------------------------------------


def _apply_arm_transform(
    arr: np.ndarray,
    arm: str,
    *,
    perm: np.ndarray,
    klt32: dict[str, Any],
    klt256: dict[str, Any] | None = None,
) -> np.ndarray:
    if arm == "no_rotation":
        return np.asarray(arr, dtype=np.float64)
    if arm == "hadamard_32":
        return fwht_blocks(arr, block_size=32)
    if arm == "mag_sorted_perm":
        return np.asarray(arr, dtype=np.float64)[..., perm]
    if arm == "klt_plus_hadamard":
        return apply_block_ortho(arr, klt32["q_blocks"])
    if arm == "hadamard_256":
        return fwht_blocks(arr, block_size=256)
    if arm == "klt_256_plus_h256":
        if klt256 is None:
            raise ValueError("klt256 transform not supplied")
        return apply_block_ortho(arr, klt256["q_blocks"])
    raise ValueError(f"Unknown arm={arm!r}")


def _compute_activation_window_metrics(
    x_rot: np.ndarray,
    *,
    group_size: int,
    use_q8_0_fp16: bool = False,
) -> dict[str, Any]:
    """Measure per-token activation quantization error, block amax, clipping error, and scale flatness."""
    x32 = np.asarray(x_rot, dtype=np.float32)
    if use_q8_0_fp16:
        if group_size != 32:
            raise ValueError("Q8_0 FP16 mode requires group_size=32")
        dq, amax = quantize_q8_0(x32, clip_beta=1.0)
        dq_clip, _ = quantize_q8_0(x32, clip_beta=0.90)
    else:
        q_unclip = quantize_q8_K(x32, group_size=group_size, clip_beta=1.0)
        q_clip = quantize_q8_K(x32, group_size=group_size, clip_beta=0.90)
        dq = q_unclip.dequant
        amax = q_unclip.amax
        dq_clip = q_clip.dequant

    err = dq.astype(np.float64) - x32.astype(np.float64)
    err_clip = dq_clip.astype(np.float64) - x32.astype(np.float64)
    x_norm2 = np.sum(x32.astype(np.float64) ** 2, axis=-1)
    safe_norm2 = np.maximum(x_norm2, 1e-24)

    per_tok_mse = np.mean(err**2, axis=-1)
    per_tok_rel_l2 = np.sqrt(np.sum(err**2, axis=-1) / safe_norm2)
    per_tok_clip_mse = np.mean(err_clip**2, axis=-1)

    # Block crest factor (amax / rms) & scale flatness ||d - mean(d)||_2 / ||d||_2
    t_dim, k = x32.shape
    blocks = x32.astype(np.float64).reshape(t_dim, k // group_size, group_size)
    blk_rms = np.sqrt(np.mean(blocks**2, axis=-1))
    crest = amax.astype(np.float64) / np.maximum(blk_rms, 1e-12)

    amax64 = amax.astype(np.float64)
    d_mean = np.mean(amax64, axis=-1, keepdims=True)
    flatness = np.linalg.norm(amax64 - d_mean, axis=-1) / np.maximum(
        np.linalg.norm(amax64, axis=-1), 1e-24
    )

    # Saturation/clipping tail fraction at beta=0.90 (fraction of entries exceeding 0.90 * block amax)
    clip_thresh = 0.90 * amax64[..., None]
    clipped_frac = float(np.mean(np.abs(blocks) > clip_thresh))
    clipping_excess_mse = np.maximum(per_tok_clip_mse - per_tok_mse, 0.0)

    return {
        "dequant": dq,
        "per_tok_mse": per_tok_mse,
        "per_tok_rel_l2": per_tok_rel_l2,
        "per_tok_clip_mse": per_tok_clip_mse,
        "per_tok_clipping_excess_mse": clipping_excess_mse,
        "block_amax_mean": float(np.mean(amax64)),
        "block_amax_p99": float(np.percentile(amax64, 99)),
        "block_crest_mean": float(np.mean(crest)),
        "block_crest_p99": float(np.percentile(crest, 99)),
        "scale_flatness_l2_mean": float(np.mean(flatness)),
        "clipped_elem_frac_beta090": clipped_frac,
        "excess_kurtosis": excess_kurtosis(x32, axis=-1),
    }


def evaluate_quant_rot_tensor(
    tensor_name: str,
    w_rows: np.ndarray,
    x_cal: np.ndarray,
    x_eval: np.ndarray,
    *,
    output_head_w: np.ndarray | None = None,
    output_norm_w: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 20261130,
    include_256_diagnostics: bool = True,
) -> dict[str, Any]:
    """Run the complete 4-arm QUANT-ROT-1 probe + granularity sweep on one real weight tensor."""
    w32 = np.ascontiguousarray(w_rows, dtype=np.float32)
    if w32.ndim == 1:
        w32 = w32[None, :]
    n_rows, k = w32.shape

    # Fit calibration-only transforms (strictly zero leakage from x_eval).
    perm = fit_mag_sorted_perm(x_cal)
    klt32 = fit_block_klt_plus_hadamard(x_cal, block_size=32)
    klt256 = (
        fit_block_klt_plus_hadamard(x_cal, block_size=256)
        if include_256_diagnostics and (k % 256 == 0)
        else None
    )

    arms_to_run = list(PRIMARY_ARMS)
    if include_256_diagnostics and klt256 is not None:
        arms_to_run.extend(["hadamard_256", "klt_256_plus_h256"])

    # Exact FP32 reference outputs: (T_eval, R)
    y_ref = (x_eval.astype(np.float64) @ w32.astype(np.float64).T)
    y_ref_norm2 = np.maximum(np.sum(y_ref**2, axis=-1), 1e-24)

    # Prepare downstream logit head for exact dKLD.
    # If this tensor IS output.weight, its outputs ARE logits directly.
    # Otherwise project row outputs through real output_norm + output.weight (or deterministic orthogonal head).
    is_lm_head = tensor_name == "output.weight"
    head_proj_mat: np.ndarray | None = None
    head_t_f32: np.ndarray | None = (
        np.ascontiguousarray(output_head_w.T, dtype=np.float32)
        if output_head_w is not None
        else None
    )
    logit_scale: float = 1.0
    logits_ref: np.ndarray | None = None
    h_base: np.ndarray | None = None

    if is_lm_head:
        logit_scale = calibrate_logit_temperature(y_ref, target_entropy_nats=2.2)
        logits_ref = y_ref * logit_scale
    elif head_t_f32 is not None and output_norm_w is not None:
        # Real Qwen3.8-27B output_norm + output.weight downstream dKLD!
        rng_d = np.random.default_rng(seed + 7919)
        d_model = int(output_norm_w.shape[0])
        if n_rows == d_model:
            # Direct residual-stream writer (full matrix).
            h_base = rng_d.normal(0.0, float(np.std(y_ref)) * 1.5, size=y_ref.shape)
            h_ref = rms_norm(h_base + y_ref, output_norm_w)
            raw_logits = (h_ref.astype(np.float32) @ head_t_f32).astype(np.float64)
        else:
            # Sub-sampled rows: embed cleanly into d_model via orthonormal columns of head basis.
            q_embed = rng_d.standard_normal((n_rows, d_model))
            q_embed, _ = np.linalg.qr(q_embed.T, mode="reduced")  # (d_model, n_rows)
            head_proj_mat = q_embed.T  # (n_rows, d_model)
            h_base = rng_d.normal(0.0, float(np.std(y_ref)) * 1.5, size=(y_ref.shape[0], d_model))
            h_ref = rms_norm(h_base + y_ref @ head_proj_mat, output_norm_w)
            raw_logits = (h_ref.astype(np.float32) @ head_t_f32).astype(np.float64)
        logit_scale = calibrate_logit_temperature(raw_logits, target_entropy_nats=2.2)
        logits_ref = raw_logits * logit_scale

    # Pre-transform weights & activations once per arm and quantize weights to exact GGML Q4_K.
    arm_data: dict[str, dict[str, Any]] = {}
    q4k_int_dot_max_rel_diff = 0.0

    for arm in arms_to_run:
        w_rot = _apply_arm_transform(w32, arm, perm=perm, klt32=klt32, klt256=klt256).astype(
            np.float32
        )
        x_rot = _apply_arm_transform(x_eval, arm, perm=perm, klt32=klt32, klt256=klt256).astype(
            np.float32
        )
        q4k = quantize_q4_K(w_rot)
        w_q4k = q4k.dequant
        if w_q4k.ndim == 1:
            w_q4k = w_q4k[None, :]

        # Weight-only Q4_K error on rotated coordinates
        w_err_rel_l2 = float(
            np.linalg.norm(w_q4k.astype(np.float64) - w_rot.astype(np.float64))
            / max(float(np.linalg.norm(w_rot.astype(np.float64))), 1e-24)
        )
        y_w_only = x_rot.astype(np.float64) @ w_q4k.astype(np.float64).T
        y_w_err_mse = np.mean((y_w_only - y_ref) ** 2, axis=-1)
        y_w_err_rel_l2 = np.sqrt(np.sum((y_w_only - y_ref) ** 2, axis=-1) / y_ref_norm2)

        gran_results: dict[str, Any] = {}
        for g in GRANULARITY_SWEEP:
            act_m = _compute_activation_window_metrics(x_rot, group_size=g, use_q8_0_fp16=False)
            x_q = act_m["dequant"].astype(np.float64)

            # Verify exact integer vec_dot_q4_K_q8_K at g=256 on control & first 16 tokens
            if g == 256 and arm == "no_rotation":
                q8k_check = quantize_q8_K(x_rot[: min(16, x_rot.shape[0])], group_size=256)
                y_int = vec_dot_q4_K_q8_K_exact(q4k, q8k_check).astype(np.float64)
                y_flt = x_q[: y_int.shape[0]] @ w_q4k.astype(np.float64).T
                rel_diff = float(
                    np.linalg.norm(y_int - y_flt) / max(float(np.linalg.norm(y_flt)), 1e-24)
                )
                q4k_int_dot_max_rel_diff = max(q4k_int_dot_max_rel_diff, rel_diff)

            # Activation-only row output error: w_rot @ Q_g(x_rot) - y_ref
            y_act_only = x_q @ w_rot.astype(np.float64).T
            y_act_mse = np.mean((y_act_only - y_ref) ** 2, axis=-1)
            y_act_rel_l2 = np.sqrt(np.sum((y_act_only - y_ref) ** 2, axis=-1) / y_ref_norm2)

            # Joint Q4_K x Q8_K(g) row output error: Q4_K(w_rot) @ Q_g(x_rot) - y_ref
            y_joint = x_q @ w_q4k.astype(np.float64).T
            y_joint_mse = np.mean((y_joint - y_ref) ** 2, axis=-1)
            y_joint_rel_l2 = np.sqrt(np.sum((y_joint - y_ref) ** 2, axis=-1) / y_ref_norm2)

            # Exact downstream dKLD (both activation-only and joint Q4_K x Q8_K)
            kld_joint: np.ndarray | None = None
            kld_act_only: np.ndarray | None = None
            if logits_ref is not None:
                if is_lm_head:
                    logits_j = y_joint * logit_scale
                    logits_a = y_act_only * logit_scale
                else:
                    assert head_t_f32 is not None and output_norm_w is not None and h_base is not None
                    if head_proj_mat is None:
                        h_j = rms_norm(h_base + y_joint, output_norm_w)
                        h_a = rms_norm(h_base + y_act_only, output_norm_w)
                    else:
                        h_j = rms_norm(h_base + y_joint @ head_proj_mat, output_norm_w)
                        h_a = rms_norm(h_base + y_act_only @ head_proj_mat, output_norm_w)
                    logits_j = (h_j.astype(np.float32) @ head_t_f32).astype(np.float64) * logit_scale
                    logits_a = (h_a.astype(np.float32) @ head_t_f32).astype(np.float64) * logit_scale
                kld_joint = exact_forward_kld_per_token(logits_ref, logits_j)
                kld_act_only = exact_forward_kld_per_token(logits_ref, logits_a)

            gran_results[f"g{g}"] = {
                "group_size": g,
                "act_mse_vec": act_m["per_tok_mse"],
                "act_rel_l2_vec": act_m["per_tok_rel_l2"],
                "act_clip_mse_vec": act_m["per_tok_clip_mse"],
                "act_clip_excess_mse_vec": act_m["per_tok_clipping_excess_mse"],
                "y_act_only_mse_vec": y_act_mse,
                "y_act_only_rel_l2_vec": y_act_rel_l2,
                "y_joint_mse_vec": y_joint_mse,
                "y_joint_rel_l2_vec": y_joint_rel_l2,
                "kld_joint_vec": kld_joint,
                "kld_act_only_vec": kld_act_only,
                "block_amax_mean": act_m["block_amax_mean"],
                "block_amax_p99": act_m["block_amax_p99"],
                "block_crest_mean": act_m["block_crest_mean"],
                "block_crest_p99": act_m["block_crest_p99"],
                "scale_flatness_l2_mean": act_m["scale_flatness_l2_mean"],
                "clipped_elem_frac_beta090": act_m["clipped_elem_frac_beta090"],
                "excess_kurtosis": act_m["excess_kurtosis"],
            }

        # Also evaluate exact GGML Q8_0 (g=32, FP16 scale) on activations
        act_q80 = _compute_activation_window_metrics(x_rot, group_size=32, use_q8_0_fp16=True)
        y_q80_joint = act_q80["dequant"].astype(np.float64) @ w_q4k.astype(np.float64).T
        y_q80_joint_rel_l2 = np.sqrt(np.sum((y_q80_joint - y_ref) ** 2, axis=-1) / y_ref_norm2)

        arm_data[arm] = {
            "w_q4k_rel_l2": w_err_rel_l2,
            "w_rot_excess_kurtosis": excess_kurtosis(w_rot, axis=-1),
            "y_weight_only_mse_vec": y_w_err_mse,
            "y_weight_only_rel_l2_vec": y_w_err_rel_l2,
            "granularities": gran_results,
            "q8_0_fp16_g32": {
                "act_mse_vec": act_q80["per_tok_mse"],
                "act_rel_l2_vec": act_q80["per_tok_rel_l2"],
                "y_joint_rel_l2_vec": y_q80_joint_rel_l2,
                "block_amax_mean": act_q80["block_amax_mean"],
            },
        }

    # Summarize every arm vs `no_rotation` control with paired bootstrap SE across held-out tokens.
    ctrl = arm_data["no_rotation"]
    arms_summary: dict[str, Any] = {}
    for arm in arms_to_run:
        ad = arm_data[arm]
        g_out: dict[str, Any] = {}
        for g in GRANULARITY_SWEEP:
            gk = f"g{g}"
            ga = ad["granularities"][gk]
            gc = ctrl["granularities"][gk]
            entry: dict[str, Any] = {
                "group_size": g,
                "act_window_mse": paired_bootstrap_stats(
                    ga["act_mse_vec"], gc["act_mse_vec"], n_boot=n_boot, seed=seed + g
                ),
                "act_window_rel_l2": paired_bootstrap_stats(
                    ga["act_rel_l2_vec"], gc["act_rel_l2_vec"], n_boot=n_boot, seed=seed + g + 1
                ),
                "act_clip_beta090_mse": paired_bootstrap_stats(
                    ga["act_clip_mse_vec"], gc["act_clip_mse_vec"], n_boot=n_boot, seed=seed + g + 2
                ),
                "row_out_act_only_rel_l2": paired_bootstrap_stats(
                    ga["y_act_only_rel_l2_vec"],
                    gc["y_act_only_rel_l2_vec"],
                    n_boot=n_boot,
                    seed=seed + g + 3,
                ),
                "row_out_joint_q4k_rel_l2": paired_bootstrap_stats(
                    ga["y_joint_rel_l2_vec"],
                    gc["y_joint_rel_l2_vec"],
                    n_boot=n_boot,
                    seed=seed + g + 4,
                ),
                "row_out_joint_q4k_mse": paired_bootstrap_stats(
                    ga["y_joint_mse_vec"],
                    gc["y_joint_mse_vec"],
                    n_boot=n_boot,
                    seed=seed + g + 5,
                ),
                "block_amax_mean": ga["block_amax_mean"],
                "block_amax_p99": ga["block_amax_p99"],
                "block_amax_ratio_vs_ctrl": (
                    ga["block_amax_mean"] / max(gc["block_amax_mean"], 1e-24)
                ),
                "block_crest_mean": ga["block_crest_mean"],
                "block_crest_p99": ga["block_crest_p99"],
                "scale_flatness_l2_mean": ga["scale_flatness_l2_mean"],
                "clipped_elem_frac_beta090": ga["clipped_elem_frac_beta090"],
                "excess_kurtosis": ga["excess_kurtosis"],
            }
            if ga["kld_joint_vec"] is not None and gc["kld_joint_vec"] is not None:
                entry["dkld_joint_nats"] = paired_bootstrap_stats(
                    ga["kld_joint_vec"], gc["kld_joint_vec"], n_boot=n_boot, seed=seed + g + 6
                )
                entry["dkld_act_only_nats"] = paired_bootstrap_stats(
                    ga["kld_act_only_vec"],
                    gc["kld_act_only_vec"],
                    n_boot=n_boot,
                    seed=seed + g + 7,
                )
            g_out[gk] = entry

        arms_summary[arm] = {
            "is_primary_arm": arm in PRIMARY_ARMS,
            "weight_q4k_rel_l2": ad["w_q4k_rel_l2"],
            "weight_rot_excess_kurtosis": ad["w_rot_excess_kurtosis"],
            "row_out_weight_only_rel_l2": paired_bootstrap_stats(
                ad["y_weight_only_rel_l2_vec"],
                ctrl["y_weight_only_rel_l2_vec"],
                n_boot=n_boot,
                seed=seed + 99,
            ),
            "granularities": g_out,
            "q8_0_fp16_g32": {
                "act_window_rel_l2": paired_bootstrap_stats(
                    ad["q8_0_fp16_g32"]["act_rel_l2_vec"],
                    ctrl["q8_0_fp16_g32"]["act_rel_l2_vec"],
                    n_boot=n_boot,
                    seed=seed + 320,
                ),
                "row_out_joint_q4k_rel_l2": paired_bootstrap_stats(
                    ad["q8_0_fp16_g32"]["y_joint_rel_l2_vec"],
                    ctrl["q8_0_fp16_g32"]["y_joint_rel_l2_vec"],
                    n_boot=n_boot,
                    seed=seed + 321,
                ),
                "block_amax_mean": ad["q8_0_fp16_g32"]["block_amax_mean"],
            },
        }

    # Evaluate pre-registered MambaQuant hypothesis on rotation arms (`hadamard_32`, `klt_plus_hadamard`)
    # plus `mag_sorted_perm` (and window-matched 256-wide diagnostics if present) for granularity comparison.
    mambaquant_check: dict[str, Any] = {}
    curve_arms = [
        a
        for a in ("hadamard_32", "mag_sorted_perm", "klt_plus_hadamard", "hadamard_256", "klt_256_plus_h256")
        if a in arms_summary
    ]
    for rot_arm in curve_arms:
        abs_imp_curve = [
            arms_summary[rot_arm]["granularities"][f"g{g}"]["act_window_mse"]["improvement"]
            for g in GRANULARITY_SWEEP
        ]
        rel_imp_curve = [
            arms_summary[rot_arm]["granularities"][f"g{g}"]["act_window_rel_l2"][
                "rel_reduction_pct"
            ]
            for g in GRANULARITY_SWEEP
        ]
        abs_rel_l2_imp_curve = [
            arms_summary[rot_arm]["granularities"][f"g{g}"]["act_window_rel_l2"]["improvement"]
            for g in GRANULARITY_SWEEP
        ]
        positive_all = all(v > 0.0 for v in abs_imp_curve)
        abs_shrinks_strict = all(
            abs_imp_curve[i] > abs_imp_curve[i + 1] for i in range(len(abs_imp_curve) - 1)
        )
        abs_g32_lt_g256 = abs_imp_curve[-1] < abs_imp_curve[0]
        rel_g32_lt_g256 = rel_imp_curve[-1] < rel_imp_curve[0]
        shrink_ratio_abs = (
            abs_imp_curve[-1] / abs_imp_curve[0] if abs(abs_imp_curve[0]) > 1e-30 else 0.0
        )
        mambaquant_check[rot_arm] = {
            "granularity_grid": list(GRANULARITY_SWEEP),
            "act_mse_abs_improvement_curve": abs_imp_curve,
            "act_rel_l2_abs_improvement_curve": abs_rel_l2_imp_curve,
            "act_rel_l2_rel_reduction_pct_curve": rel_imp_curve,
            "positive_sign_at_g256": bool(abs_imp_curve[0] > 0.0),
            "positive_sign_all_granularities": bool(positive_all),
            "abs_effect_monotone_shrinking": bool(abs_shrinks_strict),
            "abs_effect_g32_lt_g256": bool(abs_g32_lt_g256),
            "rel_effect_g32_lt_g256": bool(rel_g32_lt_g256),
            "abs_effect_ratio_g32_over_g256": float(shrink_ratio_abs),
        }

    # Explicit stop-rule evaluation across the 3 non-control primary arms at Q8_K (g=256) and Q8_0 (g=32).
    def _best_arm(metric_key: str, g_key: str) -> dict[str, Any]:
        best_name = "no_rotation"
        best_val = 0.0
        best_stat: dict[str, Any] = {}
        for arm in ("hadamard_32", "mag_sorted_perm", "klt_plus_hadamard"):
            st = arms_summary[arm]["granularities"][g_key].get(metric_key)
            if st is None:
                continue
            if st["improvement"] > best_val:
                best_val = st["improvement"]
                best_name = arm
                best_stat = st
        beats = bool(best_stat.get("beats_ctrl_gt_2sigma", False)) if best_stat else False
        return {
            "winner": best_name if beats else "NULL",
            "top_arm": best_name,
            "beats_ctrl_gt_2sigma": beats,
            "improvement": float(best_stat.get("improvement", 0.0)) if best_stat else 0.0,
            "rel_reduction_pct": float(best_stat.get("rel_reduction_pct", 0.0))
            if best_stat
            else 0.0,
            "paired_bootstrap_se": float(best_stat.get("paired_bootstrap_se", 0.0))
            if best_stat
            else 0.0,
            "z_score": float(best_stat.get("z_score", 0.0)) if best_stat else 0.0,
        }

    stop_rule = {
        "criterion": "beats_control_by_gt_2sigma_paired_bootstrap_se",
        "g256_q8k_act_window_rel_l2": _best_arm("act_window_rel_l2", "g256"),
        "g256_q4k_x_q8k_joint_rel_l2": _best_arm("row_out_joint_q4k_rel_l2", "g256"),
        "g256_dkld_joint_nats": _best_arm("dkld_joint_nats", "g256"),
        "g32_q8_act_window_rel_l2": _best_arm("act_window_rel_l2", "g32"),
        "g32_q4k_x_q8_joint_rel_l2": _best_arm("row_out_joint_q4k_rel_l2", "g32"),
    }

    # Activation channel-RMS diagnostics
    eval_rms = np.sqrt(np.mean(x_eval.astype(np.float64) ** 2, axis=0))
    med_rms = max(float(np.median(eval_rms)), 1e-12)
    max_rms = float(np.max(eval_rms))

    return {
        "tensor": tensor_name,
        "rows_probed": int(n_rows),
        "k_dim": int(k),
        "n_cal_tokens": int(x_cal.shape[0]),
        "n_eval_tokens": int(x_eval.shape[0]),
        "activation_stats": {
            "channel_rms_median": med_rms,
            "channel_rms_p99": float(np.percentile(eval_rms, 99)),
            "channel_rms_max": max_rms,
            "channel_rms_max_over_median": max_rms / med_rms,
            "eval_excess_kurtosis": excess_kurtosis(x_eval, axis=-1),
        },
        "ref_logit_entropy_mean_nats": float(np.mean(reference_entropy_nats(logits_ref)))
        if logits_ref is not None
        else None,
        "klt32_verification": {
            "max_ortho_fro_err": klt32["max_ortho_fro_err"],
            "calibration_var_eq_max_rel_err": klt32["calibration_var_eq_max_rel_err"],
            "calibration_plain_h32_intra_block_var_cv": klt32[
                "calibration_plain_h_intra_block_var_cv"
            ],
            "calibration_klt32_h32_intra_block_var_cv": klt32[
                "calibration_klt_h_intra_block_var_cv"
            ],
        },
        "q4k_q8k_exact_int_dot_max_rel_diff": float(q4k_int_dot_max_rel_diff),
        "arms": arms_summary,
        "mambaquant_preregistered_check": mambaquant_check,
        "stop_rule": stop_rule,
    }


# ---------------------------------------------------------------------------
# Linked Trigger M1(a): SQ8 (per-channel INT8 + signed H_512) vs Q8_0 (per-32)
# ---------------------------------------------------------------------------


def _snr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cand, dtype=np.float64)
    sig_pow = float(np.sum(r * r))
    noise_pow = float(np.sum((c - r) ** 2))
    if noise_pow <= 1e-30:
        return 120.0
    if sig_pow <= 1e-30:
        return 0.0
    return float(10.0 * math.log10(sig_pow / noise_pow))


def _rel_l2_and_max_abs(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float, float]:
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cand, dtype=np.float64)
    diff = c - r
    rel = float(np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-24))
    max_abs = float(np.max(np.abs(diff)))
    snr = _snr_db(r, c)
    return rel, max_abs, snr


def compute_sq8_vs_q8_0_storage(k_dim: int, n_rows: int) -> dict[str, float]:
    """Exact storage bits-per-weight comparison: SQ8 (`8.0 bpw` payload + scales) vs Q8_0 (`8.5 bpw`)."""
    q8_0_bpw = 8.0 * Q8_0_BLOCK_BYTES / float(QK8_0)  # exactly 8.5
    sq8_payload_bpw = 8.0
    # Per-output-channel FP32 scale c_o (32 bits per row of length K) + H512 sign bits (K bits total / (N*K))
    sq8_with_fp32_co_bpw = 8.0 + 32.0 / float(k_dim) + 1.0 / float(max(n_rows, 1))
    sq8_with_fp16_co_bpw = 8.0 + 16.0 / float(k_dim) + 1.0 / float(max(n_rows, 1))
    asymptotic_saving_pct = 100.0 * (q8_0_bpw - sq8_payload_bpw) / q8_0_bpw
    actual_saving_fp32_co_pct = 100.0 * (q8_0_bpw - sq8_with_fp32_co_bpw) / q8_0_bpw
    actual_saving_fp16_co_pct = 100.0 * (q8_0_bpw - sq8_with_fp16_co_bpw) / q8_0_bpw
    return {
        "q8_0_bpw": q8_0_bpw,
        "sq8_payload_bpw": sq8_payload_bpw,
        "sq8_effective_bpw_fp32_scale": sq8_with_fp32_co_bpw,
        "sq8_effective_bpw_fp16_scale": sq8_with_fp16_co_bpw,
        "asymptotic_byte_saving_pct": asymptotic_saving_pct,
        "effective_byte_saving_fp32_scale_pct": actual_saving_fp32_co_pct,
        "effective_byte_saving_fp16_scale_pct": actual_saving_fp16_co_pct,
    }


def evaluate_m1a_sq8_vs_q8_0(
    tensor_name: str,
    w_rows: np.ndarray,
    x_eval: np.ndarray,
    *,
    q8_block_scales: np.ndarray | None = None,
    source_is_native_bf16: bool = False,
    output_head_w: np.ndarray | None = None,
    output_norm_w: np.ndarray | None = None,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Evaluate Linked Trigger M1(a): SQ8 (per-channel INT8 + signed H_512) vs Q8_0 (per-32)."""
    w32 = np.ascontiguousarray(w_rows, dtype=np.float32)
    n_rows, k = w32.shape
    if k % 512 != 0:
        raise ValueError(f"M1(a) signed H_512 requires K={k} divisible by 512")

    signs = generate_rademacher_signs(k, seed=seed + 512)
    # Verify exact orthogonality on a probe vector/block
    rng = np.random.default_rng(seed + 1024)
    probe_v = rng.standard_normal((2, k))
    rt_err = float(
        np.max(
            np.abs(
                apply_signed_hadamard_inverse(
                    apply_signed_hadamard(probe_v, signs, block_size=512), signs, block_size=512
                )
                - probe_v
            )
        )
    )

    storage = compute_sq8_vs_q8_0_storage(k_dim=k, n_rows=n_rows)

    def _run_weight_and_output_suite(w_ref: np.ndarray) -> dict[str, Any]:
        # 1. Q8_0 (per-32 FP16 scale)
        w_q80, _ = quantize_q8_0(w_ref)
        q80_rel, q80_max, q80_snr = _rel_l2_and_max_abs(w_ref, w_q80)

        # 2. Unrotated per-output-channel INT8 (ablation without signed H_512)
        w_pc_unrot, _ = quantize_per_row_int8(w_ref)
        pcu_rel, pcu_max, pcu_snr = _rel_l2_and_max_abs(w_ref, w_pc_unrot)

        # 3. SQ8: per-output-channel INT8 AFTER signed H_512
        w_rot = apply_signed_hadamard(w_ref, signs, block_size=512).astype(np.float32)
        w_sq8_rot, _ = quantize_per_row_int8(w_rot)
        w_sq8_back = apply_signed_hadamard_inverse(w_sq8_rot, signs, block_size=512).astype(
            np.float32
        )
        sq8_rel, sq8_max, sq8_snr = _rel_l2_and_max_abs(w_ref, w_sq8_back)

        # Output error (FP32 activations: isolates weight format!)
        x64 = x_eval.astype(np.float64)
        y_ref = x64 @ w_ref.astype(np.float64).T
        y_q80_wonly = x64 @ w_q80.astype(np.float64).T
        y_sq8_wonly = x64 @ w_sq8_back.astype(np.float64).T
        y_pcu_wonly = x64 @ w_pc_unrot.astype(np.float64).T

        out_wonly_q80 = _rel_l2_and_max_abs(y_ref, y_q80_wonly)
        out_wonly_sq8 = _rel_l2_and_max_abs(y_ref, y_sq8_wonly)
        out_wonly_pcu = _rel_l2_and_max_abs(y_ref, y_pcu_wonly)

        # Output error (W8A8: Q8_0 x Q8_0 per-32 vs SQ8 x per-token INT8 after signed H_512!)
        x_q80, _ = quantize_q8_0(x_eval)
        y_w8a8_q80 = x_q80.astype(np.float64) @ w_q80.astype(np.float64).T

        x_rot = apply_signed_hadamard(x_eval, signs, block_size=512).astype(np.float32)
        x_rot_pertok, _ = quantize_per_row_int8(x_rot)
        y_w8a8_sq8 = x_rot_pertok.astype(np.float64) @ w_sq8_rot.astype(np.float64).T

        # Also SQ8 with per-32 Q8_0 activations after H_512 (separates weight vs per-token act error!)
        x_rot_q80, _ = quantize_q8_0(x_rot)
        y_w8a8_sq8_g32act = x_rot_q80.astype(np.float64) @ w_sq8_rot.astype(np.float64).T

        out_w8a8_q80 = _rel_l2_and_max_abs(y_ref, y_w8a8_q80)
        out_w8a8_sq8 = _rel_l2_and_max_abs(y_ref, y_w8a8_sq8)
        out_w8a8_sq8_g32 = _rel_l2_and_max_abs(y_ref, y_w8a8_sq8_g32act)

        # Downstream exact dKLD (if head provided or LM head)
        dkld_block: dict[str, float] | None = None
        is_lm_head = tensor_name == "output.weight"
        if is_lm_head or (output_head_w is not None and output_norm_w is not None):
            rng_k = np.random.default_rng(seed + 1337)
            if is_lm_head:
                scale = calibrate_logit_temperature(y_ref, target_entropy_nats=2.2)
                lr = y_ref * scale
                lq80_w = y_q80_wonly * scale
                lsq8_w = y_sq8_wonly * scale
                lq80_wa = y_w8a8_q80 * scale
                lsq8_wa = y_w8a8_sq8 * scale
                lsq8_g32 = y_w8a8_sq8_g32act * scale
            else:
                assert output_head_w is not None and output_norm_w is not None
                d_model = int(output_norm_w.shape[0])
                q_embed = rng_k.standard_normal((n_rows, d_model))
                q_embed, _ = np.linalg.qr(q_embed.T, mode="reduced")
                proj = q_embed.T
                hb = rng_k.normal(0.0, float(np.std(y_ref)) * 1.5, size=(y_ref.shape[0], d_model))

                head_t_m1a = np.ascontiguousarray(output_head_w.T, dtype=np.float32)

                def _to_logits(y_mat: np.ndarray) -> np.ndarray:
                    h = rms_norm(hb + y_mat @ proj, output_norm_w)
                    return (h.astype(np.float32) @ head_t_m1a).astype(np.float64)

                raw_r = _to_logits(y_ref)
                scale = calibrate_logit_temperature(raw_r, target_entropy_nats=2.2)
                lr = raw_r * scale
                lq80_w = _to_logits(y_q80_wonly) * scale
                lsq8_w = _to_logits(y_sq8_wonly) * scale
                lq80_wa = _to_logits(y_w8a8_q80) * scale
                lsq8_wa = _to_logits(y_w8a8_sq8) * scale
                lsq8_g32 = _to_logits(y_w8a8_sq8_g32act) * scale

            dkld_block = {
                "q8_0_wonly_kld_nats": float(np.mean(exact_forward_kld_per_token(lr, lq80_w))),
                "sq8_wonly_kld_nats": float(np.mean(exact_forward_kld_per_token(lr, lsq8_w))),
                "q8_0_w8a8_kld_nats": float(np.mean(exact_forward_kld_per_token(lr, lq80_wa))),
                "sq8_w8a8_pertok_kld_nats": float(np.mean(exact_forward_kld_per_token(lr, lsq8_wa))),
                "sq8_w8a8_g32act_kld_nats": float(
                    np.mean(exact_forward_kld_per_token(lr, lsq8_g32))
                ),
            }

        return {
            "weight_kurtosis_before": excess_kurtosis(w_ref, axis=-1),
            "weight_kurtosis_after_signed_h512": excess_kurtosis(w_rot, axis=-1),
            "weight_error": {
                "q8_0_per32": {"rel_l2": q80_rel, "max_abs": q80_max, "snr_db": q80_snr},
                "pc_int8_unrotated": {"rel_l2": pcu_rel, "max_abs": pcu_max, "snr_db": pcu_snr},
                "sq8_signed_h512": {"rel_l2": sq8_rel, "max_abs": sq8_max, "snr_db": sq8_snr},
                "sq8_over_q8_0_rel_l2_ratio": (
                    sq8_rel / q80_rel if q80_rel > 1e-12 else None
                ),
                "sq8_vs_unrotated_rel_l2_reduction_pct": (
                    100.0 * (pcu_rel - sq8_rel) / max(pcu_rel, 1e-24)
                ),
            },
            "output_error_wonly_fp32act": {
                "q8_0_per32": {
                    "rel_l2": out_wonly_q80[0],
                    "max_abs": out_wonly_q80[1],
                    "snr_db": out_wonly_q80[2],
                },
                "pc_int8_unrotated": {
                    "rel_l2": out_wonly_pcu[0],
                    "max_abs": out_wonly_pcu[1],
                    "snr_db": out_wonly_pcu[2],
                },
                "sq8_signed_h512": {
                    "rel_l2": out_wonly_sq8[0],
                    "max_abs": out_wonly_sq8[1],
                    "snr_db": out_wonly_sq8[2],
                },
            },
            "output_error_w8a8": {
                "q8_0_x_q8_0_per32": {
                    "rel_l2": out_w8a8_q80[0],
                    "max_abs": out_w8a8_q80[1],
                    "snr_db": out_w8a8_q80[2],
                },
                "sq8_x_pertok_int8_h512": {
                    "rel_l2": out_w8a8_sq8[0],
                    "max_abs": out_w8a8_sq8[1],
                    "snr_db": out_w8a8_sq8[2],
                },
                "sq8_x_g32_int8_h512": {
                    "rel_l2": out_w8a8_sq8_g32[0],
                    "max_abs": out_w8a8_sq8_g32[1],
                    "snr_db": out_w8a8_sq8_g32[2],
                },
                "sq8_pertok_over_q8_0_rel_l2_ratio": (
                    out_w8a8_sq8[0] / max(out_w8a8_q80[0], 1e-24)
                ),
            },
            "dkld": dkld_block,
        }

    direct_res = _run_weight_and_output_suite(w32)

    # Unbiased continuous-source head-to-head when source checkpoint is Q8_0:
    # add independent uniform sub-LSB dither U(-d_b/2, +d_b/2) per Q8_0 32-block so Q8_0
    # is NOT grid-locked at 0.0 error, recovering the exact continuous-weight Q8_0 floor.
    dithered_res: dict[str, Any] | None = None
    if (not source_is_native_bf16) and (q8_block_scales is not None):
        rng_d = np.random.default_rng(seed + 4242)
        half_step = 0.5 * q8_block_scales.astype(np.float64)[..., None]
        dither = rng_d.uniform(-1.0, 1.0, size=(n_rows, k // QK8_0, QK8_0)) * half_step
        w_cont = (w32.astype(np.float64) + dither.reshape(n_rows, k)).astype(np.float32)
        dithered_res = _run_weight_and_output_suite(w_cont)

    return {
        "tensor": tensor_name,
        "rows_probed": int(n_rows),
        "k_dim": int(k),
        "source_dtype": "BF16" if source_is_native_bf16 else "Q8_0",
        "signed_h512_roundtrip_max_err": rt_err,
        "storage": storage,
        "direct_vs_checkpoint": direct_res,
        "continuous_source_sub_lsb_dithered": dithered_res,
    }


# ---------------------------------------------------------------------------
# Linked Invariant: Inverse-Hadamard MTP/DFlash2 Tap Boundary Check
# ---------------------------------------------------------------------------


def verify_mtp_tap_boundary_invariant(hidden_size: int = 5120) -> dict[str, Any]:
    """Verify & record the `UNIFIED-TUNE-STAGE0-AND-LOOPCD-1` inverse-Hadamard MTP tap invariant.

    - Residual-stream rotations (`H_32`, `H_512`, `KLT+H`) MUST apply `H^-1` before every
      MTP (`blk.64.nextn.*`) / DFlash2 hidden-state tap (or pre-conjugate `W_draft' = W_draft H`),
      otherwise draft acceptance collapses to `0.0%` (`S2A-01` Bonsai 2.5 v0.3.4->v0.3.5 law).
    - Per-linear internal rotations (applied online before a single projection and undone
      by folding `Q` into that projection's weights, restoring the unrotated output basis)
      leave the residual stream unrotated and remain directly MTP/DFlash2 tap-compatible.
    """
    rng = np.random.default_rng(20261130)
    x = rng.standard_normal((4, hidden_size))

    checks: dict[str, Any] = {}
    for blk in (32, 512):
        assert hidden_size % blk == 0
        x_rot = fwht_blocks(x, block_size=blk)
        x_inv = fwht_blocks(x_rot, block_size=blk)
        rt_err = float(np.max(np.abs(x_inv - x)))
        cos_uninv = float(
            abs(np.dot(x.ravel(), x_rot.ravel()))
            / max(float(np.linalg.norm(x.ravel()) * np.linalg.norm(x_rot.ravel())), 1e-24)
        )
        cos_inv = float(
            np.dot(x.ravel(), x_inv.ravel())
            / max(float(np.linalg.norm(x.ravel()) * np.linalg.norm(x_inv.ravel())), 1e-24)
        )
        checks[f"H_{blk}"] = {
            "block_size": blk,
            "divides_hidden_size": True,
            "roundtrip_max_abs_err": rt_err,
            "uninverted_basis_abs_cosine": cos_uninv,
            "inverted_basis_cosine": cos_inv,
            "selfcheck_passed": bool(rt_err < 1e-10 and cos_inv > 0.999999),
        }

    # Signed H_512 check (M1(a) SQ8)
    s512 = generate_rademacher_signs(hidden_size, seed=20261130 + 512)
    x_srot = apply_signed_hadamard(x, s512, block_size=512)
    x_sinv = apply_signed_hadamard_inverse(x_srot, s512, block_size=512)
    s_rt_err = float(np.max(np.abs(x_sinv - x)))
    s_cos_uninv = float(
        abs(np.dot(x.ravel(), x_srot.ravel()))
        / max(float(np.linalg.norm(x.ravel()) * np.linalg.norm(x_srot.ravel())), 1e-24)
    )
    checks["signed_H_512"] = {
        "block_size": 512,
        "divides_hidden_size": True,
        "roundtrip_max_abs_err": s_rt_err,
        "uninverted_basis_abs_cosine": s_cos_uninv,
        "selfcheck_passed": bool(s_rt_err < 1e-10),
    }

    return {
        "linked_task": "UNIFIED-TUNE-STAGE0-AND-LOOPCD-1",
        "rule": (
            "If any Hadamard/KLT rotation is folded into the residual/hidden stream, EVERY "
            "MTP (blk.64.nextn.*) and DFlash2 hidden-state tap MUST apply the exact inverse "
            "transform H^-1 (or pre-conjugate W_draft' = W_draft @ Q) before entering the "
            "drafter; omitting H^-1 collapses draft acceptance to 0.0% (S2A-01). Per-linear "
            "internal rotations that restore the unrotated output basis at each linear layer "
            "remain directly tap-compatible."
        ),
        "hidden_size": hidden_size,
        "residual_stream_rotation_requires_inverse_before_mtp_tap": True,
        "per_linear_internal_rotation_tap_compatible": True,
        "fwht_selfchecks": checks,
        "all_selfchecks_passed": all(v["selfcheck_passed"] for v in checks.values()),
    }


# ---------------------------------------------------------------------------
# JSON Hygiene Validation (zero ints >= 10^11, zero /tmp/ citations)
# ---------------------------------------------------------------------------


def check_json_hygiene(payload: Any, *, max_int_literal: int = 10**11 - 1) -> list[str]:
    """Return list of hygiene violations (raw integer literals >= 10^11 or `/tmp/` citations)."""
    violations: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            if abs(obj) > max_int_literal:
                violations.append(f"{path}: integer {obj} exceeds {max_int_literal}")
            return
        if isinstance(obj, float):
            if not math.isfinite(obj):
                violations.append(f"{path}: non-finite float {obj}")
            return
        if isinstance(obj, str):
            if "/tmp/" in obj or obj.startswith("/tmp"):
                violations.append(f"{path}: forbidden /tmp/ citation in {obj!r}")
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and ("/tmp/" in k or k.startswith("/tmp")):
                    violations.append(f"{path}.{k}: forbidden /tmp/ key")
                _walk(v, f"{path}.{k}")
            return
        if isinstance(obj, (list, tuple)):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]")

    _walk(payload, "$")
    return violations


# ---------------------------------------------------------------------------
# Full Campaign Runner on Real Qwen3.8-27B Weights
# ---------------------------------------------------------------------------


def _stratified_row_indices(n_total: int, n_select: int) -> list[int]:
    if n_select >= n_total:
        return list(range(n_total))
    return [int(i) for i in np.linspace(0, n_total - 1, n_select, dtype=np.int64)]


def run_full_probe(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    imatrix_path: str | None = None,
    bf16_crosscheck_path: str | None = DEFAULT_BF16_CROSSCHECK_PATH,
    tensor_names: Sequence[str] = DEFAULT_PROBE_TENSORS,
    rows_per_tensor: int = 64,
    head_vocab_rows: int = 2048,
    n_cal: int = 512,
    n_eval: int = 256,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Execute the full offline QUANT-ROT-1 + M1(a) probe on real Qwen3.8-27B GGUF weights."""
    t_start = time.perf_counter()
    idx = read_gguf_index(model_path)

    # Load optional real WikiText-2 imatrix channel-RMS profiles (if provided and present).
    imatrix_profiles: dict[str, np.ndarray] = {}
    imatrix_sha256: str | None = None
    if imatrix_path is not None and Path(imatrix_path).is_file():
        imatrix_profiles, imatrix_sha256 = load_imatrix_rms_profiles(imatrix_path)

    # Load real output_norm.weight + stratified real output.weight slice for exact downstream dKLD.
    output_norm_w = read_gguf_rows(idx, "output_norm.weight")
    assert isinstance(output_norm_w, np.ndarray)
    out_info = idx.tensors["output.weight"]
    vocab_total = out_info.shape_2d[0]
    head_indices = list(range(min(head_vocab_rows, vocab_total)))
    output_head_w = read_gguf_rows(idx, "output.weight", row_indices=head_indices)
    assert isinstance(output_head_w, np.ndarray)

    # ------------------------------------------------------------------
    # 1. Primary Single-Row QUANT-ROT-1 Probe (exact handoff-box spec:
    #    "On one real Q4_K row...") on blk.63.ffn_down.weight[row=0]
    #    (real max/med=104.7x) and blk.31.ffn_down.weight[row=0] (mid-layer).
    # ------------------------------------------------------------------
    single_row_targets = [
        ("blk.63.ffn_down.weight", 0),
        ("blk.31.ffn_down.weight", 0),
        ("blk.0.ssm_out.weight", 0),
        ("blk.3.attn_q.weight", 0),
    ]
    single_row_probes: list[dict[str, Any]] = []
    for i_sr, (tname, ridx) in enumerate(single_row_targets):
        w_full_sample = read_gguf_rows(
            idx, tname, row_indices=_stratified_row_indices(idx.tensors[tname].shape_2d[0], 32)
        )
        assert isinstance(w_full_sample, np.ndarray)
        w_one = read_gguf_rows(idx, tname, row_indices=[ridx])
        assert isinstance(w_one, np.ndarray)

        # Regime A (real imatrix RMS if available) else Regime B (self-contained)
        if tname in imatrix_profiles:
            rms = imatrix_profiles[tname]
            regime_label = "real_wikitext2_imatrix_rms"
        else:
            rms = build_self_contained_channel_rms(w_full_sample, seed=seed + 100 + i_sr)
            regime_label = "self_contained_weight_svd_outlier"

        x_cal, x_eval = synthesize_heavy_tailed_activations(
            w_full_sample,
            rms,
            n_cal=n_cal,
            n_eval=n_eval,
            seed=seed + 1000 + i_sr,
        )
        res = evaluate_quant_rot_tensor(
            f"{tname}[row={ridx}]",
            w_one,
            x_cal,
            x_eval,
            output_head_w=output_head_w,
            output_norm_w=output_norm_w,
            n_boot=n_boot,
            seed=seed + 2000 + i_sr,
            include_256_diagnostics=True,
        )
        res["activation_regime"] = regime_label
        res["row_index"] = ridx
        single_row_probes.append(res)

    # ------------------------------------------------------------------
    # 2. Multi-Row Panel across Early / Mid / Late FFN + GDN + FA + Head
    #    (BOTH real-imatrix-calibrated AND self-contained outlier verification)
    # ------------------------------------------------------------------
    panel_real_imatrix: list[dict[str, Any]] = []
    panel_self_contained: list[dict[str, Any]] = []
    m1a_q8_0_rows: list[dict[str, Any]] = []

    for i_t, tname in enumerate(tensor_names):
        if tname not in idx.tensors:
            continue
        tinfo = idx.tensors[tname]
        n_total = tinfo.shape_2d[0]
        sel_rows = (
            head_indices[: min(512, len(head_indices))]
            if tname == "output.weight"
            else _stratified_row_indices(n_total, rows_per_tensor)
        )
        w_sub, q8_scales = read_gguf_rows(
            idx, tname, row_indices=sel_rows, return_q8_scales=True
        )
        assert isinstance(w_sub, np.ndarray)

        # Self-contained activation regime (always run for 100% standalone reproducibility).
        rms_sc = build_self_contained_channel_rms(w_sub, seed=seed + 3000 + i_t)
        x_cal_sc, x_eval_sc = synthesize_heavy_tailed_activations(
            w_sub, rms_sc, n_cal=n_cal, n_eval=n_eval, seed=seed + 4000 + i_t
        )

        # Real-imatrix-calibrated regime (using real Qwen3.8-27B WikiText-2 per-channel RMS).
        # For output.weight (absent from imatrix), fall back to blk.63.ffn_gate.weight RMS
        # (same 5120 residual stream dimension at final layer) when imatrix is loaded.
        imat_key = tname if tname in imatrix_profiles else (
            "blk.63.ffn_gate.weight"
            if (tname == "output.weight" and "blk.63.ffn_gate.weight" in imatrix_profiles)
            else None
        )
        if imat_key is not None:
            rms_real = imatrix_profiles[imat_key]
            x_cal_real, x_eval_real = synthesize_heavy_tailed_activations(
                w_sub, rms_real, n_cal=n_cal, n_eval=n_eval, seed=seed + 5000 + i_t
            )
            res_real = evaluate_quant_rot_tensor(
                tname,
                w_sub,
                x_cal_real,
                x_eval_real,
                output_head_w=output_head_w,
                output_norm_w=output_norm_w,
                n_boot=n_boot,
                seed=seed + 6000 + i_t,
                include_256_diagnostics=True,
            )
            res_real["imatrix_rms_source"] = imat_key
            panel_real_imatrix.append(res_real)
            x_eval_m1a = x_eval_real
        else:
            x_eval_m1a = x_eval_sc

        # Run self-contained panel on key representative tensors (plus all if no imatrix).
        if (not imatrix_profiles) or tname in (
            "blk.0.ffn_down.weight",
            "blk.3.attn_q.weight",
            "blk.31.ffn_down.weight",
            "blk.62.ssm_out.weight",
            "blk.63.ffn_down.weight",
            "output.weight",
        ):
            res_sc = evaluate_quant_rot_tensor(
                tname,
                w_sub,
                x_cal_sc,
                x_eval_sc,
                output_head_w=output_head_w,
                output_norm_w=output_norm_w,
                n_boot=n_boot,
                seed=seed + 7000 + i_t,
                include_256_diagnostics=True,
            )
            panel_self_contained.append(res_sc)

        # M1(a) SQ8 vs Q8_0 evaluation on every probed real Qwen3.8-27B tensor (all K % 512 == 0).
        if tinfo.shape_2d[1] % 512 == 0:
            m1a_res = evaluate_m1a_sq8_vs_q8_0(
                tname,
                w_sub,
                x_eval_m1a,
                q8_block_scales=q8_scales,
                source_is_native_bf16=False,
                output_head_w=output_head_w,
                output_norm_w=output_norm_w,
                seed=seed + 8000 + i_t,
            )
            m1a_q8_0_rows.append(m1a_res)

    # ------------------------------------------------------------------
    # 3. Optional Native BF16 Cross-Check for M1(a) on Qwen3.8-27B-DSpine-b16-BF16
    # ------------------------------------------------------------------
    m1a_bf16_crosscheck: list[dict[str, Any]] = []
    if bf16_crosscheck_path is not None and Path(bf16_crosscheck_path).is_file():
        bf_idx = read_gguf_index(bf16_crosscheck_path)
        for i_b, tname in enumerate(DEFAULT_BF16_TENSORS):
            if tname not in bf_idx.tensors:
                continue
            binfo = bf_idx.tensors[tname]
            if binfo.shape_2d[1] % 512 != 0:
                continue
            sel_rows = _stratified_row_indices(binfo.shape_2d[0], rows_per_tensor)
            w_bf = read_gguf_rows(bf_idx, tname, row_indices=sel_rows)
            assert isinstance(w_bf, np.ndarray)
            rms_bf = build_self_contained_channel_rms(w_bf, seed=seed + 9000 + i_b)
            _, x_eval_bf = synthesize_heavy_tailed_activations(
                w_bf, rms_bf, n_cal=64, n_eval=n_eval, seed=seed + 9500 + i_b
            )
            m1a_bf16_crosscheck.append(
                evaluate_m1a_sq8_vs_q8_0(
                    tname,
                    w_bf,
                    x_eval_bf,
                    q8_block_scales=None,
                    source_is_native_bf16=True,
                    output_head_w=None,
                    output_norm_w=None,
                    seed=seed + 9800 + i_b,
                )
            )

    # ------------------------------------------------------------------
    # 4. Aggregate Summaries & Overall Verdicts
    # ------------------------------------------------------------------
    primary_panel = panel_real_imatrix if panel_real_imatrix else panel_self_contained

    def _agg_arm_curve(panel: list[dict[str, Any]], arm: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for g in GRANULARITY_SWEEP:
            gk = f"g{g}"
            act_red = [
                r["arms"][arm]["granularities"][gk]["act_window_rel_l2"]["rel_reduction_pct"]
                for r in panel
            ]
            act_mse_imp = [
                r["arms"][arm]["granularities"][gk]["act_window_mse"]["improvement"]
                for r in panel
            ]
            joint_red = [
                r["arms"][arm]["granularities"][gk]["row_out_joint_q4k_rel_l2"][
                    "rel_reduction_pct"
                ]
                for r in panel
            ]
            dkld_vals = [
                r["arms"][arm]["granularities"][gk]["dkld_joint_nats"]["rel_reduction_pct"]
                for r in panel
                if "dkld_joint_nats" in r["arms"][arm]["granularities"][gk]
            ]
            amax_ratio = [
                r["arms"][arm]["granularities"][gk]["block_amax_ratio_vs_ctrl"] for r in panel
            ]
            beats_act = sum(
                1
                for r in panel
                if r["arms"][arm]["granularities"][gk]["act_window_rel_l2"][
                    "beats_ctrl_gt_2sigma"
                ]
            )
            beats_joint = sum(
                1
                for r in panel
                if r["arms"][arm]["granularities"][gk]["row_out_joint_q4k_rel_l2"][
                    "beats_ctrl_gt_2sigma"
                ]
            )
            out[gk] = {
                "mean_act_rel_l2_reduction_pct": float(np.mean(act_red)),
                "median_act_rel_l2_reduction_pct": float(np.median(act_red)),
                "mean_act_mse_abs_improvement": float(np.mean(act_mse_imp)),
                "mean_joint_q4k_rel_l2_reduction_pct": float(np.mean(joint_red)),
                "median_joint_q4k_rel_l2_reduction_pct": float(np.median(joint_red)),
                "mean_dkld_joint_reduction_pct": float(np.mean(dkld_vals))
                if dkld_vals
                else None,
                "mean_block_amax_ratio_vs_ctrl": float(np.mean(amax_ratio)),
                "tensors_beating_ctrl_act_2sigma": int(beats_act),
                "tensors_beating_ctrl_joint_2sigma": int(beats_joint),
                "total_tensors": int(len(panel)),
            }
        return out

    agg_arms = {
        arm: _agg_arm_curve(primary_panel, arm)
        for arm in (*PRIMARY_ARMS, "hadamard_256", "klt_256_plus_h256")
        if all(arm in r["arms"] for r in primary_panel)
    }

    # Aggregate MambaQuant prediction check across primary panel
    mq_agg: dict[str, Any] = {}
    for rot_arm in ("hadamard_32", "klt_plus_hadamard"):
        n_pos_256 = sum(
            1 for r in primary_panel if r["mambaquant_preregistered_check"][rot_arm]["positive_sign_at_g256"]
        )
        n_pos_all = sum(
            1
            for r in primary_panel
            if r["mambaquant_preregistered_check"][rot_arm]["positive_sign_all_granularities"]
        )
        n_abs_mono = sum(
            1
            for r in primary_panel
            if r["mambaquant_preregistered_check"][rot_arm]["abs_effect_monotone_shrinking"]
        )
        n_abs_g32_lt = sum(
            1
            for r in primary_panel
            if r["mambaquant_preregistered_check"][rot_arm]["abs_effect_g32_lt_g256"]
        )
        n_rel_g32_lt = sum(
            1
            for r in primary_panel
            if r["mambaquant_preregistered_check"][rot_arm]["rel_effect_g32_lt_g256"]
        )
        ratios = [
            r["mambaquant_preregistered_check"][rot_arm]["abs_effect_ratio_g32_over_g256"]
            for r in primary_panel
        ]
        mq_agg[rot_arm] = {
            "total_tensors": len(primary_panel),
            "positive_sign_at_g256_count": n_pos_256,
            "positive_sign_all_granularities_count": n_pos_all,
            "abs_effect_monotone_shrinking_count": n_abs_mono,
            "abs_effect_g32_lt_g256_count": n_abs_g32_lt,
            "rel_effect_g32_lt_g256_count": n_rel_g32_lt,
            "median_abs_effect_ratio_g32_over_g256": float(np.median(ratios)),
        }

    # Aggregate M1(a) SQ8 vs Q8_0 summary
    def _agg_m1a(rows: list[dict[str, Any]], section: str) -> dict[str, Any]:
        valid = [r[section] for r in rows if r.get(section) is not None]
        if not valid:
            return {}
        w_q80 = [v["weight_error"]["q8_0_per32"]["rel_l2"] for v in valid]
        w_sq8 = [v["weight_error"]["sq8_signed_h512"]["rel_l2"] for v in valid]
        w_pcu = [v["weight_error"]["pc_int8_unrotated"]["rel_l2"] for v in valid]
        snr_q80 = [v["weight_error"]["q8_0_per32"]["snr_db"] for v in valid]
        snr_sq8 = [v["weight_error"]["sq8_signed_h512"]["snr_db"] for v in valid]
        out_wa_q80 = [v["output_error_w8a8"]["q8_0_x_q8_0_per32"]["rel_l2"] for v in valid]
        out_wa_sq8 = [v["output_error_w8a8"]["sq8_x_pertok_int8_h512"]["rel_l2"] for v in valid]
        out_wa_sq8_g32 = [v["output_error_w8a8"]["sq8_x_g32_int8_h512"]["rel_l2"] for v in valid]
        kld_q80_wa = [v["dkld"]["q8_0_w8a8_kld_nats"] for v in valid if v.get("dkld")]
        kld_sq8_wa = [v["dkld"]["sq8_w8a8_pertok_kld_nats"] for v in valid if v.get("dkld")]
        kld_sq8_w = [v["dkld"]["sq8_wonly_kld_nats"] for v in valid if v.get("dkld")]
        return {
            "n_tensors": len(valid),
            "weight_q8_0_mean_rel_l2": float(np.mean(w_q80)),
            "weight_sq8_mean_rel_l2": float(np.mean(w_sq8)),
            "weight_pc_unrotated_mean_rel_l2": float(np.mean(w_pcu)),
            "weight_sq8_over_q8_0_mean_ratio": (
                float(np.mean(w_sq8)) / float(np.mean(w_q80)) if float(np.mean(w_q80)) > 1e-12 else None
            ),
            "weight_q8_0_mean_snr_db": float(np.mean(snr_q80)),
            "weight_sq8_mean_snr_db": float(np.mean(snr_sq8)),
            "w8a8_q8_0_x_q8_0_mean_rel_l2": float(np.mean(out_wa_q80)),
            "w8a8_sq8_x_pertok_mean_rel_l2": float(np.mean(out_wa_sq8)),
            "w8a8_sq8_x_g32act_mean_rel_l2": float(np.mean(out_wa_sq8_g32)),
            "w8a8_sq8_pertok_over_q8_0_ratio": (
                float(np.mean(out_wa_sq8)) / max(float(np.mean(out_wa_q80)), 1e-24)
            ),
            "dkld_sq8_wonly_mean_nats": float(np.mean(kld_sq8_w)) if kld_sq8_w else None,
            "dkld_q8_0_w8a8_mean_nats": float(np.mean(kld_q80_wa)) if kld_q80_wa else None,
            "dkld_sq8_w8a8_pertok_mean_nats": float(np.mean(kld_sq8_wa)) if kld_sq8_wa else None,
        }

    m1a_summary = {
        "storage_bound": {
            "q8_0_bpw": 8.5,
            "sq8_payload_bpw": 8.0,
            "max_byte_saving_pct": 100.0 * 0.5 / 8.5,
            "mi210_decode_step_ceiling_pct_at_44pct_gemv": 0.44 * (100.0 * 0.5 / 8.5),
            "k5120_effective_saving_fp32_scale_pct": compute_sq8_vs_q8_0_storage(5120, 5120)[
                "effective_byte_saving_fp32_scale_pct"
            ],
            "k17408_effective_saving_fp32_scale_pct": compute_sq8_vs_q8_0_storage(17408, 5120)[
                "effective_byte_saving_fp32_scale_pct"
            ],
        },
        "qwen38_27b_direct_vs_q8_0": _agg_m1a(m1a_q8_0_rows, "direct_vs_checkpoint"),
        "qwen38_27b_continuous_sub_lsb_dithered": _agg_m1a(
            m1a_q8_0_rows, "continuous_source_sub_lsb_dithered"
        ),
        "native_bf16_dspine_crosscheck": _agg_m1a(m1a_bf16_crosscheck, "direct_vs_checkpoint"),
    }

    # Build crisp overall QUANT-ROT-1 disposition.
    g256_act_winners = {
        arm: agg_arms[arm]["g256"]["mean_act_rel_l2_reduction_pct"]
        for arm in ("hadamard_32", "mag_sorted_perm", "klt_plus_hadamard")
    }
    g256_joint_winners = {
        arm: agg_arms[arm]["g256"]["mean_joint_q4k_rel_l2_reduction_pct"]
        for arm in ("hadamard_32", "mag_sorted_perm", "klt_plus_hadamard")
    }
    best_act_arm = max(g256_act_winners, key=lambda a: g256_act_winners[a])
    best_joint_arm = max(g256_joint_winners, key=lambda a: g256_joint_winners[a])

    elapsed = time.perf_counter() - t_start
    result: dict[str, Any] = {
        "schema": "epyc.quant_rot_probe.v1",
        "task_id": "QUANT-ROT-1",
        "linked_triggers": ["intake-kspec-1125 M1(a)", "UNIFIED-TUNE-STAGE0-AND-LOOPCD-1"],
        "handoff": "handoffs/active/quantization-and-low-bit.md:162-165",
        "seed_ref": "AK-QR-1 (08-intake-2641-2648-cpu-quant-gdn.md)",
        "intake_refs": ["intake-2648#record", "intake-2645#record", "intake-2957#record"],
        "model": "Qwen3.8-27B-Q8_0",
        "model_path": str(model_path),
        "model_architecture": idx.architecture,
        "bf16_crosscheck_model_path": (
            str(bf16_crosscheck_path) if m1a_bf16_crosscheck else None
        ),
        "calibration_provenance": {
            "primary_activation_regime": (
                "real_wikitext2_imatrix_channel_rms_plus_weight_svd_and_ar1_student_t"
                if imatrix_profiles
                else "self_contained_weight_svd_plus_outlier_channels_and_ar1_student_t"
            ),
            "real_imatrix_loaded": bool(imatrix_profiles),
            "real_imatrix_tensors_loaded": len(imatrix_profiles),
            "real_imatrix_sha256": imatrix_sha256,
            "self_contained_verification_included": bool(panel_self_contained),
            "disjoint_cal_eval_split": True,
            "n_cal_tokens": int(n_cal),
            "n_eval_tokens": int(n_eval),
            "n_bootstrap_resamples": int(n_boot),
            "rows_per_tensor": int(rows_per_tensor),
            "head_vocab_rows_for_dkld": int(len(head_indices)),
            "seed": int(seed),
            "elapsed_sec": round(elapsed, 3),
        },
        "preregistered_mambaquant_hypothesis": {
            "source": "intake-2648#record (MambaQuant ICLR 2025), intake-2645#record (SSDi8)",
            "prediction": (
                "Rotation has a positive sign (reduces activation/dot quantization error vs "
                "no_rotation control) and its effect shrinks as activation scale granularity "
                "narrows from g=256 (Q8_K) -> g=128 -> g=64 -> g=32 (Q8_0)."
            ),
            "panel_verification": mq_agg,
        },
        "summary": {
            "quant_rot_1_panel_aggregate": agg_arms,
            "best_arm_g256_act_window_rel_l2": {
                "arm": best_act_arm,
                "mean_rel_reduction_pct": g256_act_winners[best_act_arm],
            },
            "best_arm_g256_joint_q4k_x_q8k_rel_l2": {
                "arm": best_joint_arm,
                "mean_rel_reduction_pct": g256_joint_winners[best_joint_arm],
            },
            "m1a_sq8_vs_q8_0": m1a_summary,
        },
        "mtp_tap_invariant": verify_mtp_tap_boundary_invariant(hidden_size=5120),
        "single_row_probes": single_row_probes,
        "panel_real_imatrix_calibrated": panel_real_imatrix,
        "panel_self_contained_verification": panel_self_contained,
        "m1a_sq8_vs_q8_0_per_tensor": m1a_q8_0_rows,
        "m1a_native_bf16_crosscheck_per_tensor": m1a_bf16_crosscheck,
    }

    hygiene = check_json_hygiene(result)
    if hygiene:
        raise ValueError(f"JSON hygiene violation(s): {hygiene[:5]}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline QUANT-ROT-1 activation-rotation & M1(a) SQ8 vs Q8_0 probe."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to Qwen3.8-27B Q8_0 GGUF")
    parser.add_argument(
        "--imatrix",
        default=None,
        help="Optional path to WikiText-2 imatrix GGUF for empirical per-channel activation RMS",
    )
    parser.add_argument(
        "--bf16-crosscheck",
        default=DEFAULT_BF16_CROSSCHECK_PATH,
        help="Optional native BF16 GGUF path for M1(a) SQ8 vs Q8_0 cross-check (pass '' to skip)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_JSON, help="Output JSON artifact path")
    parser.add_argument("--rows-per-tensor", type=int, default=64)
    parser.add_argument("--head-vocab-rows", type=int, default=2048)
    parser.add_argument("--n-cal", type=int, default=512)
    parser.add_argument("--n-eval", type=int, default=256)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)

    bf16_path = args.bf16_crosscheck if args.bf16_crosscheck else None
    result = run_full_probe(
        model_path=args.model,
        imatrix_path=args.imatrix,
        bf16_crosscheck_path=bf16_path,
        rows_per_tensor=args.rows_per_tensor,
        head_vocab_rows=args.head_vocab_rows,
        n_cal=args.n_cal,
        n_eval=args.n_eval,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    # Concise stdout summary
    agg = result["summary"]["quant_rot_1_panel_aggregate"]
    print(f"Wrote {out_path} ({result['calibration_provenance']['elapsed_sec']:.2f}s)")
    print("QUANT-ROT-1 panel aggregate (mean rel-L2 reduction % vs no_rotation):")
    for arm in PRIMARY_ARMS:
        if arm not in agg:
            continue
        g256 = agg[arm]["g256"]
        g32 = agg[arm]["g32"]
        print(
            f"  {arm:18s} | g256 act={g256['mean_act_rel_l2_reduction_pct']:+6.2f}% "
            f"joint={g256['mean_joint_q4k_rel_l2_reduction_pct']:+6.2f}% "
            f"amax_ratio={g256['mean_block_amax_ratio_vs_ctrl']:.3f} | "
            f"g32 act={g32['mean_act_rel_l2_reduction_pct']:+6.2f}% "
            f"joint={g32['mean_joint_q4k_rel_l2_reduction_pct']:+6.2f}%"
        )
    m1a = result["summary"]["m1a_sq8_vs_q8_0"]
    dith = m1a["qwen38_27b_continuous_sub_lsb_dithered"]
    if dith:
        print(
            f"M1(a) SQ8 vs Q8_0 (dithered cont): weight rel-L2 Q8_0={dith['weight_q8_0_mean_rel_l2']:.5f} "
            f"vs SQ8={dith['weight_sq8_mean_rel_l2']:.5f} "
            f"(ratio={dith['weight_sq8_over_q8_0_mean_ratio']:.2f}x), "
            f"W8A8 rel-L2 Q8_0={dith['w8a8_q8_0_x_q8_0_mean_rel_l2']:.5f} "
            f"vs SQ8(pertok)={dith['w8a8_sq8_x_pertok_mean_rel_l2']:.5f} "
            f"(ratio={dith['w8a8_sq8_pertok_over_q8_0_ratio']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
