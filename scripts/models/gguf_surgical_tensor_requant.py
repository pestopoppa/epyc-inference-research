#!/usr/bin/env python3
"""Surgical GGUF tensor requantizer preserving untouched tensors byte-for-byte.

Re-encodes only selected tensors (e.g., HIP-unsupported GGML_TYPE_Q2_0 tensors)
into a target GGML quantization format while copying all GGUF KV metadata and
all non-selected tensors byte-for-byte.

For Q2_0 -> Q4_0, supports mathematically lossless bit-exact embedding:
  block_q2_0 (64 weights, fp16 scale d, q in {0,1,2,3} => (q - 1) * d)
maps directly to two block_q4_0 blocks (32 weights each, identical fp16 scale d,
nibble q4 = q + 7 in {7,8,9,10} => (q4 - 8) * d) with 0.0 dequantization error.
For arbitrary target types (or --mode ggml), dequantizes to F32 and re-quantizes
through libggml-base.so's native C routines.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
STREAM_CHUNK_BYTES = 16 * 1024 * 1024

# (ggml_type_id, canonical_name, block_size, type_size_bytes)
# Matches ggml/include/ggml.h and ggml/src/ggml.c type_traits table.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}

GGML_NAME_TO_ID: dict[str, int] = {
    name.upper(): tid for tid, (name, _, _) in GGML_TYPES.items()
}

GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q2_0 = 42

# GGUF scalar metadata value types -> fixed byte sizes (string=8, array=9 handled dynamically).
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ttype: int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.ttype][0]

    @property
    def n_per_row(self) -> int:
        return self.dims[0] if self.dims else 1

    @property
    def n_rows(self) -> int:
        rows = 1
        for d in self.dims[1:]:
            rows *= d
        return rows


@dataclass(frozen=True)
class GgufHeader:
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    kv_raw_bytes: bytes
    tensors: tuple[TensorInfo, ...]
    data_start: int
    file_size: int


def parse_ggml_type_name(name: str) -> int:
    key = name.strip().upper()
    if key not in GGML_NAME_TO_ID:
        raise ValueError(f"Unknown GGML type name: {name!r}")
    return GGML_NAME_TO_ID[key]


def ggml_tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    if ttype not in GGML_TYPES:
        raise ValueError(f"Unsupported GGML type id: {ttype}")
    type_name, blck_size, type_size = GGML_TYPES[ttype]
    ne0 = dims[0] if dims else 1
    if ne0 % blck_size != 0:
        raise ValueError(
            f"Tensor ne[0]={ne0} is not divisible by block size {blck_size} for {type_name}"
        )
    row_bytes = (ne0 // blck_size) * type_size
    n_rows = 1
    for d in dims[1:]:
        n_rows *= d
    return row_bytes * n_rows


def align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    buf = fp.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: wanted {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(fp: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", _read_exact(fp, 8))
    return _read_exact(fp, n).decode("utf-8")


def _skip_gguf_value(fp: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        fp.seek(_GGUF_SCALAR_SIZES[vtype], 1)
    elif vtype == 8:  # STRING
        (n,) = struct.unpack("<Q", _read_exact(fp, 8))
        fp.seek(n, 1)
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type in _GGUF_SCALAR_SIZES:
            fp.seek(_GGUF_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(fp, elem_type)
    else:
        raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def parse_gguf_header(path: Path) -> GgufHeader:
    file_size = path.stat().st_size
    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

        kv_start = fp.tell()
        alignment = DEFAULT_ALIGNMENT
        for _ in range(kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            if key == "general.alignment":
                if vtype == 4:  # UINT32
                    (alignment,) = struct.unpack("<I", _read_exact(fp, 4))
                elif vtype == 5:  # INT32
                    (alignment,) = struct.unpack("<i", _read_exact(fp, 4))
                elif vtype == 10:  # UINT64
                    (alignment,) = struct.unpack("<Q", _read_exact(fp, 8))
                else:
                    raise ValueError(f"Unexpected vtype {vtype} for general.alignment")
                if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment}")
            else:
                _skip_gguf_value(fp, vtype)
        kv_end = fp.tell()

        fp.seek(kv_start)
        kv_raw_bytes = _read_exact(fp, kv_end - kv_start)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_gguf_string(fp)
            (n_dims,) = struct.unpack("<I", _read_exact(fp, 4))
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fp, 8 * n_dims))
            ttype, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            nbytes = ggml_tensor_nbytes(dims, ttype)
            tensors.append(TensorInfo(name=name, dims=dims, ttype=ttype, offset=offset, nbytes=nbytes))

        data_start = align_up(fp.tell(), alignment)

    # Validate payload bounds and non-overlap in offset order.
    ordered = sorted(tensors, key=lambda t: t.offset)
    prev_end = 0
    for t in ordered:
        if t.offset % alignment != 0:
            raise ValueError(f"Tensor {t.name} offset {t.offset} not aligned to {alignment}")
        if t.offset < prev_end:
            raise ValueError(f"Overlapping tensor payloads at {t.name}: offset {t.offset} < {prev_end}")
        end_abs = data_start + t.offset + t.nbytes
        if end_abs > file_size:
            raise ValueError(
                f"Tensor {t.name} extends past EOF ({end_abs} > {file_size})"
            )
        prev_end = t.offset + t.nbytes

    return GgufHeader(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        alignment=alignment,
        kv_raw_bytes=kv_raw_bytes,
        tensors=tuple(tensors),
        data_start=data_start,
        file_size=file_size,
    )


def exact_q2_0_to_q4_0(src_bytes: bytes) -> bytes:
    """Losslessly transcode GGML_TYPE_Q2_0 payload into GGML_TYPE_Q4_0.

    Each 18-byte block_q2_0 (64 weights, fp16 scale d, 2-bit quants q in {0..3}
    decoding to (q - 1) * d) splits into two 18-byte block_q4_0 blocks (32 weights
    each, identical fp16 scale d, 4-bit nibbles q4 = q + 7 in {7..10} decoding to
    (q4 - 8) * d). Dequantized F32 values are bit-for-bit identical (0.0 error).
    """
    if len(src_bytes) % 18 != 0:
        raise ValueError(f"Q2_0 payload size {len(src_bytes)} is not a multiple of 18 bytes")
    n_blocks = len(src_bytes) // 18
    if n_blocks == 0:
        return b""

    raw = np.frombuffer(src_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    scales = raw[:, 0:2]  # (N, 2) exact FP16 scale bytes
    qs2 = raw[:, 2:18]    # (N, 16), 4 x 2-bit quants per byte

    # Unpack 64 2-bit quants per block in natural order j = 0..63.
    q2 = np.empty((n_blocks, 16, 4), dtype=np.uint8)
    q2[:, :, 0] = qs2 & 0x03
    q2[:, :, 1] = (qs2 >> 2) & 0x03
    q2[:, :, 2] = (qs2 >> 4) & 0x03
    q2[:, :, 3] = (qs2 >> 6) & 0x03
    q4 = q2.reshape(n_blocks, 64) + np.uint8(7)  # {7, 8, 9, 10} => (q4 - 8) == (q2 - 1)

    out = np.empty((n_blocks, 2, 18), dtype=np.uint8)
    # First half-block: weights 0..31 -> low nibble 0..15, high nibble 16..31
    out[:, 0, 0:2] = scales
    out[:, 0, 2:18] = q4[:, 0:16] | (q4[:, 16:32] << np.uint8(4))
    # Second half-block: weights 32..63 -> low nibble 32..47, high nibble 48..63
    out[:, 1, 0:2] = scales
    out[:, 1, 2:18] = q4[:, 32:48] | (q4[:, 48:64] << np.uint8(4))
    return out.tobytes()


class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


_TO_FLOAT_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


class GgmlLib:
    """Minimal ctypes wrapper over libggml-base.so for dequantize/quantize + verification."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(str(lib_path))

        self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(_GgmlTypeTraits)

        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_row_size.restype = ctypes.c_size_t

        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_init.restype = None

        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self._inited_types: set[int] = set()

    def row_size(self, ttype: int, n_per_row: int) -> int:
        return int(self.lib.ggml_row_size(ttype, n_per_row))

    def dequantize_rows(self, ttype: int, raw_bytes: bytes, n_per_row: int, n_rows: int) -> np.ndarray:
        expected = self.row_size(ttype, n_per_row) * n_rows
        if len(raw_bytes) != expected:
            raise ValueError(f"Expected {expected} bytes for dequantize_rows, got {len(raw_bytes)}")
        if ttype == 0:  # F32
            return np.frombuffer(raw_bytes, dtype=np.float32).copy().reshape(n_rows, n_per_row)
        traits = self.lib.ggml_get_type_traits(ttype).contents
        if not traits.to_float:
            raise RuntimeError(f"GGML type {ttype} has no to_float dequantizer in {self.lib_path}")
        to_float = _TO_FLOAT_FUNC(traits.to_float)
        src_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        dst = np.empty((n_rows, n_per_row), dtype=np.float32)
        total_elems = n_rows * n_per_row
        to_float(
            src_buf.ctypes.data_as(ctypes.c_void_p),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            total_elems,
        )
        return dst

    def quantize_rows(self, dst_type: int, f32_rows: np.ndarray) -> bytes:
        arr = np.ascontiguousarray(f32_rows, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_rows, n_per_row), got shape {arr.shape}")
        n_rows, n_per_row = arr.shape
        if dst_type == 0:
            return arr.tobytes()
        if dst_type not in self._inited_types:
            self.lib.ggml_quantize_init(dst_type)
            self._inited_types.add(dst_type)
        out_nbytes = self.row_size(dst_type, n_per_row) * n_rows
        out_buf = np.empty(out_nbytes, dtype=np.uint8)
        written = self.lib.ggml_quantize_chunk(
            dst_type,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_buf.ctypes.data_as(ctypes.c_void_p),
            0,
            n_rows,
            n_per_row,
            None,
        )
        if int(written) != out_nbytes:
            raise RuntimeError(
                f"ggml_quantize_chunk wrote {written} bytes, expected {out_nbytes}"
            )
        return out_buf.tobytes()


def _select_tensors(
    tensors: tuple[TensorInfo, ...],
    from_type: int | None,
    tensor_regex: re.Pattern[str] | None,
) -> set[str]:
    selected: set[str] = set()
    for t in tensors:
        if from_type is not None and t.ttype != from_type:
            continue
        if tensor_regex is not None and not tensor_regex.search(t.name):
            continue
        selected.add(t.name)
    return selected


def _pack_tensor_info_entry(t: TensorInfo, ttype: int, offset: int) -> bytes:
    name_b = t.name.encode("utf-8")
    parts = [
        struct.pack("<Q", len(name_b)),
        name_b,
        struct.pack("<I", len(t.dims)),
        struct.pack(f"<{len(t.dims)}Q", *t.dims),
        struct.pack("<IQ", ttype, offset),
    ]
    return b"".join(parts)


def convert_tensor_payload(
    src_bytes: bytes,
    tensor: TensorInfo,
    dst_type: int,
    mode: str,
    ggml_lib: GgmlLib | None,
    verify_rows: int = 256,
) -> tuple[bytes, dict[str, object]]:
    """Convert one tensor payload from tensor.ttype to dst_type and compute error metrics."""
    use_exact = (
        tensor.ttype == GGML_TYPE_Q2_0
        and dst_type == GGML_TYPE_Q4_0
        and mode in ("auto", "exact")
    )
    if mode == "exact" and not use_exact:
        raise ValueError(
            f"--mode exact is only supported for Q2_0 -> Q4_0 (got {tensor.type_name} -> {GGML_TYPES[dst_type][0]})"
        )

    if use_exact:
        dst_bytes = exact_q2_0_to_q4_0(src_bytes)
        used_mode = "exact_q2_0_to_q4_0"
    else:
        if ggml_lib is None:
            raise ValueError(
                f"libggml-base.so is required for {tensor.type_name} -> {GGML_TYPES[dst_type][0]} (mode={mode})"
            )
        # Process in row chunks to bound transient F32 RAM to ~64 MiB.
        n_per_row = tensor.n_per_row
        n_rows = tensor.n_rows
        src_row_bytes = ggml_lib.row_size(tensor.ttype, n_per_row)
        chunk_rows = max(1, (16 * 1024 * 1024) // max(1, n_per_row * 4))
        chunks: list[bytes] = []
        for row_start in range(0, n_rows, chunk_rows):
            r_cnt = min(chunk_rows, n_rows - row_start)
            b0 = row_start * src_row_bytes
            b1 = (row_start + r_cnt) * src_row_bytes
            f32_chunk = ggml_lib.dequantize_rows(tensor.ttype, src_bytes[b0:b1], n_per_row, r_cnt)
            chunks.append(ggml_lib.quantize_rows(dst_type, f32_chunk))
        dst_bytes = b"".join(chunks)
        used_mode = "ggml_f32_requant"

    expected_dst = ggml_tensor_nbytes(tensor.dims, dst_type)
    if len(dst_bytes) != expected_dst:
        raise RuntimeError(
            f"Converted tensor {tensor.name} size mismatch: {len(dst_bytes)} != {expected_dst}"
        )

    metrics: dict[str, object] = {
        "name": tensor.name,
        "dims": list(tensor.dims),
        "src_type": tensor.type_name,
        "dst_type": GGML_TYPES[dst_type][0],
        "src_bytes": len(src_bytes),
        "dst_bytes": len(dst_bytes),
        "conversion_mode": used_mode,
        "verified_rows": 0,
        "max_abs_err": None,
        "rmse": None,
    }

    if ggml_lib is not None and verify_rows != 0:
        n_per_row = tensor.n_per_row
        n_rows = tensor.n_rows
        src_row_bytes = ggml_lib.row_size(tensor.ttype, n_per_row)
        dst_row_bytes = ggml_lib.row_size(dst_type, n_per_row)
        if verify_rows < 0 or verify_rows >= n_rows:
            row_indices = list(range(n_rows))
        else:
            # Spread verification uniformly across experts/rows including first and last row.
            step = max(1, n_rows // verify_rows)
            row_indices = sorted(set(list(range(0, n_rows, step))[: verify_rows - 1] + [n_rows - 1]))
        max_abs = 0.0
        sq_sum = 0.0
        elem_cnt = 0
        for r in row_indices:
            s_slice = src_bytes[r * src_row_bytes : (r + 1) * src_row_bytes]
            d_slice = dst_bytes[r * dst_row_bytes : (r + 1) * dst_row_bytes]
            f_src = ggml_lib.dequantize_rows(tensor.ttype, s_slice, n_per_row, 1)
            f_dst = ggml_lib.dequantize_rows(dst_type, d_slice, n_per_row, 1)
            diff = np.abs(f_src - f_dst)
            cur_max = float(diff.max())
            if cur_max > max_abs:
                max_abs = cur_max
            sq_sum += float(np.sum(diff.astype(np.float64) ** 2))
            elem_cnt += n_per_row
        metrics["verified_rows"] = len(row_indices)
        metrics["max_abs_err"] = max_abs
        metrics["rmse"] = math.sqrt(sq_sum / max(1, elem_cnt))
        if used_mode == "exact_q2_0_to_q4_0" and max_abs != 0.0:
            raise RuntimeError(
                f"Exact Q2_0->Q4_0 verification failed on {tensor.name}: max_abs_err={max_abs}"
            )

    return dst_bytes, metrics


def surgical_requantize_gguf(
    input_path: Path,
    output_path: Path,
    *,
    to_type: int,
    from_type: int | None = None,
    tensor_regex: str | None = None,
    mode: str = "auto",
    libggml_base: Path | None = None,
    verify_rows: int = 256,
    verify_untouched_sha256: bool = True,
    dry_run: bool = False,
) -> dict[str, object]:
    if from_type is None and tensor_regex is None:
        raise ValueError("Must specify at least one selector: from_type and/or tensor_regex")

    header = parse_gguf_header(input_path)
    pattern = re.compile(tensor_regex) if tensor_regex is not None else None
    selected_names = _select_tensors(header.tensors, from_type, pattern)
    if not selected_names:
        raise ValueError("Selector matched 0 tensors in input GGUF")

    ggml_lib = GgmlLib(libggml_base) if libggml_base is not None else None

    # Validate target dimensions and precompute new layout before writing anything.
    new_specs: list[tuple[TensorInfo, int, int, int]] = []  # (orig, new_type, new_offset, new_nbytes)
    cur_offset = 0
    for t in header.tensors:
        if t.name in selected_names:
            new_ttype = to_type
            new_nbytes = ggml_tensor_nbytes(t.dims, new_ttype)
        else:
            new_ttype = t.ttype
            new_nbytes = t.nbytes
        if ggml_lib is not None:
            lib_nbytes = ggml_lib.row_size(new_ttype, t.n_per_row) * t.n_rows
            if lib_nbytes != new_nbytes:
                raise RuntimeError(
                    f"Size table mismatch vs libggml-base for {t.name}: {new_nbytes} != {lib_nbytes}"
                )
        new_specs.append((t, new_ttype, cur_offset, new_nbytes))
        cur_offset = align_up(cur_offset + new_nbytes, header.alignment)

    # Build output header bytes.
    header_parts = [
        GGUF_MAGIC,
        struct.pack("<IQQ", header.version, header.tensor_count, header.kv_count),
        header.kv_raw_bytes,
    ]
    for orig, new_ttype, new_offset, _ in new_specs:
        header_parts.append(_pack_tensor_info_entry(orig, new_ttype, new_offset))
    header_blob = b"".join(header_parts)
    out_data_start = align_up(len(header_blob), header.alignment)
    header_pad = b"\x00" * (out_data_start - len(header_blob))
    expected_out_size = out_data_start + (
        new_specs[-1][2] + new_specs[-1][3] if new_specs else 0
    )

    report: dict[str, object] = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "gguf_version": header.version,
        "alignment": header.alignment,
        "kv_count": header.kv_count,
        "kv_bytes_preserved_exact": len(header.kv_raw_bytes),
        "total_tensors": header.tensor_count,
        "converted_tensor_count": len(selected_names),
        "untouched_tensor_count": header.tensor_count - len(selected_names),
        "input_file_bytes": header.file_size,
        "output_file_bytes": expected_out_size,
        "size_delta_bytes": expected_out_size - header.file_size,
        "target_type": GGML_TYPES[to_type][0],
        "dry_run": dry_run,
        "converted_tensors": [],
        "untouched_byte_for_byte_verified": False,
        "untouched_aggregate_sha256": None,
    }

    if dry_run:
        report["converted_tensors"] = [
            {
                "name": orig.name,
                "dims": list(orig.dims),
                "src_type": orig.type_name,
                "dst_type": GGML_TYPES[new_ttype][0],
                "src_bytes": orig.nbytes,
                "dst_bytes": new_nbytes,
            }
            for orig, new_ttype, _, new_nbytes in new_specs
            if orig.name in selected_names
        ]
        return report

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(output_path.suffix + ".part")

    src_untouched_hash = hashlib.sha256()
    converted_records: list[dict[str, object]] = []

    with input_path.open("rb") as fin, tmp_out.open("wb") as fout:
        fout.write(header_blob)
        if header_pad:
            fout.write(header_pad)

        for idx, (orig, new_ttype, new_offset, new_nbytes) in enumerate(new_specs):
            expected_pos = out_data_start + new_offset
            cur_pos = fout.tell()
            if cur_pos < expected_pos:
                fout.write(b"\x00" * (expected_pos - cur_pos))
            elif cur_pos != expected_pos:
                raise RuntimeError(f"Output write cursor mismatch at {orig.name}: {cur_pos} != {expected_pos}")

            fin.seek(header.data_start + orig.offset)

            if orig.name in selected_names:
                src_bytes = _read_exact(fin, orig.nbytes)
                dst_bytes, metrics = convert_tensor_payload(
                    src_bytes,
                    orig,
                    new_ttype,
                    mode=mode,
                    ggml_lib=ggml_lib,
                    verify_rows=verify_rows,
                )
                fout.write(dst_bytes)
                converted_records.append(metrics)
            else:
                remaining = orig.nbytes
                while remaining > 0:
                    chunk = _read_exact(fin, min(remaining, STREAM_CHUNK_BYTES))
                    if verify_untouched_sha256:
                        src_untouched_hash.update(chunk)
                    fout.write(chunk)
                    remaining -= len(chunk)

            # Pad between tensors (not required after the very last tensor, matching GGUF writer).
            if idx + 1 < len(new_specs):
                next_pos = out_data_start + new_specs[idx + 1][2]
                pad_len = next_pos - fout.tell()
                if pad_len > 0:
                    fout.write(b"\x00" * pad_len)

    tmp_out.replace(output_path)

    # Re-parse output GGUF and verify untouched tensors + KV bytes byte-for-byte.
    out_header = parse_gguf_header(output_path)
    if out_header.kv_raw_bytes != header.kv_raw_bytes:
        raise RuntimeError("Output KV raw bytes diverged from input")
    if out_header.tensor_count != header.tensor_count:
        raise RuntimeError("Output tensor count diverged from input")

    if verify_untouched_sha256:
        dst_untouched_hash = hashlib.sha256()
        with output_path.open("rb") as fout_check:
            for orig, out_t in zip(header.tensors, out_header.tensors, strict=True):
                if orig.name != out_t.name or orig.dims != out_t.dims:
                    raise RuntimeError(f"Output tensor metadata mismatch for {orig.name}")
                if orig.name in selected_names:
                    if out_t.ttype != to_type:
                        raise RuntimeError(f"Output tensor {orig.name} type mismatch")
                    continue
                if out_t.ttype != orig.ttype or out_t.nbytes != orig.nbytes:
                    raise RuntimeError(f"Untouched tensor {orig.name} changed type or size")
                fout_check.seek(out_header.data_start + out_t.offset)
                remaining = out_t.nbytes
                while remaining > 0:
                    chunk = _read_exact(fout_check, min(remaining, STREAM_CHUNK_BYTES))
                    dst_untouched_hash.update(chunk)
                    remaining -= len(chunk)
        src_hex = src_untouched_hash.hexdigest()
        dst_hex = dst_untouched_hash.hexdigest()
        if src_hex != dst_hex:
            raise RuntimeError(
                f"Untouched tensor byte-for-byte verification FAILED: {src_hex} != {dst_hex}"
            )
        report["untouched_byte_for_byte_verified"] = True
        report["untouched_aggregate_sha256"] = dst_hex

    report["output_file_bytes"] = output_path.stat().st_size
    report["size_delta_bytes"] = int(report["output_file_bytes"]) - header.file_size
    report["converted_tensors"] = converted_records
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Surgically requantize selected GGUF tensors while preserving all other tensors byte-for-byte."
    )
    parser.add_argument("input", type=Path, help="Input GGUF path")
    parser.add_argument("output", type=Path, help="Output GGUF path")
    parser.add_argument(
        "--from-type",
        type=str,
        default=None,
        help="Select tensors with this GGML type (e.g. q2_0)",
    )
    parser.add_argument(
        "--tensor-regex",
        type=str,
        default=None,
        help="Select tensors whose name matches this regex",
    )
    parser.add_argument(
        "--to-type",
        type=str,
        required=True,
        help="Target GGML type (e.g. q4_0, iq4_nl, q8_0)",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "exact", "ggml"),
        default="auto",
        help="Conversion mode: auto (exact Q2_0->Q4_0 when applicable, else ggml), exact, or ggml",
    )
    parser.add_argument(
        "--libggml-base",
        type=Path,
        default=None,
        help="Path to libggml-base.so for ggml quantization and/or independent dequant verification",
    )
    parser.add_argument(
        "--verify-rows",
        type=int,
        default=256,
        help="Number of rows per converted tensor to verify via libggml-base.so (-1=all, 0=skip)",
    )
    parser.add_argument(
        "--no-verify-untouched-sha256",
        action="store_true",
        help="Skip full output re-read SHA-256 verification of untouched tensors",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect layout and size delta without writing")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON report output path")

    args = parser.parse_args(argv)
    from_tid = parse_ggml_type_name(args.from_type) if args.from_type is not None else None
    to_tid = parse_ggml_type_name(args.to_type)

    report = surgical_requantize_gguf(
        args.input,
        args.output,
        to_type=to_tid,
        from_type=from_tid,
        tensor_regex=args.tensor_regex,
        mode=args.mode,
        libggml_base=args.libggml_base,
        verify_rows=args.verify_rows,
        verify_untouched_sha256=not args.no_verify_untouched_sha256,
        dry_run=args.dry_run,
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
