#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1017-MXFP4 Offline GGUF-Header Residency Sizing Analyzer (`GC-4b`).

Pure-Python, zero-inference, header-only GGUF v2/v3 parser and residency modeler
for DeepSeek-V4.1-Flash-1017-MXFP4 (9-shard trunk + DSpark drafters) on the
EPYC 9655 Zen 5 (`E22` DDR5-5600, 1,152 GiB physical / 1,133.42 GiB OS-visible)
+ AMD MI210 (`64 GiB` HBM2e) host.

Design invariants:
  1. Zero tensor payload I/O: parses GGUF headers, metadata KVs (seeking past
     large arrays), and tensor descriptor tables in milliseconds (< 1 s across
     all 9 shards + companion DSpark files). Zero `torch` or external deps.
  2. Exact byte accounting: verifies every GGML quant type block/type size
     against `ggml.h` / `ggml.c` and reconciles sum(tensor_bytes) + header/
     alignment padding against on-disk file size.
  3. Clear epistemic separation between:
     - GGUF-header exact facts (parsed live from disk),
     - Retained empirical evidence (cited with commit SHA, artifact path, date,
       and `E21-pre-20261129` vs `E22-cpu-membw-ddr5-5600-20261129` era tag),
     - Analytical sizing assumptions (KV cache, compute scratch, co-residency
       fleet envelopes, OS/page-cache & earlyoom margins).
  4. Operator decision input ONLY (§A00): compares Policy A (full RAM resident),
     Policy B (split residency: non-Engram resident + Engram mmap-streamed), and
     Policy C (co-resident production fleet envelope) without asserting a
     unilateral residency policy override.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Sequence

# ---------------------------------------------------------------------------
# Constants & GGML Type Table (exact match to ggml/include/ggml.h + ggml.c)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "epyc.gc4b_ds41_1017_residency_sizing.v1"
MEMORY_BW_ERA = "E22-cpu-membw-ddr5-5600-20261129"
LEGACY_ERA = "E21-pre-20261129-df-off"

KIB = 1024
MIB = 1024**2
GIB = 1024**3

DEFAULT_TRUNK_DIR = Path("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf")
DEFAULT_TRUNK_GLOB = "DeepSeek-V4.1-Flash-1017-MXFP4-experts-*-of-00009.gguf"
DEFAULT_DSPARK_UNSLOTH = Path(
    "/mnt/raid0/llm/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/"
    "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
)
DEFAULT_DSPARK_RUNNABLE = Path(
    "/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf"
)

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = frozenset({2, 3})

# GGUF metadata value type IDs -> (struct format char, byte size) for fixed scalars.
GGUF_SCALAR_TYPES: dict[int, tuple[str, int]] = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


@dataclass(frozen=True)
class GGMLTypeSpec:
    type_id: int
    name: str
    blck_size: int
    type_size: int

    @property
    def bits_per_weight(self) -> float:
        return (self.type_size * 8.0) / self.blck_size


# Exact GGML type traits from ggml/include/ggml.h + ggml/src/ggml.c.
GGML_TYPES: dict[int, GGMLTypeSpec] = {
    0: GGMLTypeSpec(0, "F32", 1, 4),
    1: GGMLTypeSpec(1, "F16", 1, 2),
    2: GGMLTypeSpec(2, "Q4_0", 32, 18),
    3: GGMLTypeSpec(3, "Q4_1", 32, 20),
    6: GGMLTypeSpec(6, "Q5_0", 32, 22),
    7: GGMLTypeSpec(7, "Q5_1", 32, 24),
    8: GGMLTypeSpec(8, "Q8_0", 32, 34),
    9: GGMLTypeSpec(9, "Q8_1", 32, 36),
    10: GGMLTypeSpec(10, "Q2_K", 256, 84),
    11: GGMLTypeSpec(11, "Q3_K", 256, 110),
    12: GGMLTypeSpec(12, "Q4_K", 256, 144),
    13: GGMLTypeSpec(13, "Q5_K", 256, 176),
    14: GGMLTypeSpec(14, "Q6_K", 256, 210),
    15: GGMLTypeSpec(15, "Q8_K", 256, 292),
    16: GGMLTypeSpec(16, "IQ2_XXS", 256, 66),
    17: GGMLTypeSpec(17, "IQ2_XS", 256, 74),
    18: GGMLTypeSpec(18, "IQ3_XXS", 256, 98),
    19: GGMLTypeSpec(19, "IQ1_S", 256, 50),
    20: GGMLTypeSpec(20, "IQ4_NL", 32, 18),
    21: GGMLTypeSpec(21, "IQ3_S", 256, 110),
    22: GGMLTypeSpec(22, "IQ2_S", 256, 82),
    23: GGMLTypeSpec(23, "IQ4_XS", 256, 136),
    24: GGMLTypeSpec(24, "I8", 1, 1),
    25: GGMLTypeSpec(25, "I16", 1, 2),
    26: GGMLTypeSpec(26, "I32", 1, 4),
    27: GGMLTypeSpec(27, "I64", 1, 8),
    28: GGMLTypeSpec(28, "F64", 1, 8),
    29: GGMLTypeSpec(29, "IQ1_M", 256, 56),
    30: GGMLTypeSpec(30, "BF16", 1, 2),
    34: GGMLTypeSpec(34, "TQ1_0", 256, 54),
    35: GGMLTypeSpec(35, "TQ2_0", 256, 66),
    39: GGMLTypeSpec(39, "MXFP4", 32, 17),
    40: GGMLTypeSpec(40, "NVFP4", 64, 36),
    41: GGMLTypeSpec(41, "Q1_0", 128, 18),
    42: GGMLTypeSpec(42, "Q2_0", 32, 10),
}

# Host hardware constants (EPYC 9655 Zen 5 + MI210 gfx90a).
HOST_PHYSICAL_RAM_GIB = 1152.0         # 12 x 96 GiB DDR5-5600 DIMMs (288 GiB/NUMA node)
HOST_OS_VISIBLE_RAM_GIB = 1133.4167    # Live `free -b` on 4 NPS4 nodes (~283.35 GiB/node)
HOST_NUMA_NODES = 4
HOST_DIMM_PER_NODE_GIB = 288.0
HOST_USABLE_PER_NODE_GIB = 283.3542
MI210_HBM_TOTAL_GIB = 64.0
MI210_HBM_USABLE_GIB = 60.0            # Conservative budget after ROCm/KFD reserve
OS_MARGIN_LOW_GIB = 64.0               # Minimum recommended OS/page-cache headroom
OS_MARGIN_HIGH_GIB = 100.0             # Target conservative OS/page-cache headroom
EARLYOOM_SIGTERM_GIB = 40.0            # Live earlyoom -M 41943040 KiB
EARLYOOM_SIGKILL_GIB = 20.0            # Live earlyoom -M ,20971520 KiB

# Default KV cache sweep grid from GC-4b task specification.
DEFAULT_KV_CONTEXTS = (16384, 32768, 65536, 131072, 262144)
DEFAULT_KV_SLOTS = (1, 4)
DEFAULT_KV_DTYPES = ("f16", "q8_0")

# Hygiene checks for durable receipts (mirrors scripts/hooks/pii_precommit.sh).
_LONG_DIGIT_RUN_RE = re.compile(r"\b[0-9]{12,19}\b")
_RAW_INT_THRESHOLD = 10**11


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 Header-Only Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGUFTensorInfo:
    shard_name: str
    name: str
    dims: tuple[int, ...]
    ggml_type_id: int
    ggml_type_name: str
    offset: int
    n_elements: int
    nbytes: int
    tensor_class: str


@dataclass(frozen=True)
class GGUFShardHeader:
    path: str
    filename: str
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    header_end_bytes: int
    data_offset_bytes: int
    file_size_bytes: int
    tensor_data_sum_bytes: int
    tensor_section_span_bytes: int
    padding_and_header_bytes: int
    byte_accounting_exact: bool
    metadata: dict[str, Any]
    tensors: tuple[GGUFTensorInfo, ...]


def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def ggml_tensor_nbytes(dims: Sequence[int], ggml_type_id: int) -> tuple[int, int, str]:
    """Compute exact (n_elements, nbytes, type_name) for a GGML tensor shape."""
    if not dims:
        raise ValueError("Tensor dims cannot be empty")
    if ggml_type_id not in GGML_TYPES:
        raise ValueError(f"Unsupported ggml_type_id={ggml_type_id}")
    spec = GGML_TYPES[ggml_type_id]
    ne0 = int(dims[0])
    if ne0 <= 0:
        raise ValueError(f"Invalid ne[0]={ne0} in dims={dims}")
    if ne0 % spec.blck_size != 0:
        raise ValueError(
            f"ne[0]={ne0} not divisible by blck_size={spec.blck_size} for {spec.name}"
        )
    n_rows = 1
    for d in dims[1:]:
        di = int(d)
        if di <= 0:
            raise ValueError(f"Invalid dim={di} in dims={dims}")
        n_rows *= di
    n_elements = ne0 * n_rows
    nbytes = (ne0 // spec.blck_size) * spec.type_size * n_rows
    return n_elements, nbytes, spec.name


def classify_ds41_tensor(name: str, *, is_dspark: bool = False) -> str:
    """Classify a DeepSeek-V4.1-Flash or DSpark tensor into a semantic residency class."""
    if "engram_embd" in name:
        return "engram_lookup_tables"
    if "engram" in name:
        return "engram_projections"

    # Check MTP layers (blk.40+ or mtp.* in trunk; DSpark standalone uses blk.0..2).
    if not is_dspark:
        if name.startswith("mtp."):
            return "mtp_layers"
        m_blk = re.match(r"^blk\.(\d+)\.", name)
        if m_blk and int(m_blk.group(1)) >= 40:
            return "mtp_layers"

    if name.startswith("token_embd."):
        return "token_embd"
    if name in ("output.weight", "output.bias"):
        return "output_head"
    if name in ("output_norm.weight", "enc.output_norm.weight") or name.endswith(
        (
            ".attn_norm.weight",
            ".attn_q_a_norm.weight",
            ".attn_kv_a_norm.weight",
            ".attn_compressor_norm.weight",
            ".ffn_norm.weight",
            ".dspark_main_norm.weight",
        )
    ):
        return "norms"

    # DSpark bridge / Markov / confidence heads.
    if (
        name in (
            "fc.weight",
            "conf_proj.weight",
            "markov_w1.weight",
            "markov_w2.weight",
            "dspark_confidence_proj.weight",
            "dspark_markov_embd.weight",
            "dspark_markov_head.weight",
        )
        or ".dspark_main_proj." in name
    ):
        return "dspark_bridge_and_markov"

    if any(
        tok in name
        for tok in (".ffn_gate_exps.", ".ffn_up_exps.", ".ffn_down_exps.", ".ffn_gate_up_exps.")
    ):
        return "routed_moe_experts"
    if any(tok in name for tok in (".ffn_gate_shexp.", ".ffn_up_shexp.", ".ffn_down_shexp.")):
        return "shared_experts"
    if any(tok in name for tok in (".ffn_gate_inp.", ".exp_probs_b.", ".exp_probs_b_vl.")):
        return "moe_router"
    if ".indexer." in name:
        return "lightning_indexer"
    if any(tok in name for tok in (".hc_attn_", ".hc_ffn_")):
        return "hyper_connections"
    if any(
        tok in name
        for tok in (
            ".attn_q_a.",
            ".attn_q_b.",
            ".attn_kv.",
            ".attn_output_a.",
            ".attn_output_b.",
            ".attn_sinks.",
            ".attn_compressor_kv.",
            ".attn_compressor_gate.",
        )
    ):
        return "attention_mla"
    if any(tok in name for tok in (".ffn_gate.", ".ffn_up.", ".ffn_down.")):
        return "dense_ffn"
    return "unclassified"


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes (got {len(buf)})")
    return buf


def _read_gguf_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_or_skip_gguf_value(
    f: BinaryIO,
    vtype: int,
    *,
    capture: bool,
    max_array_capture: int = 64,
) -> Any:
    if vtype == GGUF_TYPE_STRING:
        if capture:
            return _read_gguf_string(f)
        (length,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(length, os.SEEK_CUR)
        return None
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in GGUF_SCALAR_TYPES:
            fmt_ch, elem_sz = GGUF_SCALAR_TYPES[elem_type]
            total_sz = elem_sz * count
            if capture and count <= max_array_capture:
                raw = _read_exact(f, total_sz)
                return list(struct.unpack("<" + fmt_ch * count, raw))
            f.seek(total_sz, os.SEEK_CUR)
            return f"<array[{count}] scalar_type={elem_type}>"
        if capture and count <= max_array_capture:
            return [
                _read_or_skip_gguf_value(f, elem_type, capture=True, max_array_capture=max_array_capture)
                for _ in range(count)
            ]
        for _ in range(count):
            _read_or_skip_gguf_value(f, elem_type, capture=False, max_array_capture=max_array_capture)
        return f"<array[{count}] type={elem_type}>"
    if vtype in GGUF_SCALAR_TYPES:
        fmt_ch, elem_sz = GGUF_SCALAR_TYPES[vtype]
        raw = _read_exact(f, elem_sz)
        return struct.unpack("<" + fmt_ch, raw)[0] if capture else None
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def parse_gguf_header(
    path: str | Path,
    *,
    is_dspark: bool = False,
    max_array_capture: int = 64,
) -> GGUFShardHeader:
    """Parse a single GGUF v2/v3 file header and tensor table without reading tensor payloads."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{p}: invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"{p}: unsupported GGUF version {version}")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            skip_large = (
                key.startswith("tokenizer.ggml.")
                or "token_map" in key
                or key == "deepseek41.config"
            )
            val = _read_or_skip_gguf_value(
                f, vtype, capture=not skip_large, max_array_capture=max_array_capture
            )
            if not skip_large:
                metadata[key] = val

        tensors: list[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            tname = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = struct.unpack("<" + "Q" * n_dims, _read_exact(f, 8 * n_dims))
            ggml_type_id, offset = struct.unpack("<IQ", _read_exact(f, 12))
            n_elems, nbytes, type_name = ggml_tensor_nbytes(dims, ggml_type_id)
            tclass = classify_ds41_tensor(tname, is_dspark=is_dspark)
            tensors.append(
                GGUFTensorInfo(
                    shard_name=p.name,
                    name=tname,
                    dims=tuple(int(d) for d in dims),
                    ggml_type_id=int(ggml_type_id),
                    ggml_type_name=type_name,
                    offset=int(offset),
                    n_elements=n_elems,
                    nbytes=nbytes,
                    tensor_class=tclass,
                )
            )
        header_end = f.tell()

    alignment = int(metadata.get("general.alignment", 32))
    data_offset = align_up(header_end, alignment)
    tensor_sum = sum(t.nbytes for t in tensors)
    tensor_span = max((t.offset + t.nbytes for t in tensors), default=0)
    expected_min_size = data_offset + tensor_span
    expected_aligned_size = align_up(expected_min_size, alignment)
    exact_match = file_size in (expected_min_size, expected_aligned_size)
    padding_and_header = file_size - tensor_sum

    return GGUFShardHeader(
        path=str(p),
        filename=p.name,
        version=int(version),
        n_tensors=int(n_tensors),
        n_kv=int(n_kv),
        alignment=alignment,
        header_end_bytes=header_end,
        data_offset_bytes=data_offset,
        file_size_bytes=file_size,
        tensor_data_sum_bytes=tensor_sum,
        tensor_section_span_bytes=tensor_span,
        padding_and_header_bytes=padding_and_header,
        byte_accounting_exact=exact_match,
        metadata=metadata,
        tensors=tuple(tensors),
    )


# ---------------------------------------------------------------------------
# Artifact Aggregation (Multi-Shard Trunk + Companion DSpark Drafters)
# ---------------------------------------------------------------------------


def format_exact_bytes(nbytes: int) -> str:
    """Format exact integer bytes with comma grouping (avoids 12-19 digit PII regex runs)."""
    return f"{int(nbytes):,}"


def bytes_summary(nbytes: int) -> dict[str, Any]:
    """PII-safe byte summary carrying exact comma-formatted string + MiB/GiB floats."""
    return {
        "exact_bytes": format_exact_bytes(nbytes),
        "mib": round(nbytes / MIB, 4),
        "gib": round(nbytes / GIB, 4),
    }


def summarize_gguf_artifact(
    shard_paths: Sequence[str | Path],
    *,
    artifact_id: str,
    is_dspark: bool = False,
) -> dict[str, Any]:
    """Parse one or more GGUF shards header-only and aggregate exact byte breakdowns."""
    shards = [parse_gguf_header(p, is_dspark=is_dspark) for p in shard_paths]
    if not shards:
        raise ValueError(f"{artifact_id}: no shard paths provided")

    total_file_bytes = sum(s.file_size_bytes for s in shards)
    total_tensor_bytes = sum(s.tensor_data_sum_bytes for s in shards)
    total_padding_bytes = sum(s.padding_and_header_bytes for s in shards)
    total_tensors = sum(s.n_tensors for s in shards)
    total_elements = sum(t.n_elements for s in shards for t in s.tensors)

    by_class: dict[str, dict[str, Any]] = {}
    by_quant: dict[str, dict[str, Any]] = {}
    engram_tables: list[dict[str, Any]] = []
    unused_vl_bias_bytes = 0
    unused_vl_bias_count = 0

    for s in shards:
        for t in s.tensors:
            c_entry = by_class.setdefault(
                t.tensor_class,
                {"tensor_count": 0, "nbytes": 0, "n_elements": 0, "by_quant": {}},
            )
            c_entry["tensor_count"] += 1
            c_entry["nbytes"] += t.nbytes
            c_entry["n_elements"] += t.n_elements
            cq = c_entry["by_quant"].setdefault(t.ggml_type_name, {"tensor_count": 0, "nbytes": 0})
            cq["tensor_count"] += 1
            cq["nbytes"] += t.nbytes

            q_entry = by_quant.setdefault(
                t.ggml_type_name,
                {
                    "ggml_type_id": t.ggml_type_id,
                    "bits_per_weight": round(GGML_TYPES[t.ggml_type_id].bits_per_weight, 4),
                    "tensor_count": 0,
                    "nbytes": 0,
                    "n_elements": 0,
                },
            )
            q_entry["tensor_count"] += 1
            q_entry["nbytes"] += t.nbytes
            q_entry["n_elements"] += t.n_elements

            if t.tensor_class == "engram_lookup_tables":
                engram_tables.append(
                    {
                        "name": t.name,
                        "shard": t.shard_name,
                        "dims": list(t.dims),
                        "row_bytes": t.dims[0],
                        "num_rows": t.dims[1] if len(t.dims) > 1 else 1,
                        "ggml_type": t.ggml_type_name,
                        "ggml_type_id": t.ggml_type_id,
                        **bytes_summary(t.nbytes),
                    }
                )
            if ".exp_probs_b_vl." in t.name:
                unused_vl_bias_bytes += t.nbytes
                unused_vl_bias_count += 1

    # Materialize PII-safe dictionaries (never emit raw ints >= 10^11).
    class_out: dict[str, Any] = {}
    for cname, rec in sorted(by_class.items(), key=lambda kv: (-kv[1]["nbytes"], kv[0])):
        q_sub = {
            qname: {
                "tensor_count": qrec["tensor_count"],
                **bytes_summary(qrec["nbytes"]),
            }
            for qname, qrec in sorted(rec["by_quant"].items(), key=lambda kv: -kv[1]["nbytes"])
        }
        class_out[cname] = {
            "tensor_count": rec["tensor_count"],
            "exact_elements": format_exact_bytes(rec["n_elements"]),
            "share_of_total_file_pct": round(100.0 * rec["nbytes"] / max(1, total_file_bytes), 4),
            **bytes_summary(rec["nbytes"]),
            "by_quant": q_sub,
        }

    quant_out: dict[str, Any] = {}
    for qname, rec in sorted(by_quant.items(), key=lambda kv: -kv[1]["nbytes"]):
        quant_out[qname] = {
            "ggml_type_id": rec["ggml_type_id"],
            "bits_per_weight": rec["bits_per_weight"],
            "tensor_count": rec["tensor_count"],
            "exact_elements": format_exact_bytes(rec["n_elements"]),
            "share_of_total_file_pct": round(100.0 * rec["nbytes"] / max(1, total_file_bytes), 4),
            **bytes_summary(rec["nbytes"]),
        }

    engram_table_bytes = by_class.get("engram_lookup_tables", {}).get("nbytes", 0)
    routed_expert_bytes = by_class.get("routed_moe_experts", {}).get("nbytes", 0)
    non_engram_tensor_bytes = total_tensor_bytes - engram_table_bytes
    non_engram_file_bytes = sum(
        s.file_size_bytes
        for s in shards
        if not all(t.tensor_class == "engram_lookup_tables" for t in s.tensors)
    )
    engram_shard_file_bytes = total_file_bytes - non_engram_file_bytes

    shard_rows = []
    for s in shards:
        classes_in_shard = sorted({t.tensor_class for t in s.tensors})
        shard_rows.append(
            {
                "filename": s.filename,
                "gguf_version": s.version,
                "alignment": s.alignment,
                "n_tensors": s.n_tensors,
                "n_kv": s.n_kv,
                "header_end_bytes": s.header_end_bytes,
                "data_offset_bytes": s.data_offset_bytes,
                "byte_accounting_exact": s.byte_accounting_exact,
                "pure_engram_shard": classes_in_shard == ["engram_lookup_tables"],
                "tensor_classes": classes_in_shard,
                "file_size": bytes_summary(s.file_size_bytes),
                "tensor_data": bytes_summary(s.tensor_data_sum_bytes),
                "padding_and_header": bytes_summary(s.padding_and_header_bytes),
            }
        )

    s0_meta = shards[0].metadata
    selected_meta = {
        k: s0_meta[k]
        for k in (
            "general.architecture",
            "general.name",
            "general.alignment",
            "general.source.url",
            "general.source.revision",
            "split.count",
            "split.tensors.count",
            "deepseek41.quantization",
            "deepseek41.calibration",
            "deepseek41.num_hidden_layers",
            "deepseek41.hidden_size",
            "deepseek41.moe_intermediate_size",
            "deepseek41.n_routed_experts",
            "deepseek41.n_shared_experts",
            "deepseek41.num_experts_per_tok",
            "deepseek41.num_attention_heads",
            "deepseek41.num_key_value_heads",
            "deepseek41.head_dim",
            "deepseek41.sliding_window",
            "deepseek41.index_head_dim",
            "deepseek41.index_n_heads",
            "deepseek41.index_topk",
            "deepseek41.kv_source_layer_ids",
            "deepseek41.index_source_layer_ids",
            "deepseek41.compress_ratios",
            "deepseek41.max_position_embeddings",
            "deepseek41.vocab_size",
            "deepseek41.hc_mult",
            "deepseek41.engram.encoding",
            "deepseek41.engram.layer_ids",
            "deepseek41.engram.rows",
            "deepseek41.engram.compressed_vocab_size",
            "deepseek41.engram.pad_id",
            "deepseek41-dspark.block_count",
            "deepseek41-dspark.dspark.block_size",
            "deepseek41-dspark.dspark.n_routed_experts",
            "deepseek41-dspark.dspark.num_experts_per_tok",
            "deepseek41-dspark.dspark.target_layer_ids",
            "dflash.block_count",
            "dflash.expert_count",
            "dflash.expert_used_count",
        )
        if k in s0_meta
    }

    return {
        "artifact_id": artifact_id,
        "shard_count": len(shards),
        "total_tensors": total_tensors,
        "unclassified_tensors": by_class.get("unclassified", {}).get("tensor_count", 0),
        "mtp_tensors_in_artifact": by_class.get("mtp_layers", {}).get("tensor_count", 0),
        "unused_vl_router_bias": {
            "tensor_count": unused_vl_bias_count,
            **bytes_summary(unused_vl_bias_bytes),
        },
        "all_shards_byte_accounting_exact": all(s.byte_accounting_exact for s in shards),
        "total_elements": format_exact_bytes(total_elements),
        "totals": {
            "on_disk_total": bytes_summary(total_file_bytes),
            "tensor_payload_total": bytes_summary(total_tensor_bytes),
            "header_and_alignment_padding": bytes_summary(total_padding_bytes),
            "engram_lookup_tables": bytes_summary(engram_table_bytes),
            "engram_dedicated_shards_on_disk": bytes_summary(engram_shard_file_bytes),
            "non_engram_tensors": bytes_summary(non_engram_tensor_bytes),
            "non_engram_shards_on_disk": bytes_summary(non_engram_file_bytes),
            "routed_moe_experts": bytes_summary(routed_expert_bytes),
            "dense_and_non_expert_resident_tensors": bytes_summary(
                non_engram_tensor_bytes - routed_expert_bytes
            ),
        },
        "metadata": selected_meta,
        "engram_lookup_tables": engram_tables,
        "by_tensor_class": class_out,
        "by_quant_type": quant_out,
        "shards": shard_rows,
        "_exact_int_totals": {
            "on_disk_total": total_file_bytes,
            "tensor_payload_total": total_tensor_bytes,
            "engram_lookup_tables": engram_table_bytes,
            "engram_dedicated_shards_on_disk": engram_shard_file_bytes,
            "non_engram_tensors": non_engram_tensor_bytes,
            "non_engram_shards_on_disk": non_engram_file_bytes,
            "routed_moe_experts": routed_expert_bytes,
            "dense_and_non_expert_resident_tensors": non_engram_tensor_bytes - routed_expert_bytes,
        },
    }


# ---------------------------------------------------------------------------
# Exact DS41-1017 KV Cache Sizing Model (llama-kv-cache-dsv4.cpp + iswa.cpp)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DS41KVGeometry:
    """Verified DS41 KV cache geometry from `llama-kv-cache-dsv4.cpp` & GGUF metadata."""

    n_layers: int = 40
    sliding_window: int = 128
    head_dim: int = 512
    n_kv_heads: int = 1  # K-only shared MLA latent (`dsv4_make_k_only`)
    indexer_head_dim: int = 128
    csa_kv_source_layers: int = 3  # layers [2, 8, 14] at ratio=2
    hca_kv_source_layers: int = 1  # layer [20] at ratio=1
    csa_ratio: int = 2
    hca_ratio: int = 1
    dspark_layers: int = 3
    cell_pad: int = 256


def _kv_row_bytes(dim: int, kv_dtype: str) -> int:
    if kv_dtype == "f16":
        return dim * 2
    if kv_dtype == "q8_0":
        if dim % 32 != 0:
            raise ValueError(f"dim={dim} not divisible by 32 for q8_0")
        return (dim // 32) * 34
    raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected 'f16' or 'q8_0'")


def compute_ds41_kv_cache_entry(
    *,
    n_ctx_per_slot: int,
    n_parallel: int,
    kv_dtype: str,
    n_ubatch: int = 512,
    n_rs_seq: int = 4,
    include_dspark_kv: bool = True,
    geometry: DS41KVGeometry = DS41KVGeometry(),
) -> dict[str, Any]:
    """Compute exact DS41-1017 KV cache bytes matching `llama-kv-cache-dsv4.cpp`.

    Notes:
      - `llama_kv_cache_dsv4` allocates per-sequence streams (`unified_raw=false`,
        `unified_compressed=false`) of length `n_ctx_per_slot`, so total served
        token capacity across `n_parallel` slots is `n_ctx_per_slot * n_parallel`.
      - All 40 layers are SWA (`sliding_window=128`), so `kv_raw` uses compact
        SWA rings of `pad256(min(c, 128 + n_ubatch))` cells (`768` at `ub=512`),
        NOT full `n_ctx` cells. `kv_raw_if_swa_full` is reported separately as a
        guardrail against accidentally passing `--swa-full`.
      - `dsv4_make_k_only` sets MLA K-only storage (shared K=V 512-dim latent,
        `n_head_kv=1`, zero separate V buffer).
    """
    if n_ctx_per_slot <= 0 or n_parallel <= 0:
        raise ValueError(f"n_ctx_per_slot={n_ctx_per_slot} and n_parallel={n_parallel} must be > 0")

    row_k = _kv_row_bytes(geometry.head_dim, kv_dtype)
    row_lid = _kv_row_bytes(geometry.indexer_head_dim, kv_dtype)

    cells_swa = align_up(min(n_ctx_per_slot, geometry.sliding_window + n_ubatch), geometry.cell_pad)
    cells_csa = align_up(max(1, math.ceil(n_ctx_per_slot / geometry.csa_ratio)), geometry.cell_pad)
    cells_hca = align_up(max(1, math.ceil(n_ctx_per_slot / geometry.hca_ratio)), geometry.cell_pad)

    kv_raw_bytes = geometry.n_layers * n_parallel * cells_swa * row_k
    kv_raw_swa_full_bytes = geometry.n_layers * n_parallel * align_up(n_ctx_per_slot, geometry.cell_pad) * row_k
    kv_csa_bytes = geometry.csa_kv_source_layers * n_parallel * cells_csa * row_k
    kv_hca_bytes = geometry.hca_kv_source_layers * n_parallel * cells_hca * row_k
    kv_lid_bytes = geometry.csa_kv_source_layers * n_parallel * cells_csa * row_lid
    kv_lid_b_bytes = geometry.hca_kv_source_layers * n_parallel * cells_hca * row_lid

    # Fixed-size F32 compressor accumulators (`kv` + `score` tensors x n_planes).
    n_planes = n_parallel * (1 + n_rs_seq)
    csa_state_bytes = geometry.csa_kv_source_layers * 2 * geometry.head_dim * geometry.csa_ratio * n_planes * 4
    hca_state_bytes = geometry.hca_kv_source_layers * 2 * geometry.head_dim * geometry.hca_ratio * n_planes * 4
    lid_state_bytes = geometry.csa_kv_source_layers * 2 * geometry.indexer_head_dim * geometry.csa_ratio * n_planes * 4
    comp_state_bytes = csa_state_bytes + hca_state_bytes + lid_state_bytes

    dspark_kv_bytes = (
        geometry.dspark_layers * n_parallel * cells_swa * row_k if include_dspark_kv else 0
    )

    trunk_kv_total = (
        kv_raw_bytes + kv_csa_bytes + kv_hca_bytes + kv_lid_bytes + kv_lid_b_bytes + comp_state_bytes
    )
    total_with_dspark = trunk_kv_total + dspark_kv_bytes

    asymptotic_bytes_per_token = (
        (geometry.csa_kv_source_layers / geometry.csa_ratio + geometry.hca_kv_source_layers / geometry.hca_ratio)
        * (row_k + row_lid)
    )

    return {
        "n_ctx_per_slot": n_ctx_per_slot,
        "n_parallel": n_parallel,
        "total_token_capacity": n_ctx_per_slot * n_parallel,
        "kv_dtype": kv_dtype,
        "n_ubatch": n_ubatch,
        "n_rs_seq": n_rs_seq,
        "asymptotic_kib_per_token": round(asymptotic_bytes_per_token / KIB, 4),
        "components_mib": {
            "kv_raw_swa_ring": round(kv_raw_bytes / MIB, 4),
            "kv_csa_compressed_r2": round(kv_csa_bytes / MIB, 4),
            "kv_hca_compressed_r1": round(kv_hca_bytes / MIB, 4),
            "kv_lid_csa_indexer": round(kv_lid_bytes / MIB, 4),
            "kv_lid_b_hca_indexer": round(kv_lid_b_bytes / MIB, 4),
            "compressor_states_f32": round(comp_state_bytes / MIB, 4),
            "dspark_kv_swa_ring": round(dspark_kv_bytes / MIB, 4),
        },
        "trunk_kv_total": bytes_summary(trunk_kv_total),
        "total_with_dspark_kv": bytes_summary(total_with_dspark),
        "swa_full_hazard_kv_raw_only": bytes_summary(kv_raw_swa_full_bytes),
        "_total_with_dspark_bytes": total_with_dspark,
        "_trunk_kv_bytes": trunk_kv_total,
    }


def build_kv_cache_matrix(
    *,
    contexts: Sequence[int] = DEFAULT_KV_CONTEXTS,
    slots: Sequence[int] = DEFAULT_KV_SLOTS,
    dtypes: Sequence[str] = DEFAULT_KV_DTYPES,
    n_ubatch: int = 512,
    n_rs_seq: int = 4,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kv_dtype in dtypes:
        for np_val in slots:
            for ctx in contexts:
                rows.append(
                    compute_ds41_kv_cache_entry(
                        n_ctx_per_slot=ctx,
                        n_parallel=np_val,
                        kv_dtype=kv_dtype,
                        n_ubatch=n_ubatch,
                        n_rs_seq=n_rs_seq,
                        include_dspark_kv=True,
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# Retained Empirical Evidence Registry (Read-Only Audit — E21 vs E22 Fenced)
# ---------------------------------------------------------------------------


def retained_empirical_evidence() -> dict[str, Any]:
    """Structured audit of retained DS41-1017 & Engram measurements with era fences."""
    return {
        "era_fence_warning": (
            "All pre-2026-11-29 E21 CPU bandwidth, decode tok/s, and NUMA timings are "
            "INVALID for cross-era performance comparison against post-2026-11-29 E22 "
            "DDR5-5600 + DF-interleave-ON (485.9-539.3 GB/s 96T). Structural RAM/RSS "
            "facts (e.g. CPU_REPACK anonymous duplication) remain valid as build-specific "
            "memory observations."
        ),
        "post_20261129_e22_measurements": [
            {
                "id": "DS41-W-16-engram-level2-prof-20261130",
                "era": MEMORY_BW_ERA,
                "date": "2026-11-30",
                "commit": "e7d6f8f9c",
                "source_record": (
                    "handoffs/active/deepseek-v41-flash-evaluation.md (DS41-W-16 CLOSED); "
                    "artifacts ds41f_engram_prof_decode.json, ds41f_host_prof_decode.json, "
                    "ds41f_cpu_prof_decode.json"
                ),
                "regime": "48T CPU (cores 24-71), GGML_IQK_MXFP4=1, warm page cache / resident, c=32768 np=1",
                "instrument": "op_profiler=resolved, op_level=2, fault_source=getrusage_thread",
                "findings": {
                    "prefill_tokens": 8064,
                    "prefill_rows_per_layer": 193536,
                    "prefill_unique_rows_in_ubatch_per_layer": 40400,
                    "prefill_dedup_ratio": 4.7905,
                    "decode_tokens": 128,
                    "decode_rows_per_layer": 3072,
                    "decode_rows_per_token_both_layers": 48,
                    "decode_src_bytes_per_token_both_layers": 12672,
                    "decode_minflt": 0,
                    "decode_majflt": 0,
                    "prefill_minflt": 0,
                    "prefill_majflt": 0,
                    "decode_op_span_ith0_us_total_both_layers": 515,
                    "decode_op_span_ith0_us_per_token": 4.0234,
                    "decode_host_engram_hash_us_per_token": 7.469,
                    "decode_step_us_per_token": 131173.883,
                    "engram_gather_plus_hash_pct_of_decode": 0.0088,
                    "engram_op_pct_of_total_graph_wall": 0.02,
                    "simulated_row_cache_hit_rate_decode_layer0": {
                        "4096_rows_1.03MiB": 0.1559,
                        "65536_rows_16.5MiB": 0.3503,
                        "1048576_rows_264MiB": 0.4154,
                        "4194304_rows_1056MiB": 0.4167,
                    },
                    "simulated_row_cache_hit_rate_prefill_layer0": {
                        "4096_rows_1.03MiB": 0.6423,
                        "65536_rows_16.5MiB": 0.8712,
                        "1048576_rows_264MiB": 0.8889,
                        "4194304_rows_1056MiB": 0.8908,
                    },
                    "verdict": (
                        "EXONERATED under resident / warm page cache (0 faults, 0.009% of decode, "
                        "0.02% overall << 1% bar); zero custom Engram row-cache warranted. "
                        "Cold-NVMe mmap-streamed major-fault latency remains UNMEASURED."
                    ),
                },
            },
            {
                "id": "C26-step35abc-repack-elimination-20261130",
                "era": MEMORY_BW_ERA,
                "date": "2026-11-30",
                "commit": "781e88fff..e7d6f8f9c",
                "source_record": (
                    "handoffs/active/deepseek-v41-flash-evaluation.md (POST1129-DS41-RECHECK Ckpt #9); "
                    "artifact c26_step35_ds41f_smoke_48t.json"
                ),
                "regime": "48T CPU (cores 24-71), numactl --interleave=all, c=32768 np=1 f16 KV",
                "findings": {
                    "legacy_cpu_repack_rss_gib": 711.75,
                    "legacy_cpu_repack_load_s": 160.62,
                    "iqk_mxfp4_bypass_repack_rss_gib": 467.73,
                    "iqk_mxfp4_bypass_repack_load_s": 11.38,
                    "rss_savings_gib": 244.02,
                    "load_speedup_x": 14.11,
                    "d8k_tg_tok_s_improvement": "5.67 -> 7.74 (+36.5%, exact greedy SHA 8d7ad3fe)",
                },
            },
            {
                "id": "POST1129-DS41-RECHECK-mmap-vs-nommap-20261130",
                "era": MEMORY_BW_ERA,
                "date": "2026-11-30",
                "commit": "59536262b / ce91b69d2 (C26 10817)",
                "source_record": (
                    "repos/epyc-inference-research/data/c26-campaign-20261130/"
                    "c26_ds41f_post1129_recheck_59536262b_mmap.json & "
                    "c26_ds41f_post1129_recheck_59536262b.json & "
                    "c26_ds41f_purecpu_np_bench.json"
                ),
                "regime": "Pure-CPU+RAM (0 GPU), 96T --interleave=all & 48T half, c=16384 np=16 f16 KV",
                "findings": {
                    "mmap_4node_interleaved_load_s": 12.42,
                    "mmap_4node_interleaved_rss_mib_per_node": [120051.14, 120047.57, 120046.94, 120047.27],
                    "mmap_4node_interleaved_total_rss_gib": 468.9384,
                    "mmap_4node_interleaved_http_tps": {"np1": 20.98, "np4": 46.85, "np8": 48.0, "np16_steady": 84.3},
                    "mmap_4node_vol_ctx_sw_np1": 0,
                    "no_mmap_96t_load_s": 29.18,
                    "no_mmap_96t_rss_mib_per_node": [139211.74, 137178.66, 66827.21, 136976.26],
                    "no_mmap_96t_total_rss_gib": 468.9393,
                    "no_mmap_96t_http_tps": {"np1": 20.23, "np4": 46.37, "np8": 45.76, "np16_steady": 80.31},
                    "half_48t_no_mmap_load_s": 33.28,
                    "half_48t_http_tps": {"np1": 13.61, "np4": 29.48},
                    "batched_bench_96t_tps": {"np1": 20.65, "np4": 50.37, "np8": 68.12, "np16": 90.66},
                    "local_firsttouch_vs_interleave_pre35h_np1_tps": {"local": 8.18, "interleave": 16.2},
                    "ffn_moe_down_wall_bw_gbs": 514.97,
                    "canonical_numa_recipe": (
                        "preflight_membw.sh --reclaim-stale-cache + parallel warm of shards under "
                        "numactl --interleave=all -> serve with mmap (NOT --no-mmap) for exact 25%x4 balance."
                    ),
                },
            },
            {
                "id": "C26-hybrid-mi210-vram-envelopes-20261130",
                "era": MEMORY_BW_ERA,
                "date": "2026-11-30",
                "commit": "309a10f39 / a1791d95b / ce91b69d2",
                "source_record": (
                    "repos/epyc-inference-research/data/c26-campaign-20261130/"
                    "c26_step35g_lid_recheck_ds41f.json & c26_ds41f_np4_bench_v3_kvu_p0.json & "
                    "c26_ds41f_np4_bench_v6c_nc35_nozos_td4.json"
                ),
                "regime": "Hybrid 96T + MI210 (64 GiB HBM2e) -ncmoe 35..37 + DSpark n_max=4",
                "findings": {
                    "solo_ncmoe37_d64k_vram_pct": 55.0,
                    "solo_ncmoe37_d64k_vram_gib_approx": 35.2,
                    "dspark_n4_ncmoe37_d64k_vram_pct": 70.0,
                    "dspark_n4_ncmoe37_d64k_vram_gib_approx": 44.8,
                    "dspark_n4_ncmoe37_d64k_tps": 23.31,
                    "np4_dspark_n4_ncmoe36_d1k_vram_pct": 82.0,
                    "np4_dspark_n4_ncmoe36_d1k_sum_slot_tps": 49.49,
                    "np4_dspark_n3_ncmoe35_d8k_vram_pct": 92.0,
                    "np4_dspark_n3_ncmoe35_d8k_steady_tps": 44.67,
                    "single_mi210_exclusivity_note": (
                        "Hybrid DS41F uses 35-59 GiB VRAM (55-92% of 64 GiB MI210), mutually exclusive "
                        "with production Qwen3.8-27B+DFlash2 (:8083, ~50.6 GiB VRAM). Co-resident DS41F "
                        "must run pure-CPU+RAM until a 2nd MI210 is installed."
                    ),
                },
            },
        ],
        "pre_20261129_e21_historical_measurements": [
            {
                "id": "DS41-W5-and-INC-20261021-earlyoom",
                "era": LEGACY_ERA,
                "date": "2026-10-21",
                "commit": "3376147f8 (experimental/ds41-ak-20261005)",
                "source_record": (
                    "repos/epyc-inference-research/data/ds41-1017-w5-20261021/SUMMARY.md & "
                    "docs/reference/agent-config/INCIDENT_LOG.md (INC-20261021-earlyoom-session-kills)"
                ),
                "regime": "48T CPU, legacy CPU_REPACK mxfp4_8x8_q8_0, --no-mmap (E21 BW era: timings invalid for E22)",
                "findings": {
                    "rss_anon_gib_approx": 276.0,
                    "rss_file_gib_approx": 463.0,
                    "combined_peak_rss_gib_approx": 739.0,
                    "incident_cause": (
                        "Two concurrent DS41-1017 servers under CPU_REPACK (~739 GiB each) pushed "
                        "MemAvailable below earlyoom 20 GiB SIGKILL threshold; llama-server is "
                        "--ignore'd so earlyoom killed 13 agent/desktop processes."
                    ),
                    "historical_indicative_decode_tps_invalid_for_e22": 15.99,
                },
            },
            {
                "id": "DS41-sept-q4-engram-level2-20260923",
                "era": LEGACY_ERA,
                "date": "2026-09-23",
                "commit": "ebb68dc55",
                "source_record": "progress/2026-09/2026-09-23-main-dsv41.md (deleted Sept Q4 483 GiB artifact)",
                "regime": "48T CPU, --no-mmap + interleave on deleted Sept Q4 artifact (E21 era)",
                "findings": {
                    "engram_decode_majflt": 0,
                    "engram_decode_minflt": 0,
                    "numa_balance_pct_per_node": 25.0,
                    "note": "Historical confirmation on deleted Sept Q4 file; superseded by 2026-11-30 1017 MXFP4 E22 capture.",
                },
            },
        ],
        "code_audit_engram_residency_mechanics": {
            "source_file": "src/models/deepseek41.cpp:350 & src/llama-model-loader.cpp:1438-1446 & src/llama-mmap.cpp:486-515",
            "current_state": (
                "deepseek41.cpp:350 creates `layer.engram_embd` with flags=0 (NOT `TENSOR_READ_LAZY`). "
                "Consequently, llama.cpp's auto-lazy path (>4 GiB -> suppress MAP_POPULATE + POSIX_MADV_RANDOM) "
                "is currently NOT engaged for Engram tables unless patched, and pre-warming all 9 shards loads "
                "Shards 8-9 (188.83 GiB) into page cache alongside Shards 1-7."
            ),
            "enabling_policy_b_requires": (
                "Pass `TENSOR_READ_LAZY` on `layer.engram_embd` in deepseek41.cpp:350, warm ONLY Shards 1-7 "
                "(278.32 GiB), and optionally bound Shard 8-9 page-cache growth via POSIX_FADV_DONTNEED or "
                "antirez-style pread (ds4.c:2761-2796). Cold-NVMe major-fault latency MUST be measured under E22 "
                "before committing Policy B."
            ),
            "unmeasured_gaps": [
                "Cold-NVMe mmap-streamed Engram major-fault rate, RAID0 NVMe IOPS, and p50/p99 decode latency impact under E22.",
                "Long-run page-cache working-set growth curve for Shards 8-9 over multi-hour diverse reviewer workloads.",
            ],
        },
    }


# ---------------------------------------------------------------------------
# Operator Residency Decision Input Table (Policies A / B / C)
# ---------------------------------------------------------------------------


def build_residency_policy_table(
    trunk_summary: dict[str, Any],
    dspark_runnable_summary: dict[str, Any] | None,
    dspark_unsloth_summary: dict[str, Any] | None,
    kv_matrix: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Policy A, Policy B, and Policy C host-RAM headroom comparisons."""
    t_ints = trunk_summary["_exact_int_totals"]
    trunk_total_gib = t_ints["on_disk_total"] / GIB
    non_engram_gib = t_ints["non_engram_shards_on_disk"] / GIB
    engram_gib = t_ints["engram_dedicated_shards_on_disk"] / GIB
    routed_experts_gib = t_ints["routed_moe_experts"] / GIB

    dspark_runnable_gib = (
        dspark_runnable_summary["_exact_int_totals"]["on_disk_total"] / GIB
        if dspark_runnable_summary
        else 9.317
    )
    dspark_unsloth_gib = (
        dspark_unsloth_summary["_exact_int_totals"]["on_disk_total"] / GIB
        if dspark_unsloth_summary
        else 7.4291
    )

    # Reference KV points from the exact matrix.
    kv_lookup = {
        (r["kv_dtype"], r["n_parallel"], r["n_ctx_per_slot"]): r["_total_with_dspark_bytes"] / GIB
        for r in kv_matrix
    }
    kv_64k_np1_f16 = kv_lookup.get(("f16", 1, 65536), 0.227)
    kv_64k_np4_f16 = kv_lookup.get(("f16", 4, 65536), 0.908)
    kv_262k_np4_f16 = kv_lookup.get(("f16", 4, 262144), 3.251)
    kv_262k_np4_q8 = kv_lookup.get(("q8_0", 4, 262144), 1.727)

    # Conservative runtime + compute scratch + chunked CSA2 indexer cap (<=2.0 GiB per DS41-INDEXER-MEMBILL-1).
    compute_and_runtime_gib = 3.5  # ~1.5 GiB ggml compute/heap + <=2.0 GiB chunked CSA2 indexer cap
    legacy_repack_overhead_gib = routed_experts_gib  # ~268.95 GiB MXFP4 anon repack (measured 244-276 GiB)
    policy_b_engram_hot_cache_gib = 8.0  # analytical bounded working-set estimate (4M rows/layer = 2.06 GiB)

    # Production served stack footprints (grounded in orchestration/model_registry.yaml + on-disk GGUFs).
    fleet_components = {
        "frontdoor_a3b_1inst_cpu": {
            "role": "frontdoor + worker_* (:8070)",
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            "device": "CPU",
            "weights_on_disk_gib": 35.205,
            "host_ram_compact_gib": 42.0,
            "host_ram_expanded_gib": 74.0,  # incl. up to 32 GiB prompt cache
            "note": "Single instance; dual NUMA instances (:8080/:8180) double weights to ~70.4 GiB.",
        },
        "frontdoor_a3b_2nd_numa_inst_cpu": {
            "role": "frontdoor 2nd NUMA instance (:8180, optional)",
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            "device": "CPU",
            "weights_on_disk_gib": 35.205,
            "host_ram_compact_gib": 0.0,
            "host_ram_expanded_gib": 42.0,
            "note": "Only counted in expanded dual-instance fleet envelope.",
        },
        "architect_general_q38fn_cpu": {
            "role": "architect_general (:8074)",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS (3 shards) + DFlash2-Q8_0",
            "device": "CPU (when MI210 hosts 27B)",
            "weights_on_disk_gib": 87.857,  # 87.25 + 0.607 DFlash2
            "host_ram_compact_gib": 98.0,   # weights + 262k f16 KV (~8.25 GiB) + runtime
            "host_ram_expanded_gib": 128.0, # incl. up to 32 GiB cache_ram
        },
        "architect_critic_27b_gpu": {
            "role": "architect_critic / coder_escalation / ingest_long_context (:8083)",
            "model": "Qwen3.8-27B-Q8_0.gguf + Qwen3.8-27B-DFlash2-Q8_0.gguf",
            "device": "ROCm0 (MI210 64 GiB HBM2e)",
            "weights_on_disk_gib": 28.967,
            "vram_gib_est": 50.6,           # 38.03 non-KV + ~12.6 GiB 393k q8_0 unified KV
            "host_ram_compact_gib": 4.0,    # process overhead + modest prompt cache
            "host_ram_expanded_gib": 32.0,  # active portion of 64 GiB cache_ram cap
            "note": "Occupies 50.6/64 GiB MI210 HBM2e -> blocks hybrid DS41F until 2nd MI210.",
        },
        "auxiliary_and_warm_services": {
            "role": "worker_vision (:8086 warm mmap 18.3 GiB) + whisper + qwentts + bge + C26 CPU deciders + API",
            "device": "CPU",
            "host_ram_compact_gib": 10.0,   # hot aux only (speech + embedders + orchestrator API)
            "host_ram_expanded_gib": 34.0,  # adds warm worker_vision (18.3) + elephant-1 (8.9) + KnowLine-4B (4.3)
        },
    }
    fleet_compact_gib = sum(v["host_ram_compact_gib"] for v in fleet_components.values())
    fleet_expanded_gib = sum(v["host_ram_expanded_gib"] for v in fleet_components.values())

    def _eval_scenario(
        *,
        policy_id: str,
        name: str,
        ds41_ram_gib: float,
        fleet_ram_gib: float,
        engram_ram_mode: str,
        kernel_path: str,
        dspark_included: bool,
        kv_profile: str,
        per_node_balanced_gib: float | None,
        notes: str,
    ) -> dict[str, Any]:
        total_ram = ds41_ram_gib + fleet_ram_gib
        headroom_usable = HOST_OS_VISIBLE_RAM_GIB - total_ram
        headroom_physical = HOST_PHYSICAL_RAM_GIB - total_ram
        if headroom_usable >= OS_MARGIN_HIGH_GIB:
            margin_status = "PASS_TARGET_100G"
        elif headroom_usable >= OS_MARGIN_LOW_GIB:
            margin_status = "PASS_MIN_64G_ONLY"
        elif headroom_usable >= EARLYOOM_SIGTERM_GIB:
            margin_status = "WARN_BELOW_64G_MARGIN"
        else:
            margin_status = "FAIL_EARLYOOM_RISK"
        return {
            "policy_id": policy_id,
            "name": name,
            "kernel_path": kernel_path,
            "engram_ram_mode": engram_ram_mode,
            "dspark_included": dspark_included,
            "kv_profile": kv_profile,
            "ds41_host_ram_gib": round(ds41_ram_gib, 4),
            "co_resident_fleet_ram_gib": round(fleet_ram_gib, 4),
            "total_host_ram_gib": round(total_ram, 4),
            "per_numa_node_gib_if_4node_balanced": (
                round(per_node_balanced_gib, 4) if per_node_balanced_gib is not None else None
            ),
            "headroom_vs_1133_42g_usable_gib": round(headroom_usable, 4),
            "headroom_vs_1152g_physical_gib": round(headroom_physical, 4),
            "margin_status": margin_status,
            "notes": notes,
        }

    # Policy A: Full RAM Resident (all 9 shards + KV + compute + optional DSpark)
    pa_pure_cpu_mmap = trunk_total_gib + kv_64k_np4_f16 + compute_and_runtime_gib
    pa_full_262k_dspark = (
        trunk_total_gib + dspark_runnable_gib + kv_262k_np4_f16 + compute_and_runtime_gib
    )
    pa_legacy_repack = (
        trunk_total_gib + legacy_repack_overhead_gib + dspark_runnable_gib + kv_64k_np4_f16 + compute_and_runtime_gib
    )

    # Policy B: Split Residency (Shards 1-7 resident + Shards 8-9 mmap-streamed from RAID0 NVMe)
    pb_pure_cpu_min = non_engram_gib + kv_64k_np4_f16 + compute_and_runtime_gib
    pb_with_dspark_and_hot_engram = (
        non_engram_gib
        + dspark_runnable_gib
        + kv_262k_np4_f16
        + compute_and_runtime_gib
        + policy_b_engram_hot_cache_gib
    )
    pb_legacy_repack = (
        non_engram_gib
        + legacy_repack_overhead_gib
        + dspark_runnable_gib
        + kv_64k_np4_f16
        + compute_and_runtime_gib
        + policy_b_engram_hot_cache_gib
    )

    # Dual-instance blue/green reload or A/B concurrency checks (with compact fleet).
    dual_mmap_shared_gib = trunk_total_gib + 2.0 * (dspark_runnable_gib + kv_64k_np4_f16 + compute_and_runtime_gib)
    dual_nommap_private_gib = 2.0 * pa_full_262k_dspark

    scenarios = [
        _eval_scenario(
            policy_id="A1_full_resident_mmap_purecpu_c64k_np4",
            name="Policy A (Standalone) — Full RAM Resident via 4-node interleaved mmap (C26 pure-CPU, no DSpark)",
            ds41_ram_gib=pa_pure_cpu_mmap,
            fleet_ram_gib=0.0,
            engram_ram_mode="resident_page_cache (188.83 GiB, 25%x4 NUMA balanced)",
            kernel_path="C26 GGML_IQK_MXFP4=1 (no CPU_REPACK)",
            dspark_included=False,
            kv_profile="c=64k x np=4 f16 (0.91 GiB)",
            per_node_balanced_gib=pa_pure_cpu_mmap / HOST_NUMA_NODES,
            notes=(
                "Matches C26 POST1129-DS41-RECHECK canonical recipe (measured 468.94 GiB at c=16k np=16, "
                "12.42 s load, 20.98/46.85/84.30 t/s at np=1/4/16, 0 Engram page faults)."
            ),
        ),
        _eval_scenario(
            policy_id="A2_full_resident_c262k_np4_dspark",
            name="Policy A (Standalone) — Full RAM Resident max-context (c=262k x np=4 f16 + DSpark)",
            ds41_ram_gib=pa_full_262k_dspark,
            fleet_ram_gib=0.0,
            engram_ram_mode="resident (188.83 GiB; mmap interleaved recommended over --no-mmap)",
            kernel_path="C26 GGML_IQK_MXFP4=1 (no CPU_REPACK)",
            dspark_included=True,
            kv_profile=f"c=262k x np=4 f16 ({kv_262k_np4_f16:.2f} GiB; q8_0 saves {kv_262k_np4_f16 - kv_262k_np4_q8:.2f} GiB)",
            per_node_balanced_gib=pa_full_262k_dspark / HOST_NUMA_NODES,
            notes=(
                f"Includes runnable {dspark_runnable_gib:.2f} GiB DSpark "
                f"(weight-shared unsloth {dspark_unsloth_gib:.2f} GiB saves "
                f"{dspark_runnable_gib - dspark_unsloth_gib:.2f} GiB of duplicate token_embd+output). "
                "Pure-CPU DSpark verify is futile at np=1 (5x distinct experts); DSpark requires MI210 hybrid."
            ),
        ),
        _eval_scenario(
            policy_id="A3_legacy_cpu_repack_hazard",
            name="Policy A (Legacy Hazard) — Pre-#35a CPU_REPACK mxfp4_8x8_q8_0 (+269 GiB anon copy)",
            ds41_ram_gib=pa_legacy_repack,
            fleet_ram_gib=0.0,
            engram_ram_mode="resident (188.83 GiB + 268.95 GiB anon expert repack duplication)",
            kernel_path="Legacy GGML_IQK_MXFP4=0 (CPU_REPACK)",
            dspark_included=True,
            kv_profile="c=64k x np=4 f16",
            per_node_balanced_gib=pa_legacy_repack / HOST_NUMA_NODES,
            notes=(
                "Explains historical 711.8-739 GiB RSS (INC-20261021-earlyoom-session-kills). "
                "OBSOLETE on C26 GGML_IQK_MXFP4=1 (-244 to -269 GiB RSS savings)."
            ),
        ),
        _eval_scenario(
            policy_id="B1_split_engram_stream_min",
            name="Policy B (Standalone) — Split Residency (Shards 1-7 resident, Shards 8-9 lazy NVMe mmap, cold floor)",
            ds41_ram_gib=pb_pure_cpu_min,
            fleet_ram_gib=0.0,
            engram_ram_mode="mmap_streamed_nvme (0 GiB pinned; 188.83 GiB evicted from RAM floor)",
            kernel_path="C26 GGML_IQK_MXFP4=1 + TENSOR_READ_LAZY on engram_embd",
            dspark_included=False,
            kv_profile="c=64k x np=4 f16",
            per_node_balanced_gib=pb_pure_cpu_min / HOST_NUMA_NODES,
            notes=(
                "Saves 188.83 GiB RAM floor. Requires patching deepseek41.cpp:350 to set TENSOR_READ_LAZY "
                "and warming only Shards 1-7. Cold NVMe major-fault decode penalty is UNMEASURED (~0.2-4.8 ms/tok est)."
            ),
        ),
        _eval_scenario(
            policy_id="B2_split_engram_stream_bounded_working_set",
            name="Policy B (Standalone) — Split Residency + 8 GiB hot Engram page-cache working set + c=262k np=4 + DSpark",
            ds41_ram_gib=pb_with_dspark_and_hot_engram,
            fleet_ram_gib=0.0,
            engram_ram_mode="mmap_streamed_nvme (~8.0 GiB bounded hot page cache; 180.83 GiB saved)",
            kernel_path="C26 GGML_IQK_MXFP4=1 + TENSOR_READ_LAZY + page-cache bound",
            dspark_included=True,
            kv_profile="c=262k x np=4 f16",
            per_node_balanced_gib=pb_with_dspark_and_hot_engram / HOST_NUMA_NODES,
            notes=(
                "At 4M rows/layer (~2.06 GiB total), empirical decode hit rate is 41.7% and prefill is 89.1%; "
                "8 GiB working set holds ~15.5M rows/layer while saving ~181 GiB vs Policy A."
            ),
        ),
        _eval_scenario(
            policy_id="B3_split_legacy_repack",
            name="Policy B (Legacy Hazard) — Split Residency under pre-#35a CPU_REPACK",
            ds41_ram_gib=pb_legacy_repack,
            fleet_ram_gib=0.0,
            engram_ram_mode="mmap_streamed_nvme (~8.0 GiB hot) + 268.95 GiB anon repack",
            kernel_path="Legacy GGML_IQK_MXFP4=0 (CPU_REPACK)",
            dspark_included=True,
            kv_profile="c=64k x np=4 f16",
            per_node_balanced_gib=pb_legacy_repack / HOST_NUMA_NODES,
            notes="Even with Engram streamed, legacy repack exceeds C26 Policy A by ~85 GiB.",
        ),
        _eval_scenario(
            policy_id="C1_coresident_policyA_compact_fleet",
            name="Policy C1 — Co-Resident Fleet (Compact: Q38FN + 1x A3B + 27B-GPU + aux) + Policy A DS41F (c=262k np=4)",
            ds41_ram_gib=pa_full_262k_dspark,
            fleet_ram_gib=fleet_compact_gib,
            engram_ram_mode="resident_page_cache (188.83 GiB)",
            kernel_path="C26 GGML_IQK_MXFP4=1 pure-CPU DS41F (27B owns sole MI210)",
            dspark_included=True,
            kv_profile="c=262k x np=4 f16",
            per_node_balanced_gib=(pa_full_262k_dspark + fleet_compact_gib) / HOST_NUMA_NODES,
            notes=(
                "Comfortable ~496 GiB headroom above usable RAM. Even full-resident Policy A fits cleanly "
                "beside Q38FN+A3B+27B on 1,133.42 GiB usable RAM once CPU_REPACK is bypassed."
            ),
        ),
        _eval_scenario(
            policy_id="C2_coresident_policyA_expanded_fleet",
            name="Policy C2 — Co-Resident Fleet (Expanded: Q38FN + 2x A3B + 27B-GPU + VL + deciders + caches) + Policy A DS41F",
            ds41_ram_gib=pa_full_262k_dspark,
            fleet_ram_gib=fleet_expanded_gib,
            engram_ram_mode="resident_page_cache (188.83 GiB)",
            kernel_path="C26 GGML_IQK_MXFP4=1 pure-CPU DS41F",
            dspark_included=True,
            kv_profile="c=262k x np=4 f16",
            per_node_balanced_gib=(pa_full_262k_dspark + fleet_expanded_gib) / HOST_NUMA_NODES,
            notes=(
                "Still retains ~340 GiB headroom (>3x the 100 GiB conservative OS/page-cache margin), "
                "proving full-resident Engram is RAM-viable even under maximum co-resident fleet load."
            ),
        ),
        _eval_scenario(
            policy_id="C3_coresident_policyB_expanded_fleet",
            name="Policy C3 — Co-Resident Fleet (Expanded) + Policy B DS41F (Split Residency, 8 GiB hot Engram)",
            ds41_ram_gib=pb_with_dspark_and_hot_engram,
            fleet_ram_gib=fleet_expanded_gib,
            engram_ram_mode="mmap_streamed_nvme (~8.0 GiB hot page cache)",
            kernel_path="C26 GGML_IQK_MXFP4=1 + TENSOR_READ_LAZY",
            dspark_included=True,
            kv_profile="c=262k x np=4 f16",
            per_node_balanced_gib=(pb_with_dspark_and_hot_engram + fleet_expanded_gib) / HOST_NUMA_NODES,
            notes=(
                "Maximizes OS/page-cache headroom (~521 GiB free) if host concurrently runs large "
                "eval/build jobs, second model staging, or future 2nd-GPU model expansion."
            ),
        ),
        _eval_scenario(
            policy_id="C4_coresident_legacy_repack_expanded_fleet",
            name="Policy C4 (Legacy Hazard) — Co-Resident Expanded Fleet + Pre-#35a CPU_REPACK DS41F",
            ds41_ram_gib=pa_legacy_repack,
            fleet_ram_gib=fleet_expanded_gib,
            engram_ram_mode="resident + 268.95 GiB anon repack",
            kernel_path="Legacy GGML_IQK_MXFP4=0 (CPU_REPACK)",
            dspark_included=True,
            kv_profile="c=64k x np=4 f16",
            per_node_balanced_gib=None,
            notes=(
                "Only ~74 GiB headroom (below 100 GiB target margin; any transient page-cache spike "
                "approaches 40 GiB earlyoom SIGTERM). Do NOT co-reside DS41F without GGML_IQK_MXFP4=1."
            ),
        ),
        _eval_scenario(
            policy_id="C5a_blue_green_dual_ds41_mmap_shared",
            name="Policy C5a — Blue/Green Dual DS41F Overlap via shared mmap + Compact Fleet",
            ds41_ram_gib=dual_mmap_shared_gib,
            fleet_ram_gib=fleet_compact_gib,
            engram_ram_mode="shared read-only mmap page cache (1x 467.15 GiB shared across 2 PIDs)",
            kernel_path="C26 GGML_IQK_MXFP4=1 mmap",
            dspark_included=True,
            kv_profile="2x (c=64k x np=4 f16 + DSpark + compute)",
            per_node_balanced_gib=(dual_mmap_shared_gib + fleet_compact_gib) / HOST_NUMA_NODES,
            notes=(
                "Key operational advantage of mmap over --no-mmap: two overlapping DS41F servers share "
                "one 467.15 GiB page-cache copy (~485 GiB headroom), enabling zero-downtime restarts."
            ),
        ),
        _eval_scenario(
            policy_id="C5b_blue_green_dual_ds41_nommap_private",
            name="Policy C5b (OOM Hazard) — Blue/Green Dual DS41F Overlap via --no-mmap + Compact Fleet",
            ds41_ram_gib=dual_nommap_private_gib,
            fleet_ram_gib=fleet_compact_gib,
            engram_ram_mode="2x private anon copies (934.3 GiB weights duplicated)",
            kernel_path="C26 GGML_IQK_MXFP4=1 --no-mmap",
            dspark_included=True,
            kv_profile="2x (c=262k x np=4 f16 + DSpark + compute)",
            per_node_balanced_gib=None,
            notes=(
                "EXCEEDS earlyoom 20 GiB SIGKILL floor (~13 GiB headroom) — triggers INC-20261021-style "
                "earlyoom kills! Never run two --no-mmap DS41F servers concurrently on 1,133 GiB."
            ),
        ),
    ]

    return {
        "host_envelope": {
            "physical_ram_gib": HOST_PHYSICAL_RAM_GIB,
            "os_visible_ram_gib": HOST_OS_VISIBLE_RAM_GIB,
            "numa_nodes": HOST_NUMA_NODES,
            "physical_per_node_gib": HOST_DIMM_PER_NODE_GIB,
            "usable_per_node_gib": HOST_USABLE_PER_NODE_GIB,
            "mi210_hbm_total_gib": MI210_HBM_TOTAL_GIB,
            "mi210_hbm_usable_gib": MI210_HBM_USABLE_GIB,
            "os_margin_min_gib": OS_MARGIN_LOW_GIB,
            "os_margin_target_gib": OS_MARGIN_HIGH_GIB,
            "earlyoom_sigterm_gib": EARLYOOM_SIGTERM_GIB,
            "earlyoom_sigkill_gib": EARLYOOM_SIGKILL_GIB,
        },
        "sizing_assumptions": {
            "trunk_9shard_on_disk_gib": round(trunk_total_gib, 4),
            "trunk_non_engram_shards_1_to_7_gib": round(non_engram_gib, 4),
            "trunk_engram_shards_8_to_9_gib": round(engram_gib, 4),
            "trunk_mxfp4_routed_experts_gib": round(routed_experts_gib, 4),
            "dspark_runnable_standalone_gib": round(dspark_runnable_gib, 4),
            "dspark_unsloth_shared_embd_gib": round(dspark_unsloth_gib, 4),
            "compute_and_runtime_scratch_gib": compute_and_runtime_gib,
            "chunked_csa2_indexer_cap_gib": 2.0,
            "policy_b_bounded_hot_engram_working_set_gib": policy_b_engram_hot_cache_gib,
            "kv_reference_gib": {
                "c64k_np1_f16": round(kv_64k_np1_f16, 4),
                "c64k_np4_f16": round(kv_64k_np4_f16, 4),
                "c262k_np4_f16": round(kv_262k_np4_f16, 4),
                "c262k_np4_q8_0": round(kv_262k_np4_q8, 4),
            },
            "fleet_compact_host_ram_gib": round(fleet_compact_gib, 4),
            "fleet_expanded_host_ram_gib": round(fleet_expanded_gib, 4),
            "engram_cold_nvme_streaming_analytical_bound": {
                "rows_per_decode_token": 48,
                "payload_bytes_per_decode_token": 12672,
                "max_4k_os_pages_per_decode_token": 48,
                "max_page_read_kib_per_decode_token": 192.0,
                "serialized_48_faults_ms_est": [2.4, 4.8],
                "parallel_16t_48_faults_ms_est": [0.2, 0.6],
                "e22_np1_decode_step_ms_ref": 47.7,
                "status": "ANALYTICAL_ONLY_UNMEASURED_ON_COLD_NVME",
            },
        },
        "co_resident_fleet_components": fleet_components,
        "operator_decision_note": (
            "Residency policy is an operator decision (§A00). This table provides exact sizing "
            "inputs only. Key finding: C26 GGML_IQK_MXFP4=1 eliminates ~269 GiB CPU_REPACK "
            "duplication, making Policy A (full RAM resident via 4-node interleaved mmap, "
            "~472-483 GiB) comfortably fit alongside the expanded production fleet (~340 GiB "
            "headroom) AND support zero-downtime blue/green mmap overlap (~485 GiB headroom) "
            "with 0 Engram page faults. Policy B saves ~181-189 GiB if extra host RAM is needed "
            "for concurrent non-fleet workloads, but requires a 1-line TENSOR_READ_LAZY patch "
            "in deepseek41.cpp:350 plus a cold-NVMe latency check."
        ),
        "scenarios": scenarios,
    }


# ---------------------------------------------------------------------------
# Receipt Hygiene Validation & CLI Entry Point
# ---------------------------------------------------------------------------


def _strip_internal_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_internal_keys(v)
            for k, v in obj.items()
            if not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(obj, list):
        return [_strip_internal_keys(x) for x in obj]
    return obj


def _find_large_raw_ints(obj: Any, path: str = "$") -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    if isinstance(obj, bool):
        return hits
    if isinstance(obj, int):
        if abs(obj) >= _RAW_INT_THRESHOLD:
            hits.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_find_large_raw_ints(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_large_raw_ints(v, f"{path}[{i}]"))
    return hits


def validate_receipt_hygiene(payload: dict[str, Any]) -> None:
    """Fail-closed check ensuring zero `/tmp/` substrings, zero ints >= 10^11, zero 12-19 digit runs."""
    large_ints = _find_large_raw_ints(payload)
    if large_ints:
        raise ValueError(f"Receipt contains raw integers >= 10^11: {large_ints[:5]}")
    serialized = json.dumps(payload, indent=2, sort_keys=False)
    if "/tmp/" in serialized:
        raise ValueError("Receipt contains forbidden '/tmp/' substring")
    m = _LONG_DIGIT_RUN_RE.search(serialized)
    if m:
        raise ValueError(f"Receipt contains 12-19 digit PII-triggering run: {m.group(0)!r}")


def build_full_residency_report(
    *,
    trunk_shards: Sequence[str | Path],
    dspark_unsloth: str | Path | None = None,
    dspark_runnable: str | Path | None = None,
) -> dict[str, Any]:
    """Run full header-only analysis and assemble the durable GC-4b sizing report."""
    t0 = time.perf_counter()
    trunk_summary = summarize_gguf_artifact(
        trunk_shards, artifact_id="DeepSeek-V4.1-Flash-1017-MXFP4-experts", is_dspark=False
    )

    unsloth_summary = (
        summarize_gguf_artifact(
            [dspark_unsloth], artifact_id="dspark-DeepSeek-V4.1-Flash-1017-Q8_0", is_dspark=True
        )
        if dspark_unsloth and Path(dspark_unsloth).exists()
        else None
    )
    runnable_summary = (
        summarize_gguf_artifact(
            [dspark_runnable], artifact_id="DeepSeek-V4.1-Flash-1017-DSpark", is_dspark=True
        )
        if dspark_runnable and Path(dspark_runnable).exists()
        else None
    )
    parse_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    kv_matrix = build_kv_cache_matrix()
    policy_table = build_residency_policy_table(
        trunk_summary, runnable_summary, unsloth_summary, kv_matrix
    )

    report = _strip_internal_keys(
        {
            "schema": SCHEMA_VERSION,
            "task_id": "GC-4b",
            "handoff_row": "REV-02",
            "handoff_path": "handoffs/active/reviewer-control-plane.md",
            "era": MEMORY_BW_ERA,
            "subject_artifact": "DeepSeek-V4.1-Flash-1017-MXFP4-experts (9-shard GGUF)",
            "superseded_artifacts_void": [
                "GLM-5.3-Flash UD-Q4_K_XL (deleted 2026-09-22; footprint VOID)",
                "DeepSeek-V4.1-Flash-Q4.gguf Sept 483 GiB (deleted 2026-10-21; re-scoped 2026-11-03)",
            ],
            "inspection_mode": "offline_gguf_v3_header_only_zero_inference",
            "header_parse_elapsed_ms": parse_elapsed_ms,
            "gguf_header_exact_facts": {
                "trunk": trunk_summary,
                "dspark_drafters": {
                    "unsloth_source_shared_embd": unsloth_summary,
                    "port_converted_runnable_standalone": runnable_summary,
                },
            },
            "kv_cache_sizing_matrix": {
                "formula_source": "llama.cpp src/llama-kv-cache-dsv4.cpp + src/llama-kv-cache-iswa.cpp",
                "semantics": (
                    "n_ctx_per_slot is per-sequence stream length (DSV4 allocates per-seq streams "
                    "unified_raw=false, unified_compressed=false); total_token_capacity = n_ctx_per_slot * n_parallel. "
                    "All 40 layers are compact SWA rings (window=128 + ubatch=512 -> 768 cells padded); "
                    "long context resides only on 4 K-only MLA KV-source layers: CSA [2,8,14] ratio=2 "
                    "and HCA [20] ratio=1, plus 128-dim Lightning Indexer K caches on those same 4 layers."
                ),
                "rows": kv_matrix,
            },
            "retained_empirical_evidence": retained_empirical_evidence(),
            "operator_residency_decision_input": policy_table,
        }
    )
    validate_receipt_hygiene(report)
    return report


def discover_default_trunk_shards(trunk_dir: Path = DEFAULT_TRUNK_DIR) -> list[Path]:
    shards = sorted(trunk_dir.glob(DEFAULT_TRUNK_GLOB))
    if not shards:
        raise FileNotFoundError(f"No shards matching {DEFAULT_TRUNK_GLOB} in {trunk_dir}")
    return shards


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Header-only GGUF v3 residency sizing analyzer for DeepSeek-V4.1-Flash-1017-MXFP4 (GC-4b)."
    )
    parser.add_argument(
        "--trunk-dir",
        type=Path,
        default=DEFAULT_TRUNK_DIR,
        help="Directory containing the 9 DeepSeek-V4.1-Flash-1017-MXFP4 GGUF shards.",
    )
    parser.add_argument(
        "--dspark-unsloth",
        type=Path,
        default=DEFAULT_DSPARK_UNSLOTH,
        help="Path to unsloth dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf.",
    )
    parser.add_argument(
        "--dspark-runnable",
        type=Path,
        default=DEFAULT_DSPARK_RUNNABLE,
        help="Path to port-converted DeepSeek-V4.1-Flash-1017-DSpark.gguf.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write durable JSON receipt to this path and print its SHA-256.",
    )
    args = parser.parse_args(argv)

    shards = discover_default_trunk_shards(args.trunk_dir)
    report = build_full_residency_report(
        trunk_shards=shards,
        dspark_unsloth=args.dspark_unsloth,
        dspark_runnable=args.dspark_runnable,
    )
    encoded = (json.dumps(report, indent=2) + "\n").encode("utf-8")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(encoded)
        sha = hashlib.sha256(encoded).hexdigest()
        print(f"Wrote {args.output} ({len(encoded)} B, sha256={sha})")
    else:
        print(encoded.decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
