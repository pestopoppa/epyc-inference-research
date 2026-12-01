#!/usr/bin/env python3
"""Offline INF-06 census for AK-MMQ-SK2-CENSUS and AK-SHORT-ROW-CENSUS.

Zero GPU or CPU inference, zero compiles. Reads only:
- Git source objects from C21 (98ff8a4), SK2 fork (2bee3716c / 334416f90 / 2c05f9703 / 603ce0c5a),
  frozen v10 (ffc1bac82), C22 (ce6fcbbde), MMID odd-M fix (fa221af5d), and C27 unified (a57f61826).
- GGUF metadata and tensor headers (zero tensor payload reads) for fleet models.
- Existing retained rocprof / dispatch census artifacts and SK2 GPU row results.

Persists two durable JSON receipts under data/c26-campaign-20261130/:
- AK-MMQ-SK2-CENSUS.json
- AK-SHORT-ROW-CENSUS.json

Strict hygiene invariants enforced before write:
- Zero "/tmp/" substrings anywhere in serialized durable JSON.
- Zero raw integer literals with abs(val) >= 10^11 anywhere in durable JSON.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from typing import Any, Sequence

ERA = "E22-cpu-membw-ddr5-5600-20261129"
MI210_CU_COUNT = 104
MI210_WAVE_SIZE = 64
MMQ_ITER_K = 256
CDNA_MMQ_I = 128
CDNA_MMQ_NTHREADS = 512
CDNA_MMQ_OCCUPANCY = 1
MMVQ_MAX_BATCH_SIZE = 8
MMVQ_MOE_SPLIT16_MAX_BATCH = 16
LARGE_INT_LIMIT = 10**11

SK2_SCHEMA = "epyc.ak_mmq_sk2_census.v1"
SHORT_ROW_SCHEMA = "epyc.ak_short_row_census.v1"

DEFAULT_SK2_OUTPUT = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-MMQ-SK2-CENSUS.json"
)
DEFAULT_SHORT_ROW_OUTPUT = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-SHORT-ROW-CENSUS.json"
)

LLAMA_GIT_REPO = Path("/mnt/raid0/llm/llama.cpp")
C27_BUILD_GATE_JSON = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/C27-UNIFIED-BUILD-GATE.json"
)
CENSUS_20261127_DIR = Path("/workspace/research/deep-dives/mi210-matmul-census-20261127")
CENSUS_20261127_ARCHIVE_TAR = Path(
    "/mnt/raid0/llm/archive/compute-evidence/mi210-matmul-census-20261127/native.tar.gz"
)
C22_DISPATCH_ARTIFACT_DIR = Path("/workspace/artifacts/analysis/p2-p5-c22-dispatch-20261128")
DIVE_K1_MD = Path("/workspace/research/deep-dives/intake-kspec-1125/dive-K1-streamk-order.md")
DIVE_33019_MD = Path("/workspace/research/deep-dives/intake-nov26-kernels/33019.md")
SK2_BRIEF_MD = Path("/workspace/handoffs/active/briefs/AK-MMQ-SK2-CENSUS.md")
SHORT_ROW_BRIEF_MD = Path("/workspace/handoffs/active/briefs/AK-SHORT-ROW-CENSUS.md")

# Optional read-only local evidence paths (referenced in JSON ONLY by logical run ID + SHA-256).
_LOCAL_SK2_RESULT = Path("/mnt/raid0/llm/tmp/ak-mmq-sk2-gpu-20261123/out/RESULT.json")
_LOCAL_C22_NATIVE_DIR = Path(
    "/mnt/raid0/llm/tmp/codex-ni-ak-pm16-20261030/p2-p5-c22-dispatch-20261128/out/native"
)
_LOCAL_C14_TRACE_DIR = Path("/mnt/raid0/llm/tmp/ak-gap-1-trace-gpu-20261119/out/trace")

GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}

# Bytes per ggml block (from ggml/src/ggml-common.h)
GGML_BLOCK_BYTES: dict[str, tuple[int, int]] = {
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q3_K": (256, 110),
    "Q2_K": (256, 84),
    "MXFP4": (32, 17),
    "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136),
    "IQ3_S": (256, 110),
    "IQ3_XXS": (256, 98),
    "IQ2_S": (256, 82),
    "IQ2_XS": (256, 74),
    "IQ2_XXS": (256, 66),
    "IQ1_S": (256, 50),
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
}


@dataclass(frozen=True)
class QuantMMVQTraits:
    """Exact MMVQ traits derived from ggml-common.h, vecdotq.cuh, and mmvq.cu."""

    quant_type: str
    qk: int
    qr: int
    vdr_c21: int
    vdr_c27_n1: int
    nwarps_cdna2_n1: int
    iq_slow_other: bool
    cdna2_nonfused_iq_exempt_c27: bool
    c27_lowquant_wpr: bool
    cdna2_mmvq_dense_max: int
    cdna2_mmid_base_max_c21: int
    cdna2_mmid_base_max_c27: int

    @property
    def qi(self) -> int:
        return self.qk // (4 * self.qr)


QUANT_MMVQ_TRAITS: dict[str, QuantMMVQTraits] = {
    "Q8_0": QuantMMVQTraits("Q8_0", 32, 1, 2, 2, 4, False, False, False, 4, 8, 8),
    "Q4_K": QuantMMVQTraits("Q4_K", 256, 2, 2, 2, 2, False, False, False, 4, 8, 8),
    "Q5_K": QuantMMVQTraits("Q5_K", 256, 2, 2, 2, 2, False, False, False, 3, 8, 8),
    "Q6_K": QuantMMVQTraits("Q6_K", 256, 2, 1, 1, 2, False, False, False, 4, 8, 8),
    "Q3_K": QuantMMVQTraits("Q3_K", 256, 4, 1, 1, 2, False, False, False, 3, 8, 8),
    "Q2_K": QuantMMVQTraits("Q2_K", 256, 4, 1, 1, 2, False, False, False, 5, 8, 8),
    "MXFP4": QuantMMVQTraits("MXFP4", 32, 2, 2, 4, 2, False, False, True, 4, 8, 8),
    "IQ4_NL": QuantMMVQTraits("IQ4_NL", 32, 2, 2, 2, 2, False, False, True, 4, 8, 8),
    "IQ4_XS": QuantMMVQTraits("IQ4_XS", 256, 2, 4, 4, 2, True, True, True, 4, 8, 8),
    "IQ3_S": QuantMMVQTraits("IQ3_S", 256, 4, 2, 2, 2, True, True, True, 4, 4, 8),
    "IQ3_XXS": QuantMMVQTraits("IQ3_XXS", 256, 4, 2, 2, 2, True, False, False, 8, 5, 5),
    "IQ2_S": QuantMMVQTraits("IQ2_S", 256, 4, 2, 2, 2, True, False, False, 8, 5, 5),
    "IQ2_XS": QuantMMVQTraits("IQ2_XS", 256, 4, 2, 2, 2, True, False, False, 8, 5, 5),
    "IQ2_XXS": QuantMMVQTraits("IQ2_XXS", 256, 4, 2, 2, 2, True, False, False, 8, 5, 5),
    "IQ1_S": QuantMMVQTraits("IQ1_S", 256, 8, 1, 1, 2, True, False, False, 8, 8, 8),
}

FLEET_MODEL_PATHS: dict[str, list[str]] = {
    "Qwen3.8-27B-Q8_0": ["/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"],
    "Qwen3.8-27B-DFlash2-Q8_0": ["/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"],
    "Qwen3.8-27B-DFlash2-Q4_K_M": [
        "/mnt/raid0/llm/models/dflash/df2-11-20261101/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
    ],
    "Qwen3.6-35B-A3B-MTP-Q8_0": ["/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"],
    "Qwen3.8-Flash-Next-UD-IQ4_XS": sorted(
        glob.glob("/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/*.gguf")
    ),
    "Qwen3.8-Flash-Next-DFlash2-Q4_K_M": [
        "/mnt/raid0/llm/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/"
        "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf"
    ],
    "DeepSeek-V4.1-Flash-1017-MXFP4": sorted(
        glob.glob("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/*.gguf")
    ),
    "DeepSeek-V4.1-Flash-1017-DSpark-Q8_0": [
        "/mnt/raid0/llm/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/"
        "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
    ],
    "Inkling-2-Mini-GSQ-RCO-IQ3_S": [
        "/mnt/raid0/llm/models/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF/"
        "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    ],
    "dspark-Inkling-2-Mini-Q8_0": [
        "/mnt/raid0/llm/models/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF/"
        "dspark-Inkling-2-Mini-Q8_0.gguf"
    ],
    "KnowLine-35B-A3B-Q4_K_M": [
        "/mnt/raid0/llm/models/mradermacher/KnowLine-35B-A3B-Gen1-GGUF/"
        "KnowLine-35B-A3B-Gen1.Q4_K_M.gguf"
    ],
    "Qwen3-Coder-30B-A3B-Q4_K_M": [
        "/mnt/raid0/llm/models/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/"
        "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
    ],
}

MMVQ_SYMBOL_RE = re.compile(
    r"mul_mat_vec_qIL9ggml_type(\d+)ELi(\d+)ELb([01])ELb([01])E"
    r"(?:Li(\d+)ELb([01])ELb([01])ELb([01])E)?"
)


def assert_json_clean(payload: Any) -> None:
    """Enforce zero '/tmp/' substrings anywhere and zero raw ints with |n| >= 10^11."""
    raw = json.dumps(payload, sort_keys=True)
    if "/tmp/" in raw:
        raise ValueError("Forbidden '/tmp/' path substring detected in durable JSON payload")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            if abs(obj) >= LARGE_INT_LIMIT:
                raise ValueError(f"Raw integer >= 10^11 at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _walk(v, f"{path}[{idx}]")

    _walk(payload, "$")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def weight_bytes_estimate(quant_type: str, rows: int, k: int, n_experts: int = 1) -> int:
    blk_k, blk_b = GGML_BLOCK_BYTES.get(quant_type, (32, 34))
    row_bytes = math.ceil(k / blk_k) * blk_b
    return rows * row_bytes * max(n_experts, 1)


def _skip_gguf_val(f: Any, vtype: int) -> None:
    if vtype in (0, 1, 7):
        f.read(1)
    elif vtype in (2, 3):
        f.read(2)
    elif vtype in (4, 5, 6):
        f.read(4)
    elif vtype in (10, 11, 12):
        f.read(8)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(n)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _read_gguf_scalar_or_skip(f: Any, vtype: int, keep: bool) -> Any:
    if not keep:
        _skip_gguf_val(f, vtype)
        return None
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 8:
        ln = struct.unpack("<Q", f.read(8))[0]
        return f.read(ln).decode("utf-8", "replace")
    _skip_gguf_val(f, vtype)
    return None


def inspect_gguf_headers(paths: Sequence[str]) -> dict[str, Any]:
    """Read GGUF header metadata and tensor shapes without touching tensor payloads."""
    if not paths:
        return {"available": False, "shard_count": 0}
    kv_meta: dict[str, Any] = {}
    tensor_groups: dict[tuple[str, str, tuple[int, ...]], int] = Counter()
    tensor_rows_for_hash: list[str] = []
    total_size_mib = 0.0

    keep_kv_tokens = (
        "general.architecture",
        "block_count",
        "embedding_length",
        "feed_forward_length",
        "expert",
        "n_routed_experts",
        "n_shared_experts",
        "num_experts_per_tok",
    )

    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            return {"available": False, "missing_path": p_str}
        total_size_mib += p.stat().st_size / (1024.0 * 1024.0)
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Not a GGUF file: {p}")
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                kl = struct.unpack("<Q", f.read(8))[0]
                key = f.read(kl).decode("utf-8", "replace")
                vt = struct.unpack("<I", f.read(4))[0]
                keep = any(tok in key for tok in keep_kv_tokens)
                val = _read_gguf_scalar_or_skip(f, vt, keep)
                if keep and val is not None and key not in kv_meta:
                    kv_meta[key] = val
            for _ in range(n_tensors):
                nl = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nl).decode("utf-8", "replace")
                nd = struct.unpack("<I", f.read(4))[0]
                dims = tuple(int(d) for d in struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                t_id, _off = struct.unpack("<IQ", f.read(12))
                tname = GGML_TYPES.get(t_id, f"T{t_id}")
                tensor_rows_for_hash.append(f"{name}|{tname}|{dims}")
                if nd >= 2:
                    role = name
                    if role.startswith("blk."):
                        parts = role.split(".", 2)
                        if len(parts) == 3:
                            role = "blk.N." + parts[2]
                    tensor_groups[(role, tname, dims)] += 1

    tensor_table_sha256 = hashlib.sha256(
        "\n".join(sorted(tensor_rows_for_hash)).encode("utf-8")
    ).hexdigest()
    grouped = [
        {
            "role": role,
            "quant_type": tname,
            "K": int(dims[0]),
            "output_rows": int(dims[1]),
            "n_experts": int(dims[2]) if len(dims) >= 3 else 1,
            "dims": list(dims),
            "tensor_count": count,
        }
        for (role, tname, dims), count in sorted(tensor_groups.items())
    ]
    return {
        "available": True,
        "shard_count": len(paths),
        "first_shard_path": str(paths[0]),
        "total_file_gib": round(total_size_mib / 1024.0, 3),
        "tensor_table_sha256": tensor_table_sha256,
        "kv_metadata": dict(sorted(kv_meta.items())),
        "matrix_tensor_groups": grouped,
    }


def git_rev_full(repo: Path, rev: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", rev], text=True
    ).strip()


def git_blob_sha(repo: Path, rev: str, relpath: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{rev}:{relpath}"], text=True
    ).strip()


def git_find_lines(repo: Path, rev: str, relpath: str, needle: str) -> list[int]:
    content = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{rev}:{relpath}"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return [i for i, line in enumerate(content.splitlines(), 1) if needle in line]


def cdna_select_j(rows: int, ncols: int) -> tuple[int, bool, int]:
    """Mirror ggml/src/ggml-cuda/mmq.cu J selection and mmq-config-cdna.cuh table."""
    if rows <= 0 or ncols <= 0:
        raise ValueError("rows and ncols must be positive")
    fallback = (rows % CDNA_MMQ_I) != 0
    valid_js = (16, 32, 64) if fallback else (16, 32, 48, 64)
    j_best = 0
    ntx_best = 10**9
    for j in range(8, 129, 8):
        if ntx_best <= 1:
            break
        if j not in valid_js:
            continue
        ntx = (ncols + j - 1) // j
        if ntx < ntx_best:
            j_best = j
            ntx_best = ntx
    return j_best, fallback, ntx_best


def cdna2_should_use_mmq(quant_type: str, ncols: int, n_experts: int = 0) -> bool:
    """Mirror ggml_cuda_should_use_mmq for CDNA2 (gfx90a) in mmq.cu."""
    mmq_supported = {
        "Q1_0",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "MXFP4",
        "NVFP4",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ1_S",
        "IQ4_XS",
        "IQ4_NL",
    }
    if quant_type not in mmq_supported:
        return False
    if n_experts > 64 or ncols <= 128:
        return True
    if quant_type in ("Q4_0", "Q4_1", "Q5_0", "Q5_1"):
        return True
    if ncols <= 256 and quant_type in ("Q4_K", "Q5_K"):
        return True
    return False


def cdna2_route(
    quant_type: str,
    rows: int,
    k: int,
    ncols: int,
    n_experts: int = 0,
    *,
    is_mul_mat_id: bool = False,
    split16_enabled: bool = True,
    i8pc_q8mf6_enabled: bool = False,
    tree_era: str = "C27",
) -> str:
    """Classify exact CDNA2 (gfx90a) dispatch route for MUL_MAT or MUL_MAT_ID."""
    traits = QUANT_MMVQ_TRAITS.get(quant_type)
    if is_mul_mat_id:
        base_cap = (
            traits.cdna2_mmid_base_max_c27
            if (traits and tree_era == "C27")
            else (traits.cdna2_mmid_base_max_c21 if traits else MMVQ_MAX_BATCH_SIZE)
        )
        eff_cap = (
            MMVQ_MOE_SPLIT16_MAX_BATCH
            if (base_cap == MMVQ_MAX_BATCH_SIZE and split16_enabled)
            else base_cap
        )
        if ncols <= base_cap:
            return "MMVQ_MMID"
        if ncols <= eff_cap:
            return "MMVQ_MMID_SPLIT16"
        if cdna2_should_use_mmq(quant_type, ncols, n_experts):
            return "MMQ_MMID"
        return "rocBLAS_MMID"

    # Dense MUL_MAT path (ggml-cuda.cu:2150-2261)
    if quant_type == "Q8_0":
        wbytes = weight_bytes_estimate("Q8_0", rows, k, 1)
        large_weight = wbytes > 6 * 1024 * 1024
        if i8pc_q8mf6_enabled and large_weight and k % 256 == 0 and rows % 32 == 0:
            if ncols <= 16:
                return "Q8_MF6_I8PC_INPLACE"
            if tree_era == "C27" and ncols <= 32:
                return "Q8PC_M32_INPLACE"
        if 5 <= ncols <= 11 and large_weight and wbytes < (1 << 31) - 4096:
            return "Q8_WVSK"
        if 5 <= ncols <= 16 and not large_weight:
            return "Q8_SKINNY"
        if ncols <= 4:
            return "MMVQ"
        if cdna2_should_use_mmq("Q8_0", ncols, 0):
            return "MMQ"
        return "rocBLAS"

    mmvq_cap = traits.cdna2_mmvq_dense_max if traits else MMVQ_MAX_BATCH_SIZE
    if ncols <= mmvq_cap:
        return "MMVQ"
    if cdna2_should_use_mmq(quant_type, ncols, 0):
        return "MMQ"
    return "rocBLAS"


def compute_mmq_tile_cell(
    quant_type: str,
    rows: int,
    k: int,
    ncols: int,
    n_experts: int = 0,
    *,
    is_mul_mat_id: bool = False,
    expert_used: int = 0,
    nsm: int = MI210_CU_COUNT,
    split16_enabled: bool = True,
    i8pc_q8mf6_enabled: bool = False,
    tree_era: str = "C27",
    label: str = "",
) -> dict[str, Any]:
    """Exact CDNA2 MMQ tile, stream-k block utilization, SK_CAP, FORCE_TILING, and PR #32921 arithmetic."""
    j_best, fallback, ntx = cdna_select_j(rows, ncols)
    nty = (rows + CDNA_MMQ_I - 1) // CDNA_MMQ_I
    ntzw = n_experts if is_mul_mat_id else 1
    ntiles = ntx * nty * ntzw
    k_chunks = (k + MMQ_ITER_K - 1) // MMQ_ITER_K
    nwork = ntiles * k_chunks

    occ = CDNA_MMQ_OCCUPANCY
    grid_sk = min(nsm * occ, nwork)
    waves = (ntiles + nsm * occ - 1) // (nsm * occ)
    last_wave_eff_pct = (100 * ntiles) // (nsm * occ * waves)

    sk_cap_changes_grid = nwork < nsm
    sk_cap_blocks = nwork if sk_cap_changes_grid else nsm

    force_tiling_fires = (
        (last_wave_eff_pct >= 90) or (ntiles >= 2 * grid_sk) or (k_chunks <= occ * waves)
    )
    force_tiling_blocks = ntiles if force_tiling_fires else grid_sk

    route_default = cdna2_route(
        quant_type,
        rows,
        k,
        ncols,
        n_experts,
        is_mul_mat_id=is_mul_mat_id,
        split16_enabled=split16_enabled,
        i8pc_q8mf6_enabled=i8pc_q8mf6_enabled,
        tree_era=tree_era,
    )
    route_split16_off = (
        cdna2_route(
            quant_type,
            rows,
            k,
            ncols,
            n_experts,
            is_mul_mat_id=True,
            split16_enabled=False,
            tree_era=tree_era,
        )
        if is_mul_mat_id
        else route_default
    )
    reaches_mmq = route_default in ("MMQ", "MMQ_MMID")
    pr32921_geometry_precond = (ntx >= 2) and (ntiles > nsm)

    row: dict[str, Any] = {
        "label": label,
        "op": "MUL_MAT_ID" if is_mul_mat_id else "MUL_MAT",
        "quant_type": quant_type,
        "rows": rows,
        "K": k,
        "ncols": ncols,
        "n_experts": n_experts if is_mul_mat_id else 0,
        "fallback": fallback,
        "I": CDNA_MMQ_I,
        "J_best": j_best,
        "nty": nty,
        "ntx": ntx,
        "ntzw": ntzw,
        "ntiles": ntiles,
        "k_chunks": k_chunks,
        "nwork": nwork,
        "default_stream_k_blocks": nsm,
        "tiles_per_block": round(ntiles / float(nsm), 4),
        "waves_at_104": waves,
        "last_wave_eff_pct": last_wave_eff_pct,
        "sk_cap_changes_grid": sk_cap_changes_grid,
        "sk_cap_blocks": sk_cap_blocks,
        "force_tiling_fires": force_tiling_fires,
        "force_tiling_blocks": force_tiling_blocks,
        "route_default": route_default,
        "reaches_mmq_default": reaches_mmq,
        "pr32921_geometry_precondition_met": pr32921_geometry_precond,
        "pr32921_fires_on_cdna2": False,
        "pr32921_effective_if_ported_j64": bool(reaches_mmq and pr32921_geometry_precond),
    }
    if is_mul_mat_id:
        row["route_if_split16_off"] = route_split16_off
        if expert_used > 0 and n_experts > 0:
            exp_live_cols = round(ncols * expert_used / float(n_experts), 3)
            row["expected_live_cols_per_expert"] = exp_live_cols
            row["uniform_live_col_tiles_per_expert"] = max(1, math.ceil(exp_live_cols / j_best))
    return row


def evaluate_mmvq_small_k(
    quant_type: str,
    k: int,
    output_rows: int,
    *,
    has_ids: bool = False,
    has_fusion: bool = True,
    gate_only_swiglu: bool = True,
    ncols: int = 1,
    tree_era: str = "C27",
    warp_size: int = MI210_WAVE_SIZE,
) -> dict[str, Any]:
    """Exact wave64 (gfx90a) MMVQ small_k / threshold / C27 override evaluator."""
    traits = QUANT_MMVQ_TRAITS[quant_type]
    vdr = traits.vdr_c27_n1 if (tree_era == "C27" and ncols == 1) else traits.vdr_c21
    nwarps = traits.nwarps_cdna2_n1 if ncols == 1 else (2 if ncols <= 4 else 1)
    blocks_per_row_x = k // traits.qk
    blocks_per_iter_1warp = (vdr * warp_size) // traits.qi
    exact_fit_blocks = nwarps * blocks_per_iter_1warp
    exact_fit_k = exact_fit_blocks * traits.qk

    iq_blocked = False
    if ncols == 1 and traits.iq_slow_other:
        # mmvq.cu:2194-2196 (C27) vs 1934 (C21): CDNA2 exempts IQ3_S/IQ4_XS ONLY when !has_fusion
        if tree_era == "C27" and traits.cdna2_nonfused_iq_exempt_c27 and (not has_fusion):
            iq_blocked = False
        else:
            iq_blocked = True

    c27_lowquant_wpr_intercept = (
        tree_era == "C27"
        and traits.c27_lowquant_wpr
        and ncols == 1
        and k >= 1024
        and ((not has_fusion and output_rows % 2 == 0) or (has_fusion and gate_only_swiglu))
    )

    stock_natural = (
        (ncols == 1)
        and (nwarps > 1)
        and (blocks_per_row_x < exact_fit_blocks)
        and (not iq_blocked)
    )
    inclusive_natural = (
        (ncols == 1)
        and (nwarps > 1)
        and (blocks_per_row_x <= exact_fit_blocks)
        and (not iq_blocked)
    )
    forced_q8_cdna2_four_row = (
        quant_type == "Q8_0" and ncols == 1 and (not has_ids) and (output_rows % 4 == 0)
    )
    fixed_1536_q4k_cdna2 = quant_type == "Q4_K" and ncols == 1 and k == 1536

    effective_small_k_stock = (
        (not c27_lowquant_wpr_intercept)
        and (stock_natural or forced_q8_cdna2_four_row or fixed_1536_q4k_cdna2)
    )
    effective_small_k_inclusive = (
        (not c27_lowquant_wpr_intercept)
        and (inclusive_natural or forced_q8_cdna2_four_row or fixed_1536_q4k_cdna2)
    )

    return {
        "quant_type": quant_type,
        "tree_era": tree_era,
        "warp_size": warp_size,
        "qk": traits.qk,
        "qi": traits.qi,
        "vdr": vdr,
        "nwarps_base": nwarps,
        "K": k,
        "output_rows": output_rows,
        "ncols": ncols,
        "has_ids": has_ids,
        "has_fusion": has_fusion,
        "blocks_per_row_x": blocks_per_row_x,
        "blocks_per_iter_1warp": blocks_per_iter_1warp,
        "exact_fit_blocks": exact_fit_blocks,
        "exact_fit_K": exact_fit_k,
        "at_exact_fit_boundary": blocks_per_row_x == exact_fit_blocks,
        "lane_utilization_at_rpb1": round(min(1.0, blocks_per_row_x / float(exact_fit_blocks)), 4),
        "blocked_by_iq_slow_other": iq_blocked,
        "intercepted_by_c27_lowquant_wpr": c27_lowquant_wpr_intercept,
        "forced_cdna2_q8_four_row": forced_q8_cdna2_four_row,
        "fixed_1536_q4k_cdna2": fixed_1536_q4k_cdna2,
        "natural_small_k_stock_lt": stock_natural,
        "natural_small_k_inclusive_le": inclusive_natural,
        "effective_small_k_stock": effective_small_k_stock,
        "effective_small_k_inclusive": effective_small_k_inclusive,
        "newly_admitted_by_inclusive_cutoff": (
            effective_small_k_inclusive and not effective_small_k_stock
        ),
    }


def analyze_wave64_odd_tail(
    quant_type: str,
    k: int,
    output_rows: int,
    *,
    has_ids: bool = True,
    small_k: bool = True,
    n_experts: int = 256,
    n_expert_used: int = 8,
    has_oddm_clamp_fa221af5d: bool = True,
) -> dict[str, Any]:
    """Analyze wave64 (gfx90a) odd-M tail behavior for MMVQ small_k + MUL_MAT_ID."""
    traits = QUANT_MMVQ_TRAITS[quant_type]
    nwarps = traits.nwarps_cdna2_n1
    halfwave_rows = quant_type == "Q4_K" and small_k and nwarps >= 2
    if quant_type == "Q8_0" and small_k:
        rpb = 4
        rows_per_thread = 4
        result_lane = MI210_WAVE_SIZE - 1  # lane 63 (dpp_q8_0_quadrow_reduce)
    elif halfwave_rows:
        rpb = nwarps * 2  # calc_rows_per_block=nwarps, *2 for halfwave_rows -> 4
        rows_per_thread = 1
        result_lane = (MI210_WAVE_SIZE // 2) - 1 if k == 1536 else 0
    else:
        rpb = nwarps if small_k else 1
        rows_per_thread = rpb
        result_lane = 0

    nblocks_x = (output_rows + rpb - 1) // rpb
    tail_valid_rows = output_rows % rpb if (output_rows % rpb != 0) else rpb
    tail_overread_rows = (rpb - tail_valid_rows) % rpb
    row_bytes = weight_bytes_estimate(quant_type, 1, k, 1)
    overread_bytes_per_matrix = tail_overread_rows * row_bytes

    # Pre-fa221af5d passed stride_col_dst = ne0 * n_expert_used for MUL_MAT_ID; fa221af5d clamps to ne0.
    unclamped_store_races_next_slot = (
        has_ids and (tail_overread_rows > 0) and (not has_oddm_clamp_fa221af5d)
    )
    # Multi-row weight load loop (mmvq.cu:1421,1491) has no row-bound clamp except halfwave_rows Q4_K.
    unbounded_weight_overread_on_last_expert = (tail_overread_rows > 0) and (not halfwave_rows)

    return {
        "quant_type": quant_type,
        "K": k,
        "output_rows": output_rows,
        "has_ids": has_ids,
        "small_k": small_k,
        "nwarps": nwarps,
        "rows_per_cuda_block": rpb,
        "rows_per_thread": rows_per_thread,
        "halfwave_rows": halfwave_rows,
        "result_lane_wave64": result_lane,
        "grid_x_ctas": nblocks_x,
        "is_multiple_of_rpb": (output_rows % rpb) == 0,
        "tail_cta_valid_rows": tail_valid_rows,
        "tail_overread_rows": tail_overread_rows,
        "tail_overread_bytes_per_weight_tensor": overread_bytes_per_matrix,
        "tail_overread_bytes_fused_gate_plus_up": 2 * overread_bytes_per_matrix,
        "store_bound_safe_with_fa221af5d": True if has_oddm_clamp_fa221af5d else not unclamped_store_races_next_slot,
        "pre_fa221af5d_cross_slot_race_or_oob": unclamped_store_races_next_slot,
        "unbounded_last_expert_weight_overread": unbounded_weight_overread_on_last_expert,
        "n_experts": n_experts,
        "n_expert_used": n_expert_used,
    }


def inspect_c22_native_traces(native_dir: Path) -> dict[str, Any]:
    """Read later exact C22 (ce6fcbbde, 2026-11-28) rocprof traces without emitting /tmp/ paths."""
    out: dict[str, Any] = {"available": False, "windows": {}}
    if not native_dir.is_dir():
        return out
    out["available"] = True
    for sub, trace_name in (("df2", "df2_kernel_trace.csv"), ("mtp", "mtp_kernel_trace.csv")):
        sub_dir = native_dir / sub
        trace_path = sub_dir / trace_name
        req_path = sub_dir / "requests.json"
        run_path = sub_dir / "run.json"
        if not (trace_path.exists() and req_path.exists() and run_path.exists()):
            continue
        run_data = json.loads(run_path.read_text(encoding="utf-8"))
        reqs = json.loads(req_path.read_text(encoding="utf-8"))
        trace_sha = file_sha256(trace_path)
        rows = list(csv.DictReader(trace_path.open("r", encoding="utf-8", newline="")))
        env_knobs = {
            k: v
            for k, v in sorted(run_data.get("env", {}).items())
            if k.startswith(("GGML_", "LLAMA_"))
        }
        req_summaries = []
        for r in reqs:
            rq = r["request"]
            s0, s1 = int(rq["start_ns"]), int(rq["end_ns"])
            elapsed_ms = round((s1 - s0) * 1e-6, 3)
            tim = rq.get("timings", {})
            pred_n = tim.get("predicted_n")
            draft_acc = tim.get("draft_n_accepted")
            pred_ms = round(float(tim.get("predicted_ms", 0.0)), 3)
            rounds = (
                int(pred_n) - int(draft_acc or 0)
                if pred_n is not None
                else None
            )
            fused_bins: dict[tuple[Any, ...], list[int]] = defaultdict(lambda: [0, 0])
            nonfused_widths: Counter[int] = Counter()
            for x in rows:
                st, en = int(x["Start_Timestamp"]), int(x["End_Timestamp"])
                if st < s0 or en > s1:
                    continue
                m = MMVQ_SYMBOL_RE.search(x["Kernel_Name"])
                if not m:
                    continue
                qtype_id = int(m.group(1))
                ncols = int(m.group(2))
                fused = m.group(3) == "1"
                small_k = m.group(4) == "1"
                eight_warp = m.group(8) == "1"
                wg_x = int(x["Grid_Size_X"]) // int(x["Workgroup_Size_X"])
                wg_y = int(x["Grid_Size_Y"]) // int(x["Workgroup_Size_Y"])
                if fused:
                    key = (qtype_id, ncols, small_k, eight_warp, wg_x, wg_y)
                    fused_bins[key][0] += 1
                    fused_bins[key][1] += en - st
                else:
                    nonfused_widths[ncols] += 1
            bin_rows = []
            for (qtype_id, ncols, small_k, eight_warp, wg_x, wg_y), (cnt, dur_ns) in sorted(
                fused_bins.items()
            ):
                dur_ms = round(dur_ns * 1e-6, 4)
                rpb = 4 if small_k else 1
                m_rows = wg_x * rpb
                if sub == "mtp" and qtype_id == 8 and ncols == 1:
                    if wg_y == 8 and not small_k and m_rows == 512:
                        op_name, k_dim, elig = "expert_gate_up_exact_fit", 2048, cnt
                    elif wg_y == 1 and small_k and m_rows == 512:
                        op_name, k_dim, elig = "shared_gate_up_forced", 2048, cnt
                    elif wg_y == 1 and small_k and m_rows == 2048:
                        op_name, k_dim, elig = "shared_down_epilogue", 512, 0
                    else:
                        op_name, k_dim, elig = "other_fused_mmvq", None, 0
                else:
                    op_name, k_dim, elig = "fused_mmvq", None, 0
                bin_rows.append(
                    {
                        "operation": op_name,
                        "quant_type": GGML_TYPES.get(qtype_id, f"T{qtype_id}"),
                        "K": k_dim,
                        "output_rows": m_rows,
                        "fused": True,
                        "ncols": ncols,
                        "small_k_instantiation": small_k,
                        "eight_warp_q8_cdna2": eight_warp,
                        "wg_x": wg_x,
                        "wg_y": wg_y,
                        "native_calls": cnt,
                        "eligible_calls": elig,
                        "kernel_ms": dur_ms,
                        "pct_of_decode_ms": round(100.0 * dur_ms / pred_ms, 4) if pred_ms > 0 else None,
                        "pct_of_full_request_ms": round(100.0 * dur_ms / elapsed_ms, 4) if elapsed_ms > 0 else None,
                    }
                )
            req_summaries.append(
                {
                    "request_id": r["id"],
                    "elapsed_ms": elapsed_ms,
                    "predicted_n": pred_n,
                    "draft_n_accepted": draft_acc,
                    "request_rounds": rounds,
                    "predicted_decode_ms": pred_ms,
                    "nonfused_mmvq_calls_by_ncols": {str(k): v for k, v in sorted(nonfused_widths.items())},
                    "fused_mmvq_bins": bin_rows,
                }
            )
        out["windows"][sub] = {
            "logical_run_id": f"p2-p5-c22-dispatch-20261128/{sub}",
            "commit_short": "ce6fcbbde",
            "trace_sha256": trace_sha,
            "total_dispatches": len(rows),
            "env_knobs": env_knobs,
            "requests": req_summaries,
        }
    return out


def inspect_sk2_gpu_result(result_path: Path) -> dict[str, Any]:
    """Read AK-MMQ-SK2 GPU row result and reconcile each cell against exact tile arithmetic."""
    if not result_path.exists():
        return {"available": False, "logical_run_id": "ak-mmq-sk2-gpu-20261123"}
    raw = json.loads(result_path.read_text(encoding="utf-8"))
    cells_reconciled = []
    for cell_key, vals in sorted(raw.get("cells", {}).items()):
        # Format: "q4_K:17408x5120:n5" or "mmid_q8_0:512x2048:n16"
        prefix, shape_s, n_s = cell_key.split(":")
        rows_s, k_s = shape_s.split("x")
        rows, k, ncols = int(rows_s), int(k_s), int(n_s[1:])
        is_mmid = prefix.startswith("mmid_")
        qtype = prefix.replace("mmid_", "").upper()
        n_exp = 256 if is_mmid else 0
        calc = compute_mmq_tile_cell(
            qtype,
            rows,
            k,
            ncols,
            n_exp,
            is_mul_mat_id=is_mmid,
            expert_used=8 if is_mmid else 0,
            split16_enabled=True,
            tree_era="C21",
            label=cell_key,
        )
        # Note: in SK2 job.py, ARM_ENV['A'] did NOT disable GGML_CUDA_MMVQ_MOE_SPLIT16 (default ON since C18).
        arm_a_changed_launch = calc["reaches_mmq_default"] and calc["force_tiling_fires"]
        arm_b_reached_mmq = calc["reaches_mmq_default"]
        cells_reconciled.append(
            {
                "cell": cell_key,
                "quant_type": qtype,
                "op": calc["op"],
                "rows": rows,
                "K": k,
                "ncols": ncols,
                "route_under_sk2_env": calc["route_default"],
                "ntiles": calc["ntiles"],
                "nwork": calc["nwork"],
                "last_wave_eff_pct": calc["last_wave_eff_pct"],
                "force_tiling_fires_if_mmq": calc["force_tiling_fires"],
                "arm_a_actually_changed_grid": arm_a_changed_launch,
                "arm_b_actually_reached_mmq": arm_b_reached_mmq,
                "sk_cap_changes_grid": calc["sk_cap_changes_grid"],
                "us_D": vals["us_D"],
                "us_AA": vals["us_AA"],
                "us_A": vals["us_A"],
                "us_B": vals["us_B"],
                "gain_A": vals["gain_A"],
                "gain_B": vals["gain_B"],
                "aa_abs": vals["aa_abs"],
            }
        )
    return {
        "available": True,
        "logical_run_id": "ak-mmq-sk2-gpu-20261123",
        "result_sha256": file_sha256(result_path),
        "recorded_at_utc": raw.get("at"),
        "arms_verdict": raw.get("arms"),
        "correctness_passed_per_arm": {
            k: v.get("passed") for k, v in sorted(raw.get("correct", {}).items())
        },
        "forensic_findings": [
            (
                "All 18 dense small-n cells (q4_K n=5..32, q8_0 n=17..64 on 17408x5120 and 5120x17408) "
                "had force_tiling_fires=False (eff_pct 65%/38% < 90%, ntiles 136/40 < 208, k_chunks 20/68 > waves), "
                "so Arm A was launch-identical to Default D (measured +/-0.0033 is pure noise floor)."
            ),
            (
                "mmid_q8_0:512x2048:n16 routed to MMVQ_MMID_SPLIT16 (NOT MMQ_MMID) because "
                "GGML_CUDA_MMVQ_MOE_SPLIT16 is default-ON since C18 (603ce0c5a:mmvq.cu:671-672) and SK2 "
                "did not pass =0; this explains why BOTH Arm A (-0.28%) and Arm B (+0.39%) were flat at n=16 "
                "while Arm B regressed -30.5% at n=64 and -30.2% at n=512 where MMQ_MMID ran."
            ),
            (
                "Arm A DID fire FORCE_TILING on mmid_q8_0:512x2048:n64 (1024 tiles, eff 98%, neutral -0.10%) "
                "and catastrophically regressed mmid_q8_0:512x2048:n512 (8192 tiles, 929.88 -> 6184.23 us, -85.0%)."
            ),
            (
                "Arm B (I=64 / 256 threads / occ 2) regressed every small-n MMQ cell by -19.3% to -38.3% "
                "and regressed mmid n=512 by -30.2%."
            ),
            (
                "Dense n=512 guards (q4_K and q8_0 17408x5120 / 5120x17408) all routed to rocBLAS "
                "(ne11=512 > 256 for Q4_K, > 128 for Q8_0), so Arms D/A/B were flat within +/-0.22%."
            ),
        ],
        "cells": cells_reconciled,
    }


def _collect_source_citations(repo: Path) -> dict[str, Any]:
    commits_short = {
        "v10_production_frozen": "ffc1bac82",
        "c21_baseline": "98ff8a4",
        "sk2_commit_sk_cap": "2bee3716c",
        "sk2_commit_force_tiling": "334416f90",
        "sk2_commit_small_tile_b": "2c05f9703",
        "sk2_fork_tip": "603ce0c5a",
        "mmid_oddm_fix": "fa221af5d",
        "c22_dispatch_capture": "ce6fcbbde",
        "c27_unified_candidate": "a57f61826",
    }
    pinned = {name: git_rev_full(repo, rev) for name, rev in commits_short.items()}

    anchor_specs = [
        ("mmq_j_select_loop", "ggml/src/ggml-cuda/mmq.cu", "for (int J = 8; J <= 128"),
        ("mmq_should_use_mmq_fn", "ggml/src/ggml-cuda/mmq.cu", "bool ggml_cuda_should_use_mmq"),
        ("mmq_cdna2_cutover_128", "ggml/src/ggml-cuda/mmq.cu", "if (n_experts > 64 || ne11 <= 128)"),
        ("mmq_cdna2_cutover_q4k_256", "ggml/src/ggml-cuda/mmq.cu", "if (ne11 <= 256 && (type == GGML_TYPE_Q4_K"),
        ("mmq_needs_fallback", "ggml/src/ggml-cuda/mmq.cuh", "ggml_cuda_mmq_needs_fallback"),
        ("mmq_stream_k_104_blocks", "ggml/src/ggml-cuda/mmq.cuh", "block_nums_stream_k("),
        ("mmq_tile_walk_iwzj", "ggml/src/ggml-cuda/mmq.cuh", "fast_div_modulo(tmp, ntx)"),
        ("mmq_cdna_table_q8_0", "ggml/src/ggml-cuda/mmq-config-cdna.cuh", "CASE(GGML_TYPE_Q8_0,"),
        ("mmq_cdna_table_q4_k", "ggml/src/ggml-cuda/mmq-config-cdna.cuh", "CASE(GGML_TYPE_Q4_K,"),
        ("mmq_cdna_table_q6_k", "ggml/src/ggml-cuda/mmq-config-cdna.cuh", "CASE(GGML_TYPE_Q6_K,"),
        ("mmvq_mmid_cap_cdna", "ggml/src/ggml-cuda/mmvq.cu", "get_mmvq_mmid_max_batch_cdna"),
        ("mmvq_split16_default_on", "ggml/src/ggml-cuda/mmvq.cu", "ggml_cuda_mmvq_moe_split16_enabled"),
        ("mmvq_should_use_dense", "ggml/src/ggml-cuda/mmvq.cu", "ggml_cuda_should_use_mmvq"),
        ("mmvq_oddm_stride_clamp", "ggml/src/ggml-cuda/mmvq.cu", "stride_col_dst = (ids != nullptr && ncols_dst == 1)"),
        ("mmvq_small_k_predicate", "ggml/src/ggml-cuda/mmvq.cu", "blocks_per_row_x < nwarps * blocks_per_iter_1warp"),
        ("mmvq_cdna2_q8_four_row", "ggml/src/ggml-cuda/mmvq.cu", "q8_0_cdna2_four_row = true"),
        ("mmvq_c27_lowquant_wpr", "ggml/src/ggml-cuda/mmvq.cu", "mul_mat_vec_q_lowquant_wpr<type"),
        ("cuda_fuse_mmvq_guard", "ggml/src/ggml-cuda/ggml-cuda.cu", "ggml_cuda_should_fuse_mul_mat_vec_q"),
        ("cuda_mul_mat_mmvq_dispatch", "ggml/src/ggml-cuda/ggml-cuda.cu", "if (ggml_cuda_should_use_mmvq("),
        ("cuda_mul_mat_id_mmq_dispatch", "ggml/src/ggml-cuda/ggml-cuda.cu", "if (ggml_cuda_should_use_mmq(src0->type, cc, ne12"),
        ("inkling2_combined_gate_up", "src/models/inkling2.cpp", "ffn_gate_up_exps"),
    ]

    anchors: dict[str, Any] = {}
    for key, relpath, needle in anchor_specs:
        c21_lines: list[int] = []
        try:
            c21_lines = git_find_lines(repo, "98ff8a4", relpath, needle)
        except subprocess.CalledProcessError:
            c21_lines = []
        c27_lines = git_find_lines(repo, "a57f61826", relpath, needle)
        anchors[key] = {
            "file": relpath,
            "c21_98ff8a4_lines": c21_lines[:5],
            "c27_a57f61826_lines": c27_lines[:5],
            "c27_blob_sha1": git_blob_sha(repo, "a57f61826", relpath),
        }

    return {
        "commits": pinned,
        "c21_worktree_note": (
            "The historical checkout /mnt/raid0/llm/llama-worktrees/c21-20261124 is no longer mounted; "
            "C21 commit 98ff8a4 and SK2 commits 2bee3716c/334416f90/2c05f9703/603ce0c5a were verified "
            "directly from git objects in /mnt/raid0/llm/llama.cpp alongside unified C27 commit a57f61826."
        ),
        "c21_to_c27_deltas_affecting_census": [
            "mmq-config-cdna.cuh is byte-identical between C21 (98ff8a4) and C27 (a57f61826): 512 thr, occ 1, I=128, J in {16,32,48,64} (fallback {16,32,64}), K_vram=256, stream_k=true.",
            "ggml_cuda_should_use_mmq CDNA2 cutovers are identical: n_experts > 64 || ne11 <= 128; Q4_K/Q5_K to <= 256; Q8_0/Q6_K > 128 -> rocBLAS.",
            "mmq.cuh stream-k launcher grid is unchanged on AMD: always nsm = 104 blocks (no NVIDIA >= 90% tiled escape; IWZJ walk order unchanged).",
            "C27 adds C26-MMQ-SCRATCH (0a3fc22b3) and GGML_HIP_GLU_MMQ (2de5c9764) in mmq.cu/ggml-cuda.cu; neither alters J_best, I, K_vram, tile counts, or 104-block stream-k launch.",
            "C27 adds q8pc_mul_mat_m32 (6ecaf369f, mmq-q8-mf.cu:1737): when GGML_HIP_I8PC=1 + Q8_MF=6 + Q8_MF_INPLACE=1 is armed (27B served recipe), dense Q8_0 M=17..32 runs Q8PC_M32 instead of MMQ; M=36 np4 verify still enters MMQ (J=48, ntx=1).",
            "C27 raises IQ3_S CDNA MMVQ_MMID base cap 4 -> 8 (effective 16 with SPLIT16 default-ON) and adds #35g-gpu mul_mat_vec_q_lowquant_wpr (7382f7276, mmvq.cu:2223-2271) intercepting IQ3_S/IQ4_NL/IQ4_XS/MXFP4 at ncols=1, K>=1024 ahead of should_use_small_k.",
            "C27 raises MXFP4 ncols=1 HIP vdr 2 -> 4 (mmvq.cu:2163), raising MXFP4 wave64 exact-fit K from 2048 to 4096.",
        ],
        "anchors": anchors,
    }


def build_ak_mmq_sk2_census(
    repo: Path = LLAMA_GIT_REPO,
    sk2_result_path: Path = _LOCAL_SK2_RESULT,
) -> dict[str, Any]:
    """Build durable AK-MMQ-SK2-CENSUS.json covering all three shape families."""
    citations = _collect_source_citations(repo)

    gguf_keys = [
        "Qwen3.8-27B-Q8_0",
        "Qwen3.8-27B-DFlash2-Q8_0",
        "Qwen3.8-27B-DFlash2-Q4_K_M",
        "Qwen3.6-35B-A3B-MTP-Q8_0",
        "Qwen3.8-Flash-Next-UD-IQ4_XS",
        "Qwen3.8-Flash-Next-DFlash2-Q4_K_M",
        "KnowLine-35B-A3B-Q4_K_M",
        "Qwen3-Coder-30B-A3B-Q4_K_M",
    ]
    gguf_headers = {k: inspect_gguf_headers(FLEET_MODEL_PATHS[k]) for k in gguf_keys}

    # Family 1: Dense Qwen3.8-27B Q8_0 (reusing dive-K1-streamk-order.md 5 shapes + all GGUF tensors)
    dense_27b_shapes = [
        ("ffn_gate/ffn_up (dive-K1)", 17408, 5120),
        ("ffn_down (dive-K1)", 5120, 17408),
        ("attn_q (dive-K1)", 12288, 5120),
        ("attn_gate (dive-K1)", 6144, 5120),
        ("attn_k/attn_v (dive-K1)", 1024, 5120),
        ("attn_qkv (GGUF extra)", 10240, 5120),
        ("attn_output/ssm_out (GGUF extra)", 5120, 6144),
        ("ssm_alpha/ssm_beta (GGUF fallback=true!)", 48, 5120),
        ("output.weight lm_head (GGUF extra)", 248320, 5120),
    ]
    dense_27b_widths = [16, 17, 32, 36, 64, 128, 256, 512]
    family_1_rows = [
        compute_mmq_tile_cell(
            "Q8_0",
            rows,
            k,
            ncols,
            0,
            is_mul_mat_id=False,
            tree_era="C27",
            label=f"27B Q8_0 {name}",
        )
        for name, rows, k in dense_27b_shapes
        for ncols in dense_27b_widths
    ]

    # Family 2: Qwen3.6-35B-A3B-MTP-Q8_0 (GGUF-verified MUL_MAT_ID experts + shared/dense tensors)
    a3b_mmid_shapes = [
        ("ffn_gate_exps/ffn_up_exps (GGUF verified)", 512, 2048, 256, 8),
        ("ffn_down_exps (GGUF verified)", 2048, 512, 256, 8),
    ]
    a3b_mmid_widths = [8, 12, 16, 17, 32, 48, 64, 128, 256, 512]
    family_2_mmid_rows = [
        compute_mmq_tile_cell(
            "Q8_0",
            rows,
            k,
            ncols,
            n_exp,
            is_mul_mat_id=True,
            expert_used=n_used,
            split16_enabled=True,
            tree_era="C27",
            label=f"A3B Q8_0 MMID {name}",
        )
        for name, rows, k, n_exp, n_used in a3b_mmid_shapes
        for ncols in a3b_mmid_widths
    ]
    a3b_dense_shapes = [
        ("ffn_gate_shexp/ffn_up_shexp (GGUF verified)", 512, 2048),
        ("ffn_down_shexp (GGUF verified)", 2048, 512),
        ("attn_q/attn_qkv (GGUF verified)", 8192, 2048),
        ("attn_gate (GGUF verified)", 4096, 2048),
        ("attn_output/ssm_out (GGUF verified)", 2048, 4096),
        ("attn_k/attn_v (GGUF verified)", 512, 2048),
        ("ssm_alpha/ssm_beta (GGUF fallback=true!)", 32, 2048),
    ]
    a3b_dense_widths = [16, 17, 36, 64, 128, 256]
    family_2_dense_rows = [
        compute_mmq_tile_cell(
            "Q8_0",
            rows,
            k,
            ncols,
            0,
            is_mul_mat_id=False,
            tree_era="C27",
            label=f"A3B Q8_0 dense {name}",
        )
        for name, rows, k in a3b_dense_shapes
        for ncols in a3b_dense_widths
    ]

    # Family 3: Q4_K / Q6_K shape families (27B/DFlash2, Q38FN/DFlash2, A3B KnowLine Q4_K_M)
    q4k_q6k_specs = [
        # (label, qtype, rows, K, is_mmid, n_exp, n_used, widths)
        ("27B/DFlash2 Q4_K ffn_gate/up (SK2 + GGUF)", "Q4_K", 17408, 5120, False, 0, 0, [5, 8, 16, 32, 36, 64, 128, 256, 512]),
        ("27B/DFlash2 Q4_K ffn_down (SK2 + GGUF)", "Q4_K", 5120, 17408, False, 0, 0, [5, 8, 16, 32, 36, 64, 128, 256, 512]),
        ("27B/DFlash2 Q6_K ffn_down (GGUF)", "Q6_K", 5120, 17408, False, 0, 0, [5, 16, 32, 64, 128, 256]),
        ("27B/DFlash2 Q4_K attn_q (GGUF)", "Q4_K", 4096, 5120, False, 0, 0, [5, 16, 36, 64, 128, 256]),
        ("27B/DFlash2 Q6_K attn_v (GGUF)", "Q6_K", 1024, 5120, False, 0, 0, [5, 16, 64, 128, 256]),
        ("Q38FN Q6_K output.weight (GGUF)", "Q6_K", 248320, 2560, False, 0, 0, [5, 16, 64, 128, 256]),
        ("Q38FN-DFlash2 Q4_K ffn_gate/up (GGUF)", "Q4_K", 7680, 2560, False, 0, 0, [5, 16, 32, 64, 128, 256]),
        ("Q38FN-DFlash2 Q6_K ffn_down (GGUF)", "Q6_K", 2560, 7680, False, 0, 0, [5, 16, 32, 64, 128, 256]),
        ("A3B-Q4KM (KnowLine) Q4_K ffn_gate/up_exps (GGUF)", "Q4_K", 512, 2048, True, 256, 8, [8, 16, 17, 64, 128, 256, 512]),
        ("A3B-Q4KM (KnowLine) Q6_K ffn_down_exps (GGUF)", "Q6_K", 2048, 512, True, 256, 8, [8, 16, 17, 64, 128, 256, 512]),
        ("A3B-Q4KM (KnowLine) Q4_K ffn_gate/up_shexp (GGUF)", "Q4_K", 512, 2048, False, 0, 0, [5, 16, 64, 128, 256]),
        ("A3B-Q4KM (KnowLine) Q6_K ffn_down_shexp (GGUF)", "Q6_K", 2048, 512, False, 0, 0, [5, 16, 64, 128, 256]),
        ("A3B-Q4KM (KnowLine) Q4_K ssm_alpha/beta (GGUF fallback=true!)", "Q4_K", 32, 2048, False, 0, 0, [5, 16, 64, 128, 256]),
    ]
    family_3_rows = [
        compute_mmq_tile_cell(
            qtype,
            rows,
            k,
            ncols,
            n_exp,
            is_mul_mat_id=is_mmid,
            expert_used=n_used,
            split16_enabled=True,
            tree_era="C27",
            label=label,
        )
        for label, qtype, rows, k, is_mmid, n_exp, n_used, widths in q4k_q6k_specs
        for ncols in widths
    ]

    all_cells = family_1_rows + family_2_mmid_rows + family_2_dense_rows + family_3_rows
    sk_cap_hits = [
        {
            "label": r["label"],
            "quant_type": r["quant_type"],
            "rows": r["rows"],
            "K": r["K"],
            "ncols": r["ncols"],
            "ntiles": r["ntiles"],
            "nwork": r["nwork"],
            "sk_cap_blocks": r["sk_cap_blocks"],
            "route_default": r["route_default"],
        }
        for r in all_cells
        if r["sk_cap_changes_grid"] and r["reaches_mmq_default"]
    ]
    pr32921_theoretical_hits_if_ported = [
        {
            "label": r["label"],
            "quant_type": r["quant_type"],
            "rows": r["rows"],
            "K": r["K"],
            "ncols": r["ncols"],
            "ntx": r["ntx"],
            "ntiles": r["ntiles"],
            "route_default": r["route_default"],
        }
        for r in all_cells
        if r["pr32921_effective_if_ported_j64"]
    ]

    sk2_gpu_reconciliation = inspect_sk2_gpu_result(sk2_result_path)

    payload: dict[str, Any] = {
        "schema": SK2_SCHEMA,
        "task_id": "AK-MMQ-SK2-CENSUS",
        "handoff_row": "INF-06",
        "handoff_anchors": {
            "brief": str(SK2_BRIEF_MD),
            "dive_k1": str(DIVE_K1_MD),
            "dive_k1_sha256": file_sha256(DIVE_K1_MD) if DIVE_K1_MD.exists() else None,
            "archived_box": "/workspace/handoffs/archived/2026-11-pre-reset/autokernel-loop.md#L4574-L4595",
            "archived_census_box": "/workspace/handoffs/archived/2026-11-pre-reset/autokernel-loop.md#L5320-L5323",
        },
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA,
        "zero_inference": True,
        "zero_compiles": True,
        "hardware_constants": {
            "device": "AMD Instinct MI210 (gfx90a, CDNA2)",
            "cu_count_nsm": MI210_CU_COUNT,
            "wave_size": MI210_WAVE_SIZE,
            "l2_cache_mib": 8,
            "mmq_cdna_I": CDNA_MMQ_I,
            "mmq_cdna_nthreads": CDNA_MMQ_NTHREADS,
            "mmq_cdna_occupancy": CDNA_MMQ_OCCUPANCY,
            "mmq_cdna_K_vram": MMQ_ITER_K,
            "mmq_cdna_valid_J_non_fallback": [16, 32, 48, 64],
            "mmq_cdna_valid_J_fallback": [16, 32, 64],
            "mmq_cdna_stream_k_blocks_always": MI210_CU_COUNT,
        },
        "source_citations": citations,
        "gguf_header_verification": gguf_headers,
        "census_families": {
            "dense_27b_q8_0": {
                "description": (
                    "Dense Qwen3.8-27B Q8_0: reuses dive-K1-streamk-order.md 5 shapes identically and adds "
                    "the remaining GGUF-verified tensors (attn_qkv 10240x5120, attn_output/ssm_out 5120x6144, "
                    "ssm_alpha/beta 48x5120 with fallback=true, output.weight 248320x5120)."
                ),
                "served_regime_notes": [
                    "np4 verify M=36 picks J=48 (ntx=1) for rows%128==0 and J=64 (ntx=1) for fallback=true 48x5120; column-outer order (PR #32921) is the identity map at ntx=1.",
                    "ub256 and ub512 Q8_0 prefill route to rocBLAS (ne11 > 128 in mmq.cu:508,517), never MMQ.",
                    "Under C27 served 27B recipe (GGML_HIP_I8PC=1 + Q8_MF=6 + Q8_MF_INPLACE=1), M=17..32 routes to Q8PC_M32 (mmq-q8-mf.cu:1737); M=36 still routes to MMQ (J=48, ntx=1).",
                    "GGUF verification uncovers dense 27B ssm_alpha/ssm_beta (48x5120, fallback=true): ntiles=1, k_chunks=20, nwork=20 < 104 (40 at n=128) — tiny 261 KiB tensors where SK_CAP clamps 104 -> 20 blocks.",
                ],
                "cells": family_1_rows,
            },
            "a3b_q8_0_mul_mat_id_and_shared": {
                "description": (
                    "Qwen3.6-35B-A3B-MTP-Q8_0 read directly from /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf: "
                    "256 routed experts top-8 (gate/up 512x2048x256, down 2048x512x256) plus GGUF-verified shared "
                    "experts (512x2048, 2048x512 — no longer assumed) and dense attention/SSM tensors."
                ),
                "served_regime_notes": [
                    "MUL_MAT_ID routes to MMVQ_MMID for ne2 <= 8 and MMVQ_MMID_SPLIT16 for ne2 = 9..16 (GGML_CUDA_MMVQ_MOE_SPLIT16 is default-ON since C18, mmvq.cu:674-675 in C27 / 671-672 in C21); MMQ_MMID begins at ne2 >= 17 (always MMQ above cap because n_experts=256 > 64).",
                    "Every A3B MUL_MAT_ID MMQ cell has ntiles = 1024*ntx (gate/up) or 4096*ntx (down) and nwork = 8192*ntx (78.8x to 630x of 104 blocks): FORCE_TILING fires on 100% of MMID cells (eff 98-99%), SK_CAP never fires.",
                    "At n <= 64 tokens, ntx = 1 (PR #32921 identity map). At n = 128/256/512, uniform routing gives only 4/8/16 live columns per expert (< J=64), so a second live column tile only exists under severe routing skew.",
                    "GGUF-verified A3B shared experts (512x2048 and 2048x512) and ssm_alpha/beta (32x2048, fallback=true) have nwork = 32 (64 at n=128) and nwork = 8 (16 at n=128) < 104, making small dense A3B ops at n >= 17 the only SK_CAP grid-clamp hits (bounded by a few us on <= 1.1 MiB weights).",
                ],
                "mul_mat_id_cells": family_2_mmid_rows,
                "shared_and_dense_cells": family_2_dense_rows,
            },
            "q4_k_q6_k_families": {
                "description": (
                    "Q4_K and Q6_K dense and MUL_MAT_ID shape families read directly from 27B-DFlash2-Q4_K_M, "
                    "Q38FN UD-IQ4_XS (Q6_K output.weight) + Q38FN-DFlash2-Q4_K_M, and KnowLine-35B-A3B-Q4_K_M "
                    "(identical 256-expert qwen35moe geometry to A3B)."
                ),
                "served_regime_notes": [
                    "Dense Q4_K and Q6_K leave MMVQ at ne11 >= 5 (mmvq.cu:774-780). Above ne11 = 128, Q6_K switches to rocBLAS (mmq.cu:508,517) while Q4_K remains on MMQ through ne11 <= 256 (mmq.cu:514-516) and leaves for rocBLAS at ne11 > 256.",
                    "Q4_K dense prefill at n = 65..256 (ntx = 2..4, ntiles >= 272 on 17408x5120 / 7680x2560) is the ONLY dense MMQ-served regime on gfx90a where a CDNA J=64 port of PR #32921 could act; no served MI210 production model runs Q4_K prefill at ub 128-256 today.",
                    "A3B-class Q4_K_M MUL_MAT_ID (KnowLine-35B-A3B) has identical tile/nwork geometry to A3B Q8_0 (I=128, J in {16,32,48,64}, K_vram=256).",
                ],
                "cells": family_3_rows,
            },
        },
        "summary_findings": {
            "sk_cap_mmq_grid_clamp_hits_count": len(sk_cap_hits),
            "sk_cap_mmq_grid_clamp_hits": sk_cap_hits,
            "pr32921_upstream_fires_on_cdna2": False,
            "pr32921_theoretical_mmq_hits_if_j64_ported_count": len(pr32921_theoretical_hits_if_ported),
            "pr32921_served_27b_q8_hits": 0,
            "sk2_gpu_row_reconciliation": sk2_gpu_reconciliation,
        },
        "disposition": {
            "ak_mmq_sk2_verdict": "CLOSE",
            "ak_mmq_sk2_census_verdict": "CLOSE",
            "pr32921_verdict": "CLOSE_NO_OP_ON_SERVED_GFX90A",
            "rationale": (
                "Confirmed CLOSE across C21 (98ff8a4) and C27 unified (a57f61826). "
                "(1) SK2 Arm A (FORCE_TILING) was launch-identical to default on all 18 dense small-n cells, "
                "neutral on MMID n=64, and regressed MMID n=512 by -85.0% (6184 vs 930 us); Arm B (I=64/256 thr/occ 2) "
                "regressed every small-n MMQ cell by -19.3% to -38.3% and MMID n=512 by -30.2%. "
                "(2) SK_CAP (nwork < 104) is a no-op on every large dense and every MMID shape, clamping only tiny "
                "dense tensors (27B ssm_alpha/beta 48x5120 nwork=20, A3B shared/attn_kv 512x2048 nwork=32, A3B ssm_alpha/beta 32x2048 nwork=8). "
                "(3) PR #32921 is a structural no-op on served MI210 shapes: np4 verify M=36 has ntx=1 (identity map), "
                "Q8_0/Q6_K ub >= 256 route to rocBLAS, and CDNA max J=64 never satisfies its J==128 NVIDIA gate."
            ),
            "monitor_trigger": (
                "Re-open PR #32921 column-outer order (with a CDNA J=64 gate and wall-clock veto, not L2 hit rate) "
                "ONLY if Q8_0/Q6_K prefill at n > 64 ever routes to MMQ on gfx90a, or a served MI210 Q4_K model "
                "prefills at ub 128-256 and ranks in step profiles."
            ),
        },
    }
    assert_json_clean(payload)
    return payload


def build_ak_short_row_census(
    repo: Path = LLAMA_GIT_REPO,
    census_dir: Path = CENSUS_20261127_DIR,
    c22_native_dir: Path = _LOCAL_C22_NATIVE_DIR,
    c14_trace_dir: Path = _LOCAL_C14_TRACE_DIR,
) -> dict[str, Any]:
    """Build durable AK-SHORT-ROW-CENSUS.json across all 5 roles, widths 1..32 + prefill, and wave64 odd tails."""
    citations = _collect_source_citations(repo)

    gguf_keys = [
        "Qwen3.8-27B-Q8_0",
        "Qwen3.8-27B-DFlash2-Q8_0",
        "Qwen3.8-27B-DFlash2-Q4_K_M",
        "Qwen3.6-35B-A3B-MTP-Q8_0",
        "Qwen3.8-Flash-Next-UD-IQ4_XS",
        "Qwen3.8-Flash-Next-DFlash2-Q4_K_M",
        "DeepSeek-V4.1-Flash-1017-MXFP4",
        "DeepSeek-V4.1-Flash-1017-DSpark-Q8_0",
        "Inkling-2-Mini-GSQ-RCO-IQ3_S",
        "dspark-Inkling-2-Mini-Q8_0",
    ]
    gguf_headers = {k: inspect_gguf_headers(FLEET_MODEL_PATHS[k]) for k in gguf_keys}

    # Pin durable trace digests (zero /tmp/ strings!)
    pinned_artifacts: dict[str, Any] = {}
    for label, p in (
        ("mi210_census_dispatch_json", census_dir / "dispatch-census.json"),
        ("mi210_census_short_row_json", census_dir / "AK-SHORT-ROW-CENSUS.json"),
        ("mi210_census_source_pins_json", census_dir / "source-pins.json"),
        ("mi210_census_native_archive_tar_gz", CENSUS_20261127_ARCHIVE_TAR),
        ("c22_gdn_route_audit_json", C22_DISPATCH_ARTIFACT_DIR / "GDN-VEC4-ROUTE-AUDIT.json"),
        ("c22_short_reduce_dispatch_json", C22_DISPATCH_ARTIFACT_DIR / "SHORT-REDUCE-DISPATCH.json"),
        ("c27_unified_build_gate_json", C27_BUILD_GATE_JSON),
        ("dive_33019_md", DIVE_33019_MD),
    ):
        if p.exists():
            pinned_artifacts[label] = {
                "path": str(p),
                "sha256": file_sha256(p),
                "bytes": p.stat().st_size,
            }

    # Pin raw trace digests by logical ID from source-pins.json (strip /mnt/raid0/llm/tmp/ prefix!)
    logical_trace_digests: dict[str, str] = {}
    pins_path = census_dir / "source-pins.json"
    if pins_path.exists():
        raw_pins = json.loads(pins_path.read_text(encoding="utf-8"))
        for full_p, digest in sorted(raw_pins.items()):
            logical_id = full_p.split("/tmp/", 1)[-1] if "/tmp/" in full_p else full_p
            logical_trace_digests[logical_id] = digest

    # Read durable dispatch-census.json (v10 6-panel A3B + C21 27B + C14 27B plain)
    dc = (
        json.loads((census_dir / "dispatch-census.json").read_text(encoding="utf-8"))
        if (census_dir / "dispatch-census.json").exists()
        else {}
    )
    # Read later exact C22 (ce6fcbbde, 2026-11-28) traces (df2 + mtp)
    c22_traces = inspect_c22_native_traces(c22_native_dir)
    for sub_k, sub_v in c22_traces.get("windows", {}).items():
        logical_trace_digests[f"{sub_v['logical_run_id']}/{sub_k}_kernel_trace.csv"] = sub_v["trace_sha256"]

    # Read C14 A3B plain-decode / MTP trace digest if available
    c14_a3b_plain: dict[str, Any] = {"available": False}
    c14_a3b_path = c14_trace_dir / "A3B-decode.window.csv.gz"
    if c14_a3b_path.exists():
        import gzip

        logical_trace_digests["ak-gap-1-trace-gpu-20261119/out/trace/A3B-decode.window.csv.gz"] = (
            file_sha256(c14_a3b_path)
        )
        c14_re = re.compile(r"mul_mat_vec_q<\(ggml_type\)(\d+), (\d+), (true|false), (true|false)")
        c_cnt: Counter[tuple[str, int, bool, bool]] = Counter()
        c_ns: Counter[tuple[str, int, bool, bool]] = Counter()
        with gzip.open(c14_a3b_path, "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                m = c14_re.search(row["name"])
                if m:
                    k_tup = (
                        GGML_TYPES.get(int(m.group(1)), f"T{m.group(1)}"),
                        int(m.group(2)),
                        m.group(3) == "true",
                        m.group(4) == "true",
                    )
                    c_cnt[k_tup] += 1
                    c_ns[k_tup] += int(row["end_ns"]) - int(row["start_ns"])
        c14_a3b_plain = {
            "available": True,
            "bins": {
                f"{qt}_n{nc}_fused{int(fu)}_sk{int(sk)}": {
                    "calls": c_cnt[(qt, nc, fu, sk)],
                    "kernel_ms": round(c_ns[(qt, nc, fu, sk)] * 1e-6, 3),
                }
                for (qt, nc, fu, sk) in sorted(c_cnt)
            },
        }

    # Exact-fit K threshold reference table across all quant types on wave64 (C21 vs C27)
    threshold_table = []
    for qt in ("Q8_0", "Q4_K", "Q6_K", "Q5_K", "Q3_K", "Q2_K", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ3_S"):
        c21_ev = evaluate_mmvq_small_k(qt, 2048, 512, has_ids=True, has_fusion=True, tree_era="C21")
        c27_ev = evaluate_mmvq_small_k(qt, 2048, 512, has_ids=True, has_fusion=True, tree_era="C27")
        threshold_table.append(
            {
                "quant_type": qt,
                "qk": c27_ev["qk"],
                "qi": c27_ev["qi"],
                "vdr_c21_n1": c21_ev["vdr"],
                "vdr_c27_n1": c27_ev["vdr"],
                "nwarps_cdna2_n1": c27_ev["nwarps_base"],
                "blocks_per_iter_1warp_c27": c27_ev["blocks_per_iter_1warp"],
                "exact_fit_blocks_c21": c21_ev["exact_fit_blocks"],
                "exact_fit_K_c21": c21_ev["exact_fit_K"],
                "exact_fit_blocks_c27": c27_ev["exact_fit_blocks"],
                "exact_fit_K_c27": c27_ev["exact_fit_K"],
                "blocked_by_iq_slow_other_when_fused": c27_ev["blocked_by_iq_slow_other"],
                "c27_lowquant_wpr_intercept_ge_1024": c27_ev["intercepted_by_c27_lowquant_wpr"],
            }
        )

    # Build canonical records covering EVERY requested model x width cell
    records: list[dict[str, Any]] = []

    def _add_record(
        *,
        model: str,
        role: str,
        panel_or_regime: str,
        operation: str,
        quant_type: str,
        k: int | None,
        output_rows: int | None,
        fused: bool,
        ncols: int | str,
        eligible_calls: int | None,
        unresolved_reason: str | None = None,
        native_calls: int | None = None,
        kernel_ms: float | None = None,
        upper_bound_ms_per_api_round: float | None = None,
        upper_bound_pct_decode: float | None = None,
        upper_bound_pct_full_request: float | None = None,
        small_k_stock: bool | None = None,
        small_k_inclusive: bool | None = None,
        forced_cdna2_small_k: bool = False,
        c27_lowquant_wpr_intercept: bool = False,
        evidence_basis: str = "",
    ) -> None:
        if eligible_calls is None and not unresolved_reason:
            raise ValueError(f"Record {model}/{panel_or_regime}/{ncols} needs unresolved_reason")
        records.append(
            {
                "model": model,
                "role": role,
                "panel_or_regime": panel_or_regime,
                "operation": operation,
                "quant_type": quant_type,
                "K": k,
                "output_rows": output_rows,
                "fused": fused,
                "ncols": ncols,
                "eligible_calls": eligible_calls,
                "unresolved_reason": unresolved_reason,
                "native_calls": native_calls,
                "kernel_ms": kernel_ms,
                "upper_bound_ms_per_api_round": upper_bound_ms_per_api_round,
                "upper_bound_pct_decode": upper_bound_pct_decode,
                "upper_bound_pct_full_request": upper_bound_pct_full_request,
                "small_k_stock": small_k_stock,
                "small_k_inclusive": small_k_inclusive,
                "forced_cdna2_small_k": forced_cdna2_small_k,
                "c27_lowquant_wpr_intercept": c27_lowquant_wpr_intercept,
                "evidence_basis": evidence_basis,
            }
        )

    # ---- ROLE 1: Qwen3.8-27B-Q8_0 (+ DFlash2) ----
    # 1a. Later exact C22 (ce6fcbbde) served DFlash2 + plain override (all 3 requests: 0 fused MMVQ!)
    c22_df2 = c22_traces.get("windows", {}).get("df2", {})
    for req in c22_df2.get("requests", []):
        _add_record(
            model="Qwen3.8-27B-Q8_0",
            role="served_mi210_gpu_dflash2_c22",
            panel_or_regime=f"C22_ce6fcbbde_{req['request_id']}",
            operation="dense_gate_up_fused_mmvq",
            quant_type="Q8_0",
            k=5120,
            output_rows=17408,
            fused=False,
            ncols=1,
            eligible_calls=0,
            native_calls=0,
            kernel_ms=0.0,
            upper_bound_pct_decode=0.0,
            upper_bound_pct_full_request=0.0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis=(
                "Observed exact C22 trace: 0 fused MMVQ dispatches (GGML_HIP_I8PC=1 + Q8_MF=6 + Q8_MF_INPLACE=1 "
                "sets ggml_cuda_q8ip_is_packed=true, disabling ggml_cuda_should_fuse_mul_mat_vec_q at ggml-cuda.cu:2057)."
            ),
        )
    # 1b. Retained C21 DFlash2 served requests (156 target verify forwards across widths 2,4,5,6,8 -> 0 fused)
    for w_label, basis in (
        (2, "Observed C21 27B DFlash2 width=2 (1 verify fwd): 0 fused MMVQ; fusion guard restricts to ncols==1 (ggml-cuda.cu:2076)."),
        (3, "Structurally 0 (ggml-cuda.cu:2076 restricts MMVQ fusion to ncols==1); no target width=3 observed in 156 retained DFlash2 fwds."),
        (4, "Observed C21 27B DFlash2 width=4 (2 verify fwds): 0 fused MMVQ; fusion guard restricts to ncols==1."),
        ("5..8", "Observed C21 27B DFlash2 widths 5/6/8 (153 verify fwds): 0 fused MMVQ; routes to Q8_WVSK/Q8_SKINNY/Q8_MF/MMQ."),
        ("9..16", "Structurally 0: dense Q8_0 routes to Q8_WVSK/Q8_SKINNY/Q8_MF (no MMVQ fusion above ncols==1)."),
        ("17..32", "Structurally 0: dense Q8_0 routes to MMQ (or C27 Q8PC_M32 when I8PC armed); no MMVQ fusion."),
        ("prefill (>32)", "Structurally 0: dense Q8_0 routes to MMQ (33..128) or rocBLAS (>128); no MMVQ fusion."),
    ):
        _add_record(
            model="Qwen3.8-27B-Q8_0",
            role="served_mi210_gpu_dflash2",
            panel_or_regime=f"width_{w_label}",
            operation="dense_gate_up_fused_mmvq",
            quant_type="Q8_0",
            k=5120,
            output_rows=17408,
            fused=False,
            ncols=w_label,
            eligible_calls=0,
            native_calls=0,
            kernel_ms=0.0,
            upper_bound_pct_decode=0.0,
            upper_bound_pct_full_request=0.0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis=basis,
        )
    # 1c. Retained C21 controlled unpacked width=1 (2 forwards)
    for row in dc.get("retained_27b_c21_width1", {}).get("kernel_bins", []):
        is_gate_up = row["output_rows"] == 17408
        fwds = dc["retained_27b_c21_width1"]["verify_shaped_forwards"]
        ev = evaluate_mmvq_small_k("Q8_0", row["K"], row["output_rows"], has_ids=False, has_fusion=True, tree_era="C27")
        _add_record(
            model="Qwen3.8-27B-Q8_0",
            role="controlled_unpacked_plain_w1_c21",
            panel_or_regime="C21_controlled_w1_ctx1024",
            operation="dense_gate_up_forced" if is_gate_up else "other_fused_epilogue",
            quant_type="Q8_0",
            k=row["K"],
            output_rows=row["output_rows"],
            fused=True,
            ncols=1,
            eligible_calls=row["dispatches"] if is_gate_up else 0,
            native_calls=row["dispatches"],
            kernel_ms=round(row["kernel_ms"], 3),
            upper_bound_ms_per_api_round=round(row["kernel_ms"] / fwds, 4),
            small_k_stock=ev["natural_small_k_stock_lt"],
            small_k_inclusive=ev["natural_small_k_inclusive_le"],
            forced_cdna2_small_k=ev["forced_cdna2_q8_four_row"],
            evidence_basis=(
                "Retained C21 unpacked controlled width=1 (2 forwards); K=5120 (160 blocks > 64) enters small_k "
                "ONLY via CDNA2 8-warp 4-row forced override (q8_0_cdna2_four_row), NOT natural small_k; "
                "replaced by Q8_MF6_I8PC in C22/C27 served recipe."
                if is_gate_up
                else "Fused epilogue (no gate+up weight pair); structurally 0 eligible gate+up split calls."
            ),
        )
    # 1d. C14 plain decode aggregate (96 tokens, compressed trace dropped grid axes)
    c14_plain = dc.get("retained_27b_c14_plain", {})
    c14_fused_bin = next(
        (b for b in c14_plain.get("kernel_bins", []) if b.get("fused") and b.get("small_k_instantiation")),
        None,
    )
    if c14_fused_bin:
        _add_record(
            model="Qwen3.8-27B-Q8_0",
            role="historical_c14_unpacked_plain_decode",
            panel_or_regime="C14_27B_plain_96tok",
            operation="dense_fused_small_k_mixed_aggregate",
            quant_type="Q8_0",
            k=None,
            output_rows=None,
            fused=True,
            ncols=1,
            eligible_calls=None,
            unresolved_reason=(
                "Compressed C14 trace (27B-decode.window.csv.gz) dropped grid axes, so the 13,680 fused small_k "
                "dispatches (1468.14 ms over 96 tokens, 15.293 ms/tok) mix ffn_gate+up with ffn_down/attn_output "
                "epilogues; resolved cleanly in C21 controlled w1 (64/fwd gate+up) and superseded to 0 calls in C22 I8PC."
            ),
            native_calls=c14_fused_bin["dispatches"],
            kernel_ms=round(c14_fused_bin["kernel_ms"], 3),
            small_k_stock=False,
            small_k_inclusive=False,
            forced_cdna2_small_k=True,
            evidence_basis="Historical C14 plain non-speculative unpacked decode (superseded by C22 I8PC + DFlash2).",
        )

    # ---- ROLE 2: Qwen3.6-35B-A3B-MTP-Q8_0 (CPU frontdoor + MI210 GPU shadow) ----
    # 2a. Later exact C22 (ce6fcbbde, 2026-11-28) MTP discovery & holdout traces!
    c22_mtp = c22_traces.get("windows", {}).get("mtp", {})
    for req in c22_mtp.get("requests", []):
        for b in req["fused_mmvq_bins"]:
            has_ids = b["operation"] == "expert_gate_up_exact_fit"
            ev = evaluate_mmvq_small_k("Q8_0", b["K"], b["output_rows"], has_ids=has_ids, has_fusion=True, tree_era="C27")
            _add_record(
                model="Qwen3.6-35B-A3B-MTP-Q8_0",
                role="gpu_shadow_mtp_c22",
                panel_or_regime=f"C22_ce6fcbbde_{req['request_id']}",
                operation=b["operation"],
                quant_type="Q8_0",
                k=b["K"],
                output_rows=b["output_rows"],
                fused=True,
                ncols=1,
                eligible_calls=b["eligible_calls"],
                native_calls=b["native_calls"],
                kernel_ms=b["kernel_ms"],
                upper_bound_ms_per_api_round=(
                    round(b["kernel_ms"] / req["request_rounds"], 5)
                    if req.get("request_rounds")
                    else None
                ),
                upper_bound_pct_decode=b["pct_of_decode_ms"],
                upper_bound_pct_full_request=b["pct_of_full_request_ms"],
                small_k_stock=ev["effective_small_k_stock"],
                small_k_inclusive=ev["effective_small_k_inclusive"],
                forced_cdna2_small_k=ev["forced_cdna2_q8_four_row"],
                evidence_basis=(
                    "Observed exact C22 MTP trace: exact-fit K=2048 (64 == 64 blocks) on 1-token MTP draft layer 40; "
                    "combined paired-weight ceiling (expert + shared) is 0.293% of decode time (0.080-0.091% full request)."
                    if b["eligible_calls"] > 0
                    else "Observed exact C22 MTP trace: shared_down epilogue (no gate+up pair; 0 eligible)."
                ),
            )
    # 2b. Frozen v10 native 4 decode panels (from durable dispatch-census.json)
    for panel in dc.get("native", []):
        if panel.get("window_kind") == "prefill_only":
            continue
        decode_ms_sum = sum(float(t.get("predicted_ms", 0.0)) for t in panel.get("request_timings", []))
        full_ms = float(panel.get("elapsed_ms", 0.0))
        rounds = int(panel["request_rounds"])
        for kind in ("fused_small_k_bins", "fused_exact_fit_threshold_bins"):
            for row in panel.get(kind, []):
                op_name = (
                    "expert_gate_up_exact_fit"
                    if kind == "fused_exact_fit_threshold_bins"
                    else ("shared_gate_up_forced" if row["output_rows"] == 512 else "shared_down_epilogue")
                )
                has_ids = op_name == "expert_gate_up_exact_fit"
                ev = evaluate_mmvq_small_k("Q8_0", row["K"], row["output_rows"], has_ids=has_ids, has_fusion=True, tree_era="C27")
                kms = round(float(row["kernel_ms"]), 4)
                _add_record(
                    model="Qwen3.6-35B-A3B-MTP-Q8_0",
                    role="gpu_shadow_mtp_v10",
                    panel_or_regime=f"v10_ffc1bac82_{panel['panel']}",
                    operation=op_name,
                    quant_type=row["quant_type"],
                    k=row["K"],
                    output_rows=row["output_rows"],
                    fused=True,
                    ncols=1,
                    eligible_calls=row["dispatches"] if op_name != "shared_down_epilogue" else 0,
                    native_calls=row["dispatches"],
                    kernel_ms=kms,
                    upper_bound_ms_per_api_round=round(kms / rounds, 5),
                    upper_bound_pct_decode=round(100.0 * kms / decode_ms_sum, 4) if decode_ms_sum > 0 else None,
                    upper_bound_pct_full_request=round(100.0 * kms / full_ms, 4) if full_ms > 0 else None,
                    small_k_stock=ev["effective_small_k_stock"],
                    small_k_inclusive=ev["effective_small_k_inclusive"],
                    forced_cdna2_small_k=ev["forced_cdna2_q8_four_row"],
                    evidence_basis=(
                        "Observed v10 native MI210 trace (pinned in mi210-matmul-census-20261127/dispatch-census.json)."
                    ),
                )
    # 2c. A3B widths 2..32 & prefill (all structurally 0 + observed 0 at widths 2,3,4,12,252,1020)
    for w_label, basis in (
        (2, "Observed v10 & C22 A3B width=2: 0 fused MMVQ; ggml-cuda.cu:2080 restricts MUL_MAT_ID fusion to ncols==1."),
        (3, "Observed v10 & C22 A3B MTP verify width=3: 0 fused MMVQ; fusion guard restricts to ncols==1."),
        (4, "Observed v10 & C21 A3B width=4: 0 fused MMVQ; fusion guard restricts to ncols==1."),
        ("5..8", "Structurally 0: MMVQ_MMID multi-token MoE kernel (mul_mat_vec_q_moe) has no gate+up fusion; ggml-cuda.cu:2080."),
        ("9..16", "Observed v10 np4 width=12 + structurally 0: routes to MMVQ_MMID_SPLIT16 (C21/C27) or MMQ_MMID (v10); no MMVQ fusion."),
        ("17..32", "Structurally 0: routes to MMQ_MMID (n_experts=256 > 64); no MMVQ fusion."),
        ("prefill (>32)", "Observed v10 prefill256 (N=252) & prefill1024 (N=1020): 0 fused MMVQ; routes to MMQ_MMID / rocBLAS."),
    ):
        _add_record(
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            role="gpu_shadow_mtp",
            panel_or_regime=f"width_{w_label}",
            operation="expert_and_shared_gate_up_fused_mmvq",
            quant_type="Q8_0",
            k=2048,
            output_rows=512,
            fused=False,
            ncols=w_label,
            eligible_calls=0,
            native_calls=0,
            kernel_ms=0.0,
            upper_bound_pct_decode=0.0,
            upper_bound_pct_full_request=0.0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis=basis,
        )
    # 2d. Historical C14 A3B plain non-speculative (96 tokens)
    if c14_a3b_plain.get("available"):
        ex_bin = c14_a3b_plain["bins"].get("Q8_0_n1_fused1_sk0", {})
        sh_bin = c14_a3b_plain["bins"].get("Q8_0_n1_fused1_sk1", {})
        if ex_bin:
            _add_record(
                model="Qwen3.6-35B-A3B-MTP-Q8_0",
                role="historical_c14_plain_non_spec_gpu",
                panel_or_regime="C14_A3B_plain_96tok",
                operation="expert_gate_up_exact_fit",
                quant_type="Q8_0",
                k=2048,
                output_rows=512,
                fused=True,
                ncols=1,
                eligible_calls=ex_bin["calls"],
                native_calls=ex_bin["calls"],
                kernel_ms=ex_bin["kernel_ms"],
                small_k_stock=False,
                small_k_inclusive=True,
                evidence_basis=(
                    "Historical C14 plain non-speculative GPU decode (96 tokens, 40 layers x 95 steps = 3800 calls); "
                    "A3B production is CPU frontdoor and GPU shadow uses MTP (only 36-38 calls/req)."
                ),
            )
        if sh_bin:
            _add_record(
                model="Qwen3.6-35B-A3B-MTP-Q8_0",
                role="historical_c14_plain_non_spec_gpu",
                panel_or_regime="C14_A3B_plain_96tok",
                operation="shared_fused_small_k_mixed_aggregate",
                quant_type="Q8_0",
                k=None,
                output_rows=None,
                fused=True,
                ncols=1,
                eligible_calls=None,
                unresolved_reason=(
                    "Compressed C14 trace (A3B-decode.window.csv.gz) dropped grid axes, mixing shared gate+up "
                    "(K=2048, M=512) with shared down epilogues (K=512, M=2048) inside 4,750 fused small_k dispatches "
                    "(56.906 ms); exact split is resolved in v10 and C22 native MTP captures."
                ),
                native_calls=sh_bin["calls"],
                kernel_ms=sh_bin["kernel_ms"],
                small_k_stock=False,
                small_k_inclusive=False,
                forced_cdna2_small_k=True,
                evidence_basis="Historical C14 plain non-speculative GPU decode.",
            )

    # ---- ROLE 3: Qwen3.8-Flash-Next-UD-IQ4_XS (Q38FN) ----
    ev_q38_iq3 = evaluate_mmvq_small_k("IQ3_S", 2560, 640, has_ids=True, has_fusion=True, tree_era="C27")
    ev_q38_iq4 = evaluate_mmvq_small_k("IQ4_XS", 2560, 640, has_ids=True, has_fusion=True, tree_era="C27")
    ev_q38_sh = evaluate_mmvq_small_k("Q8_0", 2560, 640, has_ids=False, has_fusion=True, tree_era="C27")
    for op_name, qtype, ev in (
        ("expert_gate_up_47_layers_iq3_s", "IQ3_S", ev_q38_iq3),
        ("expert_gate_up_1_layer_iq4_xs", "IQ4_XS", ev_q38_iq4),
    ):
        _add_record(
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            role="served_cpu_and_gpu_partial_offload",
            panel_or_regime="C27_structural_ncols_1",
            operation=op_name,
            quant_type=qtype,
            k=2560,
            output_rows=640,
            fused=True,
            ncols=1,
            eligible_calls=0,
            small_k_stock=ev["effective_small_k_stock"],
            small_k_inclusive=ev["effective_small_k_inclusive"],
            c27_lowquant_wpr_intercept=ev["intercepted_by_c27_lowquant_wpr"],
            evidence_basis=(
                "Structurally 0 eligible calls on C27 MI210 for THREE independent reasons: "
                "(1) 85 GiB model does not fit 64 GiB MI210 — served on CPU, and GPU partial-offload recipe "
                "uses --n-cpu-moe 48 keeping all 48 MoE layers on CPU; "
                "(2) even on GPU, C27 #35g-gpu mul_mat_vec_q_lowquant_wpr intercepts IQ3_S/IQ4_XS at K=2560>=1024 "
                "before should_use_small_k (mmvq.cu:2223-2271); "
                "(3) even with LOWQUANT_RPB4=0, iq_slow_other disables fused small_k (mmvq.cu:2195)."
            ),
        )
    _add_record(
        model="Qwen3.8-Flash-Next-UD-IQ4_XS",
        role="gpu_partial_offload_hypothetical_w1",
        panel_or_regime="C27_partial_offload_ncols_1",
        operation="shared_gate_up_forced_q8_0",
        quant_type="Q8_0",
        k=2560,
        output_rows=640,
        fused=True,
        ncols=1,
        eligible_calls=None,
        unresolved_reason=(
            "No GPU rocprof trace exists for Q38FN (served production role is CPU; GPU --n-cpu-moe 48 runs only "
            "tested greedy nondet without rocprof). Structurally, K=2560 (80 blocks > 64 exact-fit) is NOT natural "
            "small_k and only enters via CDNA2 8-warp 4-row forced override (q8_0_cdna2_four_row) on plain w1 decode; "
            "with DFlash2 (width >= 4) fused MMVQ is structurally 0."
        ),
        small_k_stock=ev_q38_sh["natural_small_k_stock_lt"],
        small_k_inclusive=ev_q38_sh["natural_small_k_inclusive_le"],
        forced_cdna2_small_k=ev_q38_sh["forced_cdna2_q8_four_row"],
        evidence_basis="GGUF-verified shared expert shape (48 layers Q8_0 K=2560 M=640); CPU-served role.",
    )
    for w_label in (2, 3, 4, "5..8", "9..16", "17..32", "prefill (>32)"):
        _add_record(
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            role="served_cpu_and_gpu_partial_offload",
            panel_or_regime=f"width_{w_label}",
            operation="all_gate_up_fused_mmvq",
            quant_type="IQ3_S/IQ4_XS/Q8_0",
            k=2560,
            output_rows=640,
            fused=False,
            ncols=w_label,
            eligible_calls=0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis="Structurally 0: CPU-served role AND ggml-cuda.cu:2076-2082 restricts MMVQ fusion to ncols==1.",
        )

    # ---- ROLE 4: DeepSeek-V4.1-Flash-1017-MXFP4 (DS41) ----
    ev_ds41_mxfp4 = evaluate_mmvq_small_k("MXFP4", 5120, 2304, has_ids=True, has_fusion=True, tree_era="C27")
    ev_ds41_sh = evaluate_mmvq_small_k("Q8_0", 5120, 2304, has_ids=False, has_fusion=True, tree_era="C27")
    _add_record(
        model="DeepSeek-V4.1-Flash-1017-MXFP4",
        role="served_cpu_only_467gib",
        panel_or_regime="C27_structural_ncols_1_experts",
        operation="expert_gate_up_40_layers_mxfp4",
        quant_type="MXFP4",
        k=5120,
        output_rows=2304,
        fused=True,
        ncols=1,
        eligible_calls=0,
        small_k_stock=ev_ds41_mxfp4["effective_small_k_stock"],
        small_k_inclusive=ev_ds41_mxfp4["effective_small_k_inclusive"],
        c27_lowquant_wpr_intercept=ev_ds41_mxfp4["intercepted_by_c27_lowquant_wpr"],
        evidence_basis=(
            "Structurally 0 GPU calls: (1) 467 GiB 9-shard model physically cannot load on 64 GiB MI210 "
            "(100% CPU-served role, zero GPU traces); (2) even on GPU, K=5120 (160 blocks) exceeds C27 "
            "MXFP4 exact-fit K=4096 (128 blocks) so small_k is false under both < and <=; "
            "(3) C27 #35g-gpu lowquant_wpr intercepts MXFP4 at K>=1024."
        ),
    )
    _add_record(
        model="DeepSeek-V4.1-Flash-1017-MXFP4",
        role="served_cpu_only_467gib",
        panel_or_regime="C27_structural_ncols_1_shared",
        operation="shared_gate_up_40_layers_q8_0",
        quant_type="Q8_0",
        k=5120,
        output_rows=2304,
        fused=True,
        ncols=1,
        eligible_calls=0,
        small_k_stock=ev_ds41_sh["natural_small_k_stock_lt"],
        small_k_inclusive=ev_ds41_sh["natural_small_k_inclusive_le"],
        forced_cdna2_small_k=ev_ds41_sh["forced_cdna2_q8_four_row"],
        evidence_basis="Structurally 0 GPU calls: 467 GiB CPU-only role; K=5120 (160 > 64 blocks) not natural small_k.",
    )
    for w_label in (2, 3, 4, "5..8", "9..16", "17..32", "prefill (>32)"):
        _add_record(
            model="DeepSeek-V4.1-Flash-1017-MXFP4",
            role="served_cpu_only_467gib",
            panel_or_regime=f"width_{w_label}",
            operation="all_gate_up_fused_mmvq",
            quant_type="MXFP4/Q8_0",
            k=5120,
            output_rows=2304,
            fused=False,
            ncols=w_label,
            eligible_calls=0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis="Structurally 0: 467 GiB CPU-only role AND MMVQ fusion restricted to ncols==1.",
        )

    # ---- ROLE 5: Inkling-2-Mini-GSQ-RCO-IQ3_S (+ dspark-Inkling-2-Mini-Q8_0) ----
    _add_record(
        model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
        role="candidate_mi210_gpu_10_6gib",
        panel_or_regime="C27_structural_ncols_1_experts",
        operation="combined_ffn_gate_up_exps_glu_split",
        quant_type="IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S",
        k=2304,
        output_rows=2304,
        fused=False,
        ncols=1,
        eligible_calls=0,
        small_k_stock=False,
        small_k_inclusive=False,
        evidence_basis=(
            "Structurally 0 eligible fused gate+up MMVQ calls at ALL widths: GGUF stores combined "
            "blk.N.ffn_gate_up_exps.weight [2304, 2304, 128] and src/models/inkling2.cpp:155,451-453 "
            "emits ONE MUL_MAT_ID + GLU_SPLIT (not two separate MUL_MAT_IDs), so ggml_cuda_should_fuse_mul_mat "
            "(ggml-cuda.cu:1888) never fires. Furthermore every expert quant type is in iq_slow_other (mmvq.cu:2176-2200) "
            "where fused small_k is disabled, and IQ3_S is intercepted by #35g-gpu lowquant_wpr. (No GPU rocprof trace yet.)"
        ),
    )
    ev_ink_dspark = evaluate_mmvq_small_k("Q8_0", 2304, 9216, has_ids=False, has_fusion=True, tree_era="C27")
    _add_record(
        model="dspark-Inkling-2-Mini-Q8_0",
        role="candidate_mi210_gpu_drafter",
        panel_or_regime="C27_hypothetical_standalone_ncols_1",
        operation="dense_gate_up_forced_q8_0",
        quant_type="Q8_0",
        k=2304,
        output_rows=9216,
        fused=True,
        ncols=1,
        eligible_calls=None,
        unresolved_reason=(
            "No GPU rocprof trace exists yet for Inkling-2-Mini / DSpark (EVL-02 build/placement stage only). "
            "Structurally, DSpark drafts at block width N >= 6 (not N=1), and even at N=1 K=2304 (72 blocks > 64) "
            "is NOT natural small_k — it would only enter via CDNA2 8-warp 4-row forced override (q8_0_cdna2_four_row)."
        ),
        small_k_stock=ev_ink_dspark["natural_small_k_stock_lt"],
        small_k_inclusive=ev_ink_dspark["natural_small_k_inclusive_le"],
        forced_cdna2_small_k=ev_ink_dspark["forced_cdna2_q8_four_row"],
        evidence_basis="GGUF-verified dspark-Inkling-2-Mini-Q8_0 (3 layers Q8_0 K=2304 M=9216).",
    )
    for w_label in (2, 3, 4, "5..8", "9..16", "17..32", "prefill (>32)"):
        _add_record(
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            role="candidate_mi210_gpu_10_6gib",
            panel_or_regime=f"width_{w_label}",
            operation="combined_ffn_gate_up_exps_glu_split",
            quant_type="IQ1_S..IQ3_S",
            k=2304,
            output_rows=2304,
            fused=False,
            ncols=w_label,
            eligible_calls=0,
            small_k_stock=False,
            small_k_inclusive=False,
            evidence_basis="Structurally 0: combined ffn_gate_up_exps + GLU_SPLIT AND MMVQ fusion restricted to ncols==1.",
        )

    # Wave64 odd expert tails analysis (MMID-Q8-N1-ODDM regression + fleet shapes)
    odd_tail_cases = [
        analyze_wave64_odd_tail("Q8_0", 2048, m, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=True)
        for m in (33, 127, 129, 512, 513, 1023, 2047)
    ] + [
        analyze_wave64_odd_tail("Q8_0", 2048, 33, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=False),
        analyze_wave64_odd_tail("Q8_0", 2048, 513, has_ids=True, small_k=False, has_oddm_clamp_fa221af5d=True),
        analyze_wave64_odd_tail("Q4_K", 2048, 513, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=True),
        analyze_wave64_odd_tail("Q4_K", 1536, 127, has_ids=True, small_k=True, has_oddm_clamp_fa221af5d=True),
    ]

    # Model x width quick-lookup matrix
    model_width_matrix = {
        "Qwen3.8-27B-Q8_0": {
            "1": "0 calls in served C22/C27 (I8PC+Q8_MF=6+INPLACE disables MMVQ fusion even on plain override); 64/fwd forced-override calls ONLY in historical unpacked C21 w1 (K=5120 > 2048, not natural small_k).",
            "2": "0 (observed C21 DFlash2 + structural ncols==1 fusion guard).",
            "3": "0 (structural ncols==1 fusion guard; no target w3 in 156 retained DFlash2 fwds).",
            "4": "0 (observed C21 DFlash2 + structural ncols==1 fusion guard).",
            "5..8": "0 (observed C21 DFlash2 widths 5/6/8 + structural ncols==1 guard).",
            "9..16": "0 (structural: Q8_WVSK/Q8_SKINNY/Q8_MF/I8PC; no MMVQ fusion).",
            "17..32": "0 (structural: MMQ or C27 Q8PC_M32; no MMVQ fusion).",
            "prefill (>32)": "0 (structural: MMQ 33..128 / rocBLAS >128; no MMVQ fusion).",
        },
        "Qwen3.6-35B-A3B-MTP-Q8_0": {
            "1": "Observed C22 MTP: 36/38 exact-fit expert calls (0.736/0.777 ms, 0.19% decode) + 36/38 forced shared calls (0.405/0.420 ms, 0.10% decode) = 0.293% decode ceiling (<=0.49% on v10 np1; 0.0017 ms/round on v10 np4). Served production is CPU frontdoor.",
            "2": "0 (observed v10 & C22 + structural ncols==1 fusion guard).",
            "3": "0 (observed v10 & C22 MTP target verify + structural ncols==1 guard).",
            "4": "0 (observed v10 & C21 + structural ncols==1 guard).",
            "5..8": "0 (structural: mul_mat_vec_q_moe has no fusion).",
            "9..16": "0 (observed v10 np4 w12 + structural: MMVQ_MMID_SPLIT16 / MMQ_MMID).",
            "17..32": "0 (structural: MMQ_MMID).",
            "prefill (>32)": "0 (observed v10 prefill256/1024 + structural: MMQ_MMID / rocBLAS).",
        },
        "Qwen3.8-Flash-Next-UD-IQ4_XS": {
            "1": "0 GPU MoE expert calls (85 GiB CPU-served role; GPU --n-cpu-moe 48 keeps all 48 MoE layers on CPU; C27 lowquant_wpr + iq_slow_other double-block fused small_k). Shared Q8_0 K=2560 > 2048 has no GPU rocprof trace (unresolved_reason filed; not natural small_k).",
            "2": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "3": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "4": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "5..8": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "9..16": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "17..32": "0 (structural: CPU-served + ncols==1 fusion guard).",
            "prefill (>32)": "0 (structural: CPU-served + ncols==1 fusion guard).",
        },
        "DeepSeek-V4.1-Flash-1017-MXFP4": {
            "1": "0 GPU calls (467 GiB CPU-only role; physically cannot load on 64 GiB MI210; MXFP4 K=5120 > C27 exact-fit 4096 and intercepted by lowquant_wpr; shared Q8_0 K=5120 > 2048).",
            "2": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "3": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "4": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "5..8": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "9..16": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "17..32": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
            "prefill (>32)": "0 (structural: 467 GiB CPU-only + ncols==1 fusion guard).",
        },
        "Inkling-2-Mini-GSQ-RCO-IQ3_S": {
            "1": "0 target calls structurally: combined ffn_gate_up_exps + GLU_SPLIT (inkling2.cpp:155,451-453) never triggers MUL_MAT_ID+MUL_MAT_ID+GLU fusion; all expert quants in iq_slow_other. DSpark Q8_0 K=2304 > 2048 drafts at N>=6 (no GPU trace yet; unresolved_reason filed for hypothetical N=1).",
            "2": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "3": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "4": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "5..8": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "9..16": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "17..32": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
            "prefill (>32)": "0 (structural: combined ffn_gate_up_exps + ncols==1 fusion guard).",
        },
    }

    mechanism_comparison = {
        "reference_pr": {
            "pr": "ggml-org/llama.cpp#33019",
            "head_commit": "8d9e8f29990360ac1ee43e7863ce9df4bf7a519c",
            "upstream_hardware": "NVIDIA RTX 3060 (Ampere, warp32, CUDA 13.5)",
            "upstream_results": {
                "Qwen2.5_3B_Q3_K_M": "+21.87%",
                "IQ4_XS": "+13.31%",
                "OLMoE_1B_7B_Q4_K_M": "+5.07%",
                "Q8_0": "near zero",
                "Qwen3_8B_Q4_K_M": "near zero",
                "threshold_only_change": "-2.0% regression",
            },
        },
        "arms_compared_around_exact_fit_K_on_gfx90a_wave64": {
            "current_c27_dispatch": {
                "predicate": "blocks_per_row_x < nwarps * blocks_per_iter_1warp (strict <, mmvq.cu:2170)",
                "q8_0_dense_override": "CDNA2 forces small_k=true, nwarps=8, rpb=4, vdr=4 (mmvq.cu:2309-2312) and already shares activation register vector u[4] across vx and vgate in a single K-pass (mmvq.cu:1446-1467).",
                "lowquant_override": "C27 #35g-gpu mul_mat_vec_q_lowquant_wpr<type,1,4,1,true> handles IQ3_S/IQ4_NL/IQ4_XS/MXFP4 at K>=1024 with 0 B tmp_shared LDS and 8 w/s occupancy (mmvq.cu:2223-2271).",
                "q4k_cdna2_override": "CDNA2 Q4_K small_k uses halfwave_rows (32 lanes/row, rows_per_thread=1) + converged_q4_K_dual (vec_dot_q4_K_q8_1_dual, mmvq.cu:1348-1349,1376-1382).",
            },
            "split_only": {
                "change": "Split vx (up) and vgate (gate) K-loops inside small_k=true; keep strict < cutoff.",
                "a3b_exact_fit_k2048_routed_effect": "ZERO — 64 < 64 is false, so routed experts never enter small_k.",
                "a3b_shared_k2048_effect": "Touches 0.103% of C22 MTP decode time (36-38 calls, 0.405-0.420 ms) on Q8_0 where PR #33019 was near zero and eight_warp_q8_cdna2 already reuses u[4] in VGPRs; splitting doubles activation loads.",
                "27b_served_c22_effect": "ZERO (0 fused MMVQ calls under I8PC + Q8_MF=6 + INPLACE).",
                "q38fn_ds41_inkling2_effect": "ZERO (CPU-served / lowquant_wpr intercept / iq_slow_other / combined ffn_gate_up_exps).",
                "verdict": "NO-GO",
            },
            "threshold_only": {
                "change": "Widen strict < to inclusive <= at mmvq.cu:2170 without splitting gate/up loops.",
                "wave64_exact_fit_physics": (
                    "At exact-fit Q8_0 K=2048 (64 blocks == 4 warps * 16 blocks/warp), lane utilization at rpb=1 "
                    "is ALREADY 100.0% (0 idle lanes). Switching rpb 1 -> 4 cuts CTA grid 4x (4096 -> 1024 CTAs), "
                    "quadruples tmp_shared+tmp_shared_gate LDS (1536 -> 6144 B), and increases VGPR pressure."
                ),
                "upstream_counterevidence": "PR #33019 itself measured a -2% performance regression from threshold-only.",
                "odd_m_hazard": "Enlarges wave64 odd-M unbounded last-expert weight overread from 0 rows (rpb=1) to up to 3 rows (rpb=4, 6528 B per matrix for Q8_0 K=2048).",
                "verdict": "NO-GO",
            },
            "split_plus_inclusive_threshold": {
                "change": "Both split gate/up K-loops and inclusive <= cutoff.",
                "max_fleet_exposure": (
                    "Only fleet hit is A3B GPU shadow MTP draft layer 40 (K=2048 Q8_0): 0.190% of C22 MTP decode "
                    "for routed experts alone, 0.293% combined with shared experts (0.080-0.091% full request; "
                    "<=0.49% on v10 np1; 0.0017 ms/round on v10 np4) — 3.4x below the 1% served gate and 2.5x "
                    "below the 0.74% A/A noise floor."
                ),
                "q4k_collision_warning": (
                    "On unserved Q4_K K=2048 models (KnowLine-35B-A3B / Qwen3-Coder-30B-A3B), admitting K=2048 "
                    "into CDNA2 small_k triggers halfwave_rows + converged_q4_K_dual (rows_per_thread=1), which "
                    "already computes dual weights without 4-row register pressure; a naive split would break it."
                ),
                "verdict": "NO-GO (CLOSE)",
            },
        },
        "wave64_odd_expert_tails_analysis": {
            "regression_anchor": "MMID-Q8-N1-ODDM (commit fa221af5d, folded since C17; mmvq.cu:2142 in C27)",
            "store_bound_status": (
                "FIXED in C17..C27: stride_col_dst = (ids != nullptr && ncols_dst == 1) ? nrows_x : stride_col_dst_in "
                "(mmvq.cu:2142) clamps store guards (mmvq.cu:1635) and bias prefetch guards (mmvq.cu:1302,1315) to nrows_x. "
                "On wave64 gfx90a, dpp_q8_0_quadrow_reduce deposits all 4 row totals on result_lane=63 (warp_size-1) "
                "and checks lane == 63 && uint32_t(row0 + i) < stride_col_dst."
            ),
            "weight_overread_residual": (
                "KNOWN RESIDUAL (documented in fa221af5d commit message): multi-row weight loads inside "
                "mul_mat_vec_q (mmvq.cu:1421,1491-1498) read vx and vgate for all i in 0..rows_per_thread-1 "
                "WITHOUT clamping row0 + i < nrows_x (only halfwave_rows Q4_K clamps row_i = !row_in_bounds ? 0 : row+i). "
                "All 5 fleet models have M % 128 == 0 (latent today), but any future small_k <= patch must guard "
                "or clamp weight row_i on BOTH vx and vgate and pass MMID-Q8-N1-ODDM (m in {33,127,129,1023,2047})."
            ),
            "cases": odd_tail_cases,
        },
    }

    role_dispositions = {
        "Qwen3.8-27B-Q8_0": {
            "disposition": "CLOSE",
            "reason": (
                "Zero fused MMVQ calls in exact C22/C27 served recipe (I8PC+Q8_MF=6+INPLACE disables MMVQ fusion "
                "even on non-speculative plain decode); zero calls across 156 retained C21 DFlash2 verify forwards "
                "(widths 2..8); historical unpacked w1 K=5120 is not natural small_k and already shares u[4] in VGPRs."
            ),
        },
        "Qwen3.6-35B-A3B-MTP-Q8_0": {
            "disposition": "CLOSE",
            "reason": (
                "Production frontdoor runs on CPU; on MI210 GPU shadow MTP, exact-fit K=2048 routed experts + forced "
                "shared experts total only 0.293% of C22 decode time (0.080-0.091% full request; <=0.49% v10 np1; "
                "0.0017 ms/round v10 np4) — below the 1% served gate and 0.74% A/A floor. Q8_0 is near-zero in PR #33019 "
                "and exact-fit K=2048 already runs at 100% wave64 lane utilization at rpb=1."
            ),
        },
        "Qwen3.8-Flash-Next-UD-IQ4_XS": {
            "disposition": "CLOSE",
            "reason": (
                "85 GiB CPU-served role (GPU --n-cpu-moe 48 keeps all 48 MoE layers on CPU -> 0 GPU MoE calls). "
                "Even on GPU, C27 #35g-gpu lowquant_wpr intercepts IQ3_S/IQ4_XS (K=2560 >= 1024) before should_use_small_k, "
                "and iq_slow_other blocks fused small_k (mmvq.cu:2195). Shared Q8_0 K=2560 > 2048."
            ),
        },
        "DeepSeek-V4.1-Flash-1017-MXFP4": {
            "disposition": "CLOSE",
            "reason": (
                "467 GiB 9-shard CPU-only role (physically cannot load on 64 GiB MI210 -> 0 GPU calls). "
                "Structurally, MXFP4 K=5120 exceeds C27 exact-fit K=4096 (160 > 128 blocks) and is intercepted "
                "by #35g-gpu lowquant_wpr; shared Q8_0 K=5120 > 2048."
            ),
        },
        "Inkling-2-Mini-GSQ-RCO-IQ3_S": {
            "disposition": "CLOSE",
            "reason": (
                "Stores MoE experts as combined ffn_gate_up_exps [2304, 2304, 128] using GLU_SPLIT "
                "(src/models/inkling2.cpp:155,451-453), so MUL_MAT_ID+MUL_MAT_ID+GLU fusion structurally NEVER fires "
                "(0 calls at all widths); all expert quant types (IQ1_S..IQ3_S) are in iq_slow_other. "
                "DSpark Q8_0 has K=2304 > 2048 and drafts at block width N >= 6."
            ),
        },
    }

    payload: dict[str, Any] = {
        "schema": SHORT_ROW_SCHEMA,
        "task_id": "AK-SHORT-ROW-CENSUS",
        "handoff_row": "INF-06",
        "handoff_anchors": {
            "brief": str(SHORT_ROW_BRIEF_MD),
            "dive_33019": str(DIVE_33019_MD),
            "archived_box": "/workspace/handoffs/archived/2026-11-pre-reset/autokernel-loop.md#L5336-L5338",
            "prior_v10_c21_census": str(census_dir / "AK-SHORT-ROW-CENSUS.json"),
        },
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA,
        "zero_inference": True,
        "zero_compiles": True,
        "source_citations": citations,
        "pinned_durable_artifacts": pinned_artifacts,
        "pinned_trace_digests_by_logical_id": logical_trace_digests,
        "gguf_header_verification": gguf_headers,
        "wave64_exact_fit_k_thresholds": threshold_table,
        "later_c22_trace_verification": c22_traces,
        "model_width_matrix": model_width_matrix,
        "records": records,
        "mechanism_and_odd_tail_analysis": mechanism_comparison,
        "role_dispositions": role_dispositions,
        "overall_disposition": {
            "verdict": "CLOSE",
            "gpu_timing_warranted": False,
            "summary": (
                "CLOSE across all 5 fleet roles (27B, A3B, Q38FN, DS41, Inkling-2-Mini) on C27 unified (a57f61826). "
                "Zero GPU timing is warranted: 4 of 5 roles have 0 eligible fused small-K MMVQ calls structurally or "
                "in served recipes, and the sole remaining hit (A3B GPU shadow MTP draft layer 40, Q8_0 exact-fit K=2048) "
                "has a 0.190% routed / 0.293% combined decode ceiling (0.080-0.091% full request) on C22 MTP while "
                "running at 100% wave64 lane utilization at rpb=1 and near-zero upstream Q8_0 effect."
            ),
            "reopen_trigger": (
                "Re-open only if a served MI210 role runs plain ncols=1 decode on a non-Q8_0, non-lowquant-WPR quant "
                "(e.g. Q3_K/Q4_K) with separate ffn_gate/ffn_up tensors and K <= 2048 — and preserve CDNA2's "
                "converged_q4_K_dual plus MMID-Q8-N1-ODDM store and weight-load bounds."
            ),
        },
    }
    assert_json_clean(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sk2-output", type=Path, default=DEFAULT_SK2_OUTPUT)
    parser.add_argument("--short-row-output", type=Path, default=DEFAULT_SHORT_ROW_OUTPUT)
    parser.add_argument("--repo", type=Path, default=LLAMA_GIT_REPO)
    args = parser.parse_args(argv)

    sk2_payload = build_ak_mmq_sk2_census(repo=args.repo)
    short_row_payload = build_ak_short_row_census(repo=args.repo)

    args.sk2_output.parent.mkdir(parents=True, exist_ok=True)
    args.sk2_output.write_text(json.dumps(sk2_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    args.short_row_output.parent.mkdir(parents=True, exist_ok=True)
    args.short_row_output.write_text(
        json.dumps(short_row_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    print(
        f"Wrote {args.sk2_output} ({args.sk2_output.stat().st_size} B, sha256={file_sha256(args.sk2_output)})"
    )
    print(
        f"Wrote {args.short_row_output} ({args.short_row_output.stat().st_size} B, "
        f"sha256={file_sha256(args.short_row_output)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
