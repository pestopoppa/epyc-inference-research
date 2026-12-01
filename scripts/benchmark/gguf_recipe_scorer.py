#!/usr/bin/env python3
"""GGUF candidate quantization recipe scorer (INF-80 `GGUF-RECIPE-SCORER`, `intake-2730`).

Scores GGUF quantization candidates defined by a base quantization type, an optional
per-tensor type override map (`--tensor-type-file`, JSON, or YAML), and an optional
importance matrix (`--imatrix`):

1. **Byte-budget preflight BEFORE quantization**:
   - Parses the source GGUF v2/v3 header in pure Python (zero weight I/O) to obtain exact
     header/metadata bytes, alignment, tensor shapes, and baseline element counts.
   - Probes `llama-quantize --help` for `--dry-run` support.
   - When `--dry-run` is supported (verified on both C27 `10822` and frozen v10 `10303`),
     runs `llama-quantize --dry-run` to capture llama.cpp's exact resolved per-tensor types
     (including fallback rules & K-quant mixtures), then computes exact tensor payload and
     total GGUF file bytes from those resolved types + source header.
   - When `--dry-run` is unavailable (or `--preflight-mode header-only` is selected),
     applies the tensor-type override regex rules, output/embedding overrides, and
     dimension-divisibility fallbacks directly over the GGUF header to compute exact
     predicted bytes.
   - Rejects over-budget candidates (or candidates missing a required imatrix) cleanly
     BEFORE invoking actual quantization or perplexity.
2. **Quantization**:
   - Invokes `llama-quantize` with isolated sibling `LD_LIBRARY_PATH` (preventing cross-tree
     ggml linkage contamination), optional `taskset` CPU pinning, `--imatrix`, and
     generated canonical `--tensor-type-file`.
   - Verifies actual quantized GGUF header/file bytes post-quantization.
3. **Held-out KLD, Same-top-p, RMS Δp, 99th-percentile KLD, EAR, and optional Masked KLD**:
   - Invokes `llama-perplexity --kl-divergence --kl-divergence-base <base>` (with optional
     `--kld-mask` on C27 / NARIQ-KLD-MASK-1 builds) and parses full stdout/stderr metrics.
4. **Loop / truncation secondary gate (`scripts/benchmark/quant_loopchk.py`)**:
   - Integrates `evaluate_quant_loopchk` / `score_prompt_record` over either pre-captured
     generation records or live `llama-completion` generations against a frozen prompt set,
     emitting `looped`, `cut_off`, `wrong`, `ok`, and `verdict`.
5. **Structured output**:
   - Emits one strict-JSON (RFC 8259, zero NaN/Inf) row per candidate with `kld`,
     `same_top_p`, `ear`, `loopchk`, `bytes`, `budget_ok`, `recipe`, and SHA-256 provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

try:
    from scripts.benchmark import quant_loopchk as _quant_loopchk
except ImportError:
    try:
        import quant_loopchk as _quant_loopchk  # type: ignore[no-redef]
    except ImportError:
        _ql_path = Path(__file__).resolve().with_name("quant_loopchk.py")
        _ql_spec = importlib.util.spec_from_file_location("quant_loopchk", _ql_path)
        if _ql_spec is None or _ql_spec.loader is None:
            raise ImportError(f"Unable to load sibling quant_loopchk from {_ql_path}")
        _quant_loopchk = importlib.util.module_from_spec(_ql_spec)
        _ql_spec.loader.exec_module(_quant_loopchk)

SCHEMA_VERSION = "epyc.gguf_recipe_scorer.v1"

DEFAULT_C27_BIN_DIR = Path("/mnt/raid0/llm/kernels/builds/cpu-20261201-a57f61826-c27/bin")
DEFAULT_V10_BIN_DIR = Path("/mnt/raid0/llm/kernels/production/cpu")

# ---------------------------------------------------------------------------
# Authoritative GGML type traits (verified against C27 libggml-base.so.0.16.0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGMLTypeInfo:
    """Block-size and byte-size specification for a single GGML tensor type."""

    type_id: int
    name: str
    block_size: int
    type_size: int
    is_quantized: bool


_GGML_TYPE_LIST: tuple[GGMLTypeInfo, ...] = (
    GGMLTypeInfo(0, "f32", 1, 4, False),
    GGMLTypeInfo(1, "f16", 1, 2, False),
    GGMLTypeInfo(2, "q4_0", 32, 18, True),
    GGMLTypeInfo(3, "q4_1", 32, 20, True),
    GGMLTypeInfo(6, "q5_0", 32, 22, True),
    GGMLTypeInfo(7, "q5_1", 32, 24, True),
    GGMLTypeInfo(8, "q8_0", 32, 34, True),
    GGMLTypeInfo(9, "q8_1", 32, 36, True),
    GGMLTypeInfo(10, "q2_K", 256, 84, True),
    GGMLTypeInfo(11, "q3_K", 256, 110, True),
    GGMLTypeInfo(12, "q4_K", 256, 144, True),
    GGMLTypeInfo(13, "q5_K", 256, 176, True),
    GGMLTypeInfo(14, "q6_K", 256, 210, True),
    GGMLTypeInfo(15, "q8_K", 256, 292, True),
    GGMLTypeInfo(16, "iq2_xxs", 256, 66, True),
    GGMLTypeInfo(17, "iq2_xs", 256, 74, True),
    GGMLTypeInfo(18, "iq3_xxs", 256, 98, True),
    GGMLTypeInfo(19, "iq1_s", 256, 50, True),
    GGMLTypeInfo(20, "iq4_nl", 32, 18, True),
    GGMLTypeInfo(21, "iq3_s", 256, 110, True),
    GGMLTypeInfo(22, "iq2_s", 256, 82, True),
    GGMLTypeInfo(23, "iq4_xs", 256, 136, True),
    GGMLTypeInfo(24, "i8", 1, 1, False),
    GGMLTypeInfo(25, "i16", 1, 2, False),
    GGMLTypeInfo(26, "i32", 1, 4, False),
    GGMLTypeInfo(27, "i64", 1, 8, False),
    GGMLTypeInfo(28, "f64", 1, 8, False),
    GGMLTypeInfo(29, "iq1_m", 256, 56, True),
    GGMLTypeInfo(30, "bf16", 1, 2, False),
    GGMLTypeInfo(34, "tq1_0", 256, 54, True),
    GGMLTypeInfo(35, "tq2_0", 256, 66, True),
    GGMLTypeInfo(39, "mxfp4", 32, 17, True),
    GGMLTypeInfo(40, "nvfp4", 64, 36, True),
    GGMLTypeInfo(41, "q1_0", 128, 18, True),
    GGMLTypeInfo(42, "q2_0", 64, 18, True),
    GGMLTypeInfo(60, "exl3_1", 16, 2, True),
    GGMLTypeInfo(61, "exl3_2", 16, 4, True),
    GGMLTypeInfo(62, "exl3_3", 16, 6, True),
    GGMLTypeInfo(63, "exl3_4", 16, 8, True),
    GGMLTypeInfo(64, "exl3_5", 16, 10, True),
    GGMLTypeInfo(65, "exl3_6", 16, 12, True),
    GGMLTypeInfo(66, "exl3_7", 16, 14, True),
    GGMLTypeInfo(67, "exl3_8", 16, 16, True),
    GGMLTypeInfo(68, "exl3m_1", 16, 2, True),
    GGMLTypeInfo(69, "exl3m_2", 16, 4, True),
    GGMLTypeInfo(70, "exl3m_3", 16, 6, True),
    GGMLTypeInfo(71, "exl3m_4", 16, 8, True),
    GGMLTypeInfo(72, "exl3m_5", 16, 10, True),
    GGMLTypeInfo(73, "exl3m_6", 16, 12, True),
    GGMLTypeInfo(74, "exl3m_7", 16, 14, True),
    GGMLTypeInfo(75, "exl3m_8", 16, 16, True),
)

GGML_TYPES_BY_ID: dict[int, GGMLTypeInfo] = {t.type_id: t for t in _GGML_TYPE_LIST}
GGML_TYPES_BY_NAME: dict[str, GGMLTypeInfo] = {t.name.lower(): t for t in _GGML_TYPE_LIST}

# Primary default ggml_type for each llama-quantize ftype preset (used in header-only preflight)
FTYPE_DEFAULT_GGML_TYPE: dict[str, str] = {
    "F32": "f32",
    "F16": "f16",
    "BF16": "bf16",
    "Q1_0": "q1_0",
    "Q2_0": "q2_0",
    "Q4_0": "q4_0",
    "Q4_1": "q4_1",
    "MXFP4_MOE": "mxfp4",
    "Q5_0": "q5_0",
    "Q5_1": "q5_1",
    "Q8_0": "q8_0",
    "Q2_K": "q2_K",
    "Q2_K_S": "q2_K",
    "Q3_K": "q3_K",
    "Q3_K_S": "q3_K",
    "Q3_K_M": "q3_K",
    "Q3_K_L": "q3_K",
    "Q4_K": "q4_K",
    "Q4_K_S": "q4_K",
    "Q4_K_M": "q4_K",
    "Q5_K": "q5_K",
    "Q5_K_S": "q5_K",
    "Q5_K_M": "q5_K",
    "Q6_K": "q6_K",
    "IQ2_XXS": "iq2_xxs",
    "IQ2_XS": "iq2_xs",
    "IQ2_S": "iq2_s",
    "IQ2_M": "iq2_s",
    "IQ1_S": "iq1_s",
    "IQ1_M": "iq1_m",
    "IQ3_XXS": "iq3_xxs",
    "IQ3_XS": "iq3_s",
    "IQ3_S": "iq3_s",
    "IQ3_M": "iq3_s",
    "IQ4_NL": "iq4_nl",
    "IQ4_XS": "iq4_xs",
    "TQ1_0": "tq1_0",
    "TQ2_0": "tq2_0",
    "COPY": "COPY",
}

# IQK CPU fast-path types (per AGENTS.md / v10+C27 iqk coverage; IQ1 remains stubbed)
IQK_FAST_PATH_TYPES: frozenset[str] = frozenset(
    {
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q8_0",
        "q2_K",
        "q3_K",
        "q4_K",
        "q5_K",
        "q6_K",
        "iq2_xxs",
        "iq2_xs",
        "iq2_s",
        "iq3_xxs",
        "iq3_s",
        "iq4_nl",
        "iq4_xs",
        "f16",
        "bf16",
        "f32",
    }
)


def normalize_ggml_type(name: str) -> GGMLTypeInfo:
    """Resolve and validate a GGML type name (case-insensitive), returning its canonical info."""
    key = name.strip().lower()
    if key not in GGML_TYPES_BY_NAME:
        raise ValueError(f"Unsupported or unknown ggml_type: {name!r}")
    return GGML_TYPES_BY_NAME[key]


def align_up(offset: int, alignment: int) -> int:
    """Round `offset` up to the next multiple of `alignment`."""
    if alignment <= 1:
        return int(offset)
    return ((int(offset) + alignment - 1) // alignment) * alignment


def compute_tensor_nbytes(dims: Sequence[int], ggml_type: str | GGMLTypeInfo) -> int:
    """Compute exact GGML tensor payload bytes for shape `dims` (`ne[0..3]`) and `ggml_type`."""
    if not dims:
        raise ValueError("Tensor dims must be non-empty")
    info = ggml_type if isinstance(ggml_type, GGMLTypeInfo) else normalize_ggml_type(ggml_type)
    ne0 = int(dims[0])
    if ne0 <= 0:
        raise ValueError(f"Invalid ne[0]={ne0} in dims={tuple(dims)}")
    if ne0 % info.block_size != 0:
        raise ValueError(
            f"ne[0]={ne0} is not divisible by block_size={info.block_size} for ggml_type={info.name}"
        )
    n_rows = 1
    for d in dims[1:]:
        di = int(d)
        if di <= 0:
            raise ValueError(f"Invalid dim={di} in dims={tuple(dims)}")
        n_rows *= di
    return (ne0 // info.block_size) * info.type_size * n_rows


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 header parser (zero weight I/O)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGUFTensorSpec:
    """Metadata for one tensor parsed from a GGUF v2/v3 header."""

    name: str
    dims: tuple[int, ...]
    ggml_type_id: int
    ggml_type_name: str
    offset: int
    n_elements: int
    n_bytes: int


@dataclass(frozen=True)
class GGUFHeaderInfo:
    """Exact GGUF v2/v3 file layout parsed solely from the file header."""

    path: str
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    architecture: str | None
    header_bytes: int
    tensor_data_bytes: int
    file_bytes: int
    total_elements: int
    tensors: tuple[GGUFTensorSpec, ...]


def _read_exact(fh: Any, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF in GGUF header: wanted {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(fh: Any) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
    if slen > 64 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {slen}")
    return _read_exact(fh, slen).decode("utf-8", errors="replace")


def _read_gguf_value(fh: Any, vtype: int, *, capture: bool = False) -> Any:
    if vtype == 0:  # UINT8
        return struct.unpack("<B", _read_exact(fh, 1))[0]
    if vtype == 1:  # INT8
        return struct.unpack("<b", _read_exact(fh, 1))[0]
    if vtype == 2:  # UINT16
        return struct.unpack("<H", _read_exact(fh, 2))[0]
    if vtype == 3:  # INT16
        return struct.unpack("<h", _read_exact(fh, 2))[0]
    if vtype == 4:  # UINT32
        return struct.unpack("<I", _read_exact(fh, 4))[0]
    if vtype == 5:  # INT32
        return struct.unpack("<i", _read_exact(fh, 4))[0]
    if vtype == 6:  # FLOAT32
        return struct.unpack("<f", _read_exact(fh, 4))[0]
    if vtype == 7:  # BOOL
        return bool(struct.unpack("<B", _read_exact(fh, 1))[0])
    if vtype == 8:  # STRING
        return _read_gguf_string(fh)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if not capture and elem_type in scalar_sizes:
            fh.seek(count * scalar_sizes[elem_type], os.SEEK_CUR)
            return None
        out = [] if capture else None
        for _ in range(count):
            val = _read_gguf_value(fh, elem_type, capture=capture)
            if capture and out is not None:
                out.append(val)
        return out
    if vtype == 10:  # UINT64
        return struct.unpack("<Q", _read_exact(fh, 8))[0]
    if vtype == 11:  # INT64
        return struct.unpack("<q", _read_exact(fh, 8))[0]
    if vtype == 12:  # FLOAT64
        return struct.unpack("<d", _read_exact(fh, 8))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_v3_header(path: Path | str) -> GGUFHeaderInfo:
    """Parse GGUF v2/v3 header and tensor table without reading tensor weights."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {p}")
    file_bytes = p.stat().st_size

    with p.open("rb") as fh:
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", _read_exact(fh, 24))
        if magic != b"GGUF":
            raise ValueError(f"{p}: invalid GGUF magic {magic!r}")
        if version not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")

        alignment = 32
        architecture: str | None = None
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            want = key in ("general.alignment", "general.architecture")
            val = _read_gguf_value(fh, vtype, capture=want)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = int(val)
            elif key == "general.architecture" and isinstance(val, str):
                architecture = val

        tensors: list[GGUFTensorSpec] = []
        total_elements = 0
        for _ in range(tensor_count):
            name = _read_gguf_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims == 0 or n_dims > 8:
                raise ValueError(f"{p}: tensor {name!r} has invalid n_dims={n_dims}")
            dims = tuple(int(d) for d in struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            if type_id not in GGML_TYPES_BY_ID:
                raise ValueError(f"{p}: tensor {name!r} has unsupported ggml_type id={type_id}")
            tinfo = GGML_TYPES_BY_ID[type_id]
            n_el = math.prod(dims)
            n_bytes = compute_tensor_nbytes(dims, tinfo)
            total_elements += n_el
            tensors.append(
                GGUFTensorSpec(
                    name=name,
                    dims=dims,
                    ggml_type_id=type_id,
                    ggml_type_name=tinfo.name,
                    offset=int(offset),
                    n_elements=n_el,
                    n_bytes=n_bytes,
                )
            )

        header_end = fh.tell()
        header_bytes = align_up(header_end, alignment)

    tensor_data_bytes = max(0, file_bytes - header_bytes)
    return GGUFHeaderInfo(
        path=str(p),
        version=int(version),
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        alignment=alignment,
        architecture=architecture,
        header_bytes=header_bytes,
        tensor_data_bytes=tensor_data_bytes,
        file_bytes=file_bytes,
        total_elements=total_elements,
        tensors=tuple(tensors),
    )


# ---------------------------------------------------------------------------
# Tensor-type map & CandidateRecipe parsing + SHA-256 provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorTypeRule:
    """One `pattern=ggml_type` override rule matching llama-quantize `--tensor-type`."""

    pattern: str
    ggml_type: str

    def format_cli_token(self) -> str:
        return f"{self.pattern}={self.ggml_type}"


@dataclass(frozen=True)
class CandidateRecipe:
    """Structured GGUF quantization candidate specification."""

    candidate_id: str
    base_type: str
    tensor_type_map: tuple[TensorTypeRule, ...] = ()
    imatrix_path: Path | None = None
    output_tensor_type: str | None = None
    token_embedding_type: str | None = None
    pure: bool = False
    leave_output_tensor: bool = False
    allow_requantize: bool = False
    include_weights: tuple[str, ...] = ()
    exclude_weights: tuple[str, ...] = ()
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "base_type": self.base_type,
            "tensor_type_map": [
                {"pattern": r.pattern, "ggml_type": r.ggml_type}
                for r in self.tensor_type_map
            ],
            "imatrix_path": str(self.imatrix_path) if self.imatrix_path is not None else None,
            "output_tensor_type": self.output_tensor_type,
            "token_embedding_type": self.token_embedding_type,
            "pure": self.pure,
            "leave_output_tensor": self.leave_output_tensor,
            "allow_requantize": self.allow_requantize,
            "include_weights": list(self.include_weights),
            "exclude_weights": list(self.exclude_weights),
        }


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB reads."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    """Compute deterministic SHA-256 over canonical UTF-8 JSON representation."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def parse_tensor_type_token(token: str) -> TensorTypeRule:
    """Parse one `pattern=ggml_type` token with strict validation."""
    raw = token.strip()
    if "=" not in raw:
        raise ValueError(f"Malformed tensor-type entry (missing '='): {token!r}")
    pat, qtype_raw = raw.split("=", 1)
    pat = pat.strip()
    qtype_raw = qtype_raw.strip()
    if not pat:
        raise ValueError(f"Missing tensor pattern in entry: {token!r}")
    if not qtype_raw:
        raise ValueError(f"Missing ggml_type in entry: {token!r}")
    try:
        re.compile(pat)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pat!r} in tensor-type entry: {exc}") from exc
    info = normalize_ggml_type(qtype_raw)
    return TensorTypeRule(pattern=pat, ggml_type=info.name)


def parse_tensor_type_map_obj(obj: Any) -> tuple[TensorTypeRule, ...]:
    """Convert a parsed JSON/YAML dict or list into validated `TensorTypeRule` entries."""
    rules: list[TensorTypeRule] = []
    if obj is None:
        return ()
    if isinstance(obj, Mapping):
        for pat, qtype in obj.items():
            if not isinstance(pat, str) or not isinstance(qtype, str):
                raise ValueError(
                    f"tensor_type_map dict keys/values must be strings, got ({pat!r}, {qtype!r})"
                )
            rules.append(parse_tensor_type_token(f"{pat}={qtype}"))
        return tuple(rules)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, item in enumerate(obj):
            if isinstance(item, str):
                rules.append(parse_tensor_type_token(item))
            elif isinstance(item, Mapping):
                pat = item.get("pattern") or item.get("tensor") or item.get("name")
                qtype = item.get("ggml_type") or item.get("type")
                if not isinstance(pat, str) or not isinstance(qtype, str):
                    raise ValueError(
                        f"tensor_type_map[{idx}]: expected pattern/type strings, got {item!r}"
                    )
                rules.append(parse_tensor_type_token(f"{pat}={qtype}"))
            else:
                raise ValueError(f"tensor_type_map[{idx}]: unsupported entry {item!r}")
        return tuple(rules)
    raise ValueError(f"Unsupported tensor_type_map object type: {type(obj).__name__}")


def parse_tensor_type_file(path: Path | str) -> tuple[TensorTypeRule, ...]:
    """Parse a tensor-type map from llama-quantize text format, JSON, or YAML."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tensor-type map file not found: {p}")
    raw = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".json":
        data = json.loads(raw)
        if isinstance(data, dict) and any(
            k in data for k in ("tensor_types", "tensor_type_map", "rules")
        ):
            sub = data.get("tensor_types") or data.get("tensor_type_map") or data.get("rules")
            return parse_tensor_type_map_obj(sub)
        return parse_tensor_type_map_obj(data)

    if suffix in (".yaml", ".yml"):
        data = yaml.safe_load(raw)
        if isinstance(data, dict) and any(
            k in data for k in ("tensor_types", "tensor_type_map", "rules")
        ):
            sub = data.get("tensor_types") or data.get("tensor_type_map") or data.get("rules")
            return parse_tensor_type_map_obj(sub)
        return parse_tensor_type_map_obj(data)

    # Plain llama-quantize --tensor-type-file syntax: whitespace/newline separated `pat=type`
    # Strip `# ...` full-line or trailing comments cleanly.
    rules: list[TensorTypeRule] = []
    for line in raw.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        for tok in clean.split():
            rules.append(parse_tensor_type_token(tok))
    return tuple(rules)


def write_llama_tensor_type_file(rules: Sequence[TensorTypeRule], out_path: Path | str) -> Path:
    """Write canonical `pattern=ggml_type` lines accepted by `llama-quantize --tensor-type-file`."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [r.format_cli_token() for r in rules]
    p.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return p


def _normalize_optional_ggml_type(val: str | None) -> str | None:
    if val is None or not str(val).strip():
        return None
    return normalize_ggml_type(str(val)).name


def _validate_base_type(base_type: str) -> str:
    bt = base_type.strip().upper()
    if not bt:
        raise ValueError("base_type must be non-empty")
    if bt not in FTYPE_DEFAULT_GGML_TYPE:
        # Also accept exact ggml_type names in uppercase
        if bt.lower() not in GGML_TYPES_BY_NAME:
            raise ValueError(f"Unsupported llama-quantize base_type: {base_type!r}")
    return bt


def build_candidate_recipe(
    *,
    candidate_id: str,
    base_type: str,
    tensor_type_file: Path | str | None = None,
    tensor_types: Sequence[str] | Mapping[str, str] | None = None,
    imatrix_path: Path | str | None = None,
    output_tensor_type: str | None = None,
    token_embedding_type: str | None = None,
    pure: bool = False,
    leave_output_tensor: bool = False,
    allow_requantize: bool = False,
    include_weights: Sequence[str] = (),
    exclude_weights: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> CandidateRecipe:
    """Construct a validated `CandidateRecipe` from CLI args or structured spec."""
    cid = str(candidate_id).strip()
    if not cid:
        raise ValueError("candidate_id must be non-empty")
    bt = _validate_base_type(base_type)

    if include_weights and exclude_weights:
        raise ValueError("--include-weights and --exclude-weights cannot be used together")

    rules: list[TensorTypeRule] = []
    src_path: Path | None = None
    if tensor_type_file is not None:
        src_path = Path(tensor_type_file)
        rules.extend(parse_tensor_type_file(src_path))
    if tensor_types is not None:
        rules.extend(parse_tensor_type_map_obj(tensor_types))

    im_path = Path(imatrix_path) if imatrix_path is not None and str(imatrix_path).strip() else None
    return CandidateRecipe(
        candidate_id=cid,
        base_type=bt,
        tensor_type_map=tuple(rules),
        imatrix_path=im_path,
        output_tensor_type=_normalize_optional_ggml_type(output_tensor_type),
        token_embedding_type=_normalize_optional_ggml_type(token_embedding_type),
        pure=bool(pure),
        leave_output_tensor=bool(leave_output_tensor),
        allow_requantize=bool(allow_requantize),
        include_weights=tuple(str(x) for x in include_weights),
        exclude_weights=tuple(str(x) for x in exclude_weights),
        source_path=src_path,
        metadata=dict(metadata) if metadata else {},
    )


def load_candidate_recipes(path: Path | str) -> list[CandidateRecipe]:
    """Load one or more candidate recipes from a JSON or YAML specification file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Candidates file not found: {p}")
    raw = p.read_text(encoding="utf-8")
    data = yaml.safe_load(raw) if p.suffix.lower() in (".yaml", ".yml") else json.loads(raw)

    if isinstance(data, dict) and isinstance(data.get("candidates"), list):
        items = data["candidates"]
    elif isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = [data]
    else:
        raise ValueError(f"{p}: expected candidate dict, list, or object with 'candidates' list")

    recipes: list[CandidateRecipe] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{p}: candidates[{idx}] must be an object")
        cid = str(item.get("candidate_id") or item.get("id") or item.get("name") or f"cand_{idx}")
        if cid in seen_ids:
            raise ValueError(f"{p}: duplicate candidate_id {cid!r}")
        seen_ids.add(cid)

        tt_file = item.get("tensor_type_file")
        if tt_file is not None and not Path(tt_file).is_absolute():
            rel = p.parent / str(tt_file)
            if rel.is_file():
                tt_file = str(rel)

        im_path = item.get("imatrix") or item.get("imatrix_path")
        if im_path is not None and not Path(im_path).is_absolute():
            rel_im = p.parent / str(im_path)
            if rel_im.is_file():
                im_path = str(rel_im)

        recipes.append(
            build_candidate_recipe(
                candidate_id=cid,
                base_type=str(item.get("base_type") or item.get("ftype") or "Q4_K_M"),
                tensor_type_file=tt_file,
                tensor_types=item.get("tensor_types") or item.get("tensor_type_map"),
                imatrix_path=im_path,
                output_tensor_type=item.get("output_tensor_type"),
                token_embedding_type=item.get("token_embedding_type"),
                pure=bool(item.get("pure", False)),
                leave_output_tensor=bool(item.get("leave_output_tensor", False)),
                allow_requantize=bool(item.get("allow_requantize", False)),
                include_weights=item.get("include_weights") or (),
                exclude_weights=item.get("exclude_weights") or (),
                metadata=item.get("metadata") if isinstance(item.get("metadata"), Mapping) else None,
            )
        )
    return recipes


# ---------------------------------------------------------------------------
# Subprocess environment (`LD_LIBRARY_PATH` isolation) & binary probing
# ---------------------------------------------------------------------------


def build_subprocess_env(
    binary_path: Path | str,
    extra_lib_dirs: Sequence[Path | str] = (),
) -> dict[str, str]:
    """Construct subprocess env pinning `LD_LIBRARY_PATH` to the binary's own sibling libraries."""
    bpath = Path(binary_path).resolve()
    lib_dirs: list[str] = [str(bpath.parent)]
    sibling_lib = bpath.parent.parent / "lib"
    if sibling_lib.is_dir():
        lib_dirs.append(str(sibling_lib))
    for d in extra_lib_dirs:
        ds = str(Path(d).resolve())
        if ds not in lib_dirs:
            lib_dirs.append(ds)

    env = os.environ.copy()
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.extend(p for p in existing.split(":") if p and p not in lib_dirs)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def _wrap_with_cpu_affinity(cmd: Sequence[str], cpu_affinity: str | None) -> list[str]:
    if cpu_affinity and cpu_affinity.strip():
        taskset = shutil.which("taskset") or "taskset"
        return [taskset, "-c", cpu_affinity.strip(), *cmd]
    return list(cmd)


@dataclass(frozen=True)
class BinaryCapabilities:
    """Probed CLI capabilities and content provenance for quantize/perplexity binaries."""

    quantize_bin: str
    quantize_sha256: str | None
    quantize_supports_dry_run: bool
    quantize_supports_tensor_type_file: bool
    quantize_supports_imatrix: bool
    perplexity_bin: str | None
    perplexity_sha256: str | None
    perplexity_supports_kl_divergence: bool
    perplexity_supports_kld_mask: bool
    perplexity_supports_ear: bool
    completion_bin: str | None


def _binary_or_sibling_contains(binary_path: Path, needles: Sequence[bytes]) -> bool:
    candidates = [binary_path]
    impl_so = binary_path.parent / f"lib{binary_path.name}-impl.so"
    if impl_so.is_file():
        candidates.append(impl_so)
    for cand in candidates:
        try:
            data = cand.read_bytes()
        except OSError:
            continue
        if any(needle in data for needle in needles):
            return True
    return False


def probe_binary_capabilities(
    quantize_bin: Path | str,
    perplexity_bin: Path | str | None = None,
    completion_bin: Path | str | None = None,
) -> BinaryCapabilities:
    """Inspect `--help` outputs and sibling libs to detect supported flags cleanly."""
    qpath = Path(quantize_bin)
    if not qpath.is_file():
        raise FileNotFoundError(f"llama-quantize binary not found: {qpath}")

    q_res = subprocess.run(
        [str(qpath), "--help"],
        env=build_subprocess_env(qpath),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    q_help = (q_res.stdout or "") + "\n" + (q_res.stderr or "")
    q_dry_run = "--dry-run" in q_help
    q_ttf = "--tensor-type-file" in q_help
    q_imat = "--imatrix" in q_help

    p_str: str | None = None
    p_sha: str | None = None
    p_kld = False
    p_mask = False
    p_ear = False
    if perplexity_bin is not None:
        ppath = Path(perplexity_bin)
        if not ppath.is_file():
            raise FileNotFoundError(f"llama-perplexity binary not found: {ppath}")
        p_str = str(ppath)
        p_sha = sha256_file(ppath)
        p_res = subprocess.run(
            [str(ppath), "--help"],
            env=build_subprocess_env(ppath),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        p_help = (p_res.stdout or "") + "\n" + (p_res.stderr or "")
        p_kld = "--kl-divergence" in p_help and "--kl-divergence-base" in p_help
        p_mask = "--kld-mask" in p_help or "--kl-divergence-mask" in p_help
        p_ear = _binary_or_sibling_contains(
            ppath, (b"EAR full vocab", b"====== EAR statistics ======")
        )

    c_str: str | None = None
    if completion_bin is not None:
        cpath = Path(completion_bin)
        if cpath.is_file():
            c_str = str(cpath)

    return BinaryCapabilities(
        quantize_bin=str(qpath),
        quantize_sha256=sha256_file(qpath),
        quantize_supports_dry_run=q_dry_run,
        quantize_supports_tensor_type_file=q_ttf,
        quantize_supports_imatrix=q_imat,
        perplexity_bin=p_str,
        perplexity_sha256=p_sha,
        perplexity_supports_kl_divergence=p_kld,
        perplexity_supports_kld_mask=p_mask,
        perplexity_supports_ear=p_ear,
        completion_bin=c_str,
    )


# ---------------------------------------------------------------------------
# Byte-budget preflight: llama-quantize --dry-run + GGUF v3 header estimator
# ---------------------------------------------------------------------------

_DRY_RUN_TENSOR_RE = re.compile(
    r"^\[\s*(\d+)\s*/\s*(\d+)\]\s+(\S+)\s+-\s+\[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\],\s*"
    r"type\s*=\s*([^\s,]+),\s*(?:converting to\s+([^\s.]+)\s*\.\.\s*)?size\s*=\s*"
    r"([0-9.]+)\s*MiB(?:\s*->\s*([0-9.]+)\s*MiB(?:\s*\(([^\s)]+)\))?)?",
    re.MULTILINE,
)
_MODEL_SIZE_RE = re.compile(
    r"model size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*([0-9.]+)\s*BPW\s*\)", re.IGNORECASE
)
_QUANT_SIZE_RE = re.compile(
    r"quant size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*([0-9.]+)\s*BPW\s*\)", re.IGNORECASE
)
_FALLBACK_WARN_RE = re.compile(
    r"WARNING:\s*(\d+)\s+of\s+(\d+)\s+tensor\(s\)\s+required fallback quantization",
    re.IGNORECASE,
)


def parse_quantize_dry_run_output(output: str) -> dict[str, Any]:
    """Parse `llama-quantize --dry-run` stdout/stderr into resolved types and summary metrics."""
    resolved_types: dict[str, str] = {}
    tensor_dims: dict[str, tuple[int, int, int, int]] = {}
    type_histogram: dict[str, int] = {}

    for m in _DRY_RUN_TENSOR_RE.finditer(output):
        tname = m.group(3)
        dims = (int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7)))
        orig_type = m.group(8)
        conv_type = m.group(9)
        paren_type = m.group(12)
        final_raw = paren_type or conv_type or orig_type
        final_type = normalize_ggml_type(final_raw).name
        resolved_types[tname] = final_type
        tensor_dims[tname] = dims
        type_histogram[final_type] = type_histogram.get(final_type, 0) + 1

    model_m = _MODEL_SIZE_RE.search(output)
    quant_m = _QUANT_SIZE_RE.search(output)
    fb_m = _FALLBACK_WARN_RE.search(output)

    model_size_mib = float(model_m.group(1)) if model_m else None
    model_bpw = float(model_m.group(2)) if model_m else None
    quant_size_mib = float(quant_m.group(1)) if quant_m else None
    quant_bpw = float(quant_m.group(2)) if quant_m else None
    fallback_count = int(fb_m.group(1)) if fb_m else 0
    total_tensors_reported = int(fb_m.group(2)) if fb_m else len(resolved_types)
    requires_imatrix = "will require an imatrix" in output.lower()

    return {
        "parsed": quant_size_mib is not None or bool(resolved_types),
        "model_size_mib": model_size_mib,
        "model_bpw": model_bpw,
        "quant_size_mib": quant_size_mib,
        "quant_bpw": quant_bpw,
        "quant_size_bytes_approx": (
            int(round(quant_size_mib * 1024.0 * 1024.0)) if quant_size_mib is not None else None
        ),
        "fallback_tensor_count": fallback_count,
        "total_tensor_count": total_tensors_reported,
        "requires_imatrix_warning": requires_imatrix,
        "resolved_tensor_types": resolved_types,
        "type_histogram": dict(sorted(type_histogram.items())),
    }


def _tensor_allows_quantization(tensor: GGUFTensorSpec, recipe: CandidateRecipe) -> bool:
    """Mirror `tensor_allows_quantization` in `src/llama-quant.cpp` for header-only preflight."""
    if recipe.base_type == "COPY":
        return False
    if len(tensor.dims) < 2:
        return False
    name = tensor.name
    if not name.endswith("weight"):
        return False
    if "_norm.weight" in name:
        return False
    if recipe.leave_output_tensor and name == "output.weight":
        return False
    if "ffn_gate_inp.weight" in name or "ffn_gate_tid2eid.weight" in name:
        return False
    if "altup" in name or "laurel" in name:
        return False
    return True


def _resolve_fallback_type(dims: Sequence[int], target_type: str) -> tuple[str, bool]:
    """Mirror llama.cpp dimension-divisibility fallback when `ne[0] % block_size != 0`."""
    info = normalize_ggml_type(target_type)
    ne0 = int(dims[0])
    if ne0 % info.block_size == 0:
        return info.name, False
    for cand in ("q5_0", "q8_0", "f16"):
        cinfo = GGML_TYPES_BY_NAME[cand]
        if ne0 % cinfo.block_size == 0:
            return cinfo.name, True
    return "f32", True


def resolve_header_tensor_types(
    header: GGUFHeaderInfo, recipe: CandidateRecipe
) -> tuple[dict[str, str], int]:
    """Predict per-tensor target GGML types purely from a GGUF v3 header + `CandidateRecipe`."""
    default_type_name = FTYPE_DEFAULT_GGML_TYPE.get(recipe.base_type, recipe.base_type.lower())
    compiled_rules = [
        (re.compile(r.pattern, re.IGNORECASE), normalize_ggml_type(r.ggml_type).name)
        for r in recipe.tensor_type_map
    ]

    resolved: dict[str, str] = {}
    fallback_count = 0

    for tensor in header.tensors:
        if not _tensor_allows_quantization(tensor, recipe):
            resolved[tensor.name] = tensor.ggml_type_name
            continue

        if recipe.token_embedding_type is not None and tensor.name == "token_embd.weight":
            chosen = recipe.token_embedding_type
        elif recipe.output_tensor_type is not None and tensor.name == "output.weight":
            chosen = recipe.output_tensor_type
        else:
            chosen = (
                tensor.ggml_type_name
                if default_type_name == "COPY"
                else normalize_ggml_type(default_type_name).name
            )
            for regex, override_type in compiled_rules:
                if regex.search(tensor.name):
                    chosen = override_type
                    break

        final_type, did_fb = _resolve_fallback_type(tensor.dims, chosen)
        if did_fb:
            fallback_count += 1
        resolved[tensor.name] = final_type

    return resolved, fallback_count


def estimate_gguf_bytes_from_header(
    header: GGUFHeaderInfo,
    recipe: CandidateRecipe,
    *,
    resolved_types: Mapping[str, str] | None = None,
    imatrix_kv_overhead_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute exact predicted tensor payload and GGUF file bytes from header + target types."""
    if resolved_types is not None:
        final_types: dict[str, str] = {}
        fallback_count = 0
        for tensor in header.tensors:
            raw_t = resolved_types.get(tensor.name, tensor.ggml_type_name)
            norm_t, did_fb = _resolve_fallback_type(tensor.dims, raw_t)
            if did_fb:
                fallback_count += 1
            final_types[tensor.name] = norm_t
        source = "dry_run_resolved_plus_gguf_header"
    else:
        final_types, fallback_count = resolve_header_tensor_types(header, recipe)
        source = "gguf_v3_header_exact"

    exact_tensor_bytes = 0
    aligned_tensor_bytes = 0
    type_histogram: dict[str, int] = {}
    for tensor in header.tensors:
        tt = final_types[tensor.name]
        nbytes = compute_tensor_nbytes(tensor.dims, tt)
        exact_tensor_bytes += nbytes
        aligned_tensor_bytes += align_up(nbytes, header.alignment)
        type_histogram[tt] = type_histogram.get(tt, 0) + 1

    # Estimate extra KV header bytes added by llama-quantize when imatrix metadata is recorded.
    if imatrix_kv_overhead_bytes is None:
        kv_extra = 0
        if recipe.imatrix_path is not None:
            # 4 KV keys: quantize.imatrix.{file,dataset,entries_count,chunks_count} (~256-384 B)
            kv_extra = align_up(len(str(recipe.imatrix_path)) + 220, header.alignment)
    else:
        kv_extra = align_up(max(0, int(imatrix_kv_overhead_bytes)), header.alignment)

    predicted_header_bytes = header.header_bytes + kv_extra
    predicted_file_bytes = predicted_header_bytes + aligned_tensor_bytes
    predicted_bpw = (
        round((8.0 * exact_tensor_bytes) / header.total_elements, 4)
        if header.total_elements > 0
        else 0.0
    )

    return {
        "estimation_source": source,
        "source_header_bytes": header.header_bytes,
        "estimated_header_bytes": predicted_header_bytes,
        "alignment": header.alignment,
        "predicted_tensor_bytes": exact_tensor_bytes,
        "predicted_aligned_tensor_bytes": aligned_tensor_bytes,
        "predicted_file_bytes": predicted_file_bytes,
        "predicted_tensor_mib": round(exact_tensor_bytes / (1024.0 * 1024.0), 4),
        "predicted_file_mib": round(predicted_file_bytes / (1024.0 * 1024.0), 4),
        "predicted_bpw": predicted_bpw,
        "fallback_tensor_count": fallback_count,
        "distinct_types": sorted(type_histogram.keys()),
        "type_histogram": dict(sorted(type_histogram.items())),
        "all_iqk_fast_path": all(t in IQK_FAST_PATH_TYPES for t in type_histogram),
    }


def build_quantize_cmd(
    *,
    quantize_bin: Path | str,
    source_model: Path | str,
    recipe: CandidateRecipe,
    output_model: Path | str | None,
    tensor_type_file_path: Path | None,
    dry_run: bool,
    threads: int | None = None,
    cpu_affinity: str | None = None,
) -> list[str]:
    """Build exact `llama-quantize` command line for `--dry-run` or real quantization."""
    cmd: list[str] = [str(quantize_bin)]
    if recipe.allow_requantize:
        cmd.append("--allow-requantize")
    if recipe.leave_output_tensor:
        cmd.append("--leave-output-tensor")
    if recipe.pure:
        cmd.append("--pure")
    if recipe.imatrix_path is not None:
        cmd.extend(["--imatrix", str(recipe.imatrix_path)])
    for inc in recipe.include_weights:
        cmd.extend(["--include-weights", inc])
    for exc in recipe.exclude_weights:
        cmd.extend(["--exclude-weights", exc])
    if recipe.output_tensor_type is not None:
        cmd.extend(["--output-tensor-type", recipe.output_tensor_type])
    if recipe.token_embedding_type is not None:
        cmd.extend(["--token-embedding-type", recipe.token_embedding_type])
    if tensor_type_file_path is not None:
        cmd.extend(["--tensor-type-file", str(tensor_type_file_path)])
    if dry_run:
        cmd.append("--dry-run")
        cmd.extend([str(source_model), recipe.base_type])
    else:
        if output_model is None:
            raise ValueError("output_model is required when dry_run=False")
        cmd.extend([str(source_model), str(output_model), recipe.base_type])
        if threads is not None and threads > 0:
            cmd.append(str(int(threads)))
    return _wrap_with_cpu_affinity(cmd, cpu_affinity)


def run_byte_budget_preflight(
    *,
    source_header: GGUFHeaderInfo,
    recipe: CandidateRecipe,
    budget_bytes: int | None,
    budget_tolerance_pct: float = 0.0,
    min_budget_bytes: int | None = None,
    budget_basis: str = "file",
    capabilities: BinaryCapabilities | None = None,
    tensor_type_file_path: Path | None = None,
    preflight_mode: str = "auto",
    cpu_affinity: str | None = None,
) -> dict[str, Any]:
    """Run pre-quantization byte-budget verification (`--dry-run` when available + GGUF header)."""
    if budget_basis not in ("file", "tensor_data"):
        raise ValueError(f"budget_basis must be 'file' or 'tensor_data', got {budget_basis!r}")
    if preflight_mode not in ("auto", "dry_run", "header_only"):
        raise ValueError(
            f"preflight_mode must be 'auto', 'dry_run', or 'header_only', got {preflight_mode!r}"
        )
    if budget_tolerance_pct < 0.0:
        raise ValueError(f"budget_tolerance_pct must be >= 0, got {budget_tolerance_pct}")

    use_dry_run = (
        preflight_mode != "header_only"
        and capabilities is not None
        and capabilities.quantize_supports_dry_run
    )
    if preflight_mode == "dry_run" and not use_dry_run:
        raise RuntimeError(
            "preflight_mode='dry_run' requested, but llama-quantize does not advertise --dry-run"
        )

    dry_run_parsed: dict[str, Any] | None = None
    dry_run_rc: int | None = None
    dry_run_wall_sec: float | None = None
    dry_run_cmd: list[str] | None = None

    if use_dry_run and capabilities is not None:
        dry_run_cmd = build_quantize_cmd(
            quantize_bin=capabilities.quantize_bin,
            source_model=source_header.path,
            recipe=recipe,
            output_model=None,
            tensor_type_file_path=tensor_type_file_path,
            dry_run=True,
            cpu_affinity=cpu_affinity,
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            dry_run_cmd,
            env=build_subprocess_env(capabilities.quantize_bin),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        dry_run_wall_sec = round(time.monotonic() - t0, 4)
        dry_run_rc = int(proc.returncode)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if dry_run_rc != 0:
            raise RuntimeError(
                f"llama-quantize --dry-run failed (rc={dry_run_rc}) for {recipe.candidate_id}: "
                f"{combined.strip()[-600:]}"
            )
        dry_run_parsed = parse_quantize_dry_run_output(combined)
        if not dry_run_parsed["parsed"]:
            raise RuntimeError(
                f"Unable to parse llama-quantize --dry-run output for {recipe.candidate_id}"
            )

    header_est = estimate_gguf_bytes_from_header(
        source_header,
        recipe,
        resolved_types=(
            dry_run_parsed["resolved_tensor_types"]
            if dry_run_parsed is not None and dry_run_parsed["resolved_tensor_types"]
            else None
        ),
    )

    checked_bytes = (
        header_est["predicted_file_bytes"]
        if budget_basis == "file"
        else header_est["predicted_tensor_bytes"]
    )
    max_budget_bytes = (
        int(math.floor(budget_bytes * (1.0 + budget_tolerance_pct / 100.0)))
        if budget_bytes is not None
        else None
    )

    budget_ok = True
    rejection_reason: str | None = None
    if max_budget_bytes is not None and checked_bytes > max_budget_bytes:
        budget_ok = False
        rejection_reason = (
            f"predicted_{budget_basis}_bytes={checked_bytes} exceeds "
            f"max_budget_bytes={max_budget_bytes} "
            f"(budget={budget_bytes}, tolerance={budget_tolerance_pct:.2f}%)"
        )
    elif min_budget_bytes is not None and checked_bytes < min_budget_bytes:
        budget_ok = False
        rejection_reason = (
            f"predicted_{budget_basis}_bytes={checked_bytes} below "
            f"min_budget_bytes={min_budget_bytes}"
        )

    requires_imatrix_missing = bool(
        dry_run_parsed is not None
        and dry_run_parsed["requires_imatrix_warning"]
        and recipe.imatrix_path is None
    )
    if requires_imatrix_missing and rejection_reason is None:
        rejection_reason = "llama-quantize --dry-run reports imatrix is required, but none provided"

    delta_bytes = (checked_bytes - budget_bytes) if budget_bytes is not None else None
    ratio_to_budget = (
        round(checked_bytes / budget_bytes, 6)
        if budget_bytes is not None and budget_bytes > 0
        else None
    )

    return {
        "budget_ok": budget_ok,
        "requires_imatrix_missing": requires_imatrix_missing,
        "rejection_reason": rejection_reason,
        "budget_basis": budget_basis,
        "budget_bytes": budget_bytes,
        "budget_tolerance_pct": budget_tolerance_pct,
        "max_budget_bytes": max_budget_bytes,
        "min_budget_bytes": min_budget_bytes,
        "checked_bytes": checked_bytes,
        "delta_bytes": delta_bytes,
        "ratio_to_budget": ratio_to_budget,
        "method": header_est["estimation_source"],
        "used_dry_run": use_dry_run,
        "dry_run_rc": dry_run_rc,
        "dry_run_wall_sec": dry_run_wall_sec,
        "dry_run_quant_size_mib": dry_run_parsed["quant_size_mib"] if dry_run_parsed else None,
        "dry_run_quant_bpw": dry_run_parsed["quant_bpw"] if dry_run_parsed else None,
        "dry_run_model_size_mib": dry_run_parsed["model_size_mib"] if dry_run_parsed else None,
        "dry_run_fallback_tensor_count": (
            dry_run_parsed["fallback_tensor_count"]
            if dry_run_parsed
            else header_est["fallback_tensor_count"]
        ),
        "predicted_header_bytes": header_est["estimated_header_bytes"],
        "predicted_tensor_bytes": header_est["predicted_tensor_bytes"],
        "predicted_aligned_tensor_bytes": header_est["predicted_aligned_tensor_bytes"],
        "predicted_file_bytes": header_est["predicted_file_bytes"],
        "predicted_file_mib": header_est["predicted_file_mib"],
        "predicted_tensor_mib": header_est["predicted_tensor_mib"],
        "predicted_bpw": header_est["predicted_bpw"],
        "actual_file_bytes": None,
        "actual_tensor_bytes": None,
        "actual_header_bytes": None,
        "prediction_error_file_bytes": None,
        "prediction_error_tensor_bytes": None,
        "actual_budget_ok": None,
        "distinct_types": header_est["distinct_types"],
        "type_histogram": header_est["type_histogram"],
        "all_iqk_fast_path": header_est["all_iqk_fast_path"],
    }


# ---------------------------------------------------------------------------
# Robust llama-perplexity --kl-divergence (KLD / Same top p / EAR / Masked) parser
# ---------------------------------------------------------------------------

_FLOAT_TOKEN = r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|NaN|Inf|NAN|INF)"
_PM = r"(?:±|\+/-)"

_FINAL_ESTIMATE_PPL_RE = re.compile(
    rf"Final estimate:\s*PPL\s*=\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MEAN_PPL_Q_RE = re.compile(
    rf"Mean PPL\(Q\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MEAN_PPL_BASE_RE = re.compile(
    rf"Mean PPL\(base\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_CORR_LN_PPL_RE = re.compile(
    rf"Cor\(ln\(PPL\(Q\)\),\s*ln\(PPL\(base\)\)\)\s*:\s*({_FLOAT_TOKEN})\s*%"
)
_MEAN_LN_PPL_RATIO_RE = re.compile(
    rf"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MEAN_PPL_RATIO_RE = re.compile(
    rf"Mean PPL\(Q\)/PPL\(base\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MEAN_PPL_DIFF_RE = re.compile(
    rf"Mean PPL\(Q\)-PPL\(base\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)

_MEAN_KLD_RE = re.compile(rf"Mean\s+KLD\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})")
_MAX_KLD_RE = re.compile(rf"Maximum\s+KLD\s*:\s*({_FLOAT_TOKEN})")
_MIN_KLD_RE = re.compile(rf"Minimum\s+KLD\s*:\s*({_FLOAT_TOKEN})")
_MEDIAN_KLD_RE = re.compile(rf"(?<!Masked )Median\s+KLD\s*:\s*({_FLOAT_TOKEN})")
_PCT_KLD_RE = re.compile(
    rf"(?<!Masked )(?:^|\n)\s*([0-9]+(?:\.[0-9]+)?)%\s+KLD\s*:\s*({_FLOAT_TOKEN})"
)
_PCT_KLD_ALT_99_RE = re.compile(rf"99th(?:\s+percentile)?\s+KLD\s*:\s*({_FLOAT_TOKEN})", re.I)

_DP_SYM = r"(?:Δp|Delta\s*p|dp)"
_MEAN_DP_RE = re.compile(
    rf"Mean\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_RMS_DP_RE = re.compile(
    rf"RMS\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_MAX_DP_RE = re.compile(rf"Maximum\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*%")
_MIN_DP_RE = re.compile(rf"Minimum\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*%")
_MEDIAN_DP_RE = re.compile(rf"Median\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*%")
_PCT_DP_RE = re.compile(rf"(?:^|\n)\s*([0-9]+(?:\.[0-9]+)?)%\s+{_DP_SYM}\s*:\s*({_FLOAT_TOKEN})\s*%")

_SAME_TOP_P_RE = re.compile(
    rf"(?<!Masked )(?<!Unmasked )Same top p\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)

# C27 EAR block + alternative Exact Argmax label support
_EAR_FULL_RE = re.compile(
    rf"(?<!Masked )(?<!Unmasked )EAR full vocab\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_EAR_TOPK_RE = re.compile(
    rf"(?<!Masked )(?<!Unmasked )EAR top(\d+)\s+renorm\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_EAR_PINSKER_FLOOR_RE = re.compile(
    rf"(?<!Masked )(?<!Unmasked )EAR Pinsker floor\s*:\s*({_FLOAT_TOKEN})\s*%"
)
_EAR_PINSKER_CHK_RE = re.compile(
    r"(?<!Masked )(?<!Unmasked )EAR Pinsker check\s*:\s*(pass|fail)", re.IGNORECASE
)
_EXACT_ARGMAX_RE = re.compile(
    rf"(?:Exact\s+Argmax(?:\s+Rate)?|EAR)\s*:\s*({_FLOAT_TOKEN})(?:\s*{_PM}\s*({_FLOAT_TOKEN}))?\s*(%?)",
    re.IGNORECASE,
)

# C27 NARIQ-KLD-MASK-1 side-by-side Masked KLD block
_MASK_POS_RE = re.compile(
    rf"Mask positions\s*:\s*(\d+)\s*/\s*(\d+)\s*\(\s*({_FLOAT_TOKEN})%\s*\)"
)
_MASKED_KLD_LINE_RE = re.compile(
    rf"Final masked KLD\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN}))"
    rf"\s*\|\s*Final unmasked KLD\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MASKED_PPL_Q_RE = re.compile(
    rf"Masked PPL\(Q\)\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN}))"
    rf"\s*\|\s*Unmasked PPL\(Q\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MASKED_PPL_BASE_RE = re.compile(
    rf"Masked PPL\(base\)\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN}))"
    rf"\s*\|\s*Unmasked PPL\(base\)\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})"
)
_MASKED_SAME_TOP_RE = re.compile(
    rf"Masked Same top p\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%)"
    rf"\s*\|\s*Unmasked Same top p\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_MASKED_EAR_FULL_RE = re.compile(
    rf"Masked EAR full vocab\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%)"
    rf"\s*\|\s*Unmasked EAR full vocab\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_MASKED_EAR_TOPK_RE = re.compile(
    rf"Masked EAR top(\d+)\s+renorm\s*:\s*(?:(N/A)|({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%)"
    rf"\s*\|\s*Unmasked EAR top\d+\s+renorm\s*:\s*({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%"
)
_MASKED_PINSKER_FLR_RE = re.compile(
    rf"Masked EAR Pinsker flr\s*:\s*({_FLOAT_TOKEN})\s*%"
    rf"\s*\|\s*Unmasked EAR Pinsker flr\s*:\s*({_FLOAT_TOKEN})\s*%"
)
_MASKED_PINSKER_CHK_RE = re.compile(
    r"Masked EAR Pinsker chk\s*:\s*(pass|fail)\s*\|\s*Unmasked EAR Pinsker chk\s*:\s*(pass|fail)",
    re.IGNORECASE,
)
_MASKED_PCT_LINE_RE = re.compile(
    rf"Masked Median KLD\s*:\s*({_FLOAT_TOKEN})\s*\|\s*"
    rf"Masked 95\.0% KLD\s*:\s*({_FLOAT_TOKEN})\s*\|\s*"
    rf"Masked Max KLD\s*:\s*({_FLOAT_TOKEN})"
)

# Chunk table row printed during --kl-divergence
_CHUNK_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s+"
    rf"({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s+"
    rf"({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s+"
    rf"({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%\s+"
    rf"({_FLOAT_TOKEN})\s*{_PM}\s*({_FLOAT_TOKEN})\s*%",
    re.MULTILINE,
)


def _safe_float(token: str | None) -> float | None:
    """Parse float token, mapping NaN/Inf/None to `None` so JSON stays strict RFC 8259."""
    if token is None:
        return None
    try:
        v = float(token)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def _pct_to_frac(pct: float | None) -> float | None:
    return round(pct / 100.0, 8) if pct is not None else None


def parse_perplexity_kld_log(text: str, *, strict: bool = False) -> dict[str, Any]:
    """Parse stdout+stderr of `llama-perplexity` (`--kl-divergence`, EAR, `--kld-mask`, PPL)."""
    final_ppl_m = _FINAL_ESTIMATE_PPL_RE.search(text)
    ppl_q_m = _MEAN_PPL_Q_RE.search(text)
    ppl_base_m = _MEAN_PPL_BASE_RE.search(text)
    corr_m = _CORR_LN_PPL_RE.search(text)
    ln_ratio_m = _MEAN_LN_PPL_RATIO_RE.search(text)
    ppl_ratio_m = _MEAN_PPL_RATIO_RE.search(text)
    ppl_diff_m = _MEAN_PPL_DIFF_RE.search(text)

    mean_kld_m = _MEAN_KLD_RE.search(text)
    max_kld_m = _MAX_KLD_RE.search(text)
    min_kld_m = _MIN_KLD_RE.search(text)
    med_kld_m = _MEDIAN_KLD_RE.search(text)

    kld_pcts: dict[str, float | None] = {}
    for m in _PCT_KLD_RE.finditer(text):
        key = m.group(1)
        kld_pcts[key] = _safe_float(m.group(2))
    p99_kld = kld_pcts.get("99.0")
    if p99_kld is None:
        p99_kld = kld_pcts.get("99")
    if p99_kld is None:
        alt99 = _PCT_KLD_ALT_99_RE.search(text)
        if alt99:
            p99_kld = _safe_float(alt99.group(1))

    mean_dp_m = _MEAN_DP_RE.search(text)
    rms_dp_m = _RMS_DP_RE.search(text)
    max_dp_m = _MAX_DP_RE.search(text)
    min_dp_m = _MIN_DP_RE.search(text)
    med_dp_m = _MEDIAN_DP_RE.search(text)
    dp_pcts: dict[str, float | None] = {}
    for m in _PCT_DP_RE.finditer(text):
        dp_pcts[m.group(1)] = _safe_float(m.group(2))

    same_top_m = _SAME_TOP_P_RE.search(text)

    ear_full_m = _EAR_FULL_RE.search(text)
    ear_topk_m = _EAR_TOPK_RE.search(text)
    ear_pf_m = _EAR_PINSKER_FLOOR_RE.search(text)
    ear_pchk_m = _EAR_PINSKER_CHK_RE.search(text)
    exact_argmax_m = _EXACT_ARGMAX_RE.search(text)

    # Chunk table rows (useful when <100 scored tokens or for per-chunk SE diagnostics)
    chunks: list[dict[str, Any]] = []
    for m in _CHUNK_ROW_RE.finditer(text):
        chunks.append(
            {
                "chunk": int(m.group(1)),
                "ppl": _safe_float(m.group(2)),
                "ppl_se": _safe_float(m.group(3)),
                "ln_ppl_ratio": _safe_float(m.group(4)),
                "ln_ppl_ratio_se": _safe_float(m.group(5)),
                "kld": _safe_float(m.group(6)),
                "kld_se": _safe_float(m.group(7)),
                "rms_delta_p_pct": _safe_float(m.group(8)),
                "rms_delta_p_se_pct": _safe_float(m.group(9)),
                "same_top_p_pct": _safe_float(m.group(10)),
                "same_top_p_se_pct": _safe_float(m.group(11)),
            }
        )

    # Masked KLD block (NARIQ-KLD-MASK-1 / C27)
    mask_pos_m = _MASK_POS_RE.search(text)
    masked_kld_m = _MASKED_KLD_LINE_RE.search(text)
    masked_ppl_q_m = _MASKED_PPL_Q_RE.search(text)
    masked_ppl_b_m = _MASKED_PPL_BASE_RE.search(text)
    masked_top_m = _MASKED_SAME_TOP_RE.search(text)
    masked_ear_full_m = _MASKED_EAR_FULL_RE.search(text)
    masked_ear_topk_m = _MASKED_EAR_TOPK_RE.search(text)
    masked_pf_m = _MASKED_PINSKER_FLR_RE.search(text)
    masked_pchk_m = _MASKED_PINSKER_CHK_RE.search(text)
    masked_pct_m = _MASKED_PCT_LINE_RE.search(text)

    has_masked = bool(mask_pos_m or masked_kld_m)
    masked_block: dict[str, Any] = {
        "available": has_masked,
        "positions_masked": int(mask_pos_m.group(1)) if mask_pos_m else None,
        "positions_total": int(mask_pos_m.group(2)) if mask_pos_m else None,
        "positions_pct": _safe_float(mask_pos_m.group(3)) if mask_pos_m else None,
        "kld_mean": (
            None
            if not masked_kld_m or masked_kld_m.group(1)
            else _safe_float(masked_kld_m.group(2))
        ),
        "kld_se": (
            None
            if not masked_kld_m or masked_kld_m.group(1)
            else _safe_float(masked_kld_m.group(3))
        ),
        "unmasked_kld_mean": _safe_float(masked_kld_m.group(4)) if masked_kld_m else None,
        "unmasked_kld_se": _safe_float(masked_kld_m.group(5)) if masked_kld_m else None,
        "ppl_q": (
            None
            if not masked_ppl_q_m or masked_ppl_q_m.group(1)
            else _safe_float(masked_ppl_q_m.group(2))
        ),
        "ppl_q_se": (
            None
            if not masked_ppl_q_m or masked_ppl_q_m.group(1)
            else _safe_float(masked_ppl_q_m.group(3))
        ),
        "ppl_base": (
            None
            if not masked_ppl_b_m or masked_ppl_b_m.group(1)
            else _safe_float(masked_ppl_b_m.group(2))
        ),
        "ppl_base_se": (
            None
            if not masked_ppl_b_m or masked_ppl_b_m.group(1)
            else _safe_float(masked_ppl_b_m.group(3))
        ),
        "same_top_p_pct": (
            None
            if not masked_top_m or masked_top_m.group(1)
            else _safe_float(masked_top_m.group(2))
        ),
        "same_top_p_se_pct": (
            None
            if not masked_top_m or masked_top_m.group(1)
            else _safe_float(masked_top_m.group(3))
        ),
        "ear_full_vocab_pct": (
            None
            if not masked_ear_full_m or masked_ear_full_m.group(1)
            else _safe_float(masked_ear_full_m.group(2))
        ),
        "ear_full_vocab_se_pct": (
            None
            if not masked_ear_full_m or masked_ear_full_m.group(1)
            else _safe_float(masked_ear_full_m.group(3))
        ),
        "ear_topk": int(masked_ear_topk_m.group(1)) if masked_ear_topk_m else None,
        "ear_topk_renorm_pct": (
            None
            if not masked_ear_topk_m or masked_ear_topk_m.group(2)
            else _safe_float(masked_ear_topk_m.group(3))
        ),
        "ear_topk_renorm_se_pct": (
            None
            if not masked_ear_topk_m or masked_ear_topk_m.group(2)
            else _safe_float(masked_ear_topk_m.group(4))
        ),
        "ear_pinsker_floor_pct": _safe_float(masked_pf_m.group(1)) if masked_pf_m else None,
        "ear_pinsker_check": masked_pchk_m.group(1).lower() if masked_pchk_m else None,
        "median_kld": _safe_float(masked_pct_m.group(1)) if masked_pct_m else None,
        "p95_0_kld": _safe_float(masked_pct_m.group(2)) if masked_pct_m else None,
        "max_kld": _safe_float(masked_pct_m.group(3)) if masked_pct_m else None,
    }

    # Fall back to last chunk row if <100 scored tokens omitted the summary block
    last_chunk = chunks[-1] if chunks else None
    kld_mean = (
        _safe_float(mean_kld_m.group(1))
        if mean_kld_m
        else (
            masked_block["unmasked_kld_mean"]
            if masked_block["unmasked_kld_mean"] is not None
            else (last_chunk["kld"] if last_chunk else None)
        )
    )
    kld_se = (
        _safe_float(mean_kld_m.group(2))
        if mean_kld_m
        else (
            masked_block["unmasked_kld_se"]
            if masked_block["unmasked_kld_se"] is not None
            else (last_chunk["kld_se"] if last_chunk else None)
        )
    )

    same_top_pct = (
        _safe_float(same_top_m.group(1))
        if same_top_m
        else (last_chunk["same_top_p_pct"] if last_chunk else None)
    )
    same_top_se_pct = (
        _safe_float(same_top_m.group(2))
        if same_top_m
        else (last_chunk["same_top_p_se_pct"] if last_chunk else None)
    )

    rms_dp_pct = (
        _safe_float(rms_dp_m.group(1))
        if rms_dp_m
        else (last_chunk["rms_delta_p_pct"] if last_chunk else None)
    )
    rms_dp_se_pct = (
        _safe_float(rms_dp_m.group(2))
        if rms_dp_m
        else (last_chunk["rms_delta_p_se_pct"] if last_chunk else None)
    )

    ear_full_pct = _safe_float(ear_full_m.group(1)) if ear_full_m else None
    ear_full_se_pct = _safe_float(ear_full_m.group(2)) if ear_full_m else None
    ear_topk = int(ear_topk_m.group(1)) if ear_topk_m else None
    ear_topk_pct = _safe_float(ear_topk_m.group(2)) if ear_topk_m else None
    ear_topk_se_pct = _safe_float(ear_topk_m.group(3)) if ear_topk_m else None

    exact_argmax_pct: float | None = None
    exact_argmax_se_pct: float | None = None
    if exact_argmax_m:
        raw_v = _safe_float(exact_argmax_m.group(1))
        raw_se = _safe_float(exact_argmax_m.group(2))
        has_pct = exact_argmax_m.group(3) == "%"
        if raw_v is not None:
            exact_argmax_pct = raw_v if (has_pct or raw_v > 1.0) else round(raw_v * 100.0, 6)
        if raw_se is not None:
            exact_argmax_se_pct = (
                raw_se if (has_pct or (raw_v is not None and raw_v > 1.0)) else round(raw_se * 100.0, 6)
            )
    if ear_full_pct is None and exact_argmax_pct is not None:
        ear_full_pct = exact_argmax_pct
        ear_full_se_pct = exact_argmax_se_pct

    ear_available = any(
        v is not None for v in (ear_full_pct, ear_topk_pct, exact_argmax_pct)
    )

    summary_present = bool(mean_kld_m or final_ppl_m)
    if strict and kld_mean is None and not final_ppl_m:
        raise ValueError(
            "Failed to parse any KLD or Final estimate PPL metrics from llama-perplexity log"
        )

    return {
        "summary_present": summary_present,
        "n_chunks_parsed": len(chunks),
        "perplexity": {
            "final_estimate_ppl": _safe_float(final_ppl_m.group(1)) if final_ppl_m else None,
            "final_estimate_ppl_se": _safe_float(final_ppl_m.group(2)) if final_ppl_m else None,
            "mean_ppl_q": _safe_float(ppl_q_m.group(1)) if ppl_q_m else None,
            "mean_ppl_q_se": _safe_float(ppl_q_m.group(2)) if ppl_q_m else None,
            "mean_ppl_base": _safe_float(ppl_base_m.group(1)) if ppl_base_m else None,
            "mean_ppl_base_se": _safe_float(ppl_base_m.group(2)) if ppl_base_m else None,
            "corr_ln_ppl_pct": _safe_float(corr_m.group(1)) if corr_m else None,
            "mean_ln_ppl_ratio": _safe_float(ln_ratio_m.group(1)) if ln_ratio_m else None,
            "mean_ln_ppl_ratio_se": _safe_float(ln_ratio_m.group(2)) if ln_ratio_m else None,
            "mean_ppl_ratio": _safe_float(ppl_ratio_m.group(1)) if ppl_ratio_m else None,
            "mean_ppl_ratio_se": _safe_float(ppl_ratio_m.group(2)) if ppl_ratio_m else None,
            "mean_ppl_diff": _safe_float(ppl_diff_m.group(1)) if ppl_diff_m else None,
            "mean_ppl_diff_se": _safe_float(ppl_diff_m.group(2)) if ppl_diff_m else None,
        },
        "kld": {
            "mean": kld_mean,
            "se": kld_se,
            "max": _safe_float(max_kld_m.group(1)) if max_kld_m else None,
            "p99_9": kld_pcts.get("99.9"),
            "p99_0": p99_kld,
            "p95_0": kld_pcts.get("95.0"),
            "p90_0": kld_pcts.get("90.0"),
            "median": _safe_float(med_kld_m.group(1)) if med_kld_m else None,
            "p10_0": kld_pcts.get("10.0"),
            "p5_0": kld_pcts.get("5.0"),
            "p1_0": kld_pcts.get("1.0"),
            "p0_1": kld_pcts.get("0.1"),
            "min": _safe_float(min_kld_m.group(1)) if min_kld_m else None,
            "rms_delta_p_pct": rms_dp_pct,
            "rms_delta_p_se_pct": rms_dp_se_pct,
            "mean_delta_p_pct": _safe_float(mean_dp_m.group(1)) if mean_dp_m else None,
            "mean_delta_p_se_pct": _safe_float(mean_dp_m.group(2)) if mean_dp_m else None,
            "max_delta_p_pct": _safe_float(max_dp_m.group(1)) if max_dp_m else None,
            "p99_0_delta_p_pct": dp_pcts.get("99.0"),
            "median_delta_p_pct": _safe_float(med_dp_m.group(1)) if med_dp_m else None,
            "min_delta_p_pct": _safe_float(min_dp_m.group(1)) if min_dp_m else None,
            "masked_mean": masked_block["kld_mean"],
            "masked_se": masked_block["kld_se"],
            "masked_median": masked_block["median_kld"],
            "masked_p95_0": masked_block["p95_0_kld"],
            "masked_max": masked_block["max_kld"],
        },
        "same_top_p": {
            "pct": same_top_pct,
            "se_pct": same_top_se_pct,
            "fraction": _pct_to_frac(same_top_pct),
            "se_fraction": _pct_to_frac(same_top_se_pct),
            "masked_pct": masked_block["same_top_p_pct"],
            "masked_se_pct": masked_block["same_top_p_se_pct"],
            "masked_fraction": _pct_to_frac(masked_block["same_top_p_pct"]),
        },
        "ear": {
            "available": ear_available,
            "full_vocab_pct": ear_full_pct,
            "full_vocab_se_pct": ear_full_se_pct,
            "full_vocab_fraction": _pct_to_frac(ear_full_pct),
            "topk": ear_topk,
            "topk_renorm_pct": ear_topk_pct,
            "topk_renorm_se_pct": ear_topk_se_pct,
            "topk_renorm_fraction": _pct_to_frac(ear_topk_pct),
            "pinsker_floor_pct": _safe_float(ear_pf_m.group(1)) if ear_pf_m else None,
            "pinsker_check": ear_pchk_m.group(1).lower() if ear_pchk_m else None,
            "exact_argmax_pct": exact_argmax_pct,
            "exact_argmax_se_pct": exact_argmax_se_pct,
            "masked_full_vocab_pct": masked_block["ear_full_vocab_pct"],
            "masked_full_vocab_se_pct": masked_block["ear_full_vocab_se_pct"],
            "masked_topk_renorm_pct": masked_block["ear_topk_renorm_pct"],
            "masked_topk_renorm_se_pct": masked_block["ear_topk_renorm_se_pct"],
            "masked_pinsker_floor_pct": masked_block["ear_pinsker_floor_pct"],
            "masked_pinsker_check": masked_block["ear_pinsker_check"],
        },
        "masked": masked_block,
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# quant_loopchk.py integration (pre-captured records OR live llama-completion)
# ---------------------------------------------------------------------------

_EVAL_RUNS_RE = re.compile(r"eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*runs")
_PROMPT_EVAL_TOKS_RE = re.compile(r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens")
_TOTAL_TOKS_RE = re.compile(r"total time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens")


def load_loopchk_prompts(path: Path | str) -> list[dict[str, Any]]:
    """Load prompt specs (`prompt_id`, `prompt`, optional `gold_answer`, `max_tokens`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Loopchk prompts file not found: {p}")
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"{p}: empty prompts file")
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif p.suffix.lower() in (".yaml", ".yml"):
        parsed = yaml.safe_load(raw)
        rows = parsed["prompts"] if isinstance(parsed, dict) and "prompts" in parsed else parsed
    else:
        parsed = json.loads(raw)
        rows = parsed["prompts"] if isinstance(parsed, dict) and "prompts" in parsed else parsed
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{p}: expected non-empty list of prompt specs")
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping) or not isinstance(row.get("prompt"), str):
            raise ValueError(f"{p}[{idx}]: each prompt entry requires a string 'prompt'")
        pid = str(row.get("prompt_id") or row.get("id") or f"prompt_{idx}")
        out.append(
            {
                "prompt_id": pid,
                "prompt": row["prompt"],
                "gold_answer": row.get("gold_answer") or row.get("expected"),
                "max_tokens": row.get("max_tokens"),
            }
        )
    return out


def generate_loopchk_records(
    *,
    model_path: Path | str,
    completion_bin: Path | str,
    prompts: Sequence[Mapping[str, Any]],
    default_max_tokens: int = 64,
    threads: int = 8,
    seed: int = 42,
    temperature: float = 0.0,
    ctx_size: int | None = None,
    cpu_affinity: str | None = None,
    timeout_sec: float = 300.0,
) -> list[dict[str, Any]]:
    """Generate deterministic completions via `llama-completion` for `quant_loopchk` scoring."""
    cpath = Path(completion_bin)
    if not cpath.is_file():
        raise FileNotFoundError(f"llama-completion binary not found: {cpath}")
    env = build_subprocess_env(cpath)
    records: list[dict[str, Any]] = []

    for item in prompts:
        pid = str(item.get("prompt_id") or item.get("id"))
        prompt_text = str(item["prompt"])
        cap = int(item.get("max_tokens") or default_max_tokens)
        cmd = [
            str(cpath),
            "-m",
            str(model_path),
            "-p",
            prompt_text,
            "-n",
            str(cap),
            "--temp",
            f"{temperature:.4f}",
            "--seed",
            str(int(seed)),
            "-t",
            str(int(threads)),
            "-no-cnv",
            "--no-display-prompt",
            "--simple-io",
        ]
        if ctx_size is not None and ctx_size > 0:
            cmd.extend(["-c", str(int(ctx_size))])
        full_cmd = _wrap_with_cpu_affinity(cmd, cpu_affinity)
        proc = subprocess.run(
            full_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-completion failed (rc={proc.returncode}) on prompt {pid!r}: "
                f"{(proc.stderr or '').strip()[-400:]}"
            )
        gen_text = proc.stdout or ""
        stderr = proc.stderr or ""

        eval_m = _EVAL_RUNS_RE.search(stderr)
        prompt_m = _PROMPT_EVAL_TOKS_RE.search(stderr)
        total_m = _TOTAL_TOKS_RE.search(stderr)
        if eval_m:
            # First generated token is sampled from the prompt batch; remaining from eval runs.
            eval_runs = int(eval_m.group(1))
            n_tokens = eval_runs + 1 if gen_text else eval_runs
        elif prompt_m and total_m:
            n_tokens = max(0, int(total_m.group(1)) - int(prompt_m.group(1)))
        else:
            n_tokens = len(re.findall(r"\w+|[^\w\s]", gen_text))

        stop_reason = "length" if n_tokens >= cap else "stop"
        rec: dict[str, Any] = {
            "prompt_id": pid,
            "prompt": prompt_text,
            "text": gen_text,
            "n_tokens": n_tokens,
            "max_tokens": cap,
            "stop_reason": stop_reason,
        }
        if item.get("gold_answer") is not None:
            rec["gold_answer"] = item["gold_answer"]
        records.append(rec)

    return records


def score_loopchk_integration(
    candidate_records: Sequence[dict[str, Any]] | None,
    reference_records: Sequence[dict[str, Any]] | None = None,
    *,
    max_tokens: int | None = None,
    ngram_n: int = _quant_loopchk.DEFAULT_NGRAM_N,
    hard_loop_k: int = _quant_loopchk.DEFAULT_HARD_LOOP_K,
    paired_ratio_max: float = 2.0,
    ref_cutoff_futility_max: float = 0.20,
) -> dict[str, Any]:
    """Score candidate (and optional reference) generation records via `quant_loopchk`."""
    if not candidate_records:
        return {
            "status": "not_run",
            "mode": None,
            "n_prompts": 0,
            "looped": None,
            "cut_off": None,
            "wrong": None,
            "ok": None,
            "loop_rate": None,
            "cutoff_rate": None,
            "wrong_rate": None,
            "ok_rate": None,
            "loop_ratio_vs_ref": None,
            "cut_off_ratio_vs_ref": None,
            "r_len_mean": None,
            "flagged": None,
            "verdict": "NOT_RUN",
            "flags": None,
            "futility_warning": None,
            "reference_summary": None,
            "per_prompt": [],
        }

    res = _quant_loopchk.evaluate_quant_loopchk(
        candidate_records,
        reference_records,
        max_tokens=max_tokens,
        ngram_n=ngram_n,
        hard_loop_k=hard_loop_k,
        paired_ratio_max=paired_ratio_max,
        ref_cutoff_futility_max=ref_cutoff_futility_max,
    )
    summary = res["summary"]
    label_counts = {
        "looped": sum(1 for p in res["per_prompt"] if p["label"] == "looped"),
        "cut_off": sum(1 for p in res["per_prompt"] if p["label"] == "cut_off"),
        "wrong": sum(1 for p in res["per_prompt"] if p["label"] == "wrong"),
        "ok": sum(1 for p in res["per_prompt"] if p["label"] == "ok"),
    }
    return {
        "status": "scored",
        "mode": res["mode"],
        "max_tokens": res["max_tokens"],
        "n_prompts": summary["n_prompts"],
        "looped": summary["n_looped"],
        "cut_off": summary["n_cut_off"],
        "wrong": summary["n_wrong"],
        "ok": summary["n_ok"],
        "label_counts": label_counts,
        "n_answer_checked": summary["n_answer_checked"],
        "loop_rate": summary["loop_rate"],
        "cutoff_rate": summary["cutoff_rate"],
        "wrong_rate": summary["wrong_rate"],
        "ok_rate": summary["ok_rate"],
        "mean_n_tokens": summary["mean_n_tokens"],
        "loop_ratio_vs_ref": summary["loop_ratio_vs_ref"],
        "cut_off_ratio_vs_ref": summary["cut_off_ratio_vs_ref"],
        "r_len_mean": summary["r_len_mean"],
        "flagged": res["flagged"],
        "verdict": res["verdict"],
        "flags": res["flags"],
        "futility_warning": res["futility_warning"],
        "reference_summary": res["reference_summary"],
        "per_prompt": [
            {
                "prompt_id": p["prompt_id"],
                "label": p["label"],
                "n_tokens": p["n_tokens"],
                "stop_reason": p["stop_reason"],
                "is_looped": p["is_looped"],
                "is_cut_off": p["is_cut_off"],
                "is_wrong": p["is_wrong"],
                "r_len": p["r_len"],
            }
            for p in res["per_prompt"]
        ],
    }


# ---------------------------------------------------------------------------
# End-to-end single-candidate scorer
# ---------------------------------------------------------------------------


def score_candidate(
    *,
    source_model: Path | str,
    recipe: CandidateRecipe,
    base_logits: Path | str | None,
    budget_bytes: int | None,
    quantize_bin: Path | str,
    perplexity_bin: Path | str | None = None,
    completion_bin: Path | str | None = None,
    work_dir: Path | str | None = None,
    budget_tolerance_pct: float = 0.0,
    min_budget_bytes: int | None = None,
    budget_basis: str = "file",
    preflight_mode: str = "auto",
    kld_mask: Path | str | None = None,
    chunks: int | None = None,
    ctx_size: int | None = None,
    threads: int = 8,
    cpu_affinity: str | None = None,
    keep_quantized: bool = False,
    loopchk_candidate_records: Sequence[dict[str, Any]] | None = None,
    loopchk_reference_records: Sequence[dict[str, Any]] | None = None,
    loopchk_prompts: Sequence[Mapping[str, Any]] | None = None,
    loopchk_max_tokens: int = 64,
    loopchk_seed: int = 42,
    loopchk_temperature: float = 0.0,
    capabilities: BinaryCapabilities | None = None,
    source_header: GGUFHeaderInfo | None = None,
    source_model_sha256: str | None = None,
    base_logits_sha256: str | None = None,
) -> dict[str, Any]:
    """Score one GGUF quantization candidate end-to-end and return one JSON-serializable row."""
    t_start = time.monotonic()
    src_path = Path(source_model)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source model not found: {src_path}")

    # Validate imatrix existence & capture SHA-256 upfront (fail closed if missing)
    imatrix_sha256: str | None = None
    imatrix_bytes: int | None = None
    if recipe.imatrix_path is not None:
        if not recipe.imatrix_path.is_file():
            raise FileNotFoundError(f"Imatrix file not found: {recipe.imatrix_path}")
        imatrix_sha256 = sha256_file(recipe.imatrix_path)
        imatrix_bytes = recipe.imatrix_path.stat().st_size

    kld_mask_path: Path | None = None
    kld_mask_sha256: str | None = None
    if kld_mask is not None:
        kld_mask_path = Path(kld_mask)
        if not kld_mask_path.is_file():
            raise FileNotFoundError(f"KLD mask file not found: {kld_mask_path}")
        kld_mask_sha256 = sha256_file(kld_mask_path)

    caps = capabilities or probe_binary_capabilities(
        quantize_bin, perplexity_bin=perplexity_bin, completion_bin=completion_bin
    )
    header = source_header or parse_gguf_v3_header(src_path)
    src_sha = source_model_sha256 or sha256_file(src_path)

    base_logits_path: Path | None = None
    bl_sha = base_logits_sha256
    if base_logits is not None:
        base_logits_path = Path(base_logits)
        if not base_logits_path.is_file():
            raise FileNotFoundError(f"KLD base logits file not found: {base_logits_path}")
        if bl_sha is None:
            bl_sha = sha256_file(base_logits_path)

    owns_workdir = work_dir is None
    if work_dir is not None:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
    else:
        wdir = Path(tempfile.mkdtemp(prefix=f"gguf_recipe_{recipe.candidate_id}_"))

    safe_cid = re.sub(r"[^A-Za-z0-9._-]+", "_", recipe.candidate_id)
    tt_file_path: Path | None = None
    if recipe.tensor_type_map:
        tt_file_path = write_llama_tensor_type_file(
            recipe.tensor_type_map, wdir / f"{safe_cid}.tensor_types.txt"
        )

    recipe_sha = sha256_canonical_json(recipe.canonical_payload())

    try:
        # Step 1: Byte-budget preflight BEFORE quantization
        bytes_info = run_byte_budget_preflight(
            source_header=header,
            recipe=recipe,
            budget_bytes=budget_bytes,
            budget_tolerance_pct=budget_tolerance_pct,
            min_budget_bytes=min_budget_bytes,
            budget_basis=budget_basis,
            capabilities=caps,
            tensor_type_file_path=tt_file_path,
            preflight_mode=preflight_mode,
            cpu_affinity=cpu_affinity,
        )

        budget_ok = bool(bytes_info["budget_ok"])
        missing_imatrix = bool(bytes_info["requires_imatrix_missing"])

        base_provenance: dict[str, Any] = {
            "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_model_path": str(src_path),
            "source_model_sha256": src_sha,
            "source_model_bytes": header.file_bytes,
            "source_model_architecture": header.architecture,
            "imatrix_path": str(recipe.imatrix_path) if recipe.imatrix_path is not None else None,
            "imatrix_sha256": imatrix_sha256,
            "imatrix_bytes": imatrix_bytes,
            "base_logits_path": str(base_logits_path) if base_logits_path is not None else None,
            "base_logits_sha256": bl_sha,
            "kld_mask_path": str(kld_mask_path) if kld_mask_path is not None else None,
            "kld_mask_sha256": kld_mask_sha256,
            "quantized_model_path": None,
            "quantized_model_sha256": None,
            "quantize_bin": caps.quantize_bin,
            "quantize_sha256": caps.quantize_sha256,
            "perplexity_bin": caps.perplexity_bin,
            "perplexity_sha256": caps.perplexity_sha256,
            "completion_bin": caps.completion_bin,
            "binary_capabilities": asdict(caps),
            "cpu_affinity": cpu_affinity,
            "threads": int(threads),
            "chunks": chunks,
            "ctx_size": ctx_size,
            "timings_sec": {
                "preflight_dry_run": bytes_info["dry_run_wall_sec"],
                "quantize": None,
                "kld": None,
                "loopchk": None,
                "total": None,
            },
        }

        recipe_summary: dict[str, Any] = {
            "base_type": recipe.base_type,
            "tensor_type_map": [
                {"pattern": r.pattern, "ggml_type": r.ggml_type}
                for r in recipe.tensor_type_map
            ],
            "tensor_type_map_count": len(recipe.tensor_type_map),
            "output_tensor_type": recipe.output_tensor_type,
            "token_embedding_type": recipe.token_embedding_type,
            "pure": recipe.pure,
            "leave_output_tensor": recipe.leave_output_tensor,
            "allow_requantize": recipe.allow_requantize,
            "distinct_resolved_types": bytes_info["distinct_types"],
            "type_histogram": bytes_info["type_histogram"],
            "all_iqk_fast_path": bytes_info["all_iqk_fast_path"],
            "fallback_tensor_count": bytes_info["dry_run_fallback_tensor_count"],
            "recipe_sha256": recipe_sha,
            "metadata": recipe.metadata,
        }

        # Reject BEFORE invoking quantization if over budget or missing mandatory imatrix
        if not budget_ok or missing_imatrix:
            status = "rejected_budget" if not budget_ok else "rejected_missing_imatrix"
            base_provenance["timings_sec"]["total"] = round(time.monotonic() - t_start, 4)
            return {
                "schema_version": SCHEMA_VERSION,
                "candidate_id": recipe.candidate_id,
                "status": status,
                "budget_ok": budget_ok,
                "quantized": False,
                "rejection_reason": bytes_info["rejection_reason"],
                "bytes": bytes_info,
                "kld": None,
                "same_top_p": None,
                "ear": None,
                "perplexity": None,
                "masked": None,
                "loopchk": score_loopchk_integration(None),
                "recipe": recipe_summary,
                "provenance": base_provenance,
            }

        # Step 2: Quantize candidate
        quant_out_path = wdir / f"{safe_cid}.gguf"
        q_cmd = build_quantize_cmd(
            quantize_bin=caps.quantize_bin,
            source_model=src_path,
            recipe=recipe,
            output_model=quant_out_path,
            tensor_type_file_path=tt_file_path,
            dry_run=False,
            threads=threads,
            cpu_affinity=cpu_affinity,
        )
        t_q = time.monotonic()
        q_proc = subprocess.run(
            q_cmd,
            env=build_subprocess_env(caps.quantize_bin),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        q_sec = round(time.monotonic() - t_q, 4)
        base_provenance["timings_sec"]["quantize"] = q_sec
        if q_proc.returncode != 0 or not quant_out_path.is_file():
            raise RuntimeError(
                f"llama-quantize failed (rc={q_proc.returncode}) for {recipe.candidate_id}: "
                f"{((q_proc.stdout or '') + (q_proc.stderr or '')).strip()[-600:]}"
            )

        out_header = parse_gguf_v3_header(quant_out_path)
        bytes_info["actual_file_bytes"] = out_header.file_bytes
        bytes_info["actual_header_bytes"] = out_header.header_bytes
        bytes_info["actual_tensor_bytes"] = out_header.tensor_data_bytes
        bytes_info["prediction_error_file_bytes"] = (
            out_header.file_bytes - bytes_info["predicted_file_bytes"]
        )
        bytes_info["prediction_error_tensor_bytes"] = (
            out_header.tensor_data_bytes - bytes_info["predicted_aligned_tensor_bytes"]
        )
        actual_checked = (
            out_header.file_bytes if budget_basis == "file" else out_header.tensor_data_bytes
        )
        if bytes_info["max_budget_bytes"] is not None:
            bytes_info["actual_budget_ok"] = actual_checked <= bytes_info["max_budget_bytes"]
        else:
            bytes_info["actual_budget_ok"] = True

        if keep_quantized:
            base_provenance["quantized_model_path"] = str(quant_out_path)
        base_provenance["quantized_model_sha256"] = sha256_file(quant_out_path)

        # Step 3: Score held-out KLD, Same top p, EAR (+ optional --kld-mask)
        if caps.perplexity_bin is None or base_logits_path is None:
            raise ValueError(
                "perplexity_bin and base_logits are required to score KLD after quantization"
            )
        if kld_mask_path is not None and not caps.perplexity_supports_kld_mask:
            raise RuntimeError(
                f"kld_mask={kld_mask_path} requested, but {caps.perplexity_bin} does not support --kld-mask"
            )

        p_cmd: list[str] = [
            caps.perplexity_bin,
            "-m",
            str(quant_out_path),
            "--kl-divergence",
            "--kl-divergence-base",
            str(base_logits_path),
            "-t",
            str(int(threads)),
        ]
        if kld_mask_path is not None:
            p_cmd.extend(["--kld-mask", str(kld_mask_path)])
        if chunks is not None and chunks > 0:
            p_cmd.extend(["--chunks", str(int(chunks))])
        if ctx_size is not None and ctx_size > 0:
            p_cmd.extend(["-c", str(int(ctx_size))])

        t_kld = time.monotonic()
        p_proc = subprocess.run(
            _wrap_with_cpu_affinity(p_cmd, cpu_affinity),
            env=build_subprocess_env(caps.perplexity_bin),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        kld_sec = round(time.monotonic() - t_kld, 4)
        base_provenance["timings_sec"]["kld"] = kld_sec
        p_combined = (p_proc.stdout or "") + "\n" + (p_proc.stderr or "")
        if p_proc.returncode != 0:
            raise RuntimeError(
                f"llama-perplexity --kl-divergence failed (rc={p_proc.returncode}) for "
                f"{recipe.candidate_id}: {p_combined.strip()[-600:]}"
            )
        parsed_kld = parse_perplexity_kld_log(p_combined, strict=True)

        # Step 4: Loop / truncation counter (`quant_loopchk.py`)
        t_lc = time.monotonic()
        cand_lc_records = list(loopchk_candidate_records) if loopchk_candidate_records else None
        if cand_lc_records is None and loopchk_prompts:
            if caps.completion_bin is None:
                raise RuntimeError(
                    "loopchk_prompts provided, but llama-completion binary was not found"
                )
            cand_lc_records = generate_loopchk_records(
                model_path=quant_out_path,
                completion_bin=caps.completion_bin,
                prompts=loopchk_prompts,
                default_max_tokens=loopchk_max_tokens,
                threads=threads,
                seed=loopchk_seed,
                temperature=loopchk_temperature,
                ctx_size=ctx_size,
                cpu_affinity=cpu_affinity,
            )
        loopchk_block = score_loopchk_integration(
            cand_lc_records,
            loopchk_reference_records,
            max_tokens=loopchk_max_tokens if loopchk_prompts else None,
        )
        base_provenance["timings_sec"]["loopchk"] = round(time.monotonic() - t_lc, 4)
        base_provenance["timings_sec"]["total"] = round(time.monotonic() - t_start, 4)

        if not keep_quantized and quant_out_path.exists():
            quant_out_path.unlink()

        return {
            "schema_version": SCHEMA_VERSION,
            "candidate_id": recipe.candidate_id,
            "status": "scored",
            "budget_ok": budget_ok,
            "quantized": True,
            "rejection_reason": None,
            "bytes": bytes_info,
            "kld": parsed_kld["kld"],
            "same_top_p": parsed_kld["same_top_p"],
            "ear": parsed_kld["ear"],
            "perplexity": parsed_kld["perplexity"],
            "masked": parsed_kld["masked"],
            "loopchk": loopchk_block,
            "recipe": recipe_summary,
            "provenance": base_provenance,
        }
    finally:
        if owns_workdir and not keep_quantized:
            shutil.rmtree(wdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_bin(name: str) -> Path:
    c27 = DEFAULT_C27_BIN_DIR / name
    if c27.is_file():
        return c27
    return DEFAULT_V10_BIN_DIR / name


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-model", type=Path, required=True, help="Input FP16/BF16/F32 GGUF model")
    ap.add_argument("--base-logits", type=Path, default=None, help="Saved KLD base logits file")
    ap.add_argument(
        "--kld-mask",
        "--kl-divergence-mask",
        dest="kld_mask",
        type=Path,
        default=None,
        help="Optional per-token 0/1 mask file for C27 llama-perplexity --kld-mask",
    )

    # Single-candidate or batch mode
    ap.add_argument(
        "--candidates-file",
        type=Path,
        default=None,
        help="Batch JSON/YAML file listing one or more candidate recipes",
    )
    ap.add_argument("--candidate-id", type=str, default="candidate_0", help="Candidate identifier")
    ap.add_argument("--base-type", type=str, default="Q4_K_M", help="llama-quantize base type")
    ap.add_argument(
        "--tensor-type-file",
        type=Path,
        default=None,
        help="Per-tensor override map (llama-quantize text, JSON, or YAML)",
    )
    ap.add_argument(
        "--tensor-type",
        action="append",
        default=[],
        help="Inline per-tensor override `pattern=ggml_type` (repeatable)",
    )
    ap.add_argument("--imatrix", type=Path, default=None, help="Importance matrix file path")
    ap.add_argument("--output-tensor-type", type=str, default=None)
    ap.add_argument("--token-embedding-type", type=str, default=None)
    ap.add_argument("--pure", action="store_true")
    ap.add_argument("--leave-output-tensor", action="store_true")
    ap.add_argument("--allow-requantize", action="store_true")

    # Budget options
    ap.add_argument("--budget-bytes", type=int, default=None, help="Hard byte budget cap")
    ap.add_argument("--budget-mib", type=float, default=None, help="Budget cap in MiB")
    ap.add_argument(
        "--budget-tolerance-pct",
        type=float,
        default=0.0,
        help="Allowed upward budget tolerance in percent (e.g., 1.0 for +1%%)",
    )
    ap.add_argument("--min-budget-bytes", type=int, default=None)
    ap.add_argument(
        "--budget-basis",
        choices=("file", "tensor_data"),
        default="file",
        help="Check budget against predicted total GGUF file bytes or raw tensor payload bytes",
    )
    ap.add_argument(
        "--preflight-mode",
        choices=("auto", "dry_run", "header_only"),
        default="auto",
        help="Byte-budget preflight method",
    )

    # Binaries & execution controls
    ap.add_argument("--quantize-bin", type=Path, default=_default_bin("llama-quantize"))
    ap.add_argument("--perplexity-bin", type=Path, default=_default_bin("llama-perplexity"))
    ap.add_argument("--completion-bin", type=Path, default=_default_bin("llama-completion"))
    ap.add_argument("--threads", "-t", type=int, default=8)
    ap.add_argument("--chunks", type=int, default=None)
    ap.add_argument("--ctx-size", "-c", type=int, default=None)
    ap.add_argument("--cpu-affinity", type=str, default=None, help="taskset CPU list, e.g. 16-23")
    ap.add_argument("--work-dir", type=Path, default=None, help="Working directory for quantized GGUFs")
    ap.add_argument("--keep-quantized", action="store_true", help="Keep quantized GGUF files on disk")

    # Loopchk integration
    ap.add_argument(
        "--loopchk-prompts",
        type=Path,
        default=None,
        help="Prompt set JSON/JSONL/YAML to run live generation + quant_loopchk scoring",
    )
    ap.add_argument(
        "--loopchk-candidate-records",
        type=Path,
        default=None,
        help="Pre-captured candidate generation JSON/JSONL records for quant_loopchk",
    )
    ap.add_argument(
        "--loopchk-reference-records",
        type=Path,
        default=None,
        help="Reference (Q8_0/BF16/F16) generation JSON/JSONL records for paired quant_loopchk",
    )
    ap.add_argument("--loopchk-max-tokens", type=int, default=64)
    ap.add_argument("--loopchk-seed", type=int, default=42)
    ap.add_argument("--loopchk-temperature", type=float, default=0.0)

    # Outputs
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Append/write one JSON row per line")
    ap.add_argument("--out-json", type=Path, default=None, help="Write structured JSON output file")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    budget_bytes = args.budget_bytes
    if budget_bytes is None and args.budget_mib is not None:
        budget_bytes = int(round(args.budget_mib * 1024.0 * 1024.0))

    if args.candidates_file is not None:
        recipes = load_candidate_recipes(args.candidates_file)
    else:
        recipes = [
            build_candidate_recipe(
                candidate_id=args.candidate_id,
                base_type=args.base_type,
                tensor_type_file=args.tensor_type_file,
                tensor_types=args.tensor_type or None,
                imatrix_path=args.imatrix,
                output_tensor_type=args.output_tensor_type,
                token_embedding_type=args.token_embedding_type,
                pure=args.pure,
                leave_output_tensor=args.leave_output_tensor,
                allow_requantize=args.allow_requantize,
            )
        ]

    caps = probe_binary_capabilities(
        args.quantize_bin,
        perplexity_bin=args.perplexity_bin if args.perplexity_bin.is_file() else None,
        completion_bin=args.completion_bin if args.completion_bin.is_file() else None,
    )
    source_header = parse_gguf_v3_header(args.source_model)
    source_sha = sha256_file(args.source_model)
    base_logits_sha = sha256_file(args.base_logits) if args.base_logits is not None else None

    prompts = load_loopchk_prompts(args.loopchk_prompts) if args.loopchk_prompts else None
    ref_records = (
        _quant_loopchk.load_generation_records(args.loopchk_reference_records)
        if args.loopchk_reference_records
        else None
    )
    cand_records = (
        _quant_loopchk.load_generation_records(args.loopchk_candidate_records)
        if args.loopchk_candidate_records
        else None
    )

    # If prompts are supplied without pre-recorded reference records, generate reference arm once.
    if prompts is not None and ref_records is None and caps.completion_bin is not None:
        ref_records = generate_loopchk_records(
            model_path=args.source_model,
            completion_bin=caps.completion_bin,
            prompts=prompts,
            default_max_tokens=args.loopchk_max_tokens,
            threads=args.threads,
            seed=args.loopchk_seed,
            temperature=args.loopchk_temperature,
            ctx_size=args.ctx_size,
            cpu_affinity=args.cpu_affinity,
        )

    rows: list[dict[str, Any]] = []
    for recipe in recipes:
        row = score_candidate(
            source_model=args.source_model,
            recipe=recipe,
            base_logits=args.base_logits,
            budget_bytes=budget_bytes,
            quantize_bin=args.quantize_bin,
            perplexity_bin=args.perplexity_bin,
            completion_bin=args.completion_bin,
            work_dir=args.work_dir,
            budget_tolerance_pct=args.budget_tolerance_pct,
            min_budget_bytes=args.min_budget_bytes,
            budget_basis=args.budget_basis,
            preflight_mode=args.preflight_mode,
            kld_mask=args.kld_mask,
            chunks=args.chunks,
            ctx_size=args.ctx_size,
            threads=args.threads,
            cpu_affinity=args.cpu_affinity,
            keep_quantized=args.keep_quantized,
            loopchk_candidate_records=cand_records,
            loopchk_reference_records=ref_records,
            loopchk_prompts=prompts,
            loopchk_max_tokens=args.loopchk_max_tokens,
            loopchk_seed=args.loopchk_seed,
            loopchk_temperature=args.loopchk_temperature,
            capabilities=caps,
            source_header=source_header,
            source_model_sha256=source_sha,
            base_logits_sha256=base_logits_sha,
        )
        rows.append(row)

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, allow_nan=False) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload: Any = rows[0] if len(rows) == 1 and args.candidates_file is None else {"schema_version": SCHEMA_VERSION, "rows": rows}
        args.out_json.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    if args.out_jsonl is None and args.out_json is None:
        for row in rows:
            print(json.dumps(row, allow_nan=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
