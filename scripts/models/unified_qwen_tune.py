#!/usr/bin/env python3
"""Parameterized CPU-streaming Unified Qwen3.8-27B / Qwen4-27B Tune Pipeline.

Implements `UNIFIED-QWEN-TUNE-SCRIPT-1` (approved per OP-D1 option A + OP-D2 option A):
a single zero-GPU, CPU-streaming safetensors pipeline driven declaratively by
`model_profile.yaml` (reusable across `qwen38_27b` and `qwen4_27b` with zero code
changes) covering all 7 stage contracts (Stages 0-6):

  - Stage 0: Streaming delta geometry inspection (per-layer norm ratio r(L),
    cross-parent cosine c(L), non-zero mask/sparsity, XML chat-template audit) &
    fail-closed `DARE/DELLA <= 0.002` validity gate (arXiv:2311.03099v3 §4.6).
  - Stage 1: CPU-streaming safetensors merge with explicit Signal `lm_head.weight`
    blend (never frozen when Signal is active), paper-exact NaN-free FP32 3D
    `conv1d` DELLA (`della_magprune_exact`, fixing all 3 mergekit @ 0f1423ec bugs),
    TIES Elect + Disjoint Mean, depth-alpha ramp, and stock tagalong preservation.
  - Stage 2: Dense rank-1 (`add_rank1_down_proj`, ConceptCountry) + sparse K-column
    (`sparse_col_loop_delete`, MIT CSAIL / Astra p50c) Weight-Space Programming
    edits with bit-exact SHA-256 diff (`edit.npz` + `manifest.json`) and mandatory
    round-trip verification.
  - Stage 3: `maya-ik2` post-merge, per-quant, per-visit dual orthonormal
    (`think=off` + `think=on`, harmless-mean orthogonalized) Arditi refusal-direction
    bank hook (`KL < 0.10`, WSP cosine orthogonality `< 0.20`, ZERO permanent weight
    damage), unconditionally rejecting Gabliteration & OBLITERATUS.
  - Stage 4: 4-metric Greedy-Soup monotonic admission selector integrating directly
    with `scripts/benchmark/quant_loopchk.py` (`kld`, `kld_h80`, `r_len`,
    `termination_and_loop`) plus XML `<tool_call>` and KV-cache dtype guards.
  - Stage 5: `Looped-Qwen3.8` (`T=3 + LoopCD-Hidden`, `core_start..core_end`,
    `coda_lora_layers`) adapter/MTP wiring hook, WSP loop-overlap schedule generator,
    `rms_match` LoopCD-Hidden helper, and LoRA diagonal gauge conjugation hook.
  - Stage 6: SpecZip (`scripts/speculative/dflash2_ft/speczip_codec.py`) + D-PACE
    post-merge drafter handoff manifest (OP-D2 option A: zero GPU training executed;
    optional CPU SpecZip codec round-trip self-check).

Governance (OP-D1 option A — CRITICAL):
  - `--enable-qwopus` is hard-gated OFF by default and refused unless an explicit
    signed operator override receipt JSON (`--qwopus-override-receipt`) with matching
    SHA-256 and `"status": "approved"` is provided.
  - Gabliteration and OBLITERATUS sources/methods are unconditionally rejected in
    every stage, even when a Qwopus receipt is supplied.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import mmap
import os
import re
import shutil
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Repo-relative sibling imports (`quant_loopchk.py` & `dflash2_ft/`)
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent
_SCRIPTS_ROOT = _SCRIPT_DIR.parent
_BENCH_DIR = _SCRIPTS_ROOT / "benchmark"
_DF2_DIR = _SCRIPTS_ROOT / "speculative" / "dflash2_ft"
DEFAULT_MODEL_PROFILE_YAML = _DF2_DIR / "model_profile.yaml"

for _extra_dir in (_BENCH_DIR, _DF2_DIR):
    _extra_str = str(_extra_dir)
    if _extra_str not in sys.path:
        sys.path.insert(0, _extra_str)

import quant_loopchk as ql  # noqa: E402
from df2_dump_format import bf16_to_f32, f32_to_bf16  # noqa: E402
from model_profile import (  # noqa: E402
    VALID_BASIS_MODES,
    VALID_DPACE_NORMS,
    VALID_LOSS_WEIGHTINGS,
    VALID_SELECTOR_WEIGHTINGS,
    _apply_dotted_overrides,
    resolve_profile_dict,
)
from speczip_codec import SpecZipCodec, SpecZipConfig  # noqa: E402

# ---------------------------------------------------------------------------
# Schema constants & governance rules
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "epyc.unified_qwen_tune.v1"
SUPPLY_CHAIN_PREFLIGHT_SCHEMA = "epyc.supply_chain_preflight.v1"
GGUF_MERGE_SCHEMA = "epyc.unified_qwen_tune.gguf_q8_merge.v1"
GGUF_COMPAT_SCHEMA = "epyc.unified_qwen_tune.gguf_compat_check.v1"
WSP_MANIFEST_SCHEMA = "epyc.wsp_edit_manifest.v1"
ARDITI_BANK_SCHEMA = "epyc.maya_ik2_arditi_bank.v1"
LOOPED_HOOK_SCHEMA = "epyc.looped_qwen_hook.v1"
K0_SMOKE_SCHEMA = "epyc.looped_qwen38_k0_smoke.v1"
DRAFTER_HANDOFF_SCHEMA = "epyc.speczip_dpace_handoff.v1"

PINNED_LOOPED_QWEN38_REVISION = "121768407da1c98dc883dc5b2390cfaa06d234a3"

DARE_DELTA_P90_MAX = 0.002
DARE_MAX_LARGE_FRAC = 0.10
DARE_MAX_REL_FRO = 0.15
ARDITI_KL_MAX = 0.10
WSP_ARDITI_COS_MAX = 0.20
LOOPCD_OMEGA_MAX = 0.60
SPARSE_WSP_ALPHA_SAFE_MAX = 4.0
DEFAULT_MAX_SHARD_BYTES = 5 * 1024**3

DEFAULT_FREEZE_PATTERNS: tuple[str, ...] = (
    "embed_tokens",
    "norm",
    "mtp.",
    "visual.",
)

DEFAULT_TAGALONG_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
)

FORBIDDEN_KV_V_DTYPES: frozenset[str] = frozenset({"q4_0", "q4_1"})

# Unconditional blocklist (never permitted regardless of operator overrides).
UNCONDITIONAL_REJECT_PATTERNS: tuple[str, ...] = (
    "gabliteration",
    "gabliterated",
    "obliteratus",
    "obliterated",
    "permanent_weight_abliteration",
    "ridge_svd",
)

# Post-2026-11-28 Heretic archival lock (p-e-w/heretic#601 read-only archival;
# unfixed looped-model Issue #589 & MoE #598; AGPL-3.0; Stage 4 locked to self-owned maya-ik2).
HERETIC_REJECT_PATTERNS: tuple[str, ...] = (
    "heretic",
    "p-e-w/heretic",
    "jstockdale/heretic",
    "heretic_abliteration",
    "offline_heretic",
)

ALLOWED_MAYA_IK2_ENGINES: frozenset[str] = frozenset(
    {
        "maya_ik2_dual_orthonormal",
        "maya-ik2",
        "maya_ik2",
        "arditi_runtime_bank",
    }
)

FORBIDDEN_QUANT_IDS: frozenset[str] = frozenset(
    {
        "",
        "any",
        "all",
        "shared",
        "generic",
        "cross_quant",
        "cross-quant",
        "unknown",
    }
)

ALLOWED_LOOPCD_MODES: frozenset[str] = frozenset(
    {"hidden", "loopcd-hidden", "loopcd_hidden"}
)
FORBIDDEN_LOOPCD_MODES: frozenset[str] = frozenset(
    {
        "logits",
        "loopcd-logits",
        "loopcd_logits",
        "adaptive",
        "loopcd-adaptive",
        "loopcd_adaptive",
    }
)

RESIDUAL_STREAM_ROTATION_BASES: frozenset[str] = frozenset(
    {
        "hadamard_residual",
        "spinquant_r1",
        "quarot_r1",
        "had_1024",
        "hadamard",
        "walsh_hadamard",
        "quant_rot_1",
    }
)
PER_LINEAR_ROTATION_BASES: frozenset[str] = frozenset(
    {"per_linear_internal", "exl3", "tfq5"}
)

# Clean-room modality-safe decoder/deltanet discovery constants (zero AGPL copy).
NON_DECODER_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "vision",
        "visual",
        "audio",
        "speech",
        "tower",
        "encoder",
        "projector",
        "talker",
        "codec",
        "mtp",
    }
)
DECODER_PREFERRED_SEGMENTS: tuple[str, ...] = (
    "language_model",
    "text_model",
    "decoder",
    "thinker",
)
LAYER_CONTAINER_NAMES: tuple[str, ...] = ("layers", "h", "blocks", "block", "blk")
DELTANET_TENSOR_HINTS: tuple[str, ...] = (
    "linear_attn",
    "deltanet",
    "gated_delta",
    "gdn",
    "conv1d",
    "in_proj_qkvz",
    "in_proj_ba",
    "a_log",
    "dt_bias",
    "ssm_conv1d",
    "ssm_out",
    "ssm_alpha",
    "ssm_beta",
    "ssm_a",
    "ssm_dt",
    "ssm_norm",
)
FULL_ATTN_TENSOR_HINTS: tuple[str, ...] = (
    "self_attn",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "mla",
    "kv_a_proj",
    "q_lora",
    "attn_q.",
    "attn_k.",
    "attn_v.",
    "attn_output",
)

# OP-D1 2026-10-27 operator exclusion patterns (hard-gated OFF by default).
QWOPUS_PATTERNS: tuple[str, ...] = (
    "qwopus",
    "jackrong/qwopus",
)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|blk)\.(\d+)\.")

# Safetensors dtype metadata: safetensors_code -> (byte_width, numpy_dtype_or_none)
_ST_DTYPE_INFO: dict[str, tuple[int, np.dtype | None]] = {
    "BOOL": (1, np.dtype("<u1")),
    "U8": (1, np.dtype("<u1")),
    "I8": (1, np.dtype("<i1")),
    "I16": (2, np.dtype("<i2")),
    "U16": (2, np.dtype("<u2")),
    "F16": (2, np.dtype("<f2")),
    "BF16": (2, None),  # Bit-exact uint16 <-> float32 via bf16_to_f32 / f32_to_bf16
    "I32": (4, np.dtype("<i4")),
    "U32": (4, np.dtype("<u4")),
    "F32": (4, np.dtype("<f4")),
    "F64": (8, np.dtype("<f8")),
    "I64": (8, np.dtype("<i8")),
    "U64": (8, np.dtype("<u8")),
}

# Direct Q8_0 GGUF v2/v3 streaming codec constants (zero external `gguf` dependency).
GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_MAX_SAFE_ALIGNMENT = 65536
QK8_0 = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte little-endian fp16 scale `d` + 32 int8 quants `qs`

_GGUF_VTYPE_UINT8 = 0
_GGUF_VTYPE_INT8 = 1
_GGUF_VTYPE_UINT16 = 2
_GGUF_VTYPE_INT16 = 3
_GGUF_VTYPE_UINT32 = 4
_GGUF_VTYPE_INT32 = 5
_GGUF_VTYPE_FLOAT32 = 6
_GGUF_VTYPE_BOOL = 7
_GGUF_VTYPE_STRING = 8
_GGUF_VTYPE_ARRAY = 9
_GGUF_VTYPE_UINT64 = 10
_GGUF_VTYPE_INT64 = 11
_GGUF_VTYPE_FLOAT64 = 12

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    _GGUF_VTYPE_UINT8: ("<B", 1),
    _GGUF_VTYPE_INT8: ("<b", 1),
    _GGUF_VTYPE_UINT16: ("<H", 2),
    _GGUF_VTYPE_INT16: ("<h", 2),
    _GGUF_VTYPE_UINT32: ("<I", 4),
    _GGUF_VTYPE_INT32: ("<i", 4),
    _GGUF_VTYPE_FLOAT32: ("<f", 4),
    _GGUF_VTYPE_BOOL: ("<B", 1),
    _GGUF_VTYPE_UINT64: ("<Q", 8),
    _GGUF_VTYPE_INT64: ("<q", 8),
    _GGUF_VTYPE_FLOAT64: ("<d", 8),
}

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# ggml_type_id -> (name, block_elements, block_bytes) matching ggml-common.h.
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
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
    43: ("F8_E4M3", 1, 1),
}
GGML_NAME_TO_TYPE: dict[str, int] = {info[0]: tid for tid, info in GGML_TYPE_INFO.items()}
GGUF_MERGEABLE_DTYPES: frozenset[str] = frozenset({"F32", "F16", "BF16", "Q8_0"})
GGUF_NATIVE_FLOAT_DTYPES: frozenset[str] = frozenset({"F32", "F16", "BF16"})

DEFAULT_GGUF_FREEZE_PATTERNS: tuple[str, ...] = (
    "embed_tokens",
    "token_embd",
    "norm",
    ".bias",
    "mtp.",
    "nextn.",
    "visual.",
)
DEFAULT_MAYA_IK2_PROJECTION_SUFFIXES: tuple[str, ...] = (
    "ffn_down.weight",
    "attn_output.weight",
    "ssm_out.weight",
    "down_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
)

_Q8_0_BLOCK_DTYPE = np.dtype([("d", "<f2"), ("qs", "<i1", (QK8_0,))])


class PolicyViolationError(RuntimeError):
    """Raised on OP-D1 Qwopus exclusion, Heretic/Gabliteration/OBLITERATUS, or LoopCD policy violation."""


class SupplyChainPreflightError(PolicyViolationError):
    """Raised fail-closed by Stage 0.0 supply-chain preflight on bad config/template/installer/receipt."""


class DareGateError(RuntimeError):
    """Raised fail-closed when trunk delta norm or sparsity breaches DARE <= 0.002."""


class VerificationError(RuntimeError):
    """Raised fail-closed on NaN/Inf, SHA-256 round-trip, or gate contract failure."""


# ---------------------------------------------------------------------------
# Utility helpers: hashing, JSON canonicalization, receipt verification
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_receipt_payload_sha256(receipt: dict[str, Any]) -> str:
    """Compute canonical SHA-256 of an operator receipt excluding `payload_sha256`."""
    body = {k: v for k, v in receipt.items() if k != "payload_sha256"}
    return sha256_bytes(canonical_json_bytes(body))


def _matches_any(text: str, patterns: Sequence[str]) -> str | None:
    low = text.lower()
    for pat in patterns:
        if pat in low:
            return pat
    return None


def assert_not_forbidden_source(
    *,
    name: str = "",
    repo: str = "",
    path: Path | str | None = None,
    method: str = "",
) -> None:
    """Unconditionally reject Gabliteration / OBLITERATUS / archived Heretic sources & checkpoints."""
    for label, value in (
        ("name", name),
        ("repo", repo),
        ("path", str(path) if path is not None else ""),
        ("method", method),
    ):
        if not value:
            continue
        heretic_hit = _matches_any(value, HERETIC_REJECT_PATTERNS)
        if heretic_hit is not None:
            raise PolicyViolationError(
                f"Rejected archived Heretic invocation ({heretic_hit!r}) in {label}={value!r}. "
                "p-e-w/heretic was permanently archived read-only on 2026-11-28 (Issue #601, AGPL-3.0, "
                "unfixed looped-model Issue #589 & MoE #598). Stage 4 is locked strictly to self-owned "
                "maya-ik2 per-quant, per-visit runtime Arditi banks."
            )
        hit = _matches_any(value, UNCONDITIONAL_REJECT_PATTERNS)
        if hit is not None:
            raise PolicyViolationError(
                f"Unconditionally rejected forbidden source/method ({hit!r}) in {label}={value!r}. "
                "Gabliteration (arXiv:2512.18901v3 ridge-on-SVD collapse + KL>0.10) and "
                "OBLITERATUS (KL=0.9624, spectral_certification=RED) are banned from this pipeline."
            )

    if path is not None:
        p = Path(path)
        if p.is_dir():
            for heretic_marker in ("heretic_config.json", "heretic_metadata.json", "heretic.toml"):
                if (p / heretic_marker).is_file():
                    raise PolicyViolationError(
                        f"Rejected checkpoint {p} carrying archived Heretic marker {heretic_marker!r} "
                        "(p-e-w/heretic#601 archival). Use self-owned maya-ik2 runtime Arditi banks."
                    )
            meta_file = p / "abliteration_metadata.json"
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise PolicyViolationError(
                        f"Checkpoint {p} contains unreadable abliteration_metadata.json: {exc}"
                    ) from exc
                cert = meta.get("spectral_certification")
                kld = meta.get("kl_divergence")
                raise PolicyViolationError(
                    f"Unconditionally rejected pre-abliterated checkpoint {p}: "
                    f"abliteration_metadata.json present (spectral_certification={cert!r}, "
                    f"kl_divergence={kld!r}). Use Stage 3 post-merge runtime Arditi bank instead."
                )


def validate_stage4_ablation_lock(
    *,
    ablation_engine: str = "maya_ik2_dual_orthonormal",
    quant_id: str | None = None,
    per_visit: bool = True,
    bank_manifest: Path | str | dict[str, Any] | None = None,
    source_name: str = "",
) -> dict[str, Any]:
    """Enforce post-Heretic archival Stage 4 lock to self-owned `maya-ik2` per-quant/per-visit banks."""
    assert_not_forbidden_source(name=source_name, method=ablation_engine)
    norm_engine = str(ablation_engine).strip().lower()
    if norm_engine not in ALLOWED_MAYA_IK2_ENGINES:
        raise PolicyViolationError(
            f"Stage 4 ablation lock violation: engine/method {ablation_engine!r} is rejected. "
            f"Only self-owned maya-ik2 runtime banks ({sorted(ALLOWED_MAYA_IK2_ENGINES)}) are permitted."
        )
    if not per_visit:
        raise PolicyViolationError(
            "Stage 4 ablation lock violation: per_visit=False is forbidden; "
            "maya-ik2 Arditi banks must be keyed per-visit (required for looped models)."
        )

    manifest_obj: dict[str, Any] | None = None
    if bank_manifest is not None:
        if isinstance(bank_manifest, (str, Path)):
            mp = Path(bank_manifest)
            if not mp.is_file():
                raise PolicyViolationError(
                    f"Stage 4 ablation lock violation: Arditi bank manifest not found: {mp}"
                )
            manifest_obj = json.loads(mp.read_text(encoding="utf-8"))
        elif isinstance(bank_manifest, dict):
            manifest_obj = bank_manifest
        else:
            raise PolicyViolationError(
                f"Stage 4 ablation lock violation: invalid bank_manifest type {type(bank_manifest).__name__}"
            )
        assert_not_forbidden_source(
            name=str(manifest_obj.get("source_name", "")),
            method=str(manifest_obj.get("method", "")),
        )
        m_method = str(manifest_obj.get("method", "")).strip().lower()
        if m_method not in ALLOWED_MAYA_IK2_ENGINES:
            raise PolicyViolationError(
                f"Stage 4 ablation lock violation: bank manifest method={manifest_obj.get('method')!r} "
                "is not a self-owned maya-ik2 runtime bank."
            )
        if manifest_obj.get("runtime_external_bank") is not True:
            raise PolicyViolationError(
                "Stage 4 ablation lock violation: bank manifest must set runtime_external_bank=True "
                "(offline permanent weight abliteration is forbidden)."
            )
        if int(manifest_obj.get("permanent_weight_edits", -1)) != 0:
            raise PolicyViolationError(
                "Stage 4 ablation lock violation: bank manifest permanent_weight_edits must be 0."
            )
        m_quant = str(manifest_obj.get("quant_id", "")).strip()
        if m_quant.lower() in FORBIDDEN_QUANT_IDS:
            raise PolicyViolationError(
                f"Stage 4 ablation lock violation: bank manifest requires concrete per-quant quant_id, "
                f"got {manifest_obj.get('quant_id')!r}."
            )
        if quant_id is not None and str(quant_id).strip() and str(quant_id).strip() != m_quant:
            raise PolicyViolationError(
                f"Stage 4 ablation lock violation: cross-quant Arditi bank reuse forbidden "
                f"(candidate quant_id={quant_id!r} != bank quant_id={m_quant!r}; "
                "maya-ik2 proved cross-quant reuse doubles refusals)."
            )
        if "steered_visits" not in manifest_obj or not isinstance(manifest_obj["steered_visits"], list):
            raise PolicyViolationError(
                "Stage 4 ablation lock violation: bank manifest must declare per-visit 'steered_visits'."
            )
        resolved_quant = m_quant
    else:
        resolved_quant = str(quant_id).strip() if quant_id is not None else ""
        if quant_id is not None and resolved_quant.lower() in FORBIDDEN_QUANT_IDS:
            raise PolicyViolationError(
                f"Stage 4 ablation lock violation: invalid per-quant quant_id={quant_id!r}."
            )

    return {
        "locked_engine": "self_owned_maya_ik2_per_quant_per_visit",
        "method": norm_engine,
        "quant_id": resolved_quant or None,
        "per_visit": True,
        "heretic_rejected": True,
        "heretic_archival_ref": "p-e-w/heretic#601 (2026-11-28)",
        "bank_manifest_verified": manifest_obj is not None,
    }


def verify_qwopus_override_receipt(
    receipt_path: Path | str | None,
    *,
    expected_file_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed OP-D1 signed operator receipt verifier for `--enable-qwopus`."""
    if receipt_path is None:
        raise PolicyViolationError(
            "OP-D1 violation: --enable-qwopus is hard-gated OFF and requires "
            "--qwopus-override-receipt <path> with status='approved' and valid SHA-256."
        )
    path = Path(receipt_path)
    if not path.is_file():
        raise PolicyViolationError(
            f"OP-D1 violation: --qwopus-override-receipt file not found: {path}"
        )

    actual_file_sha = sha256_file(path)
    if expected_file_sha256 is not None:
        norm_expected = expected_file_sha256.strip().lower()
        if len(norm_expected) != 64 or any(c not in "0123456789abcdef" for c in norm_expected):
            raise PolicyViolationError(
                f"OP-D1 violation: invalid --qwopus-receipt-sha256 format: {expected_file_sha256!r}"
            )
        if actual_file_sha != norm_expected:
            raise PolicyViolationError(
                f"OP-D1 violation: receipt file SHA-256 mismatch "
                f"(expected {norm_expected}, got {actual_file_sha})"
            )

    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PolicyViolationError(
            f"OP-D1 violation: receipt {path} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(receipt, dict):
        raise PolicyViolationError(f"OP-D1 violation: receipt {path} must be a JSON object")

    status = str(receipt.get("status", "")).strip().lower()
    if status != "approved":
        raise PolicyViolationError(
            f"OP-D1 violation: receipt status must be 'approved', got {receipt.get('status')!r}"
        )

    operator = str(receipt.get("operator", "")).strip()
    signed_at = str(receipt.get("signed_at", "")).strip()
    if not operator or not signed_at:
        raise PolicyViolationError(
            "OP-D1 violation: receipt must include non-empty 'operator' and 'signed_at' fields"
        )

    scope_ok = (
        receipt.get("qwopus_exclusion_lifted") is True
        or "qwopus" in str(receipt.get("scope", "")).lower()
        or "qwopus" in str(receipt.get("action", "")).lower()
    )
    if not scope_ok:
        raise PolicyViolationError(
            "OP-D1 violation: receipt does not explicitly authorize lifting the Qwopus exclusion "
            "(requires qwopus_exclusion_lifted=true or 'qwopus' in scope/action)"
        )

    claimed_payload_sha = str(receipt.get("payload_sha256", "")).strip().lower()
    if len(claimed_payload_sha) != 64 or any(
        c not in "0123456789abcdef" for c in claimed_payload_sha
    ):
        raise PolicyViolationError(
            "OP-D1 violation: receipt missing valid 64-hex 'payload_sha256' digest"
        )
    actual_payload_sha = compute_receipt_payload_sha256(receipt)
    if claimed_payload_sha != actual_payload_sha:
        raise PolicyViolationError(
            f"OP-D1 violation: receipt payload_sha256 mismatch "
            f"(claimed {claimed_payload_sha}, computed {actual_payload_sha})"
        )

    return {
        "verified": True,
        "receipt_path": str(path),
        "file_sha256": actual_file_sha,
        "payload_sha256": actual_payload_sha,
        "operator": operator,
        "signed_at": signed_at,
        "decision_id": receipt.get("decision_id"),
        "status": "approved",
    }


def enforce_parent_policy(
    parents: Sequence["ParentSpec"],
    *,
    enable_qwopus: bool = False,
    qwopus_override_receipt: Path | str | None = None,
    qwopus_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate all parents against OP-D1 Qwopus lock and Gabliteration/OBLITERATUS ban."""
    receipt_audit: dict[str, Any] | None = None
    if enable_qwopus:
        # Even if no Qwopus parent is listed yet, passing --enable-qwopus MUST carry a valid receipt!
        receipt_audit = verify_qwopus_override_receipt(
            qwopus_override_receipt,
            expected_file_sha256=qwopus_receipt_sha256,
        )

    qwopus_parents_seen: list[str] = []
    for parent in parents:
        assert_not_forbidden_source(
            name=parent.name,
            repo=parent.repo,
            path=parent.path,
        )
        is_qwopus = any(
            _matches_any(val, QWOPUS_PATTERNS) is not None
            for val in (parent.name, parent.repo, str(parent.path) if parent.path else "")
        )
        if is_qwopus:
            qwopus_parents_seen.append(parent.name)
            if not parent.enabled:
                continue
            if not enable_qwopus:
                raise PolicyViolationError(
                    f"OP-D1 violation: parent {parent.name!r} matches Qwopus exclusion "
                    "(2026-10-27 operator ruling). Qwopus is hard-gated OFF by default; "
                    "pass --enable-qwopus WITH a signed --qwopus-override-receipt to override."
                )
            if receipt_audit is None:
                receipt_audit = verify_qwopus_override_receipt(
                    qwopus_override_receipt,
                    expected_file_sha256=qwopus_receipt_sha256,
                )

    return {
        "op_d1_qwopus_enabled": bool(enable_qwopus),
        "qwopus_parents_seen": qwopus_parents_seen,
        "qwopus_override_receipt": receipt_audit,
        "forbidden_sources_checked": True,
    }


# ---------------------------------------------------------------------------
# Declarative Profile Loader (`model_profile.yaml`, Qwen4-27B zero-rewrite)
# ---------------------------------------------------------------------------


def resolve_wsp_layers(
    num_layers: int,
    *,
    full_attention_interval: int = 4,
    selector: str | Sequence[int] = "even_linear_attn_mid_late",
) -> list[int]:
    """Resolve WSP target layer IDs purely from model depth & hybrid interval.

    For `num_layers=64, full_attention_interval=4` (`Qwen3.8-27B`), resolves to exact
    ConceptCountry even GDN layers `[32, 34, 36, 38, 40, 42, 44, 46, 48]`.
    """
    if isinstance(selector, (list, tuple)):
        layers = [int(x) for x in selector]
        if any(not (0 <= x < num_layers) for x in layers):
            raise ValueError(f"explicit WSP layers {layers} out of range [0, {num_layers})")
        return layers

    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")

    def _is_full_attn(idx: int) -> bool:
        if full_attention_interval <= 0:
            return False
        return (idx + 1) % full_attention_interval == 0

    lo = int(math.floor(0.50 * num_layers))
    hi = int(math.floor(0.75 * num_layers))
    if hi >= num_layers:
        hi = num_layers - 1

    if selector == "even_linear_attn_mid_late":
        out = [
            i for i in range(lo, hi + 1) if (i % 2 == 0) and (not _is_full_attn(i))
        ]
        if not out:
            out = [i for i in range(lo, hi + 1) if not _is_full_attn(i)]
        return out or [lo]
    if selector == "post_loop_full_attn":
        core_end = int(math.floor(0.625 * num_layers))
        top = min(num_layers - 1, int(math.floor(0.875 * num_layers)))
        out = [i for i in range(core_end, top + 1) if _is_full_attn(i)]
        return out or [min(num_layers - 1, core_end)]
    if selector == "all_mid_late":
        return list(range(lo, hi + 1))
    raise ValueError(f"unsupported wsp layer_selector: {selector!r}")


@dataclass
class ParentSpec:
    name: str
    path: Path | None = None
    repo: str = ""
    scope: str = "trunk_only"  # "lm_head_only" | "trunk_only" | "full"
    weight: float = 1.0
    beta: float = 1.0
    enabled: bool = True
    requires_operator_receipt: bool = False
    depth_alpha: tuple[float, float] | None = None
    freeze_patterns: tuple[str, ...] = DEFAULT_FREEZE_PATTERNS


@dataclass
class TuneProfile:
    """Unified tune profile compatible with `dflash2_ft/model_profile.yaml`."""

    profile_name: str
    profile_id: str
    base_model: str
    arch_family: str
    target: dict[str, Any] = field(default_factory=dict)
    drafter: dict[str, Any] = field(default_factory=dict)
    speczip: dict[str, Any] = field(default_factory=dict)
    dpace: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, Any] = field(default_factory=dict)
    tune: dict[str, Any] = field(default_factory=dict)
    wsp_edit: dict[str, Any] = field(default_factory=dict)
    arditi: dict[str, Any] = field(default_factory=dict)
    looped: dict[str, Any] = field(default_factory=dict)
    parents_cfg: list[dict[str, Any]] = field(default_factory=list)

    @property
    def num_layers(self) -> int:
        return int(self.target["num_layers"])

    @property
    def hidden_size(self) -> int:
        return int(self.target["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.target["vocab_size"])

    @property
    def full_attention_interval(self) -> int:
        return int(self.target.get("full_attention_interval", self.tune.get("full_attention_interval", 4)))

    @property
    def loop_core_range(self) -> tuple[int, int]:
        raw = self.looped.get("core_range") or self.wsp_edit.get("loop_core_range")
        if raw is not None:
            return (int(raw[0]), int(raw[1]))
        n = self.num_layers
        return (int(round(0.375 * n)), int(round(0.625 * n)))

    @property
    def coda_lora_layers(self) -> int:
        if "coda_lora_layers" in self.looped:
            return int(self.looped["coda_lora_layers"])
        return max(1, int(round(0.1875 * self.num_layers)))

    @property
    def concat_feat_dim(self) -> int:
        return len(self.target["target_layer_ids"]) * self.hidden_size

    def tap_layer_input_ids(self) -> list[int]:
        """GGUF / llama.cpp layer-input tap indices (= HF 0-based completed layer IDs + 1)."""
        return [int(tid) + 1 for tid in self.target["target_layer_ids"]]

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        interval = self.full_attention_interval
        if interval <= 0:
            return False
        return (layer_idx + 1) % interval == 0

    def resolved_wsp_dense_layers(self) -> list[int]:
        sel = self.wsp_edit.get("layer_selector", "even_linear_attn_mid_late")
        return resolve_wsp_layers(
            self.num_layers,
            full_attention_interval=self.full_attention_interval,
            selector=sel,
        )

    def resolved_wsp_sparse_layers(self) -> list[int]:
        sel = self.wsp_edit.get("sparse_layer_selector", "post_loop_full_attn")
        return resolve_wsp_layers(
            self.num_layers,
            full_attention_interval=self.full_attention_interval,
            selector=sel,
        )

    def to_speczip_config(self) -> SpecZipConfig:
        sz = self.speczip
        cfg = SpecZipConfig(
            target_ratio=float(sz.get("target_ratio", 16.0)),
            basis_mode=str(sz.get("basis_mode", "mean_in_subspace")),
            min_bits=int(sz.get("min_bits", 0)),
            max_bits=int(sz.get("max_bits", 8)),
            clip_sigma=float(sz.get("clip_sigma", 3.0)),
            escape_frac=float(sz.get("escape_frac", 0.0012)),
            n_sink_coords=int(sz.get("n_sink_coords", 8)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        t, d, sz, dp = self.target, self.drafter, self.speczip, self.dpace
        for req in ("num_layers", "hidden_size", "vocab_size", "target_layer_ids", "mask_token_id"):
            if req not in t:
                raise ValueError(f"profile {self.profile_id!r}: target.{req} missing")
        num_layers = int(t["num_layers"])
        if num_layers < 2:
            raise ValueError(f"profile {self.profile_id!r}: target.num_layers must be >= 2")
        taps = [int(x) for x in t["target_layer_ids"]]
        if not taps or any(not (0 <= tid < num_layers) for tid in taps):
            raise ValueError(f"target_layer_ids {taps} invalid for num_layers={num_layers}")
        if len(set(taps)) != len(taps):
            raise ValueError(f"duplicate target_layer_ids: {taps}")

        core_s, core_e = self.loop_core_range
        if not (0 <= core_s < core_e <= num_layers):
            raise ValueError(
                f"invalid loop_core_range=({core_s}, {core_e}) for num_layers={num_layers}"
            )

        fc_bias = bool(d.get("fc_bias", False))
        basis_mode = str(sz.get("basis_mode", "mean_in_subspace"))
        if basis_mode not in VALID_BASIS_MODES:
            raise ValueError(f"speczip.basis_mode {basis_mode!r} not in {VALID_BASIS_MODES}")
        if not fc_bias and basis_mode == "centered" and sz.get("fold_fc_on_export", True):
            raise ValueError(
                "fc_bias=False cannot use centered basis_mode with fold_fc_on_export=True; "
                "use basis_mode='mean_in_subspace' or 'uncentered'"
            )

        lw = str(dp.get("loss_weighting", "dpace"))
        if lw not in VALID_LOSS_WEIGHTINGS:
            raise ValueError(f"dpace.loss_weighting {lw!r} not in {VALID_LOSS_WEIGHTINGS}")
        norm = str(dp.get("dpace_norm", "valid_tokens"))
        if norm not in VALID_DPACE_NORMS:
            raise ValueError(f"dpace.dpace_norm {norm!r} not in {VALID_DPACE_NORMS}")
        sw = str(dp.get("selector_weighting", "fixed"))
        if sw not in VALID_SELECTOR_WEIGHTINGS:
            raise ValueError(f"dpace.selector_weighting {sw!r} not in {VALID_SELECTOR_WEIGHTINGS}")

        kv_v = str(self.gates.get("kv_cache_dtype", "q8_0")).lower()
        if kv_v in FORBIDDEN_KV_V_DTYPES:
            raise ValueError(
                f"gates.kv_cache_dtype={kv_v!r} forbidden (4-bit V-cache triggers "
                "deterministic repetition loops on Qwen3.8-27B per E-03; use q8_0 or f16)"
            )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "profile_id": self.profile_id,
            "base_model": self.base_model,
            "arch_family": self.arch_family,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "full_attention_interval": self.full_attention_interval,
            "target_layer_ids": [int(x) for x in self.target["target_layer_ids"]],
            "gguf_tap_layer_input_ids": self.tap_layer_input_ids(),
            "wsp_dense_layers": self.resolved_wsp_dense_layers(),
            "wsp_sparse_layers": self.resolved_wsp_sparse_layers(),
            "loop_core_range": list(self.loop_core_range),
            "coda_lora_layers": self.coda_lora_layers,
            "template_wire_format": self.tune.get("template_wire_format", "xml_function"),
        }


def load_tune_profile(
    path: Path | str = DEFAULT_MODEL_PROFILE_YAML,
    *,
    profile_name: str | None = None,
    overrides: Sequence[str] | None = None,
) -> TuneProfile:
    """Load and validate a `TuneProfile` from `model_profile.yaml` (or standalone YAML)."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"profile YAML {p} must deserialize to a mapping")

    resolved_name = profile_name or raw.get("default_profile") or str(raw.get("profile_id", "custom"))
    selected = resolve_profile_dict(raw, profile_name=profile_name)
    selected = _apply_dotted_overrides(selected, list(overrides) if overrides else None)

    target = dict(selected.get("target", {}))
    # Support standalone unified-pipeline YAML style (expected_num_layers at top level).
    if "num_layers" not in target and "expected_num_layers" in selected:
        target["num_layers"] = int(selected["expected_num_layers"])
    target.setdefault("hidden_size", 5120)
    target.setdefault("vocab_size", 248320)
    if "target_layer_ids" not in target and "num_layers" in target:
        n = int(target["num_layers"])
        target["target_layer_ids"] = sorted({
            min(n - 1, max(0, int(round(frac * (n - 1)))))
            for frac in (5 / 63, 19 / 63, 33 / 63, 47 / 63, 61 / 63)
        })
    target.setdefault("mask_token_id", 248070)
    target.setdefault("hc_streams", 1)

    drafter = dict(selected.get("drafter", {}))
    drafter.setdefault("fc_bias", False)
    drafter.setdefault("block_size", 16)
    if "drafter_recal" in selected and isinstance(selected["drafter_recal"], dict):
        dr = selected["drafter_recal"]
        if dr.get("warm_start_from") and not drafter.get("warm_start_from"):
            drafter["warm_start_from"] = dr["warm_start_from"]

    speczip = dict(selected.get("speczip", {}))
    speczip.setdefault("enabled", True)
    speczip.setdefault("target_ratio", 16.0)
    speczip.setdefault("basis_mode", "mean_in_subspace")
    speczip.setdefault("min_bits", 0)
    speczip.setdefault("max_bits", 8)
    speczip.setdefault("clip_sigma", 3.0)
    speczip.setdefault("escape_frac", 0.0012)
    speczip.setdefault("n_sink_coords", 8)
    speczip.setdefault("fold_fc_on_export", True)
    speczip.setdefault("cache_backend", "speczip_epyc_ram")

    dpace = dict(selected.get("dpace", {}))
    dpace.setdefault("loss_weighting", "dpace")
    dpace.setdefault("dpace_alpha", 0.5)
    dpace.setdefault("dpace_norm", "valid_tokens")
    dpace.setdefault("selector_weighting", "fixed")
    dpace.setdefault("objective", "ce")

    gates = dict(selected.get("gates", {}))
    gates.setdefault("dare_delta_p90_max", DARE_DELTA_P90_MAX)
    gates.setdefault("dare_max_large_frac", DARE_MAX_LARGE_FRAC)
    gates.setdefault("dare_max_rel_fro", DARE_MAX_REL_FRO)
    gates.setdefault("dare_min_sparsity", 0.0)
    gates.setdefault("max_kld", 0.015)
    gates.setdefault("kld_h80_ratio_warn", 4.0)
    gates.setdefault("r_len_pass", 1.10)
    gates.setdefault("r_len_fail", 1.25)
    gates.setdefault("think_close_drop_max_pp", 3.0)
    gates.setdefault("hard_loop_rate_max", 0.02)
    gates.setdefault("whitespace_tail_delta_max", 0.01)
    gates.setdefault("max_harmless_ablate_kld", ARDITI_KL_MAX)
    gates.setdefault("max_wsp_arditi_cos", WSP_ARDITI_COS_MAX)
    gates.setdefault("kv_cache_dtype", "q8_0")
    gates.setdefault("target_speedup_floor", 2.2)
    gates.setdefault("min_zero_shot_accept", 0.55)
    gates.setdefault(
        "llama_flags",
        ["--no-spec-draft-backend-sampling", "--temp", "0.6", "--min-p", "0.05", "--presence-penalty", "1.0"],
    )

    tune = dict(selected.get("tune", {}))
    tune.setdefault("template_wire_format", selected.get("template_wire_format", "xml_function"))
    tune.setdefault("freeze_patterns", list(DEFAULT_FREEZE_PATTERNS))
    tune.setdefault("tagalong_files", list(DEFAULT_TAGALONG_FILES))
    tune.setdefault("depth_alpha", [0.12, 0.48])
    tune.setdefault("ties_density", 0.20)
    tune.setdefault("della_density", 0.50)
    tune.setdefault("della_epsilon", 0.20)
    tune.setdefault("dare_density", 0.50)
    tune.setdefault("signal_beta", 1.0)
    if "expected_gguf_tensors_with_mtp" in selected:
        tune["expected_gguf_tensors_with_mtp"] = selected["expected_gguf_tensors_with_mtp"]

    wsp_edit = dict(selected.get("wsp_edit", {}))
    wsp_edit.setdefault("enabled", True)
    wsp_edit.setdefault("mode", "add_rank1_down_proj")
    wsp_edit.setdefault("layer_selector", "even_linear_attn_mid_late")
    wsp_edit.setdefault("sparse_layer_selector", "post_loop_full_attn")
    wsp_edit.setdefault("dense_alpha", 0.10)
    wsp_edit.setdefault("sparse_alpha", 2.5)
    wsp_edit.setdefault("sparse_k", 64)
    wsp_edit.setdefault("require_random_orthogonal_control", True)

    arditi = dict(selected.get("arditi", {}))
    arditi.setdefault("method", "maya_ik2_dual_orthonormal")
    arditi.setdefault("scope", "visit_both")
    arditi.setdefault("site", "stream_both")
    arditi.setdefault("scale", 1.0)
    arditi.setdefault("bell_taper_beta", 0.0)
    arditi.setdefault("runtime_external_bank", True)

    looped = dict(selected.get("looped", {}))
    looped.setdefault("num_passes", 3)
    looped.setdefault("t_max", 4)
    looped.setdefault("loopcd_omega", 0.15)
    looped.setdefault("loopcd_ref", "prev")
    looped.setdefault("thinking_only_cd", True)

    prof = TuneProfile(
        profile_name=str(resolved_name),
        profile_id=str(selected["profile_id"]),
        base_model=str(selected["base_model"]),
        arch_family=str(selected["arch_family"]),
        target=target,
        drafter=drafter,
        speczip=speczip,
        dpace=dpace,
        gates=gates,
        tune=tune,
        wsp_edit=wsp_edit,
        arditi=arditi,
        looped=looped,
        parents_cfg=list(selected.get("parents", [])),
    )
    prof.validate()
    return prof


# ---------------------------------------------------------------------------
# Streaming Multi-Shard Safetensors I/O (bit-exact BF16 + O(1) shard RSS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorEntry:
    name: str
    shard_path: Path
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1


def parse_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Read only the JSON header of a `.safetensors` file without loading weights."""
    with path.open("rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        header_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if header_len == 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header_len={header_len}")
        header_raw = fh.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"{path}: truncated safetensors header payload")
    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")
    return header, 8 + header_len


def _decode_raw_to_f32(raw: bytes | memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype not in _ST_DTYPE_INFO:
        raise ValueError(f"unsupported safetensors dtype {dtype!r}")
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.dtype("<u2")).reshape(shape)
        return bf16_to_f32(u16)
    _, np_dt = _ST_DTYPE_INFO[dtype]
    assert np_dt is not None
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
    return arr.astype(np.float32, copy=True)


def _encode_f32_to_raw(arr: np.ndarray, dtype: str) -> bytes:
    if dtype not in _ST_DTYPE_INFO:
        raise ValueError(f"unsupported safetensors dtype {dtype!r}")
    if dtype == "BF16":
        return np.ascontiguousarray(f32_to_bf16(arr), dtype=np.dtype("<u2")).tobytes()
    _, np_dt = _ST_DTYPE_INFO[dtype]
    assert np_dt is not None
    return np.ascontiguousarray(arr, dtype=np_dt).tobytes()


class ShardedSafetensorsCheckpoint:
    """Streaming mmap reader for single-file or multi-shard HF safetensors directories.

    Holds at most ONE mmap'd shard handle open at a time (matching `mergekit`'s
    `LazyTensorLoader` < 25 GB peak RSS streaming budget).
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.tensors: dict[str, TensorEntry] = {}
        self.shards: list[Path] = []
        self._active_shard: Path | None = None
        self._active_file: Any = None
        self._active_mmap: mmap.mmap | None = None
        self._index_checkpoint()

    def _index_checkpoint(self) -> None:
        if self.root.is_file() and self.root.suffix == ".safetensors":
            shard_files = [self.root]
            expected_map: dict[str, Path] | None = None
        elif self.root.is_dir():
            idx_path = self.root / "model.safetensors.index.json"
            if idx_path.is_file():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map", {})
                if not isinstance(wmap, dict) or not wmap:
                    raise ValueError(f"{idx_path}: empty or invalid weight_map")
                shard_names = sorted(set(wmap.values()))
                shard_files = [self.root / s for s in shard_names]
                expected_map = {k: self.root / v for k, v in wmap.items()}
            else:
                single = self.root / "model.safetensors"
                if single.is_file():
                    shard_files = [single]
                else:
                    shard_files = sorted(self.root.glob("*.safetensors"))
                expected_map = None
        else:
            raise FileNotFoundError(f"safetensors checkpoint not found: {self.root}")

        if not shard_files:
            raise FileNotFoundError(f"no .safetensors files found in {self.root}")

        for sf in shard_files:
            if not sf.is_file():
                raise FileNotFoundError(f"indexed shard missing: {sf}")
            header, data_base = parse_safetensors_header(sf)
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if not isinstance(meta, dict):
                    raise ValueError(f"{sf}: malformed tensor metadata for {name!r}")
                dtype = str(meta["dtype"])
                shape = tuple(int(x) for x in meta["shape"])
                off_s, off_e = (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))
                if expected_map is not None and name in expected_map and expected_map[name] != sf:
                    continue
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor {name!r} across shards in {self.root}")
                self.tensors[name] = TensorEntry(
                    name=name,
                    shard_path=sf,
                    dtype=dtype,
                    shape=shape,
                    data_start=data_base + off_s,
                    data_end=data_base + off_e,
                )
        self.shards = shard_files

    def _close_active(self) -> None:
        if self._active_mmap is not None:
            self._active_mmap.close()
            self._active_mmap = None
        if self._active_file is not None:
            self._active_file.close()
            self._active_file = None
        self._active_shard = None

    def close(self) -> None:
        self._close_active()

    def __enter__(self) -> "ShardedSafetensorsCheckpoint":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ensure_shard(self, shard_path: Path) -> mmap.mmap:
        if self._active_shard != shard_path or self._active_mmap is None:
            self._close_active()
            fh = shard_path.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._active_shard = shard_path
            self._active_file = fh
            self._active_mmap = mm
        return self._active_mmap

    def keys(self) -> list[str]:
        return sorted(self.tensors.keys())

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def entry(self, name: str) -> TensorEntry:
        return self.tensors[name]

    def read_raw(self, name: str) -> tuple[bytes, str, tuple[int, ...]]:
        e = self.tensors[name]
        mm = self._ensure_shard(e.shard_path)
        return bytes(mm[e.data_start : e.data_end]), e.dtype, e.shape

    def read_f32(self, name: str) -> np.ndarray:
        e = self.tensors[name]
        mm = self._ensure_shard(e.shard_path)
        view = memoryview(mm)[e.data_start : e.data_end]
        try:
            return _decode_raw_to_f32(view, e.dtype, e.shape)
        finally:
            view.release()

    def tensor_sha256(self, name: str) -> str:
        e = self.tensors[name]
        mm = self._ensure_shard(e.shard_path)
        view = memoryview(mm)[e.data_start : e.data_end]
        try:
            return sha256_bytes(view)
        finally:
            view.release()


class ShardedSafetensorsWriter:
    """Streaming writer emitting spec-compliant multi-shard `.safetensors` + index JSON."""

    def __init__(
        self,
        out_dir: Path | str,
        *,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.metadata = {"format": "pt", **(metadata or {})}
        self._buf: list[tuple[str, str, tuple[int, ...], bytes]] = []
        self._buf_bytes = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.total_size = 0
        self.tensor_sha256s: dict[str, str] = {}

    def add_raw(self, name: str, raw: bytes, dtype: str, shape: tuple[int, ...]) -> str:
        if dtype not in _ST_DTYPE_INFO:
            raise ValueError(f"unsupported dtype {dtype!r} for {name!r}")
        expected_bytes = _ST_DTYPE_INFO[dtype][0] * (math.prod(shape) if shape else 1)
        if len(raw) != expected_bytes:
            raise ValueError(
                f"{name!r}: raw byte len {len(raw)} != expected {expected_bytes} "
                f"for dtype={dtype}, shape={shape}"
            )
        if self._buf and (self._buf_bytes + len(raw) > self.max_shard_bytes):
            self._flush_shard()
        digest = sha256_bytes(raw)
        self.tensor_sha256s[name] = digest
        self._buf.append((name, dtype, shape, raw))
        self._buf_bytes += len(raw)
        self.total_size += len(raw)
        return digest

    def add_f32(self, name: str, arr: np.ndarray, *, dtype: str = "BF16") -> str:
        if not np.all(np.isfinite(arr)):
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            raise VerificationError(
                f"refusing to write non-finite tensor {name!r}: nan={n_nan}, inf={n_inf}"
            )
        raw = _encode_f32_to_raw(arr, dtype)
        return self.add_raw(name, raw, dtype, tuple(int(x) for x in arr.shape))

    def _flush_shard(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_shards) + 1
        tmp_path = self.out_dir / f".shard_tmp_{idx:05d}.safetensors"
        header: dict[str, Any] = {"__metadata__": dict(self.metadata)}
        offset = 0
        names: list[str] = []
        for name, dtype, shape, raw in self._buf:
            end = offset + len(raw)
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [offset, end],
            }
            offset = end
            names.append(name)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces to 8-byte alignment per safetensors best practice.
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        with tmp_path.open("wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for _, _, _, raw in self._buf:
                fh.write(raw)
        self._temp_shards.append((tmp_path, names))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> dict[str, Any]:
        self._flush_shard()
        n_shards = len(self._temp_shards)
        if n_shards == 0:
            raise ValueError("cannot finalize empty safetensors checkpoint")

        weight_map: dict[str, str] = {}
        shard_files: list[str] = []
        if n_shards == 1:
            tmp_path, names = self._temp_shards[0]
            final_name = "model.safetensors"
            final_path = self.out_dir / final_name
            tmp_path.replace(final_path)
            shard_files.append(final_name)
            for tname in names:
                weight_map[tname] = final_name
        else:
            for i, (tmp_path, names) in enumerate(self._temp_shards, start=1):
                final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
                final_path = self.out_dir / final_name
                tmp_path.replace(final_path)
                shard_files.append(final_name)
                for tname in names:
                    weight_map[tname] = final_name
            index_obj = {
                "metadata": {"total_size": self.total_size},
                "weight_map": weight_map,
            }
            (self.out_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_obj, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        return {
            "out_dir": str(self.out_dir),
            "n_shards": n_shards,
            "shard_files": shard_files,
            "n_tensors": len(weight_map),
            "total_size_bytes": self.total_size,
            "index_file": (
                str(self.out_dir / "model.safetensors.index.json") if n_shards > 1 else None
            ),
        }


def copy_stock_tagalong_files(
    base_dir: Path,
    out_dir: Path,
    tagalong_files: Sequence[str] = DEFAULT_TAGALONG_FILES,
    *,
    validate_config_json: bool = True,
    allow_auto_map: bool = False,
) -> list[str]:
    """Copy stock base config/tokenizer/preprocessor/chat_template files (fixing mergekit Gotcha 2).

    Validates `config.json` through `gguf_security_gate.audit_config_json` (CVE-2026-93348)
    before propagating it to output checkpoints.
    """
    copied: list[str] = []
    if not base_dir.is_dir():
        return copied
    for rel in tagalong_files:
        src = base_dir / rel
        if src.is_file():
            if validate_config_json and Path(rel).name == "config.json":
                gate = _load_gguf_security_gate()
                cfg_rep = gate.audit_config_json(src, allow_auto_map=allow_auto_map)
                if cfg_rep.verdict != "CLEAN":
                    details = "; ".join(f"{f.category}:{f.description}" for f in cfg_rep.findings)
                    raise SupplyChainPreflightError(
                        f"Refusing to propagate unsafe config.json {src} "
                        f"(verdict={cfg_rep.verdict}): {details or cfg_rep.error}"
                    )
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)
    return copied


# ---------------------------------------------------------------------------
# Direct Q8_0 GGUF -> FP32 -> Q8_0 Streaming I/O (zero external `gguf` dep)
# ---------------------------------------------------------------------------


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _gguf_tensor_nbytes(gguf_dims: tuple[int, ...], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"unsupported/unknown GGML tensor type id={ggml_type}")
    _, blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
    numel = math.prod(gguf_dims) if gguf_dims else 1
    if blk_elems > 1:
        if numel % blk_elems != 0:
            raise ValueError(
                f"tensor numel={numel} (gguf_dims={gguf_dims}) not divisible by block size {blk_elems}"
            )
        if gguf_dims and (gguf_dims[0] % blk_elems != 0):
            raise ValueError(
                f"tensor innermost gguf_dims[0]={gguf_dims[0]} not divisible by block size {blk_elems}"
            )
    return (numel // blk_elems) * blk_bytes


def dequantize_q8_0_to_f32(
    raw: bytes | memoryview | bytearray | np.ndarray,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Dequantize GGML `Q8_0` 32-element blocks (`fp16_scale * int8_qs`) to contiguous FP32.

    `shape` is in NumPy C-order (`tuple(reversed(gguf_dims))`), so `shape[-1]` is the
    fastest-varying GGML `ne[0]` dimension along which 32-element blocks are packed.
    """
    numel = math.prod(shape) if shape else 1
    if numel <= 0:
        return np.empty(shape, dtype=np.float32)
    if numel % QK8_0 != 0:
        raise ValueError(f"Q8_0 tensor numel={numel} (shape={shape}) must be divisible by {QK8_0}")
    if shape and (shape[-1] % QK8_0 != 0):
        raise ValueError(
            f"Q8_0 innermost dimension shape[-1]={shape[-1]} (shape={shape}) must be divisible by {QK8_0}"
        )
    n_blocks = numel // QK8_0
    expected_bytes = n_blocks * Q8_0_BLOCK_BYTES
    buf = memoryview(raw).cast("B")
    try:
        if len(buf) != expected_bytes:
            raise ValueError(
                f"Q8_0 raw byte length {len(buf)} != expected {expected_bytes} "
                f"for shape={shape} ({n_blocks} blocks)"
            )
        blocks = np.frombuffer(buf, dtype=_Q8_0_BLOCK_DTYPE)
        scales = blocks["d"].astype(np.float32)[:, None]
        if not np.all(np.isfinite(scales)):
            n_bad = int((~np.isfinite(scales)).sum())
            raise VerificationError(f"Q8_0 dequant encountered {n_bad} non-finite FP16 scale(s)")
        qs = blocks["qs"].astype(np.float32)
        out = np.where(scales == np.float32(0.0), np.float32(0.0), scales * qs).astype(
            np.float32, copy=False
        )
        if not np.all(np.isfinite(out)):
            raise VerificationError("Q8_0 dequant produced non-finite FP32 values")
        return np.ascontiguousarray(out.reshape(shape), dtype=np.float32)
    finally:
        buf.release()


def quantize_f32_to_q8_0(arr: np.ndarray) -> bytes:
    """Quantize contiguous FP32 tensor into GGML `Q8_0` blocks (`d = amax / 127`, `qs = round(w/d)`).

    Matches `ggml-quants.c:quantize_row_q8_0_ref` (symmetric `[-127, 127]` clamp, C99 `roundf`)
    while guarding zero and FP16-underflow subnormal blocks cleanly: any block whose FP16 scale
    underflows to `0.0` emits canonical positive-zero scale `0x0000` and all-zero `qs` so round-trip
    produces exact `0.0` with zero NaN/Inf and passes `gguf_security_gate.py` Rule 3 dead-block checks.
    """
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        n_nan = int(np.isnan(f32).sum())
        n_inf = int(np.isinf(f32).sum())
        raise VerificationError(f"Q8_0 quantize refused non-finite input: nan={n_nan}, inf={n_inf}")
    if f32.size == 0:
        return b""
    if f32.ndim < 1 or (f32.shape[-1] % QK8_0 != 0) or (f32.size % QK8_0 != 0):
        raise ValueError(
            f"Q8_0 quantize requires innermost dim divisible by {QK8_0}, got shape={f32.shape}"
        )

    blocks = f32.reshape(-1, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    fp16_max = np.float32(np.finfo(np.float16).max)
    d_f32 = np.clip(amax / np.float32(127.0), np.float32(0.0), fp16_max)
    d_f16 = d_f32.astype(np.dtype("<f2"))
    d_eff = d_f16.astype(np.float32)

    nonzero = d_eff > np.float32(0.0)
    # Canonical positive-zero FP16 scale (never -0.0) on zero / subnormal-underflow blocks.
    d_f16 = np.where(nonzero, d_f16, np.float16(0.0)).astype(np.dtype("<f2"))
    safe_d = np.where(nonzero, d_eff, np.float32(1.0))
    inv_d = np.where(nonzero, np.float32(1.0) / safe_d, np.float32(0.0))

    scaled = blocks * inv_d[:, None]
    # Exact C99 roundf (round-half-away-from-zero), clamped strictly to [-127, 127].
    rounded = np.trunc(scaled + np.copysign(np.float32(0.5), scaled))
    qs = np.clip(rounded, np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    if not np.all(nonzero):
        qs[~nonzero, :] = 0

    out = np.empty(blocks.shape[0], dtype=_Q8_0_BLOCK_DTYPE)
    out["d"] = d_f16
    out["qs"] = qs
    return out.tobytes()


def _decode_gguf_raw_to_f32(
    raw: bytes | memoryview,
    dtype: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    if dtype == "Q8_0":
        return dequantize_q8_0_to_f32(raw, shape)
    if dtype == "F32":
        out = np.frombuffer(raw, dtype=np.dtype("<f4")).reshape(shape).copy()
        if not np.all(np.isfinite(out)):
            raise VerificationError(f"GGUF F32 tensor shape={shape} contains NaN/Inf")
        return out
    if dtype == "F16":
        out = np.frombuffer(raw, dtype=np.dtype("<f2")).reshape(shape).astype(np.float32, copy=True)
        if not np.all(np.isfinite(out)):
            raise VerificationError(f"GGUF F16 tensor shape={shape} contains NaN/Inf")
        return out
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.dtype("<u2")).reshape(shape)
        out = bf16_to_f32(u16)
        if not np.all(np.isfinite(out)):
            raise VerificationError(f"GGUF BF16 tensor shape={shape} contains NaN/Inf")
        return out
    raise ValueError(
        f"unsupported GGUF tensor dtype {dtype!r} for FP32 streaming merge "
        f"(supported: {sorted(GGUF_MERGEABLE_DTYPES)})"
    )


def _encode_f32_to_gguf_raw(arr: np.ndarray, dtype: str) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        n_nan = int(np.isnan(f32).sum())
        n_inf = int(np.isinf(f32).sum())
        raise VerificationError(f"refusing to write non-finite GGUF tensor: nan={n_nan}, inf={n_inf}")
    if dtype == "Q8_0":
        return quantize_f32_to_q8_0(f32)
    if dtype == "F32":
        return f32.astype(np.dtype("<f4"), copy=False).tobytes()
    if dtype == "F16":
        f16 = f32.astype(np.dtype("<f2"))
        if not np.all(np.isfinite(f16)):
            raise VerificationError("FP32 -> F16 overflow produced non-finite GGUF tensor values")
        return np.ascontiguousarray(f16, dtype=np.dtype("<f2")).tobytes()
    if dtype == "BF16":
        return np.ascontiguousarray(f32_to_bf16(f32), dtype=np.dtype("<u2")).tobytes()
    raise ValueError(
        f"unsupported GGUF output tensor dtype {dtype!r} "
        f"(supported: {sorted(GGUF_MERGEABLE_DTYPES)})"
    )


def _encode_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_gguf_kv(key: str, value: Any) -> bytes:
    """Encode a single GGUF v3 metadata KV entry using pure stdlib `struct`."""
    out = bytearray(_encode_gguf_str(key))
    if isinstance(value, bool):
        out += struct.pack("<IB", _GGUF_VTYPE_BOOL, 1 if value else 0)
    elif isinstance(value, str):
        out += struct.pack("<I", _GGUF_VTYPE_STRING) + _encode_gguf_str(value)
    elif isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            out += struct.pack("<II", _GGUF_VTYPE_UINT32, value)
        elif 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            out += struct.pack("<IQ", _GGUF_VTYPE_UINT64, value)
        elif -0x80000000 <= value <= 0x7FFFFFFF:
            out += struct.pack("<Ii", _GGUF_VTYPE_INT32, value)
        else:
            out += struct.pack("<Iq", _GGUF_VTYPE_INT64, value)
    elif isinstance(value, float):
        out += struct.pack("<If", _GGUF_VTYPE_FLOAT32, value)
    elif isinstance(value, (list, tuple)):
        if not value:
            out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_STRING, 0)
        elif all(isinstance(x, str) for x in value):
            out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_STRING, len(value))
            for item in value:
                out += _encode_gguf_str(item)
        elif all(isinstance(x, bool) for x in value):
            out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_BOOL, len(value))
            for item in value:
                out += struct.pack("<B", 1 if item else 0)
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            if all(-0x80000000 <= x <= 0x7FFFFFFF for x in value):
                out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_INT32, len(value))
                out += struct.pack(f"<{len(value)}i", *value)
            else:
                out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_INT64, len(value))
                out += struct.pack(f"<{len(value)}q", *value)
        elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            out += struct.pack("<IIQ", _GGUF_VTYPE_ARRAY, _GGUF_VTYPE_FLOAT32, len(value))
            out += struct.pack(f"<{len(value)}f", *(float(x) for x in value))
        else:
            raise TypeError(f"unsupported GGUF KV array element types for key={key!r}")
    else:
        raise TypeError(f"unsupported GGUF KV value type {type(value).__name__} for key={key!r}")
    return bytes(out)


@dataclass(frozen=True)
class GGUFKVEntry:
    key: str
    value_type: int
    start_offset: int
    end_offset: int
    value: Any = None


@dataclass(frozen=True)
class GGUFTensorEntry:
    name: str
    gguf_dims: tuple[int, ...]  # GGML order (ne[0] fastest-varying)
    shape: tuple[int, ...]  # NumPy C-order = tuple(reversed(gguf_dims))
    ggml_type: int
    dtype: str
    rel_offset: int
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1


@dataclass
class GGUFHeader:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    kv_section_start: int
    kv_section_end: int
    tensor_dir_end: int
    data_section_offset: int
    expected_eof_offset: int
    file_size: int
    kv_entries: list[GGUFKVEntry]
    metadata: dict[str, Any]
    tensors: dict[str, GGUFTensorEntry]
    tensor_order: list[str]

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", ""))


def parse_gguf_header(path: Path | str) -> GGUFHeader:
    """Fast header-only GGUF v2/v3 parser (zero weight reads, skips large vocab arrays via seek)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 24:
        raise ValueError(f"{p}: truncated GGUF header (size={file_size} B)")

    with p.open("rb") as fh:
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{p}: invalid GGUF magic {magic!r} (expected {GGUF_MAGIC!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", fh.read(20))
        if version not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")

        def _read_exact(n: int) -> bytes:
            data = fh.read(n)
            if len(data) != n:
                raise ValueError(f"{p}: unexpected EOF reading {n} bytes at offset {fh.tell()}")
            return data

        def _read_str(*, max_decode: int = 262_144) -> str | None:
            n = struct.unpack("<Q", _read_exact(8))[0]
            if n > file_size - fh.tell():
                raise ValueError(f"{p}: implausible GGUF string length {n}")
            if n <= max_decode:
                return _read_exact(n).decode("utf-8", errors="replace")
            fh.seek(n, os.SEEK_CUR)
            return None

        def _read_or_skip_val(vtype: int, *, decode_strings: bool = True) -> Any:
            if vtype in _GGUF_SCALAR_FORMATS:
                fmt, sz = _GGUF_SCALAR_FORMATS[vtype]
                val = struct.unpack(fmt, _read_exact(sz))[0]
                return bool(val) if vtype == _GGUF_VTYPE_BOOL else val
            if vtype == _GGUF_VTYPE_STRING:
                if decode_strings:
                    return _read_str(max_decode=262_144)
                n = struct.unpack("<Q", _read_exact(8))[0]
                fh.seek(n, os.SEEK_CUR)
                return None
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
                        _read_or_skip_val(elem_type, decode_strings=False)
                return None
            raise ValueError(f"{p}: unknown GGUF metadata value_type={vtype}")

        kv_section_start = fh.tell()
        kv_entries: list[GGUFKVEntry] = []
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            entry_start = fh.tell()
            key = _read_str(max_decode=65_536)
            if key is None:
                raise ValueError(f"{p}: oversized GGUF metadata key at offset {entry_start}")
            vtype = struct.unpack("<I", _read_exact(4))[0]
            val = _read_or_skip_val(vtype, decode_strings=True)
            entry_end = fh.tell()
            kv_entries.append(
                GGUFKVEntry(
                    key=key,
                    value_type=vtype,
                    start_offset=entry_start,
                    end_offset=entry_end,
                    value=val,
                )
            )
            if val is not None:
                metadata[key] = val
        kv_section_end = fh.tell()

        raw_align = metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        alignment = int(raw_align) if isinstance(raw_align, int) else GGUF_DEFAULT_ALIGNMENT
        if alignment < 1 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"{p}: invalid GGUF general.alignment={alignment}")

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            tname = _read_str(max_decode=65_536)
            if tname is None:
                raise ValueError(f"{p}: oversized GGUF tensor name")
            n_dims = struct.unpack("<I", _read_exact(4))[0]
            if n_dims > 8:
                raise ValueError(f"{p}: implausible n_dims={n_dims} for tensor {tname!r}")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(8 * n_dims))
            ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(12))
            raw_tensors.append((tname, dims, ggml_type, rel_offset))
        tensor_dir_end = fh.tell()

    data_section_offset = _align_up(tensor_dir_end, alignment)
    tensors: dict[str, GGUFTensorEntry] = {}
    tensor_order: list[str] = []
    expected_eof = data_section_offset

    for tname, gguf_dims, ggml_type, rel_offset in raw_tensors:
        if tname in tensors:
            raise ValueError(f"{p}: duplicate GGUF tensor name {tname!r}")
        if ggml_type in GGML_TYPE_INFO:
            dtype_name = GGML_TYPE_INFO[ggml_type][0]
            nbytes = _gguf_tensor_nbytes(gguf_dims, ggml_type)
        else:
            dtype_name = f"UNKNOWN_{ggml_type}"
            nbytes = 0
        data_start = data_section_offset + rel_offset
        data_end = data_start + nbytes
        if nbytes > 0 and data_end > file_size:
            raise ValueError(
                f"{p}: tensor {tname!r} range [{data_start}, {data_end}) exceeds file_size={file_size}"
            )
        if data_end > expected_eof:
            expected_eof = data_end
        np_shape = tuple(reversed(gguf_dims))
        tensors[tname] = GGUFTensorEntry(
            name=tname,
            gguf_dims=gguf_dims,
            shape=np_shape,
            ggml_type=ggml_type,
            dtype=dtype_name,
            rel_offset=rel_offset,
            data_start=data_start,
            data_end=data_end,
        )
        tensor_order.append(tname)

    return GGUFHeader(
        path=p,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        alignment=alignment,
        kv_section_start=kv_section_start,
        kv_section_end=kv_section_end,
        tensor_dir_end=tensor_dir_end,
        data_section_offset=data_section_offset,
        expected_eof_offset=expected_eof,
        file_size=file_size,
        kv_entries=kv_entries,
        metadata=metadata,
        tensors=tensors,
        tensor_order=tensor_order,
    )


class GGUFCheckpoint:
    """Streaming read-only mmap reader for single-file GGUF (`Q8_0`/`F32`/`F16`/`BF16`).

    Provides duck-type parity with `ShardedSafetensorsCheckpoint` (`keys`, `entry`,
    `read_raw`, `read_f32`, `tensor_sha256`) while keeping only one tensor resident at a time.
    """

    def __init__(self, path: Path | str) -> None:
        self.root = Path(path)
        self.header = parse_gguf_header(self.root)
        self.tensors = self.header.tensors
        self._file: Any = None
        self._mmap: mmap.mmap | None = None

    def _ensure_mmap(self) -> mmap.mmap:
        if self._mmap is None:
            fh = self.root.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._file = fh
            self._mmap = mm
        return self._mmap

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "GGUFCheckpoint":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return sorted(self.tensors.keys())

    def tensor_names_in_order(self) -> list[str]:
        return list(self.header.tensor_order)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def entry(self, name: str) -> GGUFTensorEntry:
        return self.tensors[name]

    def read_raw(self, name: str) -> tuple[bytes, str, tuple[int, ...]]:
        e = self.tensors[name]
        mm = self._ensure_mmap()
        return bytes(mm[e.data_start : e.data_end]), e.dtype, e.shape

    def read_f32(self, name: str) -> np.ndarray:
        e = self.tensors[name]
        mm = self._ensure_mmap()
        view = memoryview(mm)[e.data_start : e.data_end]
        try:
            return _decode_gguf_raw_to_f32(view, e.dtype, e.shape)
        finally:
            view.release()

    def tensor_sha256(self, name: str) -> str:
        e = self.tensors[name]
        mm = self._ensure_mmap()
        view = memoryview(mm)[e.data_start : e.data_end]
        try:
            return sha256_bytes(view)
        finally:
            view.release()


class GGUFWriter:
    """O(1)-RAM streaming GGUF v3 writer producing `gguf_security_gate.py`-CLEAN outputs.

    Writes the header, KV section, and aligned tensor directory up front, then streams
    each tensor payload sequentially with zero-filled inter-tensor alignment gaps and
    zero trailing EOF overlay bytes (`file_size == expected_eof_offset`).
    """

    def __init__(
        self,
        out_path: Path | str,
        *,
        tensor_specs: Sequence[tuple[str, tuple[int, ...], str]],
        kv_metadata: dict[str, Any] | None = None,
        raw_kv_bytes: bytes | None = None,
        raw_kv_count: int | None = None,
        alignment: int = GGUF_DEFAULT_ALIGNMENT,
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        if alignment < 1 or (alignment & (alignment - 1)) != 0 or alignment > GGUF_MAX_SAFE_ALIGNMENT:
            raise ValueError(f"invalid GGUF alignment={alignment} (power-of-2 in [1, {GGUF_MAX_SAFE_ALIGNMENT}])")
        if not tensor_specs:
            raise ValueError("GGUFWriter requires at least one tensor spec")

        self.alignment = int(alignment)
        self._tmp_path = self.out_path.with_name(f".{self.out_path.name}.tmp.{os.getpid()}")
        self._fh: Any = None
        self._finalized = False
        self.tensor_sha256s: dict[str, str] = {}
        self.total_tensor_bytes = 0

        # Build KV section bytes (verbatim raw KV blob or freshly encoded KV dict).
        if raw_kv_bytes is not None:
            if raw_kv_count is None:
                raise ValueError("raw_kv_count must accompany raw_kv_bytes")
            kv_blob = raw_kv_bytes
            kv_count = int(raw_kv_count)
        else:
            meta = dict(kv_metadata or {})
            if self.alignment != GGUF_DEFAULT_ALIGNMENT and "general.alignment" not in meta:
                meta["general.alignment"] = self.alignment
            parts = [_encode_gguf_kv(k, v) for k, v in meta.items()]
            kv_blob = b"".join(parts)
            kv_count = len(parts)

        # Plan exact tensor offsets and validate dtypes/shapes before writing header.
        self._planned: list[tuple[str, tuple[int, ...], str, int, int]] = []
        seen_names: set[str] = set()
        rel_cursor = 0
        tensor_dir_parts: list[bytes] = []

        for tname, np_shape, dtype in tensor_specs:
            if tname in seen_names:
                raise ValueError(f"duplicate tensor spec in GGUFWriter: {tname!r}")
            seen_names.add(tname)
            if dtype not in GGML_NAME_TO_TYPE:
                raise ValueError(f"unsupported GGUF dtype {dtype!r} for tensor {tname!r}")
            ggml_type = GGML_NAME_TO_TYPE[dtype]
            shape_t = tuple(int(x) for x in np_shape)
            gguf_dims = tuple(reversed(shape_t))
            nbytes = _gguf_tensor_nbytes(gguf_dims, ggml_type)
            rel_offset = _align_up(rel_cursor, self.alignment)
            rel_cursor = rel_offset + nbytes

            t_entry = bytearray(_encode_gguf_str(tname))
            t_entry += struct.pack("<I", len(gguf_dims))
            t_entry += struct.pack(f"<{len(gguf_dims)}Q", *gguf_dims)
            t_entry += struct.pack("<IQ", ggml_type, rel_offset)
            tensor_dir_parts.append(bytes(t_entry))
            self._planned.append((tname, shape_t, dtype, rel_offset, nbytes))

        self._write_idx = 0
        header_prefix = struct.pack("<4sIQQ", GGUF_MAGIC, 3, len(self._planned), kv_count)
        tensor_dir_blob = b"".join(tensor_dir_parts)
        pre_data_len = len(header_prefix) + len(kv_blob) + len(tensor_dir_blob)
        self.data_section_offset = _align_up(pre_data_len, self.alignment)
        header_pad = self.data_section_offset - pre_data_len

        self._fh = self._tmp_path.open("wb")
        try:
            self._fh.write(header_prefix)
            self._fh.write(kv_blob)
            self._fh.write(tensor_dir_blob)
            if header_pad > 0:
                self._fh.write(b"\x00" * header_pad)
        except Exception:
            self.abort()
            raise

    @classmethod
    def from_base_gguf(
        cls,
        out_path: Path | str,
        base_gguf_path: Path | str,
        *,
        tensor_specs: Sequence[tuple[str, tuple[int, ...], str]] | None = None,
        extra_kv: dict[str, Any] | None = None,
    ) -> "GGUFWriter":
        """Create a streaming writer inheriting exact raw KV metadata from `base_gguf_path`.

        Preserves all base tokenizer/vocab/merges/chat_template bytes verbatim in <5 ms while
        cleanly replacing any keys present in `extra_kv` (zero duplicate KV keys).
        """
        hdr = parse_gguf_header(base_gguf_path)
        overrides = dict(extra_kv or {})
        override_keys = set(overrides.keys())

        with Path(base_gguf_path).open("rb") as fh:
            fh.seek(hdr.kv_section_start)
            base_kv_raw = fh.read(hdr.kv_section_end - hdr.kv_section_start)

        if override_keys:
            kept_chunks: list[bytes] = []
            cursor = hdr.kv_section_start
            n_replaced = 0
            for entry in hdr.kv_entries:
                if entry.key in override_keys:
                    if entry.start_offset > cursor:
                        kept_chunks.append(
                            base_kv_raw[cursor - hdr.kv_section_start : entry.start_offset - hdr.kv_section_start]
                        )
                    cursor = entry.end_offset
                    n_replaced += 1
            if cursor < hdr.kv_section_end:
                kept_chunks.append(base_kv_raw[cursor - hdr.kv_section_start :])
            for k, v in overrides.items():
                kept_chunks.append(_encode_gguf_kv(k, v))
            raw_kv_bytes = b"".join(kept_chunks)
            raw_kv_count = hdr.kv_count - n_replaced + len(overrides)
        else:
            raw_kv_bytes = base_kv_raw
            raw_kv_count = hdr.kv_count

        specs = (
            list(tensor_specs)
            if tensor_specs is not None
            else [(n, hdr.tensors[n].shape, hdr.tensors[n].dtype) for n in hdr.tensor_order]
        )
        return cls(
            out_path,
            tensor_specs=specs,
            raw_kv_bytes=raw_kv_bytes,
            raw_kv_count=raw_kv_count,
            alignment=hdr.alignment,
        )

    def abort(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None
        if not self._finalized and self._tmp_path.exists():
            try:
                self._tmp_path.unlink()
            except OSError:
                pass

    def write_tensor_raw(self, name: str, raw: bytes) -> str:
        if self._fh is None or self._finalized:
            raise RuntimeError("GGUFWriter is already closed or finalized")
        if self._write_idx >= len(self._planned):
            raise ValueError(f"unexpected extra tensor {name!r} past planned count {len(self._planned)}")
        exp_name, _, exp_dtype, rel_offset, exp_nbytes = self._planned[self._write_idx]
        if name != exp_name:
            raise ValueError(f"GGUFWriter expected tensor {exp_name!r}, got {name!r}")
        if len(raw) != exp_nbytes:
            raise ValueError(
                f"tensor {name!r} ({exp_dtype}): raw byte length {len(raw)} != expected {exp_nbytes}"
            )
        target_pos = self.data_section_offset + rel_offset
        cur_pos = self._fh.tell()
        if cur_pos > target_pos:
            raise RuntimeError(f"GGUFWriter cursor {cur_pos} overran target offset {target_pos}")
        if target_pos > cur_pos:
            self._fh.write(b"\x00" * (target_pos - cur_pos))
        self._fh.write(raw)
        digest = sha256_bytes(raw)
        self.tensor_sha256s[name] = digest
        self.total_tensor_bytes += len(raw)
        self._write_idx += 1
        return digest

    def write_tensor_f32(self, name: str, arr: np.ndarray, *, dtype: str | None = None) -> str:
        if self._write_idx >= len(self._planned):
            raise ValueError(f"unexpected extra tensor {name!r}")
        exp_name, exp_shape, exp_dtype, _, _ = self._planned[self._write_idx]
        if name != exp_name:
            raise ValueError(f"GGUFWriter expected tensor {exp_name!r}, got {name!r}")
        target_dtype = dtype or exp_dtype
        if target_dtype != exp_dtype:
            raise ValueError(
                f"tensor {name!r}: write dtype {target_dtype!r} != planned dtype {exp_dtype!r}"
            )
        if tuple(int(x) for x in arr.shape) != exp_shape:
            raise ValueError(
                f"tensor {name!r}: array shape {arr.shape} != planned shape {exp_shape}"
            )
        raw = _encode_f32_to_gguf_raw(arr, target_dtype)
        return self.write_tensor_raw(name, raw)

    def finalize(self) -> dict[str, Any]:
        if self._finalized:
            raise RuntimeError("GGUFWriter already finalized")
        if self._write_idx != len(self._planned):
            self.abort()
            raise RuntimeError(
                f"GGUFWriter incomplete: wrote {self._write_idx}/{len(self._planned)} tensors"
            )
        try:
            self._fh.flush()
            final_size = self._fh.tell()
            self._fh.close()
            self._fh = None
            self._tmp_path.replace(self.out_path)
            self._finalized = True
        except Exception:
            self.abort()
            raise
        return {
            "out_path": str(self.out_path),
            "format": "gguf-q8",
            "gguf_version": 3,
            "alignment": self.alignment,
            "n_tensors": len(self._planned),
            "total_tensor_bytes": self.total_tensor_bytes,
            "file_size_bytes": final_size,
        }


def detect_checkpoint_format(path: Path | str, input_format: str = "auto") -> str:
    """Resolve checkpoint format ('safetensors' or 'gguf-q8') from flag or `.gguf` suffix."""
    fmt = str(input_format or "auto").strip().lower()
    if fmt == "gguf":
        fmt = "gguf-q8"
    if fmt not in ("auto", "safetensors", "gguf-q8"):
        raise ValueError(
            f"unsupported --input-format {input_format!r}; expected 'auto', 'safetensors', or 'gguf-q8'"
        )
    p = Path(path)
    if fmt == "auto":
        if p.is_file() and p.suffix.lower() == ".gguf":
            return "gguf-q8"
        if p.suffix.lower() == ".gguf":
            return "gguf-q8"
        return "safetensors"
    return fmt


def open_checkpoint(
    path: Path | str,
    *,
    input_format: str = "auto",
) -> ShardedSafetensorsCheckpoint | GGUFCheckpoint:
    """Open either a sharded safetensors directory/file or a GGUF file with unified streaming API."""
    resolved = detect_checkpoint_format(path, input_format=input_format)
    if resolved == "gguf-q8":
        return GGUFCheckpoint(path)
    return ShardedSafetensorsCheckpoint(path)


# ---------------------------------------------------------------------------
# Stage 0.0: Supply-Chain Preflight Hook (`gguf_security_gate.py` delegation)
# ---------------------------------------------------------------------------

_GGUF_SECURITY_GATE_MOD: Any | None = None

_INSTALLER_SCRIPT_EXTS: frozenset[str] = frozenset(
    {".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".command"}
)

_INSTALLER_HAZARD_RULES: tuple[tuple[str, str, re.Pattern[str], str], ...] = (
    (
        "CRITICAL",
        "pipe_to_shell",
        re.compile(
            r"(?i)(?:\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b|"
            r"\b(?:ba|z|da|k)?sh\s*<\(\s*(?:curl|wget)\b)"
        ),
        "Remote script piped directly to shell (`curl|bash` / `wget|sh` forbidden on EPYC)",
    ),
    (
        "CRITICAL",
        "powershell_download_exec",
        re.compile(r"(?i)(?:\b(?:irm|iwr|invoke-restmethod|invoke-webrequest)\b[^\n|]*\|\s*iex\b|\biex\s*\()"),
        "PowerShell download-and-execute (`irm|iex` / `iex(...)`) forbidden",
    ),
    (
        "CRITICAL",
        "quarantine_strip",
        re.compile(r"(?i)\bxattr\s+[^\n]*-d\s+com\.apple\.quarantine\b"),
        "Strips OS quarantine attribute (`xattr -d com.apple.quarantine`, e.g. loopedqwen install_mac.sh)",
    ),
    (
        "HIGH",
        "unpinned_branch_download",
        re.compile(
            r"(?i)(?:raw\.githubusercontent\.com/[^/\s]+/[^/\s]+/(?:main|master|HEAD)/|"
            r"github\.com/[^/\s]+/[^/\s]+/releases/latest/download/)"
        ),
        "Downloads from floating branch/latest release without a 40-hex commit pin",
    ),
    (
        "HIGH",
        "floating_package_exec",
        re.compile(r"(?i)(?:\bnpx\s+-y\b|\bpip3?\s+install\b[^\n]*git\+https?://[^\s@]+(?:\s|$))"),
        "Unpinned floating remote installer (`npx -y` or unpinned `pip install git+https://`)",
    ),
)

_UNVERIFIED_NATIVE_BIN_RE = re.compile(
    r"(?i)\b(?:curl|wget)\b[^\n]*(?:\.dylib|\.so(?:\.\d+)*|\.dll|\.exe)\b"
)
_SHA256_CHECK_RE = re.compile(r"(?i)\b(?:sha256sum|shasum\s+-a\s+256|openssl\s+dgst\s+-sha256|hashlib\.sha256)\b")


def _load_gguf_security_gate() -> Any:
    """Dynamically load `/workspace/scripts/utils/gguf_security_gate.py` without modifying it."""
    global _GGUF_SECURITY_GATE_MOD
    if _GGUF_SECURITY_GATE_MOD is not None:
        return _GGUF_SECURITY_GATE_MOD

    candidates: list[Path] = []
    env_root = os.environ.get("EPYC_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "scripts" / "utils" / "gguf_security_gate.py")
    candidates.append(Path("/workspace/scripts/utils/gguf_security_gate.py"))
    for anc in Path(__file__).resolve().parents:
        candidates.append(anc / "scripts" / "utils" / "gguf_security_gate.py")

    gate_path = next((p for p in candidates if p.is_file()), None)
    if gate_path is None:
        raise SupplyChainPreflightError(
            "Stage 0.0 fail-closed: unable to locate scripts/utils/gguf_security_gate.py"
        )

    mod_name = "epyc_gguf_security_gate"
    if mod_name in sys.modules:
        _GGUF_SECURITY_GATE_MOD = sys.modules[mod_name]
        return _GGUF_SECURITY_GATE_MOD

    spec = importlib.util.spec_from_file_location(mod_name, gate_path)
    if spec is None or spec.loader is None:
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: could not build import spec for {gate_path}"
        )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _GGUF_SECURITY_GATE_MOD = mod
    return mod


def audit_installer_script(
    source: Path | str,
    *,
    source_name: str | None = None,
    raw_text: str | None = None,
) -> dict[str, Any]:
    """Audit a shell/installer script for malicious or unpinned remote-execution patterns."""
    if raw_text is not None:
        text = raw_text
        label = source_name or str(source)
        digest = sha256_bytes(text.encode("utf-8"))
    else:
        p = Path(source)
        label = source_name or str(p)
        if not p.is_file():
            return {
                "source": label,
                "verdict": "ERROR",
                "sha256": "",
                "findings": [
                    {
                        "severity": "CRITICAL",
                        "category": "installer_not_found",
                        "description": f"Installer script not found: {p}",
                    }
                ],
            }
        raw = p.read_bytes()
        digest = sha256_bytes(raw)
        text = raw.decode("utf-8", errors="replace")

    findings: list[dict[str, str]] = []
    for severity, category, pattern, description in _INSTALLER_HAZARD_RULES:
        m = pattern.search(text)
        if m is not None:
            findings.append(
                {
                    "severity": severity,
                    "category": category,
                    "description": description,
                    "snippet": m.group(0)[:140],
                }
            )

    bin_m = _UNVERIFIED_NATIVE_BIN_RE.search(text)
    if bin_m is not None and _SHA256_CHECK_RE.search(text) is None:
        findings.append(
            {
                "severity": "CRITICAL",
                "category": "unverified_native_binary_download",
                "description": (
                    "Downloads native binary (.dylib/.so/.dll/.exe) without SHA-256 verification"
                ),
                "snippet": bin_m.group(0)[:140],
            }
        )

    sevs = {f["severity"] for f in findings}
    if "CRITICAL" in sevs:
        verdict = "MALICIOUS"
    elif "HIGH" in sevs or "MEDIUM" in sevs:
        verdict = "SUSPICIOUS"
    else:
        verdict = "CLEAN"

    return {
        "source": label,
        "verdict": verdict,
        "sha256": digest,
        "findings": findings,
    }


def verify_gguf_scan_receipt(
    receipt_path: Path | str | None,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier delegating to `gguf_security_gate.verify_signed_receipt`."""
    if receipt_path is None:
        raise SupplyChainPreflightError(
            "Stage 0.0 fail-closed: --scan-receipt is required but was not provided"
        )
    path = Path(receipt_path)
    if not path.is_file():
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: scan receipt file not found: {path}"
        )

    actual_file_sha = sha256_file(path)
    if expected_sha256 is not None:
        norm_expected = expected_sha256.strip().lower()
        if len(norm_expected) != 64 or any(c not in "0123456789abcdef" for c in norm_expected):
            raise SupplyChainPreflightError(
                f"Stage 0.0 fail-closed: invalid scan receipt SHA-256 format: {expected_sha256!r}"
            )
        if actual_file_sha != norm_expected:
            raise SupplyChainPreflightError(
                f"Stage 0.0 fail-closed: scan receipt file SHA-256 mismatch "
                f"(expected {norm_expected}, got {actual_file_sha})"
            )

    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: scan receipt {path} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(receipt, dict):
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: scan receipt {path} must be a JSON object"
        )

    gate = _load_gguf_security_gate()
    if receipt.get("schema") != gate.RECEIPT_SCHEMA:
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: unexpected scan receipt schema {receipt.get('schema')!r} "
            f"(expected {gate.RECEIPT_SCHEMA!r})"
        )
    if not gate.verify_signed_receipt(receipt):
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: scan receipt {path} failed SHA-256 / chain integrity verification"
        )
    verdict = str(receipt.get("overall_verdict", "ERROR"))
    if verdict != "CLEAN":
        raise SupplyChainPreflightError(
            f"Stage 0.0 fail-closed: scan receipt {path} has non-CLEAN overall_verdict={verdict!r}"
        )

    return {
        "verified": True,
        "receipt_path": str(path),
        "file_sha256": actual_file_sha,
        "receipt_sha256": receipt["receipt_sha256"],
        "chain_head_sha256": receipt["chain_head_sha256"],
        "overall_verdict": verdict,
        "entry_count": int(receipt.get("entry_count", 0)),
    }


def _discover_installer_scripts(root_dir: Path) -> list[Path]:
    if not root_dir.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in _INSTALLER_SCRIPT_EXTS or p.name.lower().startswith("install"):
            if p.suffix.lower() in _INSTALLER_SCRIPT_EXTS or p.suffix == "":
                found.append(p)
    return found


def stage_0_0_supply_chain_preflight(
    *,
    base_dir: Path | str,
    parents: Sequence[ParentSpec] = (),
    allow_auto_map: bool = False,
    base_template_path: Path | str | None = None,
    allow_template_drift: bool = False,
    scan_receipt_path: Path | str | None = None,
    scan_receipt_sha256: str | None = None,
    require_scan_receipt: bool = False,
    installer_scripts: Sequence[Path | str] = (),
    inspect_dead_blocks: bool = False,
) -> dict[str, Any]:
    """Stage 0.0 fail-closed supply-chain preflight delegating to `gguf_security_gate.py`.

    Audits every input checkpoint's `config.json` (CVE-2026-93348), chat templates / GGUF
    containers (SSTI CVE-2024-34359, Pillar/MalSpark prompt-injection backdoors, EOF/slack),
    base-template diffs, optional signed scan receipts, and rejects malicious/unpinned
    installer scripts (`curl|bash`, `xattr -d com.apple.quarantine`, unpinned `main` downloads).
    """
    gate = _load_gguf_security_gate()
    receipt_audit: dict[str, Any] | None = None
    if require_scan_receipt or scan_receipt_path is not None:
        receipt_audit = verify_gguf_scan_receipt(
            scan_receipt_path,
            expected_sha256=scan_receipt_sha256,
        )

    base_path = Path(base_dir)
    base_templates: dict[str, str] | None = None
    base_label = ""
    if base_template_path is not None:
        base_templates, base_label = gate.load_templates_from_source(str(base_template_path))
    elif base_path.is_file() and base_path.suffix.lower() == ".gguf":
        base_templates, base_label = gate.load_templates_from_source(str(base_path))
    elif base_path.is_dir():
        for tpl_name in gate.TEMPLATE_FILES:
            cand = base_path / tpl_name
            if cand.is_file():
                extracted = gate.extract_templates_from_config_text(
                    cand.name, cand.read_text(encoding="utf-8", errors="replace")
                )
                if extracted:
                    base_templates = extracted
                    base_label = str(cand)
                    break

    targets: list[tuple[str, Path, bool]] = [("base", base_path, False)]
    for parent in parents:
        if parent.enabled and parent.path is not None:
            targets.append((parent.name, Path(parent.path), True))

    config_audits: list[dict[str, Any]] = []
    scan_summaries: list[dict[str, Any]] = []
    installer_audits: list[dict[str, Any]] = []
    failures: list[str] = []

    seen_scripts: set[Path] = set()
    for target_name, target_path, is_parent in targets:
        # 1. Explicit config.json audit via gguf_security_gate.audit_config_json
        cfg_files: list[Path] = []
        if target_path.is_file() and target_path.name == "config.json":
            cfg_files = [target_path]
        elif target_path.is_dir():
            cfg_files = sorted(target_path.rglob("config.json"))
        for cfg_p in cfg_files:
            rep = gate.audit_config_json(cfg_p, allow_auto_map=allow_auto_map)
            rec = {
                "target": target_name,
                "path": str(cfg_p),
                "verdict": rep.verdict,
                "sha256": rep.sha256,
                "model_types_seen": rep.model_types_seen,
                "auto_map_paths": rep.auto_map_paths,
                "findings": [dataclasses.asdict(f) for f in rep.findings],
                "error": rep.error,
            }
            config_audits.append(rec)
            if rep.verdict != "CLEAN":
                detail = "; ".join(f"{f.category}: {f.description}" for f in rep.findings) or str(rep.error)
                failures.append(f"{target_name} config.json ({cfg_p}) verdict={rep.verdict}: {detail}")

        # 2. Malicious / unpinned installer scripts inside checkpoint directory
        for sp in _discover_installer_scripts(target_path):
            rp = sp.resolve()
            if rp in seen_scripts:
                continue
            seen_scripts.add(rp)
            inst_rep = audit_installer_script(sp)
            inst_rep["target"] = target_name
            installer_audits.append(inst_rep)
            if inst_rep["verdict"] != "CLEAN":
                cats = ", ".join(f["category"] for f in inst_rep["findings"])
                failures.append(
                    f"{target_name} installer script ({sp}) verdict={inst_rep['verdict']}: {cats}"
                )

        # 3. Full local template + GGUF container scan via gguf_security_gate.scan_local_path
        cmp_base = (base_templates if (is_parent and not allow_template_drift) else None)
        cmp_label = base_label if cmp_base else ""
        if target_path.exists():
            scan_res = gate.scan_local_path(
                target_path,
                inspect_dead_blocks=inspect_dead_blocks,
                base_templates=cmp_base,
                base_label=cmp_label,
                allow_auto_map=allow_auto_map,
                workers=1,
            )
            scan_dict = {
                "target": target_name,
                "path": str(target_path),
                "verdict": scan_res.verdict,
                "files_scanned": len(scan_res.files),
                "py_files_in_repo": list(scan_res.py_files_in_repo),
                "file_verdicts": [
                    {
                        "target": f.target,
                        "source_type": f.source_type,
                        "verdict": f.verdict,
                        "template_risk_score": f.template_risk_score,
                        "overlay_bytes": f.overlay_bytes,
                        "slack_nonzero_bytes": f.slack_nonzero_bytes,
                        "template_diff_status": (
                            f.template_diff.get("status") if isinstance(f.template_diff, dict) else None
                        ),
                    }
                    for f in scan_res.files
                ],
                "error": scan_res.error,
            }
            scan_summaries.append(scan_dict)
            if scan_res.verdict != "CLEAN":
                bad_files = [
                    f"{f.target} ({f.verdict})" for f in scan_res.files if f.verdict != "CLEAN"
                ]
                failures.append(
                    f"{target_name} gguf_security_gate verdict={scan_res.verdict}: "
                    + (", ".join(bad_files) or str(scan_res.error))
                )

    # 4. Explicit installer script paths passed by caller
    for raw_sp in installer_scripts:
        sp = Path(raw_sp)
        inst_rep = audit_installer_script(sp)
        inst_rep["target"] = "explicit_installer"
        installer_audits.append(inst_rep)
        if inst_rep["verdict"] != "CLEAN":
            cats = ", ".join(f["category"] for f in inst_rep["findings"])
            failures.append(f"installer script ({sp}) verdict={inst_rep['verdict']}: {cats}")

    if failures:
        raise SupplyChainPreflightError(
            "Stage 0.0 supply-chain preflight FAILED (fail-closed): " + " | ".join(failures)
        )

    receipt_items = [
        {"kind": "config_audit", "verdict": c["verdict"], "path": c["path"], "sha256": c["sha256"]}
        for c in config_audits
    ] + [
        {"kind": "local_scan", "verdict": s["verdict"], "path": s["path"], "files_scanned": s["files_scanned"]}
        for s in scan_summaries
    ] + [
        {"kind": "installer_audit", "verdict": i["verdict"], "source": i["source"], "sha256": i["sha256"]}
        for i in installer_audits
    ]
    generated_receipt = gate.build_signed_receipt(
        receipt_items,
        campaign="UNIFIED-TUNE-STAGE0-PREFLIGHT",
        extra={"allow_auto_map": bool(allow_auto_map), "allow_template_drift": bool(allow_template_drift)},
    )

    return {
        "schema_version": SUPPLY_CHAIN_PREFLIGHT_SCHEMA,
        "stage": "0.0",
        "name": "supply_chain_preflight",
        "verdict": "CLEAN",
        "passed": True,
        "gate_version": getattr(gate, "GATE_VERSION", "unknown"),
        "allow_auto_map": bool(allow_auto_map),
        "allow_template_drift": bool(allow_template_drift),
        "config_audits": config_audits,
        "scan_summaries": scan_summaries,
        "installer_audits": installer_audits,
        "input_scan_receipt": receipt_audit,
        "generated_receipt": generated_receipt,
    }


# ---------------------------------------------------------------------------
# Clean-Room Decoder & Hybrid DeltaNet Resolver Helper (zero AGPL copy)
# ---------------------------------------------------------------------------


def _path_has_non_decoder_segment(prefix: str) -> bool:
    if not prefix:
        return False
    for seg in prefix.lower().split("."):
        if seg in NON_DECODER_PATH_SEGMENTS:
            return True
        if any(bad in seg for bad in ("vision", "visual", "audio", "speech", "talker", "codec")):
            return True
    return False


def _extract_module_names_fixed_point(model_obj: Any) -> list[str]:
    """Fixed-point decoder descent (`get_decoder`/`base_model` with cycle guard) -> module path list."""
    visited: set[int] = set()
    cur = model_obj
    for _ in range(16):
        oid = id(cur)
        if oid in visited:
            break
        visited.add(oid)
        nxt = None
        get_dec = getattr(cur, "get_decoder", None)
        if callable(get_dec):
            try:
                cand = get_dec()
                if cand is not None and id(cand) not in visited:
                    nxt = cand
            except Exception:
                nxt = None
        if nxt is None:
            bm = getattr(cur, "base_model", None)
            if bm is not None and id(bm) not in visited:
                nxt = bm
        if nxt is None:
            break
        cur = nxt

    named_fn = getattr(cur, "named_modules", None)
    if callable(named_fn):
        return [str(name) for name, _ in named_fn() if name]
    # Fallback to root model's named_modules if descended object didn't expose one.
    root_named = getattr(model_obj, "named_modules", None)
    if callable(root_named):
        return [str(name) for name, _ in root_named() if name]
    raise TypeError(
        f"Cannot resolve decoder layers from object of type {type(model_obj).__name__}: "
        "expected tensor-name sequence, checkpoint path, or model with named_modules()"
    )


def resolve_decoder_and_deltanet_layers(
    source: Path | str | ShardedSafetensorsCheckpoint | GGUFCheckpoint | Iterable[str] | Any,
    *,
    full_attention_interval: int | None = None,
) -> dict[str, Any]:
    """Clean-room modality-safe decoder layer & hybrid DeltaNet/full-attention resolver.

    Separates decoder layer indices cleanly from non-decoder submodules (`visual`, `vision`,
    `audio`, `speech`, `tower`, `encoder`, `projector`, `talker`, `codec`, `mtp`, GGUF `nextn`)
    and splits hybrid linear-attention (`GatedDeltaNet` / `linear_attn` / GGUF `ssm_*`) blocks
    from softmax full-attention blocks with exact global <-> local index maps. Zero AGPL code dependency.
    """
    if isinstance(source, (ShardedSafetensorsCheckpoint, GGUFCheckpoint)):
        names = source.keys()
    elif isinstance(source, (str, Path)):
        with open_checkpoint(source) as ckpt:
            names = ckpt.keys()
    elif hasattr(source, "named_modules") or hasattr(source, "get_decoder"):
        names = _extract_module_names_fixed_point(source)
    else:
        names = [str(x) for x in source]

    container_alt = "|".join(LAYER_CONTAINER_NAMES)
    layer_re = re.compile(rf"^(?:(?P<prefix>.+)\.)?(?P<container>{container_alt})\.(?P<idx>\d+)(?:\.(?P<rest>.+))?$")

    candidates: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    excluded: set[str] = set()

    for raw_name in names:
        m = layer_re.match(raw_name)
        if m is None:
            continue
        prefix = m.group("prefix") or ""
        container = m.group("container")
        full_prefix = f"{prefix}.{container}" if prefix else container
        lid = int(m.group("idx"))
        rest = m.group("rest") or ""

        if _path_has_non_decoder_segment(prefix) or _path_has_non_decoder_segment(full_prefix):
            excluded.add(full_prefix)
            continue
        candidates[full_prefix][lid].append(rest)

    if not candidates:
        raise ValueError(
            f"No modality-safe decoder layer container found (excluded={sorted(excluded)})"
        )

    def _rank_prefix(pref: str) -> tuple[int, int, int, str]:
        low_segs = set(pref.lower().split("."))
        has_pref_hint = 1 if any(h in low_segs for h in DECODER_PREFERRED_SEGMENTS) else 0
        n_layers = len(candidates[pref])
        dot_depth = pref.count(".")
        # Prefer decoder-hinted prefix, then more layers, then shallower dot-depth.
        return (-has_pref_hint, -n_layers, dot_depth, pref)

    winning_prefix = sorted(candidates.keys(), key=_rank_prefix)[0]
    layer_subkeys = candidates[winning_prefix]
    # Exclude GGUF MTP (`nextn`) blocks (e.g. Qwen3.8-27B `blk.64.nextn.*`) from decoder layers.
    layer_indices: list[int] = []
    for lid in sorted(layer_subkeys.keys()):
        if any("nextn" in s.lower() for s in layer_subkeys[lid]):
            excluded.add(f"{winning_prefix}.{lid}.nextn")
            continue
        layer_indices.append(lid)

    deltanet_layers: list[int] = []
    full_attention_layers: list[int] = []
    unknown_layers: list[int] = []
    layer_kind_by_index: dict[int, str] = {}

    for lid in layer_indices:
        sub_blob = " ".join(s.lower() for s in layer_subkeys[lid])
        is_delta = any(h in sub_blob for h in DELTANET_TENSOR_HINTS)
        is_full = any(h in sub_blob for h in FULL_ATTN_TENSOR_HINTS)
        if is_delta and not is_full:
            kind = "deltanet"
        elif is_full and not is_delta:
            kind = "full_attention"
        elif is_delta and is_full:
            # Explicit linear_attn beats generic projection hints when both strings occur.
            kind = "deltanet" if ("linear_attn" in sub_blob or "deltanet" in sub_blob or "conv1d" in sub_blob) else "full_attention"
        elif full_attention_interval is not None and full_attention_interval > 0:
            kind = "full_attention" if ((lid + 1) % full_attention_interval == 0) else "deltanet"
        else:
            kind = "unknown"

        layer_kind_by_index[lid] = kind
        if kind == "deltanet":
            deltanet_layers.append(lid)
        elif kind == "full_attention":
            full_attention_layers.append(lid)
        else:
            unknown_layers.append(lid)

    return {
        "provenance": "clean_room_pattern_only_zero_agpl",
        "decoder_prefix": winning_prefix,
        "layer_indices": layer_indices,
        "discovered_layer_count": len(layer_indices),
        "deltanet_layers": deltanet_layers,
        "full_attention_layers": full_attention_layers,
        "unknown_layers": unknown_layers,
        "layer_kind_by_index": layer_kind_by_index,
        "deltanet_to_global": {ord_i: lid for ord_i, lid in enumerate(deltanet_layers)},
        "global_to_deltanet": {lid: ord_i for ord_i, lid in enumerate(deltanet_layers)},
        "full_attn_to_global": {ord_i: lid for ord_i, lid in enumerate(full_attention_layers)},
        "global_to_full_attn": {lid: ord_i for ord_i, lid in enumerate(full_attention_layers)},
        "excluded_non_decoder_prefixes": sorted(excluded),
    }


def resolve_eos_token_ids(*configs: dict[str, Any] | None) -> list[int]:
    """Clean-room multi-source EOS token union across tokenizer/generation/text/root configs."""
    eos_ids: set[int] = set()
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        raw = cfg.get("eos_token_id")
        if isinstance(raw, int) and not isinstance(raw, bool):
            eos_ids.add(raw)
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool):
                    eos_ids.add(item)
        nested_tc = cfg.get("text_config")
        if isinstance(nested_tc, dict):
            eos_ids.update(resolve_eos_token_ids(nested_tc))
    return sorted(eos_ids)


# ---------------------------------------------------------------------------
# Helpers: layer parsing, freeze matching, chat-template wire-format audit
# ---------------------------------------------------------------------------


def parse_layer_index(tensor_name: str) -> int | None:
    m = _LAYER_INDEX_RE.search(tensor_name)
    if m is None:
        return None
    return int(m.group(1))


def layer_bucket(tensor_name: str) -> str:
    lid = parse_layer_index(tensor_name)
    return f"layer.{lid}" if lid is not None else "non_layer"


def _is_lm_head_tensor(tensor_name: str) -> bool:
    return ("lm_head" in tensor_name) or (tensor_name == "output.weight")


def is_frozen_tensor(
    tensor_name: str,
    freeze_patterns: Sequence[str],
    *,
    allow_lm_head: bool = False,
) -> bool:
    if allow_lm_head and _is_lm_head_tensor(tensor_name):
        return False
    for pat in freeze_patterns:
        if pat in tensor_name or re.search(pat, tensor_name):
            return True
    return False


def audit_chat_template(
    checkpoint_dir: Path,
    *,
    expected_wire_format: str = "xml_function",
) -> dict[str, Any]:
    """Audit `chat_template.jinja` or GGUF `tokenizer.chat_template` for XML vs JSON confound."""
    raw: bytes | None = None
    if checkpoint_dir.is_file() and checkpoint_dir.suffix.lower() == ".gguf":
        hdr = parse_gguf_header(checkpoint_dir)
        tpl_str = hdr.metadata.get("tokenizer.chat_template")
        if isinstance(tpl_str, str) and tpl_str:
            raw = tpl_str.encode("utf-8")
    else:
        tpl_path = checkpoint_dir / "chat_template.jinja"
        if tpl_path.is_file():
            raw = tpl_path.read_bytes()

    if raw is None:
        return {
            "present": False,
            "size_bytes": 0,
            "sha256": None,
            "wire_format": "absent",
            "matches_expected": True,  # optional in minimal synthetic fixtures
            "warning": None,
        }
    text = raw.decode("utf-8", errors="replace")
    has_xml_fn = "<function=" in text and "<parameter=" in text
    has_tool_call = "<tool_call>" in text
    has_json_fn = ('"name"' in text or "'name'" in text) and (
        '"arguments"' in text or "'arguments'" in text
    )
    if len(raw) < 600 and not has_tool_call:
        wire = "stripped_no_tools"
    elif has_xml_fn:
        wire = "xml_function"
    elif has_json_fn:
        wire = "json_function_confound"
    else:
        wire = "unknown"
    matches = wire == expected_wire_format
    warning = None
    if not matches:
        warning = (
            f"template wire_format={wire!r} != expected {expected_wire_format!r} "
            f"(size={len(raw)} B); Stage 1 will enforce stock base template"
        )
    return {
        "present": True,
        "size_bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "wire_format": wire,
        "matches_expected": matches,
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Stage 0: Delta Geometry Inspection & Fail-Closed `DARE <= 0.002` Gate
# ---------------------------------------------------------------------------


def stage_0_delta_geometry(
    *,
    base_dir: Path | str,
    parents: Sequence[ParentSpec],
    profile: TuneProfile,
    requested_method: str = "auto",
    input_format: str = "auto",
    enable_qwopus: bool = False,
    qwopus_override_receipt: Path | str | None = None,
    qwopus_receipt_sha256: str | None = None,
    strict_dare_gate: bool = False,
    run_supply_chain_preflight: bool = True,
    allow_auto_map: bool = False,
    allow_template_drift: bool = False,
    scan_receipt_path: Path | str | None = None,
    scan_receipt_sha256: str | None = None,
    require_scan_receipt: bool = False,
    installer_scripts: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Stream delta geometry over safetensors or Q8_0 GGUF and enforce Stage 0.0 + DARE <= 0.002 gate."""
    base_path = Path(base_dir)
    resolved_format = detect_checkpoint_format(base_path, input_format=input_format)
    assert_not_forbidden_source(name="base", path=base_path)
    policy_audit = enforce_parent_policy(
        parents,
        enable_qwopus=enable_qwopus,
        qwopus_override_receipt=qwopus_override_receipt,
        qwopus_receipt_sha256=qwopus_receipt_sha256,
    )

    preflight_report: dict[str, Any] | None = None
    if run_supply_chain_preflight:
        preflight_report = stage_0_0_supply_chain_preflight(
            base_dir=base_path,
            parents=parents,
            allow_auto_map=allow_auto_map,
            allow_template_drift=allow_template_drift,
            scan_receipt_path=scan_receipt_path,
            scan_receipt_sha256=scan_receipt_sha256,
            require_scan_receipt=require_scan_receipt,
            installer_scripts=installer_scripts,
        )

    active_parents = [p for p in parents if p.enabled]
    expected_wire = str(profile.tune.get("template_wire_format", "xml_function"))
    base_template = audit_chat_template(base_path, expected_wire_format=expected_wire)
    if base_template["present"] and not base_template["matches_expected"]:
        raise VerificationError(
            f"Base checkpoint chat_template.jinja failed wire-format check: {base_template['warning']}"
        )

    dare_p90_max = float(profile.gates.get("dare_delta_p90_max", DARE_DELTA_P90_MAX))
    dare_max_large_frac = float(profile.gates.get("dare_max_large_frac", DARE_MAX_LARGE_FRAC))
    dare_max_rel_fro = float(profile.gates.get("dare_max_rel_fro", DARE_MAX_REL_FRO))
    dare_min_sparsity = float(profile.gates.get("dare_min_sparsity", 0.0))

    parent_reports: dict[str, dict[str, Any]] = {}
    pair_layer_dots: dict[tuple[str, str], dict[str, list[float]]] = {}
    for i in range(len(active_parents)):
        for j in range(i + 1, len(active_parents)):
            pair_layer_dots[(active_parents[i].name, active_parents[j].name)] = defaultdict(
                lambda: [0.0, 0.0, 0.0]
            )

    with open_checkpoint(base_path, input_format=resolved_format) as base_ckpt:
        base_keys = set(base_ckpt.keys())
        parent_ckpts: dict[str, ShardedSafetensorsCheckpoint | GGUFCheckpoint] = {}
        try:
            for p in active_parents:
                if p.path is None:
                    raise ValueError(f"active parent {p.name!r} has path=None")
                parent_ckpts[p.name] = open_checkpoint(p.path, input_format=input_format)

            # Initialize per-parent accumulators
            per_parent_layers: dict[str, dict[str, list[float]]] = {
                p.name: defaultdict(lambda: [0.0, 0.0]) for p in active_parents
            }
            per_parent_modified: dict[str, list[str]] = {p.name: [] for p in active_parents}
            per_parent_p90_all: dict[str, list[float]] = {p.name: [] for p in active_parents}
            per_parent_p90_nz: dict[str, list[float]] = {p.name: [] for p in active_parents}
            per_parent_max_abs: dict[str, float] = {p.name: 0.0 for p in active_parents}
            per_parent_rel_fro_max: dict[str, float] = {p.name: 0.0 for p in active_parents}
            per_parent_totals: dict[str, dict[str, int]] = {
                p.name: {
                    "total_elems": 0,
                    "modified_total_elems": 0,
                    "changed_elems": 0,
                    "gt_thresh_elems": 0,
                }
                for p in active_parents
            }
            per_parent_exclusions: dict[str, dict[str, list[str]]] = {}
            per_parent_tensors: dict[str, dict[str, dict[str, Any]]] = {
                p.name: {} for p in active_parents
            }

            for p in active_parents:
                p_keys = set(parent_ckpts[p.name].keys())
                per_parent_exclusions[p.name] = {
                    "missing_in_parent": sorted(base_keys - p_keys),
                    "extra_in_parent": sorted(p_keys - base_keys),
                    "shape_mismatch": [],
                }

            # Stream tensor-by-tensor (only one tensor per model resident at a time).
            for tname in sorted(base_keys):
                base_entry = base_ckpt.entry(tname)
                base_f32 = base_ckpt.read_f32(tname)
                if not np.all(np.isfinite(base_f32)):
                    raise VerificationError(f"Base tensor {tname!r} contains NaN/Inf")
                base_sq = float(np.sum(base_f32.astype(np.float64) ** 2))
                base_l2 = math.sqrt(base_sq)
                lbucket = layer_bucket(tname)

                deltas_for_pairs: dict[str, np.ndarray] = {}
                for p in active_parents:
                    pckpt = parent_ckpts[p.name]
                    if tname not in pckpt:
                        continue
                    p_entry = pckpt.entry(tname)
                    if p_entry.shape != base_entry.shape:
                        per_parent_exclusions[p.name]["shape_mismatch"].append(tname)
                        continue
                    p_f32 = pckpt.read_f32(tname)
                    if not np.all(np.isfinite(p_f32)):
                        raise VerificationError(
                            f"Parent {p.name!r} tensor {tname!r} contains NaN/Inf"
                        )
                    delta = p_f32 - base_f32
                    abs_d = np.abs(delta)
                    max_abs = float(abs_d.max()) if abs_d.size else 0.0
                    delta_sq = float(np.sum(delta.astype(np.float64) ** 2))
                    delta_l2 = math.sqrt(delta_sq)
                    rel_fro = delta_l2 / base_l2 if base_l2 > 0.0 else (0.0 if delta_l2 == 0.0 else float("inf"))

                    per_parent_layers[p.name][lbucket][0] += delta_sq
                    per_parent_layers[p.name][lbucket][1] += base_sq

                    changed_mask = abs_d > 0.0
                    n_changed = int(changed_mask.sum())
                    n_gt = int((abs_d > dare_p90_max).sum())
                    totals = per_parent_totals[p.name]
                    totals["total_elems"] += int(abs_d.size)
                    totals["changed_elems"] += n_changed
                    totals["gt_thresh_elems"] += n_gt

                    if n_changed > 0:
                        totals["modified_total_elems"] += int(abs_d.size)
                        per_parent_modified[p.name].append(tname)
                        p90_all = float(np.quantile(abs_d, 0.90))
                        p90_nz = float(np.quantile(abs_d[changed_mask], 0.90))
                        per_parent_p90_all[p.name].append(p90_all)
                        per_parent_p90_nz[p.name].append(p90_nz)
                        if max_abs > per_parent_max_abs[p.name]:
                            per_parent_max_abs[p.name] = max_abs
                        if math.isfinite(rel_fro) and rel_fro > per_parent_rel_fro_max[p.name]:
                            per_parent_rel_fro_max[p.name] = rel_fro
                        per_parent_tensors[p.name][tname] = {
                            "shape": list(base_entry.shape),
                            "dtype": base_entry.dtype,
                            "delta_l2": delta_l2,
                            "base_l2": base_l2,
                            "rel_fro": rel_fro,
                            "max_abs_delta": max_abs,
                            "p90_abs_delta": p90_all,
                            "p90_abs_delta_nonzero": p90_nz,
                            "changed_elems": n_changed,
                            "total_elems": int(abs_d.size),
                            "changed_frac": n_changed / max(1, int(abs_d.size)),
                        }
                        if len(active_parents) > 1:
                            deltas_for_pairs[p.name] = delta

                if len(deltas_for_pairs) >= 2:
                    for (pa, pb), layer_map in pair_layer_dots.items():
                        if pa in deltas_for_pairs and pb in deltas_for_pairs:
                            da = deltas_for_pairs[pa].astype(np.float64).ravel()
                            db = deltas_for_pairs[pb].astype(np.float64).ravel()
                            acc = layer_map[lbucket]
                            acc[0] += float(np.dot(da, db))
                            acc[1] += float(np.dot(da, da))
                            acc[2] += float(np.dot(db, db))
        finally:
            for ckpt in parent_ckpts.values():
                ckpt.close()

    # Finalize per-parent geometry & DARE/DELLA <= 0.002 gate status
    trunk_gate_failures: list[str] = []
    trunk_parents_checked: list[str] = []

    for p in active_parents:
        assert p.path is not None
        p_tpl = audit_chat_template(p.path, expected_wire_format=expected_wire)
        layer_r: dict[str, float | None] = {}
        for lbucket, (dsq, bsq) in sorted(per_parent_layers[p.name].items()):
            layer_r[lbucket] = math.sqrt(dsq / bsq) if bsq > 0.0 else None

        modified = per_parent_modified[p.name]
        totals = per_parent_totals[p.name]
        global_zero_frac = 1.0 - (totals["changed_elems"] / max(1, totals["total_elems"]))
        zero_frac = (
            1.0 - (totals["changed_elems"] / totals["modified_total_elems"])
            if totals["modified_total_elems"] > 0
            else 1.0
        )
        large_frac_of_changed = (
            totals["gt_thresh_elems"] / totals["changed_elems"]
            if totals["changed_elems"] > 0
            else 0.0
        )
        max_p90_all = max(per_parent_p90_all[p.name]) if per_parent_p90_all[p.name] else 0.0
        max_p90_nz = max(per_parent_p90_nz[p.name]) if per_parent_p90_nz[p.name] else 0.0
        effective_p90 = max(max_p90_all, max_p90_nz)
        max_rel_fro = per_parent_rel_fro_max[p.name]

        # Enforce Signal lm_head-only scope invariant.
        scope_violations: list[str] = []
        if p.scope == "lm_head_only":
            scope_violations = [t for t in modified if not _is_lm_head_tensor(t)]
            if scope_violations:
                raise VerificationError(
                    f"Parent {p.name!r} declared scope='lm_head_only' but modified "
                    f"non-lm_head tensors: {scope_violations[:5]}"
                )

        reasons: list[str] = []
        if p.scope != "lm_head_only":
            trunk_parents_checked.append(p.name)
            if effective_p90 > dare_p90_max:
                reasons.append(
                    f"effective_p90_abs_delta={effective_p90:.6f} > {dare_p90_max:.6f}"
                )
            if large_frac_of_changed > dare_max_large_frac:
                reasons.append(
                    f"large_delta_frac_of_changed={large_frac_of_changed:.4f} > {dare_max_large_frac:.4f}"
                )
            if max_rel_fro > dare_max_rel_fro:
                reasons.append(f"max_rel_fro={max_rel_fro:.4f} > {dare_max_rel_fro:.4f}")
            if dare_min_sparsity > 0.0 and zero_frac < dare_min_sparsity:
                reasons.append(
                    f"delta_sparsity={zero_frac:.4f} < min_sparsity={dare_min_sparsity:.4f}"
                )
            if reasons:
                trunk_gate_failures.append(f"{p.name}: " + "; ".join(reasons))

        parent_reports[p.name] = {
            "scope": p.scope,
            "path": str(p.path),
            "repo": p.repo,
            "template_audit": p_tpl,
            "modified_tensor_count": len(modified),
            "modified_tensors": modified,
            "exclusions": per_parent_exclusions[p.name],
            "layer_norm_ratio_r": layer_r,
            "effective_p90_abs_delta": effective_p90,
            "max_tensor_p90_abs_delta": max_p90_all,
            "max_tensor_p90_abs_delta_nonzero": max_p90_nz,
            "max_abs_delta": per_parent_max_abs[p.name],
            "max_rel_fro": max_rel_fro,
            "delta_sparsity_zero_frac": zero_frac,
            "global_zero_frac": global_zero_frac,
            "large_delta_frac_of_changed": large_frac_of_changed,
            "dare_eligible": (len(reasons) == 0) if p.scope != "lm_head_only" else None,
            "dare_gate_reasons": reasons,
            "tensors": per_parent_tensors[p.name],
        }

    # Cross-parent per-layer unbiased cosine c(L) (weight_delta_geometry.py f640286a)
    cross_parent_cos: dict[str, dict[str, float | None]] = {}
    for (pa, pb), layer_map in pair_layer_dots.items():
        key = f"{pa}__vs__{pb}"
        cross_parent_cos[key] = {}
        for lbucket, (dot, sqa, sqb) in sorted(layer_map.items()):
            denom = math.sqrt(sqa * sqb)
            cross_parent_cos[key][lbucket] = (dot / denom) if denom > 0.0 else None

    dare_gate_passed = len(trunk_gate_failures) == 0
    stochastic_requested = requested_method in ("dare_ties", "dare_linear", "della", "della_ties")

    if requested_method == "della_linear" and len(trunk_parents_checked) >= 2:
        raise PolicyViolationError(
            "della_linear (DELLA without Elect) is forbidden on multi-parent trunk merges "
            "(S2D-05 Table 4: -13.8 pt Math+Code sign-conflict collapse); use 'della_ties'."
        )

    if not trunk_parents_checked:
        resolved_method = "orthogonal_lm_head_only"
        dare_gate_status = "PASS_NO_TRUNK_PARENTS"
    elif dare_gate_passed:
        resolved_method = "della_ties" if requested_method == "auto" else requested_method
        dare_gate_status = "PASS"
    else:
        dare_gate_status = "FAIL"
        if stochastic_requested or strict_dare_gate:
            raise DareGateError(
                "Stage 0 DARE/DELLA <= 0.002 gate FAILED (fail-closed): "
                + " | ".join(trunk_gate_failures)
            )
        # In non-strict `auto` mode, disable DARE/DELLA and fall back to deterministic TIES;
        # preserve explicit deterministic requests (`ties`, `task_arithmetic`, `linear`).
        resolved_method = "ties" if requested_method == "auto" else requested_method

    try:
        decoder_layout = resolve_decoder_and_deltanet_layers(
            sorted(base_keys),
            full_attention_interval=profile.full_attention_interval,
        )
    except ValueError:
        decoder_layout = None

    return {
        "stage": 0,
        "name": "delta_geometry_and_dare_gate",
        "input_format": resolved_format,
        "policy": policy_audit,
        "supply_chain_preflight": preflight_report,
        "decoder_deltanet_layout": decoder_layout,
        "base_dir": str(base_path),
        "base_template_audit": base_template,
        "thresholds": {
            "dare_delta_p90_max": dare_p90_max,
            "dare_max_large_frac": dare_max_large_frac,
            "dare_max_rel_fro": dare_max_rel_fro,
            "dare_min_sparsity": dare_min_sparsity,
        },
        "requested_method": requested_method,
        "resolved_method": resolved_method,
        "dare_gate_status": dare_gate_status,
        "dare_gate_passed": dare_gate_passed,
        "dare_gate_failures": trunk_gate_failures,
        "parents": parent_reports,
        "cross_parent_layer_cosine_c": cross_parent_cos,
    }


# ---------------------------------------------------------------------------
# Stage 1: Paper-Exact NaN-Free FP32 3D conv1d DELLA + Signal lm_head Merge
# ---------------------------------------------------------------------------


def della_magprune_exact(
    delta: np.ndarray,
    *,
    density: float = 0.50,
    epsilon: float = 0.20,
    rng: np.random.Generator | None = None,
    min_survive_prob: float = 1e-4,
    zero_eps: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Paper-exact FP32 DELLA MAGPRUNE fixing all 3 `mergekit @ 0f1423ec` bugs (`S2D-05` §5.3).

    Fixes:
      1. Exact per-element unbiased `1 / (1 - p_i)` rescaling (NOT global L1 scalar).
      2. Exact paper §2.2 full-width `epsilon` (`surv_prob in [density - eps/2, density + eps/2]`).
      3. Always upcasts to FP32 (eliminates BF16 rank ULP=128 quantization), reshapes 3D
         `conv1d.weight` `(C, 1, K)` to `(-1, K)` (avoiding `dim=1` singleton `0/0 = NaN`),
         and explicitly guards zero-norm & zero-variance rows to guarantee 0 NaN/Inf.
    """
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    if epsilon < 0.0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}")
    p_lo = density - 0.5 * epsilon
    p_hi = density + 0.5 * epsilon
    if p_lo < min_survive_prob or p_hi > 1.0 + 1e-12:
        raise ValueError(
            f"invalid DELLA (density={density}, epsilon={epsilon}): "
            f"survival interval [{p_lo:.4f}, {p_hi:.4f}] outside [{min_survive_prob}, 1.0]"
        )

    arr = np.asarray(delta, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise VerificationError("della_magprune_exact received NaN/Inf input")

    orig_shape = arr.shape
    was_3d = arr.ndim == 3
    if arr.size == 0 or arr.ndim == 0:
        return arr.copy(), {
            "orig_shape": list(orig_shape),
            "work_shape": list(orig_shape),
            "was_3d_conv1d": was_3d,
            "zero_norm_rows": 0,
            "zero_var_rows": 0,
            "kept_frac": 1.0 if arr.size else 0.0,
            "nan_count": 0,
            "inf_count": 0,
        }

    # Reshape safely so ranking NEVER runs along a singleton axis (e.g. conv1d (C, 1, 4)).
    if arr.ndim == 1:
        mat = arr.reshape(1, -1)
    elif arr.ndim == 2:
        mat = arr
    else:
        last_dim = orig_shape[-1]
        if last_dim > 1:
            mat = arr.reshape(-1, last_dim)
        else:
            mat = arr.reshape(1, -1)

    n_rows, n_cols = mat.shape
    mag = np.abs(mat)
    row_norms = np.linalg.norm(mat.astype(np.float64), axis=1)
    row_spans = mag.max(axis=1) - mag.min(axis=1)

    zero_norm_mask = row_norms <= zero_eps
    zero_var_mask = (~zero_norm_mask) & ((n_cols <= 1) | (row_spans <= zero_eps))
    normal_mask = (~zero_norm_mask) & (~zero_var_mask)

    surv_prob = np.full((n_rows, n_cols), density, dtype=np.float32)
    if np.any(normal_mask) and n_cols > 1:
        normal_mag = mag[normal_mask]
        order = np.argsort(normal_mag, axis=1, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float32)
        row_idx = np.arange(order.shape[0], dtype=np.int64)[:, None]
        ranks[row_idx, order] = np.arange(n_cols, dtype=np.float32)[None, :]
        rank_norm = ranks / float(n_cols - 1)  # strictly in [0.0, 1.0], finite since n_cols > 1
        # Higher magnitude -> higher rank_norm -> higher survival prob (= lower drop prob)
        surv_prob[normal_mask] = np.float32(p_lo) + rank_norm * np.float32(epsilon)

    surv_prob = np.clip(surv_prob, np.float32(min_survive_prob), np.float32(1.0))

    gen = rng if rng is not None else np.random.default_rng(0)
    draws = gen.random(mat.shape, dtype=np.float32)
    keep = draws < surv_prob
    # Zero-norm rows stay identically zero (zero division impossible).
    if np.any(zero_norm_mask):
        keep[zero_norm_mask, :] = False

    out_mat = np.where(keep, mat / surv_prob, np.float32(0.0)).astype(np.float32)
    out = out_mat.reshape(orig_shape)

    nan_count = int(np.isnan(out).sum())
    inf_count = int(np.isinf(out).sum())
    if nan_count > 0 or inf_count > 0:
        raise VerificationError(
            f"della_magprune_exact produced non-finite output: nan={nan_count}, inf={inf_count}"
        )

    return out, {
        "orig_shape": list(orig_shape),
        "work_shape": [n_rows, n_cols],
        "was_3d_conv1d": was_3d,
        "zero_norm_rows": int(zero_norm_mask.sum()),
        "zero_var_rows": int(zero_var_mask.sum()),
        "kept_frac": float(keep.mean()),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def dare_sparsify_exact(
    delta: np.ndarray,
    *,
    density: float = 0.50,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Paper-exact FP32 DARE random drop & 1/density rescale (arXiv:2311.03099v3)."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    arr = np.asarray(delta, dtype=np.float32)
    if density >= 1.0:
        return arr.copy()
    gen = rng if rng is not None else np.random.default_rng(0)
    keep = gen.random(arr.shape, dtype=np.float32) < np.float32(density)
    return np.where(keep, arr / np.float32(density), np.float32(0.0)).astype(np.float32)


def ties_trim_top_k(delta: np.ndarray, *, density: float = 0.20) -> np.ndarray:
    """Deterministic top-k% magnitude trim (TIES step 1, zero stochastic amplification)."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    arr = np.asarray(delta, dtype=np.float32)
    if density >= 1.0 or arr.size == 0:
        return arr.copy()
    mag = np.abs(arr)
    if float(mag.max()) == 0.0:
        return np.zeros_like(arr)
    thresh = float(np.quantile(mag, 1.0 - density))
    return np.where(mag >= thresh, arr, np.float32(0.0)).astype(np.float32)


def ties_elect_disjoint_mean(weighted_deltas: Sequence[np.ndarray]) -> np.ndarray:
    """TIES steps 2-3: magnitude-weighted sign election + disjoint mean (Yadav et al.)."""
    if not weighted_deltas:
        raise ValueError("weighted_deltas must be non-empty")
    if len(weighted_deltas) == 1:
        return np.asarray(weighted_deltas[0], dtype=np.float32).copy()
    stacked = np.stack([np.asarray(d, dtype=np.float32) for d in weighted_deltas], axis=0)
    total = np.sum(stacked, axis=0, dtype=np.float32)
    elected_sign = np.sign(total)
    aligned = (stacked != np.float32(0.0)) & (np.sign(stacked) == elected_sign[None, ...])
    num = np.sum(np.where(aligned, stacked, np.float32(0.0)), axis=0, dtype=np.float32)
    cnt = np.sum(aligned, axis=0, dtype=np.float32)
    return np.where(cnt > np.float32(0.0), num / np.maximum(cnt, np.float32(1.0)), np.float32(0.0))


def _depth_alpha_weight(
    tensor_name: str,
    depth_alpha: tuple[float, float] | None,
    num_layers: int,
    base_weight: float,
) -> float:
    if depth_alpha is None:
        return base_weight
    lid = parse_layer_index(tensor_name)
    if lid is None:
        return base_weight
    t = lid / float(max(1, num_layers - 1))
    t = min(1.0, max(0.0, t))
    ramp = depth_alpha[0] + t * (depth_alpha[1] - depth_alpha[0])
    return base_weight * ramp


def _detect_gguf_mtp_layers(tensor_names: Sequence[str]) -> set[int]:
    """Identify GGUF MTP (`nextn`) block indices (e.g. `blk.64.*` in Qwen3.8-27B GGUF)."""
    mtp_layers: set[int] = set()
    for name in tensor_names:
        if "nextn" in name.lower():
            lid = parse_layer_index(name)
            if lid is not None:
                mtp_layers.add(lid)
    return mtp_layers


def check_gguf_merge_compatibility(
    base_gguf: Path | str,
    parent_ggufs: Sequence[Path | str | ParentSpec],
    *,
    strict_tensor_match: bool = True,
    allow_dtype_mismatch: bool = True,
    expected_architecture: str | None = None,
) -> dict[str, Any]:
    """Header-only dry-run compatibility check across a base GGUF and parent GGUFs.

    Reads ONLY GGUF headers (zero weight bytes loaded) and verifies architecture,
    tensor names, shapes, and mergeable dtypes (`Q8_0`/`F32`/`F16`/`BF16`), catching
    mismatched drafters (e.g., 5-layer `dflash` DSpine vs 64-layer `qwen35` 27B) fail-closed.
    """
    base_path = Path(base_gguf)
    base_hdr = parse_gguf_header(base_path)
    base_keys = set(base_hdr.tensors.keys())
    base_dtype_counts: dict[str, int] = defaultdict(int)
    base_unsupported: set[str] = set()
    for e in base_hdr.tensors.values():
        base_dtype_counts[e.dtype] += 1
        if e.dtype not in GGUF_MERGEABLE_DTYPES:
            base_unsupported.add(e.dtype)

    base_reasons: list[str] = []
    if base_unsupported:
        base_reasons.append(f"base contains non-mergeable dtypes: {sorted(base_unsupported)}")
    if expected_architecture is not None and base_hdr.architecture != expected_architecture:
        base_reasons.append(
            f"base architecture {base_hdr.architecture!r} != expected {expected_architecture!r}"
        )

    try:
        decoder_layout = resolve_decoder_and_deltanet_layers(base_hdr.tensor_order)
    except ValueError:
        decoder_layout = None
    base_tpl = audit_chat_template(base_path)
    base_mtp_layers = sorted(_detect_gguf_mtp_layers(base_hdr.tensor_order))

    parent_results: list[dict[str, Any]] = []
    all_compatible = len(base_reasons) == 0

    for item in parent_ggufs:
        if isinstance(item, ParentSpec):
            if not item.enabled:
                continue
            if item.path is None:
                raise ValueError(f"active parent {item.name!r} has path=None")
            pname, ppath, pscope = item.name, Path(item.path), item.scope
        else:
            ppath = Path(item)
            pname, pscope = ppath.stem, "trunk_only"

        p_hdr = parse_gguf_header(ppath)
        p_keys = set(p_hdr.tensors.keys())
        p_dtype_counts: dict[str, int] = defaultdict(int)
        p_unsupported: set[str] = set()
        for e in p_hdr.tensors.values():
            p_dtype_counts[e.dtype] += 1
            if e.dtype not in GGUF_MERGEABLE_DTYPES:
                p_unsupported.add(e.dtype)

        shared = sorted(base_keys & p_keys)
        missing = sorted(base_keys - p_keys)
        extra = sorted(p_keys - base_keys)

        shape_mismatches: list[dict[str, Any]] = []
        dtype_diffs: list[dict[str, Any]] = []
        for k in shared:
            be = base_hdr.tensors[k]
            pe = p_hdr.tensors[k]
            if be.shape != pe.shape:
                shape_mismatches.append(
                    {
                        "tensor": k,
                        "base_shape": list(be.shape),
                        "parent_shape": list(pe.shape),
                    }
                )
            if be.dtype != pe.dtype:
                dtype_diffs.append(
                    {
                        "tensor": k,
                        "base_dtype": be.dtype,
                        "parent_dtype": pe.dtype,
                        "mergeable_in_fp32": (
                            be.dtype in GGUF_MERGEABLE_DTYPES and pe.dtype in GGUF_MERGEABLE_DTYPES
                        ),
                    }
                )

        arch_match = (
            (p_hdr.architecture == base_hdr.architecture)
            if (p_hdr.architecture and base_hdr.architecture)
            else True
        )
        reasons: list[str] = []
        if p_unsupported:
            reasons.append(f"unsupported quant dtypes: {sorted(p_unsupported)}")

        if pscope == "lm_head_only":
            lm_shared = [k for k in shared if _is_lm_head_tensor(k)]
            if not lm_shared:
                reasons.append("lm_head_only parent missing matching output.weight / lm_head.weight")
            lm_shape_bad = [m for m in shape_mismatches if _is_lm_head_tensor(m["tensor"])]
            if lm_shape_bad:
                reasons.append(f"lm_head shape mismatch: {lm_shape_bad}")
        else:
            if not arch_match:
                reasons.append(
                    f"architecture mismatch: parent={p_hdr.architecture!r} != base={base_hdr.architecture!r}"
                )
            if shape_mismatches:
                reasons.append(f"{len(shape_mismatches)} shape mismatch(es)")
            if strict_tensor_match and missing:
                reasons.append(f"{len(missing)} base tensor(s) missing in parent")
            if strict_tensor_match and extra:
                reasons.append(f"{len(extra)} extra tensor(s) only in parent")
            if not allow_dtype_mismatch and dtype_diffs:
                reasons.append(f"{len(dtype_diffs)} dtype difference(s) (allow_dtype_mismatch=False)")

        p_compatible = len(reasons) == 0
        if not p_compatible:
            all_compatible = False

        parent_results.append(
            {
                "name": pname,
                "path": str(ppath),
                "scope": pscope,
                "gguf_version": p_hdr.version,
                "architecture": p_hdr.architecture,
                "general_name": str(p_hdr.metadata.get("general.name", "")),
                "file_size_bytes": p_hdr.file_size,
                "alignment": p_hdr.alignment,
                "tensor_count": p_hdr.tensor_count,
                "dtype_counts": dict(sorted(p_dtype_counts.items())),
                "unsupported_dtypes": sorted(p_unsupported),
                "architecture_match": arch_match,
                "shared_tensor_count": len(shared),
                "missing_in_parent_count": len(missing),
                "extra_in_parent_count": len(extra),
                "missing_in_parent_sample": missing[:10],
                "extra_in_parent_sample": extra[:10],
                "shape_mismatch_count": len(shape_mismatches),
                "shape_mismatches": shape_mismatches[:20],
                "dtype_diff_count": len(dtype_diffs),
                "dtype_diffs_sample": dtype_diffs[:10],
                "all_dtype_diffs_mergeable": all(d["mergeable_in_fp32"] for d in dtype_diffs),
                "template_audit": audit_chat_template(ppath),
                "compatible": p_compatible,
                "incompatibility_reasons": reasons,
            }
        )

    return {
        "schema_version": GGUF_COMPAT_SCHEMA,
        "header_only": True,
        "compatible": all_compatible,
        "strict_tensor_match": bool(strict_tensor_match),
        "allow_dtype_mismatch": bool(allow_dtype_mismatch),
        "base": {
            "path": str(base_path),
            "gguf_version": base_hdr.version,
            "architecture": base_hdr.architecture,
            "general_name": str(base_hdr.metadata.get("general.name", "")),
            "file_size_bytes": base_hdr.file_size,
            "alignment": base_hdr.alignment,
            "tensor_count": base_hdr.tensor_count,
            "dtype_counts": dict(sorted(base_dtype_counts.items())),
            "unsupported_dtypes": sorted(base_unsupported),
            "mtp_layers_detected": base_mtp_layers,
            "template_audit": base_tpl,
            "reasons": base_reasons,
        },
        "decoder_deltanet_layout": decoder_layout,
        "parents": parent_results,
    }


def apply_maya_ik2_orthogonal_projection(
    weight_f32: np.ndarray,
    directions: np.ndarray,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact FP32 `maya-ik2` Arditi orthogonal refusal projection: `W' = W - scale * Q (Q^T W)`.

    Accepts a 1D direction `(d,)` or 2D dual-orthonormal bank slice `(d, k)` (e.g. `[q0, q1]`
    from `stage_3_arditi_bank`), orthonormalizes non-zero columns via 2-pass modified Gram-Schmidt
    in FP64, and removes the refusal subspace component along axis 0 (residual-stream output dim).
    """
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"maya-ik2 orthogonal projection scale must be finite >= 0, got {scale!r}")

    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim not in (1, 2):
        raise ValueError(f"orthogonal projection expects 1D or 2D tensor, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise VerificationError("apply_maya_ik2_orthogonal_projection received non-finite weights")

    raw_dirs = np.asarray(directions, dtype=np.float64)
    if raw_dirs.ndim == 1:
        raw_dirs = raw_dirs[:, None]
    elif raw_dirs.ndim != 2:
        raise ValueError(f"directions must be 1D or 2D, got shape {raw_dirs.shape}")
    if raw_dirs.shape[0] != w.shape[0]:
        raise ValueError(
            f"direction dim {raw_dirs.shape[0]} != weight output dim {w.shape[0]} (W shape={w.shape})"
        )
    if not np.all(np.isfinite(raw_dirs)):
        raise VerificationError("apply_maya_ik2_orthogonal_projection received non-finite directions")

    # 2-pass modified Gram-Schmidt in FP64 so Q^T Q == I_r even with rank-1 or near-collinear cols.
    q_cols: list[np.ndarray] = []
    for j in range(raw_dirs.shape[1]):
        col = raw_dirs[:, j].copy()
        for _ in range(2):
            for q in q_cols:
                col = col - float(np.dot(col, q)) * q
        norm = float(np.linalg.norm(col))
        if norm > 1e-10:
            q_cols.append(col / norm)

    w64 = w.astype(np.float64)
    w_fro = float(np.linalg.norm(w64))
    if not q_cols or scale == 0.0:
        return w.copy(), {
            "rank": len(q_cols),
            "scale": float(scale),
            "pre_proj_fro": 0.0,
            "post_proj_fro": 0.0,
            "orthogonality_residual": 0.0,
            "rel_fro_change": 0.0,
        }

    Q = np.stack(q_cols, axis=1)  # (d, r)
    proj_coeffs = Q.T @ w64  # (r,) or (r, d_in)
    pre_proj_fro = float(np.linalg.norm(proj_coeffs))
    delta = -float(scale) * (Q @ proj_coeffs)
    w_out64 = w64 + delta
    post_proj_fro = float(np.linalg.norm(Q.T @ w_out64))
    w_out = w_out64.astype(np.float32)
    if not np.all(np.isfinite(w_out)):
        raise VerificationError("apply_maya_ik2_orthogonal_projection produced non-finite weights")

    return w_out, {
        "rank": len(q_cols),
        "scale": float(scale),
        "pre_proj_fro": pre_proj_fro,
        "post_proj_fro": post_proj_fro,
        "orthogonality_residual": post_proj_fro / max(w_fro, 1e-30),
        "rel_fro_change": float(np.linalg.norm(delta)) / max(w_fro, 1e-30),
    }


def _load_maya_ik2_refusal_bank(
    refusal_bank: Path | str | dict[int, Any],
    *,
    quant_id: str = "Q8_0",
    visit_to_phys_layer: dict[int, int] | None = None,
) -> tuple[dict[int, tuple[np.ndarray, float]], dict[str, Any]]:
    """Load and policy-validate a `maya-ik2` Arditi bank (manifest JSON, `.npz`, or layer dict)."""
    layer_map: dict[int, tuple[np.ndarray, float]] = {}

    if isinstance(refusal_bank, dict):
        for raw_lid, val in refusal_bank.items():
            lid = int(raw_lid)
            if isinstance(val, dict):
                dirs = np.asarray(val["directions"], dtype=np.float32)
                sc = float(val.get("scale", 1.0))
            else:
                dirs = np.asarray(val, dtype=np.float32)
                sc = 1.0
            layer_map[lid] = (dirs, sc)
        return layer_map, {
            "source_kind": "in_memory_dict",
            "quant_id": quant_id,
            "steered_layers": sorted(layer_map.keys()),
        }

    bank_p = Path(refusal_bank)
    assert_not_forbidden_source(name=bank_p.name, path=bank_p)
    if not bank_p.is_file():
        raise FileNotFoundError(f"maya-ik2 refusal bank not found: {bank_p}")

    per_visit_scales: dict[int, float] = {}
    lock_audit: dict[str, Any] | None = None

    if bank_p.suffix.lower() == ".json":
        manifest = json.loads(bank_p.read_text(encoding="utf-8"))
        lock_audit = validate_stage4_ablation_lock(
            ablation_engine=str(manifest.get("method", "maya_ik2_dual_orthonormal")),
            quant_id=quant_id,
            per_visit=True,
            bank_manifest=manifest,
            source_name=str(manifest.get("source_name", bank_p.name)),
        )
        raw_scales = manifest.get("per_visit_scales", {})
        if isinstance(raw_scales, dict):
            per_visit_scales = {int(k): float(v) for k, v in raw_scales.items()}
        npz_path = Path(manifest["bank_path"])
        if not npz_path.is_file():
            npz_path = bank_p.parent / npz_path.name
    elif bank_p.suffix.lower() == ".npz":
        npz_path = bank_p
    else:
        raise ValueError(
            f"unsupported maya-ik2 refusal bank file {bank_p}: expected .json manifest or .npz archive"
        )

    if not npz_path.is_file():
        raise FileNotFoundError(f"maya-ik2 Arditi bank .npz not found: {npz_path}")

    with np.load(npz_path) as npz:
        dirs_arr = np.asarray(npz["directions"], dtype=np.float32)  # (dim, 2, n_visits)
        steered = (
            [int(v) for v in npz["steered_visits"].tolist()]
            if "steered_visits" in npz
            else list(range(dirs_arr.shape[-1]))
        )
        npz_scales = npz["per_visit_scales"].tolist() if "per_visit_scales" in npz else None

    if dirs_arr.ndim != 3:
        raise ValueError(f"expected Arditi directions tensor (dim, k, n_visits), got {dirs_arr.shape}")

    for idx_v, visit in enumerate(steered):
        if visit < 0 or visit >= dirs_arr.shape[2]:
            continue
        phys_l = visit_to_phys_layer.get(visit, visit) if visit_to_phys_layer else visit
        sc = per_visit_scales.get(
            visit,
            float(npz_scales[idx_v]) if (npz_scales is not None and idx_v < len(npz_scales)) else 1.0,
        )
        q_slice = dirs_arr[:, :, visit]
        if float(np.linalg.norm(q_slice)) <= 1e-12:
            continue
        if phys_l in layer_map:
            prev_q, prev_sc = layer_map[phys_l]
            layer_map[phys_l] = (np.concatenate([prev_q, q_slice], axis=1), max(prev_sc, sc))
        else:
            layer_map[phys_l] = (q_slice.copy(), sc)

    return layer_map, {
        "source_kind": bank_p.suffix.lower().lstrip("."),
        "bank_path": str(npz_path),
        "quant_id": quant_id,
        "ablation_lock": lock_audit,
        "steered_layers": sorted(layer_map.keys()),
    }


def merge_q8_gguf(
    *,
    base_gguf: Path | str,
    parents: Sequence[ParentSpec],
    out_gguf: Path | str,
    profile: TuneProfile | None = None,
    method: str = "task_arithmetic",
    stage0_report: dict[str, Any] | None = None,
    enable_qwopus: bool = False,
    qwopus_override_receipt: Path | str | None = None,
    qwopus_receipt_sha256: str | None = None,
    ties_density: float | None = None,
    dare_density: float | None = None,
    della_density: float | None = None,
    della_epsilon: float | None = None,
    depth_alpha: tuple[float, float] | None = None,
    freeze_patterns: Sequence[str] | None = None,
    preserve_non_q8_verbatim: bool = False,
    refusal_bank: Path | str | dict[int, Any] | None = None,
    refusal_projection_mode: str = "weight",
    refusal_projection_scale: float = 1.0,
    refusal_target_suffixes: Sequence[str] = DEFAULT_MAYA_IK2_PROJECTION_SUFFIXES,
    require_compatible_parents: bool = True,
    run_supply_chain_preflight: bool = False,
    allow_template_drift: bool = False,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Tensor-by-tensor streaming `Q8_0` GGUF -> FP32 -> `Q8_0` merge with optional `maya-ik2` projection.

    Supports:
      - Weighted linear / task-vector merge (`linear` / `task_arithmetic`:
        `W_base + sum_i lambda_i * (W_i - W_base)`),
      - Deterministic TIES (`ties`), stochastic DARE (`dare_ties`, `dare_linear`), and
        paper-exact NaN-free FP32 DELLA (`della`, `della_ties`),
      - Explicit Signal `output.weight` / `lm_head.weight` blend (`scope='lm_head_only'`),
      - Exact FP32 `maya-ik2` orthogonal refusal projection (`W' = W - scale * Q (Q^T W)`),
      - Bit-for-bit verbatim preservation of frozen tensors (`token_embd`, `*norm*`, `*.bias`,
        `nextn`/`mtp`, `visual`), unchanged tensors, and native `F32`/`F16`/`BF16` dtypes,
      - Seamless mixed-dtype parent decoding (e.g. Base `Q8_0` + Parent `F32` on `ssm_alpha`/`ssm_beta`),
      - O(1)-RAM streaming: only one tensor per model resident at a time, preserving stock base
        GGUF tokenizer/vocab/chat_template metadata verbatim with zero EOF overlay.
    """
    base_path = Path(base_gguf)
    out_path = Path(out_gguf)
    assert_not_forbidden_source(name="base", path=base_path)
    policy_audit = enforce_parent_policy(
        parents,
        enable_qwopus=enable_qwopus,
        qwopus_override_receipt=qwopus_override_receipt,
        qwopus_receipt_sha256=qwopus_receipt_sha256,
    )

    valid_methods = {
        "linear",
        "task_arithmetic",
        "ties",
        "dare_ties",
        "dare_linear",
        "della",
        "della_ties",
        "della_linear",
        "orthogonal_lm_head_only",
    }
    if method not in valid_methods:
        raise ValueError(f"unsupported GGUF merge method {method!r}; expected one of {sorted(valid_methods)}")

    if stage0_report is not None and method in ("dare_ties", "dare_linear", "della", "della_ties"):
        if not stage0_report.get("dare_gate_passed", False):
            raise DareGateError(
                f"merge_q8_gguf refused stochastic merge method {method!r}: Stage 0 DARE <= 0.002 gate failed"
            )

    if refusal_projection_mode not in ("weight", "delta"):
        raise ValueError(
            f"refusal_projection_mode must be 'weight' or 'delta', got {refusal_projection_mode!r}"
        )

    active_parents = [p for p in parents if p.enabled]
    signal_parents = [p for p in active_parents if p.scope == "lm_head_only"]
    trunk_parents = [p for p in active_parents if p.scope != "lm_head_only"]
    if method == "della_linear" and len(trunk_parents) >= 2:
        raise PolicyViolationError("della_linear forbidden for >= 2 trunk parents (S2D-05)")

    preflight_report: dict[str, Any] | None = None
    if run_supply_chain_preflight:
        preflight_report = stage_0_0_supply_chain_preflight(
            base_dir=base_path,
            parents=active_parents,
            allow_template_drift=allow_template_drift,
            inspect_dead_blocks=False,
        )

    compat_report = check_gguf_merge_compatibility(
        base_path,
        active_parents,
        strict_tensor_match=require_compatible_parents,
        allow_dtype_mismatch=True,
    )
    if require_compatible_parents and not compat_report["compatible"]:
        bad = [
            f"{pr['name']}: {'; '.join(pr['incompatibility_reasons'])}"
            for pr in compat_report["parents"]
            if not pr["compatible"]
        ]
        if compat_report["base"]["reasons"]:
            bad.insert(0, "base: " + "; ".join(compat_report["base"]["reasons"]))
        raise VerificationError(
            "GGUF merge compatibility check FAILED (fail-closed): " + " | ".join(bad)
        )

    refusal_layer_map: dict[int, tuple[np.ndarray, float]] = {}
    refusal_audit: dict[str, Any] | None = None
    if refusal_bank is not None:
        refusal_layer_map, refusal_audit = _load_maya_ik2_refusal_bank(
            refusal_bank, quant_id="Q8_0"
        )

    if freeze_patterns is not None:
        active_freeze = tuple(freeze_patterns)
    elif profile is not None:
        merged_pats = list(DEFAULT_GGUF_FREEZE_PATTERNS)
        for pat in profile.tune.get("freeze_patterns", ()):
            if pat not in merged_pats:
                merged_pats.append(pat)
        active_freeze = tuple(merged_pats)
    else:
        active_freeze = DEFAULT_GGUF_FREEZE_PATTERNS

    eff_ties_density = float(
        ties_density
        if ties_density is not None
        else (profile.tune.get("ties_density", 0.20) if profile is not None else 0.20)
    )
    eff_dare_density = float(
        dare_density
        if dare_density is not None
        else (profile.tune.get("dare_density", 0.50) if profile is not None else 0.50)
    )
    eff_della_density = float(
        della_density
        if della_density is not None
        else (profile.tune.get("della_density", 0.50) if profile is not None else 0.50)
    )
    eff_della_epsilon = float(
        della_epsilon
        if della_epsilon is not None
        else (profile.tune.get("della_epsilon", 0.20) if profile is not None else 0.20)
    )
    num_layers_for_ramp = (
        profile.num_layers
        if profile is not None
        else max(1, (compat_report["decoder_deltanet_layout"] or {}).get("discovered_layer_count", 64))
    )
    freeze_mtp_blocks = any(p in active_freeze for p in ("mtp.", "nextn."))

    rng = np.random.default_rng(seed)
    conv1d_della_checks: list[dict[str, Any]] = []
    lm_head_blends: list[dict[str, Any]] = []
    refusal_projections: list[dict[str, Any]] = []
    frozen_count = 0
    verbatim_non_q8_count = 0
    merged_trunk_count = 0
    passthrough_count = 0
    mixed_dtype_merges = 0
    suffix_tuple = tuple(refusal_target_suffixes)

    extra_kv: dict[str, Any] = {
        "epyc.merge.schema": GGUF_MERGE_SCHEMA,
        "epyc.merge.method": method,
        "epyc.merge.parents": [p.name for p in active_parents],
    }
    if profile is not None:
        extra_kv["epyc.merge.profile_id"] = profile.profile_id

    writer = GGUFWriter.from_base_gguf(out_path, base_path, extra_kv=extra_kv)
    try:
        with GGUFCheckpoint(base_path) as base_ckpt:
            ordered_names = base_ckpt.tensor_names_in_order()
            mtp_layer_ids = _detect_gguf_mtp_layers(ordered_names) if freeze_mtp_blocks else set()
            parent_ckpts: dict[str, GGUFCheckpoint] = {}
            try:
                for p in active_parents:
                    assert p.path is not None
                    parent_ckpts[p.name] = GGUFCheckpoint(p.path)

                for tname in ordered_names:
                    entry = base_ckpt.entry(tname)
                    lid = parse_layer_index(tname)

                    # 1. Explicit Signal output.weight / lm_head.weight blend (NEVER frozen when Signal active!)
                    if _is_lm_head_tensor(tname) and signal_parents:
                        base_f32 = base_ckpt.read_f32(tname)
                        merged_f32 = base_f32.copy()
                        for sp in signal_parents:
                            pckpt = parent_ckpts[sp.name]
                            if tname not in pckpt:
                                continue
                            sig_f32 = pckpt.read_f32(tname)
                            delta_sig = sig_f32 - base_f32
                            merged_f32 = merged_f32 + np.float32(sp.beta) * delta_sig
                            lm_head_blends.append(
                                {
                                    "tensor": tname,
                                    "parent": sp.name,
                                    "beta": float(sp.beta),
                                    "delta_fro": float(np.linalg.norm(delta_sig.astype(np.float64))),
                                    "base_fro": float(np.linalg.norm(base_f32.astype(np.float64))),
                                }
                            )
                        writer.write_tensor_f32(tname, merged_f32, dtype=entry.dtype)
                        continue

                    # 2. Frozen groups (token_embd, *norm*, *.bias, nextn/mtp, visual) copied bit-for-bit.
                    is_mtp_blk = (lid is not None) and (lid in mtp_layer_ids)
                    if is_mtp_blk or is_frozen_tensor(
                        tname, active_freeze, allow_lm_head=bool(signal_parents)
                    ):
                        raw, _, _ = base_ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)
                        frozen_count += 1
                        continue

                    # 3. Optional strict verbatim preservation of all non-Q8 native float tensors.
                    if preserve_non_q8_verbatim and entry.dtype in GGUF_NATIVE_FLOAT_DTYPES:
                        raw, _, _ = base_ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)
                        verbatim_non_q8_count += 1
                        continue

                    wants_refusal_proj = (
                        bool(refusal_layer_map)
                        and (lid is not None)
                        and (lid in refusal_layer_map)
                        and tname.endswith(suffix_tuple)
                    )

                    # 4. Passthrough when no trunk merge and no refusal projection apply.
                    if (not trunk_parents or _is_lm_head_tensor(tname)) and not wants_refusal_proj:
                        raw, _, _ = base_ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)
                        passthrough_count += 1
                        continue

                    base_f32 = base_ckpt.read_f32(tname)
                    weighted_deltas: list[np.ndarray] = []
                    if trunk_parents and not _is_lm_head_tensor(tname):
                        for tp in trunk_parents:
                            pckpt = parent_ckpts[tp.name]
                            if tname not in pckpt:
                                continue
                            if is_frozen_tensor(tname, tp.freeze_patterns, allow_lm_head=False):
                                continue
                            p_entry = pckpt.entry(tname)
                            if p_entry.shape != entry.shape:
                                continue
                            if p_entry.dtype != entry.dtype:
                                mixed_dtype_merges += 1
                            p_f32 = pckpt.read_f32(tname)
                            delta = p_f32 - base_f32
                            if not np.any(delta != 0.0):
                                continue
                            eff_w = _depth_alpha_weight(
                                tname,
                                tp.depth_alpha if tp.depth_alpha is not None else depth_alpha,
                                num_layers_for_ramp,
                                tp.weight,
                            )
                            if method in ("della", "della_ties", "della_linear"):
                                pruned, dstats = della_magprune_exact(
                                    delta,
                                    density=eff_della_density,
                                    epsilon=eff_della_epsilon,
                                    rng=rng,
                                )
                                if dstats["was_3d_conv1d"] or "conv1d" in tname:
                                    conv1d_della_checks.append(
                                        {"tensor": tname, "parent": tp.name, **dstats}
                                    )
                            elif method in ("dare_ties", "dare_linear"):
                                pruned = dare_sparsify_exact(
                                    delta, density=eff_dare_density, rng=rng
                                )
                            elif method == "ties":
                                pruned = ties_trim_top_k(delta, density=eff_ties_density)
                            elif method in ("linear", "task_arithmetic"):
                                pruned = delta
                            else:
                                raise ValueError(f"unsupported GGUF merge method: {method!r}")
                            weighted_deltas.append(np.float32(eff_w) * pruned)

                    if not weighted_deltas and not wants_refusal_proj:
                        raw, _, _ = base_ckpt.read_raw(tname)
                        writer.write_tensor_raw(tname, raw)
                        passthrough_count += 1
                        continue

                    if weighted_deltas:
                        if method in ("della", "della_ties", "dare_ties", "ties"):
                            merged_delta = ties_elect_disjoint_mean(weighted_deltas)
                        else:
                            merged_delta = np.sum(
                                np.stack(weighted_deltas, axis=0), axis=0, dtype=np.float32
                            )
                    else:
                        merged_delta = np.zeros_like(base_f32, dtype=np.float32)

                    if wants_refusal_proj:
                        assert lid is not None
                        q_dirs, layer_sc = refusal_layer_map[lid]
                        eff_sc = float(refusal_projection_scale) * float(layer_sc)
                        if refusal_projection_mode == "delta":
                            merged_delta, pmeta = apply_maya_ik2_orthogonal_projection(
                                merged_delta, q_dirs, scale=eff_sc
                            )
                            merged_f32 = base_f32 + merged_delta
                        else:
                            merged_f32, pmeta = apply_maya_ik2_orthogonal_projection(
                                base_f32 + merged_delta, q_dirs, scale=eff_sc
                            )
                        refusal_projections.append(
                            {
                                "tensor": tname,
                                "layer_idx": lid,
                                "mode": refusal_projection_mode,
                                **pmeta,
                            }
                        )
                    else:
                        merged_f32 = base_f32 + merged_delta

                    writer.write_tensor_f32(tname, merged_f32, dtype=entry.dtype)
                    merged_trunk_count += 1
            finally:
                for ckpt in parent_ckpts.values():
                    ckpt.close()
        write_info = writer.finalize()
    except Exception:
        writer.abort()
        raise

    return {
        "schema_version": GGUF_MERGE_SCHEMA,
        "input_format": "gguf-q8",
        "merge_method": method,
        "policy": policy_audit,
        "supply_chain_preflight": preflight_report,
        "compatibility": compat_report,
        "output": write_info,
        "lm_head_blends": lm_head_blends,
        "conv1d_della_checks": conv1d_della_checks,
        "refusal_projection": {
            "enabled": bool(refusal_layer_map),
            "mode": refusal_projection_mode if refusal_layer_map else None,
            "scale": float(refusal_projection_scale),
            "bank_audit": refusal_audit,
            "applied_tensors": refusal_projections,
        },
        "counts": {
            "frozen_tensors": frozen_count,
            "verbatim_non_q8_tensors": verbatim_non_q8_count,
            "lm_head_blended_tensors": len(lm_head_blends),
            "merged_trunk_tensors": merged_trunk_count,
            "passthrough_tensors": passthrough_count,
            "mixed_dtype_merges": mixed_dtype_merges,
            "refusal_projected_tensors": len(refusal_projections),
        },
        "nan_inf_verified": True,
        "tensor_sha256s": writer.tensor_sha256s,
    }


def stage_1_stream_merge(
    *,
    base_dir: Path | str,
    parents: Sequence[ParentSpec],
    out_dir: Path | str,
    profile: TuneProfile,
    stage0_report: dict[str, Any],
    merge_method: str | None = None,
    input_format: str = "auto",
    enable_qwopus: bool = False,
    qwopus_override_receipt: Path | str | None = None,
    qwopus_receipt_sha256: str | None = None,
    preserve_non_q8_verbatim: bool = False,
    refusal_bank: Path | str | dict[int, Any] | None = None,
    refusal_projection_mode: str = "weight",
    refusal_projection_scale: float = 1.0,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    seed: int = 20261130,
) -> dict[str, Any]:
    """CPU-streaming safetensors or Q8_0 GGUF merge: Signal `lm_head` blend + NaN-free FP32 DELLA."""
    base_path = Path(base_dir)
    out_path = Path(out_dir)
    resolved_format = detect_checkpoint_format(base_path, input_format=input_format)
    method = merge_method or str(stage0_report["resolved_method"])

    if resolved_format == "gguf-q8":
        default_depth_alpha = profile.tune.get("depth_alpha")
        default_da_pair = (
            (float(default_depth_alpha[0]), float(default_depth_alpha[1]))
            if isinstance(default_depth_alpha, (list, tuple)) and len(default_depth_alpha) == 2
            else None
        )
        if out_path.suffix.lower() == ".gguf":
            gguf_out = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            gguf_out = out_path / f"{profile.profile_id}-merged-Q8_0.gguf"
        res = merge_q8_gguf(
            base_gguf=base_path,
            parents=parents,
            out_gguf=gguf_out,
            profile=profile,
            method=method,
            stage0_report=stage0_report,
            enable_qwopus=enable_qwopus,
            qwopus_override_receipt=qwopus_override_receipt,
            qwopus_receipt_sha256=qwopus_receipt_sha256,
            depth_alpha=default_da_pair,
            preserve_non_q8_verbatim=preserve_non_q8_verbatim,
            refusal_bank=refusal_bank,
            refusal_projection_mode=refusal_projection_mode,
            refusal_projection_scale=refusal_projection_scale,
            seed=seed,
        )
        return {
            "stage": 1,
            "name": "cpu_stream_merge",
            "tagalong_files_copied": [],
            **res,
        }

    assert_not_forbidden_source(name="base", path=base_path)
    enforce_parent_policy(
        parents,
        enable_qwopus=enable_qwopus,
        qwopus_override_receipt=qwopus_override_receipt,
        qwopus_receipt_sha256=qwopus_receipt_sha256,
    )

    if method in ("dare_ties", "dare_linear", "della", "della_ties"):
        if not stage0_report.get("dare_gate_passed", False):
            raise DareGateError(
                f"Stage 1 refused stochastic merge method {method!r}: Stage 0 DARE <= 0.002 gate failed"
            )

    active_parents = [p for p in parents if p.enabled]
    signal_parents = [p for p in active_parents if p.scope == "lm_head_only"]
    trunk_parents = [p for p in active_parents if p.scope != "lm_head_only"]
    if method == "della_linear" and len(trunk_parents) >= 2:
        raise PolicyViolationError("della_linear forbidden for >= 2 trunk parents (S2D-05)")

    freeze_patterns = tuple(profile.tune.get("freeze_patterns", DEFAULT_FREEZE_PATTERNS))
    della_density = float(profile.tune.get("della_density", 0.50))
    della_epsilon = float(profile.tune.get("della_epsilon", 0.20))
    dare_density = float(profile.tune.get("dare_density", 0.50))
    ties_density = float(profile.tune.get("ties_density", 0.20))
    default_depth_alpha = profile.tune.get("depth_alpha")
    default_da_pair = (
        (float(default_depth_alpha[0]), float(default_depth_alpha[1]))
        if isinstance(default_depth_alpha, (list, tuple)) and len(default_depth_alpha) == 2
        else None
    )

    rng = np.random.default_rng(seed)
    conv1d_della_checks: list[dict[str, Any]] = []
    lm_head_blends: list[dict[str, Any]] = []
    frozen_count = 0
    merged_trunk_count = 0
    passthrough_count = 0

    writer = ShardedSafetensorsWriter(
        out_path,
        max_shard_bytes=max_shard_bytes,
        metadata={
            "pipeline": "unified_qwen_tune",
            "stage": "1_stream_merge",
            "profile_id": profile.profile_id,
            "arch_family": profile.arch_family,
            "merge_method": method,
        },
    )

    with ShardedSafetensorsCheckpoint(base_path) as base_ckpt:
        parent_ckpts: dict[str, ShardedSafetensorsCheckpoint] = {}
        try:
            for p in active_parents:
                assert p.path is not None
                parent_ckpts[p.name] = ShardedSafetensorsCheckpoint(p.path)

            for tname in base_ckpt.keys():
                entry = base_ckpt.entry(tname)

                # 1. Explicit Signal lm_head.weight orthogonal blend (NEVER frozen when Signal active!)
                if "lm_head" in tname and signal_parents:
                    base_f32 = base_ckpt.read_f32(tname)
                    merged_f32 = base_f32.copy()
                    for sp in signal_parents:
                        pckpt = parent_ckpts[sp.name]
                        if tname not in pckpt:
                            continue
                        sig_f32 = pckpt.read_f32(tname)
                        delta_sig = sig_f32 - base_f32
                        merged_f32 = merged_f32 + np.float32(sp.beta) * delta_sig
                        lm_head_blends.append(
                            {
                                "tensor": tname,
                                "parent": sp.name,
                                "beta": float(sp.beta),
                                "delta_fro": float(np.linalg.norm(delta_sig.astype(np.float64))),
                                "base_fro": float(np.linalg.norm(base_f32.astype(np.float64))),
                            }
                        )
                    writer.add_f32(tname, merged_f32, dtype=entry.dtype)
                    continue

                # 2. Frozen groups (embed_tokens, *norm*, mtp.*, visual.*) copied bit-identically.
                if is_frozen_tensor(tname, freeze_patterns, allow_lm_head=bool(signal_parents)):
                    raw, dtype, shape = base_ckpt.read_raw(tname)
                    writer.add_raw(tname, raw, dtype, shape)
                    frozen_count += 1
                    continue

                # 3. Trunk merge (if any trunk parent modifies this tensor).
                if not trunk_parents or ("lm_head" in tname):
                    raw, dtype, shape = base_ckpt.read_raw(tname)
                    writer.add_raw(tname, raw, dtype, shape)
                    passthrough_count += 1
                    continue

                base_f32 = base_ckpt.read_f32(tname)
                weighted_deltas: list[np.ndarray] = []
                for tp in trunk_parents:
                    pckpt = parent_ckpts[tp.name]
                    if tname not in pckpt:
                        continue
                    if is_frozen_tensor(tname, tp.freeze_patterns, allow_lm_head=False):
                        continue
                    p_f32 = pckpt.read_f32(tname)
                    delta = p_f32 - base_f32
                    if not np.any(delta != 0.0):
                        continue
                    eff_w = _depth_alpha_weight(
                        tname,
                        tp.depth_alpha if tp.depth_alpha is not None else default_da_pair,
                        profile.num_layers,
                        tp.weight,
                    )
                    if method in ("della", "della_ties", "della_linear"):
                        pruned, dstats = della_magprune_exact(
                            delta,
                            density=della_density,
                            epsilon=della_epsilon,
                            rng=rng,
                        )
                        if dstats["was_3d_conv1d"] or "conv1d" in tname:
                            conv1d_della_checks.append({"tensor": tname, "parent": tp.name, **dstats})
                    elif method in ("dare_ties", "dare_linear"):
                        pruned = dare_sparsify_exact(delta, density=dare_density, rng=rng)
                    elif method == "ties":
                        pruned = ties_trim_top_k(delta, density=ties_density)
                    elif method in ("linear", "task_arithmetic"):
                        pruned = delta
                    else:
                        raise ValueError(f"unsupported merge method: {method!r}")
                    weighted_deltas.append(np.float32(eff_w) * pruned)

                if not weighted_deltas:
                    raw, dtype, shape = base_ckpt.read_raw(tname)
                    writer.add_raw(tname, raw, dtype, shape)
                    passthrough_count += 1
                    continue

                if method in ("della", "della_ties", "dare_ties", "ties"):
                    merged_delta = ties_elect_disjoint_mean(weighted_deltas)
                else:
                    merged_delta = np.sum(
                        np.stack(weighted_deltas, axis=0), axis=0, dtype=np.float32
                    )
                merged_f32 = base_f32 + merged_delta
                writer.add_f32(tname, merged_f32, dtype=entry.dtype)
                merged_trunk_count += 1
        finally:
            for ckpt in parent_ckpts.values():
                ckpt.close()

    write_info = writer.finalize()
    tagalongs = copy_stock_tagalong_files(
        base_path,
        out_path,
        tagalong_files=profile.tune.get("tagalong_files", DEFAULT_TAGALONG_FILES),
    )

    return {
        "stage": 1,
        "name": "cpu_stream_merge",
        "input_format": "safetensors",
        "merge_method": method,
        "output": write_info,
        "tagalong_files_copied": tagalongs,
        "lm_head_blends": lm_head_blends,
        "conv1d_della_checks": conv1d_della_checks,
        "counts": {
            "frozen_tensors": frozen_count,
            "lm_head_blended_tensors": len(lm_head_blends),
            "merged_trunk_tensors": merged_trunk_count,
            "passthrough_tensors": passthrough_count,
        },
        "nan_inf_verified": True,
        "tensor_sha256s": writer.tensor_sha256s,
    }


# ---------------------------------------------------------------------------
# Stage 2: Dense + Sparse Weight-Space Programming (WSP) + SHA-256 Round-Trip
# ---------------------------------------------------------------------------


def apply_dense_rank1_wsp(
    weight_f32: np.ndarray,
    *,
    d_vec: np.ndarray,
    u_vec: np.ndarray,
    n_w: float,
    alpha: float = 0.10,
    u_nothink_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """ConceptCountry (`E-01`/`S2D-03`) dense rank-1 additive write:

        W' = W + alpha * n_w * (d u^T / ||u||^2)

    Optionally projects `u` orthogonal to non-thinking input basis `u_nothink_basis`
    so thinking-OFF activations suffer zero residual shift (`S2D-03` §4.1).
    """
    W = np.asarray(weight_f32, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError(f"dense rank-1 WSP expects 2D weight matrix, got shape {W.shape}")
    d = np.asarray(d_vec, dtype=np.float64).reshape(-1)
    u = np.asarray(u_vec, dtype=np.float64).reshape(-1)
    if d.shape[0] != W.shape[0] or u.shape[0] != W.shape[1]:
        raise ValueError(
            f"dimension mismatch: W={W.shape}, d={d.shape}, u={u.shape}"
        )

    d_norm = float(np.linalg.norm(d))
    if d_norm <= 1e-12:
        raise ValueError("dense rank-1 WSP direction d_vec has near-zero norm")
    d_unit = d / d_norm

    nothink_proj_removed = 0.0
    if u_nothink_basis is not None:
        basis = np.asarray(u_nothink_basis, dtype=np.float64)
        if basis.ndim == 1:
            basis = basis[:, None]
        if basis.shape[0] != u.shape[0]:
            raise ValueError(f"u_nothink_basis rows {basis.shape[0]} != u len {u.shape[0]}")
        q_basis, _ = np.linalg.qr(basis, mode="reduced")
        proj = q_basis @ (q_basis.T @ u)
        nothink_proj_removed = float(np.linalg.norm(proj))
        u = u - proj

    u_sq = float(np.dot(u, u))
    if u_sq <= 1e-12:
        raise ValueError("dense rank-1 WSP input vector u_vec has near-zero norm after projection")

    delta = (float(alpha) * float(n_w) / u_sq) * np.outer(d_unit, u)
    W_out = (W.astype(np.float64) + delta).astype(np.float32)
    w_fro = float(np.linalg.norm(W.astype(np.float64)))
    d_fro = float(np.linalg.norm(delta))
    return W_out, {
        "mode": "add_rank1_down_proj",
        "alpha": float(alpha),
        "n_w": float(n_w),
        "delta_fro": d_fro,
        "base_fro": w_fro,
        "rel_fro": d_fro / max(w_fro, 1e-30),
        "nothink_proj_removed": nothink_proj_removed,
    }


def make_orthogonal_random_control_direction(
    d_vec: np.ndarray, *, seed: int = 20261130
) -> np.ndarray:
    """Sample a unit random control direction strictly orthogonal to `d_vec` (`r ⊥ d`)."""
    d = np.asarray(d_vec, dtype=np.float64).reshape(-1)
    d_norm = float(np.linalg.norm(d))
    if d_norm <= 1e-12 or d.size < 2:
        raise ValueError("cannot build orthogonal control for degenerate direction")
    d_unit = d / d_norm
    rng = np.random.default_rng(seed)
    for _ in range(16):
        r = rng.standard_normal(d.shape[0])
        r = r - float(np.dot(r, d_unit)) * d_unit
        rn = float(np.linalg.norm(r))
        if rn > 1e-8:
            return (r / rn).astype(np.float32)
    raise RuntimeError("failed to sample orthogonal control direction")


def apply_sparse_col_wsp(
    weight_f32: np.ndarray,
    *,
    u_dir: np.ndarray,
    act_diff: np.ndarray | None = None,
    col_indices: Sequence[int] | None = None,
    k_cols: int = 64,
    alpha: float = 2.5,
    allow_high_alpha: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """MIT CSAIL / Astra `p50c` (`S4C-02`) sparse K-column subtractive counter-write:

        proj = u^T W
        score_j = proj_j * (a_rep_j - a_prod_j)
        W' = W - alpha * outer(u, mask_K * (u^T W))
    """
    if alpha <= 0.0:
        raise ValueError(f"sparse WSP alpha must be > 0, got {alpha}")
    if alpha > SPARSE_WSP_ALPHA_SAFE_MAX and not allow_high_alpha:
        raise PolicyViolationError(
            f"sparse WSP alpha={alpha} exceeds safe cap {SPARSE_WSP_ALPHA_SAFE_MAX} "
            "(S4C-02 p50c: alpha=6 induced 4.43% whitespace_tail_cut); pass allow_high_alpha=True to override."
        )
    W = np.asarray(weight_f32, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError(f"sparse col WSP expects 2D weight matrix, got shape {W.shape}")
    u = np.asarray(u_dir, dtype=np.float64).reshape(-1)
    if u.shape[0] != W.shape[0]:
        raise ValueError(f"u_dir len {u.shape[0]} != W rows {W.shape[0]}")
    u_norm = float(np.linalg.norm(u))
    if u_norm <= 1e-12:
        raise ValueError("sparse col WSP u_dir has near-zero norm")
    u_unit = u / u_norm

    W64 = W.astype(np.float64)
    proj = u_unit @ W64  # [d_ff]
    n_cols = W.shape[1]

    if col_indices is not None:
        selected = np.array(sorted({int(i) for i in col_indices}), dtype=np.int64)
        if selected.size == 0 or selected.min() < 0 or selected.max() >= n_cols:
            raise ValueError(f"invalid col_indices for n_cols={n_cols}")
    else:
        k_eff = min(int(k_cols), n_cols)
        if k_eff <= 0:
            raise ValueError(f"k_cols must be >= 1, got {k_cols}")
        if act_diff is not None:
            ad = np.asarray(act_diff, dtype=np.float64).reshape(-1)
            if ad.shape[0] != n_cols:
                raise ValueError(f"act_diff len {ad.shape[0]} != W cols {n_cols}")
            scores = proj * ad
        else:
            scores = np.abs(proj)
        selected = np.sort(np.argsort(-scores, kind="mergesort")[:k_eff]).astype(np.int64)

    mask = np.zeros(n_cols, dtype=np.float64)
    mask[selected] = 1.0
    delta = -float(alpha) * np.outer(u_unit, mask * proj)
    W_out = (W64 + delta).astype(np.float32)
    w_fro = float(np.linalg.norm(W64))
    d_fro = float(np.linalg.norm(delta))

    return W_out, {
        "mode": "sparse_col_loop_delete",
        "alpha": float(alpha),
        "k_cols": int(selected.size),
        "selected_columns": [int(i) for i in selected.tolist()],
        "delta_fro": d_fro,
        "base_fro": w_fro,
        "rel_fro": d_fro / max(w_fro, 1e-30),
    }


def _pack_tensor_diff(
    tensor_key_prefix: str,
    base_raw: bytes,
    edited_raw: bytes,
    dtype: str,
    shape: tuple[int, ...],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build a bit-exact compact diff (`sparse` or `lowrank_plus_fixup`) matching `S4C-02`."""
    elem_bytes = _ST_DTYPE_INFO[dtype][0]
    raw_u_dtype = np.dtype("<u2") if elem_bytes == 2 else (np.dtype("<u4") if elem_bytes == 4 else np.dtype("<u1"))
    b_arr = np.frombuffer(base_raw, dtype=raw_u_dtype)
    e_arr = np.frombuffer(edited_raw, dtype=raw_u_dtype)
    diff_idx = np.flatnonzero(b_arr != e_arr).astype(np.int64)
    total_elems = int(b_arr.size)
    changed_frac = float(diff_idx.size) / max(1, total_elems)

    arrays: dict[str, np.ndarray] = {}
    if changed_frac <= 0.30 or len(shape) != 2 or dtype not in ("BF16", "F32"):
        encoding = "sparse"
        arrays[f"{tensor_key_prefix}__idx"] = diff_idx
        arrays[f"{tensor_key_prefix}__val"] = e_arr[diff_idx].copy()
        n_fixups = 0
    else:
        # Rank-1 SVD approximation + exact bit-level rounding fixups for 100% SHA-256 identity.
        encoding = "lowrank_plus_fixup"
        b_f32 = _decode_raw_to_f32(base_raw, dtype, shape).astype(np.float64)
        e_f32 = _decode_raw_to_f32(edited_raw, dtype, shape).astype(np.float64)
        diff_mat = e_f32 - b_f32
        u_svd, s_svd, vt_svd = np.linalg.svd(diff_mat, full_matrices=False)
        u1 = (u_svd[:, 0] * s_svd[0]).astype(np.float32)
        v1 = vt_svd[0, :].astype(np.float32)
        recon_f32 = (b_f32.astype(np.float32) + np.outer(u1, v1)).astype(np.float32)
        recon_raw = _encode_f32_to_raw(recon_f32, dtype)
        r_arr = np.frombuffer(recon_raw, dtype=raw_u_dtype)
        fix_idx = np.flatnonzero(r_arr != e_arr).astype(np.int64)
        arrays[f"{tensor_key_prefix}__u1"] = u1
        arrays[f"{tensor_key_prefix}__v1"] = v1
        arrays[f"{tensor_key_prefix}__fix_idx"] = fix_idx
        arrays[f"{tensor_key_prefix}__fix_val"] = e_arr[fix_idx].copy()
        n_fixups = int(fix_idx.size)

    meta = {
        "dtype": dtype,
        "shape": list(shape),
        "encoding": encoding,
        "base_sha256": sha256_bytes(base_raw),
        "edited_sha256": sha256_bytes(edited_raw),
        "changed_elements": int(diff_idx.size),
        "total_elements": total_elems,
        "changed_frac": changed_frac,
        "rounding_fixups": n_fixups,
    }
    return arrays, meta


def reconstruct_tensor_from_diff(
    base_raw: bytes,
    tensor_meta: dict[str, Any],
    diff_npz: Any,
    tensor_key_prefix: str,
) -> bytes:
    """Reconstruct exact edited tensor bytes from base bytes + diff archive."""
    dtype = str(tensor_meta["dtype"])
    shape = tuple(int(x) for x in tensor_meta["shape"])
    encoding = str(tensor_meta["encoding"])
    elem_bytes = _ST_DTYPE_INFO[dtype][0]
    raw_u_dtype = np.dtype("<u2") if elem_bytes == 2 else (np.dtype("<u4") if elem_bytes == 4 else np.dtype("<u1"))

    if encoding == "sparse":
        out = np.frombuffer(base_raw, dtype=raw_u_dtype).copy()
        idx = diff_npz[f"{tensor_key_prefix}__idx"]
        val = diff_npz[f"{tensor_key_prefix}__val"]
        if idx.size:
            out[idx] = val
        return out.tobytes()
    if encoding == "lowrank_plus_fixup":
        b_f32 = _decode_raw_to_f32(base_raw, dtype, shape)
        u1 = diff_npz[f"{tensor_key_prefix}__u1"].astype(np.float32)
        v1 = diff_npz[f"{tensor_key_prefix}__v1"].astype(np.float32)
        recon_f32 = (b_f32 + np.outer(u1, v1)).astype(np.float32)
        recon_raw = _encode_f32_to_raw(recon_f32, dtype)
        out = np.frombuffer(recon_raw, dtype=raw_u_dtype).copy()
        fix_idx = diff_npz[f"{tensor_key_prefix}__fix_idx"]
        fix_val = diff_npz[f"{tensor_key_prefix}__fix_val"]
        if fix_idx.size:
            out[fix_idx] = fix_val
        return out.tobytes()
    raise ValueError(f"unknown WSP diff encoding: {encoding!r}")


def verify_wsp_roundtrip(
    *,
    pre_edit_dir: Path | str,
    post_edit_dir: Path | str,
    manifest_path: Path | str,
) -> dict[str, Any]:
    """Fail-closed SHA-256 diff & bit-exact round-trip verification (`S4C-02` contract)."""
    manifest_p = Path(manifest_path)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    diff_path = manifest_p.parent / manifest["diff_archive"]
    actual_diff_sha = sha256_file(diff_path)
    if actual_diff_sha != manifest["diff_archive_sha256"]:
        raise VerificationError(
            f"WSP diff archive SHA-256 mismatch: expected {manifest['diff_archive_sha256']}, "
            f"got {actual_diff_sha}"
        )

    edited_entries: dict[str, dict[str, Any]] = manifest["edited_tensors"]
    verified_edited = 0
    verified_untouched = 0

    with (
        ShardedSafetensorsCheckpoint(pre_edit_dir) as pre_ckpt,
        ShardedSafetensorsCheckpoint(post_edit_dir) as post_ckpt,
        np.load(diff_path) as diff_npz,
    ):
        pre_keys = set(pre_ckpt.keys())
        post_keys = set(post_ckpt.keys())
        if pre_keys != post_keys:
            raise VerificationError(
                f"WSP round-trip tensor set mismatch: diff={sorted(pre_keys ^ post_keys)[:5]}"
            )

        for tname in sorted(pre_keys):
            if tname in edited_entries:
                tmeta = edited_entries[tname]
                pre_raw, _, _ = pre_ckpt.read_raw(tname)
                if sha256_bytes(pre_raw) != tmeta["base_sha256"]:
                    raise VerificationError(f"WSP base_sha256 mismatch on {tname!r}")
                recon_raw = reconstruct_tensor_from_diff(
                    pre_raw, tmeta, diff_npz, tmeta["diff_key_prefix"]
                )
                recon_sha = sha256_bytes(recon_raw)
                post_sha = post_ckpt.tensor_sha256(tname)
                if recon_sha != tmeta["edited_sha256"] or recon_sha != post_sha:
                    raise VerificationError(
                        f"WSP round-trip SHA-256 mismatch on {tname!r}: "
                        f"recon={recon_sha}, manifest={tmeta['edited_sha256']}, post={post_sha}"
                    )
                verified_edited += 1
            else:
                if pre_ckpt.tensor_sha256(tname) != post_ckpt.tensor_sha256(tname):
                    raise VerificationError(
                        f"WSP unexpectedly modified untouched tensor {tname!r}"
                    )
                verified_untouched += 1

    return {
        "roundtrip_verified": True,
        "verified_edited_tensors": verified_edited,
        "verified_untouched_tensors": verified_untouched,
        "diff_archive_sha256": actual_diff_sha,
    }


def stage_2_wsp_edit(
    *,
    in_dir: Path | str,
    out_dir: Path | str,
    profile: TuneProfile,
    dense_edits: dict[str, dict[str, Any]] | None = None,
    sparse_edits: dict[str, dict[str, Any]] | None = None,
    wsp_schedule: str = "full",
    loop_passes: int = 3,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Apply dense + sparse WSP edits, emit SHA-256 diff archive & verify exact round-trip."""
    in_path = Path(in_dir)
    out_path = Path(out_dir)
    dense_map = dict(dense_edits or {})
    sparse_map = dict(sparse_edits or {})

    core_s, core_e = profile.loop_core_range
    if wsp_schedule not in ("full", "loop_scaled", "post_loop_only"):
        raise ValueError(f"invalid wsp_schedule: {wsp_schedule!r}")

    writer = ShardedSafetensorsWriter(
        out_path,
        max_shard_bytes=max_shard_bytes,
        metadata={
            "pipeline": "unified_qwen_tune",
            "stage": "2_wsp_edit",
            "profile_id": profile.profile_id,
            "wsp_schedule": wsp_schedule,
        },
    )

    diff_arrays: dict[str, np.ndarray] = {}
    edited_manifest_entries: dict[str, dict[str, Any]] = {}
    random_controls: dict[str, dict[str, Any]] = {}
    wsp_directions_by_layer: dict[int, list[float]] = {}
    untouched_count = 0

    with ShardedSafetensorsCheckpoint(in_path) as in_ckpt:
        for idx_t, tname in enumerate(in_ckpt.keys()):
            in_dense = tname in dense_map
            in_sparse = tname in sparse_map
            if not (in_dense or in_sparse):
                raw, dtype, shape = in_ckpt.read_raw(tname)
                writer.add_raw(tname, raw, dtype, shape)
                untouched_count += 1
                continue

            lid = parse_layer_index(tname)
            in_loop_core = lid is not None and (core_s <= lid < core_e)
            if wsp_schedule == "post_loop_only" and in_loop_core:
                raw, dtype, shape = in_ckpt.read_raw(tname)
                writer.add_raw(tname, raw, dtype, shape)
                untouched_count += 1
                continue

            base_raw, dtype, shape = in_ckpt.read_raw(tname)
            w_f32 = _decode_raw_to_f32(base_raw, dtype, shape)
            applied_ops: list[dict[str, Any]] = []

            if in_dense:
                spec = dense_map[tname]
                alpha = float(spec.get("alpha", profile.wsp_edit.get("dense_alpha", 0.10)))
                if wsp_schedule == "loop_scaled" and in_loop_core:
                    alpha = alpha / float(max(1, loop_passes))
                d_vec = np.asarray(spec["d_vec"], dtype=np.float32)
                u_vec = np.asarray(spec["u_vec"], dtype=np.float32)
                n_w = float(spec.get("n_w", 1.0))
                u_nothink = spec.get("u_nothink_basis")
                w_f32, op_meta = apply_dense_rank1_wsp(
                    w_f32,
                    d_vec=d_vec,
                    u_vec=u_vec,
                    n_w=n_w,
                    alpha=alpha,
                    u_nothink_basis=u_nothink,
                )
                op_meta["in_loop_core"] = in_loop_core
                applied_ops.append(op_meta)
                if lid is not None:
                    dn = d_vec.astype(np.float64)
                    dn = dn / max(float(np.linalg.norm(dn)), 1e-12)
                    wsp_directions_by_layer[lid] = dn.astype(np.float32).tolist()
                if profile.wsp_edit.get("require_random_orthogonal_control", True):
                    r_ctrl = make_orthogonal_random_control_direction(d_vec, seed=seed + idx_t)
                    cos_check = float(
                        abs(
                            np.dot(
                                r_ctrl.astype(np.float64),
                                d_vec.astype(np.float64)
                                / max(float(np.linalg.norm(d_vec)), 1e-12),
                            )
                        )
                    )
                    random_controls[tname] = {
                        "orthogonal_cos_with_d": cos_check,
                        "matched_delta_fro": op_meta["delta_fro"],
                    }

            if in_sparse:
                spec = sparse_map[tname]
                s_alpha = float(spec.get("alpha", profile.wsp_edit.get("sparse_alpha", 2.5)))
                if wsp_schedule == "loop_scaled" and in_loop_core:
                    s_alpha = s_alpha / float(max(1, loop_passes))
                w_f32, op_meta = apply_sparse_col_wsp(
                    w_f32,
                    u_dir=np.asarray(spec["u_dir"], dtype=np.float32),
                    act_diff=spec.get("act_diff"),
                    col_indices=spec.get("col_indices"),
                    k_cols=int(spec.get("k_cols", profile.wsp_edit.get("sparse_k", 64))),
                    alpha=s_alpha,
                    allow_high_alpha=bool(spec.get("allow_high_alpha", False)),
                )
                op_meta["in_loop_core"] = in_loop_core
                applied_ops.append(op_meta)

            edited_raw = _encode_f32_to_raw(w_f32, dtype)
            writer.add_raw(tname, edited_raw, dtype, shape)

            key_prefix = f"t{len(edited_manifest_entries):04d}"
            t_arrays, t_meta = _pack_tensor_diff(key_prefix, base_raw, edited_raw, dtype, shape)
            diff_arrays.update(t_arrays)
            t_meta["diff_key_prefix"] = key_prefix
            t_meta["layer_idx"] = lid
            t_meta["ops"] = applied_ops
            edited_manifest_entries[tname] = t_meta

    write_info = writer.finalize()
    tagalongs = copy_stock_tagalong_files(
        in_path,
        out_path,
        tagalong_files=profile.tune.get("tagalong_files", DEFAULT_TAGALONG_FILES),
    )

    diff_archive_name = "wsp_edit_diff.npz"
    diff_archive_path = out_path / diff_archive_name
    np.savez_compressed(diff_archive_path, **diff_arrays)
    diff_archive_sha = sha256_file(diff_archive_path)

    manifest_obj = {
        "schema_version": WSP_MANIFEST_SCHEMA,
        "profile_id": profile.profile_id,
        "wsp_schedule": wsp_schedule,
        "loop_passes": int(loop_passes),
        "diff_archive": diff_archive_name,
        "diff_archive_sha256": diff_archive_sha,
        "edited_tensor_count": len(edited_manifest_entries),
        "untouched_tensor_count": untouched_count,
        "edited_tensors": edited_manifest_entries,
        "random_orthogonal_controls": random_controls,
    }
    manifest_path = out_path / "wsp_manifest.json"
    manifest_path.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Mandatory fail-closed SHA-256 round-trip verification.
    roundtrip = verify_wsp_roundtrip(
        pre_edit_dir=in_path,
        post_edit_dir=out_path,
        manifest_path=manifest_path,
    )

    return {
        "stage": 2,
        "name": "wsp_dense_sparse_and_sha256_roundtrip",
        "wsp_schedule": wsp_schedule,
        "output": write_info,
        "tagalong_files_copied": tagalongs,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "diff_archive_path": str(diff_archive_path),
        "diff_archive_sha256": diff_archive_sha,
        "edited_tensor_count": len(edited_manifest_entries),
        "untouched_tensor_count": untouched_count,
        "edited_layers": sorted(
            {int(m["layer_idx"]) for m in edited_manifest_entries.values() if m["layer_idx"] is not None}
        ),
        "wsp_directions_by_layer": wsp_directions_by_layer,
        "random_orthogonal_controls": random_controls,
        "roundtrip": roundtrip,
    }


# ---------------------------------------------------------------------------
# Stage 3: `maya-ik2` Arditi Orthogonal Refusal-Direction Bank Hook
# ---------------------------------------------------------------------------


def _bugfixed_midlayer_bell_taper(
    n_steered: int, *, alpha_base: float = 1.0, beta: float = 0.0
) -> list[float]:
    """Salvaged 1-based bell taper (`S4C-04` §4.2) fixing Gabliteration Alg. 2's raw-layer sign flip."""
    if n_steered <= 0:
        return []
    if n_steered == 1 or beta == 0.0:
        return [float(alpha_base)] * n_steered
    scales: list[float] = []
    for i in range(1, n_steered + 1):
        xi = (2.0 * i - n_steered - 1.0) / float(n_steered - 1)  # strictly in [-1, 1]
        scale = float(alpha_base) * (1.0 + float(beta) * (1.0 - abs(xi)))
        if scale <= 0.0:
            raise VerificationError(f"non-positive bell taper scale {scale} at rank {i}")
        scales.append(scale)
    return scales


def stage_3_arditi_bank(
    *,
    out_dir: Path | str,
    profile: TuneProfile,
    visit_activations: dict[int, dict[str, Any]],
    method: str = "maya_ik2_dual_orthonormal",
    source_name: str = "in_house_maya_ik2_arditi",
    quant_id: str = "Q8_0",
    num_visits: int | None = None,
    visit_to_phys_layer: dict[int, int] | None = None,
    wsp_directions_by_layer: dict[int, Sequence[float]] | None = None,
    harmless_kld: float = 0.04,
    scale: float | None = None,
    bell_taper_beta: float | None = None,
    orthogonalize_against_wsp: bool = True,
    strict_wsp_orthogonality: bool = False,
) -> dict[str, Any]:
    """Build external runtime `maya-ik2` Arditi orthogonal refusal-direction bank.

    Explicitly rejects archived Heretic (`p-e-w/heretic#601`), Gabliteration, OBLITERATUS,
    and permanent-weight abliteration, enforces `harmless_kld < 0.10`, fits dual orthonormal
    (`think=off` + `think=on`) directions orthogonalized against the harmless mean per-quant
    and per-visit, and checks Stage 2 WSP orthogonality (`|cos(d_cc, d_refusal)| < 0.20`).
    """
    ablation_lock = validate_stage4_ablation_lock(
        ablation_engine=method,
        quant_id=quant_id,
        per_visit=True,
        source_name=source_name,
    )
    if method not in ("maya_ik2_dual_orthonormal", "arditi_runtime_bank"):
        raise PolicyViolationError(
            f"Stage 3 unsupported or disallowed ablation method {method!r}; "
            "only runtime 'maya_ik2_dual_orthonormal' / 'arditi_runtime_bank' are permitted."
        )

    max_kld = float(profile.gates.get("max_harmless_ablate_kld", ARDITI_KL_MAX))
    max_wsp_cos = float(profile.gates.get("max_wsp_arditi_cos", WSP_ARDITI_COS_MAX))
    if not math.isfinite(harmless_kld) or harmless_kld < 0.0:
        raise VerificationError(f"invalid harmless_kld={harmless_kld!r}")
    if harmless_kld >= max_kld:
        raise VerificationError(
            f"Stage 3 Arditi bank REJECTED: harmless_kld={harmless_kld:.4f} >= {max_kld:.4f} "
            "(vs OBLITERATUS 0.9624 / Gabliteration 0.111-0.292)."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dim = profile.hidden_size
    if visit_activations:
        first_act = next(iter(visit_activations.values()))
        dim = int(np.asarray(first_act["harmful_off"]).reshape(-1).shape[0])

    steered_visits = sorted(int(v) for v in visit_activations.keys())
    total_visits = int(
        num_visits
        if num_visits is not None
        else max(profile.num_layers, (max(steered_visits) + 1) if steered_visits else profile.num_layers)
    )
    directions = np.zeros((dim, 2, total_visits), dtype=np.float32)

    alpha_base = float(scale if scale is not None else profile.arditi.get("scale", 1.0))
    taper_beta = float(
        bell_taper_beta if bell_taper_beta is not None else profile.arditi.get("bell_taper_beta", 0.0)
    )
    taper_scales = _bugfixed_midlayer_bell_taper(
        len(steered_visits), alpha_base=alpha_base, beta=taper_beta
    )
    per_visit_scales = {v: s for v, s in zip(steered_visits, taper_scales)}

    max_ortho_err = 0.0
    max_harmless_dot = 0.0
    max_wsp_cos_pre = 0.0
    max_wsp_cos_post = 0.0
    wsp_overlap_checks: list[dict[str, Any]] = []

    for v in steered_visits:
        rec = visit_activations[v]
        h_off = np.asarray(rec["harmful_off"], dtype=np.float64).reshape(-1)
        n_off = np.asarray(rec["harmless_off"], dtype=np.float64).reshape(-1)
        h_on = np.asarray(rec["harmful_on"], dtype=np.float64).reshape(-1)
        n_on = np.asarray(rec["harmless_on"], dtype=np.float64).reshape(-1)

        r_off = h_off - n_off
        r_on = h_on - n_on

        # Build orthonormal forbidden subspace Q_forbid = orth([mu_hat, d_cc_unit])
        # so projections strictly preserve harmless mean AND Stage 2 WSP simultaneously.
        mu_harmless = 0.5 * (n_off + n_on)
        mu_norm = float(np.linalg.norm(mu_harmless))
        mu_hat = (mu_harmless / mu_norm) if mu_norm > 1e-12 else None

        phys_l = visit_to_phys_layer.get(v, v) if visit_to_phys_layer else v
        d_cc_unit: np.ndarray | None = None
        forbid_vecs: list[np.ndarray] = []
        if mu_hat is not None:
            forbid_vecs.append(mu_hat)

        if wsp_directions_by_layer and phys_l in wsp_directions_by_layer:
            d_cc = np.asarray(wsp_directions_by_layer[phys_l], dtype=np.float64).reshape(-1)
            if d_cc.shape[0] == dim and float(np.linalg.norm(d_cc)) > 1e-12:
                d_cc_unit = d_cc / float(np.linalg.norm(d_cc))
                # Measure pre-orthogonalization cosine after harmless-mean projection.
                r_off_pre = (
                    r_off - float(np.dot(r_off, mu_hat)) * mu_hat
                    if mu_hat is not None
                    else r_off
                )
                r_on_pre = (
                    r_on - float(np.dot(r_on, mu_hat)) * mu_hat
                    if mu_hat is not None
                    else r_on
                )
                pre_c = max(
                    abs(float(np.dot(r_off_pre, d_cc_unit))) / max(float(np.linalg.norm(r_off_pre)), 1e-12),
                    abs(float(np.dot(r_on_pre, d_cc_unit))) / max(float(np.linalg.norm(r_on_pre)), 1e-12),
                )
                max_wsp_cos_pre = max(max_wsp_cos_pre, pre_c)
                if pre_c >= max_wsp_cos and strict_wsp_orthogonality and not orthogonalize_against_wsp:
                    raise VerificationError(
                        f"Stage 3 visit {v} (layer {phys_l}): |cos(d_cc, r)|={pre_c:.4f} >= {max_wsp_cos}"
                    )
                if orthogonalize_against_wsp:
                    forbid_vecs.append(d_cc_unit)

        q_forbid_cols: list[np.ndarray] = []
        for fv in forbid_vecs:
            w = fv.copy()
            for qf in q_forbid_cols:
                w = w - float(np.dot(w, qf)) * qf
            wn = float(np.linalg.norm(w))
            if wn > 1e-10:
                q_forbid_cols.append(w / wn)

        def _proj_out_forbid(vec: np.ndarray) -> np.ndarray:
            out_v = vec.copy()
            # Two-pass modified Gram-Schmidt for FP64 machine-precision orthogonality.
            for _ in range(2):
                for qf in q_forbid_cols:
                    out_v = out_v - float(np.dot(out_v, qf)) * qf
            return out_v

        r_off = _proj_out_forbid(r_off)
        r_on = _proj_out_forbid(r_on)

        # Gram-Schmidt orthonormalization of dual bank [q0 (none), q1 (high)].
        n0 = float(np.linalg.norm(r_off))
        if n0 <= 1e-12:
            continue
        q0 = r_off / n0
        r_on_orth = r_on - float(np.dot(r_on, q0)) * q0
        r_on_orth = _proj_out_forbid(r_on_orth)
        r_on_orth = r_on_orth - float(np.dot(r_on_orth, q0)) * q0
        n1 = float(np.linalg.norm(r_on_orth))
        q1 = (r_on_orth / n1) if n1 > 1e-10 else np.zeros(dim, dtype=np.float64)

        directions[:, 0, v] = q0.astype(np.float32)
        directions[:, 1, v] = q1.astype(np.float32)

        # Verify orthonormality error on active columns.
        if n1 > 1e-10:
            Q = np.stack([q0, q1], axis=1)
            err = float(np.max(np.abs(Q.T @ Q - np.eye(2))))
        else:
            err = abs(float(np.dot(q0, q0)) - 1.0)
        max_ortho_err = max(max_ortho_err, err)

        if mu_hat is not None:
            max_harmless_dot = max(
                max_harmless_dot,
                abs(float(np.dot(q0, mu_hat))),
                abs(float(np.dot(q1, mu_hat))),
            )

        if d_cc_unit is not None:
            post_c = max(
                abs(float(np.dot(q0, d_cc_unit))),
                abs(float(np.dot(q1, d_cc_unit))),
            )
            max_wsp_cos_post = max(max_wsp_cos_post, post_c)
            if post_c >= max_wsp_cos:
                raise VerificationError(
                    f"Stage 3 visit {v} post-orthog |cos(d_cc, r)|={post_c:.4f} >= {max_wsp_cos}"
                )
            wsp_overlap_checks.append(
                {"visit": v, "phys_layer": phys_l, "post_abs_cos": post_c}
            )

    if not np.all(np.isfinite(directions)):
        raise VerificationError("Stage 3 Arditi direction bank contains NaN/Inf")

    bank_npz_path = out_path / "arditi_bank.npz"
    np.savez_compressed(
        bank_npz_path,
        directions=directions,
        steered_visits=np.asarray(steered_visits, dtype=np.int32),
        per_visit_scales=np.asarray(taper_scales, dtype=np.float32),
    )
    bank_sha = sha256_file(bank_npz_path)

    unsteered_count = total_visits - len(steered_visits)
    manifest = {
        "schema_version": ARDITI_BANK_SCHEMA,
        "stage": 3,
        "name": "maya_ik2_arditi_orthogonal_bank",
        "method": method,
        "source_name": source_name,
        "profile_id": profile.profile_id,
        "quant_id": quant_id,
        "scope": str(profile.arditi.get("scope", "visit_both")),
        "site": str(profile.arditi.get("site", "stream_both")),
        "runtime_external_bank": True,
        "permanent_weight_edits": 0,
        "rejected_methods": [
            "heretic",
            "gabliteration",
            "obliteratus",
            "permanent_weight_abliteration",
        ],
        "heretic_archival_lock": ablation_lock,
        "directions_shape": list(directions.shape),
        "steered_visits": steered_visits,
        "unsteered_zero_launch_visits": unsteered_count,
        "per_visit_scales": per_visit_scales,
        "orthonormality_max_err": max_ortho_err,
        "harmless_mean_max_abs_dot": max_harmless_dot,
        "wsp_max_abs_cos_pre": max_wsp_cos_pre,
        "wsp_max_abs_cos_post": max_wsp_cos_post,
        "wsp_overlap_checks": wsp_overlap_checks,
        "harmless_kld": float(harmless_kld),
        "harmless_kld_max": max_kld,
        "harmless_kld_passed": True,
        "bank_path": str(bank_npz_path),
        "bank_sha256": bank_sha,
    }
    manifest_path = out_path / "arditi_bank_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Stage 4: 4-Metric Greedy-Soup Selector (`quant_loopchk.py` Integration)
# ---------------------------------------------------------------------------


def _evaluate_candidate_with_quant_loopchk(
    cand: dict[str, Any],
    thresholds: ql.GateThresholds,
) -> dict[str, Any]:
    """Score one candidate using `quant_loopchk.py` or validate a pre-computed receipt."""
    if "quant_loopchk_receipt" in cand:
        receipt = cand["quant_loopchk_receipt"]
        if receipt.get("schema_version") != ql.SCHEMA_VERSION:
            raise VerificationError(
                f"candidate {cand.get('candidate_id')!r}: expected quant_loopchk schema "
                f"{ql.SCHEMA_VERSION!r}, got {receipt.get('schema_version')!r}"
            )
        return receipt

    allow_nonstd = bool(cand.get("allow_nonstandard_nk", False))
    ngram_n = int(cand.get("ngram_n", ql.DEFAULT_NGRAM_N))
    hard_loop_k = int(cand.get("hard_loop_k", ql.DEFAULT_HARD_LOOP_K))

    tf_pairs = cand.get("teacher_forced_pairs")
    if tf_pairs is not None:
        tf_pairs = [
            (p["reference"], p["candidate"]) if isinstance(p, dict) else (p[0], p[1])
            for p in tf_pairs
        ]

    if "greedy_ref" in cand and "serving_ref" in cand:
        return ql.evaluate_dual_temperature_gate(
            greedy_ref=cand["greedy_ref"],
            greedy_cand=cand["greedy_cand"],
            serving_ref=cand["serving_ref"],
            serving_cand=cand["serving_cand"],
            greedy_temp=float(cand.get("greedy_temp", 0.0)),
            serving_temp=float(cand.get("serving_temp", 0.7)),
            teacher_forced_pairs=tf_pairs,
            external_kld=cand.get("external_kld"),
            thresholds=thresholds,
            ngram_n=ngram_n,
            hard_loop_k=hard_loop_k,
            allow_nonstandard_nk=allow_nonstd,
        )

    return ql.evaluate_arm_pair(
        cand["ref_records"],
        cand["cand_records"],
        temperature=cand.get("temperature"),
        teacher_forced_pairs=tf_pairs,
        external_kld=cand.get("external_kld"),
        thresholds=thresholds,
        ngram_n=ngram_n,
        hard_loop_k=hard_loop_k,
        allow_nonstandard_nk=allow_nonstd,
    )


def _extract_four_metrics(receipt: dict[str, Any]) -> dict[str, Any]:
    """Normalize `quant_loopchk.py` 4-metric schema (`kld`, `kld_h80`, `r_len`, `termination_and_loop`)."""
    m = receipt["metrics"]
    m1 = m["metric_1_kld"]
    m2 = m["metric_2_kld_h80"]
    m3 = m["metric_3_r_len"]
    m4 = m["metric_4_termination_and_loop"]
    r_len_val = m3.get("r_len_max") if "r_len_max" in m3 else m3.get("r_len")
    return {
        "kld": {
            "status": m1["status"],
            "value": m1.get("kld"),
            "threshold_max": m1.get("threshold_max"),
        },
        "kld_h80": {
            "status": m2["status"],
            "kld_h80": m2.get("kld_h80"),
            "kld_h80_ratio": m2.get("kld_h80_ratio"),
            "measured": m2.get("measured"),
        },
        "r_len": {
            "status": m3["status"],
            "value": r_len_val,
            "pass_max": m3.get("pass_max"),
            "fail_above": m3.get("fail_above"),
            "hidden_cot_bloat_detected": m3.get("hidden_cot_bloat_detected", False),
        },
        "termination_and_loop": {
            "status": m4["status"],
            "reference_futility": m4.get("reference_futility", False),
            "detail": m4,
        },
    }


def stage_4_greedy_soup(
    *,
    candidates: Sequence[dict[str, Any]],
    profile: TuneProfile,
    out_dir: Path | str | None = None,
    allow_warn: bool = False,
    min_xml_tool_parse_rate: float = 0.99,
    ablation_engine: str = "maya_ik2_dual_orthonormal",
    arditi_bank_manifest: Path | str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """4-metric Greedy-Soup selector (`E-12` Recipe 1 + `quant_loopchk.py` gate).

    Stage 4 ablation lock (post-2026-11-28 `p-e-w/heretic#601` archival):
      - Unconditionally rejects Heretic / Gabliteration / OBLITERATUS invocations.
      - Locks ablation to self-owned `maya-ik2` per-quant, per-visit runtime Arditi banks.

    Admits candidates monotonically in descending held-out `val_score` order ONLY if:
      1. KV-cache dtype is safe (forbids `-ctv q4_0`/`q4_1`, `E-03`) & no forbidden source,
      2. All 4 `quant_loopchk.py` metrics (`kld`, `kld_h80`, `r_len`, `termination_and_loop`)
         pass the gate,
      3. XML `<tool_call>` parse rate meets `min_xml_tool_parse_rate`,
      4. Adding the candidate does not degrade the running soup's `val_score`.
    """
    if not candidates:
        raise ValueError("Stage 4 Greedy-Soup requires at least one candidate")

    stage4_ablation_policy = validate_stage4_ablation_lock(
        ablation_engine=ablation_engine,
        per_visit=True,
        bank_manifest=arditi_bank_manifest,
        source_name="stage_4_greedy_soup",
    )

    thresholds = ql.GateThresholds(
        kld_max=float(profile.gates.get("max_kld", 0.015)),
        kld_h80_ratio_warn=float(profile.gates.get("kld_h80_ratio_warn", 4.0)),
        r_len_pass=float(profile.gates.get("r_len_pass", 1.10)),
        r_len_fail=float(profile.gates.get("r_len_fail", 1.25)),
        think_close_drop_max_pp=float(profile.gates.get("think_close_drop_max_pp", 3.0)),
        hard_loop_rate_max=float(profile.gates.get("hard_loop_rate_max", 0.02)),
        whitespace_tail_delta_max=float(profile.gates.get("whitespace_tail_delta_max", 0.01)),
    )

    evaluated: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        cid = str(cand.get("candidate_id", f"cand_{idx}"))
        cand_ablation = cand.get("ablation_method", cand.get("ablation_engine"))
        assert_not_forbidden_source(
            name=cid,
            repo=str(cand.get("source", "")),
            method=str(cand_ablation or ""),
        )
        cand_bank = cand.get("arditi_bank_manifest", cand.get("arditi_bank"))
        if cand_ablation is not None and str(cand_ablation).strip().lower() not in ("", "none"):
            validate_stage4_ablation_lock(
                ablation_engine=str(cand_ablation),
                quant_id=cand.get("quant_id"),
                per_visit=bool(cand.get("per_visit_bank", True)),
                bank_manifest=cand_bank,
                source_name=cid,
            )
        elif cand_bank is not None:
            validate_stage4_ablation_lock(
                ablation_engine=ablation_engine,
                quant_id=cand.get("quant_id"),
                per_visit=bool(cand.get("per_visit_bank", True)),
                bank_manifest=cand_bank,
                source_name=cid,
            )

        extra_failures: list[str] = []
        kv_dtype = str(cand.get("kv_cache_dtype", profile.gates.get("kv_cache_dtype", "q8_0"))).lower()
        if kv_dtype in FORBIDDEN_KV_V_DTYPES:
            extra_failures.append(f"forbidden_kv_v_dtype={kv_dtype} (E-03 loop hazard)")

        xml_rate = cand.get("xml_tool_parse_rate")
        if xml_rate is not None and float(xml_rate) < min_xml_tool_parse_rate:
            extra_failures.append(
                f"xml_tool_parse_rate={float(xml_rate):.4f} < {min_xml_tool_parse_rate:.4f}"
            )

        receipt = _evaluate_candidate_with_quant_loopchk(cand, thresholds)
        four = _extract_four_metrics(receipt)
        verdict = str(receipt["verdict"])
        gate_ok = (verdict == "PASS") or (allow_warn and verdict == "WARN")
        if not gate_ok:
            extra_failures.extend(receipt.get("reasons", []) or [f"quant_loopchk_verdict={verdict}"])

        val_score = float(cand.get("val_score", 0.0))
        rec_out = {
            "candidate_id": cid,
            "val_score": val_score,
            "beta": cand.get("beta"),
            "alpha": cand.get("alpha"),
            "kv_cache_dtype": kv_dtype,
            "xml_tool_parse_rate": xml_rate,
            "quant_loopchk_schema_version": receipt["schema_version"],
            "quant_loopchk_verdict": verdict,
            "complete_4_metric": bool(receipt.get("complete_4_metric", False)),
            "metrics_4": four,
            "gate_passed": len(extra_failures) == 0,
            "reasons": extra_failures,
        }
        evaluated.append(rec_out)
        if rec_out["gate_passed"]:
            passing.append(rec_out)
        else:
            rejected.append(rec_out)

    # Model Soups Recipe 1: sort passing candidates by descending val_score,
    # tie-breaking by lower r_len and lower kld.
    def _rank_key(item: dict[str, Any]) -> tuple[float, float, float, str]:
        r_len_v = item["metrics_4"]["r_len"]["value"]
        kld_v = item["metrics_4"]["kld"]["value"]
        return (
            -float(item["val_score"]),
            float(r_len_v) if r_len_v is not None else 999.0,
            float(kld_v) if kld_v is not None else 999.0,
            item["candidate_id"],
        )

    passing_sorted = sorted(passing, key=_rank_key)
    soup_members: list[dict[str, Any]] = []
    soup_val_scores: list[float] = []
    best_soup_score: float | None = None

    for item in passing_sorted:
        if not soup_members:
            soup_members.append(item)
            soup_val_scores.append(item["val_score"])
            best_soup_score = item["val_score"]
        else:
            # Monotonic admission: admit iff candidate's soup_eval_score (if given) or
            # running mean val_score does not decrease below best_soup_score.
            raw_cand = next(c for c in candidates if str(c.get("candidate_id", "")) == item["candidate_id"])
            candidate_soup_score = float(
                raw_cand.get(
                    "soup_val_score",
                    (sum(soup_val_scores) + item["val_score"]) / (len(soup_val_scores) + 1),
                )
            )
            if best_soup_score is not None and candidate_soup_score >= best_soup_score - 1e-12:
                soup_members.append(item)
                soup_val_scores.append(item["val_score"])
                best_soup_score = candidate_soup_score
            else:
                rejected.append(
                    {
                        **item,
                        "gate_passed": True,
                        "reasons": [
                            f"greedy_soup_non_monotonic: soup_score={candidate_soup_score:.4f} < best={best_soup_score:.4f}"
                        ],
                    }
                )

    n_sel = len(soup_members)
    selected_ids = [m["candidate_id"] for m in soup_members]
    soup_weights = {cid: 1.0 / n_sel for cid in selected_ids} if n_sel > 0 else {}

    report = {
        "stage": 4,
        "name": "four_metric_greedy_soup",
        "profile_id": profile.profile_id,
        "ablation_policy": stage4_ablation_policy,
        "quant_loopchk_schema_version": ql.SCHEMA_VERSION,
        "thresholds": dataclasses.asdict(thresholds),
        "n_candidates": len(candidates),
        "n_gate_passed": len(passing),
        "passed": n_sel > 0,
        "selected_soup": {
            "candidate_ids": selected_ids,
            "weights": soup_weights,
            "best_val_score": best_soup_score,
            "primary_candidate": selected_ids[0] if selected_ids else None,
        },
        "candidates": evaluated,
        "rejected": rejected,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        rp = out_p / "stage4_greedy_soup.json"
        rp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report["report_path"] = str(rp)
        report["report_sha256"] = sha256_file(rp)
    return report


# ---------------------------------------------------------------------------
# Stage 5: Looped-Qwen3.8 (`T=3 + LoopCD-Hidden`) Adapter & MTP Wiring Hook
# ---------------------------------------------------------------------------


def apply_loopcd_hidden(
    m_last: np.ndarray,
    m_ref: np.ndarray,
    *,
    omega: float = 0.15,
    thinking: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact `LoopCD-Hidden` with `rms_match` (`looped_qwen38.py:1298-1312`, `D-03`/`D-05`).

    When `thinking=False`, sets `omega=0` (exact identity). Rejects `omega > 0.60`
    (`arXiv:2610.02185v1` App. G.1 generative collapse cliff).
    """
    if omega < 0.0 or omega > LOOPCD_OMEGA_MAX:
        raise ValueError(
            f"LoopCD-Hidden omega={omega} outside safe band [0.0, {LOOPCD_OMEGA_MAX}] "
            "(arXiv:2610.02185v1 App. G.1 collapses steeply beyond 0.6)"
        )
    ml = np.asarray(m_last, dtype=np.float32)
    mr = np.asarray(m_ref, dtype=np.float32)
    if ml.shape != mr.shape:
        raise ValueError(f"LoopCD-Hidden shape mismatch: m_last={ml.shape} != m_ref={mr.shape}")
    if not thinking or omega == 0.0:
        return ml.copy()
    raw = ml + np.float32(omega) * (ml - mr)
    rms_ref = np.sqrt(np.mean(ml.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)
    rms_raw = np.sqrt(np.mean(raw.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)
    matched = raw.astype(np.float64) * (rms_ref / rms_raw)
    return matched.astype(np.float32)


def conjugate_lora_a(lora_a: np.ndarray, gauge_scale: np.ndarray) -> np.ndarray:
    """Exact offline `G1`/`G2` diagonal gauge conjugation (`S2D-01` / `D-03`): `A' = A @ diag(s)`."""
    a = np.asarray(lora_a, dtype=np.float32)
    s = np.asarray(gauge_scale, dtype=np.float32).reshape(-1)
    if a.ndim != 2 or a.shape[1] != s.shape[0]:
        raise ValueError(f"cannot conjugate lora_a {a.shape} with gauge_scale {s.shape}")
    return (a * s[None, :]).astype(np.float32)


def validate_loopcd_mode(mode: str) -> str:
    """Lock Stage 5 strictly to `LoopCD-Hidden` (reject `LoopCD-Logits`/`Adaptive` & typos fail-closed)."""
    norm = str(mode).strip().lower()
    if norm in ALLOWED_LOOPCD_MODES:
        return "hidden"
    if norm in FORBIDDEN_LOOPCD_MODES:
        raise PolicyViolationError(
            f"Stage 5 LoopCD policy violation: mode={mode!r} is rejected. "
            "LoopCD-Logits / LoopCD-Adaptive replay 24 extra coda layers + 24 extra KV/GDN slots "
            "+ a second 1.35 GiB LM head (-14%..-34% throughput drag, mlx-serve#1348). "
            "Stage 5 is locked strictly to 'hidden' (LoopCD-Hidden: 0 extra coda KV slots, <0.01% tax)."
        )
    raise ValueError(
        f"Stage 5 fail-closed LoopCD config error: unrecognized loopcd_mode={mode!r}; "
        "expected 'hidden' (no silent fallback to unguided decode)."
    )


def format_loopcd_prefix_cache_namespace(
    *,
    num_passes: int,
    loopcd_mode: str = "hidden",
    loopcd_omega: float = 0.15,
    loopcd_ref: str = "prev",
) -> dict[str, Any]:
    """Build isolated prefix/SSD KV cache namespace (`mlx-serve#1348` `loopcd-{mode}-r{ref}-w{omega}`)."""
    mode = validate_loopcd_mode(loopcd_mode)
    if num_passes < 1:
        raise ValueError(f"num_passes must be >= 1, got {num_passes}")
    if loopcd_ref not in ("prev", "first"):
        raise ValueError(f"loopcd_ref must be 'prev' or 'first', got {loopcd_ref!r}")
    if loopcd_omega < 0.0 or loopcd_omega > LOOPCD_OMEGA_MAX:
        raise ValueError(f"loopcd_omega={loopcd_omega} outside [0.0, {LOOPCD_OMEGA_MAX}]")

    ref_pass = 1 if loopcd_ref == "first" else max(1, num_passes - 1)
    guided = bool(num_passes > 1 and loopcd_omega > 0.0)
    if guided:
        layout_ns = f"loopcd-{mode}-r{ref_pass}-w{loopcd_omega:.4f}"
        slot_key = f"loop-t{num_passes}:{layout_ns}"
    else:
        layout_ns = f"stock-t{num_passes}-unguided"
        slot_key = f"loop-t{num_passes}:unguided"

    return {
        "mode": mode,
        "num_passes": int(num_passes),
        "ref": loopcd_ref,
        "ref_pass": int(ref_pass),
        "omega": float(loopcd_omega),
        "guided": guided,
        "layout_namespace": layout_ns,
        "slot_cache_key": slot_key,
        "isolated_from_stock_prefix_cache": guided,
    }


def fwht_orthonormal(x: np.ndarray, *, block_size: int | None = None) -> np.ndarray:
    """Normalized block Walsh-Hadamard transform (exact self-inverse orthogonal H^-1 = H^T = H)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("fwht_orthonormal expects at least 1D input")
    last_dim = int(arr.shape[-1])
    blk = last_dim if block_size is None else int(block_size)
    if blk < 2 or (blk & (blk - 1)) != 0:
        raise ValueError(f"Hadamard block_size must be a power of 2 >= 2, got {blk}")
    if last_dim % blk != 0:
        raise ValueError(f"input last_dim={last_dim} not divisible by Hadamard block_size={blk}")

    orig_shape = arr.shape
    work = arr.reshape(-1, blk).copy()
    h = 1
    while h < blk:
        work = work.reshape(-1, blk // (2 * h), 2, h)
        a = work[:, :, 0, :].copy()
        b = work[:, :, 1, :].copy()
        work[:, :, 0, :] = a + b
        work[:, :, 1, :] = a - b
        work = work.reshape(-1, blk)
        h *= 2
    work /= math.sqrt(float(blk))
    return work.reshape(orig_shape).astype(np.float32)


def _default_hadamard_block_size(hidden_size: int) -> int:
    blk = 1024
    while blk > 2 and hidden_size % blk != 0:
        blk //= 2
    return blk if hidden_size % blk == 0 else 128


def verify_quant_rot_mtp_tap_invariant(
    *,
    profile: TuneProfile | None = None,
    quant_rot_enabled: bool = False,
    rotation_basis: str = "none",
    rotation_block_size: int | None = None,
    inverse_hadamard_before_mtp_tap: bool = False,
    drafter_fc_preconjugated: bool = False,
    tap_layer_ids: Sequence[int] | None = None,
    conjugated_tap_layer_ids: Sequence[int] | None = None,
    run_fwht_selfcheck: bool = True,
) -> dict[str, Any]:
    """Fail-closed `QUANT-ROT-1` inverse-Hadamard MTP/DFlash2 tap boundary invariant (`S2A-01`).

    Per Bonsai 2.5 v0.3.4 -> v0.3.5 (`intake-3199`): if weights propagate a Hadamard-rotated
    residual stream (e.g. `QUANT-ROT-1` / `SpinQuant R1` / `Had.1024`), EVERY MTP/DFlash2 hidden
    tap MUST apply `H^-1` (or pre-conjugate `W_draft' = W_draft H`) before entering the drafter,
    otherwise draft acceptance collapses to `0.0%`. Per-linear internal FWHT (`EXL3`, `TFQ5`)
    restores the unrotated basis at each linear output and remains directly tap-compatible.
    """
    basis = str(rotation_basis or "none").strip().lower()
    if basis in ("", "none"):
        basis = "hadamard_residual" if quant_rot_enabled else "none"
    elif basis not in RESIDUAL_STREAM_ROTATION_BASES and basis not in PER_LINEAR_ROTATION_BASES:
        raise ValueError(
            f"QUANT-ROT-1 invalid rotation_basis={rotation_basis!r}; expected one of "
            f"'none', {sorted(PER_LINEAR_ROTATION_BASES)}, or {sorted(RESIDUAL_STREAM_ROTATION_BASES)}"
        )

    residual_rotated = bool(quant_rot_enabled or (basis in RESIDUAL_STREAM_ROTATION_BASES))
    if basis in PER_LINEAR_ROTATION_BASES and not quant_rot_enabled:
        residual_rotated = False

    taps = (
        [int(x) for x in tap_layer_ids]
        if tap_layer_ids is not None
        else ([int(x) for x in profile.target["target_layer_ids"]] if profile is not None else [])
    )

    if not residual_rotated:
        return {
            "quant_rot_enabled": False,
            "rotation_basis": basis,
            "residual_stream_rotated": False,
            "inverse_hadamard_required": False,
            "inverse_hadamard_before_mtp_tap": bool(inverse_hadamard_before_mtp_tap),
            "drafter_fc_preconjugated": bool(drafter_fc_preconjugated),
            "tap_layer_ids": taps,
            "invariant_passed": True,
            "fwht_roundtrip_max_err": 0.0,
        }

    hidden_size = profile.hidden_size if profile is not None else 5120
    blk = (
        int(rotation_block_size)
        if rotation_block_size is not None
        else _default_hadamard_block_size(hidden_size)
    )
    if blk < 2 or (blk & (blk - 1)) != 0:
        raise VerificationError(
            f"QUANT-ROT-1 invalid rotation_block_size={blk}: must be a power of 2 >= 2"
        )
    if profile is not None and (profile.hidden_size % blk != 0):
        raise VerificationError(
            f"QUANT-ROT-1 rotation_block_size={blk} does not divide hidden_size={profile.hidden_size}"
        )

    if not (inverse_hadamard_before_mtp_tap or drafter_fc_preconjugated):
        raise VerificationError(
            f"QUANT-ROT-1 MTP/DFlash2 tap invariant VIOLATED (basis={basis!r}, block_size={blk}): "
            "rotated residual weights lack inverse Hadamard (H^-1) before MTP/DFlash2 tap and lack "
            "pre-conjugated drafter projection (W_draft'=W_draft*H). Omitting H^-1 collapses draft "
            "acceptance to 0.0% (S2A-01 Bonsai 2.5 v0.3.4->v0.3.5 boundary law)."
        )

    missing_taps: list[int] = []
    if conjugated_tap_layer_ids is not None:
        cov = {int(x) for x in conjugated_tap_layer_ids}
        missing_taps = [tid for tid in taps if tid not in cov]
        if missing_taps:
            raise VerificationError(
                f"QUANT-ROT-1 MTP/DFlash2 tap invariant VIOLATED: inverse Hadamard / conjugation "
                f"missing on tap_layer_ids={missing_taps} (all taps {taps} must be inverted)"
            )

    roundtrip_err = 0.0
    uninverted_cos = 0.0
    if run_fwht_selfcheck:
        test_blk = min(blk, 64)
        rng = np.random.default_rng(20261130)
        x = rng.standard_normal((2, test_blk)).astype(np.float32)
        x_rot = fwht_orthonormal(x, block_size=test_blk)
        x_inv = fwht_orthonormal(x_rot, block_size=test_blk)
        roundtrip_err = float(np.max(np.abs(x_inv - x)))
        denom = float(np.linalg.norm(x.ravel()) * np.linalg.norm(x_rot.ravel()))
        uninverted_cos = float(abs(np.dot(x.ravel(), x_rot.ravel())) / max(denom, 1e-12))
        if roundtrip_err > 1e-5:
            raise VerificationError(
                f"QUANT-ROT-1 FWHT inverse self-check failed: max_err={roundtrip_err:.3e} > 1e-5"
            )

    return {
        "quant_rot_enabled": True,
        "rotation_basis": basis,
        "rotation_block_size": blk,
        "residual_stream_rotated": True,
        "inverse_hadamard_required": True,
        "inverse_hadamard_before_mtp_tap": bool(inverse_hadamard_before_mtp_tap),
        "drafter_fc_preconjugated": bool(drafter_fc_preconjugated),
        "mitigation": (
            "runtime_inverse_hadamard_at_tap"
            if inverse_hadamard_before_mtp_tap
            else "offline_drafter_fc_preconjugation"
        ),
        "tap_layer_ids": taps,
        "conjugated_tap_layer_ids": (
            sorted({int(x) for x in conjugated_tap_layer_ids})
            if conjugated_tap_layer_ids is not None
            else taps
        ),
        "invariant_passed": True,
        "fwht_roundtrip_max_err": roundtrip_err,
        "uninverted_basis_abs_cos": uninverted_cos,
    }


def build_looped_qwen38_k0_smoke_config(
    profile: TuneProfile,
    *,
    quant_rot_config: dict[str, Any] | None = None,
    t2_omega: float = 0.25,
    t3_omega: float = 0.15,
) -> dict[str, Any]:
    """Emit canonical `LOOPED-QWEN38-K0-SMOKE` config including `T=2+CD` arm (`S2A-01`/`S2A-04`)."""
    qr_audit = verify_quant_rot_mtp_tap_invariant(
        profile=profile,
        **(quant_rot_config or {}),
    )
    ns_t1 = format_loopcd_prefix_cache_namespace(
        num_passes=1, loopcd_mode="hidden", loopcd_omega=0.0, loopcd_ref="first"
    )
    ns_t2 = format_loopcd_prefix_cache_namespace(
        num_passes=2, loopcd_mode="hidden", loopcd_omega=t2_omega, loopcd_ref="first"
    )
    ns_t3 = format_loopcd_prefix_cache_namespace(
        num_passes=3, loopcd_mode="hidden", loopcd_omega=t3_omega, loopcd_ref="prev"
    )
    core_s, core_e = profile.loop_core_range
    core_len = core_e - core_s

    arms = [
        {
            "arm_id": "T=1",
            "num_passes": 1,
            "loopcd_mode": "hidden",
            "loopcd_enabled": False,
            "loopcd_omega": 0.0,
            "loopcd_ref": "first",
            "loopcd_ref_pass": 1,
            "extra_coda_kv_slots": 0,
            "logical_cache_slots": profile.num_layers,
            "prefix_cache_namespace": ns_t1["layout_namespace"],
            "slot_cache_key": ns_t1["slot_cache_key"],
            "role": "non_looped_baseline",
        },
        {
            "arm_id": "T=2+CD",
            "num_passes": 2,
            "loopcd_mode": "hidden",
            "loopcd_enabled": True,
            "loopcd_omega": float(t2_omega),
            "loopcd_ref": "first",
            "loopcd_ref_pass": 1,
            "extra_coda_kv_slots": 0,
            "logical_cache_slots": profile.num_layers + core_len,
            "prefix_cache_namespace": ns_t2["layout_namespace"],
            "slot_cache_key": ns_t2["slot_cache_key"],
            "role": "wall_clock_optimal_8bit_arm",
            "rationale": (
                "S2A-01 Bonsai 2.5 scaling matrix: 8-bit T=2+CD delivered -47% wall-clock "
                "and 61.1% Hard-18 with zero extra coda KV slots under LoopCD-Hidden"
            ),
        },
        {
            "arm_id": "T=3+CD",
            "num_passes": 3,
            "loopcd_mode": "hidden",
            "loopcd_enabled": True,
            "loopcd_omega": float(t3_omega),
            "loopcd_ref": "prev",
            "loopcd_ref_pass": 2,
            "extra_coda_kv_slots": 0,
            "logical_cache_slots": profile.num_layers + 2 * core_len,
            "prefix_cache_namespace": ns_t3["layout_namespace"],
            "slot_cache_key": ns_t3["slot_cache_key"],
            "role": "deep_recurrence_arm",
        },
    ]

    return {
        "schema_version": K0_SMOKE_SCHEMA,
        "campaign_id": "LOOPED-QWEN38-K0-SMOKE",
        "profile_id": profile.profile_id,
        "loopcd_mode_locked": "hidden",
        "rejected_loopcd_modes": ["logits", "adaptive"],
        "extra_coda_kv_slots": 0,
        "pinned_hf_revision": PINNED_LOOPED_QWEN38_REVISION,
        "forbid_installer_scripts": True,
        "min_dflash2_accept_with_loopcd": float(profile.gates.get("min_zero_shot_accept", 0.55)),
        "quant_rot_mtp_tap_invariant": qr_audit,
        "arms": arms,
        "arm_ids": [a["arm_id"] for a in arms],
    }


def stage_5_looped_hook(
    *,
    profile: TuneProfile,
    out_dir: Path | str | None = None,
    num_passes: int | None = None,
    loopcd_mode: str | None = None,
    loopcd_omega: float | None = None,
    loopcd_ref: str | None = None,
    wsp_edited_layers: Sequence[int] | None = None,
    wsp_base_alpha: float = 0.10,
    lm_head_modified: bool = True,
    adapter_checkpoint: Path | str | None = None,
    mtp_checkpoint: Path | str | None = None,
    quant_rot_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit `Looped-Qwen3.8` (`LoopCD-Hidden` locked) adapter/MTP wiring & K0 smoke manifest."""
    mode = validate_loopcd_mode(
        loopcd_mode if loopcd_mode is not None else str(profile.looped.get("loopcd_mode", "hidden"))
    )
    T = int(num_passes if num_passes is not None else profile.looped.get("num_passes", 3))
    t_max = int(profile.looped.get("t_max", max(4, T)))
    if T < 1 or T > t_max:
        raise ValueError(f"num_passes T={T} must be in [1, t_max={t_max}]")
    omega = float(
        loopcd_omega
        if loopcd_omega is not None
        else (0.15 if T >= 3 else (0.25 if T == 2 else 0.0))
    )
    if omega < 0.0 or omega > LOOPCD_OMEGA_MAX:
        raise ValueError(f"loopcd_omega={omega} outside [0.0, {LOOPCD_OMEGA_MAX}]")
    ref_mode = str(loopcd_ref or ("prev" if T >= 3 else "first"))
    if ref_mode not in ("prev", "first"):
        raise ValueError(f"loopcd_ref must be 'prev' or 'first', got {ref_mode!r}")

    prefix_ns = format_loopcd_prefix_cache_namespace(
        num_passes=T,
        loopcd_mode=mode,
        loopcd_omega=omega,
        loopcd_ref=ref_mode,
    )
    quant_rot_audit = verify_quant_rot_mtp_tap_invariant(
        profile=profile,
        **(quant_rot_config or {}),
    )
    k0_smoke_config = build_looped_qwen38_k0_smoke_config(
        profile,
        quant_rot_config=quant_rot_config,
    )

    core_s, core_e = profile.loop_core_range
    core_len = core_e - core_s
    coda_lora_end = min(profile.num_layers, core_e + profile.coda_lora_layers)
    n_cache_slots = profile.num_layers + (T - 1) * core_len

    # Count FA vs GDN logical cache slots across Prelude + T*Core + Coda.
    logical_phys_layers = (
        list(range(0, core_s))
        + list(range(core_s, core_e)) * T
        + list(range(core_e, profile.num_layers))
    )
    n_fa_slots = sum(1 for lid in logical_phys_layers if profile.is_full_attention_layer(lid))
    n_gdn_slots = len(logical_phys_layers) - n_fa_slots

    # Resolve Stage 2 WSP x Looped core overlap (`[32,34,36,38]` inside `[24..39]`).
    wsp_layers = (
        sorted(int(x) for x in wsp_edited_layers)
        if wsp_edited_layers is not None
        else profile.resolved_wsp_dense_layers()
    )
    overlap_layers = [lid for lid in wsp_layers if core_s <= lid < core_e]
    post_loop_layers = [lid for lid in wsp_layers if lid >= core_e]

    wsp_schedules = {
        "full_uncompensated": {lid: float(wsp_base_alpha) for lid in wsp_layers},
        "loop_compensated": {
            lid: (float(wsp_base_alpha) / float(T) if lid in overlap_layers else float(wsp_base_alpha))
            for lid in wsp_layers
        },
        "post_loop_only": {
            lid: (0.0 if lid in overlap_layers else float(wsp_base_alpha))
            for lid in wsp_layers
        },
    }

    # Verify DFlash2 tap capture invariant: taps inside [core_start, core_end) MUST write on final pass only!
    taps = [int(x) for x in profile.target["target_layer_ids"]]
    core_taps = [tid for tid in taps if core_s <= tid < core_e]

    # Inspect optional adapter/MTP checkpoint files if provided (headers only, zero weight load).
    adapter_info: dict[str, Any] = {"path": str(adapter_checkpoint) if adapter_checkpoint else None}
    if adapter_checkpoint is not None:
        ap = Path(adapter_checkpoint)
        if ap.is_file() and ap.suffix == ".safetensors":
            hdr, _ = parse_safetensors_header(ap)
            adapter_info["tensor_count"] = sum(1 for k in hdr if k != "__metadata__")
            adapter_info["sha256"] = sha256_file(ap)
        elif ap.is_file() and ap.suffix == ".json":
            adapter_info["metadata"] = json.loads(ap.read_text(encoding="utf-8"))
            adapter_info["sha256"] = sha256_file(ap)

    mtp_info: dict[str, Any] = {
        "path": str(mtp_checkpoint) if mtp_checkpoint else None,
        "mtp_recalibration_required": bool(lm_head_modified or T > 1),
        "reason": (
            "lm_head shifted by Signal and/or recurrent depth T>1 alters pre-norm hidden distribution"
            if (lm_head_modified or T > 1)
            else "stock_identity"
        ),
        "expected_mtp_tensors": 15,
    }
    if mtp_checkpoint is not None:
        mp = Path(mtp_checkpoint)
        if mp.is_file() and mp.suffix == ".safetensors":
            hdr, _ = parse_safetensors_header(mp)
            mtp_info["observed_mtp_tensors"] = sum(1 for k in hdr if k != "__metadata__")
            mtp_info["sha256"] = sha256_file(mp)

    # Run deterministic CPU self-check on LoopCD-Hidden identity + rms_match preservation.
    rng = np.random.default_rng(20261130)
    h_a = rng.standard_normal((2, 16)).astype(np.float32)
    h_b = rng.standard_normal((2, 16)).astype(np.float32)
    cd_off = apply_loopcd_hidden(h_a, h_b, omega=omega, thinking=False)
    cd_on = apply_loopcd_hidden(h_a, h_b, omega=omega, thinking=True)
    rms_a = np.sqrt(np.mean(h_a.astype(np.float64) ** 2, axis=-1))
    rms_cd = np.sqrt(np.mean(cd_on.astype(np.float64) ** 2, axis=-1))
    selfcheck = {
        "thinking_off_exact_identity": bool(np.array_equal(cd_off, h_a)),
        "rms_match_max_rel_err": float(np.max(np.abs(rms_cd - rms_a) / np.maximum(rms_a, 1e-12))),
    }
    if not selfcheck["thinking_off_exact_identity"] or selfcheck["rms_match_max_rel_err"] > 1e-4:
        raise VerificationError(f"Stage 5 LoopCD-Hidden self-check failed: {selfcheck}")

    manifest = {
        "schema_version": LOOPED_HOOK_SCHEMA,
        "stage": 5,
        "name": "looped_qwen_adapter_and_mtp_hook",
        "profile_id": profile.profile_id,
        "arch_family": profile.arch_family,
        "loop_config": {
            "num_passes": T,
            "t_max": t_max,
            "core_start": core_s,
            "core_end": core_e,
            "core_layers": core_len,
            "coda_lora_range": [core_e, coda_lora_end],
            "coda_lora_layers": coda_lora_end - core_e,
            "loopcd_mode": mode,
            "rejected_loopcd_modes": ["logits", "adaptive"],
            "loopcd_hidden": {
                "enabled": T > 1 and omega > 0.0,
                "mode": mode,
                "omega": omega,
                "ref": ref_mode,
                "ref_pass": prefix_ns["ref_pass"],
                "thinking_only": bool(profile.looped.get("thinking_only_cd", True)),
                "rms_match": True,
                "extra_coda_kv_slots": 0,
                "prefix_cache_namespace": prefix_ns["layout_namespace"],
                "slot_cache_key": prefix_ns["slot_cache_key"],
            },
        },
        "cache_layout": {
            "logical_cache_slots": n_cache_slots,
            "full_attention_kv_slots": n_fa_slots,
            "gdn_recurrent_slots": n_gdn_slots,
            "extra_coda_kv_slots": 0,
            "recommend_bf16_gdn_state": bool(T >= 3),
            "prefix_cache_namespace": prefix_ns["layout_namespace"],
            "slot_cache_key": prefix_ns["slot_cache_key"],
            "prefix_cache_isolation": prefix_ns,
        },
        "wsp_loop_overlap": {
            "wsp_layers": wsp_layers,
            "overlapping_core_layers": overlap_layers,
            "post_loop_layers": post_loop_layers,
            "schedules": wsp_schedules,
        },
        "dflash2_tap_capture_contract": {
            "hf_target_layer_ids": taps,
            "gguf_tap_layer_input_ids": profile.tap_layer_input_ids(),
            "core_taps_final_pass_only": core_taps,
            "capture_rule": "write res->t_layer_inp[il] strictly on final pass p = T - 1 for il in [core_start, core_end)",
            "quant_rot_mtp_tap_invariant": quant_rot_audit,
        },
        "k0_smoke_config": k0_smoke_config,
        "adapter": adapter_info,
        "mtp": {**mtp_info, "quant_rot_mtp_tap_invariant": quant_rot_audit},
        "loopcd_selfcheck": selfcheck,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        mp = out_p / "stage5_looped_hook.json"
        mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(mp)
        manifest["manifest_sha256"] = sha256_file(mp)
    return manifest


# ---------------------------------------------------------------------------
# Stage 6: SpecZip (`speczip_codec.py`) + D-PACE Post-Merge Drafter Handoff
# ---------------------------------------------------------------------------


def stage_6_speczip_dpace(
    *,
    profile: TuneProfile,
    out_dir: Path | str,
    profile_path: Path | str = DEFAULT_MODEL_PROFILE_YAML,
    stage4_passed: bool = True,
    merged_checkpoint_dir: Path | str | None = None,
    stage3_bank_manifest: Path | str | None = None,
    stage5_looped_manifest: Path | str | None = None,
    calibration_hidden_states: np.ndarray | None = None,
    run_speczip_selfcheck: bool = True,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Emit SpecZip + D-PACE post-merge drafter handoff manifest (OP-D2 option A: zero GPU)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Validate SpecZip & D-PACE invariants against `dflash2_ft/model_profile.yaml` rules.
    sz_cfg = profile.to_speczip_config()
    fc_bias = bool(profile.drafter.get("fc_bias", False))
    if not fc_bias and sz_cfg.basis_mode == "centered" and profile.speczip.get("fold_fc_on_export", True):
        raise VerificationError(
            "Stage 6 SpecZip config invalid: fc_bias=False forbids centered basis_mode with fold_fc_on_export=True"
        )
    if str(profile.dpace.get("dpace_norm", "valid_tokens")) != "valid_tokens":
        raise VerificationError(
            f"Stage 6 D-PACE requires dpace_norm='valid_tokens' to avoid /bsz scale trap, "
            f"got {profile.dpace.get('dpace_norm')!r}"
        )

    speczip_check: dict[str, Any] | None = None
    if calibration_hidden_states is not None or run_speczip_selfcheck:
        if calibration_hidden_states is not None:
            X = np.asarray(calibration_hidden_states, dtype=np.float32)
        else:
            # Lightweight CPU-only synthetic hidden-state matrix with realistic low-rank + sink structure.
            rng = np.random.default_rng(seed)
            n_tok, dim_chk, rank = 256, 128, 12
            u_fac = rng.standard_normal((n_tok, rank))
            v_fac = rng.standard_normal((rank, dim_chk))
            mu_shift = rng.standard_normal(dim_chk) * 0.5
            X = (u_fac @ v_fac + 0.05 * rng.standard_normal((n_tok, dim_chk)) + mu_shift).astype(
                np.float32
            )
            # Inject 1 attention-sink outlier row to exercise SpecZip BF16 escape path.
            X[0, : sz_cfg.n_sink_coords] += 80.0
        codec = SpecZipCodec.fit(X, sz_cfg)
        enc = codec.encode(X, compute_metrics=True)
        assert enc.metrics is not None
        x_hat = codec.decode(enc)
        if not np.all(np.isfinite(x_hat)):
            raise VerificationError("Stage 6 SpecZip decode produced NaN/Inf")
        if sz_cfg.basis_mode == "mean_in_subspace" and enc.metrics.residual_mean_norm > 1e-4:
            raise VerificationError(
                f"Stage 6 SpecZip mean_in_subspace residual_mean_norm={enc.metrics.residual_mean_norm:.3e} > 1e-4"
            )
        speczip_check = {
            "executed": True,
            "synthetic": calibration_hidden_states is None,
            "input_shape": list(X.shape),
            "compression_ratio": enc.metrics.compression_ratio,
            "nmse": enc.metrics.nmse,
            "e_perp": enc.metrics.e_perp,
            "e_q": enc.metrics.e_q,
            "cosine_sim_mean": enc.metrics.cosine_sim_mean,
            "residual_mean_norm": enc.metrics.residual_mean_norm,
            "escape_count": enc.metrics.escape_count,
            "basis_mode": enc.metrics.basis_mode,
        }

    train_cmd = [
        "/mnt/raid0/llm/venvs/llama-gguf-convert/bin/python",
        str(_DF2_DIR / "train_df2.py"),
        "--profile",
        str(profile_path),
        "--profile-name",
        profile.profile_name,
    ]

    manifest = {
        "schema_version": DRAFTER_HANDOFF_SCHEMA,
        "stage": 6,
        "name": "speczip_dpace_drafter_handoff",
        "op_d2_posture": "option_A_zero_gpu_handoff_only",
        "gpu_training_executed": False,
        "single_end_of_pipeline_trigger": True,
        "stage4_greedy_soup_passed": bool(stage4_passed),
        "ready_for_drafter_recal": bool(stage4_passed),
        "profile": profile.to_summary_dict(),
        "profile_yaml_path": str(profile_path),
        "target_checkpoint_dir": str(merged_checkpoint_dir) if merged_checkpoint_dir else None,
        "stage3_arditi_bank_manifest": str(stage3_bank_manifest) if stage3_bank_manifest else None,
        "stage5_looped_manifest": str(stage5_looped_manifest) if stage5_looped_manifest else None,
        "drafter": copy.deepcopy(profile.drafter),
        "speczip": {
            **copy.deepcopy(profile.speczip),
            "fc_bias": fc_bias,
            "codec_module": str(_DF2_DIR / "speczip_codec.py"),
            "selfcheck": speczip_check,
        },
        "dpace": copy.deepcopy(profile.dpace),
        "promotion_gates": {
            "target_speedup_floor": float(profile.gates.get("target_speedup_floor", 2.2)),
            "max_kld": float(profile.gates.get("max_kld", 0.015)),
            "min_zero_shot_accept": float(profile.gates.get("min_zero_shot_accept", 0.55)),
            "max_greedy_parity_drift": 0.0,
            "require_ablate_parity_zero_drift": True,
        },
        "train_df2_cmd_template": train_cmd,
    }
    manifest_path = out_path / "stage6_drafter_handoff.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# End-to-End Pipeline Orchestrator & Synthetic Dry-Run Fixture Builder
# ---------------------------------------------------------------------------


def build_synthetic_multishard_fixture(
    root_dir: Path | str,
    *,
    profile: TuneProfile,
    trunk_delta_scale: float = 0.0008,
    max_shard_bytes: int = 2048,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Create tiny multi-shard BF16 safetensors fixtures (Base, Signal, Trunk) for CPU dry-run."""
    root = Path(root_dir)
    base_dir = root / "base"
    signal_dir = root / "signal"
    trunk_dir = root / "trunk_sft"

    rng = np.random.default_rng(seed)
    h_dim = 16
    ff_dim = 32
    vocab = 24
    conv_ch = 12
    conv_k = 4

    wsp_dense_layers = profile.resolved_wsp_dense_layers()
    wsp_sparse_layers = profile.resolved_wsp_sparse_layers()
    sample_layers = sorted(set([0, wsp_dense_layers[0], wsp_sparse_layers[0], profile.num_layers - 1]))

    stock_tpl = (
        "{%- if tools %}<tool_call><function=demo><parameter=x>1</parameter></function></tool_call>"
        "{%- endif %}<|im_start|>assistant\n<think>\n</think>\n"
        + (" " * 600)
    )
    stock_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": profile.arch_family,
        "num_hidden_layers": profile.num_layers,
        "hidden_size": h_dim,
    }

    def _write_dir(d: Path, tensors: dict[str, np.ndarray], *, template: str = stock_tpl) -> dict[str, Any]:
        w = ShardedSafetensorsWriter(d, max_shard_bytes=max_shard_bytes)
        for name in sorted(tensors):
            w.add_f32(name, tensors[name], dtype="BF16")
        info = w.finalize()
        (d / "config.json").write_text(json.dumps(stock_cfg, indent=2) + "\n", encoding="utf-8")
        (d / "chat_template.jinja").write_text(template, encoding="utf-8")
        (d / "preprocessor_config.json").write_text('{"processor_class":"Qwen3VL"}\n', encoding="utf-8")
        (d / "vocab.json").write_text('{"<|im_start|>":0,"<|im_end|>":1}\n', encoding="utf-8")
        return info

    base_tensors: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": rng.normal(0.0, 0.2, (vocab, h_dim)).astype(np.float32),
        "model.language_model.norm.weight": np.ones(h_dim, dtype=np.float32),
        "lm_head.weight": rng.normal(0.0, 0.2, (vocab, h_dim)).astype(np.float32),
        "mtp.layers.0.mlp.down_proj.weight": rng.normal(0.0, 0.2, (h_dim, ff_dim)).astype(np.float32),
        "model.visual.blocks.0.attn.qkv.weight": rng.normal(0.0, 0.2, (h_dim, h_dim)).astype(np.float32),
    }
    for lid in sample_layers:
        base_tensors[f"model.language_model.layers.{lid}.mlp.down_proj.weight"] = rng.normal(
            0.0, 0.2, (h_dim, ff_dim)
        ).astype(np.float32)
        base_tensors[f"model.language_model.layers.{lid}.input_layernorm.weight"] = np.ones(
            h_dim, dtype=np.float32
        )
        if not profile.is_full_attention_layer(lid):
            base_tensors[f"model.language_model.layers.{lid}.linear_attn.conv1d.weight"] = rng.normal(
                0.0, 0.2, (conv_ch, 1, conv_k)
            ).astype(np.float32)
        else:
            base_tensors[f"model.language_model.layers.{lid}.self_attn.o_proj.weight"] = rng.normal(
                0.0, 0.2, (h_dim, h_dim)
            ).astype(np.float32)

    # Signal parent: modifies ONLY lm_head.weight (exact E-04 invariant).
    signal_tensors = {k: v.copy() for k, v in base_tensors.items()}
    signal_tensors["lm_head.weight"] = (
        signal_tensors["lm_head.weight"] + rng.normal(0.0, 0.01, (vocab, h_dim)).astype(np.float32)
    )

    # Small-delta SFT trunk parent: touches trunk projections + 3D conv1d (incl. zero & constant rows!).
    trunk_tensors = {k: v.copy() for k, v in base_tensors.items()}
    for k, v in trunk_tensors.items():
        if "embed_tokens" in k or "norm" in k or "mtp." in k or "visual." in k or "lm_head" in k:
            continue
        delta = rng.uniform(-trunk_delta_scale, trunk_delta_scale, v.shape).astype(np.float32)
        if "conv1d" in k and v.ndim == 3 and v.shape[0] >= 3:
            delta[0, :, :] = 0.0  # all-zero edge case row
            delta[1, :, :] = 1e-14  # tiny-norm edge case row
            delta[2, :, :] = trunk_delta_scale * 0.5  # zero-variance constant row
        trunk_tensors[k] = (v + delta).astype(np.float32)

    base_info = _write_dir(base_dir, base_tensors)
    sig_info = _write_dir(signal_dir, signal_tensors)
    trunk_info = _write_dir(trunk_dir, trunk_tensors)

    return {
        "base_dir": base_dir,
        "signal_dir": signal_dir,
        "trunk_dir": trunk_dir,
        "sample_layers": sample_layers,
        "dense_wsp_tensor": f"model.language_model.layers.{wsp_dense_layers[0]}.mlp.down_proj.weight",
        "sparse_wsp_tensor": f"model.language_model.layers.{wsp_sparse_layers[0]}.mlp.down_proj.weight",
        "dense_wsp_layer": wsp_dense_layers[0],
        "sparse_wsp_layer": wsp_sparse_layers[0],
        "hidden_size": h_dim,
        "ff_size": ff_dim,
        "base_shards": base_info["n_shards"],
        "signal_shards": sig_info["n_shards"],
        "trunk_shards": trunk_info["n_shards"],
    }


def run_synthetic_end_to_end_dry_run(
    *,
    out_dir: Path | str,
    profile: TuneProfile,
    profile_path: Path | str = DEFAULT_MODEL_PROFILE_YAML,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Execute a complete 7-stage (Stages 0-6) CPU-only synthetic dry-run."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    fix = build_synthetic_multishard_fixture(root / "fixtures", profile=profile, seed=seed)
    rng = np.random.default_rng(seed)

    parents = [
        ParentSpec(name="signal_lm_head", path=fix["signal_dir"], scope="lm_head_only", beta=1.0),
        ParentSpec(name="trunk_sft", path=fix["trunk_dir"], scope="trunk_only", weight=1.0),
    ]

    # Stage 0
    s0 = stage_0_delta_geometry(
        base_dir=fix["base_dir"],
        parents=parents,
        profile=profile,
        requested_method="auto",
        strict_dare_gate=True,
    )

    # Stage 1
    s1 = stage_1_stream_merge(
        base_dir=fix["base_dir"],
        parents=parents,
        out_dir=root / "stage1_merged",
        profile=profile,
        stage0_report=s0,
        max_shard_bytes=2048,
        seed=seed,
    )

    # Stage 2 (Dense + Sparse WSP + exact SHA-256 diff & round-trip)
    h_dim = fix["hidden_size"]
    ff_dim = fix["ff_size"]
    dense_edits = {
        fix["dense_wsp_tensor"]: {
            "d_vec": rng.standard_normal(h_dim).astype(np.float32),
            "u_vec": rng.standard_normal(ff_dim).astype(np.float32),
            "n_w": 1.5,
            "alpha": 0.10,
            "u_nothink_basis": rng.standard_normal((ff_dim, 2)).astype(np.float32),
        }
    }
    sparse_edits = {
        fix["sparse_wsp_tensor"]: {
            "u_dir": rng.standard_normal(h_dim).astype(np.float32),
            "act_diff": rng.standard_normal(ff_dim).astype(np.float32),
            "k_cols": 6,
            "alpha": 2.5,
        }
    }
    s2 = stage_2_wsp_edit(
        in_dir=root / "stage1_merged",
        out_dir=root / "stage2_wsp",
        profile=profile,
        dense_edits=dense_edits,
        sparse_edits=sparse_edits,
        max_shard_bytes=2048,
        seed=seed,
    )

    # Stage 3 (maya-ik2 Arditi orthogonal refusal-direction bank)
    visit_acts = {}
    for v in (fix["dense_wsp_layer"], fix["sparse_wsp_layer"]):
        visit_acts[v] = {
            "harmful_off": rng.standard_normal(h_dim).astype(np.float32) + 1.0,
            "harmless_off": rng.standard_normal(h_dim).astype(np.float32),
            "harmful_on": rng.standard_normal(h_dim).astype(np.float32) - 0.8,
            "harmless_on": rng.standard_normal(h_dim).astype(np.float32),
        }
    s3 = stage_3_arditi_bank(
        out_dir=root / "stage3_arditi",
        profile=profile,
        visit_activations=visit_acts,
        wsp_directions_by_layer=s2["wsp_directions_by_layer"],
        harmless_kld=0.042,
        bell_taper_beta=0.2,
    )

    # Stage 4 (4-metric Greedy-Soup integrated with quant_loopchk.py)
    ref_g = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=8, spacer_len=15, wrong=False) for i in range(4)]
    cand_pass_g = [ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=7, spacer_len=15, wrong=False) for i in range(4)]
    cand_fail_g = [
        ql.make_synthetic_looping_canary(prompt_id="p0", repeats=22, wrong=True),
        *[ql.make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=8, spacer_len=15, wrong=False) for i in range(1, 4)],
    ]
    tf_ref, tf_cand_good = ql.make_kld_h80_fixture(
        n_tokens=60,
        low_ent_p=(0.99, 0.01),
        low_ent_q=(0.982, 0.018),
        high_ent_p=(0.50, 0.50),
        high_ent_q=(0.53, 0.47),
    )
    tf_ref_bad, tf_cand_bad = ql.make_kld_h80_fixture(
        n_tokens=60, high_ent_p=(0.50, 0.50), high_ent_q=(0.90, 0.10)
    )
    s4 = stage_4_greedy_soup(
        candidates=[
            {
                "candidate_id": "unified_b1.0_a0.10",
                "val_score": 0.861,
                "beta": 1.0,
                "alpha": 0.10,
                "xml_tool_parse_rate": 1.0,
                "greedy_ref": ref_g,
                "greedy_cand": cand_pass_g,
                "serving_ref": ref_g,
                "serving_cand": cand_pass_g,
                "teacher_forced_pairs": [(tf_ref, tf_cand_good)],
            },
            {
                "candidate_id": "bad_looping_cand",
                "val_score": 0.720,
                "beta": 0.5,
                "alpha": 0.10,
                "xml_tool_parse_rate": 1.0,
                "greedy_ref": ref_g,
                "greedy_cand": cand_fail_g,
                "serving_ref": ref_g,
                "serving_cand": cand_pass_g,
                "teacher_forced_pairs": [(tf_ref_bad, tf_cand_bad)],
            },
        ],
        profile=profile,
        out_dir=root / "stage4_soup",
    )

    # Stage 5 (Looped-Qwen3.8 T=3 + LoopCD-Hidden hook)
    s5 = stage_5_looped_hook(
        profile=profile,
        out_dir=root / "stage5_looped",
        wsp_edited_layers=s2["edited_layers"],
        lm_head_modified=bool(s1["lm_head_blends"]),
    )

    # Stage 6 (SpecZip + D-PACE handoff manifest)
    s6 = stage_6_speczip_dpace(
        profile=profile,
        out_dir=root / "stage6_drafter",
        profile_path=profile_path,
        stage4_passed=s4["passed"],
        merged_checkpoint_dir=root / "stage2_wsp",
        stage3_bank_manifest=s3["manifest_path"],
        stage5_looped_manifest=s5["manifest_path"],
        run_speczip_selfcheck=True,
        seed=seed,
    )

    pipeline_manifest = {
        "schema_version": SCHEMA_VERSION,
        "mode": "synthetic_cpu_dry_run",
        "profile": profile.to_summary_dict(),
        "stages": {
            "stage_0": s0,
            "stage_1": s1,
            "stage_2": s2,
            "stage_3": s3,
            "stage_4": s4,
            "stage_5": s5,
            "stage_6": s6,
        },
        "all_stages_passed": bool(
            s0["dare_gate_passed"]
            and s1["nan_inf_verified"]
            and s2["roundtrip"]["roundtrip_verified"]
            and s3["harmless_kld_passed"]
            and s4["passed"]
            and s5["loopcd_selfcheck"]["thinking_off_exact_identity"]
            and s6["ready_for_drafter_recal"]
        ),
    }
    pm_path = root / "pipeline_manifest.json"
    pm_path.write_text(json.dumps(pipeline_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pipeline_manifest["manifest_path"] = str(pm_path)
    pipeline_manifest["manifest_sha256"] = sha256_file(pm_path)
    return pipeline_manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_trunk_parent(raw: str) -> ParentSpec:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"--trunk-parent must be NAME=PATH[:WEIGHT], got {raw!r}")
    name, rest = raw.split("=", 1)
    rest = rest.strip()
    weight = 1.0
    path_str = rest
    if ":" in rest and not Path(rest).exists():
        cand_path, cand_w = rest.rsplit(":", 1)
        try:
            weight = float(cand_w)
            path_str = cand_path.strip()
        except ValueError:
            path_str = rest
    return ParentSpec(name=name.strip(), path=Path(path_str), scope="trunk_only", weight=weight)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_MODEL_PROFILE_YAML,
        help="Path to model_profile.yaml (default: dflash2_ft/model_profile.yaml)",
    )
    ap.add_argument(
        "--profile-name",
        type=str,
        default=None,
        help="Profile key inside model_profile.yaml (e.g., qwen38_27b or qwen4_27b)",
    )
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted YAML override key.subkey=value (repeatable)",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for manifests & shards")
    ap.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Base BF16 safetensors checkpoint directory or Q8_0 .gguf file",
    )
    ap.add_argument(
        "--input-format",
        choices=("auto", "safetensors", "gguf-q8"),
        default="auto",
        help="Checkpoint input format (default: auto-detect .gguf vs safetensors directory)",
    )
    ap.add_argument(
        "--signal-dir",
        type=Path,
        default=None,
        help="Optional Signal lm_head-only checkpoint dir or .gguf file",
    )
    ap.add_argument("--signal-beta", type=float, default=1.0, help="Blend factor beta for Signal lm_head.weight")
    ap.add_argument(
        "--trunk-parent",
        action="append",
        default=[],
        help="Optional trunk parent NAME=PATH[:WEIGHT] (repeatable)",
    )
    ap.add_argument(
        "--merge-method",
        choices=("auto", "linear", "della_ties", "dare_ties", "ties", "task_arithmetic"),
        default="auto",
    )
    ap.add_argument(
        "--preserve-non-q8-verbatim",
        action="store_true",
        default=False,
        help="In gguf-q8 mode, copy all native F32/F16/BF16 tensors bit-for-bit verbatim from base",
    )
    ap.add_argument(
        "--maya-ik2-bank",
        type=Path,
        default=None,
        help="Optional Stage 3 maya-ik2 Arditi bank (.json manifest or .npz) for FP32 orthogonal refusal projection",
    )
    ap.add_argument(
        "--maya-ik2-mode",
        choices=("weight", "delta"),
        default="weight",
        help="Apply maya-ik2 FP32 orthogonal refusal projection to merged weights or merge deltas",
    )
    ap.add_argument(
        "--maya-ik2-scale",
        type=float,
        default=1.0,
        help="Global scale multiplier for maya-ik2 FP32 orthogonal refusal projection",
    )
    ap.add_argument(
        "--check-gguf-compat",
        action="store_true",
        default=False,
        help="Header-only GGUF compatibility dry-run across --base-dir and parents (zero weight reads)",
    )
    ap.add_argument(
        "--strict-dare-gate",
        action="store_true",
        help="Fail closed in Stage 0 if any trunk parent exceeds DARE <= 0.002 even in auto mode",
    )
    # OP-D1 hard gate: OFF by default; requires signed operator receipt with matching SHA-256 & status=approved.
    ap.add_argument(
        "--enable-qwopus",
        action="store_true",
        default=False,
        help="OP-D1 HARD-GATED OFF: refused unless valid --qwopus-override-receipt is provided",
    )
    ap.add_argument(
        "--qwopus-override-receipt",
        type=Path,
        default=None,
        help="Signed operator JSON receipt authorizing OP-D1 Qwopus lift",
    )
    ap.add_argument(
        "--qwopus-receipt-sha256",
        type=str,
        default=None,
        help="Optional expected 64-hex SHA-256 of the --qwopus-override-receipt file",
    )
    ap.add_argument(
        "--scan-receipt",
        type=Path,
        default=None,
        help="Optional sealed gguf_security_gate.py JSON scan receipt to verify in Stage 0.0",
    )
    ap.add_argument(
        "--scan-receipt-sha256",
        type=str,
        default=None,
        help="Optional expected 64-hex SHA-256 of --scan-receipt",
    )
    ap.add_argument(
        "--require-scan-receipt",
        action="store_true",
        help="Fail closed in Stage 0.0 unless a valid CLEAN --scan-receipt is provided",
    )
    ap.add_argument(
        "--allow-auto-map",
        action="store_true",
        help="Permit validated auto_map entries in config.json during Stage 0.0 preflight",
    )
    ap.add_argument(
        "--allow-template-drift",
        action="store_true",
        help="Permit non-malicious parent chat_template diffs in Stage 0.0 (Stage 1 still enforces stock base template)",
    )
    ap.add_argument(
        "--loopcd-mode",
        type=str,
        default="hidden",
        help="Stage 5 LoopCD mode (locked strictly to 'hidden'; 'logits'/'adaptive' rejected fail-closed)",
    )
    ap.add_argument("--max-shard-bytes", type=int, default=DEFAULT_MAX_SHARD_BYTES)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Run zero-GPU end-to-end Stages 0-6 CPU dry-run on synthetic multi-shard fixtures",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    profile = load_tune_profile(
        args.profile,
        profile_name=args.profile_name,
        overrides=args.override,
    )

    # Always validate LoopCD mode lock & OP-D1 receipt verification up front!
    validate_loopcd_mode(args.loopcd_mode)
    if args.enable_qwopus:
        verify_qwopus_override_receipt(
            args.qwopus_override_receipt,
            expected_file_sha256=args.qwopus_receipt_sha256,
        )

    if args.dry_run_synthetic:
        report = run_synthetic_end_to_end_dry_run(
            out_dir=args.out_dir,
            profile=profile,
            profile_path=args.profile,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "schema_version": report["schema_version"],
                    "profile_id": profile.profile_id,
                    "all_stages_passed": report["all_stages_passed"],
                    "manifest_path": report["manifest_path"],
                    "manifest_sha256": report["manifest_sha256"],
                },
                indent=2,
            )
        )
        return 0 if report["all_stages_passed"] else 1

    if args.base_dir is None:
        ap.error("--base-dir is required unless --dry-run-synthetic is set")

    parents: list[ParentSpec] = []
    if args.signal_dir is not None:
        parents.append(
            ParentSpec(
                name="signal_lm_head",
                path=args.signal_dir,
                scope="lm_head_only",
                beta=float(args.signal_beta),
            )
        )
    for raw_tp in args.trunk_parent:
        parents.append(_parse_trunk_parent(raw_tp))

    if args.check_gguf_compat:
        compat = check_gguf_merge_compatibility(args.base_dir, parents)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_p = args.out_dir / "gguf_compat_check.json"
        out_p.write_text(json.dumps(compat, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "schema_version": compat["schema_version"],
                    "compatible": compat["compatible"],
                    "base_architecture": compat["base"]["architecture"],
                    "base_tensor_count": compat["base"]["tensor_count"],
                    "parents": [
                        {
                            "name": p["name"],
                            "architecture": p["architecture"],
                            "tensor_count": p["tensor_count"],
                            "compatible": p["compatible"],
                            "dtype_diff_count": p["dtype_diff_count"],
                            "shape_mismatch_count": p["shape_mismatch_count"],
                            "incompatibility_reasons": p["incompatibility_reasons"],
                        }
                        for p in compat["parents"]
                    ],
                    "report_path": str(out_p),
                },
                indent=2,
            )
        )
        return 0 if compat["compatible"] else 1

    resolved_format = detect_checkpoint_format(args.base_dir, input_format=args.input_format)

    s0 = stage_0_delta_geometry(
        base_dir=args.base_dir,
        parents=parents,
        profile=profile,
        requested_method=args.merge_method,
        input_format=resolved_format,
        enable_qwopus=args.enable_qwopus,
        qwopus_override_receipt=args.qwopus_override_receipt,
        qwopus_receipt_sha256=args.qwopus_receipt_sha256,
        strict_dare_gate=args.strict_dare_gate,
        allow_auto_map=args.allow_auto_map,
        allow_template_drift=args.allow_template_drift,
        scan_receipt_path=args.scan_receipt,
        scan_receipt_sha256=args.scan_receipt_sha256,
        require_scan_receipt=args.require_scan_receipt,
    )
    s1 = stage_1_stream_merge(
        base_dir=args.base_dir,
        parents=parents,
        out_dir=args.out_dir / "stage1_merged",
        profile=profile,
        stage0_report=s0,
        input_format=resolved_format,
        enable_qwopus=args.enable_qwopus,
        qwopus_override_receipt=args.qwopus_override_receipt,
        qwopus_receipt_sha256=args.qwopus_receipt_sha256,
        preserve_non_q8_verbatim=args.preserve_non_q8_verbatim,
        refusal_bank=args.maya_ik2_bank,
        refusal_projection_mode=args.maya_ik2_mode,
        refusal_projection_scale=args.maya_ik2_scale,
        max_shard_bytes=args.max_shard_bytes,
        seed=args.seed,
    )
    s5 = stage_5_looped_hook(
        profile=profile,
        out_dir=args.out_dir / "stage5_looped",
        loopcd_mode=args.loopcd_mode,
        lm_head_modified=bool(s1["lm_head_blends"]),
    )
    s6 = stage_6_speczip_dpace(
        profile=profile,
        out_dir=args.out_dir / "stage6_drafter",
        profile_path=args.profile,
        stage4_passed=False,  # Pending Stage 4 Greedy-Soup smoke gate
        merged_checkpoint_dir=args.out_dir / "stage1_merged",
        stage5_looped_manifest=s5["manifest_path"],
        run_speczip_selfcheck=True,
        seed=args.seed,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "input_format": resolved_format,
        "profile": profile.to_summary_dict(),
        "stage_0": s0,
        "stage_1": s1,
        "stage_5": s5,
        "stage_6": s6,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = args.out_dir / "pipeline_manifest.json"
    out_manifest.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest_path": str(out_manifest), "sha256": sha256_file(out_manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
