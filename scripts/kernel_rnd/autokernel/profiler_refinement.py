#!/usr/bin/env python3
"""AKX-ALL-35 (AKX-AUTO-10): Profiler refinement for CPU/GPU graph evaluation.

Provides deterministic, zero-inference analytical primitives on top of
``ggml-cpu-prof/1`` / graph-eval / microbenchmark records:
1. ``split_prefill_decode_phases(events)``: cleanly isolates ``prefill``
   (``n_tokens > 1``, non-verify), ``decode`` (``n_tokens == 1``, non-verify),
   and ``verify`` (``verify_width >= 2``) events so prefill never contaminates
   decode latency or bandwidth.
2. ``compute_per_node_bytes(op_record)``: exact GGML block-quantized logical
   weight + activation + KV read/write byte accounting across ops (``MUL_MAT``,
   ``MUL_MAT_ID``, ``FLASH_ATTN_EXT``, ``RMS_NORM``, ``ROPE``, ``GET_ROWS``,
   ``SUM_ROWS``, etc.) and quant types (``Q4_K``, ``Q8_0``, ``IQ4_XS``, ``IQ3_S``,
   ``F16``, ``BF16``, ``F32``, etc.), with Era ``E22`` DDR5-5600 and MI210
   HBM2e roofline utilization.
3. ``bracket_mmid_overlap(serial_us, batched_us, logical_bytes)``: computes strict
   ``[bw_lower_gbs, bw_upper_gbs]`` bounds and overlap efficiency for
   ``MUL_MAT_ID`` batch/thread/expert overlap, plus validation against the
   retained ``auto10-m2048-20261104`` dataset (resolving the DS41 ``Q4_K``
   MMID ``206-411 GB/s`` vs ``~394-470 GB/s`` ceiling ambiguity).
4. ``breakdown_by_verify_width(events)``: per-verify-width (``w=1,2,4,8,16``)
   latency, bytes, effective GB/s, and op-share table.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import statistics
from typing import Any

SCHEMA = "epyc.autokernel.profiler_refinement.v1"

#: Era E22 (post-2026-11-29 DDR5-5600 + DF channel interleave ON) and MI210 ceilings (GB/s).
ROOFLINE_CEILINGS_GB_S: dict[str, float] = {
    "e22_24t": 124.8,
    "e22_48t": 248.8,
    "e22_96t": 539.3,
    "e22_96t_interleaved": 485.9,
    "mi210": 1638.0,
}

E22_24T_LOW_GB_S = 117.8

_LANE_ALIASES: dict[str, str] = {
    "24t": "e22_24t",
    "quarter": "e22_24t",
    "quarter-24t": "e22_24t",
    "cpu-quarter-24t": "e22_24t",
    "e22_24t": "e22_24t",
    "e22-24t": "e22_24t",
    "48t": "e22_48t",
    "half": "e22_48t",
    "half-48t": "e22_48t",
    "cpu-half-48t": "e22_48t",
    "e22_48t": "e22_48t",
    "e22-48t": "e22_48t",
    "96t": "e22_96t",
    "full": "e22_96t",
    "full-host": "e22_96t",
    "cpu-full-host": "e22_96t",
    "e22_96t": "e22_96t",
    "e22-96t": "e22_96t",
    "96t-interleaved": "e22_96t_interleaved",
    "e22_96t_interleaved": "e22_96t_interleaved",
    "mi210": "mi210",
    "gpu": "mi210",
    "rocm": "mi210",
    "rocm0": "mi210",
    "hip": "mi210",
    "gfx90a": "mi210",
}

#: (block_size, bytes_per_block) verified against frozen llama.cpp ggml-common.h & ggml.c.
GGML_TYPE_BLOCK_BYTES: dict[str, tuple[int, int]] = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "i8": (1, 1),
    "i16": (1, 2),
    "i32": (1, 4),
    "i64": (1, 8),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
    "q8_0": (32, 34),
    "q8_1": (32, 36),
    "q2_k": (256, 84),
    "q3_k": (256, 110),
    "q4_k": (256, 144),
    "q5_k": (256, 176),
    "q6_k": (256, 210),
    "q8_k": (256, 292),
    "iq1_s": (256, 50),
    "iq1_m": (256, 56),
    "iq2_xxs": (256, 66),
    "iq2_xs": (256, 74),
    "iq2_s": (256, 82),
    "iq3_xxs": (256, 98),
    "iq3_s": (256, 110),
    "iq4_nl": (32, 18),
    "iq4_xs": (256, 136),
    "mxfp4": (32, 17),
    "tq1_0": (256, 54),
    "tq2_0": (256, 66),
}

STANDARD_VERIFY_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16)

DEFAULT_AUTO10_RESULTS_PATH = Path(
    "/workspace/docs/reference/autokernel/auto10-m2048-20261104/results.jsonl"
)

_VIEW_ONLY_OPS = frozenset({"VIEW", "RESHAPE", "TRANSPOSE", "PERMUTE", "NONE"})
_UNARY_MEM_OPS = frozenset({"CPY", "CONT", "SCALE", "UNARY", "SOFT_MAX", "SQR", "SQRT", "SILU"})
_BINARY_MEM_OPS = frozenset({"ADD", "SUB", "MUL", "DIV", "GLU", "CONCAT"})


class ProfilerRefinementError(ValueError):
    """Raised when profiler refinement inputs are structurally invalid."""


def _finite_pos(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val > 0.0 else None


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val >= 0.0 else None


def _pos_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            value = int(value)
        else:
            return None
    return value if value > 0 else None


def normalize_quant_type(type_name: Any) -> str | None:
    if not isinstance(type_name, str) or not type_name.strip():
        return None
    key = type_name.strip().lower()
    if key in GGML_TYPE_BLOCK_BYTES:
        return key
    return None


def resolve_roofline_ceiling(
    *,
    lane: str | None = None,
    ceiling_gb_s: float | None = None,
) -> tuple[str | None, float | None]:
    """Resolve an explicit ceiling or lane name to ``(canonical_lane, gb_s)``."""
    if ceiling_gb_s is not None:
        val = _finite_pos(ceiling_gb_s)
        if val is None:
            raise ProfilerRefinementError(f"ceiling_gb_s must be finite and positive: {ceiling_gb_s!r}")
        canonical = _LANE_ALIASES.get(lane.strip().lower()) if isinstance(lane, str) else lane
        return canonical, val
    if lane is None:
        return None, None
    key = lane.strip().lower() if isinstance(lane, str) else ""
    canonical = _LANE_ALIASES.get(key)
    if canonical is None or canonical not in ROOFLINE_CEILINGS_GB_S:
        raise ProfilerRefinementError(f"unknown roofline lane {lane!r}")
    return canonical, ROOFLINE_CEILINGS_GB_S[canonical]


def tensor_bytes(type_name: Any, ne: Sequence[Any]) -> int | None:
    """Compute exact GGML tensor byte size from ``(type_name, ne)``.

    Uses GGML row-major block quantization where ``ne[0]`` is padded/ceiled per
    block row when ``ne[0]`` is not a multiple of ``blck_size``.
    """
    norm_type = normalize_quant_type(type_name)
    if norm_type is None:
        return None
    block, bytes_per_block = GGML_TYPE_BLOCK_BYTES[norm_type]
    dims: list[int] = []
    for raw_dim in ne:
        if isinstance(raw_dim, bool):
            return None
        try:
            dim = int(raw_dim)
        except (TypeError, ValueError):
            return None
        if dim < 0:
            return None
        dims.append(dim)
    if not dims:
        return 0
    if any(dim == 0 for dim in dims):
        return 0
    ne0 = dims[0]
    row_blocks = (ne0 + block - 1) // block
    row_bytes = row_blocks * bytes_per_block
    n_rows = 1
    for dim in dims[1:]:
        n_rows *= dim
    return row_bytes * n_rows


def _extract_verify_width(event: Mapping[str, Any]) -> int | None:
    for key in ("verify_width", "draft_width", "n_verify", "w", "d"):
        val = _pos_int(event.get(key))
        if val is not None:
            return val
    return None


def _extract_n_tokens(event: Mapping[str, Any]) -> int | None:
    for key in ("n_tokens", "tokens", "n_eval", "n_token", "batch_tokens"):
        val = _pos_int(event.get(key))
        if val is not None:
            return val
    dst_ne = event.get("dst_ne")
    op = str(event.get("op", "")).upper()
    if isinstance(dst_ne, Sequence) and not isinstance(dst_ne, (str, bytes)):
        if op == "MUL_MAT_ID" and len(dst_ne) >= 3:
            return _pos_int(dst_ne[2])
        if len(dst_ne) >= 2:
            return _pos_int(dst_ne[1])
    return None


def _event_wall_us(event: Mapping[str, Any]) -> float:
    wall = _finite_nonneg(event.get("wall_us"))
    if wall is not None:
        evals = _finite_pos(event.get("evals"))
        if evals is not None and event.get("wall_is_accumulated", False):
            return wall / evals
        return wall
    wall_ms = _finite_nonneg(event.get("wall_ms"))
    if wall_ms is not None:
        return wall_ms * 1000.0
    wall_ns = _finite_nonneg(event.get("wall_ns"))
    if wall_ns is not None:
        return wall_ns / 1000.0
    return 0.0


def _event_compute_us(event: Mapping[str, Any]) -> float:
    comp = _finite_nonneg(event.get("compute_us"))
    if comp is not None:
        evals = _finite_pos(event.get("evals"))
        if evals is not None and event.get("wall_is_accumulated", False):
            return comp / evals
        return comp
    return 0.0


def _event_bytes(event: Mapping[str, Any]) -> int | None:
    explicit = event.get("bytes")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit >= 0:
        return int(explicit)
    explicit_tot = event.get("total_bytes")
    if (
        isinstance(explicit_tot, (int, float))
        and not isinstance(explicit_tot, bool)
        and explicit_tot >= 0
    ):
        return int(explicit_tot)
    if event.get("op"):
        try:
            res = compute_per_node_bytes(event)
            return int(res["total_bytes"])
        except ProfilerRefinementError:
            return None
    return None


def classify_eval_phase(event: Mapping[str, Any]) -> str:
    """Classify one graph-eval event into ``verify``, ``prefill``, ``decode``, or ``unclassified``.

    Rules (explicitly preventing prefill/decode pooling):
    - ``verify``: ``verify_width >= 2``, or ``phase == 'verify'``, or
      ``is_verify=True`` with ``n_tokens >= 2``.
    - ``prefill``: non-verify with ``n_tokens > 1`` (or explicit ``phase == 'prefill'``
      when ``n_tokens`` is not ``1``).
    - ``decode``: non-verify with ``n_tokens == 1`` (or explicit ``phase == 'decode'``
      when ``n_tokens`` is ``None`` or ``1``).
    - ``unclassified``: missing or ambiguous token count.
    """
    if not isinstance(event, Mapping):
        raise ProfilerRefinementError("event must be a mapping")
    explicit_phase = event.get("phase")
    explicit_norm = explicit_phase.strip().lower() if isinstance(explicit_phase, str) else None
    is_verify_flag = bool(event.get("is_verify", False)) or explicit_norm == "verify"
    verify_width = _extract_verify_width(event)
    n_tokens = _extract_n_tokens(event)

    if verify_width is not None and verify_width >= 2:
        return "verify"
    if is_verify_flag:
        if (verify_width is not None and verify_width >= 2) or (
            n_tokens is not None and n_tokens >= 2
        ):
            return "verify"
        if n_tokens is None and verify_width is None and explicit_norm == "verify":
            return "verify"

    if n_tokens is not None:
        if n_tokens == 1:
            if explicit_norm == "prefill":
                return "unclassified"
            return "decode"
        if n_tokens > 1:
            if explicit_norm == "decode":
                return "unclassified"
            return "prefill"

    if explicit_norm in ("prefill", "decode"):
        return explicit_norm
    return "unclassified"


def _summarize_phase_events(
    rows: Sequence[Mapping[str, Any]],
    *,
    total_classified_wall_us: float,
) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {
            "count": 0,
            "total_wall_us": 0.0,
            "mean_wall_us": 0.0,
            "median_wall_us": 0.0,
            "total_compute_us": 0.0,
            "total_bytes": 0,
            "effective_gb_s": None,
            "wall_share": 0.0,
        }
    walls = [_event_wall_us(r) for r in rows]
    computes = [_event_compute_us(r) for r in rows]
    byte_vals = [b for r in rows if (b := _event_bytes(r)) is not None]
    total_wall = sum(walls)
    total_bytes = sum(byte_vals)
    eff_gb_s = (
        (total_bytes / (total_wall * 1000.0))
        if total_wall > 0.0 and len(byte_vals) == count and total_bytes > 0
        else None
    )
    return {
        "count": count,
        "total_wall_us": round(total_wall, 6),
        "mean_wall_us": round(total_wall / count, 6),
        "median_wall_us": round(float(statistics.median(walls)), 6),
        "total_compute_us": round(sum(computes), 6),
        "total_bytes": int(total_bytes),
        "effective_gb_s": round(eff_gb_s, 6) if eff_gb_s is not None else None,
        "wall_share": (
            round(total_wall / total_classified_wall_us, 6)
            if total_classified_wall_us > 0.0
            else 0.0
        ),
    }


def split_prefill_decode_phases(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Separate graph-eval events into ``prefill``, ``decode``, and ``verify`` phases.

    Never pools prefill and decode timings or bandwidth denominators together.
    """
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ProfilerRefinementError("events must be a sequence of mappings")

    buckets: dict[str, list[dict[str, Any]]] = {
        "prefill": [],
        "decode": [],
        "verify": [],
        "unclassified": [],
    }
    for item in events:
        phase = classify_eval_phase(item)
        enriched = dict(item)
        enriched["resolved_phase"] = phase
        buckets[phase].append(enriched)

    classified_wall = sum(
        _event_wall_us(ev)
        for key in ("prefill", "decode", "verify")
        for ev in buckets[key]
    )
    summary = {
        key: _summarize_phase_events(buckets[key], total_classified_wall_us=classified_wall)
        for key in ("prefill", "decode", "verify", "unclassified")
    }

    return {
        "schema": SCHEMA,
        "phase_conflated": False,
        "total_events": len(events),
        "prefill": buckets["prefill"],
        "decode": buckets["decode"],
        "verify": buckets["verify"],
        "unclassified": buckets["unclassified"],
        "summary": summary,
    }


def _infer_mul_mat_src1_ne(
    src0_ne: Sequence[int],
    dst_ne: Sequence[int],
    op_record: Mapping[str, Any],
) -> list[int]:
    if op_record.get("src1_ne") is not None:
        return [int(x) for x in op_record["src1_ne"]]
    k_dim = int(src0_ne[0])
    if len(dst_ne) >= 2:
        return [k_dim, *[int(x) for x in dst_ne[1:]]]
    n_tok = _extract_n_tokens(op_record) or 1
    return [k_dim, n_tok]


def compute_per_node_bytes(
    op_record: Mapping[str, Any],
    *,
    lane: str | None = None,
    ceiling_gb_s: float | None = None,
) -> dict[str, Any]:
    """Compute exact logical weight, activation, and KV read/write bytes for a GGML op.

    Also computes achieved GB/s (when positive ``wall_us`` is supplied) and
    roofline utilization against Era ``E22`` DDR5-5600 and MI210 HBM2e ceilings.
    """
    if not isinstance(op_record, Mapping):
        raise ProfilerRefinementError("op_record must be a mapping")
    raw_op = op_record.get("op")
    if not isinstance(raw_op, str) or not raw_op.strip():
        raise ProfilerRefinementError("op_record.op must be a non-empty string")
    op = raw_op.strip().upper()

    src0_type = op_record.get("src0_type")
    src0_ne = op_record.get("src0_ne")
    dst_type = op_record.get("dst_type", "f32")
    dst_ne = op_record.get("dst_ne")
    src1_type = op_record.get("src1_type", "f32")
    src1_ne = op_record.get("src1_ne")

    weight_bytes = 0
    activation_bytes = 0
    kv_bytes = 0
    write_bytes = 0
    ids_bytes = 0
    unique_weight_bytes: int | None = None
    selected_expert_slots: int | None = None
    unique_active_experts: int | None = None

    if op in _VIEW_ONLY_OPS or bool(op_record.get("is_view", False)):
        pass
    elif op == "MUL_MAT":
        if src0_type is None or src0_ne is None or dst_ne is None:
            raise ProfilerRefinementError("MUL_MAT requires src0_type, src0_ne, and dst_ne")
        w_bytes = tensor_bytes(src0_type, src0_ne)
        if w_bytes is None:
            raise ProfilerRefinementError(f"unsupported MUL_MAT src0 type/shape: {src0_type!r}")
        inferred_src1_ne = _infer_mul_mat_src1_ne(src0_ne, dst_ne, op_record)
        a_bytes = tensor_bytes(src1_type, inferred_src1_ne)
        o_bytes = tensor_bytes(dst_type, dst_ne)
        if a_bytes is None or o_bytes is None:
            raise ProfilerRefinementError("invalid MUL_MAT activation or output shape/type")
        weight_bytes = w_bytes
        activation_bytes = a_bytes
        write_bytes = o_bytes

    elif op == "MUL_MAT_ID":
        if src0_type is None or src0_ne is None or dst_ne is None:
            raise ProfilerRefinementError("MUL_MAT_ID requires src0_type, src0_ne, and dst_ne")
        if len(src0_ne) < 2 or len(dst_ne) < 2:
            raise ProfilerRefinementError("MUL_MAT_ID requires >=2D src0_ne and dst_ne")
        per_expert_bytes = tensor_bytes(src0_type, src0_ne[:2])
        o_bytes = tensor_bytes(dst_type, dst_ne)
        if per_expert_bytes is None or o_bytes is None:
            raise ProfilerRefinementError(f"unsupported MUL_MAT_ID type/shape: {src0_type!r}")

        n_expert_used = _pos_int(op_record.get("n_expert_used")) or int(dst_ne[1])
        n_tokens = _pos_int(op_record.get("n_tokens")) or (int(dst_ne[2]) if len(dst_ne) >= 3 else 1)
        selected_expert_slots = n_expert_used * n_tokens
        weight_bytes = per_expert_bytes * selected_expert_slots

        total_experts = int(src0_ne[2]) if len(src0_ne) >= 3 else selected_expert_slots
        explicit_unique = _pos_int(op_record.get("unique_active_experts"))
        if explicit_unique is not None:
            unique_active_experts = min(explicit_unique, total_experts)
        else:
            unique_active_experts = min(selected_expert_slots, total_experts)
        unique_weight_bytes = per_expert_bytes * unique_active_experts

        if src1_ne is not None:
            a_bytes = tensor_bytes(src1_type, src1_ne)
        else:
            rows_per_tok = _pos_int(op_record.get("rows_per_tok")) or 1
            a_bytes = tensor_bytes(src1_type, [int(src0_ne[0]), rows_per_tok, n_tokens])
        if a_bytes is None:
            raise ProfilerRefinementError("invalid MUL_MAT_ID activation type/shape")
        activation_bytes = a_bytes
        ids_bytes = 4 * selected_expert_slots
        write_bytes = o_bytes

    elif op in ("FLASH_ATTN_EXT", "FLASH_ATTN"):
        # Supports explicit q_ne/k_ne/v_ne/mask_ne or compact head/n_kv metadata.
        q_ne = op_record.get("q_ne") or src0_ne
        q_type = op_record.get("q_type") or src0_type or "f32"
        k_ne = op_record.get("k_ne") or src1_ne
        k_type = op_record.get("k_type") or src1_type or "f16"
        v_ne = op_record.get("v_ne")
        v_type = op_record.get("v_type") or k_type
        mask_ne = op_record.get("mask_ne")
        mask_type = op_record.get("mask_type", "f16")

        if k_ne is None and all(
            op_record.get(k) is not None for k in ("head_dim", "n_kv", "n_heads_kv")
        ):
            d_k = int(op_record["head_dim"])
            n_kv = int(op_record["n_kv"])
            h_kv = int(op_record["n_heads_kv"])
            batch = int(op_record.get("batch", 1))
            k_ne = [d_k, n_kv, h_kv, batch]
            if v_ne is None:
                d_v = int(op_record.get("v_head_dim", d_k))
                v_ne = [d_v, n_kv, h_kv, batch]
        if v_ne is None and k_ne is not None:
            v_ne = list(k_ne)
        if q_ne is None and all(
            op_record.get(k) is not None for k in ("head_dim", "n_heads_q")
        ):
            q_ne = [
                int(op_record["head_dim"]),
                int(op_record.get("n_tokens", 1)),
                int(op_record["n_heads_q"]),
                int(op_record.get("batch", 1)),
            ]
        if q_ne is None or k_ne is None or v_ne is None or dst_ne is None:
            raise ProfilerRefinementError(
                "FLASH_ATTN_EXT requires q/k/v/dst shapes (or head_dim, n_kv, n_heads_kv, n_heads_q)"
            )
        q_bytes = tensor_bytes(q_type, q_ne)
        k_bytes = tensor_bytes(k_type, k_ne)
        v_bytes = tensor_bytes(v_type, v_ne)
        o_bytes = tensor_bytes(dst_type, dst_ne)
        m_bytes = tensor_bytes(mask_type, mask_ne) if mask_ne is not None else 0
        if None in (q_bytes, k_bytes, v_bytes, o_bytes, m_bytes):
            raise ProfilerRefinementError("invalid FLASH_ATTN_EXT tensor types/shapes")
        activation_bytes = int(q_bytes) + int(m_bytes)
        kv_bytes = int(k_bytes) + int(v_bytes)
        write_bytes = int(o_bytes)

    elif op == "GET_ROWS":
        if src0_type is None or src0_ne is None or dst_ne is None:
            raise ProfilerRefinementError("GET_ROWS requires src0_type, src0_ne, and dst_ne")
        row_dim = int(src0_ne[0])
        n_selected = 1
        for dim in dst_ne[1:]:
            n_selected *= int(dim)
        gathered_bytes = tensor_bytes(src0_type, [row_dim, n_selected])
        o_bytes = tensor_bytes(dst_type, dst_ne)
        if gathered_bytes is None or o_bytes is None:
            raise ProfilerRefinementError("invalid GET_ROWS type/shape")
        idx_type = op_record.get("src1_type", "i32")
        idx_ne = src1_ne if src1_ne is not None else [n_selected]
        idx_bytes = tensor_bytes(idx_type, idx_ne) or (4 * n_selected)
        weight_bytes = gathered_bytes
        activation_bytes = idx_bytes
        write_bytes = o_bytes

    elif op == "SET_ROWS":
        if src0_type is None or src0_ne is None:
            raise ProfilerRefinementError("SET_ROWS requires src0_type and src0_ne")
        in_bytes = tensor_bytes(src0_type, src0_ne)
        if in_bytes is None:
            raise ProfilerRefinementError("invalid SET_ROWS src0 type/shape")
        n_rows = 1
        for dim in src0_ne[1:]:
            n_rows *= int(dim)
        idx_bytes = tensor_bytes("i32", src1_ne) if src1_ne is not None else (4 * n_rows)
        activation_bytes = in_bytes + int(idx_bytes or 0)
        kv_bytes = in_bytes  # KV cache destination write

    elif op == "ROPE":
        if src0_type is None or src0_ne is None or dst_ne is None:
            raise ProfilerRefinementError("ROPE requires src0_type, src0_ne, and dst_ne")
        in_bytes = tensor_bytes(src0_type, src0_ne)
        o_bytes = tensor_bytes(dst_type, dst_ne)
        if in_bytes is None or o_bytes is None:
            raise ProfilerRefinementError("invalid ROPE type/shape")
        n_pos = int(src0_ne[2]) if len(src0_ne) >= 3 else 1
        pos_bytes = tensor_bytes("i32", src1_ne) if src1_ne is not None else (4 * n_pos)
        freq_bytes = (
            tensor_bytes(op_record.get("freq_type", "f32"), op_record["freq_ne"])
            if op_record.get("freq_ne") is not None
            else 0
        )
        activation_bytes = in_bytes + int(pos_bytes or 0) + int(freq_bytes or 0)
        write_bytes = o_bytes

    elif op in ("RMS_NORM", "NORM", "SUM_ROWS") or op in _UNARY_MEM_OPS:
        if src0_type is None or src0_ne is None:
            raise ProfilerRefinementError(f"{op} requires src0_type and src0_ne")
        in_bytes = tensor_bytes(src0_type, src0_ne)
        out_shape = dst_ne if dst_ne is not None else src0_ne
        o_bytes = tensor_bytes(dst_type if dst_ne is not None else src0_type, out_shape)
        if in_bytes is None or o_bytes is None:
            raise ProfilerRefinementError(f"invalid {op} type/shape")
        activation_bytes = in_bytes
        write_bytes = o_bytes

    elif op in _BINARY_MEM_OPS:
        if src0_type is None or src0_ne is None or dst_ne is None:
            raise ProfilerRefinementError(f"{op} requires src0_type, src0_ne, and dst_ne")
        in0_bytes = tensor_bytes(src0_type, src0_ne)
        in1_shape = src1_ne if src1_ne is not None else src0_ne
        in1_bytes = tensor_bytes(src1_type if src1_ne is not None else src0_type, in1_shape)
        o_bytes = tensor_bytes(dst_type, dst_ne)
        if in0_bytes is None or in1_bytes is None or o_bytes is None:
            raise ProfilerRefinementError(f"invalid {op} type/shape")
        activation_bytes = in0_bytes + in1_bytes
        write_bytes = o_bytes

    else:
        if src0_type is None or src0_ne is None:
            raise ProfilerRefinementError(f"op {op} requires src0_type and src0_ne")
        in0_bytes = tensor_bytes(src0_type, src0_ne)
        if in0_bytes is None:
            raise ProfilerRefinementError(f"unsupported op/type {op}/{src0_type!r}")
        in1_bytes = tensor_bytes(src1_type, src1_ne) if src1_ne is not None else 0
        o_bytes = tensor_bytes(dst_type, dst_ne) if dst_ne is not None else 0
        if in1_bytes is None or o_bytes is None:
            raise ProfilerRefinementError(f"invalid tensor types/shapes for {op}")
        activation_bytes = in0_bytes + int(in1_bytes)
        write_bytes = int(o_bytes)

    read_bytes = weight_bytes + activation_bytes + ids_bytes + (kv_bytes if op != "SET_ROWS" else 0)
    if op == "SET_ROWS":
        read_bytes = activation_bytes
        write_bytes = kv_bytes
    total_bytes = read_bytes + write_bytes

    unique_total_bytes: int | None = None
    if unique_weight_bytes is not None:
        unique_total_bytes = unique_weight_bytes + activation_bytes + ids_bytes + write_bytes

    wall_raw = _finite_pos(op_record.get("wall_us"))
    evals = _finite_pos(op_record.get("evals"))
    wall_per_eval_us: float | None = None
    if wall_raw is not None:
        wall_per_eval_us = wall_raw / evals if evals is not None and evals > 1 else wall_raw

    effective_gb_s: float | None = None
    unique_effective_gb_s: float | None = None
    if wall_per_eval_us is not None and wall_per_eval_us > 0.0:
        effective_gb_s = total_bytes / (wall_per_eval_us * 1000.0)
        if unique_total_bytes is not None:
            unique_effective_gb_s = unique_total_bytes / (wall_per_eval_us * 1000.0)

    utilizations: dict[str, dict[str, float]] = {}
    if effective_gb_s is not None:
        for ceil_name, ceil_val in ROOFLINE_CEILINGS_GB_S.items():
            frac = effective_gb_s / ceil_val
            utilizations[ceil_name] = {
                "ceiling_gb_s": ceil_val,
                "utilization": round(frac, 6),
                "utilization_pct": round(frac * 100.0, 2),
            }

    selected_lane, selected_ceiling = resolve_roofline_ceiling(
        lane=lane, ceiling_gb_s=ceiling_gb_s
    )
    selected_utilization = None
    if effective_gb_s is not None and selected_ceiling is not None:
        selected_utilization = round(effective_gb_s / selected_ceiling, 6)

    return {
        "op": op,
        "name": op_record.get("name"),
        "src0_type": str(src0_type).lower() if src0_type is not None else None,
        "weight_bytes": int(weight_bytes),
        "activation_bytes": int(activation_bytes),
        "ids_bytes": int(ids_bytes),
        "kv_bytes": int(kv_bytes),
        "read_bytes": int(read_bytes),
        "write_bytes": int(write_bytes),
        "total_bytes": int(total_bytes),
        "unique_active_weight_bytes": (
            int(unique_weight_bytes) if unique_weight_bytes is not None else None
        ),
        "unique_total_bytes": int(unique_total_bytes) if unique_total_bytes is not None else None,
        "selected_expert_slots": selected_expert_slots,
        "unique_active_experts": unique_active_experts,
        "wall_us_per_eval": round(wall_per_eval_us, 6) if wall_per_eval_us is not None else None,
        "effective_gb_s": round(effective_gb_s, 6) if effective_gb_s is not None else None,
        "unique_effective_gb_s": (
            round(unique_effective_gb_s, 6) if unique_effective_gb_s is not None else None
        ),
        "selected_lane": selected_lane,
        "selected_ceiling_gb_s": selected_ceiling,
        "selected_utilization": selected_utilization,
        "roofline_utilization": utilizations,
    }


def bracket_mmid_overlap(
    serial_us: float,
    batched_us: float,
    logical_bytes: int | float,
    *,
    unique_bytes: int | float | None = None,
    k: int | None = None,
    lane: str | None = None,
    ceiling_gb_s: float | None = None,
) -> dict[str, Any]:
    """Compute strict lower/upper bandwidth bounds and overlap efficiency for ``MUL_MAT_ID``.

    Parameters
    ----------
    serial_us:
        Elapsed microseconds when ``k`` expert-matmul calls execute serially.
    batched_us:
        Elapsed microseconds when executed as one batched ``MUL_MAT_ID`` call.
    logical_bytes:
        Total logical operand bytes (selected expert weights + activations + ids + outputs).
    unique_bytes:
        Optional physical cache-reuse lower bound bytes (deduplicated unique active
        experts + activations + ids + outputs). When omitted, ``[bw_lower_gbs,
        bw_upper_gbs]`` strictly brackets ``[min(bw_serial, bw_batched),
        max(bw_serial, bw_batched)]``. When provided, ``bw_lower_gbs`` incorporates
        ``unique_bytes / batched_us`` (true physical DRAM floor), while
        ``schedule_bracket_gbs`` still reports the serial-vs-batched logical interval.
    """
    s_us = _finite_pos(serial_us)
    b_us = _finite_pos(batched_us)
    l_bytes = _finite_pos(logical_bytes)
    if s_us is None or b_us is None or l_bytes is None:
        raise ProfilerRefinementError(
            "serial_us, batched_us, and logical_bytes must all be finite positive numbers"
        )

    bw_serial_gbs = l_bytes / (s_us * 1000.0)
    bw_batched_gbs = l_bytes / (b_us * 1000.0)
    sched_lower = min(bw_serial_gbs, bw_batched_gbs)
    sched_upper = max(bw_serial_gbs, bw_batched_gbs)

    speedup = s_us / b_us
    raw_overlap_savings = 1.0 - (b_us / s_us)
    overlap_efficiency = max(0.0, min(1.0, raw_overlap_savings))

    bw_unique_batched_gbs: float | None = None
    bw_unique_serial_gbs: float | None = None
    weight_reuse_factor: float | None = None
    cache_reuse_fraction: float | None = None

    if unique_bytes is not None:
        u_bytes = _finite_pos(unique_bytes)
        if u_bytes is None or u_bytes > l_bytes:
            raise ProfilerRefinementError(
                "unique_bytes must be finite positive and <= logical_bytes"
            )
        bw_unique_batched_gbs = u_bytes / (b_us * 1000.0)
        bw_unique_serial_gbs = u_bytes / (s_us * 1000.0)
        weight_reuse_factor = l_bytes / u_bytes
        cache_reuse_fraction = (l_bytes - u_bytes) / l_bytes
        bw_lower_gbs = min(bw_unique_batched_gbs, sched_lower)
        bw_upper_gbs = sched_upper
    else:
        bw_lower_gbs = sched_lower
        bw_upper_gbs = sched_upper

    selected_lane, selected_ceiling = resolve_roofline_ceiling(
        lane=lane, ceiling_gb_s=ceiling_gb_s
    )
    ceiling_analysis = None
    if selected_ceiling is not None:
        logical_exceeds = bw_upper_gbs > selected_ceiling
        physical_floor = bw_unique_batched_gbs if bw_unique_batched_gbs is not None else bw_lower_gbs
        physical_within = physical_floor <= selected_ceiling
        ceiling_analysis = {
            "lane": selected_lane,
            "ceiling_gb_s": selected_ceiling,
            "logical_upper_exceeds_ceiling": logical_exceeds,
            "physical_floor_within_ceiling": physical_within,
            "cache_reuse_explains_excess": bool(logical_exceeds and physical_within),
        }

    return {
        "schema": SCHEMA,
        "serial_us": round(s_us, 6),
        "batched_us": round(b_us, 6),
        "logical_bytes": int(round(l_bytes)),
        "unique_bytes": int(round(float(unique_bytes))) if unique_bytes is not None else None,
        "k": _pos_int(k),
        "bw_serial_gbs": round(bw_serial_gbs, 6),
        "bw_batched_gbs": round(bw_batched_gbs, 6),
        "bw_lower_gbs": round(bw_lower_gbs, 6),
        "bw_upper_gbs": round(bw_upper_gbs, 6),
        "schedule_bracket_gbs": [round(sched_lower, 6), round(sched_upper, 6)],
        "bw_unique_dram_floor_gbs": (
            round(bw_unique_batched_gbs, 6) if bw_unique_batched_gbs is not None else None
        ),
        "bw_unique_serial_gbs": (
            round(bw_unique_serial_gbs, 6) if bw_unique_serial_gbs is not None else None
        ),
        "speedup": round(speedup, 6),
        "raw_overlap_savings": round(raw_overlap_savings, 6),
        "overlap_efficiency": round(overlap_efficiency, 6),
        "weight_reuse_factor": (
            round(weight_reuse_factor, 6) if weight_reuse_factor is not None else None
        ),
        "cache_reuse_fraction": (
            round(cache_reuse_fraction, 6) if cache_reuse_fraction is not None else None
        ),
        "ceiling_analysis": ceiling_analysis,
    }


def analyze_auto10_mmid_dataset(
    dataset_path: Path | str = DEFAULT_AUTO10_RESULTS_PATH,
) -> dict[str, Any]:
    """Validate overlap bracketing against the retained ``auto10-m2048-20261104`` JSONL."""
    path = Path(dataset_path)
    if not path.is_file():
        return {"status": "absent", "path": str(path), "reason": "dataset file not found"}

    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))

    by_mode_threads: dict[str, list[dict[str, Any]]] = {}
    all_brackets: list[dict[str, Any]] = []
    for row in rows:
        serial_us = float(row["serial_ns"]) / 1000.0
        batched_us = float(row["batch_ns"]) / 1000.0
        logical_bytes = int(row["logical_operand_bytes"])
        unique_bytes = (
            int(row["unique_active_weight_bytes"])
            + int(row["activation_bytes"])
            + int(row["ids_bytes"])
            + int(row["output_bytes"])
        )
        n_threads = int(row["n_threads"])
        lane = "e22_48t" if n_threads == 48 else ("e22_96t" if n_threads == 96 else None)
        bracket = bracket_mmid_overlap(
            serial_us,
            batched_us,
            logical_bytes,
            unique_bytes=unique_bytes,
            k=int(row["k"]),
            lane=lane,
        )
        entry = {
            "n_threads": n_threads,
            "mode": row["mode"],
            "k": int(row["k"]),
            "unique_active_experts": int(row["unique_active_experts"]),
            "selected_expert_rows": int(row["selected_expert_rows"]),
            **bracket,
        }
        all_brackets.append(entry)
        key = f"{n_threads}t_{row['mode']}"
        by_mode_threads.setdefault(key, []).append(entry)

    group_summary: dict[str, Any] = {}
    for key, entries in sorted(by_mode_threads.items()):
        entries_sorted = sorted(entries, key=lambda e: e["k"])
        group_summary[key] = {
            "count": len(entries_sorted),
            "k1_bw_batched_gbs": entries_sorted[0]["bw_batched_gbs"],
            "k1_bw_serial_gbs": entries_sorted[0]["bw_serial_gbs"],
            "kmax_bw_batched_gbs": entries_sorted[-1]["bw_batched_gbs"],
            "kmax_bw_serial_gbs": entries_sorted[-1]["bw_serial_gbs"],
            "bw_lower_min_gbs": min(e["bw_lower_gbs"] for e in entries_sorted),
            "bw_upper_max_gbs": max(e["bw_upper_gbs"] for e in entries_sorted),
            "dram_floor_max_gbs": max(
                e["bw_unique_dram_floor_gbs"]
                for e in entries_sorted
                if e["bw_unique_dram_floor_gbs"] is not None
            ),
            "max_overlap_efficiency": max(e["overlap_efficiency"] for e in entries_sorted),
            "max_speedup": max(e["speedup"] for e in entries_sorted),
        }

    # Verify strict bracket invariants and distinguish L3-resident small working sets
    # from DRAM-bound regimes across all 54 records.
    all_bounds_ordered = all(e["bw_lower_gbs"] <= e["bw_upper_gbs"] for e in all_brackets)
    t96_within_e22_96t = all(
        e["ceiling_analysis"]["physical_floor_within_ceiling"]
        for e in all_brackets
        if e["n_threads"] == 96 and e["ceiling_analysis"] is not None
    )
    t48_shared_within_e22_48t = all(
        e["ceiling_analysis"]["physical_floor_within_ceiling"]
        for e in all_brackets
        if e["n_threads"] == 48
        and e["mode"] == "shared"
        and e["ceiling_analysis"] is not None
    )
    t48_l3_resident_records = [
        {
            "mode": e["mode"],
            "k": e["k"],
            "unique_bytes": e["unique_bytes"],
            "bw_unique_dram_floor_gbs": e["bw_unique_dram_floor_gbs"],
        }
        for e in all_brackets
        if e["n_threads"] == 48
        and e["ceiling_analysis"] is not None
        and not e["ceiling_analysis"]["physical_floor_within_ceiling"]
    ]

    return {
        "status": "observed",
        "path": str(path),
        "record_count": len(all_brackets),
        "all_bounds_ordered": all_bounds_ordered,
        "all_96t_physical_floors_within_e22_96t_ceiling": t96_within_e22_96t,
        "all_48t_shared_physical_floors_within_e22_48t_ceiling": t48_shared_within_e22_48t,
        "t48_l3_resident_above_dram_ceiling_count": len(t48_l3_resident_records),
        "t48_l3_resident_note": (
            "Synthetic M2048 unique weight footprint (4.7-42.5 MB) fits in multi-CCD EPYC L3 "
            "after warmup, so 48T disjoint/rand repeated-graph timings reach 250-383 GB/s "
            "above the 248.8 GB/s 48T DRAM ceiling while staying below the 539.3 GB/s host ceiling."
        ),
        "group_summary": group_summary,
        "ambiguity_resolution": {
            "question": "DS41 Q4_K MMID 206-411 GB/s vs ~394-470 GB/s ceiling",
            "k1_48t_disjoint_batched_gbs": group_summary.get("48t_disjoint", {}).get(
                "k1_bw_batched_gbs"
            ),
            "k7_96t_disjoint_batched_gbs": next(
                (
                    e["bw_batched_gbs"]
                    for e in all_brackets
                    if e["n_threads"] == 96 and e["mode"] == "disjoint" and e["k"] == 7
                ),
                None,
            ),
            "k9_96t_disjoint_batched_gbs": group_summary.get("96t_disjoint", {}).get(
                "kmax_bw_batched_gbs"
            ),
            "k9_48t_shared_logical_gbs": group_summary.get("48t_shared", {}).get(
                "kmax_bw_batched_gbs"
            ),
            "k9_48t_shared_dram_floor_gbs": next(
                (
                    e["bw_unique_dram_floor_gbs"]
                    for e in all_brackets
                    if e["n_threads"] == 48 and e["mode"] == "shared" and e["k"] == 9
                ),
                None,
            ),
            "conclusion": (
                "The 206 GB/s floor comes from k=1 unbatched/small-working-set dispatch "
                "(48T disjoint k=1 = 205.86 GB/s), while 411-440 GB/s comes from batched "
                "multi-token disjoint execution (96T disjoint k=7..9 = 410.57-440.18 GB/s, "
                "76-82% of E22 96T 539.3 GB/s ceiling). Shared-expert batches push logical "
                "bytes up to 611.06 GB/s (48T k=9), but physical unique_active_weight_bytes "
                "DRAM floor stays at 70.71 GB/s via L2/L3 expert reuse."
            ),
        },
    }


def breakdown_by_verify_width(
    events: Sequence[Mapping[str, Any]],
    *,
    standard_widths: Sequence[int] = STANDARD_VERIFY_WIDTHS,
    lane: str | None = None,
    ceiling_gb_s: float | None = None,
) -> dict[str, Any]:
    """Produce per-verify-width (``w=1,2,4,8,16``) latency, bytes, GB/s, and op shares."""
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ProfilerRefinementError("events must be a sequence of mappings")

    selected_lane, selected_ceiling = resolve_roofline_ceiling(
        lane=lane, ceiling_gb_s=ceiling_gb_s
    )

    grouped: dict[int, list[Mapping[str, Any]]] = {}
    skipped = 0
    for event in events:
        if not isinstance(event, Mapping):
            raise ProfilerRefinementError("each event must be a mapping")
        width = _extract_verify_width(event)
        if width is None:
            width = _extract_n_tokens(event)
        if width is None:
            skipped += 1
            continue
        grouped.setdefault(width, []).append(event)

    widths_report: dict[int, dict[str, Any]] = {}
    for width in sorted(grouped):
        rows = grouped[width]
        walls = [_event_wall_us(r) for r in rows]
        computes = [_event_compute_us(r) for r in rows]
        total_wall = sum(walls)
        total_compute = sum(computes)

        op_buckets: dict[str, dict[str, Any]] = {}
        total_bytes = 0
        bytes_complete = True

        for row, row_wall, row_comp in zip(rows, walls, computes):
            op_name = str(row.get("op") or row.get("name") or "UNKNOWN").upper()
            row_bytes = _event_bytes(row)
            if row_bytes is None:
                bytes_complete = False
                row_bytes_val = 0
            else:
                row_bytes_val = row_bytes
                total_bytes += row_bytes_val

            bucket = op_buckets.setdefault(
                op_name,
                {
                    "op": op_name,
                    "count": 0,
                    "wall_us": 0.0,
                    "compute_us": 0.0,
                    "bytes": 0,
                    "bytes_complete": True,
                },
            )
            bucket["count"] += 1
            bucket["wall_us"] += row_wall
            bucket["compute_us"] += row_comp
            if row_bytes is None:
                bucket["bytes_complete"] = False
            else:
                bucket["bytes"] += row_bytes_val

        op_shares: list[dict[str, Any]] = []
        for bucket in sorted(
            op_buckets.values(), key=lambda item: (-item["wall_us"], item["op"])
        ):
            op_wall = bucket["wall_us"]
            op_gb_s = (
                (bucket["bytes"] / (op_wall * 1000.0))
                if op_wall > 0.0 and bucket["bytes_complete"] and bucket["bytes"] > 0
                else None
            )
            op_shares.append(
                {
                    "op": bucket["op"],
                    "count": bucket["count"],
                    "wall_us": round(op_wall, 6),
                    "wall_share": round(op_wall / total_wall, 6) if total_wall > 0.0 else 0.0,
                    "compute_us": round(bucket["compute_us"], 6),
                    "bytes": int(bucket["bytes"]) if bucket["bytes_complete"] else None,
                    "effective_gb_s": round(op_gb_s, 6) if op_gb_s is not None else None,
                }
            )

        mean_wall = total_wall / len(rows)
        eff_gb_s = (
            (total_bytes / (total_wall * 1000.0))
            if total_wall > 0.0 and bytes_complete and total_bytes > 0
            else None
        )
        util = (
            round(eff_gb_s / selected_ceiling, 6)
            if eff_gb_s is not None and selected_ceiling is not None
            else None
        )

        # If step_id is present, normalize wall_per_token by unique steps; else per-event.
        step_ids = {r.get("step_id") for r in rows if r.get("step_id") is not None}
        step_count = len(step_ids) if step_ids else len(rows)
        wall_per_token_us = total_wall / (step_count * width)

        widths_report[width] = {
            "verify_width": width,
            "event_count": len(rows),
            "step_count": step_count,
            "total_wall_us": round(total_wall, 6),
            "mean_wall_us": round(mean_wall, 6),
            "median_wall_us": round(float(statistics.median(walls)), 6),
            "wall_per_token_us": round(wall_per_token_us, 6),
            "total_compute_us": round(total_compute, 6),
            "total_bytes": int(total_bytes) if bytes_complete else None,
            "effective_gb_s": round(eff_gb_s, 6) if eff_gb_s is not None else None,
            "selected_lane": selected_lane,
            "selected_ceiling_gb_s": selected_ceiling,
            "roofline_utilization": util,
            "op_shares": op_shares,
        }

    scaling_vs_w1: dict[int, dict[str, Any]] = {}
    if 1 in widths_report and widths_report[1]["total_wall_us"] > 0.0:
        w1 = widths_report[1]
        w1_step_wall = w1["total_wall_us"] / w1["step_count"]
        w1_bw = w1["effective_gb_s"]
        for width, row in widths_report.items():
            if width == 1:
                continue
            step_wall = row["total_wall_us"] / row["step_count"]
            lat_ratio = step_wall / w1_step_wall
            bw_gain = (
                (row["effective_gb_s"] / w1_bw)
                if row["effective_gb_s"] is not None and w1_bw is not None and w1_bw > 0.0
                else None
            )
            scaling_vs_w1[width] = {
                "latency_ratio_vs_w1": round(lat_ratio, 6),
                "bandwidth_gain_vs_w1": round(bw_gain, 6) if bw_gain is not None else None,
                "sublinear_scaling": lat_ratio < float(width),
            }

    observed_widths = sorted(widths_report)
    missing_standard = [w for w in standard_widths if w not in widths_report]

    return {
        "schema": SCHEMA,
        "observed_widths": observed_widths,
        "missing_standard_widths": missing_standard,
        "skipped_events": skipped,
        "by_width": widths_report,
        "scaling_vs_w1": scaling_vs_w1,
    }


__all__ = [
    "DEFAULT_AUTO10_RESULTS_PATH",
    "E22_24T_LOW_GB_S",
    "GGML_TYPE_BLOCK_BYTES",
    "ProfilerRefinementError",
    "ROOFLINE_CEILINGS_GB_S",
    "SCHEMA",
    "STANDARD_VERIFY_WIDTHS",
    "analyze_auto10_mmid_dataset",
    "bracket_mmid_overlap",
    "breakdown_by_verify_width",
    "classify_eval_phase",
    "compute_per_node_bytes",
    "normalize_quant_type",
    "resolve_roofline_ceiling",
    "split_prefill_decode_phases",
    "tensor_bytes",
]
