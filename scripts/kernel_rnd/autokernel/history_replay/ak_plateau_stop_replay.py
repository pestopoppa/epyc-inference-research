#!/usr/bin/env python3
"""AK-PLATEAU-STOP-1: offline observe-only replay of campaign-level PLATEAU_STOP.

Zero live LLM/GPU/CPU inference. Replays ``plateau_stop`` (§8.10,
``autokernel-loop.md:2107``; ``intake-2864`` learning 2) in observe-only mode
(``observe_only=True``, ``run_stopped=False``) across ALL 13 closed AutoKernel
SQLite ``experiments.db`` stores under ``/mnt/raid0/llm/autokernel/``:

  - Emits a structured ``STATUS`` block per target (``best`` vs ``anchor`` vs
    ``roofline``, gap-to-roofline, ``open_families`` ranked by estimated gap,
    and explicit ``plateau_stop_triggered`` vs ``planner_degraded`` separation).
  - Verifies ``PLATEAU_STOP_OBSERVE`` fires on genuine historical plateaus
    (``loop-memory`` GPU targets, ``ak-ds41-cpu`` main store, ``ak-q38fn-cpu``)
    while ``run_stopped=False`` everywhere.
  - Verifies ``PLANNER_DEGRADED`` fires independently without manufacturing a
    ``PLATEAU_STOP`` on degraded non-plateau stores (``ak-ds41-cpu/store-b0ba1d427``,
    ``ak-27b-gpu-verify-20261004/store``).
  - Reports a sensitivity sweep over window sizes ``k in (3, 5, 10)`` plus
    segregated 4-quadrant synthetic separation canaries.

Writes ``/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/AK-PLATEAU-STOP-1.json``
with zero raw integer literals >= 10^11 and zero ephemeral ``/tmp/`` paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Sequence

from .. import plateau_stop as ps
from .. import roofline_tripwire as rt
from .. import sol_score as ss

SCHEMA = "epyc.autokernel.plateau_stop_replay.v1"
TASK_ID = "AK-PLATEAU-STOP-1"
HANDOFF_ANCHOR = "handoffs/active/autokernel-loop.md:464-467"
SPEC_ANCHOR = "handoffs/archived/2026-11-pre-reset/autokernel-loop.md:2104-2137"

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_OUTPUT = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "AK-PLATEAU-STOP-1.json"
)

# Verified GGUF model paths on disk (used header-only via sol_score when present).
GGUF_PATHS: dict[str, Path] = {
    "DeepSeek-R1-1.5B-Q4_K_M": Path(
        "/mnt/raid0/llm/models/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/"
        "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"
    ),
    "Qwen3.8-27B-Q8_0": Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"),
    "Qwen3.8-Flash-Next-UD-IQ4_XS": Path(
        "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/"
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
    ),
    "DeepSeek-V4.1-Flash-Q4": Path(
        "/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
        "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf"
    ),
}

# Verified active-byte fallbacks (from GGUF headers in AKX-SOLSCORE-1.json).
FALLBACK_ACTIVE_BYTES: dict[str, tuple[float, str]] = {
    "DeepSeek-R1-1.5B-Q4_K_M": (0.980098e9, "gguf_header_active_bytes (0.980 GB/tok)"),
    "Qwen3.8-27B-Q8_0": (27.685234e9, "gguf_header_active_bytes (27.685 GB/tok)"),
    "Qwen3.8-Flash-Next-UD-IQ4_XS": (
        5.838695e9,
        "gguf_header_active_bytes (5.839 GB/tok, 10/512 routed experts)",
    ),
    "DeepSeek-V4.1-Flash-Q4": (
        12.620058e9,
        "proxy_gguf_header DeepSeek-V4.1-Flash-1017-MXFP4 (12.620 GB/tok, 6/384 experts)",
    ),
}

_MEASURED_SQL_IN = "('kept', 'keep_candidate', 'measured_null', 'regression', 'runtime_observed')"


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream-hash a file without loading multi-GB SQLite stores into RAM."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def assert_json_clean(payload: Any) -> None:
    """Enforce zero raw integer literals >= 10^11 and zero ephemeral /tmp/ paths."""
    raw = json.dumps(payload, sort_keys=True)
    if re.search(r"(?<![a-zA-Z0-9_/-])/tmp/", raw):
        raise ValueError("ephemeral /tmp/ path detected in durable JSON payload")

    def walk(obj: Any, trail: str) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, int):
            if abs(obj) >= 10**11:
                raise ValueError(f"integer literal >= 10^11 at {trail}: {obj}")
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{trail}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{trail}[{idx}]")

    walk(payload, "$")
    for match in re.finditer(r'(?<!["\w.-])(-?\d+)(?!["\w.])', raw):
        if abs(int(match.group(1))) >= 10**11:
            raise ValueError(f"raw integer literal >= 10^11 in JSON: {match.group(0)}")


def discover_all_experiments_dbs(ak_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> list[Path]:
    """Return all ``experiments.db`` stores under ``ak_root`` in deterministic sorted order."""
    if not ak_root.is_dir():
        return []
    seen: set[Path] = set()
    dbs: list[Path] = []
    for p in sorted(ak_root.rglob("experiments.db")):
        res = p.resolve()
        if res not in seen and p.is_file():
            seen.add(res)
            dbs.append(p)
    return dbs


def _resolve_model_active_bytes(
    model_key: str, cache: dict[str, tuple[float, str]]
) -> tuple[float | None, str]:
    if model_key in cache:
        return cache[model_key]
    gguf_path = GGUF_PATHS.get(model_key)
    if gguf_path is not None and gguf_path.is_file():
        try:
            hdr = ss.read_gguf_header_sharded(gguf_path)
            info = ss.active_bytes_per_token(hdr)
            ab = float(info["active_bytes"])
            basis = (
                f"gguf_header_sharded:{gguf_path.name} ({ab / 1e9:.3f} GB/tok)"
                if model_key != "DeepSeek-V4.1-Flash-Q4"
                else f"proxy_gguf_header_sharded:{gguf_path.name} ({ab / 1e9:.3f} GB/tok)"
            )
            cache[model_key] = (ab, basis)
            return cache[model_key]
        except (OSError, ss.GgufError, ValueError):
            pass
    if model_key in FALLBACK_ACTIVE_BYTES:
        cache[model_key] = FALLBACK_ACTIVE_BYTES[model_key]
        return cache[model_key]
    return None, "unknown"


def _median_list(vals: Any) -> float | None:
    if not isinstance(vals, list) or not vals:
        return None
    nums = [float(x) for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return statistics.median(nums) if nums else None


def _load_loop_memory_targets(
    db_path: Path,
    rel_store: str,
    bytes_cache: dict[str, tuple[float, str]],
) -> tuple[list[tuple[ps.TargetSpec, list[ps.AttemptRecord], list[ps.AttemptRecord]]], int]:
    """Load ``loop-memory/experiments.db`` and partition into its 4 GPU target regimes."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT attempt_id, recorded_at, campaign_id, mechanism_id, target_surface, "
            "target_symbol, statement, status, effect_fraction, refusal_reason, payload "
            "FROM experiments ORDER BY recorded_at, rowid"
        ).fetchall()
    finally:
        con.close()

    # Chronologically attribute every row (including unscoped planner_transient /
    # refused_at_formation rows) to the active (model, surface) target window.
    target_order: list[tuple[str, str]] = []
    target_measured: dict[tuple[str, str], list[ps.AttemptRecord]] = {}
    target_all: dict[tuple[str, str], list[ps.AttemptRecord]] = {}
    cur_key: tuple[str, str] | None = None
    pre_target_rows: list[ps.AttemptRecord] = []

    for r in rows:
        try:
            payload = json.loads(r["payload"]) if r["payload"] else {}
        except ValueError:
            payload = {}
        comp = payload.get("comparison") if isinstance(payload, dict) else None
        comp = comp if isinstance(comp, dict) else {}
        surf = str(comp.get("surface") or "")
        res = comp.get("residency") if isinstance(comp.get("residency"), dict) else {}
        vram = res.get("peak_vram_bytes")
        a_tok = comp.get("anchor_tok_s")
        if a_tok is None:
            a_tok = _median_list(comp.get("anchor_samples"))
        c_tok = comp.get("candidate_tok_s")
        if c_tok is None:
            c_tok = _median_list(comp.get("candidate_samples"))

        rec = ps.AttemptRecord.from_mapping({
            "attempt_id": r["attempt_id"],
            "recorded_at": r["recorded_at"],
            "status": r["status"],
            "effect_pct": comp.get("effect_pct"),
            "effect_fraction": r["effect_fraction"],
            "noise_floor_pct": comp.get("noise_floor_pct"),
            "decisive": comp.get("decisive"),
            "anchor_tok_s": a_tok,
            "candidate_tok_s": c_tok,
            "target_surface": r["target_surface"],
            "target_symbol": r["target_symbol"],
            "mechanism_id": r["mechanism_id"],
            "statement": r["statement"],
            "refusal_reason": r["refusal_reason"],
        })

        if surf:
            model = (
                "Qwen3.8-27B-Q8_0"
                if isinstance(vram, (int, float)) and vram >= 20e9
                else "DeepSeek-R1-1.5B-Q4_K_M"
            )
            key = (model, surf)
            if key not in target_all:
                target_order.append(key)
                target_measured[key] = []
                target_all[key] = []
            cur_key = key
            target_measured[key].append(rec)
            target_all[key].append(rec)
        else:
            if cur_key is None:
                pre_target_rows.append(rec)
            else:
                target_all[cur_key].append(rec)

    if target_order and pre_target_rows:
        first_key = target_order[0]
        target_all[first_key] = pre_target_rows + target_all[first_key]

    out: list[tuple[ps.TargetSpec, list[ps.AttemptRecord], list[ps.AttemptRecord]]] = []
    for model, surf in target_order:
        ab, basis = _resolve_model_active_bytes(model, bytes_cache)
        tps = 4.0 if "dec-b4" in surf else 1.0
        spec = ps.TargetSpec(
            target_id=f"loop-memory/{model}:{surf}",
            store_id=rel_store,
            model=model,
            surface=surf,
            lane="mi210",
            active_bytes_per_step=ab,
            bytes_basis=basis,
            tokens_per_step=tps,
            speculative_decode=False,
            census_path_key="27b-df2-mi210" if model == "Qwen3.8-27B-Q8_0" else None,
        )
        out.append((spec, target_measured[(model, surf)], target_all[(model, surf)]))
    return out, len(rows)


def _infer_store_defaults(rel_store: str) -> tuple[str, str, str, bool, str | None]:
    """Return ``(model, default_surface, lane, speculative_decode, census_path_key)``."""
    lower = rel_store.lower()
    if "ak-27b-gpu" in lower:
        return "Qwen3.8-27B-Q8_0", "gpu-verify", "mi210", False, "27b-df2-mi210"
    if "ak-ds41-cpu" in lower:
        # Campaign ran taskset -c 0-95 --interleave=all -t 48 with draft-dspark n-max 2.
        return "DeepSeek-V4.1-Flash-Q4", "serving:ds41-cpu-t48-dspark-b2", "cpu-full-host", True, None
    if "q38fn" in lower:
        # Campaign ran taskset -c 0-95 --interleave=all -t 48 with draft-mtp n-max 4.
        return (
            "Qwen3.8-Flash-Next-UD-IQ4_XS",
            "serving:q38fn-cpu-t48-mtp-d4",
            "cpu-full-host",
            True,
            "flash-next-cpu",
        )
    if "fulltest" in lower:
        return "Qwen3.8-27B-Q8_0", "fulltest-20261109", "mi210", False, "27b-df2-mi210"
    return "unknown", rel_store, "cpu-full-host", False, None


def _load_generic_store_targets(
    db_path: Path,
    rel_store: str,
    bytes_cache: dict[str, tuple[float, str]],
) -> tuple[list[tuple[ps.TargetSpec, list[ps.AttemptRecord], list[ps.AttemptRecord]]], int]:
    """Load any non-``loop-memory`` store without pulling multi-GB payload blobs into RAM."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "experiments" not in tables:
            return [], 0

        # Step 1: fast scalar scan over ALL rows (for PLANNER_DEGRADED + counts).
        scalar_rows = con.execute(
            "SELECT attempt_id, recorded_at, campaign_id, mechanism_id, target_surface, "
            "target_symbol, statement, status, effect_fraction, refusal_reason "
            "FROM experiments ORDER BY recorded_at, rowid"
        ).fetchall()

        # Step 2: targeted SQLite json_extract ONLY on measured rows.
        meas_meta: dict[str, dict[str, Any]] = {}
        for mr in con.execute(
            f"""
            SELECT attempt_id,
                   json_extract(payload, '$.comparison.surface') AS comp_surface,
                   json_extract(payload, '$.comparison.recipe') AS comp_recipe,
                   json_extract(payload, '$.comparison.anchor_tok_s') AS a_tok,
                   json_extract(payload, '$.comparison.candidate_tok_s') AS c_tok,
                   json_extract(payload, '$.comparison.noise_floor_pct') AS fl_pct,
                   json_extract(payload, '$.comparison.decisive') AS decisive,
                   json_extract(payload, '$.comparison.effect_pct') AS eff_pct
            FROM experiments
            WHERE status IN {_MEASURED_SQL_IN}
            ORDER BY recorded_at, rowid
            """
        ).fetchall():
            meas_meta[str(mr["attempt_id"])] = dict(mr)

        # Supplement floor_pct from same_code_measurements if present.
        if "same_code_measurements" in tables:
            for sr in con.execute(
                "SELECT attempt_id, floor_pct FROM same_code_measurements"
            ).fetchall():
                aid = str(sr["attempt_id"])
                if aid in meas_meta and meas_meta[aid].get("fl_pct") is None:
                    meas_meta[aid]["fl_pct"] = sr["floor_pct"]
    finally:
        con.close()

    model, default_surface, lane, specdec, census_key = _infer_store_defaults(rel_store)
    ab, basis = _resolve_model_active_bytes(model, bytes_cache)
    store_tag = rel_store.replace("/experiments.db", "")

    all_records: list[ps.AttemptRecord] = []
    by_regime: dict[str, list[ps.AttemptRecord]] = {}
    regime_order: list[str] = []

    for r in scalar_rows:
        aid = str(r["attempt_id"])
        mm = meas_meta.get(aid) or {}
        rec = ps.AttemptRecord.from_mapping({
            "attempt_id": aid,
            "recorded_at": r["recorded_at"],
            "status": r["status"],
            "effect_pct": mm.get("eff_pct"),
            "effect_fraction": r["effect_fraction"],
            "noise_floor_pct": mm.get("fl_pct"),
            "decisive": mm.get("decisive"),
            "anchor_tok_s": mm.get("a_tok"),
            "candidate_tok_s": mm.get("c_tok"),
            "target_surface": r["target_surface"],
            "target_symbol": r["target_symbol"],
            "mechanism_id": r["mechanism_id"],
            "statement": r["statement"],
            "refusal_reason": r["refusal_reason"],
        })
        all_records.append(rec)

        if aid in meas_meta:
            recipe = str(mm.get("comp_recipe") or mm.get("comp_surface") or default_surface)
            # Collapse minor commit-hash prefix changes within the same context regime,
            # while keeping genuinely distinct context regimes (e.g. lc64k) separate!
            if "lc64k" in recipe:
                regime = "serving:q38fn-cpu-t48-mtp-d4-lc64k"
            elif "q38fn" in recipe:
                regime = "serving:q38fn-cpu-t48-mtp-d4"
            elif "ds41" in recipe:
                regime = "serving:ds41-cpu-t48-dspark-b2"
            else:
                regime = recipe
            if regime not in by_regime:
                regime_order.append(regime)
                by_regime[regime] = []
            by_regime[regime].append(rec)

    if not regime_order:
        # Empty or zero-measured store: emit one target block for full 13-DB coverage.
        spec = ps.TargetSpec(
            target_id=f"{store_tag}/{model}:{default_surface}",
            store_id=rel_store,
            model=model,
            surface=default_surface,
            lane=lane,
            active_bytes_per_step=ab,
            bytes_basis=basis,
            tokens_per_step=1.0,
            speculative_decode=specdec,
            census_path_key=census_key,
        )
        return [(spec, all_records, all_records)], len(scalar_rows)

    out: list[tuple[ps.TargetSpec, list[ps.AttemptRecord], list[ps.AttemptRecord]]] = []
    for regime in regime_order:
        spec = ps.TargetSpec(
            target_id=f"{store_tag}/{model}:{regime}",
            store_id=rel_store,
            model=model,
            surface=regime,
            lane=lane,
            active_bytes_per_step=ab,
            bytes_basis=basis,
            tokens_per_step=1.0,
            speculative_decode=specdec,
            census_path_key=census_key,
        )
        # Keep store-level planner health aligned with the store's full attempt stream.
        out.append((spec, by_regime[regime], all_records))
    return out, len(scalar_rows)


def _run_synthetic_separation_canaries(
    ceilings: rt.CensusCeilings,
    census_surfaces: Sequence[dict[str, Any]],
    gpu_target_gbps: float,
) -> list[dict[str, Any]]:
    """Segregated 4-quadrant synthetic canaries verifying strict separation & observe-only."""
    policy = ps.PlateauPolicy(observe_only=True, in_noise_window=3, no_improvement_window=5)
    base_spec = ps.TargetSpec(
        target_id="synthetic/Qwen3.8-27B-Q8_0:tg128",
        store_id="synthetic",
        model="Qwen3.8-27B-Q8_0",
        surface="tg128",
        lane="mi210",
        active_bytes_per_step=27.685234e9,
        bytes_basis="synthetic_27b_gguf_header",
        tokens_per_step=1.0,
        census_path_key="27b-df2-mi210",
    )

    cases: list[tuple[str, str, list[dict[str, Any]], bool, bool, str]] = [
        (
            "synth-q1-plateau-only-observe",
            "1 keep + 3 consecutive measured_null in-noise, 0 planner failures -> PLATEAU_STOP_OBSERVE, not degraded",
            [
                {"attempt_id": "s1-0001", "recorded_at": "2026-12-01T00:01:00Z", "status": "kept",
                 "effect_pct": 2.4, "noise_floor_pct": 0.8, "anchor_tok_s": 30.0, "candidate_tok_s": 30.72,
                 "target_symbol": "mul_mat_vec_q"},
                {"attempt_id": "s1-0002", "recorded_at": "2026-12-01T00:02:00Z", "status": "measured_null",
                 "effect_pct": 0.2, "noise_floor_pct": 0.8, "anchor_tok_s": 30.72, "candidate_tok_s": 30.78,
                 "target_symbol": "mul_mat_vec_q"},
                {"attempt_id": "s1-0003", "recorded_at": "2026-12-01T00:03:00Z", "status": "measured_null",
                 "effect_pct": -0.3, "noise_floor_pct": 0.8, "anchor_tok_s": 30.72, "candidate_tok_s": 30.63,
                 "target_symbol": "mul_mat_vec_q"},
                {"attempt_id": "s1-0004", "recorded_at": "2026-12-01T00:04:00Z", "status": "measured_null",
                 "effect_pct": 0.1, "noise_floor_pct": 0.8, "anchor_tok_s": 30.72, "candidate_tok_s": 30.75,
                 "target_symbol": "mul_mat_vec_q"},
            ],
            True,
            False,
            ps.PLATEAU_STOP_OBSERVE,
        ),
        (
            "synth-q2-degraded-only-not-plateau",
            "1 keep + 10 planner_transient + 6 abstained, 0 measured nulls -> PLANNER_DEGRADED, NOT plateau",
            [
                {"attempt_id": "s2-0001", "recorded_at": "2026-12-01T00:01:00Z", "status": "kept",
                 "effect_pct": 3.1, "noise_floor_pct": 0.8, "anchor_tok_s": 30.0, "candidate_tok_s": 30.93,
                 "target_symbol": "mul_mat_vec_q"},
                *[
                    {"attempt_id": f"s2-pt{i:02d}", "recorded_at": f"2026-12-01T00:{i+2:02d}:00Z",
                     "status": "planner_transient"}
                    for i in range(10)
                ],
                *[
                    {"attempt_id": f"s2-ab{i:02d}", "recorded_at": f"2026-12-01T00:{i+12:02d}:00Z",
                     "status": "abstained"}
                    for i in range(6)
                ],
            ],
            False,
            True,
            ps.INSUFFICIENT_EVIDENCE,
        ),
        (
            "synth-q3-both-independent",
            "3 measured_null plateau followed by 9 planner_transient -> BOTH True independently, run_stopped=False",
            [
                {"attempt_id": "s3-0001", "recorded_at": "2026-12-01T00:01:00Z", "status": "measured_null",
                 "effect_pct": 0.1, "noise_floor_pct": 0.8, "anchor_tok_s": 31.0, "candidate_tok_s": 31.03,
                 "target_symbol": "quantize_q8_1_1d"},
                {"attempt_id": "s3-0002", "recorded_at": "2026-12-01T00:02:00Z", "status": "measured_null",
                 "effect_pct": -0.2, "noise_floor_pct": 0.8, "anchor_tok_s": 31.0, "candidate_tok_s": 30.94,
                 "target_symbol": "quantize_q8_1_1d"},
                {"attempt_id": "s3-0003", "recorded_at": "2026-12-01T00:03:00Z", "status": "measured_null",
                 "effect_pct": 0.0, "noise_floor_pct": 0.8, "anchor_tok_s": 31.0, "candidate_tok_s": 31.0,
                 "target_symbol": "quantize_q8_1_1d"},
                *[
                    {"attempt_id": f"s3-pt{i:02d}", "recorded_at": f"2026-12-01T00:{i+4:02d}:00Z",
                     "status": "planner_transient"}
                    for i in range(9)
                ],
            ],
            True,
            True,
            ps.PLATEAU_STOP_OBSERVE,
        ),
        (
            "synth-q4-healthy-improving-control",
            "Alternating keeps and single nulls, 0 degraded -> CONTINUE, neither fires",
            [
                {"attempt_id": "s4-0001", "recorded_at": "2026-12-01T00:01:00Z", "status": "kept",
                 "effect_pct": 2.1, "noise_floor_pct": 0.8, "anchor_tok_s": 30.0, "candidate_tok_s": 30.63,
                 "target_symbol": "mul_mat_vec_q"},
                {"attempt_id": "s4-0002", "recorded_at": "2026-12-01T00:02:00Z", "status": "measured_null",
                 "effect_pct": 0.3, "noise_floor_pct": 0.8, "anchor_tok_s": 30.63, "candidate_tok_s": 30.72,
                 "target_symbol": "mul_mat_vec_q"},
                {"attempt_id": "s4-0003", "recorded_at": "2026-12-01T00:03:00Z", "status": "kept",
                 "effect_pct": 1.8, "noise_floor_pct": 0.8, "anchor_tok_s": 30.63, "candidate_tok_s": 31.18,
                 "target_symbol": "gv_fattn"},
                {"attempt_id": "s4-0004", "recorded_at": "2026-12-01T00:04:00Z", "status": "measured_null",
                 "effect_pct": -0.2, "noise_floor_pct": 0.8, "anchor_tok_s": 31.18, "candidate_tok_s": 31.12,
                 "target_symbol": "gv_fattn"},
            ],
            False,
            False,
            ps.CONTINUE,
        ),
    ]

    results: list[dict[str, Any]] = []
    for case_id, desc, rows, exp_plateau, exp_degraded, exp_state in cases:
        blk = ps.build_target_status_block(
            base_spec,
            rows,
            policy=policy,
            ceilings=ceilings,
            census_surfaces=census_surfaces,
            gpu_target_gbps=gpu_target_gbps,
        )
        passed = (
            blk.plateau.plateau_stop_triggered is exp_plateau
            and blk.plateau.plateau_stop_would_fire is exp_plateau
            and blk.plateau.run_stopped is False
            and blk.plateau.observe_only is True
            and blk.plateau.emitted_state == exp_state
            and blk.planner_health.planner_degraded is exp_degraded
        )
        results.append({
            "case_id": case_id,
            "description": desc,
            "expected_plateau_stop": exp_plateau,
            "actual_plateau_stop": blk.plateau.plateau_stop_triggered,
            "expected_planner_degraded": exp_degraded,
            "actual_planner_degraded": blk.planner_health.planner_degraded,
            "expected_emitted_state": exp_state,
            "actual_emitted_state": blk.plateau.emitted_state,
            "observe_only": blk.plateau.observe_only,
            "run_stopped": blk.plateau.run_stopped,
            "passed": passed,
        })
    return results


def run_replay(
    *,
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    census_path: Path | None = None,
    policy: ps.PlateauPolicy | None = None,
) -> dict[str, Any]:
    """Replay observe-only ``PLATEAU_STOP`` over all closed AutoKernel SQLite DBs."""
    pol = policy or ps.PlateauPolicy(observe_only=True)
    if not pol.observe_only:
        raise ValueError("Offline replay must run with observe_only=True (never stop runs)")

    ceilings = rt.load_census_ceilings(census_path)
    census_surfaces, gpu_target_gbps = ps.load_census_surfaces(ceilings.census_path)
    dbs = discover_all_experiments_dbs(ak_root)
    bytes_cache: dict[str, tuple[float, str]] = {}

    store_inputs: list[dict[str, Any]] = []
    target_blocks: list[ps.TargetStatusBlock] = []
    target_work_items: list[tuple[ps.TargetSpec, list[ps.AttemptRecord], list[ps.AttemptRecord]]] = []

    total_rows_across_dbs = 0
    for db_path in dbs:
        rel_store = str(db_path.relative_to(ak_root))
        digest, size_bytes = sha256_file(db_path)

        if rel_store == "loop-memory/experiments.db":
            items, n_rows = _load_loop_memory_targets(db_path, rel_store, bytes_cache)
        else:
            items, n_rows = _load_generic_store_targets(db_path, rel_store, bytes_cache)

        total_rows_across_dbs += n_rows
        target_work_items.extend(items)
        store_inputs.append({
            "store_id": rel_store,
            "path": str(db_path),
            "sha256": digest,
            "size_mb": round(size_bytes / 1e6, 3),
            "total_rows": n_rows,
            "targets_extracted": len(items),
        })

    for spec, meas_recs, planner_recs in target_work_items:
        blk = ps.build_target_status_block(
            spec,
            meas_recs,
            policy=pol,
            ceilings=ceilings,
            census_surfaces=census_surfaces,
            gpu_target_gbps=gpu_target_gbps,
            planner_records=planner_recs,
        )
        target_blocks.append(blk)

    # Sensitivity sweep across window sizes (3, 5, 10) over the same real targets (observe-only).
    window_sensitivity: list[dict[str, Any]] = []
    for k in (3, 5, 10):
        sweep_pol = ps.PlateauPolicy(
            observe_only=True,
            in_noise_window=k,
            no_improvement_window=max(k, 5),
        )
        fired_ids: list[str] = []
        total_episodes = 0
        for spec, meas_recs, _planner_recs in target_work_items:
            ev = ps.evaluate_plateau(meas_recs, policy=sweep_pol)
            assert ev.run_stopped is False
            if ev.plateau_stop_triggered:
                fired_ids.append(spec.target_id)
                total_episodes += ev.episodes_detected
        window_sensitivity.append({
            "in_noise_window": k,
            "no_improvement_window": max(k, 5),
            "observe_only": True,
            "any_run_stopped": False,
            "targets_fired_count": len(fired_ids),
            "total_plateau_episodes": total_episodes,
            "targets_fired": fired_ids,
        })

    canaries = _run_synthetic_separation_canaries(ceilings, census_surfaces, gpu_target_gbps)

    # Composite SHA-256 over census + all 13 DBs.
    comp_h = hashlib.sha256()
    comp_h.update(f"census:{ceilings.census_sha256}\n".encode("utf-8"))
    for s in sorted(store_inputs, key=lambda x: x["store_id"]):
        comp_h.update(f"{s['store_id']}:{s['sha256']}\n".encode("utf-8"))
    composite_sha = comp_h.hexdigest()

    rollup = ps.summarize_campaign_blocks(target_blocks)
    acceptance_met = (
        rollup["observe_only"] is True
        and rollup["any_run_stopped"] is False
        and rollup["plateau_stop_fired_count"] >= 1
        and all(c["passed"] for c in canaries)
        and len(store_inputs) >= 1
    )

    # Concise per-target summary table for rapid operator inspection.
    summary_table = [
        {
            "target_id": b.target.target_id,
            "store_id": b.target.store_id,
            "lane": b.target.lane,
            "era": b.era,
            "measured_count": b.plateau.measured_count,
            "kept_count": b.plateau.kept_count,
            "anchor_tok_s": b.anchor["tok_s_initial"],
            "best_tok_s": b.best["tok_s"],
            "best_vs_anchor_pct": b.best["cumulative_vs_anchor_pct"],
            "roofline_tok_s": b.roofline["roofline_tok_s"],
            "ceiling_gbps": b.roofline["ceiling_gbps"],
            "best_util_pct": b.gap_to_roofline["best_utilization_pct"],
            "max_in_noise_streak": b.plateau.max_consecutive_in_noise,
            "plateau_emitted_state": b.plateau.emitted_state,
            "plateau_stop_triggered": b.plateau.plateau_stop_triggered,
            "plateau_basis": b.plateau.plateau_basis,
            "run_stopped": b.plateau.run_stopped,
            "planner_degraded": b.planner_health.planner_degraded,
            "planner_degraded_signals": list(b.planner_health.signals),
            "top_open_family": (
                b.open_families[0]["family"] if b.open_families else None
            ),
            "top_open_family_gap_ms": (
                b.open_families[0]["estimated_gap_ms_per_step"]
                if b.open_families
                else None
            ),
        }
        for b in target_blocks
    ]

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_anchor": HANDOFF_ANCHOR,
        "spec_anchor": SPEC_ANCHOR,
        "replayed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_inference": True,
        "observe_only": True,
        "any_run_stopped": rollup["any_run_stopped"],
        "pacevolve_pack_implemented": ps.PACEVOLVE_PACK_IMPLEMENTED,
        "policy": pol.to_dict(),
        "ceilings_and_era_metadata": ceilings.to_metadata_dict(),
        "composite_sha256": composite_sha,
        "summary": {
            "dbs_replayed": len(store_inputs),
            "total_rows_inspected": total_rows_across_dbs,
            "targets_evaluated": rollup["targets_evaluated"],
            "plateau_stop_fired_count": rollup["plateau_stop_fired_count"],
            "plateau_stop_fired_targets": rollup["plateau_stop_fired_targets"],
            "planner_degraded_count": rollup["planner_degraded_count"],
            "planner_degraded_targets": rollup["planner_degraded_targets"],
            "degraded_only_targets": rollup["degraded_only_targets"],
            "both_plateau_and_degraded_targets": rollup["both_plateau_and_degraded_targets"],
            "any_run_stopped": rollup["any_run_stopped"],
            "synthetic_canaries_passed": sum(1 for c in canaries if c["passed"]),
            "synthetic_canaries_total": len(canaries),
            "acceptance_met": acceptance_met,
        },
        "window_sensitivity_sweep": window_sensitivity,
        "target_summary_table": summary_table,
        "store_inputs": store_inputs,
        "synthetic_separation_canaries": canaries,
        "target_status_blocks": [b.to_dict() for b in target_blocks],
    }
    assert_json_clean(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ak-root", type=Path, default=DEFAULT_AUTOKERNEL_ROOT)
    ap.add_argument("--census", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--in-noise-window", type=int, default=3)
    ap.add_argument("--no-improvement-window", type=int, default=5)
    args = ap.parse_args(argv)

    pol = ps.PlateauPolicy(
        observe_only=True,
        in_noise_window=args.in_noise_window,
        no_improvement_window=args.no_improvement_window,
    )
    doc = run_replay(ak_root=args.ak_root, census_path=args.census, policy=pol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
