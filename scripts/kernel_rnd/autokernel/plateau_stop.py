#!/usr/bin/env python3
"""Campaign-level PLATEAU_STOP detector & per-target STATUS block (AK-PLATEAU-STOP-1).

Implements the already-specified campaign-level ``PLATEAU_STOP`` stop state from
``autokernel-loop.md`` §8.10 (``autokernel-loop.md:2107``) and ``intake-2864``
learning 2 (3-in-noise / window-below-floor plateau with a per-target ``STATUS``
block showing ``best`` vs ``anchor`` vs ``roofline`` plus open families ranked by
estimated gap).

This is NOT the PACEvolve plateau pack declined on 2026-11-03 (no bi-level idea
caps, no momentum EMA ``beta=0.85``, no power-law ancestor revert).

Core invariants:
  1. **Observe-only default (`observe_only=True`)**: never stops a live run in
     observe-only mode. When a plateau fires under observe-only, emits
     ``PLATEAU_STOP_OBSERVE`` with ``plateau_stop_would_fire=True`` and
     ``run_stopped=False``.
  2. **Strict separation from ``PLANNER_DEGRADED`` (§8.10)**:
     ``PLATEAU_STOP`` consumes ONLY candidate-search measurement rows
     (``kept``, ``keep_candidate``, ``measured_null``, ``regression``).
     ``PLANNER_DEGRADED`` consumes orthogonal searcher/provider/formation failure
     signals (``planner_transient``, ``abstained``, ``refused_at_formation``,
     ``gate_refused``, ``authoring_failed``, ``patch_rejected``, repeated
     failing mechanisms, no-measurement streaks). A broken/degraded planner can
     NEVER manufacture a ``PLATEAU_STOP``, and a converged search surface can
     NEVER be mislabelled as ``PLANNER_DEGRADED``.
  3. **§8.10 Scope Enumeration & Anti-Closure-Inflation Validator**:
     Emitting ``PLATEAU_STOP`` requires enumerating what was closed and what
     remains open/deferred, and explicitly rejects bare ``"exhausted"`` or
     ``"all paths"`` closure-inflation phrases.
  4. **Verified roofline ceilings & E22 metadata**:
     Dynamically loads MI210 (1638 GB/s) and CPU (129 / 259.8 / 387 / 520 GB/s)
     ceilings from ``loop/census/mi210_bandwidth_census.json`` via
     ``roofline_tripwire.load_census_ceilings()``, pairs them with
     ``sol_score.gap_closed`` (descriptive-only) and post-2026-11-29
     ``E22-cpu-membw-ddr5-5600-20261129`` metadata (with explicit era fencing
     for pre-2026-11-29 CPU runs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Iterable, Mapping, Sequence

from . import roofline_tripwire as rt
from . import sol_score as ss

SCHEMA = "epyc.autokernel.plateau_stop.v1"
STATUS_BLOCK_SCHEMA = "epyc.autokernel.target_status_block.v1"

#: Explicitly NOT the PACEvolve plateau pack declined 2026-11-03.
PACEVOLVE_PACK_IMPLEMENTED = False

# §8.10 deterministic stop / health states.
PLATEAU_STOP = "PLATEAU_STOP"
PLATEAU_STOP_OBSERVE = "PLATEAU_STOP_OBSERVE"
PLANNER_DEGRADED = "PLANNER_DEGRADED"
CONTINUE = "CONTINUE"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
PLANNER_HEALTHY = "HEALTHY"

# Named plateau bases (README.md AK4 guard_plateau + intake-2864 L2 + §8.10).
BASIS_ALL_PARITY = "all_parity_no_detectable_effect"
BASIS_CONSECUTIVE_IN_NOISE = "consecutive_in_noise_window"
BASIS_WINDOW_NO_IMPROVEMENT = "window_no_improvement_below_floor"

# Strict status-set separation: candidate measurements vs planner/harness failures.
CANDIDATE_MEASURED_STATUSES = frozenset({
    "kept",
    "keep_candidate",
    "measured_null",
    "regression",
})
OBSERVATION_ONLY_STATUSES = frozenset({"runtime_observed"})

PLANNER_TRANSIENT_STATUSES = frozenset({"planner_transient"})
PLANNER_ABSTAIN_STATUSES = frozenset({"abstained", "planner_same_state_skip"})
PLANNER_REFUSAL_STATUSES = frozenset({
    "refused_at_formation",
    "refused_duplicate",
    "gate_refused",
    "hypothesis_rejected",
    "patch_rejected",
    "patch_rounds_exhausted",
    "authoring_failed",
    "authoring_harness_failure",
    "hypothesis_retired",
    "resume_rejected",
    "scope_blocked",
    "integrity_refused",
})
PLANNER_FAILURE_STATUSES = (
    PLANNER_TRANSIENT_STATUSES | PLANNER_ABSTAIN_STATUSES | PLANNER_REFUSAL_STATUSES
)
MID_FORMATION_IGNORED_STATUSES = frozenset({"stopped_mid_formation"})

#: §8.10 reserved closure-inflation phrases rejected by the scope validator.
_RESERVED_CLOSURE_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bare_exhausted", re.compile(r"\bexhausted\b", re.IGNORECASE)),
    ("all_paths", re.compile(r"\ball\s+paths\b", re.IGNORECASE)),
)

# Canonical op-family classifier for historical attempts (mirrors census_families.py + actor_render.py).
_ATTEMPT_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("flash-attn-verify", ("flash_attn", "fattn", "gv_fattn", "vattn", "attention")),
    ("gdn-recurrence", ("gated_delta_net", "gdn_", "delta_net")),
    ("mmid-moe", ("mul_mat_id", "mmid", "exps_", "expert")),
    ("moe-router", ("router", "argsort", "softmax", "top_k")),
    ("lm-head-gemv", ("lm_head", "output.weight")),
    ("act-quantize", ("quantize_q8", "quantize_row", "q8ip", "actquant", "quantize.cu")),
    ("dense-iq4xs-gemv", ("iq4_xs", "iq4xs", "iq3", "iqk_gemm_iquants", "indexhelperiq")),
    ("dense-q4k-gemv", ("q4_k", "q4k", "q6_k", "q6k", "iqk_gemm_kquants", "vecdotq")),
    ("dense-q8-gemv", ("mmvq", "mmq", "sgemm", "gemm4xn", "tinyblas", "mnpack", "mul_mat", "q8_0", "q8mf", "q8sk", "q8wv")),
    ("launch-bound-tail", ("rms_norm", "norm.cu", "rope", "convert.cu", "bcast", "cpy", "scale", "eltwise", "fuse_ops")),
    ("cpu-schedule-barrier", ("node_is_solo", "ggml_barrier", "graph_compute_thread", "thread", "omp_")),
)

# Canonical fallback op families for pre-census/retired models (used ONLY when no census path exists).
_FALLBACK_BACKEND_FAMILIES: dict[str, tuple[tuple[str, float], ...]] = {
    "gpu": (
        ("dense-q8-gemv", 0.35),
        ("dense-q4k-gemv", 0.25),
        ("flash-attn-verify", 0.15),
        ("act-quantize", 0.12),
        ("launch-bound-tail", 0.13),
    ),
    "cpu": (
        ("dense-q8-gemv", 0.28),
        ("dense-q4k-gemv", 0.22),
        ("mmid-moe", 0.22),
        ("flash-attn-verify", 0.12),
        ("cpu-schedule-barrier", 0.08),
        ("launch-bound-tail", 0.08),
    ),
}

#: Census paths matched to known models/lanes.
MODEL_TO_CENSUS_PATH: dict[str, str] = {
    "Qwen3.8-27B-Q8_0": "27b-df2-mi210",
    "27b-q8_0": "27b-df2-mi210",
    "Qwen3.8-Flash-Next-UD-IQ4_XS": "flash-next-cpu",
    "q38fn-ud-iq4xs-cpu": "flash-next-cpu",
    "Qwen3.6-35B-A3B-MTP-Q8_0:cpu": "a3b-mtp-cpu",
    "Qwen3.6-35B-A3B-MTP-Q8_0:mi210": "a3b-mtp-mi210",
}

#: Post-2026-11-29 E22 era boundary (Reset Directive).
E22_ERA_START_DATE = "2026-11-29"
E22_ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
PRE_E22_ERA_ID = "pre-E22-legacy-ddr5"


def _finite_pos(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _short_id(attempt_id: Any) -> str | None:
    if attempt_id is None:
        return None
    s = str(attempt_id).strip()
    return s[:10] if s else None


def classify_attempt_family(record: Mapping[str, Any]) -> str:
    """Map an attempt record to its coarse kernel op family."""
    explicit = record.get("op_family") or record.get("family")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    haystack = " ".join(
        str(record.get(k) or "").lower()
        for k in ("target_symbol", "target_surface", "mechanism_id", "statement")
    )
    for family, needles in _ATTEMPT_FAMILY_RULES:
        if any(needle in haystack for needle in needles):
            return family
    return "unclassified"


@dataclass(frozen=True)
class PlateauPolicy:
    """Configuration for observe-only campaign-level ``PLATEAU_STOP`` & ``PLANNER_DEGRADED``.

    ``observe_only`` defaults to ``True``: in observe-only mode a plateau emits
    ``PLATEAU_STOP_OBSERVE`` (``plateau_stop_would_fire=True``, ``run_stopped=False``)
    and NEVER halts a campaign run.
    """

    observe_only: bool = True
    in_noise_window: int = 3
    no_improvement_window: int = 5
    min_improvement_pct: float = 0.5
    reset_on_keep_candidate: bool = True
    family_closure_failures: int = 3
    # Orthogonal PLANNER_DEGRADED thresholds (mirrors provider_breaker=8, status=10).
    degraded_transient_streak: int = 8
    degraded_abstention_streak: int = 5
    degraded_refusal_streak: int = 8
    degraded_no_measurement_streak: int = 10
    degraded_repeated_mechanism_threshold: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.observe_only, bool):
            raise ValueError("observe_only must be a bool")
        if self.in_noise_window < 2:
            raise ValueError("in_noise_window must be >= 2")
        if self.no_improvement_window < 2:
            raise ValueError("no_improvement_window must be >= 2")
        if not math.isfinite(self.min_improvement_pct) or self.min_improvement_pct < 0.0:
            raise ValueError("min_improvement_pct must be finite and >= 0")
        for attr in (
            "family_closure_failures",
            "degraded_transient_streak",
            "degraded_abstention_streak",
            "degraded_refusal_streak",
            "degraded_no_measurement_streak",
            "degraded_repeated_mechanism_threshold",
        ):
            if getattr(self, attr) < 1:
                raise ValueError(f"{attr} must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "observe_only": self.observe_only,
            "in_noise_window": self.in_noise_window,
            "no_improvement_window": self.no_improvement_window,
            "min_improvement_pct": self.min_improvement_pct,
            "reset_on_keep_candidate": self.reset_on_keep_candidate,
            "family_closure_failures": self.family_closure_failures,
            "degraded_transient_streak": self.degraded_transient_streak,
            "degraded_abstention_streak": self.degraded_abstention_streak,
            "degraded_refusal_streak": self.degraded_refusal_streak,
            "degraded_no_measurement_streak": self.degraded_no_measurement_streak,
            "degraded_repeated_mechanism_threshold": self.degraded_repeated_mechanism_threshold,
            "pacevolve_pack_implemented": PACEVOLVE_PACK_IMPLEMENTED,
        }


@dataclass(frozen=True)
class AttemptRecord:
    """Normalized read-only attempt row consumed by plateau and planner-health evaluators."""

    attempt_id: str
    recorded_at: str
    status: str
    effect_pct: float | None = None
    noise_floor_pct: float | None = None
    decisive: bool | None = None
    anchor_tok_s: float | None = None
    candidate_tok_s: float | None = None
    target_surface: str | None = None
    target_symbol: str | None = None
    mechanism_id: str | None = None
    statement: str | None = None
    refusal_reason: str | None = None
    op_family: str | None = None

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "AttemptRecord":
        eff_pct = _finite_num(row.get("effect_pct"))
        if eff_pct is None:
            eff_frac = _finite_num(row.get("effect_fraction"))
            if eff_frac is not None:
                eff_pct = eff_frac * 100.0
        fl_pct = _finite_pos(row.get("noise_floor_pct"))
        if fl_pct is None:
            fl_pct = _finite_pos(row.get("floor_pct"))
        dec_raw = row.get("decisive")
        decisive = bool(dec_raw) if isinstance(dec_raw, (bool, int)) else None
        fam = row.get("op_family") or row.get("family") or classify_attempt_family(row)
        return cls(
            attempt_id=_short_id(row.get("attempt_id")) or "unknown",
            recorded_at=str(row.get("recorded_at") or ""),
            status=str(row.get("status") or "unknown"),
            effect_pct=eff_pct,
            noise_floor_pct=fl_pct,
            decisive=decisive,
            anchor_tok_s=_finite_pos(row.get("anchor_tok_s")),
            candidate_tok_s=_finite_pos(row.get("candidate_tok_s")),
            target_surface=str(row["target_surface"]) if row.get("target_surface") else None,
            target_symbol=str(row["target_symbol"]) if row.get("target_symbol") else None,
            mechanism_id=str(row["mechanism_id"]) if row.get("mechanism_id") else None,
            statement=str(row["statement"]) if row.get("statement") else None,
            refusal_reason=str(row["refusal_reason"]) if row.get("refusal_reason") else None,
            op_family=str(fam) if fam else None,
        )


@dataclass(frozen=True)
class ScopeEnumeration:
    """§8.10 required enumeration of closed vs open/deferred sub-scopes."""

    closed_subscopes: tuple[dict[str, Any], ...]
    open_or_deferred_subscopes: tuple[dict[str, Any], ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "closed_subscopes": list(self.closed_subscopes),
            "open_or_deferred_subscopes": list(self.open_or_deferred_subscopes),
            "summary": self.summary,
        }


def validate_scope_enumeration(
    enumeration: ScopeEnumeration | Mapping[str, Any] | None,
    *,
    require_closed_nonempty: bool = True,
) -> list[str]:
    """Validate §8.10 scope enumeration; reject closure inflation ('exhausted', 'all paths')."""
    if enumeration is None:
        return ["missing §8.10 scope_enumeration"]
    if isinstance(enumeration, ScopeEnumeration):
        closed = enumeration.closed_subscopes
        open_sub = enumeration.open_or_deferred_subscopes
        summary = enumeration.summary
    else:
        closed = tuple(enumeration.get("closed_subscopes") or ())
        open_sub = tuple(enumeration.get("open_or_deferred_subscopes") or ())
        summary = str(enumeration.get("summary") or "")

    errors: list[str] = []
    if require_closed_nonempty and not closed:
        errors.append("closed_subscopes must name at least one measured sub-scope")
    if not isinstance(open_sub, (tuple, list)):
        errors.append("open_or_deferred_subscopes must be a list")
    if not summary.strip():
        errors.append("scope_enumeration summary must be non-empty")

    # Check both summary and subscope reason strings for reserved closure-inflation phrases.
    texts = [summary]
    for entry in closed:
        if isinstance(entry, Mapping):
            texts.append(str(entry.get("gates_met") or ""))
    for entry in open_sub:
        if isinstance(entry, Mapping):
            texts.append(str(entry.get("reason") or ""))

    combined = " ".join(texts)
    for label, pattern in _RESERVED_CLOSURE_REGEXES:
        if pattern.search(combined):
            errors.append(
                f"closure inflation rejected (§8.10 reserved phrase '{label}'): "
                "enumerate closed vs deferred sub-scopes explicitly instead"
            )
    return errors


def require_valid_scope_enumeration(
    enumeration: ScopeEnumeration | Mapping[str, Any] | None,
    *,
    require_closed_nonempty: bool = True,
) -> None:
    errors = validate_scope_enumeration(
        enumeration, require_closed_nonempty=require_closed_nonempty
    )
    if errors:
        raise ValueError("; ".join(errors))


@dataclass(frozen=True)
class PlannerHealthReport:
    """Orthogonal ``PLANNER_DEGRADED`` assessment (strictly separate from ``PLATEAU_STOP``)."""

    planner_degraded: bool
    planner_degraded_active_at_tail: bool
    degraded_state: str
    signals: tuple[str, ...]
    first_degraded_row_index: int | None
    first_degraded_attempt_id: str | None
    first_degraded_recorded_at: str | None
    max_planner_transient_streak: int
    max_abstention_streak: int
    max_refusal_streak: int
    max_no_measurement_streak: int
    max_repeated_failed_mechanism: int
    tail_planner_transient_streak: int
    tail_abstention_streak: int
    tail_refusal_streak: int
    tail_no_measurement_streak: int
    total_rows_inspected: int
    status_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "planner_degraded": self.planner_degraded,
            "planner_degraded_active_at_tail": self.planner_degraded_active_at_tail,
            "degraded_state": self.degraded_state,
            "signals": list(self.signals),
            "first_degraded_row_index": self.first_degraded_row_index,
            "first_degraded_attempt_id": self.first_degraded_attempt_id,
            "first_degraded_recorded_at": self.first_degraded_recorded_at,
            "max_planner_transient_streak": self.max_planner_transient_streak,
            "max_abstention_streak": self.max_abstention_streak,
            "max_refusal_streak": self.max_refusal_streak,
            "max_no_measurement_streak": self.max_no_measurement_streak,
            "max_repeated_failed_mechanism": self.max_repeated_failed_mechanism,
            "tail_planner_transient_streak": self.tail_planner_transient_streak,
            "tail_abstention_streak": self.tail_abstention_streak,
            "tail_refusal_streak": self.tail_refusal_streak,
            "tail_no_measurement_streak": self.tail_no_measurement_streak,
            "total_rows_inspected": self.total_rows_inspected,
            "status_counts": dict(sorted(self.status_counts.items())),
        }


def assess_planner_health(
    records: Sequence[AttemptRecord | Mapping[str, Any]],
    policy: PlateauPolicy | None = None,
) -> PlannerHealthReport:
    """Detect ``PLANNER_DEGRADED`` independently of search convergence / plateau.

    ``PLANNER_DEGRADED`` fires ONLY on searcher/provider/formation-loop defects:
      - provider transient streak >= ``degraded_transient_streak``
      - same-state / repeated abstention streak >= ``degraded_abstention_streak``
      - invalid-action / formation / authoring / patch refusal streak >= ``degraded_refusal_streak``
      - no-measurement streak >= ``degraded_no_measurement_streak``
      - same failing mechanism repeated >= ``degraded_repeated_mechanism_threshold`` without a measurement
    """
    pol = policy or PlateauPolicy()
    norm = [
        r if isinstance(r, AttemptRecord) else AttemptRecord.from_mapping(r)
        for r in records
    ]

    pt_streak = max_pt = 0
    abs_streak = max_abs = 0
    ref_streak = max_ref = 0
    no_meas_streak = max_no_meas = 0
    failed_mech_counts: dict[str, int] = {}
    max_rep_mech = 0
    status_counts: dict[str, int] = {}

    signals_set: set[str] = set()
    first_idx: int | None = None
    first_aid: str | None = None
    first_ts: str | None = None

    def _note_degraded(sig: str, idx: int, rec: AttemptRecord) -> None:
        nonlocal first_idx, first_aid, first_ts
        signals_set.add(sig)
        if first_idx is None:
            first_idx = idx
            first_aid = rec.attempt_id
            first_ts = rec.recorded_at or None

    for idx, rec in enumerate(norm):
        st = rec.status
        status_counts[st] = status_counts.get(st, 0) + 1

        if st in PLANNER_TRANSIENT_STATUSES:
            pt_streak += 1
            max_pt = max(max_pt, pt_streak)
            if pt_streak >= pol.degraded_transient_streak:
                _note_degraded("provider_transient_streak", idx, rec)
        elif st not in MID_FORMATION_IGNORED_STATUSES and st != "lane_error":
            pt_streak = 0

        if st in PLANNER_ABSTAIN_STATUSES:
            abs_streak += 1
            max_abs = max(max_abs, abs_streak)
            if abs_streak >= pol.degraded_abstention_streak:
                _note_degraded("abstention_loop_streak", idx, rec)
        elif st not in MID_FORMATION_IGNORED_STATUSES:
            abs_streak = 0

        if st in PLANNER_REFUSAL_STATUSES:
            ref_streak += 1
            max_ref = max(max_ref, ref_streak)
            if ref_streak >= pol.degraded_refusal_streak:
                _note_degraded("refusal_or_invalid_action_streak", idx, rec)
            if rec.mechanism_id:
                cnt = failed_mech_counts.get(rec.mechanism_id, 0) + 1
                failed_mech_counts[rec.mechanism_id] = cnt
                max_rep_mech = max(max_rep_mech, cnt)
                if cnt >= pol.degraded_repeated_mechanism_threshold:
                    _note_degraded("repeated_failing_mechanism_loop", idx, rec)
        elif st in CANDIDATE_MEASURED_STATUSES:
            ref_streak = 0
            if rec.mechanism_id and st in ("kept", "keep_candidate"):
                failed_mech_counts.pop(rec.mechanism_id, None)
        elif st not in MID_FORMATION_IGNORED_STATUSES:
            ref_streak = 0

        if st in CANDIDATE_MEASURED_STATUSES or st in OBSERVATION_ONLY_STATUSES:
            no_meas_streak = 0
        elif st not in MID_FORMATION_IGNORED_STATUSES:
            no_meas_streak += 1
            max_no_meas = max(max_no_meas, no_meas_streak)
            if no_meas_streak >= pol.degraded_no_measurement_streak:
                _note_degraded("no_measurement_streak", idx, rec)

    tail_degraded = (
        pt_streak >= pol.degraded_transient_streak
        or abs_streak >= pol.degraded_abstention_streak
        or ref_streak >= pol.degraded_refusal_streak
        or no_meas_streak >= pol.degraded_no_measurement_streak
    )
    degraded = bool(signals_set)
    return PlannerHealthReport(
        planner_degraded=degraded,
        planner_degraded_active_at_tail=tail_degraded,
        degraded_state=PLANNER_DEGRADED if degraded else PLANNER_HEALTHY,
        signals=tuple(sorted(signals_set)),
        first_degraded_row_index=first_idx,
        first_degraded_attempt_id=first_aid,
        first_degraded_recorded_at=first_ts,
        max_planner_transient_streak=max_pt,
        max_abstention_streak=max_abs,
        max_refusal_streak=max_ref,
        max_no_measurement_streak=max_no_meas,
        max_repeated_failed_mechanism=max_rep_mech,
        tail_planner_transient_streak=pt_streak,
        tail_abstention_streak=abs_streak,
        tail_refusal_streak=ref_streak,
        tail_no_measurement_streak=no_meas_streak,
        total_rows_inspected=len(norm),
        status_counts=status_counts,
    )


@dataclass(frozen=True)
class PlateauEvent:
    """Single campaign-level plateau firing observed over candidate measurements."""

    episode_index: int
    measured_index: int
    attempt_id: str
    recorded_at: str
    basis: str
    streak_length: int
    window_effects_pct: tuple[float | None, ...]
    window_floors_pct: tuple[float | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "measured_index": self.measured_index,
            "attempt_id": self.attempt_id,
            "recorded_at": self.recorded_at,
            "basis": self.basis,
            "streak_length": self.streak_length,
            "window_effects_pct": [
                round(v, 4) if v is not None else None for v in self.window_effects_pct
            ],
            "window_floors_pct": [
                round(v, 4) if v is not None else None for v in self.window_floors_pct
            ],
        }


@dataclass(frozen=True)
class PlateauEvaluation:
    """Result of evaluating campaign-level ``PLATEAU_STOP`` over measured candidates."""

    observe_only: bool
    plateau_stop_triggered: bool
    plateau_stop_would_fire: bool
    run_stopped: bool
    emitted_state: str
    stop_state: str | None
    plateau_basis: str | None
    measured_count: int
    kept_count: int
    keep_candidate_count: int
    measured_null_count: int
    regression_count: int
    max_consecutive_in_noise: int
    max_nonkeep_measured_drought: int
    tail_consecutive_in_noise: int
    tail_nonkeep_measured_drought: int
    first_fire: PlateauEvent | None
    episodes_detected: int
    events: tuple[PlateauEvent, ...]
    scope_enumeration: ScopeEnumeration

    def to_dict(self) -> dict[str, Any]:
        return {
            "observe_only": self.observe_only,
            "plateau_stop_triggered": self.plateau_stop_triggered,
            "plateau_stop_would_fire": self.plateau_stop_would_fire,
            "run_stopped": self.run_stopped,
            "emitted_state": self.emitted_state,
            "stop_state": self.stop_state,
            "plateau_basis": self.plateau_basis,
            "measured_count": self.measured_count,
            "kept_count": self.kept_count,
            "keep_candidate_count": self.keep_candidate_count,
            "measured_null_count": self.measured_null_count,
            "regression_count": self.regression_count,
            "max_consecutive_in_noise": self.max_consecutive_in_noise,
            "max_nonkeep_measured_drought": self.max_nonkeep_measured_drought,
            "tail_consecutive_in_noise": self.tail_consecutive_in_noise,
            "tail_nonkeep_measured_drought": self.tail_nonkeep_measured_drought,
            "first_fire": self.first_fire.to_dict() if self.first_fire else None,
            "episodes_detected": self.episodes_detected,
            "events": [ev.to_dict() for ev in self.events[:20]],
            "scope_enumeration": self.scope_enumeration.to_dict(),
        }


def _is_keep_reset(rec: AttemptRecord, policy: PlateauPolicy) -> bool:
    if rec.status == "kept":
        return True
    if rec.status == "keep_candidate" and policy.reset_on_keep_candidate:
        return True
    return False


def _is_in_noise(rec: AttemptRecord, policy: PlateauPolicy) -> bool:
    if _is_keep_reset(rec, policy):
        return False
    if rec.status == "measured_null":
        return True
    if rec.status == "regression":
        return False
    if rec.effect_pct is not None and rec.noise_floor_pct is not None:
        return abs(rec.effect_pct) <= rec.noise_floor_pct
    return False


def _is_no_improvement(rec: AttemptRecord, policy: PlateauPolicy) -> bool:
    if _is_keep_reset(rec, policy):
        return False
    if rec.status in ("measured_null", "regression"):
        return True
    if rec.effect_pct is None:
        return True
    threshold = (
        rec.noise_floor_pct
        if rec.noise_floor_pct is not None
        else policy.min_improvement_pct
    )
    return rec.effect_pct <= threshold


def build_scope_enumeration(
    measured: Sequence[AttemptRecord],
    open_families: Sequence[Mapping[str, Any]],
    *,
    policy: PlateauPolicy,
) -> ScopeEnumeration:
    """Build and validate the §8.10 closed-vs-open sub-scope enumeration."""
    by_fam: dict[str, dict[str, Any]] = {}
    for rec in measured:
        fam = rec.op_family or "unclassified"
        bucket = by_fam.setdefault(
            fam,
            {
                "family": fam,
                "measured_attempts": 0,
                "keeps": 0,
                "nulls_or_regressions": 0,
                "trailing_nonkeeps": 0,
            },
        )
        bucket["measured_attempts"] += 1
        if _is_keep_reset(rec, policy):
            bucket["keeps"] += 1
            bucket["trailing_nonkeeps"] = 0
        else:
            bucket["nulls_or_regressions"] += 1
            bucket["trailing_nonkeeps"] += 1

    closed: list[dict[str, Any]] = []
    for fam, stats in sorted(
        by_fam.items(), key=lambda kv: (-kv[1]["measured_attempts"], kv[0])
    ):
        if stats["measured_attempts"] > 0:
            gate_note = (
                f"measured={stats['measured_attempts']}, keeps={stats['keeps']}, "
                f"null_or_reg={stats['nulls_or_regressions']}, "
                f"trailing_nonkeeps={stats['trailing_nonkeeps']}"
            )
            closed.append({
                "family": fam,
                "measured_attempts": stats["measured_attempts"],
                "keeps": stats["keeps"],
                "nulls_or_regressions": stats["nulls_or_regressions"],
                "gates_met": gate_note,
            })

    open_or_deferred: list[dict[str, Any]] = []
    for ofam in open_families:
        gap = ofam.get("estimated_gap_ms_per_step")
        status = str(ofam.get("status") or "open")
        reason = (
            f"status={status}, estimated_gap_ms_per_step={gap:.3f} ({ofam.get('gap_basis')})"
            if isinstance(gap, (int, float))
            else f"status={status}, unpriced ({ofam.get('gap_basis') or 'needs_measurement'})"
        )
        open_or_deferred.append({
            "family": str(ofam.get("family") or "unknown"),
            "status": status,
            "estimated_gap_ms_per_step": round(float(gap), 4) if isinstance(gap, (int, float)) else None,
            "reason": reason,
        })

    closed_names = ", ".join(c["family"] for c in closed[:6]) if closed else "none"
    open_names = (
        ", ".join(o["family"] for o in open_or_deferred[:6])
        if open_or_deferred
        else "none_remaining_in_scope"
    )
    summary = (
        f"closed for measured sub-scope(s) [{closed_names}] "
        f"(n_measured={len(measured)}, window={policy.in_noise_window}/{policy.no_improvement_window}); "
        f"open/deferred sub-scope(s) [{open_names}] (un-closed headroom ranked by gap)"
    )
    enum = ScopeEnumeration(
        closed_subscopes=tuple(closed),
        open_or_deferred_subscopes=tuple(open_or_deferred),
        summary=summary,
    )
    require_valid_scope_enumeration(enum, require_closed_nonempty=bool(closed))
    return enum


def evaluate_plateau(
    records: Sequence[AttemptRecord | Mapping[str, Any]],
    *,
    open_families: Sequence[Mapping[str, Any]] = (),
    policy: PlateauPolicy | None = None,
) -> PlateauEvaluation:
    """Evaluate campaign-level ``PLATEAU_STOP`` strictly over candidate measurements.

    Non-measurement rows (``planner_transient``, ``abstained``, ``refused_*``,
    ``runtime_observed``, etc.) are ignored here; those belong exclusively to
    ``assess_planner_health()`` (``PLANNER_DEGRADED``).
    """
    pol = policy or PlateauPolicy()
    norm = [
        r if isinstance(r, AttemptRecord) else AttemptRecord.from_mapping(r)
        for r in records
    ]
    measured = [r for r in norm if r.status in CANDIDATE_MEASURED_STATUSES]

    in_noise_streak = 0
    max_in_noise = 0
    no_imp_streak = 0
    max_no_imp = 0

    in_noise_win: list[AttemptRecord] = []
    no_imp_win: list[AttemptRecord] = []

    events: list[PlateauEvent] = []
    episode_fired = False
    episode_idx = 0

    kept_count = sum(1 for r in measured if r.status == "kept")
    keep_cand_count = sum(1 for r in measured if r.status == "keep_candidate")
    null_count = sum(1 for r in measured if r.status == "measured_null")
    reg_count = sum(1 for r in measured if r.status == "regression")

    for m_idx, rec in enumerate(measured):
        if _is_keep_reset(rec, pol):
            in_noise_streak = 0
            no_imp_streak = 0
            in_noise_win = []
            no_imp_win = []
            episode_fired = False
            continue

        if _is_in_noise(rec, pol):
            in_noise_streak += 1
            max_in_noise = max(max_in_noise, in_noise_streak)
            in_noise_win = (in_noise_win + [rec])[-pol.in_noise_window :]
        else:
            in_noise_streak = 0
            in_noise_win = []

        if _is_no_improvement(rec, pol):
            no_imp_streak += 1
            max_no_imp = max(max_no_imp, no_imp_streak)
            no_imp_win = (no_imp_win + [rec])[-pol.no_improvement_window :]
        else:
            no_imp_streak = 0
            no_imp_win = []

        if not episode_fired:
            fired_basis: str | None = None
            win_recs: list[AttemptRecord] = []
            streak_len = 0
            if in_noise_streak >= pol.in_noise_window:
                all_have_floor = all(
                    r.noise_floor_pct is not None for r in in_noise_win
                )
                fired_basis = (
                    BASIS_ALL_PARITY
                    if all_have_floor
                    and all(r.status == "measured_null" for r in in_noise_win)
                    else BASIS_CONSECUTIVE_IN_NOISE
                )
                win_recs = list(in_noise_win)
                streak_len = in_noise_streak
            elif no_imp_streak >= pol.no_improvement_window:
                fired_basis = BASIS_WINDOW_NO_IMPROVEMENT
                win_recs = list(no_imp_win)
                streak_len = no_imp_streak

            if fired_basis is not None:
                episode_fired = True
                events.append(
                    PlateauEvent(
                        episode_index=episode_idx,
                        measured_index=m_idx,
                        attempt_id=rec.attempt_id,
                        recorded_at=rec.recorded_at,
                        basis=fired_basis,
                        streak_length=streak_len,
                        window_effects_pct=tuple(r.effect_pct for r in win_recs),
                        window_floors_pct=tuple(r.noise_floor_pct for r in win_recs),
                    )
                )
                episode_idx += 1

    triggered = len(events) > 0
    min_needed = min(pol.in_noise_window, pol.no_improvement_window)
    if len(measured) < min_needed:
        emitted_state = INSUFFICIENT_EVIDENCE
    elif triggered:
        emitted_state = PLATEAU_STOP_OBSERVE if pol.observe_only else PLATEAU_STOP
    else:
        emitted_state = CONTINUE

    # Observe-only guarantee: NEVER stop a run when observe_only=True.
    run_stopped = bool(triggered and not pol.observe_only)
    scope_enum = build_scope_enumeration(measured, open_families, policy=pol)
    if triggered:
        require_valid_scope_enumeration(scope_enum, require_closed_nonempty=True)

    return PlateauEvaluation(
        observe_only=pol.observe_only,
        plateau_stop_triggered=triggered,
        plateau_stop_would_fire=triggered,
        run_stopped=run_stopped,
        emitted_state=emitted_state,
        stop_state=PLATEAU_STOP if triggered else None,
        plateau_basis=events[0].basis if events else None,
        measured_count=len(measured),
        kept_count=kept_count,
        keep_candidate_count=keep_cand_count,
        measured_null_count=null_count,
        regression_count=reg_count,
        max_consecutive_in_noise=max_in_noise,
        max_nonkeep_measured_drought=max_no_imp,
        tail_consecutive_in_noise=in_noise_streak,
        tail_nonkeep_measured_drought=no_imp_streak,
        first_fire=events[0] if events else None,
        episodes_detected=len(events),
        events=tuple(events),
        scope_enumeration=scope_enum,
    )


def load_census_surfaces(
    census_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Load census ``surfaces`` list and GPU achievable ``target_gbps`` from census JSON."""
    path = Path(census_path) if census_path is not None else rt.DEFAULT_CENSUS_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    surfaces = [dict(s) for s in (data.get("surfaces") or ()) if isinstance(s, Mapping)]
    target_gbps = _finite_pos(data.get("target_gbps")) or 1200.0
    return surfaces, target_gbps


def rank_open_families(
    *,
    census_path_key: str | None,
    lane: str | None,
    measured_records: Sequence[AttemptRecord],
    census_surfaces: Sequence[Mapping[str, Any]],
    remaining_gap_ms_est: float | None = None,
    family_closure_failures: int = 3,
) -> list[dict[str, Any]]:
    """Rank open kernel op families descending by estimated gap.

    When ``census_path_key`` matches ``mi210_bandwidth_census.json`` ``surfaces``
    (e.g., ``27b-df2-mi210``, ``flash-next-cpu``, ``a3b-mtp-cpu``, ``a3b-mtp-mi210``),
    rolls up real measured ``saving_ms_per_step`` per family (matching
    ``loop/census_families.py``). For pre-census/retired models or synthetic
    targets, derives families from campaign attempts + canonical backend families
    using an explicitly labeled ``roofline_headroom_proxy``.
    """
    # Summarize campaign evidence per family.
    camp_stats: dict[str, dict[str, int]] = {}
    for rec in measured_records:
        fam = rec.op_family or "unclassified"
        st = camp_stats.setdefault(
            fam, {"attempts": 0, "keeps": 0, "null_or_reg": 0, "trailing_failures": 0}
        )
        st["attempts"] += 1
        if rec.status in ("kept", "keep_candidate"):
            st["keeps"] += 1
            st["trailing_failures"] = 0
        else:
            st["null_or_reg"] += 1
            st["trailing_failures"] += 1

    matched_surfaces = (
        [s for s in census_surfaces if s.get("path") == census_path_key]
        if census_path_key
        else []
    )

    ranked: list[dict[str, Any]] = []
    if matched_surfaces:
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for s in matched_surfaces:
            fam = str(s.get("family") or "unfamilied")
            # A surface with status='ok' and saving_ms_per_step==0 is already at target.
            sv = _finite_num(s.get("saving_ms_per_step"))
            status = str(s.get("status") or "open")
            if status == "ok" and sv is not None and sv <= 0.0:
                continue
            if sv is not None and sv == 0.0 and status == "covered":
                # e.g. drafter-gemm (0.0 ms share, not served / deferred)
                continue
            grouped.setdefault(fam, []).append(s)

        for fam, members in grouped.items():
            savings = [
                float(m["saving_ms_per_step"])
                for m in members
                if _finite_num(m.get("saving_ms_per_step")) is not None
                and float(m["saving_ms_per_step"]) > 0.0
            ]
            gap_ms = round(sum(savings), 4) if savings else None
            c = camp_stats.get(
                fam, {"attempts": 0, "keeps": 0, "null_or_reg": 0, "trailing_failures": 0}
            )
            statuses = {str(m.get("status") or "open") for m in members}
            fam_status = (
                "open"
                if "open" in statuses
                else ("covered_with_headroom" if "covered" in statuses else "needs_measurement")
            )
            ranked.append({
                "family": fam,
                "status": fam_status,
                "estimated_gap_ms_per_step": gap_ms,
                "gap_basis": "census_saving_ms" if gap_ms is not None else "census_needs_measurement",
                "census_path": census_path_key,
                "n_surfaces": len(members),
                "campaign_attempts": c["attempts"],
                "campaign_keeps": c["keeps"],
                "campaign_null_or_reg": c["null_or_reg"],
                "closed_in_campaign": c["trailing_failures"] >= family_closure_failures,
                "ops": [str(m.get("op") or "") for m in members],
            })
    else:
        backend = "gpu" if (lane == "mi210") else "cpu"
        fallback_weights = dict(_FALLBACK_BACKEND_FAMILIES[backend])
        all_fams = set(fallback_weights) | set(camp_stats)
        gap_budget = remaining_gap_ms_est if _finite_pos(remaining_gap_ms_est) else None
        for fam in sorted(all_fams):
            c = camp_stats.get(
                fam, {"attempts": 0, "keeps": 0, "null_or_reg": 0, "trailing_failures": 0}
            )
            closed_local = c["trailing_failures"] >= family_closure_failures
            w = fallback_weights.get(fam, 0.05)
            gap_est = round(gap_budget * w, 4) if gap_budget is not None else None
            ranked.append({
                "family": fam,
                "status": "diminishing_returns_in_campaign" if closed_local else "open",
                "estimated_gap_ms_per_step": gap_est,
                "gap_basis": (
                    "roofline_headroom_proxy"
                    if gap_est is not None
                    else "unpriced_pre_census_family"
                ),
                "census_path": None,
                "n_surfaces": 1,
                "campaign_attempts": c["attempts"],
                "campaign_keeps": c["keeps"],
                "campaign_null_or_reg": c["null_or_reg"],
                "closed_in_campaign": closed_local,
                "ops": [],
            })

    ranked.sort(
        key=lambda r: (
            r["estimated_gap_ms_per_step"] is None,
            -(r["estimated_gap_ms_per_step"] or 0.0),
            r["family"],
        )
    )
    for idx, row in enumerate(ranked, start=1):
        row["rank"] = idx
    return ranked


def _achievable_target_gbps(
    lane: str | None,
    *,
    gpu_target_gbps: float,
    era: str,
) -> tuple[float | None, float | None]:
    """Return ``(achievable_target_gbps, e22_reference_gbps)`` for a canonical lane."""
    if lane == "mi210":
        return gpu_target_gbps, ss.E22_BANDWIDTHS_GBPS["gpu"]
    if lane == "cpu-quarter-24t":
        e22 = ss.E22_BANDWIDTHS_GBPS["cpu-24t"]
        return (e22 if era == E22_ERA_ID else 129.0 * 0.80), e22
    if lane == "cpu-half-48t":
        e22 = ss.E22_BANDWIDTHS_GBPS["cpu-48t"]
        return (e22 if era == E22_ERA_ID else 259.8 * 0.80), e22
    if lane == "cpu-q0q2-72t":
        e22 = round(3.0 * ss.E22_BANDWIDTHS_GBPS["cpu-24t"], 2)
        return (e22 if era == E22_ERA_ID else 387.0 * 0.80), e22
    if lane == "cpu-full-host":
        e22 = ss.E22_BANDWIDTHS_GBPS["cpu-96t-interleave"]
        return (e22 if era == E22_ERA_ID else 520.0 * 0.80), e22
    return None, None


@dataclass(frozen=True)
class TargetSpec:
    """Metadata describing one AutoKernel optimization target for ``STATUS`` reporting."""

    target_id: str
    store_id: str
    model: str
    surface: str
    lane: str
    active_bytes_per_step: float | None = None
    bytes_basis: str = "unknown"
    tokens_per_step: float = 1.0
    speculative_decode: bool = False
    census_path_key: str | None = None
    era: str | None = None


@dataclass(frozen=True)
class TargetStatusBlock:
    """Per-target ``STATUS`` block (``best`` vs ``anchor`` vs ``roofline``, ranked open families,
    ``PLATEAU_STOP`` observe-only verdict, and independent ``PLANNER_DEGRADED`` health)."""

    target: TargetSpec
    era: str
    era_fence_note: str
    anchor: dict[str, Any]
    best: dict[str, Any]
    roofline: dict[str, Any]
    gap_to_roofline: dict[str, Any]
    open_families: tuple[dict[str, Any], ...]
    plateau: PlateauEvaluation
    planner_health: PlannerHealthReport
    status_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": STATUS_BLOCK_SCHEMA,
            "target_id": self.target.target_id,
            "store_id": self.target.store_id,
            "model": self.target.model,
            "surface": self.target.surface,
            "lane": self.target.lane,
            "era": self.era,
            "era_fence_note": self.era_fence_note,
            # Top-level explicit separation & observe-only flags.
            "observe_only": self.plateau.observe_only,
            "run_stopped": self.plateau.run_stopped,
            "plateau_stop_triggered": self.plateau.plateau_stop_triggered,
            "plateau_stop_would_fire": self.plateau.plateau_stop_would_fire,
            "plateau_emitted_state": self.plateau.emitted_state,
            "planner_degraded": self.planner_health.planner_degraded,
            "planner_degraded_state": self.planner_health.degraded_state,
            # Core STATUS block sections.
            "anchor": dict(self.anchor),
            "best": dict(self.best),
            "roofline": dict(self.roofline),
            "gap_to_roofline": dict(self.gap_to_roofline),
            "open_families": [dict(f) for f in self.open_families],
            "plateau": self.plateau.to_dict(),
            "planner_health": self.planner_health.to_dict(),
            "status_text": self.status_text,
        }


def render_status_block(
    *,
    target: TargetSpec,
    era: str,
    anchor: Mapping[str, Any],
    best: Mapping[str, Any],
    roofline: Mapping[str, Any],
    gap: Mapping[str, Any],
    open_families: Sequence[Mapping[str, Any]],
    plateau: PlateauEvaluation,
    planner_health: PlannerHealthReport,
) -> str:
    """Render concise deterministic ``STATUS`` text block per target."""
    a_tok = anchor.get("tok_s_initial")
    b_tok = best.get("tok_s")
    r_tok = roofline.get("roofline_tok_s")
    a_str = f"{a_tok:.2f} tok/s" if isinstance(a_tok, (int, float)) else "n/a"
    b_str = f"{b_tok:.2f} tok/s" if isinstance(b_tok, (int, float)) else "n/a"
    r_str = (
        f"{r_tok:.2f} tok/s ({roofline.get('ceiling_gbps')} GB/s)"
        if isinstance(r_tok, (int, float))
        else f"{roofline.get('ceiling_gbps')} GB/s"
    )
    delta_str = (
        f"{best['cumulative_vs_anchor_pct']:+.2f}%"
        if isinstance(best.get("cumulative_vs_anchor_pct"), (int, float))
        else "n/a"
    )
    util_str = (
        f"{gap['best_utilization_pct']:.1f}% of ceiling (rem {gap['remaining_gap_pct']:.1f}%)"
        if isinstance(gap.get("best_utilization_pct"), (int, float))
        else "n/a"
    )
    top_open = ", ".join(
        f"#{f['rank']} {f['family']}("
        + (
            f"{f['estimated_gap_ms_per_step']:.2f}ms"
            if isinstance(f.get("estimated_gap_ms_per_step"), (int, float))
            else "unpriced"
        )
        + ")"
        for f in open_families[:4]
    ) or "none"

    lines = [
        f"STATUS [{target.target_id}] lane={target.lane} era={era}",
        f"  best={b_str} ({delta_str} vs anchor={a_str}) | roofline={r_str} | util={util_str}",
        (
            f"  plateau={plateau.emitted_state} (triggered={plateau.plateau_stop_triggered}, "
            f"observe_only={plateau.observe_only}, run_stopped={plateau.run_stopped}, "
            f"basis={plateau.plateau_basis or 'none'}, measured={plateau.measured_count}, "
            f"keeps={plateau.kept_count}, max_in_noise={plateau.max_consecutive_in_noise})"
        ),
        (
            f"  planner_health={planner_health.degraded_state} "
            f"(planner_degraded={planner_health.planner_degraded}, "
            f"signals={','.join(planner_health.signals) or 'none'})"
        ),
        f"  open_families(by_gap): {top_open}",
    ]
    return "\n".join(lines)


def build_target_status_block(
    target: TargetSpec,
    records: Sequence[AttemptRecord | Mapping[str, Any]],
    *,
    policy: PlateauPolicy | None = None,
    ceilings: rt.CensusCeilings | None = None,
    census_surfaces: Sequence[Mapping[str, Any]] | None = None,
    gpu_target_gbps: float | None = None,
    planner_records: Sequence[AttemptRecord | Mapping[str, Any]] | None = None,
) -> TargetStatusBlock:
    """Build a complete per-target ``STATUS`` block with independent plateau & planner health.

    ``records`` are the rows belonging to this target. ``planner_records`` optionally
    supplies store-level rows for ``PLANNER_DEGRADED`` when unscoped failures
    (e.g. ``planner_transient`` before surface binding) live at store scope.
    """
    pol = policy or PlateauPolicy()
    ceil = ceilings or rt.load_census_ceilings()
    if census_surfaces is None or gpu_target_gbps is None:
        loaded_surfaces, loaded_gpu_target = load_census_surfaces(ceil.census_path)
        surfaces = census_surfaces if census_surfaces is not None else loaded_surfaces
        gpu_tgt = gpu_target_gbps if gpu_target_gbps is not None else loaded_gpu_target
    else:
        surfaces = census_surfaces
        gpu_tgt = gpu_target_gbps

    norm = [
        r if isinstance(r, AttemptRecord) else AttemptRecord.from_mapping(r)
        for r in records
    ]
    measured = [r for r in norm if r.status in CANDIDATE_MEASURED_STATUSES]

    # Resolve era (Reset Directive 2026-11-29 era fence for CPU timings).
    dates = [r.recorded_at[:10] for r in norm if len(r.recorded_at) >= 10]
    latest_date = max(dates) if dates else ""
    if target.era:
        era = target.era
    elif target.lane == "mi210":
        era = "mi210-hbm2e-1638"
    elif latest_date and latest_date >= E22_ERA_START_DATE:
        era = E22_ERA_ID
    else:
        era = PRE_E22_ERA_ID

    era_fence_note = (
        "Pre-2026-11-29 CPU bandwidth/NUMA timings are fenced from post-2026-11-29 "
        "E22 DDR5-5600 measurements (Reset Directive 2026-11-29); E22 reference carried as metadata."
        if era == PRE_E22_ERA_ID
        else (
            "Post-2026-11-29 E22 DDR5-5600 + DF channel interleave ON era."
            if era == E22_ERA_ID
            else "MI210 HBM2e roofline anchored at census ceiling_gbps (1638.0 GB/s; target 1200.0 GB/s)."
        )
    )

    canonical_lane, ceiling_gbps, ceiling_source = ceil.ceiling_for_lane(target.lane)
    achievable_gbps, e22_ref_gbps = _achievable_target_gbps(
        canonical_lane, gpu_target_gbps=gpu_tgt, era=era
    )

    # Anchor & Best throughput across measured rows.
    anchor_samples = [r.anchor_tok_s for r in measured if r.anchor_tok_s is not None]
    anchor_initial = anchor_samples[0] if anchor_samples else None
    anchor_median = statistics.median(anchor_samples) if anchor_samples else None

    best_rec: AttemptRecord | None = None
    best_tok_s: float | None = None
    best_single_eff: float | None = None
    for r in measured:
        cand_t = r.candidate_tok_s
        if cand_t is not None and (best_tok_s is None or cand_t > best_tok_s):
            best_tok_s = cand_t
            best_rec = r
        if r.effect_pct is not None and (
            best_single_eff is None or r.effect_pct > best_single_eff
        ):
            best_single_eff = r.effect_pct
    # Also consider later improved anchors (after keeps promoted the champion head).
    max_anchor = max(anchor_samples) if anchor_samples else None
    if max_anchor is not None and (best_tok_s is None or max_anchor > best_tok_s):
        best_tok_s = max_anchor

    cum_vs_anchor_pct = (
        round((best_tok_s / anchor_initial - 1.0) * 100.0, 3)
        if best_tok_s is not None and anchor_initial is not None and anchor_initial > 0
        else None
    )

    # Implied bandwidth & roofline tok/s.
    active_b = _finite_pos(target.active_bytes_per_step)
    tps = _finite_pos(target.tokens_per_step) or 1.0

    def _tok_to_gbps(tok_s: float | None) -> float | None:
        if tok_s is None or active_b is None:
            return None
        return (tok_s / tps) * active_b / 1e9

    anchor_gbps = _tok_to_gbps(anchor_initial)
    best_gbps = _tok_to_gbps(best_tok_s)
    roofline_tok_s = (
        (ceiling_gbps * 1e9 / active_b) * tps
        if ceiling_gbps is not None and active_b is not None
        else None
    )
    achievable_tok_s = (
        (achievable_gbps * 1e9 / active_b) * tps
        if achievable_gbps is not None and active_b is not None
        else None
    )

    # Descriptive-only SOL gap-closed S (never a gate input; inherits sol_score contract).
    sol_col: dict[str, Any]
    if (
        best_tok_s is not None
        and anchor_initial is not None
        and achievable_tok_s is not None
        and achievable_tok_s > 0
    ):
        tsol_s = 1.0 / achievable_tok_s
        sol_res = ss.gap_closed(1.0 / best_tok_s, 1.0 / anchor_initial, tsol_s)
        sol_col = {
            "schema": ss.SCHEMA,
            "authority": "descriptive_only",
            "promotion_input": False,
            "tsol_ms": round(tsol_s * 1e3, 4),
            "status": sol_res["status"],
            "S": round(sol_res["S"], 6) if sol_res["S"] is not None else None,
            "reason": sol_res["reason"],
        }
    else:
        sol_col = {
            "schema": ss.SCHEMA,
            "authority": "descriptive_only",
            "promotion_input": False,
            "tsol_ms": None,
            "status": ss.INDETERMINATE,
            "S": None,
            "reason": "missing tok/s or active bytes",
        }

    anchor_util_pct = (
        round(anchor_gbps / ceiling_gbps * 100.0, 2)
        if anchor_gbps is not None and ceiling_gbps is not None
        else None
    )
    best_util_pct = (
        round(best_gbps / ceiling_gbps * 100.0, 2)
        if best_gbps is not None and ceiling_gbps is not None
        else None
    )
    rem_gap_gbps = (
        round(max(0.0, ceiling_gbps - best_gbps), 3)
        if best_gbps is not None and ceiling_gbps is not None
        else None
    )
    rem_gap_pct = (
        round(max(0.0, 100.0 - best_util_pct), 2)
        if best_util_pct is not None
        else None
    )
    headroom_ceil = (
        round(ceiling_gbps / best_gbps, 3)
        if best_gbps is not None and ceiling_gbps is not None and best_gbps > 0
        else None
    )
    headroom_target = (
        round(achievable_gbps / best_gbps, 3)
        if best_gbps is not None and achievable_gbps is not None and best_gbps > 0
        else None
    )

    # Estimated per-step ms gap to achievable roofline for pre-census fallback ranking.
    remaining_gap_ms_est: float | None = None
    if best_tok_s is not None and achievable_tok_s is not None and best_tok_s > 0:
        step_ms_best = (tps / best_tok_s) * 1e3
        step_ms_ach = (tps / achievable_tok_s) * 1e3
        if step_ms_best > step_ms_ach:
            remaining_gap_ms_est = step_ms_best - step_ms_ach

    census_key = target.census_path_key or MODEL_TO_CENSUS_PATH.get(target.model)
    open_fams = rank_open_families(
        census_path_key=census_key,
        lane=canonical_lane or target.lane,
        measured_records=measured,
        census_surfaces=surfaces,
        remaining_gap_ms_est=remaining_gap_ms_est,
        family_closure_failures=pol.family_closure_failures,
    )

    # Evaluate plateau and planner health STRICTLY SEPARATELY.
    plateau_eval = evaluate_plateau(norm, open_families=open_fams, policy=pol)
    health_input = norm if planner_records is None else planner_records
    planner_health = assess_planner_health(health_input, policy=pol)

    anchor_block = {
        "tok_s_initial": round(anchor_initial, 4) if anchor_initial is not None else None,
        "tok_s_median": round(anchor_median, 4) if anchor_median is not None else None,
        "implied_gbps": round(anchor_gbps, 3) if anchor_gbps is not None else None,
        "utilization_pct": anchor_util_pct,
    }
    best_block = {
        "tok_s": round(best_tok_s, 4) if best_tok_s is not None else None,
        "attempt_id": best_rec.attempt_id if best_rec is not None else None,
        "recorded_at": best_rec.recorded_at if best_rec is not None else None,
        "best_single_effect_pct": (
            round(best_single_eff, 4) if best_single_eff is not None else None
        ),
        "cumulative_vs_anchor_pct": cum_vs_anchor_pct,
        "implied_gbps": round(best_gbps, 3) if best_gbps is not None else None,
        "utilization_pct": best_util_pct,
    }
    roofline_block = {
        "lane": canonical_lane or target.lane,
        "ceiling_gbps": ceiling_gbps,
        "ceiling_source": ceiling_source,
        "achievable_target_gbps": achievable_gbps,
        "e22_reference_gbps": e22_ref_gbps,
        "active_gb_per_step": round(active_b / 1e9, 6) if active_b is not None else None,
        "bytes_basis": target.bytes_basis,
        "tokens_per_step": tps,
        "speculative_decode": target.speculative_decode,
        "roofline_tok_s": round(roofline_tok_s, 4) if roofline_tok_s is not None else None,
        "achievable_tok_s": (
            round(achievable_tok_s, 4) if achievable_tok_s is not None else None
        ),
        "sol_gap_closed": sol_col,
    }
    gap_block = {
        "anchor_utilization_pct": anchor_util_pct,
        "best_utilization_pct": best_util_pct,
        "remaining_gap_gbps": rem_gap_gbps,
        "remaining_gap_pct": rem_gap_pct,
        "headroom_multiplier_to_ceiling": headroom_ceil,
        "headroom_multiplier_to_target": headroom_target,
        "specdec_amortization_note": (
            "Speculative decode amortizes weight reads across accepted draft tokens; "
            "tokens_per_step=1.0 is a conservative upper bound on implied bandwidth."
            if target.speculative_decode
            else None
        ),
    }
    status_text = render_status_block(
        target=target,
        era=era,
        anchor=anchor_block,
        best=best_block,
        roofline=roofline_block,
        gap=gap_block,
        open_families=open_fams,
        plateau=plateau_eval,
        planner_health=planner_health,
    )
    return TargetStatusBlock(
        target=target,
        era=era,
        era_fence_note=era_fence_note,
        anchor=anchor_block,
        best=best_block,
        roofline=roofline_block,
        gap_to_roofline=gap_block,
        open_families=tuple(open_fams),
        plateau=plateau_eval,
        planner_health=planner_health,
        status_text=status_text,
    )


def summarize_campaign_blocks(
    blocks: Iterable[TargetStatusBlock],
) -> dict[str, Any]:
    """Roll up target STATUS blocks into a campaign-level observe-only summary."""
    blist = list(blocks)
    plateau_targets = [b.target.target_id for b in blist if b.plateau.plateau_stop_triggered]
    degraded_targets = [
        b.target.target_id for b in blist if b.planner_health.planner_degraded
    ]
    any_stopped = any(b.plateau.run_stopped for b in blist)
    return {
        "schema": SCHEMA,
        "observe_only": all(b.plateau.observe_only for b in blist),
        "any_run_stopped": any_stopped,
        "targets_evaluated": len(blist),
        "plateau_stop_fired_count": len(plateau_targets),
        "plateau_stop_fired_targets": plateau_targets,
        "planner_degraded_count": len(degraded_targets),
        "planner_degraded_targets": degraded_targets,
        "plateau_only_targets": [
            b.target.target_id
            for b in blist
            if b.plateau.plateau_stop_triggered and not b.planner_health.planner_degraded
        ],
        "degraded_only_targets": [
            b.target.target_id
            for b in blist
            if b.planner_health.planner_degraded and not b.plateau.plateau_stop_triggered
        ],
        "both_plateau_and_degraded_targets": [
            b.target.target_id
            for b in blist
            if b.plateau.plateau_stop_triggered and b.planner_health.planner_degraded
        ],
    }


__all__ = [
    "AttemptRecord",
    "BASIS_ALL_PARITY",
    "BASIS_CONSECUTIVE_IN_NOISE",
    "BASIS_WINDOW_NO_IMPROVEMENT",
    "CANDIDATE_MEASURED_STATUSES",
    "CONTINUE",
    "E22_ERA_ID",
    "INSUFFICIENT_EVIDENCE",
    "OBSERVATION_ONLY_STATUSES",
    "PACEVOLVE_PACK_IMPLEMENTED",
    "PLANNER_ABSTAIN_STATUSES",
    "PLANNER_DEGRADED",
    "PLANNER_FAILURE_STATUSES",
    "PLANNER_HEALTHY",
    "PLANNER_REFUSAL_STATUSES",
    "PLANNER_TRANSIENT_STATUSES",
    "PLATEAU_STOP",
    "PLATEAU_STOP_OBSERVE",
    "PRE_E22_ERA_ID",
    "PlannerHealthReport",
    "PlateauEvaluation",
    "PlateauEvent",
    "PlateauPolicy",
    "SCHEMA",
    "STATUS_BLOCK_SCHEMA",
    "ScopeEnumeration",
    "TargetSpec",
    "TargetStatusBlock",
    "assess_planner_health",
    "build_scope_enumeration",
    "build_target_status_block",
    "classify_attempt_family",
    "evaluate_plateau",
    "load_census_surfaces",
    "rank_open_families",
    "render_status_block",
    "require_valid_scope_enumeration",
    "summarize_campaign_blocks",
    "validate_scope_enumeration",
]
