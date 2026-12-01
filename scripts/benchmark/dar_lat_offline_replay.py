#!/usr/bin/env python3
"""DAR-LAT-1 / DAR-LAT-2 Non-Inference Offline Replay Evaluator & Latency-SLO Gate.

Implements the offline simulator and verification slice of DAR-LAT-1, DAR-LAT-2,
and the DAR-LAT-3 decision rule from ``handoffs/active/routing-program.md``:

1. **DAR-LAT-1 admission-ledger snapshot & expected wait**:
   - ``SlotCapacity`` snapshot (``queued``, ``waiting_interactive``,
     ``waiting_background``, ``running``, ``limit``, ``kv_occupancy``,
     ``n_decoded``, ``expected_latency_s``, ``source``, ``basis``).
   - ``parse_slots_payload`` with ``n_decoded`` and ``kv_occupancy`` plus
     ledger/``/slots`` agreement validation.
   - ``compute_expected_wait_s``: free-slot ``W = 0.0``, interactive vs
     background priority queueing, and fail-open ``expected_wait_s = None`` when
     the ledger or latency prior is absent.

2. **DAR-LAT-2 latency prior + topology-hash guard + selection receipt**:
   - ``LatencyPriorRow`` keyed strictly by ``(role, device, topology_hash)``.
   - ``score -= lambda_lat * (T_hat + W) / T_ref`` with
     ``T_hat = L_hat / baseline_tps``.
   - ``lambda_lat == 0.0`` is byte-identical (pinned for A0 incumbent).
   - Missing prior or mismatched ``topology_hash`` / ``device`` fails open with
     term ``0.0`` and explicit ``prior_missing`` / ``prior_stale`` flags.
   - Per-decision ``SelectionReceipt`` capturing score components, admission
     snapshot, saturation guard state, selection role, and final role.

3. **Latency decomposition, Pareto frontier, escalation cost, fail-closed gate**:
   - Exact TTFT (``queue_wait_ms + prefill_ms``), TPOT (``decode_ms / tokens``),
     and E2E (``ttft_ms + decode_ms + escalation_overhead_ms``) distributions
     with ``mean``, ``min``, ``p50``, ``p90``, ``p95``, ``p99``, and ``max``.
   - Every arrival stays in the denominator; failed/timed-out requests count as
     TTFT SLO misses and ``quality_score = 0.0`` (no retries).
   - 2D accuracy-vs-latency Pareto frontier (higher accuracy, lower latency)
     and 2D hypervolume computation.
   - Escalation cost accounting (rate, hops, overhead ms, compute cost) and
     escalation-budget gating.
   - Fail-closed regression gate detecting planted tail-latency regressions,
     SLO drops, quality drops, escalation-budget overruns, and degenerate/empty
     traces.

Zero live inference, zero server launches, zero network calls.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Mapping, Sequence

CONTRACT_VERSION = "epyc.dar_lat_offline_replay.v1"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"

_EPS = 1e-9
_FLOAT_DECIMALS = 6
_LONG_DIGIT_RE = re.compile(r"(?<![0-9a-fA-F])[0-9]{12,19}(?![0-9a-fA-F])")
_LONG_DIGIT_WORD_RE = re.compile(r"\b\d{12,19}\b")
_VIDYA_BELIEF_RE = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)

VALID_OK_STATUSES = frozenset({"ok", "completed", "success"})

# Default role throughput/slot reference priors aligned with stack_priors.yaml.
DEFAULT_ROLE_PRIORS: dict[str, dict[str, Any]] = {
    "frontdoor": {
        "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
        "device": "cpu_96t",
        "slots": 4,
        "baseline_tps": 40.22,
        "l_hat_tokens": 320.0,
        "cost_per_1k_tokens": 0.25,
    },
    "architect_general": {
        "model_id": "qwen3.8-flash-next-ud-iq4_xs",
        "device": "cpu_96t",
        "slots": 1,
        "baseline_tps": 52.7,
        "l_hat_tokens": 480.0,
        "cost_per_1k_tokens": 0.55,
    },
    "architect_critic": {
        "model_id": "qwen3.8-27b-q8_0",
        "device": "mi210",
        "slots": 4,
        "baseline_tps": 47.79,
        "l_hat_tokens": 560.0,
        "cost_per_1k_tokens": 1.0,
    },
    "coder_escalation": {
        "model_id": "qwen3.8-27b-q8_0",
        "device": "mi210",
        "slots": 4,
        "baseline_tps": 47.79,
        "l_hat_tokens": 640.0,
        "cost_per_1k_tokens": 1.0,
    },
}


class ReplayValidationError(ValueError):
    """Raised on malformed trace records or invalid policy configurations."""


class GateStatus(str, Enum):
    """Fail-closed regression gate verdict."""

    PASS = "PASS"
    FAIL = "FAIL"


def _r6(value: float) -> float:
    """Round finite floats to <= 6 decimal places for receipt hygiene."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite float encountered: {value!r}")
    rounded = round(fval, _FLOAT_DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


def _require_finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplayValidationError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ReplayValidationError(f"{name} must be finite and >= 0, got {value!r}")
    return fval


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReplayValidationError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ReplayValidationError(f"{name} must be >= 0, got {value!r}")
    return value


def _to_json_obj(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return _to_json_obj(asdict(obj))
    if isinstance(obj, tuple):
        return [_to_json_obj(x) for x in obj]
    if isinstance(obj, list):
        return [_to_json_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_obj(v) for k, v in obj.items()}
    return obj


def validate_receipt_hygiene(payload: Any) -> list[str]:
    """Verify zero /tmp/, zero 12-19 digit tokens, zero Vidya belief tags, finite floats <=6dp."""
    errors: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                errors.append(f"{path}: non-finite float")
            elif abs(node - round(node, _FLOAT_DECIMALS)) > 1e-12:
                errors.append(f"{path}: float exceeds 6 decimal places ({node})")
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]")

    converted = _to_json_obj(payload)
    walk(converted, "$")
    if any("non-finite float" in err for err in errors):
        return errors
    serialized = json.dumps(converted, sort_keys=True)
    if "/tmp/" in serialized:
        errors.append("contains forbidden '/tmp/' substring")
    long_nums = _LONG_DIGIT_RE.findall(serialized) or _LONG_DIGIT_WORD_RE.findall(serialized)
    if long_nums:
        errors.append(f"contains 12-19 digit token(s): {long_nums[:5]}")
    if _VIDYA_BELIEF_RE.search(serialized):
        errors.append("contains forbidden Vidya belief tag")
    return errors


def linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile for ``q`` in ``[0.0, 1.0]``."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return _r6(float(sorted_vals[0]))
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return _r6(float(sorted_vals[lo]))
    frac = pos - lo
    return _r6(float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac)


def summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    """Compute count, mean, min, p50, p90, p95, p99, max for a finite sequence."""
    if not values:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    svals = sorted(float(v) for v in values)
    mean_v = sum(svals) / len(svals)
    return {
        "count": len(svals),
        "mean": _r6(mean_v),
        "min": _r6(svals[0]),
        "p50": linear_quantile(svals, 0.50),
        "p90": linear_quantile(svals, 0.90),
        "p95": linear_quantile(svals, 0.95),
        "p99": linear_quantile(svals, 0.99),
        "max": _r6(svals[-1]),
    }


# ---------------------------------------------------------------------------
# DAR-LAT-1: Shared SlotCapacity snapshot and expected_wait_s(role)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotCapacity:
    """DAR-LAT-1 admission-ledger snapshot for one role/backend."""

    role: str
    backend_url: str
    queued: int
    waiting_interactive: int
    waiting_background: int
    running: int
    limit: int
    kv_occupancy: float | None = None
    n_decoded: int | None = None
    expected_latency_s: float | None = None
    observed_at_s: float | None = None
    source: str = "admission_ledger"
    basis: str = "admission_ledger"


@dataclass(frozen=True)
class WaitEstimate:
    """DAR-LAT-1 expected queue wait estimate with explicit provenance."""

    expected_wait_s: float | None
    basis: str
    source: str
    snapshot: SlotCapacity | None = None
    stale: bool = False


def parse_slots_payload(
    slots_payload: Sequence[Mapping[str, Any]],
    *,
    role: str,
    backend_url: str,
    queued: int = 0,
    waiting_interactive: int | None = None,
    waiting_background: int = 0,
    expected_latency_s: float | None = None,
    observed_at_s: float | None = None,
) -> SlotCapacity:
    """Parse llama-server ``/slots`` payload into a ``SlotCapacity`` snapshot.

    Extracts ``running`` from ``is_processing``/``state``, ``n_decoded`` across
    active slots, and ``kv_occupancy`` from ``n_ctx`` / ``n_past`` / ``n_cache``
    when available.
    """
    limit = len(slots_payload)
    running = 0
    total_decoded = 0
    kv_ratios: list[float] = []

    for slot in slots_payload:
        is_proc = bool(slot.get("is_processing")) or int(slot.get("state", 0)) > 0
        if is_proc:
            running += 1
        n_dec = slot.get("n_decoded")
        if isinstance(n_dec, int) and not isinstance(n_dec, bool) and n_dec >= 0:
            total_decoded += n_dec
        next_tok = slot.get("next_token")
        if isinstance(next_tok, list) and next_tok and isinstance(next_tok[0], Mapping):
            nd = next_tok[0].get("n_decoded")
            if isinstance(nd, int) and not isinstance(nd, bool) and nd >= 0 and n_dec is None:
                total_decoded += nd
        n_ctx = slot.get("n_ctx")
        n_past = slot.get("n_past", slot.get("n_cache"))
        if (
            isinstance(n_ctx, (int, float))
            and not isinstance(n_ctx, bool)
            and n_ctx > 0
            and isinstance(n_past, (int, float))
            and not isinstance(n_past, bool)
            and n_past >= 0
        ):
            kv_ratios.append(min(1.0, float(n_past) / float(n_ctx)))

    w_int = queued if waiting_interactive is None else waiting_interactive
    total_q = max(queued, w_int + waiting_background)
    kv_occ = _r6(sum(kv_ratios) / len(kv_ratios)) if kv_ratios else None
    return SlotCapacity(
        role=role,
        backend_url=backend_url,
        queued=total_q,
        waiting_interactive=w_int,
        waiting_background=waiting_background,
        running=running,
        limit=limit,
        kv_occupancy=kv_occ,
        n_decoded=total_decoded,
        expected_latency_s=expected_latency_s,
        observed_at_s=observed_at_s,
        source="slots_endpoint",
        basis="slots_parse",
    )


def verify_ledger_slots_agreement(
    ledger_snap: SlotCapacity,
    slots_snap: SlotCapacity,
) -> tuple[bool, list[str]]:
    """Verify DAR-LAT-1 agreement between admission ledger and ``/slots``."""
    mismatches: list[str] = []
    if ledger_snap.role != slots_snap.role:
        mismatches.append(f"role:{ledger_snap.role}!={slots_snap.role}")
    if ledger_snap.limit != slots_snap.limit:
        mismatches.append(f"limit:{ledger_snap.limit}!={slots_snap.limit}")
    if ledger_snap.running != slots_snap.running:
        mismatches.append(f"running:{ledger_snap.running}!={slots_snap.running}")
    return len(mismatches) == 0, mismatches


def compute_expected_wait_s(
    snapshot: SlotCapacity | None,
    priority: str = "interactive",
    *,
    stale_after_s: float | None = None,
    now_s: float | None = None,
) -> WaitEstimate:
    """Compute DAR-LAT-1 ``expected_wait_s`` from a single ``SlotCapacity`` snapshot.

    Rules:
    - Absent snapshot -> ``expected_wait_s=None``, ``basis="absent"`` (fail-open).
    - Free slot (``running < limit`` and ``queued == 0``) -> ``0.0``, ``basis="free_slot"``.
    - Missing/invalid ``expected_latency_s`` -> ``None``, ``basis="no_latency_prior"``.
    - Otherwise ``lat * ((ahead_waiters + in_flight_ahead) / max(1, limit))``.
    """
    if snapshot is None:
        return WaitEstimate(
            expected_wait_s=None,
            basis="absent",
            source="admission_ledger",
            snapshot=None,
            stale=False,
        )

    is_stale = False
    if (
        stale_after_s is not None
        and now_s is not None
        and snapshot.observed_at_s is not None
        and (float(now_s) - float(snapshot.observed_at_s)) > float(stale_after_s)
    ):
        is_stale = True

    if snapshot.limit > 0 and snapshot.running < snapshot.limit and snapshot.queued == 0:
        return WaitEstimate(
            expected_wait_s=0.0,
            basis="free_slot",
            source=snapshot.source,
            snapshot=snapshot,
            stale=is_stale,
        )

    lat = snapshot.expected_latency_s
    if (
        lat is None
        or isinstance(lat, bool)
        or not isinstance(lat, (int, float))
        or not math.isfinite(float(lat))
        or float(lat) < 0.0
    ):
        return WaitEstimate(
            expected_wait_s=None,
            basis="no_latency_prior",
            source=snapshot.source,
            snapshot=snapshot,
            stale=is_stale,
        )

    prio = str(priority or "interactive").strip().lower()
    if prio not in {"interactive", "background"}:
        prio = "interactive"
    ahead_waiters = snapshot.waiting_interactive if prio == "interactive" else snapshot.queued
    effective_limit = max(1, int(snapshot.limit))
    in_flight_ahead = 1 if snapshot.running >= effective_limit else 0
    wait_s = float(lat) * ((ahead_waiters + in_flight_ahead) / float(effective_limit))
    return WaitEstimate(
        expected_wait_s=_r6(max(0.0, wait_s)),
        basis="dar_lat_1_ledger",
        source=snapshot.source,
        snapshot=snapshot,
        stale=is_stale,
    )


# ---------------------------------------------------------------------------
# DAR-LAT-2: Per-(role, device, topology_hash) latency prior & selection receipt
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyPriorRow:
    """DAR-LAT-2 latency prior keyed strictly by ``(role, device, topology_hash)``."""

    role: str
    device: str
    topology_hash: str
    l_hat_tokens: float
    baseline_tps: float
    analysis_id: str = ""
    provenance: str = "stack_priors"

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.role, self.device, self.topology_hash)

    def t_hat_s(self) -> float | None:
        if (
            self.l_hat_tokens <= 0.0
            or self.baseline_tps <= 0.0
            or not math.isfinite(self.l_hat_tokens)
            or not math.isfinite(self.baseline_tps)
        ):
            return None
        return _r6(self.l_hat_tokens / self.baseline_tps)


@dataclass(frozen=True)
class SelectionReceipt:
    """DAR-LAT-2 per-decision selection receipt with provenance & fail-open flags."""

    request_id: str
    arm_id: str
    selection_role: str
    final_role: str
    rerouted: bool
    base_score: float
    lambda_lat: float
    t_ref_s: float
    t_hat_s: float
    expected_wait_s: float
    latency_penalty: float
    adjusted_score: float
    prior_missing: bool
    prior_stale: bool
    wait_missing: bool
    wait_stale: bool
    saturated: bool
    topology_hash: str | None
    device: str | None
    admission_snapshot: SlotCapacity | None = None


def lookup_latency_prior(
    prior_table: Mapping[tuple[str, str, str], LatencyPriorRow],
    *,
    role: str,
    device: str,
    topology_hash: str,
) -> LatencyPriorRow | None:
    """Look up a latency prior strictly by ``(role, device, topology_hash)``."""
    return prior_table.get((role, device, topology_hash))


def evaluate_latency_prior_decision(
    *,
    request_id: str,
    arm_id: str,
    selection_role: str,
    base_score: float,
    prior_row: LatencyPriorRow | None,
    wait_estimate: WaitEstimate | None,
    lambda_lat: float,
    t_ref_s: float,
    live_topology_hash: str | None = None,
    live_device: str | None = None,
    final_role: str | None = None,
    kv_saturation_threshold: float = 0.90,
    include_live_wait: bool = True,
) -> SelectionReceipt:
    """Evaluate ``score -= lambda_lat * (T_hat + W) / T_ref`` with fail-open guards.

    - ``lambda_lat == 0.0`` (arm ``A0``): byte-identical ``adjusted_score == base_score``.
    - Missing prior or invalid ``T_hat`` -> term ``0.0`` + ``prior_missing=True``.
    - Mismatched ``topology_hash`` or ``device`` -> term ``0.0`` + ``prior_stale=True``.
    - Missing/stale ``W`` -> ``W`` term ``0.0`` + ``wait_missing``/``wait_stale``.
    """
    resolved_final_role = final_role or selection_role
    rerouted = resolved_final_role != selection_role
    snap = wait_estimate.snapshot if wait_estimate is not None else None
    saturated = False
    if snap is not None and snap.limit > 0:
        if snap.running >= snap.limit and snap.queued > 0:
            saturated = True
        if snap.kv_occupancy is not None and snap.kv_occupancy >= kv_saturation_threshold:
            saturated = True

    if lambda_lat == 0.0:
        return SelectionReceipt(
            request_id=request_id,
            arm_id=arm_id,
            selection_role=selection_role,
            final_role=resolved_final_role,
            rerouted=rerouted,
            base_score=_r6(base_score),
            lambda_lat=0.0,
            t_ref_s=_r6(t_ref_s),
            t_hat_s=0.0,
            expected_wait_s=0.0,
            latency_penalty=0.0,
            adjusted_score=_r6(base_score),
            prior_missing=prior_row is None,
            prior_stale=False,
            wait_missing=wait_estimate is None or wait_estimate.expected_wait_s is None,
            wait_stale=bool(wait_estimate.stale) if wait_estimate is not None else False,
            saturated=saturated,
            topology_hash=live_topology_hash,
            device=live_device,
            admission_snapshot=snap,
        )

    if t_ref_s <= 0.0 or not math.isfinite(t_ref_s):
        raise ReplayValidationError(f"t_ref_s must be positive finite, got {t_ref_s!r}")

    prior_missing = prior_row is None
    prior_stale = False
    t_hat = 0.0
    if prior_row is not None:
        if live_topology_hash is not None and prior_row.topology_hash != live_topology_hash:
            prior_stale = True
        elif live_device is not None and prior_row.device != live_device:
            prior_stale = True
        else:
            computed_t = prior_row.t_hat_s()
            if computed_t is None:
                prior_missing = True
            else:
                t_hat = computed_t

    wait_missing = False
    wait_stale = False
    w_s = 0.0
    if include_live_wait:
        if wait_estimate is None or wait_estimate.expected_wait_s is None:
            wait_missing = True
        elif wait_estimate.stale:
            wait_stale = True
        else:
            w_s = max(0.0, float(wait_estimate.expected_wait_s))

    if prior_missing or prior_stale:
        # Soft cost fails open: missing/stale prior row contributes term 0.0.
        penalty = 0.0
        adjusted = float(base_score)
    else:
        penalty = float(lambda_lat) * ((t_hat + w_s) / float(t_ref_s))
        adjusted = float(base_score) - penalty

    return SelectionReceipt(
        request_id=request_id,
        arm_id=arm_id,
        selection_role=selection_role,
        final_role=resolved_final_role,
        rerouted=rerouted,
        base_score=_r6(base_score),
        lambda_lat=_r6(lambda_lat),
        t_ref_s=_r6(t_ref_s),
        t_hat_s=_r6(t_hat),
        expected_wait_s=_r6(w_s),
        latency_penalty=_r6(penalty),
        adjusted_score=_r6(adjusted),
        prior_missing=prior_missing,
        prior_stale=prior_stale,
        wait_missing=wait_missing,
        wait_stale=wait_stale,
        saturated=saturated,
        topology_hash=live_topology_hash,
        device=live_device,
        admission_snapshot=snap,
    )


# ---------------------------------------------------------------------------
# Trace Records, Latency Decomposition, Escalation Cost, Pareto Frontier, Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayTraceRecord:
    """Normalized request trace record for offline DAR-LAT replay."""

    request_id: str
    arm_id: str
    suite: str
    load_rho: float
    window_id: str
    selected_role: str
    final_role: str
    escalated: bool
    escalation_hops: int
    status: str
    ok: bool
    quality_score: float
    prompt_tokens: int
    tokens_generated: int
    queue_wait_ms: float
    prefill_ms: float
    ttft_ms: float
    decode_ms: float
    tpot_ms: float
    escalation_overhead_ms: float
    e2e_latency_ms: float
    ttft_budget_ms: float | None = None
    e2e_budget_ms: float | None = None
    escalation_cost_units: float | None = None
    topology_hash: str | None = None
    prior_stale: bool = False
    prior_missing: bool = False


@dataclass(frozen=True)
class ReplayGatePolicy:
    """Fail-closed SLA, regression, Pareto, and escalation-budget policy."""

    default_ttft_budget_ms: float = 1200.0
    default_e2e_budget_ms: float = 8000.0
    min_requests_for_gate: int = 10
    max_failure_rate: float = 0.05
    min_ttft_slo_attainment: float = 0.85
    max_slo_attainment_drop: float = 0.02
    max_accuracy_drop: float = 0.02
    max_p95_ttft_ms: float | None = 1500.0
    max_p99_ttft_ms: float | None = 2500.0
    max_p95_tpot_ms: float | None = 60.0
    max_p99_tpot_ms: float | None = 90.0
    max_p95_e2e_ms: float | None = 9000.0
    max_p99_e2e_ms: float | None = 14000.0
    max_p95_ttft_regression_pct: float = 0.15
    max_p99_ttft_regression_pct: float = 0.20
    max_p95_tpot_regression_pct: float = 0.15
    max_p99_tpot_regression_pct: float = 0.20
    max_p95_e2e_regression_pct: float = 0.15
    max_p99_e2e_regression_pct: float = 0.20
    max_escalation_rate: float = 0.25
    max_escalation_cost_per_request: float | None = 0.45
    max_escalation_overhead_share: float | None = 0.20
    pareto_latency_metric: str = "e2e_p95_ms"
    require_pareto_non_dominated: bool = False
    escalation_hop_cost_units: float = 0.20
    role_cost_per_1k_tokens: Mapping[str, float] = field(
        default_factory=lambda: {
            role: float(info["cost_per_1k_tokens"])
            for role, info in DEFAULT_ROLE_PRIORS.items()
        }
    )


def parse_trace_record(raw: Mapping[str, Any], *, line_no: int = 0) -> ReplayTraceRecord:
    """Validate and normalize a raw JSONL dict into a ``ReplayTraceRecord``."""
    prefix = f"line {line_no}: " if line_no > 0 else ""
    req_id = str(raw.get("request_id") or "").strip()
    if not req_id:
        raise ReplayValidationError(f"{prefix}missing non-empty request_id")
    arm_id = str(raw.get("arm_id") or "").strip()
    if not arm_id:
        raise ReplayValidationError(f"{prefix}missing non-empty arm_id")

    suite = str(raw.get("suite") or "general").strip() or "general"
    window_id = str(raw.get("window_id") or "W1").strip() or "W1"
    load_rho = _require_finite_nonneg(raw.get("load_rho", 1.0), f"{prefix}load_rho")
    if load_rho <= 0.0:
        raise ReplayValidationError(f"{prefix}load_rho must be > 0, got {load_rho}")

    selected_role = str(raw.get("selected_role") or "frontdoor").strip()
    final_role = str(raw.get("final_role") or selected_role).strip()
    status = str(raw.get("status") or "ok").strip().lower()
    ok = status in VALID_OK_STATUSES

    raw_hops = raw.get("escalation_hops")
    if raw_hops is None:
        escalated = bool(raw.get("escalated", final_role != selected_role))
        escalation_hops = 1 if escalated else 0
    else:
        escalation_hops = _require_nonneg_int(raw_hops, f"{prefix}escalation_hops")
        escalated = bool(raw.get("escalated", escalation_hops > 0 or final_role != selected_role))

    # Denominator rule (DAR-LAT-3a): failures count as quality 0.0 and SLO misses.
    if "quality_score" in raw and raw["quality_score"] is not None:
        raw_q = _require_finite_nonneg(raw["quality_score"], f"{prefix}quality_score")
        quality_score = raw_q if ok else 0.0
    elif "correct" in raw and raw["correct"] is not None:
        quality_score = 1.0 if (ok and bool(raw["correct"])) else 0.0
    else:
        raise ReplayValidationError(f"{prefix}missing quality_score or correct")

    prompt_tokens = _require_nonneg_int(raw.get("prompt_tokens", 0), f"{prefix}prompt_tokens")
    tokens_generated = _require_nonneg_int(raw.get("tokens_generated", 0), f"{prefix}tokens_generated")

    queue_wait_ms = _require_finite_nonneg(raw.get("queue_wait_ms", 0.0), f"{prefix}queue_wait_ms")
    if "prefill_ms" in raw and raw["prefill_ms"] is not None:
        prefill_ms = _require_finite_nonneg(raw["prefill_ms"], f"{prefix}prefill_ms")
        ttft_ms = (
            _require_finite_nonneg(raw["ttft_ms"], f"{prefix}ttft_ms")
            if raw.get("ttft_ms") is not None
            else queue_wait_ms + prefill_ms
        )
    elif raw.get("ttft_ms") is not None:
        ttft_ms = _require_finite_nonneg(raw["ttft_ms"], f"{prefix}ttft_ms")
        if ttft_ms + _EPS < queue_wait_ms:
            raise ReplayValidationError(
                f"{prefix}ttft_ms ({ttft_ms}) < queue_wait_ms ({queue_wait_ms})"
            )
        prefill_ms = max(0.0, ttft_ms - queue_wait_ms)
    else:
        raise ReplayValidationError(f"{prefix}must provide prefill_ms or ttft_ms")

    if raw.get("decode_ms") is not None:
        decode_ms = _require_finite_nonneg(raw["decode_ms"], f"{prefix}decode_ms")
        tpot_ms = (decode_ms / tokens_generated) if tokens_generated > 0 else 0.0
    elif raw.get("tpot_ms") is not None:
        tpot_ms = _require_finite_nonneg(raw["tpot_ms"], f"{prefix}tpot_ms")
        decode_ms = tpot_ms * tokens_generated
    else:
        raise ReplayValidationError(f"{prefix}must provide decode_ms or tpot_ms")

    esc_overhead_ms = _require_finite_nonneg(
        raw.get("escalation_overhead_ms", 0.0), f"{prefix}escalation_overhead_ms"
    )
    e2e_calc = ttft_ms + decode_ms + esc_overhead_ms
    if raw.get("e2e_latency_ms") is not None:
        e2e_latency_ms = _require_finite_nonneg(raw["e2e_latency_ms"], f"{prefix}e2e_latency_ms")
    else:
        e2e_latency_ms = e2e_calc

    ttft_budget_ms = (
        _require_finite_nonneg(raw["ttft_budget_ms"], f"{prefix}ttft_budget_ms")
        if raw.get("ttft_budget_ms") is not None
        else None
    )
    e2e_budget_ms = (
        _require_finite_nonneg(raw["e2e_budget_ms"], f"{prefix}e2e_budget_ms")
        if raw.get("e2e_budget_ms") is not None
        else None
    )
    esc_cost_units = (
        _require_finite_nonneg(raw["escalation_cost_units"], f"{prefix}escalation_cost_units")
        if raw.get("escalation_cost_units") is not None
        else None
    )

    return ReplayTraceRecord(
        request_id=req_id,
        arm_id=arm_id,
        suite=suite,
        load_rho=_r6(load_rho),
        window_id=window_id,
        selected_role=selected_role,
        final_role=final_role,
        escalated=escalated,
        escalation_hops=escalation_hops,
        status=status,
        ok=ok,
        quality_score=_r6(quality_score),
        prompt_tokens=prompt_tokens,
        tokens_generated=tokens_generated,
        queue_wait_ms=_r6(queue_wait_ms),
        prefill_ms=_r6(prefill_ms),
        ttft_ms=_r6(ttft_ms),
        decode_ms=_r6(decode_ms),
        tpot_ms=_r6(tpot_ms),
        escalation_overhead_ms=_r6(esc_overhead_ms),
        e2e_latency_ms=_r6(e2e_latency_ms),
        ttft_budget_ms=_r6(ttft_budget_ms) if ttft_budget_ms is not None else None,
        e2e_budget_ms=_r6(e2e_budget_ms) if e2e_budget_ms is not None else None,
        escalation_cost_units=_r6(esc_cost_units) if esc_cost_units is not None else None,
        topology_hash=str(raw["topology_hash"]) if raw.get("topology_hash") is not None else None,
        prior_stale=bool(raw.get("prior_stale", False)),
        prior_missing=bool(raw.get("prior_missing", False)),
    )


def load_trace_jsonl(path: Path) -> list[ReplayTraceRecord]:
    """Load and fail-closed validate a JSONL trace file."""
    if not path.is_file():
        raise ReplayValidationError(f"Trace JSONL file not found: {path}")
    records: list[ReplayTraceRecord] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ReplayValidationError(f"line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise ReplayValidationError(f"line {line_no}: expected JSON object")
        records.append(parse_trace_record(obj, line_no=line_no))
    return records


def _record_escalation_cost(rec: ReplayTraceRecord, policy: ReplayGatePolicy) -> float:
    if rec.escalation_cost_units is not None:
        return rec.escalation_cost_units
    if not rec.escalated and rec.escalation_hops == 0:
        return 0.0
    role_rate = float(policy.role_cost_per_1k_tokens.get(rec.final_role, 1.0))
    tok_cost = ((rec.prompt_tokens + rec.tokens_generated) / 1000.0) * role_rate
    hop_cost = rec.escalation_hops * float(policy.escalation_hop_cost_units)
    return _r6(tok_cost + hop_cost)


def summarize_arm_traces(
    arm_id: str,
    records: Sequence[ReplayTraceRecord],
    policy: ReplayGatePolicy | None = None,
) -> dict[str, Any]:
    """Aggregate TTFT/TPOT/E2E distributions, SLO attainment, quality, and escalation cost."""
    pol = policy or ReplayGatePolicy()
    total = len(records)
    if total == 0:
        return {
            "arm_id": arm_id,
            "total_arrivals": 0,
            "completed_count": 0,
            "failed_count": 0,
            "failure_rate": 1.0,
            "accuracy": 0.0,
            "ttft_slo_attainment": 0.0,
            "e2e_slo_attainment": 0.0,
            "latency_ms": {
                "ttft": summarize_distribution([]),
                "queue_wait": summarize_distribution([]),
                "prefill": summarize_distribution([]),
                "tpot": summarize_distribution([]),
                "decode": summarize_distribution([]),
                "e2e": summarize_distribution([]),
            },
            "escalation": {
                "escalated_count": 0,
                "escalation_rate": 0.0,
                "total_hops": 0,
                "total_overhead_ms": 0.0,
                "mean_overhead_ms": 0.0,
                "conditional_mean_overhead_ms": 0.0,
                "overhead_share_of_e2e": 0.0,
                "total_cost_units": 0.0,
                "mean_cost_units": 0.0,
                "role_transitions": {},
            },
            "prior_flags": {"stale_count": 0, "missing_count": 0},
        }

    completed = sum(1 for r in records if r.ok)
    failed = total - completed
    accuracy = sum(r.quality_score if r.ok else 0.0 for r in records) / total

    ttft_hits = 0
    e2e_hits = 0
    for r in records:
        tb = r.ttft_budget_ms if r.ttft_budget_ms is not None else pol.default_ttft_budget_ms
        eb = r.e2e_budget_ms if r.e2e_budget_ms is not None else pol.default_e2e_budget_ms
        if r.ok and r.ttft_ms <= tb + _EPS:
            ttft_hits += 1
        if r.ok and r.e2e_latency_ms <= eb + _EPS:
            e2e_hits += 1

    ttft_vals = [r.ttft_ms for r in records]
    qwait_vals = [r.queue_wait_ms for r in records]
    prefill_vals = [r.prefill_ms for r in records]
    tpot_vals = [r.tpot_ms for r in records if r.tokens_generated > 0]
    decode_vals = [r.decode_ms for r in records]
    e2e_vals = [r.e2e_latency_ms for r in records]

    esc_records = [r for r in records if r.escalated or r.escalation_hops > 0]
    esc_count = len(esc_records)
    total_hops = sum(r.escalation_hops for r in records)
    total_esc_overhead = sum(r.escalation_overhead_ms for r in records)
    total_e2e = sum(e2e_vals)
    total_esc_cost = sum(_record_escalation_cost(r, pol) for r in records)

    transitions: dict[str, int] = defaultdict(int)
    for r in esc_records:
        transitions[f"{r.selected_role}->{r.final_role}"] += 1

    return {
        "arm_id": arm_id,
        "total_arrivals": total,
        "completed_count": completed,
        "failed_count": failed,
        "failure_rate": _r6(failed / total),
        "accuracy": _r6(accuracy),
        "ttft_slo_attainment": _r6(ttft_hits / total),
        "e2e_slo_attainment": _r6(e2e_hits / total),
        "latency_ms": {
            "ttft": summarize_distribution(ttft_vals),
            "queue_wait": summarize_distribution(qwait_vals),
            "prefill": summarize_distribution(prefill_vals),
            "tpot": summarize_distribution(tpot_vals),
            "decode": summarize_distribution(decode_vals),
            "e2e": summarize_distribution(e2e_vals),
        },
        "escalation": {
            "escalated_count": esc_count,
            "escalation_rate": _r6(esc_count / total),
            "total_hops": total_hops,
            "total_overhead_ms": _r6(total_esc_overhead),
            "mean_overhead_ms": _r6(total_esc_overhead / total),
            "conditional_mean_overhead_ms": _r6(total_esc_overhead / esc_count) if esc_count > 0 else 0.0,
            "overhead_share_of_e2e": _r6(total_esc_overhead / total_e2e) if total_e2e > 0.0 else 0.0,
            "total_cost_units": _r6(total_esc_cost),
            "mean_cost_units": _r6(total_esc_cost / total),
            "role_transitions": dict(sorted(transitions.items())),
        },
        "prior_flags": {
            "stale_count": sum(1 for r in records if r.prior_stale),
            "missing_count": sum(1 for r in records if r.prior_missing),
        },
    }


_PARETO_METRIC_PATHS: dict[str, tuple[str, str]] = {
    "ttft_p50_ms": ("ttft", "p50"),
    "ttft_p95_ms": ("ttft", "p95"),
    "ttft_p99_ms": ("ttft", "p99"),
    "ttft_mean_ms": ("ttft", "mean"),
    "tpot_p50_ms": ("tpot", "p50"),
    "tpot_p95_ms": ("tpot", "p95"),
    "tpot_p99_ms": ("tpot", "p99"),
    "e2e_mean_ms": ("e2e", "mean"),
    "e2e_p50_ms": ("e2e", "p50"),
    "e2e_p95_ms": ("e2e", "p95"),
    "e2e_p99_ms": ("e2e", "p99"),
}


def _extract_arm_latency(summary: Mapping[str, Any], metric_key: str) -> float:
    if metric_key not in _PARETO_METRIC_PATHS:
        raise ReplayValidationError(f"Unsupported pareto_latency_metric: {metric_key!r}")
    group, stat = _PARETO_METRIC_PATHS[metric_key]
    val = summary.get("latency_ms", {}).get(group, {}).get(stat)
    if val is None:
        raise ReplayValidationError(f"Latency metric {metric_key!r} is None for arm {summary.get('arm_id')}")
    return float(val)


def compute_pareto_frontier(
    arm_summaries: Sequence[Mapping[str, Any]],
    *,
    latency_metric: str = "e2e_p95_ms",
) -> dict[str, Any]:
    """Compute 2D accuracy-vs-latency Pareto frontier (higher accuracy, lower latency)."""
    valid_arms = [s for s in arm_summaries if int(s.get("total_arrivals", 0)) > 0]
    if not valid_arms:
        return {
            "latency_metric": latency_metric,
            "frontier_arms": [],
            "points": [],
            "hypervolume_2d": 0.0,
            "reference_point": {"accuracy": 0.0, "latency_ms": 0.0},
        }

    pts = [
        {
            "arm_id": str(s["arm_id"]),
            "accuracy": _r6(float(s["accuracy"])),
            "latency_ms": _r6(_extract_arm_latency(s, latency_metric)),
            "ttft_p95_ms": s["latency_ms"]["ttft"]["p95"],
            "e2e_p95_ms": s["latency_ms"]["e2e"]["p95"],
            "ttft_slo_attainment": s["ttft_slo_attainment"],
            "escalation_rate": s["escalation"]["escalation_rate"],
        }
        for s in valid_arms
    ]

    dominated_by: dict[str, list[str]] = {p["arm_id"]: [] for p in pts}
    dominates: dict[str, list[str]] = {p["arm_id"]: [] for p in pts}

    for i, a in enumerate(pts):
        for j, b in enumerate(pts):
            if i == j:
                continue
            no_worse = (
                a["accuracy"] >= b["accuracy"] - _EPS
                and a["latency_ms"] <= b["latency_ms"] + _EPS
            )
            strictly_better = (
                a["accuracy"] > b["accuracy"] + _EPS
                or a["latency_ms"] < b["latency_ms"] - _EPS
            )
            if no_worse and strictly_better:
                dominated_by[b["arm_id"]].append(a["arm_id"])
                dominates[a["arm_id"]].append(b["arm_id"])

    enriched: list[dict[str, Any]] = []
    frontier_pts: list[dict[str, Any]] = []
    for p in pts:
        dom_by = sorted(dominated_by[p["arm_id"]])
        doms = sorted(dominates[p["arm_id"]])
        is_opt = len(dom_by) == 0
        row = {
            **p,
            "is_pareto_optimal": is_opt,
            "dominated_by": dom_by,
            "dominates": doms,
        }
        enriched.append(row)
        if is_opt:
            frontier_pts.append(row)

    frontier_pts.sort(key=lambda r: (r["latency_ms"], -r["accuracy"], r["arm_id"]))
    enriched.sort(key=lambda r: (not r["is_pareto_optimal"], r["latency_ms"], -r["accuracy"], r["arm_id"]))

    # Exact 2D hypervolume wrt reference point (accuracy=0.0, latency=max_lat * 1.1)
    max_lat = max(p["latency_ms"] for p in pts)
    ref_lat = _r6(max(1.0, max_lat * 1.10))
    hv = 0.0
    prev_acc = 0.0
    # Traverse frontier ordered by latency ascending (non-decreasing accuracy).
    for fp in frontier_pts:
        acc = max(prev_acc, fp["accuracy"])
        if acc > prev_acc and fp["latency_ms"] < ref_lat:
            hv += (acc - prev_acc) * (ref_lat - fp["latency_ms"])
            prev_acc = acc

    return {
        "latency_metric": latency_metric,
        "frontier_arms": [fp["arm_id"] for fp in frontier_pts],
        "points": enriched,
        "hypervolume_2d": _r6(hv),
        "reference_point": {"accuracy": 0.0, "latency_ms": ref_lat},
    }


def _check_upper(
    checks: list[dict[str, Any]],
    name: str,
    actual: float | None,
    limit: float | None,
) -> None:
    if limit is None:
        return
    if actual is None:
        checks.append({"check": name, "passed": False, "actual": None, "limit": _r6(limit), "reason": "missing_metric"})
        return
    passed = actual <= limit + _EPS
    checks.append(
        {
            "check": name,
            "passed": passed,
            "actual": _r6(actual),
            "limit": _r6(limit),
            "reason": "ok" if passed else f"exceeded_limit:{_r6(actual)}>{_r6(limit)}",
        }
    )


def _check_lower(
    checks: list[dict[str, Any]],
    name: str,
    actual: float | None,
    minimum: float | None,
) -> None:
    if minimum is None:
        return
    if actual is None:
        checks.append({"check": name, "passed": False, "actual": None, "limit": _r6(minimum), "reason": "missing_metric"})
        return
    passed = actual + _EPS >= minimum
    checks.append(
        {
            "check": name,
            "passed": passed,
            "actual": _r6(actual),
            "limit": _r6(minimum),
            "reason": "ok" if passed else f"below_floor:{_r6(actual)}<{_r6(minimum)}",
        }
    )


def evaluate_regression_gate(
    *,
    candidate_summary: Mapping[str, Any],
    baseline_summary: Mapping[str, Any] | None = None,
    pareto_result: Mapping[str, Any] | None = None,
    policy: ReplayGatePolicy | None = None,
) -> dict[str, Any]:
    """Fail-closed regression & latency-SLO gate."""
    pol = policy or ReplayGatePolicy()
    checks: list[dict[str, Any]] = []

    cand_n = int(candidate_summary.get("total_arrivals", 0))
    if cand_n <= 0:
        return {
            "verdict": GateStatus.FAIL.value,
            "fail_closed_reason": "DEGENERATE_EMPTY_CANDIDATE_TRACE",
            "checks": [
                {
                    "check": "candidate_non_empty",
                    "passed": False,
                    "actual": cand_n,
                    "limit": pol.min_requests_for_gate,
                    "reason": "empty_trace",
                }
            ],
            "failed_checks": ["candidate_non_empty"],
        }

    if cand_n < pol.min_requests_for_gate:
        checks.append(
            {
                "check": "candidate_min_requests",
                "passed": False,
                "actual": cand_n,
                "limit": pol.min_requests_for_gate,
                "reason": "insufficient_sample_size",
            }
        )
    else:
        checks.append(
            {
                "check": "candidate_min_requests",
                "passed": True,
                "actual": cand_n,
                "limit": pol.min_requests_for_gate,
                "reason": "ok",
            }
        )

    clat = candidate_summary["latency_ms"]
    cesc = candidate_summary["escalation"]

    _check_upper(checks, "failure_rate", candidate_summary["failure_rate"], pol.max_failure_rate)
    _check_lower(checks, "ttft_slo_attainment", candidate_summary["ttft_slo_attainment"], pol.min_ttft_slo_attainment)
    _check_upper(checks, "ttft_p95_ms", clat["ttft"]["p95"], pol.max_p95_ttft_ms)
    _check_upper(checks, "ttft_p99_ms", clat["ttft"]["p99"], pol.max_p99_ttft_ms)
    _check_upper(checks, "tpot_p95_ms", clat["tpot"]["p95"], pol.max_p95_tpot_ms)
    _check_upper(checks, "tpot_p99_ms", clat["tpot"]["p99"], pol.max_p99_tpot_ms)
    _check_upper(checks, "e2e_p95_ms", clat["e2e"]["p95"], pol.max_p95_e2e_ms)
    _check_upper(checks, "e2e_p99_ms", clat["e2e"]["p99"], pol.max_p99_e2e_ms)

    _check_upper(checks, "escalation_rate", cesc["escalation_rate"], pol.max_escalation_rate)
    _check_upper(
        checks,
        "escalation_cost_per_request",
        cesc["mean_cost_units"],
        pol.max_escalation_cost_per_request,
    )
    _check_upper(
        checks,
        "escalation_overhead_share",
        cesc["overhead_share_of_e2e"],
        pol.max_escalation_overhead_share,
    )

    if baseline_summary is not None:
        base_n = int(baseline_summary.get("total_arrivals", 0))
        if base_n <= 0:
            checks.append(
                {
                    "check": "baseline_non_empty",
                    "passed": False,
                    "actual": base_n,
                    "limit": pol.min_requests_for_gate,
                    "reason": "empty_baseline_trace",
                }
            )
        else:
            blat = baseline_summary["latency_ms"]
            rel_pairs = [
                ("ttft_p95_regression_pct", clat["ttft"]["p95"], blat["ttft"]["p95"], pol.max_p95_ttft_regression_pct),
                ("ttft_p99_regression_pct", clat["ttft"]["p99"], blat["ttft"]["p99"], pol.max_p99_ttft_regression_pct),
                ("tpot_p95_regression_pct", clat["tpot"]["p95"], blat["tpot"]["p95"], pol.max_p95_tpot_regression_pct),
                ("tpot_p99_regression_pct", clat["tpot"]["p99"], blat["tpot"]["p99"], pol.max_p99_tpot_regression_pct),
                ("e2e_p95_regression_pct", clat["e2e"]["p95"], blat["e2e"]["p95"], pol.max_p95_e2e_regression_pct),
                ("e2e_p99_regression_pct", clat["e2e"]["p99"], blat["e2e"]["p99"], pol.max_p99_e2e_regression_pct),
            ]
            for cname, cval, bval, max_reg in rel_pairs:
                if cval is None or bval is None or float(bval) <= 0.0:
                    checks.append(
                        {
                            "check": cname,
                            "passed": False,
                            "actual": None,
                            "limit": _r6(max_reg),
                            "reason": "missing_or_zero_baseline",
                        }
                    )
                else:
                    reg = (float(cval) / float(bval)) - 1.0
                    _check_upper(checks, cname, reg, max_reg)

            acc_delta = float(candidate_summary["accuracy"]) - float(baseline_summary["accuracy"])
            _check_lower(checks, "accuracy_delta_vs_baseline", acc_delta, -pol.max_accuracy_drop)
            slo_delta = float(candidate_summary["ttft_slo_attainment"]) - float(
                baseline_summary["ttft_slo_attainment"]
            )
            _check_lower(
                checks,
                "ttft_slo_attainment_delta_vs_baseline",
                slo_delta,
                -pol.max_slo_attainment_drop,
            )

    if pol.require_pareto_non_dominated and pareto_result is not None:
        cand_id = str(candidate_summary["arm_id"])
        pt = next((p for p in pareto_result.get("points", []) if p["arm_id"] == cand_id), None)
        is_opt = bool(pt and pt.get("is_pareto_optimal"))
        checks.append(
            {
                "check": "pareto_non_dominated",
                "passed": is_opt,
                "actual": 1.0 if is_opt else 0.0,
                "limit": 1.0,
                "reason": "ok" if is_opt else f"dominated_by:{pt.get('dominated_by') if pt else 'absent'}",
            }
        )

    failed_checks = [c["check"] for c in checks if not c["passed"]]
    verdict = GateStatus.PASS if not failed_checks else GateStatus.FAIL
    return {
        "verdict": verdict.value,
        "fail_closed_reason": failed_checks[0] if failed_checks else None,
        "checks": checks,
        "failed_checks": failed_checks,
    }


def evaluate_load_sweep_decision(
    *,
    w1_points: Sequence[Mapping[str, Any]],
    w2_holdout_125: Mapping[str, Any] | None,
    floor_f: float,
    max_quality_drop: float = 0.02,
) -> dict[str, Any]:
    """Evaluate DAR-LAT-3 load-sweep adoption rule (ADOPT vs BOUNDED-NULL-1).

    Each point in ``w1_points`` provides: ``rho``, ``slo_cand``, ``slo_base``,
    ``quality_cand``, ``quality_base``.
    Adoption requires:
    1. ``slo_cand - slo_base > floor_f`` at >= 2 saturating ``rho >= 1.0`` points.
    2. Reproduces at ``rho == 1.25`` in holdout ``W2`` (``slo_cand - slo_base > floor_f``).
    3. Quality non-inferiority across all points (``quality_cand - quality_base >= -max_quality_drop``).
    4. No ``rho < 1.0`` point degrades by more than ``floor_f``.
    """
    sat_wins = [
        float(p["rho"])
        for p in w1_points
        if float(p["rho"]) >= 1.0 - _EPS and (float(p["slo_cand"]) - float(p["slo_base"])) > floor_f + _EPS
    ]
    undersat_reg = [
        float(p["rho"])
        for p in w1_points
        if float(p["rho"]) < 1.0 - _EPS and (float(p["slo_base"]) - float(p["slo_cand"])) > floor_f + _EPS
    ]
    quality_fail = [
        float(p["rho"])
        for p in w1_points
        if (float(p["quality_cand"]) - float(p["quality_base"])) < -max_quality_drop - _EPS
    ]
    w2_reproduced = False
    if w2_holdout_125 is not None:
        w2_delta = float(w2_holdout_125["slo_cand"]) - float(w2_holdout_125["slo_base"])
        w2_q_delta = float(w2_holdout_125["quality_cand"]) - float(w2_holdout_125["quality_base"])
        w2_reproduced = (w2_delta > floor_f + _EPS) and (w2_q_delta >= -max_quality_drop - _EPS)

    adopt = (
        len(sat_wins) >= 2
        and w2_reproduced
        and len(undersat_reg) == 0
        and len(quality_fail) == 0
    )
    return {
        "decision": "ADOPT" if adopt else "BOUNDED-NULL-1",
        "saturating_win_rhos": sat_wins,
        "w2_holdout_reproduced": w2_reproduced,
        "undersaturated_regressions": undersat_reg,
        "quality_failures": quality_fail,
        "floor_f": _r6(floor_f),
    }


def replay_records(
    records: Sequence[ReplayTraceRecord],
    *,
    baseline_arm: str | None = None,
    candidate_arm: str | None = None,
    policy: ReplayGatePolicy | None = None,
) -> dict[str, Any]:
    """Run full multi-arm DAR-LAT offline replay, Pareto analysis, and regression gate."""
    pol = policy or ReplayGatePolicy()
    if not records:
        empty_summary = summarize_arm_traces(candidate_arm or "candidate", [], pol)
        gate = evaluate_regression_gate(candidate_summary=empty_summary, policy=pol)
        return {
            "schema_version": CONTRACT_VERSION,
            "era": ERA_ID,
            "total_records": 0,
            "arms": {},
            "pareto": compute_pareto_frontier([], latency_metric=pol.pareto_latency_metric),
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
            "gate": gate,
        }

    by_arm: dict[str, list[ReplayTraceRecord]] = defaultdict(list)
    for rec in records:
        by_arm[rec.arm_id].append(rec)

    arm_summaries = {
        arm: summarize_arm_traces(arm, arm_recs, pol)
        for arm, arm_recs in sorted(by_arm.items())
    }
    pareto = compute_pareto_frontier(
        list(arm_summaries.values()),
        latency_metric=pol.pareto_latency_metric,
    )

    arm_names = sorted(arm_summaries.keys())
    resolved_cand = candidate_arm
    resolved_base = baseline_arm
    if resolved_cand is None:
        resolved_cand = "A2" if "A2" in arm_summaries else arm_names[-1]
    if resolved_base is None:
        if "A0" in arm_summaries and resolved_cand != "A0":
            resolved_base = "A0"
        elif len(arm_names) >= 2:
            others = [a for a in arm_names if a != resolved_cand]
            resolved_base = others[0] if others else None

    cand_sum = arm_summaries.get(
        resolved_cand, summarize_arm_traces(resolved_cand, [], pol)
    )
    base_sum = (
        arm_summaries.get(resolved_base, summarize_arm_traces(resolved_base, [], pol))
        if resolved_base is not None
        else None
    )
    gate = evaluate_regression_gate(
        candidate_summary=cand_sum,
        baseline_summary=base_sum,
        pareto_result=pareto,
        policy=pol,
    )
    return {
        "schema_version": CONTRACT_VERSION,
        "era": ERA_ID,
        "total_records": len(records),
        "arms": arm_summaries,
        "pareto": pareto,
        "baseline_arm": resolved_base,
        "candidate_arm": resolved_cand,
        "gate": gate,
    }


# ---------------------------------------------------------------------------
# Deterministic Synthetic Workload & Offline Self-Test
# ---------------------------------------------------------------------------


def generate_synthetic_load_traces(
    *,
    seed: int = 42,
    n_per_arm: int = 40,
    include_heavy_escalator: bool = True,
) -> list[ReplayTraceRecord]:
    """Generate deterministic synthetic traces comparing A0, A1, A2 (and optional dominated arm)."""
    rng = random.Random(seed)
    records: list[ReplayTraceRecord] = []

    arm_specs = [
        # (arm_id, queue_base, queue_jitter, esc_prob, quality_base, tpot_base)
        ("A0", 380.0, 220.0, 0.22, 0.775, 22.0),
        ("A1", 210.0, 110.0, 0.14, 0.800, 21.0),
        ("A2", 110.0, 65.0, 0.10, 0.825, 20.0),
    ]
    if include_heavy_escalator:
        arm_specs.append(("HEAVY_ESC", 340.0, 180.0, 0.65, 0.810, 28.0))

    for arm_id, q_base, q_jit, esc_prob, q_base_acc, tpot_base in arm_specs:
        for idx in range(n_per_arm):
            rho = (0.8, 1.0, 1.25, 1.6)[idx % 4]
            prompt_tokens = 256 + (idx % 5) * 128
            tokens_gen = 64 + (idx % 4) * 32
            escalated = rng.random() < esc_prob
            sel_role = "frontdoor"
            fin_role = "architect_critic" if escalated else "frontdoor"
            queue_wait_ms = max(0.0, (q_base * (rho / 1.25)) + rng.uniform(-0.3, 1.0) * q_jit)
            prefill_ms = 85.0 + 0.15 * prompt_tokens + rng.uniform(0.0, 35.0)
            ttft_ms = queue_wait_ms + prefill_ms
            tpot_ms = tpot_base + rng.uniform(-1.5, 4.5)
            decode_ms = tpot_ms * tokens_gen
            esc_overhead_ms = (140.0 + rng.uniform(0.0, 60.0)) if escalated else 0.0
            e2e_ms = ttft_ms + decode_ms + esc_overhead_ms
            # A0 suffers occasional saturation timeout at rho=1.6
            ok = not (arm_id == "A0" and rho >= 1.6 and idx % 10 == 3)
            correct = ok and (rng.random() < (q_base_acc + (0.04 if escalated else 0.0)))
            records.append(
                parse_trace_record(
                    {
                        "request_id": f"{arm_id}_req_{idx:03d}",
                        "arm_id": arm_id,
                        "suite": "mmlu_pro" if idx % 2 == 0 else "gpqa",
                        "load_rho": rho,
                        "window_id": "W1",
                        "selected_role": sel_role,
                        "final_role": fin_role,
                        "escalated": escalated,
                        "escalation_hops": 1 if escalated else 0,
                        "status": "ok" if ok else "timeout",
                        "quality_score": 1.0 if correct else 0.0,
                        "prompt_tokens": prompt_tokens,
                        "tokens_generated": tokens_gen,
                        "queue_wait_ms": _r6(queue_wait_ms),
                        "prefill_ms": _r6(prefill_ms),
                        "ttft_ms": _r6(ttft_ms),
                        "decode_ms": _r6(decode_ms),
                        "tpot_ms": _r6(tpot_ms),
                        "escalation_overhead_ms": _r6(esc_overhead_ms),
                        "e2e_latency_ms": _r6(e2e_ms),
                        "ttft_budget_ms": 950.0,
                        "e2e_budget_ms": 6000.0,
                        "topology_hash": "topo_e22_v10_96t",
                    }
                )
            )
    return records


def run_self_test() -> dict[str, Any]:
    """Run comprehensive deterministic DAR-LAT-1 / DAR-LAT-2 / DAR-LAT-3 self-test."""
    # 1. DAR-LAT-1 SlotCapacity + /slots agreement + expected_wait_s
    slots_payload = [
        {"id": 0, "is_processing": True, "n_decoded": 120, "n_ctx": 8192, "n_past": 4096},
        {"id": 1, "is_processing": True, "n_decoded": 80, "n_ctx": 8192, "n_past": 2048},
    ]
    slots_snap = parse_slots_payload(
        slots_payload,
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=3,
        waiting_interactive=2,
        waiting_background=1,
        expected_latency_s=4.0,
        observed_at_s=100.0,
    )
    ledger_snap = SlotCapacity(
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=3,
        waiting_interactive=2,
        waiting_background=1,
        running=2,
        limit=2,
        kv_occupancy=slots_snap.kv_occupancy,
        n_decoded=slots_snap.n_decoded,
        expected_latency_s=4.0,
        observed_at_s=100.0,
    )
    agreed, mismatches = verify_ledger_slots_agreement(ledger_snap, slots_snap)
    assert agreed and not mismatches, f"Ledger/slots mismatch: {mismatches}"

    free_snap = SlotCapacity(
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=0,
        waiting_interactive=0,
        waiting_background=0,
        running=1,
        limit=4,
        expected_latency_s=4.0,
    )
    w_free = compute_expected_wait_s(free_snap)
    w_inter = compute_expected_wait_s(ledger_snap, priority="interactive", stale_after_s=15.0, now_s=102.0)
    w_bg = compute_expected_wait_s(ledger_snap, priority="background", stale_after_s=15.0, now_s=102.0)
    w_absent = compute_expected_wait_s(None)
    assert w_free.expected_wait_s == 0.0 and w_free.basis == "free_slot"
    assert w_inter.expected_wait_s == 6.0  # (2 + 1) / 2 * 4.0
    assert w_bg.expected_wait_s == 8.0     # (3 + 1) / 2 * 4.0
    assert w_absent.expected_wait_s is None and w_absent.basis == "absent"

    # 2. DAR-LAT-2 prior table keyed by (role, device, topology_hash) + fail-open guards
    prior_table = {
        ("frontdoor", "cpu_96t", "topo_e22_v10_96t"): LatencyPriorRow(
            role="frontdoor",
            device="cpu_96t",
            topology_hash="topo_e22_v10_96t",
            l_hat_tokens=320.0,
            baseline_tps=40.0,
            analysis_id="dar_lat_self_test_v1",
        ),
        ("architect_critic", "mi210", "topo_e22_v10_96t"): LatencyPriorRow(
            role="architect_critic",
            device="mi210",
            topology_hash="topo_e22_v10_96t",
            l_hat_tokens=560.0,
            baseline_tps=47.79,
            analysis_id="dar_lat_self_test_v1",
        ),
    }
    p_fd = lookup_latency_prior(
        prior_table, role="frontdoor", device="cpu_96t", topology_hash="topo_e22_v10_96t"
    )
    r_a0 = evaluate_latency_prior_decision(
        request_id="sel_001",
        arm_id="A0",
        selection_role="frontdoor",
        base_score=0.85,
        prior_row=p_fd,
        wait_estimate=w_inter,
        lambda_lat=0.0,
        t_ref_s=10.0,
        live_topology_hash="topo_e22_v10_96t",
        live_device="cpu_96t",
    )
    r_a1 = evaluate_latency_prior_decision(
        request_id="sel_001",
        arm_id="A1",
        selection_role="frontdoor",
        base_score=0.85,
        prior_row=p_fd,
        wait_estimate=w_inter,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_e22_v10_96t",
        live_device="cpu_96t",
        include_live_wait=False,
    )
    r_a2 = evaluate_latency_prior_decision(
        request_id="sel_001",
        arm_id="A2",
        selection_role="frontdoor",
        base_score=0.85,
        prior_row=p_fd,
        wait_estimate=w_inter,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_e22_v10_96t",
        live_device="cpu_96t",
        include_live_wait=True,
    )
    r_stale = evaluate_latency_prior_decision(
        request_id="sel_002",
        arm_id="A2",
        selection_role="frontdoor",
        base_score=0.85,
        prior_row=p_fd,
        wait_estimate=w_inter,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_changed_stack_v11",
        live_device="cpu_96t",
    )
    r_missing = evaluate_latency_prior_decision(
        request_id="sel_003",
        arm_id="A2",
        selection_role="unknown_role",
        base_score=0.85,
        prior_row=None,
        wait_estimate=w_absent,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_e22_v10_96t",
        live_device="cpu_96t",
    )
    assert r_a0.adjusted_score == 0.85 and r_a0.latency_penalty == 0.0
    assert r_a1.t_hat_s == 8.0 and r_a1.latency_penalty == 0.08
    assert r_a2.t_hat_s == 8.0 and r_a2.expected_wait_s == 6.0 and r_a2.latency_penalty == 0.14
    assert r_stale.prior_stale is True and r_stale.latency_penalty == 0.0 and r_stale.adjusted_score == 0.85
    assert r_missing.prior_missing is True and r_missing.wait_missing is True and r_missing.latency_penalty == 0.0

    # 3. Synthetic multi-arm replay (A0, A1, A2, HEAVY_ESC)
    traces = generate_synthetic_load_traces(seed=42, n_per_arm=40, include_heavy_escalator=True)
    replay = replay_records(traces, baseline_arm="A0", candidate_arm="A2")
    assert replay["gate"]["verdict"] == GateStatus.PASS.value
    assert "A2" in replay["pareto"]["frontier_arms"]
    assert "HEAVY_ESC" not in replay["pareto"]["frontier_arms"]

    # 4. Negative guards (escalation budget, planted latency regression, degenerate empty trace)
    heavy_gate = evaluate_regression_gate(
        candidate_summary=replay["arms"]["HEAVY_ESC"],
        baseline_summary=replay["arms"]["A0"],
        pareto_result=replay["pareto"],
    )
    assert heavy_gate["verdict"] == GateStatus.FAIL.value
    assert "escalation_rate" in heavy_gate["failed_checks"]

    planted_reg = [
        parse_trace_record(
            {
                **asdict(r),
                "arm_id": "A2_REGRESSED",
                "queue_wait_ms": r.queue_wait_ms * 2.5 + 400.0,
                "ttft_ms": r.ttft_ms * 2.5 + 400.0,
                "e2e_latency_ms": r.e2e_latency_ms * 1.8 + 400.0,
            }
        )
        for r in traces
        if r.arm_id == "A2"
    ]
    reg_replay = replay_records(
        [r for r in traces if r.arm_id == "A0"] + planted_reg,
        baseline_arm="A0",
        candidate_arm="A2_REGRESSED",
    )
    assert reg_replay["gate"]["verdict"] == GateStatus.FAIL.value
    assert "ttft_p95_regression_pct" in reg_replay["gate"]["failed_checks"]

    empty_replay = replay_records([], baseline_arm="A0", candidate_arm="A2")
    assert empty_replay["gate"]["verdict"] == GateStatus.FAIL.value
    assert empty_replay["gate"]["fail_closed_reason"] == "DEGENERATE_EMPTY_CANDIDATE_TRACE"

    # 5. DAR-LAT-3 load-sweep ADOPT vs BOUNDED-NULL-1 check
    adopt_decision = evaluate_load_sweep_decision(
        w1_points=[
            {"rho": 0.5, "slo_cand": 0.98, "slo_base": 0.98, "quality_cand": 0.82, "quality_base": 0.82},
            {"rho": 0.8, "slo_cand": 0.96, "slo_base": 0.95, "quality_cand": 0.82, "quality_base": 0.82},
            {"rho": 1.0, "slo_cand": 0.92, "slo_base": 0.84, "quality_cand": 0.82, "quality_base": 0.81},
            {"rho": 1.25, "slo_cand": 0.89, "slo_base": 0.74, "quality_cand": 0.83, "quality_base": 0.80},
            {"rho": 1.6, "slo_cand": 0.81, "slo_base": 0.65, "quality_cand": 0.81, "quality_base": 0.79},
        ],
        w2_holdout_125={"slo_cand": 0.90, "slo_base": 0.75, "quality_cand": 0.82, "quality_base": 0.80},
        floor_f=0.05,
    )
    null_decision = evaluate_load_sweep_decision(
        w1_points=[
            {"rho": 0.5, "slo_cand": 0.98, "slo_base": 0.98, "quality_cand": 0.82, "quality_base": 0.82},
            {"rho": 1.25, "slo_cand": 0.78, "slo_base": 0.75, "quality_cand": 0.82, "quality_base": 0.81},
        ],
        w2_holdout_125={"slo_cand": 0.77, "slo_base": 0.75, "quality_cand": 0.82, "quality_base": 0.81},
        floor_f=0.05,
    )
    assert adopt_decision["decision"] == "ADOPT"
    assert null_decision["decision"] == "BOUNDED-NULL-1"

    payload = {
        "schema_version": CONTRACT_VERSION,
        "era": ERA_ID,
        "mode": "self_test",
        "verdict": "PASS",
        "dar_lat_1_checks": {
            "ledger_slots_agreed": agreed,
            "n_decoded_sum": slots_snap.n_decoded,
            "kv_occupancy": slots_snap.kv_occupancy,
            "free_slot_wait_s": w_free.expected_wait_s,
            "interactive_wait_s": w_inter.expected_wait_s,
            "background_wait_s": w_bg.expected_wait_s,
            "absent_ledger_basis": w_absent.basis,
            "absent_ledger_wait_s": w_absent.expected_wait_s,
        },
        "dar_lat_2_checks": {
            "a0_byte_identical": r_a0.adjusted_score == 0.85 and r_a0.latency_penalty == 0.0,
            "a1_static_penalty": r_a1.latency_penalty,
            "a2_live_penalty": r_a2.latency_penalty,
            "stale_topology_fail_open": r_stale.prior_stale and r_stale.latency_penalty == 0.0,
            "missing_prior_fail_open": r_missing.prior_missing and r_missing.latency_penalty == 0.0,
            "sample_receipt_a2": _to_json_obj(r_a2),
        },
        "replay_summary": replay,
        "negative_guards": {
            "heavy_escalator_rejected": {
                "verdict": heavy_gate["verdict"],
                "failed_checks": heavy_gate["failed_checks"],
            },
            "planted_latency_regression_rejected": {
                "verdict": reg_replay["gate"]["verdict"],
                "failed_checks": reg_replay["gate"]["failed_checks"],
            },
            "empty_trace_fail_closed": {
                "verdict": empty_replay["gate"]["verdict"],
                "fail_closed_reason": empty_replay["gate"]["fail_closed_reason"],
            },
        },
        "dar_lat_3_decision_checks": {
            "adopt_case": adopt_decision,
            "bounded_null_case": null_decision,
        },
    }
    hygiene = validate_receipt_hygiene(payload)
    assert hygiene == [], f"Self-test receipt hygiene failed: {hygiene}"
    payload["hygiene_violations"] = 0
    return payload


def _load_policy_json(path: Path | None) -> ReplayGatePolicy:
    if path is None:
        return ReplayGatePolicy()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ReplayValidationError(f"Policy JSON must be an object: {path}")
    allowed = set(ReplayGatePolicy.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ReplayValidationError(f"Unknown policy field(s): {unknown}")
    return ReplayGatePolicy(**dict(raw))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic offline self-test suite and emit hygiene-clean JSON.",
    )
    parser.add_argument(
        "--replay-jsonl",
        type=Path,
        default=None,
        help="Replay a JSONL trace file (grouped by arm_id) through the DAR-LAT evaluator.",
    )
    parser.add_argument(
        "--baseline-jsonl",
        type=Path,
        default=None,
        help="Optional baseline JSONL trace file (combined with --candidate-jsonl).",
    )
    parser.add_argument(
        "--candidate-jsonl",
        type=Path,
        default=None,
        help="Optional candidate JSONL trace file (combined with --baseline-jsonl).",
    )
    parser.add_argument("--baseline-arm", type=str, default=None)
    parser.add_argument("--candidate-arm", type=str, default=None)
    parser.add_argument("--policy-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    policy = _load_policy_json(args.policy_json)

    if args.replay_jsonl is not None or args.candidate_jsonl is not None:
        records: list[ReplayTraceRecord] = []
        if args.replay_jsonl is not None:
            records.extend(load_trace_jsonl(args.replay_jsonl))
        if args.baseline_jsonl is not None:
            records.extend(load_trace_jsonl(args.baseline_jsonl))
        if args.candidate_jsonl is not None:
            records.extend(load_trace_jsonl(args.candidate_jsonl))
        output = replay_records(
            records,
            baseline_arm=args.baseline_arm,
            candidate_arm=args.candidate_arm,
            policy=policy,
        )
    else:
        output = run_self_test()

    clean = _to_json_obj(output)
    hygiene = validate_receipt_hygiene(clean)
    if hygiene:
        raise SystemExit(f"Receipt hygiene violation: {'; '.join(hygiene)}")

    serialized = json.dumps(clean, indent=2, sort_keys=False) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)

    if args.replay_jsonl is not None or args.candidate_jsonl is not None:
        return 0 if clean["gate"]["verdict"] == GateStatus.PASS.value else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
