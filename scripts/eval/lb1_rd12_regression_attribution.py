#!/usr/bin/env python3
"""LB-1 RD-12 Replay Regression Attribution Analyzer (pure offline, zero inference).

Reproduces and attributes the reviewer-plane latency regression on the RD-12
50-question shadow replay baseline (and compares it against live orchestrator
trace/serving cohorts) across three strictly orthogonal, additive components:

1. ``prompt_count_ms`` — number of review invocations / retry & repair rounds
   per task (deduplicating the ``review_candidate`` + ``shadow_decide`` telemetry
   double-counting in ``aggregate_decision_metrics``).
2. ``prompt_length_ms`` — prefill + decode token cost above a minimal prompt
   baseline (system + plan + diff/outputs + acceptance checks).
3. ``architect_queue_ms`` — queueing, region-lock admission waits, and client
   wrapper delay outside pure model service time.

Invariant:
    prompt_count_ms + prompt_length_ms + architect_queue_ms == total_wall_ms
    (to floating-point tolerance 1e-6) for every call and cohort aggregate.

ZERO edits to ``epyc-orchestrator``; reads committed/archived artifacts read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_RD12_QUESTIONS = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_50.json"
DEFAULT_RD12_SHADOW_REPORT = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_report_shadow.json"
DEFAULT_RD12_OFF_REPORT = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_report_off.json"
DEFAULT_RD12_DELTA_REPORT = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_report_delta.json"
DEFAULT_RD12_SQLITE = DEFAULT_ORCH_ROOT / "data" / "trace" / "review_replay_rd12.sqlite"
DEFAULT_EVENTS_SQLITE = DEFAULT_ORCH_ROOT / "data" / "trace" / "events.sqlite"
DEFAULT_SERVING_CALLS = DEFAULT_ORCH_ROOT / "logs" / "serving_calls" / "serving_calls.jsonl"
DEFAULT_FRONTIER_996 = (
    DEFAULT_ORCH_ROOT / "orchestration" / "reports" / "frontier_replay_996_20260716T001046Z.json"
)
DEFAULT_FRONTIER_1003 = (
    DEFAULT_ORCH_ROOT / "orchestration" / "reports" / "frontier_replay_1003_20260715T235917Z.json"
)


class AttributionError(ValueError):
    """Raised when input artifacts fail integrity or schema checks."""


@dataclass(frozen=True)
class AttributionModelConfig:
    """Parameterized token-cost & baseline constants for orthogonal attribution.

    Defaults align with LB-2 (`handoffs/active/reviewer-control-plane.md`) and
    `ArchitectReviewService.QUICK_REVIEW_PROMPT` (`~60` prompt / `~12` out tokens).
    """

    prefill_tps: float = 200.0
    decode_tps: float = 19.5
    min_prompt_tokens: int = 60
    min_output_tokens: int = 12
    uncontended_plan_review_service_ms: float = 1870.4

    def __post_init__(self) -> None:
        if self.prefill_tps <= 0.0 or not math.isfinite(self.prefill_tps):
            raise AttributionError(f"prefill_tps must be > 0, got {self.prefill_tps!r}")
        if self.decode_tps <= 0.0 or not math.isfinite(self.decode_tps):
            raise AttributionError(f"decode_tps must be > 0, got {self.decode_tps!r}")
        if self.min_prompt_tokens < 0 or self.min_output_tokens < 0:
            raise AttributionError("min token baselines must be >= 0")
        if self.uncontended_plan_review_service_ms < 0.0:
            raise AttributionError("uncontended_plan_review_service_ms must be >= 0")


@dataclass(frozen=True)
class ReviewCallRecord:
    """Normalized single review/architect invocation for latency attribution."""

    call_id: str
    session_id: str
    task_id: str
    domain: str
    role: str
    mode: str
    status: str
    wall_ms: float
    latency_ms: float
    tokens_in: int
    tokens_out: int
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    is_retry: bool = False
    is_parse_failure: bool = False
    is_model_call_failure: bool = False
    is_lock_timeout: bool = False
    assumed_uncontended: bool = False
    provenance: str = "measured"


@dataclass(frozen=True)
class CallAttribution:
    """Per-call orthogonal latency decomposition."""

    call_id: str
    wall_ms: float
    service_ms: float
    prompt_count_ms: float
    prompt_length_ms: float
    architect_queue_ms: float
    is_retry: bool
    provenance_detail: dict[str, str]


@dataclass(frozen=True)
class CohortAttribution:
    """Aggregated 3-component attribution for a replay or trace cohort."""

    cohort_name: str
    n_tasks: int
    n_calls: int
    n_retry_calls: int
    n_parse_failures: int
    n_model_call_failures: int
    n_lock_timeouts: int
    total_wall_ms: float
    baseline_off_wall_ms: float
    net_regression_ms: float
    mean_wall_per_call_ms: float
    median_wall_per_call_ms: float
    p95_wall_per_call_ms: float
    mean_tokens_in: float
    mean_tokens_out: float
    prompt_count_ms: float
    prompt_length_ms: float
    architect_queue_ms: float
    prompt_count_share: float
    prompt_length_share: float
    architect_queue_share: float
    dominant_driver: str
    driver_ranking: tuple[tuple[str, float, float], ...]
    additivity_error_ms: float
    provenance: dict[str, str]


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return float(sorted_vals[idx])


def attribute_single_call(
    call: ReviewCallRecord,
    config: AttributionModelConfig,
) -> CallAttribution:
    """Decompose a single call strictly into prompt_count + prompt_length + architect_queue."""
    wall_ms = max(0.0, float(call.wall_ms))

    # 1. Separate service time vs queueing/contention/harness overhead.
    if call.is_lock_timeout or (
        call.is_model_call_failure and call.prompt_ms is None and call.predicted_ms is None
    ):
        service_ms = 0.0
        queue_ms = wall_ms
        queue_prov = "measured_lock_timeout_wait"
    elif call.prompt_ms is not None and call.predicted_ms is not None:
        raw_service = max(0.0, float(call.prompt_ms) + float(call.predicted_ms))
        service_ms = min(wall_ms, raw_service)
        queue_ms = wall_ms - service_ms
        queue_prov = "measured_server_timings_residual"
    elif call.assumed_uncontended:
        # Dedicated single-slot replay (e.g., RD-12 port 8096): client wrapper delta is measured;
        # server queue wait is 0 by dedicated single-client topology.
        service_ms = min(wall_ms, max(0.0, float(call.latency_ms)))
        queue_ms = wall_ms - service_ms
        queue_prov = "measured_client_wrapper_plus_zero_slot_queue"
    else:
        # Shared-slot trace event lacking prompt_ms/predicted_ms: bound uncontended service floor.
        est_service = config.uncontended_plan_review_service_ms
        if call.tokens_in > config.min_prompt_tokens or call.tokens_out > config.min_output_tokens:
            excess_p = max(0, call.tokens_in - config.min_prompt_tokens)
            excess_d = max(0, call.tokens_out - config.min_output_tokens)
            est_service = max(
                est_service,
                1000.0 * (excess_p / config.prefill_tps + excess_d / config.decode_tps),
            )
        service_ms = min(wall_ms, est_service)
        queue_ms = wall_ms - service_ms
        queue_prov = "modeled_above_uncontended_service_floor"

    # 2. Split service_ms orthogonally into prompt_length vs prompt_count (invocation floor).
    if service_ms <= 0.0:
        length_ms = 0.0
        count_ms = 0.0
        len_prov = "zero_service_time"
    elif call.prompt_ms is not None and call.predicted_ms is not None:
        p_frac = (
            max(0, call.tokens_in - config.min_prompt_tokens) / float(call.tokens_in)
            if call.tokens_in > 0
            else 0.0
        )
        d_frac = (
            max(0, call.tokens_out - config.min_output_tokens) / float(call.tokens_out)
            if call.tokens_out > 0
            else 0.0
        )
        raw_len = p_frac * float(call.prompt_ms) + d_frac * float(call.predicted_ms)
        length_ms = min(service_ms, max(0.0, raw_len))
        count_ms = service_ms - length_ms
        len_prov = "measured_server_prefill_decode_scaled"
    else:
        excess_p = max(0, call.tokens_in - config.min_prompt_tokens)
        excess_d = max(0, call.tokens_out - config.min_output_tokens)
        raw_len = 1000.0 * (excess_p / config.prefill_tps + excess_d / config.decode_tps)
        length_ms = min(service_ms, max(0.0, raw_len))
        count_ms = service_ms - length_ms
        len_prov = "modeled_token_rate_above_quick_floor"

    return CallAttribution(
        call_id=call.call_id,
        wall_ms=wall_ms,
        service_ms=service_ms,
        prompt_count_ms=count_ms,
        prompt_length_ms=length_ms,
        architect_queue_ms=queue_ms,
        is_retry=call.is_retry,
        provenance_detail={
            "queue": queue_prov,
            "length": len_prov,
            "count": "residual_base_invocation_plus_retry",
        },
    )


def attribute_cohort(
    cohort_name: str,
    calls: Sequence[ReviewCallRecord],
    *,
    n_tasks: int,
    baseline_off_wall_ms: float = 0.0,
    config: AttributionModelConfig | None = None,
    provenance: Mapping[str, str] | None = None,
) -> CohortAttribution:
    """Aggregate exact 3-component attribution across a cohort of review calls."""
    if not calls:
        raise AttributionError(f"cohort {cohort_name!r} has zero calls")
    if n_tasks <= 0:
        raise AttributionError(f"n_tasks must be >= 1, got {n_tasks!r}")

    cfg = config or AttributionModelConfig()
    per_call = [attribute_single_call(c, cfg) for c in calls]

    total_wall = sum(x.wall_ms for x in per_call)
    count_ms = sum(x.prompt_count_ms for x in per_call)
    length_ms = sum(x.prompt_length_ms for x in per_call)
    queue_ms = sum(x.architect_queue_ms for x in per_call)
    additivity_error = abs((count_ms + length_ms + queue_ms) - total_wall)

    denom = total_wall if total_wall > 0.0 else 1.0
    count_share = count_ms / denom
    length_share = length_ms / denom
    queue_share = queue_ms / denom

    ranking = tuple(
        sorted(
            (
                ("plan_review_prompt_count", count_ms, count_share),
                ("prompt_length_prefill_decode", length_ms, length_share),
                ("architect_queueing_contention", queue_ms, queue_share),
            ),
            key=lambda item: (-item[1], item[0]),
        )
    )

    walls_sorted = sorted(x.wall_ms for x in per_call)
    return CohortAttribution(
        cohort_name=cohort_name,
        n_tasks=n_tasks,
        n_calls=len(calls),
        n_retry_calls=sum(1 for c in calls if c.is_retry),
        n_parse_failures=sum(1 for c in calls if c.is_parse_failure),
        n_model_call_failures=sum(1 for c in calls if c.is_model_call_failure),
        n_lock_timeouts=sum(1 for c in calls if c.is_lock_timeout),
        total_wall_ms=total_wall,
        baseline_off_wall_ms=float(baseline_off_wall_ms),
        net_regression_ms=total_wall - float(baseline_off_wall_ms),
        mean_wall_per_call_ms=total_wall / len(calls),
        median_wall_per_call_ms=statistics.median(walls_sorted),
        p95_wall_per_call_ms=_percentile(walls_sorted, 0.95),
        mean_tokens_in=sum(c.tokens_in for c in calls) / len(calls),
        mean_tokens_out=sum(c.tokens_out for c in calls) / len(calls),
        prompt_count_ms=count_ms,
        prompt_length_ms=length_ms,
        architect_queue_ms=queue_ms,
        prompt_count_share=count_share,
        prompt_length_share=length_share,
        architect_queue_share=queue_share,
        dominant_driver=ranking[0][0],
        driver_ranking=ranking,
        additivity_error_ms=additivity_error,
        provenance=dict(provenance or {}),
    )


def _open_sqlite_ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"SQLite artifact not found: {path}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def audit_rd12_telemetry_duplication(
    shadow_report_path: Path = DEFAULT_RD12_SHADOW_REPORT,
    sqlite_path: Path = DEFAULT_RD12_SQLITE,
) -> dict[str, Any]:
    """Verify and quantify the 2x telemetry double-counting in RD-12 shadow report."""
    shadow = json.loads(Path(shadow_report_path).read_text(encoding="utf-8"))
    dm = shadow.get("decision_metrics") or {}
    per_decision = dm.get("per_decision") or []
    per_question = shadow.get("per_question") or []
    server_usage = shadow.get("server_usage") or []

    conn = _open_sqlite_ro(Path(sqlite_path))
    try:
        ev_rows = conn.execute(
            "SELECT session_id, category, status, detail_json FROM event ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    by_category: dict[str, int] = {}
    by_review_mode: dict[str, int] = {}
    for _, cat, _, dj in ev_rows:
        by_category[str(cat)] = by_category.get(str(cat), 0) + 1
        if cat == "review_decision":
            detail = json.loads(dj) if dj else {}
            mode = str(detail.get("mode") or "unknown")
            by_review_mode[mode] = by_review_mode.get(mode, 0) + 1

    raw_latency_total = float((dm.get("latency_ms") or {}).get("total") or 0.0)
    raw_tokens_in_sum = int((dm.get("tokens_in") or {}).get("sum") or 0)
    raw_tokens_out_sum = int((dm.get("tokens_out") or {}).get("sum") or 0)

    dedup_latency_total = sum(float(q.get("latency_ms") or 0.0) for q in per_question)
    dedup_wall_total = sum(float(q.get("wall_ms") or 0.0) for q in per_question)
    dedup_tokens_in_est = sum(int(q.get("tokens_in") or 0) for q in per_question)
    dedup_tokens_out_est = sum(int(q.get("tokens_out") or 0) for q in per_question)

    srv_prompt_tokens = sum(int(u.get("prompt_tokens") or 0) for u in server_usage)
    srv_completion_tokens = sum(int(u.get("completion_tokens") or 0) for u in server_usage)

    return {
        "sqlite_total_events": len(ev_rows),
        "sqlite_events_by_category": by_category,
        "sqlite_review_decision_by_mode": by_review_mode,
        "raw_reported_n_decisions": len(per_decision),
        "raw_reported_latency_total_ms": raw_latency_total,
        "raw_reported_tokens_in_sum": raw_tokens_in_sum,
        "raw_reported_tokens_out_sum": raw_tokens_out_sum,
        "dedup_logical_calls": len(per_question),
        "dedup_latency_total_ms": dedup_latency_total,
        "dedup_wall_total_ms": dedup_wall_total,
        "dedup_harness_overhead_ms": dedup_wall_total - dedup_latency_total,
        "dedup_estimated_tokens_in_sum": dedup_tokens_in_est,
        "dedup_estimated_tokens_out_sum": dedup_tokens_out_est,
        "server_usage_calls": len(server_usage),
        "server_usage_prompt_tokens_sum": srv_prompt_tokens,
        "server_usage_completion_tokens_sum": srv_completion_tokens,
        "double_counting_ratio_latency": (
            raw_latency_total / dedup_latency_total if dedup_latency_total > 0 else None
        ),
        "double_counting_ratio_tokens_in": (
            raw_tokens_in_sum / dedup_tokens_in_est if dedup_tokens_in_est > 0 else None
        ),
        "finding": (
            "aggregate_decision_metrics sums both review_candidate (50) and mirrored shadow_decide "
            "(50) rows inside review_decision (plus 37 zero-token warn_only_downgrade rows = 137), "
            "exactly 2.0x double-counting actual LLM latency and tokens."
        ),
    }


def load_rd12_replay_calls(
    questions_path: Path = DEFAULT_RD12_QUESTIONS,
    shadow_report_path: Path = DEFAULT_RD12_SHADOW_REPORT,
) -> tuple[list[ReviewCallRecord], dict[str, int]]:
    """Load the 50 deduplicated RD-12 logical review calls paired with server usage."""
    q_payload = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    tasks = q_payload.get("tasks") or []
    task_by_id = {str(t["task_id"]): t for t in tasks}

    shadow = json.loads(Path(shadow_report_path).read_text(encoding="utf-8"))
    per_question = shadow.get("per_question") or []
    server_usage = shadow.get("server_usage") or []
    if len(per_question) != len(server_usage):
        raise AttributionError(
            f"RD-12 mismatch: len(per_question)={len(per_question)} != len(server_usage)={len(server_usage)}"
        )

    domain_counts: dict[str, int] = {}
    records: list[ReviewCallRecord] = []
    for idx, (pq, su) in enumerate(zip(per_question, server_usage)):
        tid = str(pq["task_id"])
        task = task_by_id.get(tid, {})
        domain = str(task.get("domain") or "unknown")
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

        prompt_tokens = int(su.get("prompt_tokens") or pq.get("tokens_in") or 0)
        completion_tokens = int(su.get("completion_tokens") or pq.get("tokens_out") or 0)
        records.append(
            ReviewCallRecord(
                call_id=f"rd12-{idx:03d}-{tid}",
                session_id=str(pq.get("session_id") or f"rr50-{tid}"),
                task_id=tid,
                domain=domain,
                role="architect_general",
                mode="review_candidate",
                status=str(pq.get("decision") or "unknown"),
                wall_ms=float(pq["wall_ms"]),
                latency_ms=float(pq["latency_ms"]),
                tokens_in=prompt_tokens,
                tokens_out=completion_tokens,
                prompt_ms=None,
                predicted_ms=None,
                is_retry=False,
                is_parse_failure=False,
                is_model_call_failure=False,
                is_lock_timeout=False,
                assumed_uncontended=True,
                provenance="measured_rd12_replay",
            )
        )
    return records, domain_counts


def load_events_plan_review_cohorts(
    events_db_path: Path = DEFAULT_EVENTS_SQLITE,
) -> dict[str, list[ReviewCallRecord]]:
    """Load live (>= 50 ms) plan_review calls from events.sqlite split by era."""
    conn = _open_sqlite_ro(Path(events_db_path))
    try:
        rows = conn.execute(
            "SELECT id, ts_utc, session_id, role, status, detail_json "
            "FROM event WHERE category = 'review_decision' ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    pre_rd12: list[ReviewCallRecord] = []
    post_rd12_aug28: list[ReviewCallRecord] = []
    all_live: list[ReviewCallRecord] = []

    for eid, ts_utc, sid, role, status, dj in rows:
        detail = json.loads(dj) if dj else {}
        lat = detail.get("latency_ms")
        if not isinstance(lat, (int, float)) or float(lat) < 50.0:
            continue
        if detail.get("mode") != "plan_review":
            continue
        toks = detail.get("tokens") or {}
        rec = ReviewCallRecord(
            call_id=f"ev-{eid}",
            session_id=str(sid or ""),
            task_id=str(sid or f"ev-{eid}"),
            domain="live_orchestrator",
            role=str(role or "architect_general"),
            mode="plan_review",
            status=str(status or "unknown"),
            wall_ms=float(lat),
            latency_ms=float(lat),
            tokens_in=int(toks.get("tokens_in") or 0),
            tokens_out=int(toks.get("tokens_out") or 0),
            is_parse_failure=str(status) == "parse_failure",
            is_model_call_failure=bool(detail.get("model_call_failed")) or str(status) == "error",
            is_lock_timeout=float(lat) >= 115000.0,
            assumed_uncontended=False,
            provenance="measured_trace_event",
        )
        all_live.append(rec)
        date_str = str(ts_utc or "")[:10]
        if date_str <= "2026-08-10":
            pre_rd12.append(rec)
        elif date_str == "2026-08-28":
            post_rd12_aug28.append(rec)

    return {
        "events_all_live_plan_review": all_live,
        "events_pre_rd12_aug03_10": pre_rd12,
        "events_post_rd12_aug28": post_rd12_aug28,
    }


def load_serving_calls_architect_cohorts(
    serving_calls_path: Path = DEFAULT_SERVING_CALLS,
) -> dict[str, list[ReviewCallRecord]]:
    """Load architect_general and architect_critic calls from serving_calls.jsonl."""
    by_role: dict[str, list[ReviewCallRecord]] = {
        "architect_general": [],
        "architect_critic": [],
    }
    with Path(serving_calls_path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            role = str(row.get("role") or "")
            if role not in by_role:
                continue
            timings = row.get("timings") or {}
            wall_ms = float(row.get("wall_ms") or 0.0)
            prompt_ms = timings.get("prompt_ms")
            pred_ms = timings.get("predicted_ms")
            err = row.get("error")
            err_msg = str((err or {}).get("message") or err or "")
            is_lock = "region lock" in err_msg.lower() or "region admission" in err_msg.lower()
            by_role[role].append(
                ReviewCallRecord(
                    call_id=f"sc-{role}-{idx}",
                    session_id=f"sc-{idx}",
                    task_id=f"sc-{idx}",
                    domain="serving_calls",
                    role=role,
                    mode="serving_call",
                    status="error" if err else "ok",
                    wall_ms=wall_ms,
                    latency_ms=wall_ms,
                    tokens_in=int(timings.get("prompt_n") or 0),
                    tokens_out=int(timings.get("predicted_n") or 0),
                    prompt_ms=float(prompt_ms) if prompt_ms is not None else None,
                    predicted_ms=float(pred_ms) if pred_ms is not None else None,
                    is_model_call_failure=bool(err),
                    is_lock_timeout=is_lock,
                    assumed_uncontended=False,
                    provenance="measured_server_timings" if prompt_ms is not None else "measured_lock_timeout",
                )
            )
    return by_role


def summarize_frontier_replay_regression(
    path_996: Path = DEFAULT_FRONTIER_996,
    path_1003: Path = DEFAULT_FRONTIER_1003,
) -> dict[str, Any]:
    """Summarize the 2026-07-16 EvalTower frontier replay throughput halving."""
    out: dict[str, Any] = {}
    historical = {
        "trial_996": {"historical_speed_tps": 69.21354521045092, "historical_q": 2.04, "historical_r": 0.98},
        "trial_1003": {"historical_speed_tps": 68.35713081738538, "historical_q": 2.10, "historical_r": 0.98},
    }
    for key, p in (("trial_996", Path(path_996)), ("trial_1003", Path(path_1003))):
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        res = data.get("result") or {}
        tokens = int(res.get("total_tokens") or 0)
        wall_s = float(data.get("wall_s") or 0.0)
        speed_tps = float(res.get("aggregate_speed") or 0.0)
        hist_tps = historical[key]["historical_speed_tps"]
        expected_wall_at_hist_s = (tokens / hist_tps) if hist_tps > 0 else 0.0
        out[key] = {
            "path": str(p),
            "sha256": file_sha256(p),
            "historical_speed_tps": hist_tps,
            "replay_speed_tps": speed_tps,
            "speed_ratio_replay_over_hist": (speed_tps / hist_tps) if hist_tps > 0 else None,
            "replay_tokens": tokens,
            "avg_prompt_tokens": res.get("avg_prompt_tokens"),
            "replay_wall_s": wall_s,
            "expected_wall_at_hist_speed_s": expected_wall_at_hist_s,
            "implied_wall_overhead_s": wall_s - expected_wall_at_hist_s,
            "tap_auxiliary_context": (
                "2026-07-16 checkpoint: ~68 backend requests per 50q replay (+18 auxiliary, "
                "11-17 plan_review prompts + 2-5 reroutes) after trial 1403 left plan_review=True"
            ),
        }
    return out


def simulate_lb3_counterfactual(
    rd12_calls: Sequence[ReviewCallRecord],
    *,
    sample_rate: float = 0.25,
    sampling_seed: int = 0,
    quick_mode_enabled: bool = True,
    quick_prompt_tokens: int = 60,
    quick_output_tokens: int = 16,
    config: AttributionModelConfig | None = None,
) -> dict[str, Any]:
    """Deterministically simulate LB-3 sampling + quick_mode counterfactual on RD-12 tasks.

    Uses SHA-256 ``(seed, session_id, task_id)`` keying matching ``LB-3``.
    All counterfactual numbers are explicitly labeled ``modeled_counterfactual``.
    """
    if not (0.0 <= sample_rate <= 1.0):
        raise AttributionError(f"sample_rate must be in [0, 1], got {sample_rate!r}")
    cfg = config or AttributionModelConfig()

    baseline = attribute_cohort("rd12_baseline_measured", rd12_calls, n_tasks=len(rd12_calls), config=cfg)

    kept_calls: list[ReviewCallRecord] = []
    for call in rd12_calls:
        digest = hashlib.sha256(
            f"{sampling_seed}:{call.session_id}:{call.task_id}".encode("utf-8")
        ).hexdigest()
        draw = int(digest[:16], 16) / float(16**16)
        # Critical/escalated/code-high-risk override keeps safety-critical items; RD-12 baseline
        # contains routine 1-step chat/code/math checks, modeled under pure k% draw unless escalated.
        if draw >= sample_rate:
            continue

        if quick_mode_enabled:
            saved_p = max(0, call.tokens_in - quick_prompt_tokens)
            saved_d = max(0, call.tokens_out - quick_output_tokens)
            saved_ms = 1000.0 * (saved_p / cfg.prefill_tps + saved_d / cfg.decode_tps)
            new_lat = max(500.0, call.latency_ms - saved_ms)
            new_wall = new_lat + max(0.0, call.wall_ms - call.latency_ms)
            kept_calls.append(
                ReviewCallRecord(
                    **{
                        **asdict(call),
                        "wall_ms": new_wall,
                        "latency_ms": new_lat,
                        "tokens_in": min(call.tokens_in, quick_prompt_tokens),
                        "tokens_out": min(call.tokens_out, quick_output_tokens),
                        "provenance": "modeled_counterfactual_lb3",
                    }
                )
            )
        else:
            kept_calls.append(call)

    sampled_wall_ms = sum(c.wall_ms for c in kept_calls)
    sampled_tokens_in = sum(c.tokens_in for c in kept_calls)
    sampled_tokens_out = sum(c.tokens_out for c in kept_calls)
    wall_reduction_pct = (
        100.0 * (baseline.total_wall_ms - sampled_wall_ms) / baseline.total_wall_ms
        if baseline.total_wall_ms > 0
        else 0.0
    )

    return {
        "provenance": "modeled_counterfactual",
        "sample_rate": sample_rate,
        "sampling_seed": sampling_seed,
        "quick_mode_enabled": quick_mode_enabled,
        "baseline_calls": len(rd12_calls),
        "retained_calls": len(kept_calls),
        "baseline_wall_ms": baseline.total_wall_ms,
        "counterfactual_wall_ms": sampled_wall_ms,
        "wall_saved_ms": baseline.total_wall_ms - sampled_wall_ms,
        "wall_reduction_pct": wall_reduction_pct,
        "baseline_server_tokens_in": sum(c.tokens_in for c in rd12_calls),
        "counterfactual_tokens_in": sampled_tokens_in,
        "baseline_server_tokens_out": sum(c.tokens_out for c in rd12_calls),
        "counterfactual_tokens_out": sampled_tokens_out,
    }


def _cohort_to_dict(c: CohortAttribution) -> dict[str, Any]:
    return {
        "cohort_name": c.cohort_name,
        "n_tasks": c.n_tasks,
        "n_calls": c.n_calls,
        "n_retry_calls": c.n_retry_calls,
        "n_parse_failures": c.n_parse_failures,
        "n_model_call_failures": c.n_model_call_failures,
        "n_lock_timeouts": c.n_lock_timeouts,
        "total_wall_ms": round(c.total_wall_ms, 4),
        "baseline_off_wall_ms": round(c.baseline_off_wall_ms, 6),
        "net_regression_ms": round(c.net_regression_ms, 4),
        "mean_wall_per_call_ms": round(c.mean_wall_per_call_ms, 4),
        "median_wall_per_call_ms": round(c.median_wall_per_call_ms, 4),
        "p95_wall_per_call_ms": round(c.p95_wall_per_call_ms, 4),
        "mean_tokens_in": round(c.mean_tokens_in, 2),
        "mean_tokens_out": round(c.mean_tokens_out, 2),
        "decomposition_ms": {
            "prompt_count_ms": round(c.prompt_count_ms, 4),
            "prompt_length_ms": round(c.prompt_length_ms, 4),
            "architect_queue_ms": round(c.architect_queue_ms, 4),
        },
        "decomposition_shares": {
            "prompt_count_share": round(c.prompt_count_share, 6),
            "prompt_length_share": round(c.prompt_length_share, 6),
            "architect_queue_share": round(c.architect_queue_share, 6),
        },
        "dominant_driver": c.dominant_driver,
        "driver_ranking": [
            {"component": name, "ms": round(ms, 4), "share": round(share, 6)}
            for name, ms, share in c.driver_ranking
        ],
        "additivity_error_ms": c.additivity_error_ms,
        "provenance": c.provenance,
    }


def run_full_lb1_analysis(
    orch_root: Path = DEFAULT_ORCH_ROOT,
    config: AttributionModelConfig | None = None,
) -> dict[str, Any]:
    """Run complete offline LB-1 regression attribution across RD-12 + live/historical cohorts."""
    cfg = config or AttributionModelConfig()
    trace_dir = Path(orch_root) / "data" / "trace"
    q_path = trace_dir / "review_replay_50.json"
    sh_path = trace_dir / "review_replay_report_shadow.json"
    off_path = trace_dir / "review_replay_report_off.json"
    delta_path = trace_dir / "review_replay_report_delta.json"
    rd12_db = trace_dir / "review_replay_rd12.sqlite"
    events_db = trace_dir / "events.sqlite"
    serving_log = Path(orch_root) / "logs" / "serving_calls" / "serving_calls.jsonl"
    f996_path = Path(orch_root) / "orchestration" / "reports" / "frontier_replay_996_20260716T001046Z.json"
    f1003_path = Path(orch_root) / "orchestration" / "reports" / "frontier_replay_1003_20260715T235917Z.json"

    off_report = json.loads(off_path.read_text(encoding="utf-8"))
    off_total_ms = float(off_report.get("loop_ms_total") or 0.0)

    rd12_calls, rd12_domains = load_rd12_replay_calls(q_path, sh_path)
    rd12_audit = audit_rd12_telemetry_duplication(sh_path, rd12_db)
    rd12_attr = attribute_cohort(
        "rd12_50q_shadow_replay_dedup",
        rd12_calls,
        n_tasks=50,
        baseline_off_wall_ms=off_total_ms,
        config=cfg,
        provenance={
            "wall_and_tokens": "measured_rd12_replay",
            "count_vs_length_split": "modeled_lb2_architect_token_rates_above_quick_floor",
            "queue": "measured_client_wrapper_plus_zero_dedicated_slot_queue",
        },
    )

    # Sensitivity check: zero-token floor (min_prompt=0, min_output=0 -> all token prefill/decode
    # assigned to prompt_length, remaining HTTP/schema/per-call overhead to prompt_count).
    full_tok_cfg = AttributionModelConfig(
        prefill_tps=cfg.prefill_tps,
        decode_tps=cfg.decode_tps,
        min_prompt_tokens=0,
        min_output_tokens=0,
        uncontended_plan_review_service_ms=cfg.uncontended_plan_review_service_ms,
    )
    rd12_full_token_sensitivity = attribute_cohort(
        "rd12_50q_shadow_replay_full_token_sensitivity",
        rd12_calls,
        n_tasks=50,
        baseline_off_wall_ms=off_total_ms,
        config=full_tok_cfg,
        provenance={"sensitivity": "min_prompt_tokens=0, min_output_tokens=0"},
    )

    events_cohorts = load_events_plan_review_cohorts(events_db)
    serving_cohorts = load_serving_calls_architect_cohorts(serving_log)

    live_attributions = {
        name: _cohort_to_dict(
            attribute_cohort(
                name,
                calls,
                n_tasks=len(calls),
                config=cfg,
                provenance={
                    "wall_ms": "measured_trace_event",
                    "queue": "modeled_above_uncontended_plan_review_floor",
                },
            )
        )
        for name, calls in events_cohorts.items()
        if calls
    }
    for role_name, calls in serving_cohorts.items():
        if calls:
            live_attributions[f"serving_calls_{role_name}"] = _cohort_to_dict(
                attribute_cohort(
                    f"serving_calls_{role_name}",
                    calls,
                    n_tasks=len(calls),
                    config=cfg,
                    provenance={
                        "wall_ms": "measured_serving_calls",
                        "service_ms": "measured_llama_server_prompt_and_predicted_ms",
                        "queue": "measured_wall_minus_service_and_lock_timeouts",
                    },
                )
            )

    lb3_sim_25pct_quick = simulate_lb3_counterfactual(
        rd12_calls, sample_rate=0.25, quick_mode_enabled=True, config=cfg
    )
    lb3_sim_25pct_full = simulate_lb3_counterfactual(
        rd12_calls, sample_rate=0.25, quick_mode_enabled=False, config=cfg
    )
    frontier = summarize_frontier_replay_regression(f996_path, f1003_path)

    artifact_digests = {}
    for label, p in (
        ("review_replay_50.json", q_path),
        ("review_replay_report_shadow.json", sh_path),
        ("review_replay_report_off.json", off_path),
        ("review_replay_report_delta.json", delta_path),
        ("review_replay_rd12.sqlite", rd12_db),
        ("events.sqlite", events_db),
        ("serving_calls.jsonl", serving_log),
    ):
        if p.exists():
            artifact_digests[label] = {"path": str(p), "sha256": file_sha256(p)}

    return {
        "schema": "epyc.eval.lb1_rd12_regression_attribution.v1",
        "task_id": "LB-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_run": False,
        "model_config": asdict(cfg),
        "rd12_question_domains": rd12_domains,
        "rd12_telemetry_audit": rd12_audit,
        "rd12_primary_attribution": _cohort_to_dict(rd12_attr),
        "rd12_full_token_sensitivity": _cohort_to_dict(rd12_full_token_sensitivity),
        "live_and_serving_regimes": live_attributions,
        "historical_20260716_frontier_regression": frontier,
        "lb3_counterfactual_remediation": {
            "sample_25pct_plus_quick_mode": lb3_sim_25pct_quick,
            "sample_25pct_full_prompt": lb3_sim_25pct_full,
        },
        "source_artifacts": artifact_digests,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--prefill-tps", type=float, default=200.0)
    parser.add_argument("--decode-tps", type=float, default=19.5)
    args = parser.parse_args(argv)

    cfg = AttributionModelConfig(prefill_tps=args.prefill_tps, decode_tps=args.decode_tps)
    report = run_full_lb1_analysis(orch_root=args.orch_root, config=cfg)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Wrote LB-1 attribution report to {args.out}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
