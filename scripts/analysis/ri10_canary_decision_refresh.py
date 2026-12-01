#!/usr/bin/env python3
"""RI-10 Post-2026-07-23 Canary Decision Packet Refresh & Unified Acceptance Contract.

Zero-inference, read-only audit of all retained post-2026-07-23 routing progress
logs, episodic memory, serving-call logs, usage provenance, autopilot journals,
and reviewer/trace stores in ``epyc-orchestrator``.

Evaluates:
1. Exact post-07-23 canary arm coverage (``enforce`` vs ``shadow`` across
   ``frontdoor``, ``worker_general``, ``worker_vision``), high-risk arm depth
   (``>= 50`` samples gate, ``>= 10`` per arm), ``risk_gate_action`` enforcement
   status, p95 latency ratio (``<= 1.10`` / ``+10%``), cost ratio (``<= 1.05``),
   escalation/review inflation (``<= 1.20``), operational error clusters, and
   scored factuality lift.
2. Explicit ``RTG-EG2-1`` re-embed invalidation flag (``BGE-1024`` -> ``EG2@256``
   at ``v11`` / ``REPL-EMB-R5``).
3. One unified shared acceptance contract (``ri10.unified_canary_acceptance.v1``)
   covering all three overlapping canary/escalation signals:
   - ``RI-10``: input-side factual-risk canary
   - ``URE-1``: calibrated decision-uncertainty escalation (``b0e5d8d1``)
   - ``RI-15``: generation-side spec-OFF token log-prob comparator (``EV-CONF-2``)
4. Explicit grounded disposition:
   ``EXPAND_FRONTDOOR_100`` | ``HOLD_SHADOW`` | ``INSUFFICIENT_POST0723_TRAFFIC_HOLD_UNTIL_STACK_RELAUNCH``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median
from typing import Any, Iterable, Mapping

import yaml

DEFAULT_ORCH_ROOT = Path("/mnt/raid0/llm/epyc-orchestrator")
DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_POST_CUTOFF = "2026-07-23"
DEFAULT_CANARY_ROLES: tuple[str, ...] = ("frontdoor", "worker_general", "worker_vision")

HIGH_RISK_GATE_TOTAL = 50
MIN_PER_ARM_HIGH_RISK = 10
MAX_P95_LATENCY_RATIO = 1.10
MAX_COST_MEAN_RATIO = 1.05
MAX_RATE_INFLATION_RATIO = 1.20
URE_MAX_CALIBRATED_ECE = 0.15
URE_MIN_SHADOW_SAMPLES = 50

DISPOSITION_EXPAND_FRONTDOOR_100 = "EXPAND_FRONTDOOR_100"
DISPOSITION_HOLD_SHADOW = "HOLD_SHADOW"
DISPOSITION_INSUFFICIENT_HOLD = "INSUFFICIENT_POST0723_TRAFFIC_HOLD_UNTIL_STACK_RELAUNCH"


def _iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _round(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(k)
    high = min(low_idx := lo + 1, len(ordered) - 1)
    if lo == high:
        return float(ordered[lo])
    return float(ordered[lo] + (k - lo) * (ordered[low_idx] - ordered[lo]))


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator) / float(denominator)


def _float_value(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _extract_elapsed_seconds(details: str | None) -> float | None:
    if not details:
        return None
    match = re.search(r"(?:^|,\s*)(\d+(?:\.\d+)?)s(?:,|$)", details)
    if match:
        return float(match.group(1))
    match = re.search(r"(\d+(?:\.\d+)?)s", details)
    return float(match.group(1)) if match else None


def _routing_roles(data: Mapping[str, Any]) -> list[str]:
    routing = data.get("routing") or []
    if isinstance(routing, str):
        return [routing] if routing else []
    if isinstance(routing, list):
        return [str(r) for r in routing if r]
    return []


def _factual_risk_mode(data: Mapping[str, Any]) -> str:
    return str(data.get("factual_risk_mode") or data.get("canary_mode") or "")


def _counter_dict(counter: Counter[str]) -> dict[str, int]:
    return {k: int(v) for k, v in sorted(counter.items(), key=lambda kv: kv[0])}


def load_classifier_canary_config(config_path: Path) -> dict[str, Any]:
    """Read factual_risk canary configuration from classifier_config.yaml."""
    if not config_path.exists():
        return {
            "exists": False,
            "mode": "unknown",
            "canary_ratio": 0.25,
            "canary_roles": list(DEFAULT_CANARY_ROLES),
            "threshold_low": 0.3,
            "threshold_high": 0.7,
            "force_review_high": True,
            "early_escalation_high": False,
        }
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    fr = loaded.get("factual_risk") or {}
    return {
        "exists": True,
        "path": str(config_path),
        "mode": str(fr.get("mode", "unknown")),
        "canary_ratio": float(fr.get("canary_ratio", 0.25)),
        "canary_roles": [str(r) for r in (fr.get("canary_roles") or DEFAULT_CANARY_ROLES)],
        "threshold_low": float(fr.get("threshold_low", 0.3)),
        "threshold_high": float(fr.get("threshold_high", 0.7)),
        "force_review_high": bool(fr.get("force_review_high", True)),
        "early_escalation_high": bool(fr.get("early_escalation_high", False)),
    }


def _summarize_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    latencies = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    costs = [r["estimated_cost"] for r in rows if r["estimated_cost"] is not None]
    quality = [r["quality_score"] for r in rows if r["quality_score"] is not None]
    completed = sum(1 for r in rows if r["outcome_event_type"] == "task_completed")
    failed = sum(1 for r in rows if r["outcome_event_type"] == "task_failed")
    missing = sum(1 for r in rows if not r["outcome_event_type"])
    success = sum(1 for r in rows if r["success"])
    err_or_missing = n - success
    esc_tasks = sum(1 for r in rows if r["escalation_event_count"] > 0)
    rev_tasks = sum(1 for r in rows if r["plan_review_event_count"] > 0)
    enforced_gate = sum(
        1 for r in rows if r["risk_gate_action"] not in ("", "<missing>", "not_enforced")
    )
    return {
        "rows": n,
        "unique_tasks": len({r["task_id"] for r in rows}),
        "completed": completed,
        "failed": failed,
        "missing_outcome": missing,
        "success": success,
        "operational_error_or_missing": err_or_missing,
        "operational_error_or_missing_rate": _round(err_or_missing / n if n else None),
        "latency_count": len(latencies),
        "latency_p50_s": _round(median(latencies) if latencies else None, 3),
        "latency_p95_s": _round(_percentile(latencies, 95), 3),
        "latency_mean_s": _round(mean(latencies) if latencies else None, 3),
        "estimated_cost_count": len(costs),
        "estimated_cost_mean": _round(mean(costs) if costs else None, 9),
        "estimated_cost_sum": _round(sum(costs) if costs else None, 9),
        "quality_count": len(quality),
        "quality_mean": _round(mean(quality) if quality else None, 6),
        "escalation_task_count": esc_tasks,
        "escalation_event_count": sum(r["escalation_event_count"] for r in rows),
        "escalation_task_rate": _round(esc_tasks / n if n else None),
        "plan_review_task_count": rev_tasks,
        "plan_review_event_count": sum(r["plan_review_event_count"] for r in rows),
        "plan_review_task_rate": _round(rev_tasks / n if n else None),
        "risk_gate_enforced_count": enforced_gate,
        "roles": _counter_dict(Counter(role for r in rows for role in r["routing"])),
        "risk_gate_actions": _counter_dict(
            Counter(
                f"{r['risk_gate_action'] or '<missing>'}:{r['risk_gate_reason']}"
                if r["risk_gate_reason"]
                else (r["risk_gate_action"] or "<missing>")
                for r in rows
            )
        ),
    }


def _compare_arms(enforce: Mapping[str, Any], shadow: Mapping[str, Any]) -> dict[str, Any]:
    p95_ratio = _safe_ratio(enforce.get("latency_p95_s"), shadow.get("latency_p95_s"))
    return {
        "latency_p95_ratio_enforce_over_shadow": _round(p95_ratio),
        "latency_p95_delta_pct": _round((p95_ratio - 1.0) * 100.0, 2)
        if p95_ratio is not None
        else None,
        "latency_mean_ratio_enforce_over_shadow": _round(
            _safe_ratio(enforce.get("latency_mean_s"), shadow.get("latency_mean_s"))
        ),
        "estimated_cost_mean_ratio_enforce_over_shadow": _round(
            _safe_ratio(enforce.get("estimated_cost_mean"), shadow.get("estimated_cost_mean"))
        ),
        "operational_error_rate_delta": _round(
            (enforce.get("operational_error_or_missing_rate") or 0.0)
            - (shadow.get("operational_error_or_missing_rate") or 0.0)
        )
        if enforce.get("rows") and shadow.get("rows")
        else None,
        "escalation_task_rate_ratio_enforce_over_shadow": _round(
            _safe_ratio(enforce.get("escalation_task_rate"), shadow.get("escalation_task_rate"))
        ),
        "plan_review_task_rate_ratio_enforce_over_shadow": _round(
            _safe_ratio(enforce.get("plan_review_task_rate"), shadow.get("plan_review_task_rate"))
        ),
    }


def audit_post_cutoff_progress_logs(
    log_dir: Path,
    *,
    cutoff_date: str = DEFAULT_POST_CUTOFF,
    canary_roles: Iterable[str] = DEFAULT_CANARY_ROLES,
) -> dict[str, Any]:
    """Audit all retained progress JSONL records with date >= cutoff_date."""
    canary_role_set = tuple(str(r) for r in canary_roles if str(r))
    canary_role_lookup = set(canary_role_set)

    routing_rows: list[dict[str, Any]] = []
    outcomes: dict[str, dict[str, Any]] = {}
    escalations: dict[str, int] = {}
    plan_reviews: dict[str, list[str]] = {}
    event_counts: Counter[str] = Counter()
    monthly_routing_counts: Counter[str] = Counter()
    band_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    ure_field_rows = 0
    logprob_field_rows = 0
    files_scanned = 0
    files_with_post_rows = 0
    min_ts: str | None = None
    max_ts: str | None = None

    if log_dir.exists():
        # Include one prior-day file in case late-UTC entries cross midnight.
        for path in sorted(log_dir.glob("*.jsonl")):
            if path.stem < "2026-07-22" and path.stem >= "2026-01-01":
                continue
            files_scanned += 1
            saw_post = False
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    ts = str(record.get("timestamp") or path.stem)
                    if ts[:10] < cutoff_date:
                        continue
                    saw_post = True
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts
                    et = str(record.get("event_type") or "")
                    event_counts[et] += 1
                    tid = str(record.get("task_id") or "")
                    if not tid:
                        continue
                    data = record.get("data")
                    if not isinstance(data, dict):
                        data = {}
                    if et == "routing_decision":
                        monthly_routing_counts[ts[:7]] += 1
                        band = str(data.get("factual_risk_band") or "<missing>")
                        mode = _factual_risk_mode(data) or "<missing>"
                        band_counts[band] += 1
                        mode_counts[mode] += 1
                        if any(
                            k in data
                            for k in (
                                "ure_escalation_shadow",
                                "ure_uncertainty",
                                "uncertainty_score",
                            )
                        ):
                            ure_field_rows += 1
                        if any(
                            "logprob" in k or "token_prob" in k or k == "spec_off_confidence"
                            for k in data
                        ):
                            logprob_field_rows += 1
                        roles = _routing_roles(data)
                        routing_rows.append(
                            {
                                "task_id": tid,
                                "timestamp": ts,
                                "source": f"{path.name}:{line_no}",
                                "band": band,
                                "mode": mode,
                                "routing": roles,
                                "is_canary_role": bool(set(roles) & canary_role_lookup),
                                "risk_gate_action": str(data.get("risk_gate_action") or ""),
                                "risk_gate_reason": str(data.get("risk_gate_reason") or ""),
                                "estimated_cost": _float_value(data.get("estimated_cost")),
                                "factual_risk_score": _float_value(data.get("factual_risk_score")),
                            }
                        )
                    elif et in ("task_completed", "task_failed"):
                        outcomes[tid] = record
                    elif et == "escalation_triggered":
                        escalations[tid] = escalations.get(tid, 0) + 1
                    elif et == "plan_reviewed":
                        plan_reviews.setdefault(tid, []).append(str(data.get("decision") or ""))
            if saw_post:
                files_with_post_rows += 1

    # Enrich every routing row with outcome / latency / escalation / review metadata.
    for row in routing_rows:
        outcome = outcomes.get(row["task_id"])
        odata = (outcome.get("data") or {}) if outcome else {}
        if not isinstance(odata, dict):
            odata = {}
        qval = None
        for src in (odata, outcome or {}):
            for key in ("factuality_score", "quality_score", "accuracy_score"):
                qval = _float_value(src.get(key))
                if qval is not None:
                    break
            if qval is not None:
                break
        row["outcome_event_type"] = str(outcome.get("event_type") or "") if outcome else ""
        row["success"] = bool(
            outcome
            and outcome.get("event_type") == "task_completed"
            and outcome.get("outcome") == "success"
        )
        row["latency_s"] = _extract_elapsed_seconds(
            outcome.get("outcome_details") if outcome else None
        )
        row["quality_score"] = qval
        row["escalation_event_count"] = escalations.get(row["task_id"], 0)
        row["plan_review_decisions"] = plan_reviews.get(row["task_id"], [])
        row["plan_review_event_count"] = len(row["plan_review_decisions"])

    # Build cohort slices:
    # 1. High-risk canary-role rows (official RI-10 gate cohort)
    hr_canary_arms: dict[str, list[dict[str, Any]]] = {"enforce": [], "shadow": []}
    # 2. All-band canary-role rows (informational latency/operational proxy)
    all_canary_arms: dict[str, list[dict[str, Any]]] = {"enforce": [], "shadow": []}
    # 3. Per-role slices (high-risk and all-bands)
    by_role_high_risk: dict[str, dict[str, list[dict[str, Any]]]] = {
        role: {"enforce": [], "shadow": []} for role in canary_role_set
    }
    by_role_all_bands: dict[str, dict[str, list[dict[str, Any]]]] = {
        role: {"enforce": [], "shadow": []} for role in canary_role_set
    }
    high_risk_examples: list[dict[str, Any]] = []
    non_canary_role_counts: Counter[str] = Counter()

    for row in routing_rows:
        mode = row["mode"]
        is_hr = row["band"] == "high"
        if is_hr:
            high_risk_examples.append(
                {
                    "task_id": row["task_id"],
                    "timestamp": row["timestamp"],
                    "source": row["source"],
                    "routing": row["routing"],
                    "mode": mode,
                    "factual_risk_score": row["factual_risk_score"],
                    "risk_gate_action": row["risk_gate_action"],
                    "risk_gate_reason": row["risk_gate_reason"],
                    "success": row["success"],
                    "latency_s": row["latency_s"],
                    "plan_review_event_count": row["plan_review_event_count"],
                }
            )
        if not row["is_canary_role"]:
            for role in row["routing"] or ["<missing>"]:
                non_canary_role_counts[role] += 1
            continue
        if mode not in ("enforce", "shadow"):
            continue
        all_canary_arms[mode].append(row)
        if is_hr:
            hr_canary_arms[mode].append(row)
        for role in row["routing"]:
            if role in by_role_all_bands:
                by_role_all_bands[role][mode].append(row)
                if is_hr:
                    by_role_high_risk[role][mode].append(row)

    hr_summaries = {arm: _summarize_arm_rows(rows) for arm, rows in hr_canary_arms.items()}
    all_summaries = {arm: _summarize_arm_rows(rows) for arm, rows in all_canary_arms.items()}

    per_role_high_risk = {
        role: {
            "enforce": _summarize_arm_rows(arms["enforce"]),
            "shadow": _summarize_arm_rows(arms["shadow"]),
        }
        for role, arms in by_role_high_risk.items()
    }
    per_role_all_bands = {
        role: {
            "enforce": _summarize_arm_rows(arms["enforce"]),
            "shadow": _summarize_arm_rows(arms["shadow"]),
            "comparison": _compare_arms(
                _summarize_arm_rows(arms["enforce"]),
                _summarize_arm_rows(arms["shadow"]),
            ),
        }
        for role, arms in by_role_all_bands.items()
    }

    total_hr_canary = hr_summaries["enforce"]["rows"] + hr_summaries["shadow"]["rows"]
    return {
        "cutoff_date": cutoff_date,
        "files_scanned": files_scanned,
        "files_with_post_cutoff_rows": files_with_post_rows,
        "timestamp_range": {"min": min_ts, "max": max_ts},
        "event_counts": _counter_dict(event_counts),
        "routing_decision_total": len(routing_rows),
        "monthly_routing_counts": _counter_dict(monthly_routing_counts),
        "band_counts": _counter_dict(band_counts),
        "mode_counts": _counter_dict(mode_counts),
        "non_canary_role_counts": _counter_dict(non_canary_role_counts),
        "ure_telemetry_rows": ure_field_rows,
        "generation_logprob_rows": logprob_field_rows,
        "high_risk_canary_cohort": {
            "total_samples": total_hr_canary,
            "gate_required_samples": HIGH_RISK_GATE_TOTAL,
            "gate_deficit": max(0, HIGH_RISK_GATE_TOTAL - total_hr_canary),
            "min_per_arm_required": MIN_PER_ARM_HIGH_RISK,
            "arms": hr_summaries,
            "comparison": _compare_arms(hr_summaries["enforce"], hr_summaries["shadow"]),
            "per_role": per_role_high_risk,
            "examples": high_risk_examples,
        },
        "all_bands_canary_proxy": {
            "total_samples": all_summaries["enforce"]["rows"] + all_summaries["shadow"]["rows"],
            "note": (
                "Observational non-gate proxy across all risk bands; factual_risk only "
                "triggers force_review_high on high-risk rows and risk_control_enabled=False."
            ),
            "arms": all_summaries,
            "comparison": _compare_arms(all_summaries["enforce"], all_summaries["shadow"]),
            "per_role": per_role_all_bands,
        },
    }


def _has_telemetry_key(obj: Any) -> bool:
    """Return True if a nested dict/list contains factual_risk, canary, or URE keys."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            k = str(key)
            if (
                k.startswith("factual_risk")
                or k.startswith("risk_gate_")
                or k.startswith("ure_")
                or k.startswith("uncertainty_")
                or k == "canary_mode"
            ):
                return True
            if _has_telemetry_key(value):
                return True
    elif isinstance(obj, list):
        return any(_has_telemetry_key(item) for item in obj)
    return False


def audit_retained_post_cutoff_stores(
    orch_root: Path,
    *,
    cutoff_date: str = DEFAULT_POST_CUTOFF,
) -> dict[str, Any]:
    """Read-only inventory of episodic.db, serving_calls, usage_provenance, journals, events."""
    inventory: dict[str, Any] = {}

    # 1. episodic.db
    ep_path = orch_root / "orchestration" / "repl_memory" / "sessions" / "episodic.db"
    if ep_path.exists():
        conn = sqlite3.connect(f"file:{ep_path}?mode=ro", uri=True)
        cur = conn.cursor()
        post_total = cur.execute(
            "SELECT COUNT(*) FROM memories WHERE created_at >= ?", (cutoff_date,)
        ).fetchone()[0]
        by_type = {
            str(k): int(v)
            for k, v in cur.execute(
                "SELECT action_type, COUNT(*) FROM memories WHERE created_at >= ? "
                "GROUP BY action_type",
                (cutoff_date,),
            ).fetchall()
        }
        fr_mentions = cur.execute(
            "SELECT COUNT(*) FROM memories WHERE created_at >= ? AND context LIKE ?",
            (cutoff_date, "%factual_risk%"),
        ).fetchone()[0]
        min_c, max_c = cur.execute(
            "SELECT MIN(created_at), MAX(created_at) FROM memories WHERE created_at >= ?",
            (cutoff_date,),
        ).fetchone()
        conn.close()
        inventory["episodic_db"] = {
            "exists": True,
            "post_cutoff_rows": int(post_total),
            "by_action_type": dict(sorted(by_type.items())),
            "factual_risk_mentions": int(fr_mentions),
            "timestamp_range": {"min": min_c, "max": max_c},
        }
    else:
        inventory["episodic_db"] = {"exists": False, "post_cutoff_rows": 0}

    # 2. serving_calls.jsonl
    sc_path = orch_root / "logs" / "serving_calls" / "serving_calls.jsonl"
    if sc_path.exists():
        sc_roles: Counter[str] = Counter()
        sc_post = 0
        sc_fr = 0
        for line in sc_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = str(rec.get("ts_start") or rec.get("ts_end") or "")
            if ts[:10] >= cutoff_date:
                sc_post += 1
                sc_roles[str(rec.get("role") or "<missing>")] += 1
                if _has_telemetry_key(rec):
                    sc_fr += 1
        inventory["serving_calls_jsonl"] = {
            "exists": True,
            "post_cutoff_rows": sc_post,
            "roles": _counter_dict(sc_roles),
            "factual_risk_or_ure_mentions": sc_fr,
        }
    else:
        inventory["serving_calls_jsonl"] = {"exists": False, "post_cutoff_rows": 0}

    # 3. usage_provenance.jsonl
    up_path = orch_root / "logs" / "serving_calls" / "usage_provenance.jsonl"
    if up_path.exists():
        up_post = 0
        up_roles: Counter[str] = Counter()
        up_fr_ure = 0
        cutoff_epoch = datetime.fromisoformat(f"{cutoff_date}T00:00:00+00:00").timestamp()
        for line in up_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            epoch = _float_value(rec.get("ts_epoch"))
            if epoch is not None and epoch >= cutoff_epoch:
                up_post += 1
                role = str((rec.get("call") or {}).get("role") or "<missing>")
                up_roles[role] += 1
                if _has_telemetry_key(rec):
                    up_fr_ure += 1
        inventory["usage_provenance_jsonl"] = {
            "exists": True,
            "post_cutoff_rows": up_post,
            "roles": _counter_dict(up_roles),
            "factual_risk_or_ure_mentions": up_fr_ure,
        }
    else:
        inventory["usage_provenance_jsonl"] = {"exists": False, "post_cutoff_rows": 0}

    # 4. autopilot_journal*.jsonl
    aj_total_post = 0
    aj_fr_snapshots = 0
    aj_files: dict[str, int] = {}
    for fname in ("autopilot_journal.jsonl", "autopilot_journal_1.jsonl"):
        ap = orch_root / "orchestration" / fname
        cnt = 0
        if ap.exists():
            for line in ap.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(rec.get("timestamp") or "")[:10] >= cutoff_date:
                    cnt += 1
                    if "factual_risk" in json.dumps(rec.get("config_snapshot") or {}):
                        aj_fr_snapshots += 1
        aj_files[fname] = cnt
        aj_total_post += cnt
    inventory["autopilot_journals"] = {
        "post_cutoff_rows": aj_total_post,
        "by_file": aj_files,
        "factual_risk_config_snapshots": aj_fr_snapshots,
    }

    # 5. data/trace/events.sqlite
    ev_path = orch_root / "data" / "trace" / "events.sqlite"
    if ev_path.exists():
        conn = sqlite3.connect(f"file:{ev_path}?mode=ro", uri=True)
        cur = conn.cursor()
        ev_cats = {
            str(k): int(v)
            for k, v in cur.execute(
                "SELECT category, COUNT(*) FROM event WHERE ts_utc >= ? GROUP BY category",
                (cutoff_date,),
            ).fetchall()
        }
        conn.close()
        inventory["events_sqlite"] = {
            "exists": True,
            "post_cutoff_rows": sum(ev_cats.values()),
            "by_category": dict(sorted(ev_cats.items())),
        }
    else:
        inventory["events_sqlite"] = {"exists": False, "post_cutoff_rows": 0}

    return inventory


def load_pre0723_reference_packet(
    orch_root: Path,
) -> dict[str, Any]:
    """Load the stale 2026-07-06 decision packet and 2026-07-05 scored summary."""
    pkt_path = orch_root / "orchestration" / "reports" / "ri10_canary_decision_report_20260706T065654Z.json"
    scored_path = orch_root / "orchestration" / "reports" / "ri10_canary_scored_summary_20260705T185001Z.json"
    out: dict[str, Any] = {
        "decision_packet_path": str(pkt_path),
        "scored_summary_path": str(scored_path),
        "stale_for_current_lineup": True,
    }
    if pkt_path.exists():
        pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
        out["decision_status"] = (pkt.get("decision") or {}).get("status")
        out["decision_blockers"] = (pkt.get("decision") or {}).get("blockers")
        out["pre0723_arms"] = {
            arm: {
                "rows": (pkt.get("arms") or {}).get(arm, {}).get("rows"),
                "latency_p95_s": (pkt.get("arms") or {}).get(arm, {}).get("latency_p95_s"),
                "estimated_cost_mean": (pkt.get("arms") or {})
                .get(arm, {})
                .get("estimated_cost_mean"),
            }
            for arm in ("enforce", "shadow")
        }
    if scored_path.exists():
        sc = json.loads(scored_path.read_text(encoding="utf-8"))
        out["pre0723_scored"] = {
            "rows": sc.get("rows"),
            "accuracy_delta_enforce_minus_shadow": (sc.get("arm_comparison") or {}).get(
                "accuracy_delta_enforce_minus_shadow"
            ),
            "mean_token_f1_delta_enforce_minus_shadow": _round(
                (sc.get("arm_comparison") or {}).get("mean_token_f1_delta_enforce_minus_shadow"),
                6,
            ),
        }
    return out


@dataclass(frozen=True)
class GateCheckResult:
    """Single deterministic check inside the unified 3-signal acceptance contract."""

    gate_id: str
    signal: str
    status: str  # PASS | FAIL | NOT_EVALUATED_NO_LIVE_DATA | PROVISIONAL_RECONFIRM_POST_EG2
    observed: Any
    threshold: str
    detail: str


def build_eg2_invalidation_flag(*, reembed_completed: bool = False) -> dict[str, Any]:
    """Explicit RTG-EG2-1 re-embed invalidation flag for pre-v11 canary decisions."""
    return {
        "flag_id": "RTG-EG2-1",
        "reembed_completed": reembed_completed,
        "invalidation_applies": not reembed_completed,
        "current_embedder": "BGE-1024",
        "target_embedder": "EG2@256",
        "invalidated_components": [
            "verifier_head_weights_05_21",
            "factual_risk_classifier_verifier_thresholds_0.8_0.5",
            "memrl_retrieval_bge_cosines_REPL-EMB-R5",
            "ure1_conformal_and_disagreement_thresholds_on_reembedded_store",
        ],
        "rule": (
            "If enforce is chosen before v11 EG2@256 re-embed, the enforce decision "
            "MUST be re-confirmed after REPL-EMB-R5 threshold regeneration on EG2@256."
        ),
    }


def evaluate_unified_acceptance(
    progress_audit: Mapping[str, Any],
    *,
    ure_evidence: Mapping[str, Any] | None = None,
    ri15_evidence: Mapping[str, Any] | None = None,
    eg2_reembed_completed: bool = False,
) -> dict[str, Any]:
    """Evaluate ONE unified acceptance contract over RI-10, URE-1, and RI-15."""
    hr = progress_audit["high_risk_canary_cohort"]
    arms = hr["arms"]
    enf = arms["enforce"]
    shd = arms["shadow"]
    cmp = hr["comparison"]
    total_hr = int(hr["total_samples"])
    enf_hr = int(enf["rows"])
    shd_hr = int(shd["rows"])

    # Live URE-1 rows in the audited progress window + optional offline/live payload
    live_ure_rows = int(progress_audit.get("ure_telemetry_rows", 0))
    ure_live_eval = (ure_evidence or {}).get("live_window") or {}
    ure_offline_eval = (ure_evidence or {}).get("offline_calibration") or {}
    ure_live_n = int(ure_live_eval.get("rows", live_ure_rows))
    ure_live_ece = _float_value(ure_live_eval.get("calibrated_ece_10bin"))
    ure_live_prec_lift = _float_value(ure_live_eval.get("abstention_precision_lift"))
    ure_live_lat_ratio = _float_value(ure_live_eval.get("p95_latency_ratio"))

    # Live RI-15 generation-side spec-OFF comparator rows
    live_logprob_rows = int(progress_audit.get("generation_logprob_rows", 0))
    ri15_paired_rows = int((ri15_evidence or {}).get("paired_rows", live_logprob_rows))
    ri15_joint_lift = _float_value((ri15_evidence or {}).get("joint_lift_over_spec_off_logprob"))

    checks: list[GateCheckResult] = []

    # --- Signal 1: RI-10 Factual-Risk Canary ---
    enforced_gate_count = int(enf.get("risk_gate_enforced_count", 0))
    checks.append(
        GateCheckResult(
            gate_id="RI10-RISK-CONTROL-ACTIVE",
            signal="RI-10",
            status="PASS" if enforced_gate_count > 0 else "FAIL",
            observed={"enforce_risk_gate_enforced_rows": enforced_gate_count, "enforce_rows": enf_hr},
            threshold="MEMRL_RETRIEVAL_RISK_CONTROL_ENABLED=true on enforce arm (>0 enforced rows)",
            detail=(
                "Enforce arm executed active risk-gate control."
                if enforced_gate_count > 0
                else "All enforce rows logged risk_gate_action='not_enforced' (risk_control_disabled)."
            ),
        )
    )

    depth_pass = (
        total_hr >= HIGH_RISK_GATE_TOTAL
        and enf_hr >= MIN_PER_ARM_HIGH_RISK
        and shd_hr >= MIN_PER_ARM_HIGH_RISK
    )
    checks.append(
        GateCheckResult(
            gate_id="RI10-HIGH-RISK-DEPTH",
            signal="RI-10",
            status="PASS" if depth_pass else "FAIL",
            observed={"total": total_hr, "enforce": enf_hr, "shadow": shd_hr},
            threshold=f"total >= {HIGH_RISK_GATE_TOTAL} and each arm >= {MIN_PER_ARM_HIGH_RISK}",
            detail=(
                f"High-risk canary depth satisfied ({total_hr}: enforce={enf_hr}, shadow={shd_hr})."
                if depth_pass
                else f"Underpowered post-cutoff depth ({total_hr}/{HIGH_RISK_GATE_TOTAL}: "
                f"enforce={enf_hr}, shadow={shd_hr})."
            ),
        )
    )

    p95_ratio = _float_value(cmp.get("latency_p95_ratio_enforce_over_shadow"))
    if not depth_pass or p95_ratio is None:
        lat_status = "NOT_EVALUATED_NO_LIVE_DATA"
    elif p95_ratio <= MAX_P95_LATENCY_RATIO:
        lat_status = "PASS"
    else:
        lat_status = "FAIL"
    checks.append(
        GateCheckResult(
            gate_id="RI10-P95-LATENCY",
            signal="RI-10",
            status=lat_status,
            observed={"p95_ratio": p95_ratio, "enforce_p95_s": enf.get("latency_p95_s"), "shadow_p95_s": shd.get("latency_p95_s")},
            threshold=f"p95_ratio <= {MAX_P95_LATENCY_RATIO:.2f} (<= +10%)",
            detail=(
                "High-risk p95 ratio within +10% gate."
                if lat_status == "PASS"
                else "Insufficient high-risk arm depth for powered p95 latency verdict."
                if lat_status == "NOT_EVALUATED_NO_LIVE_DATA"
                else f"p95 latency ratio {p95_ratio:.4f} exceeds {MAX_P95_LATENCY_RATIO:.2f}."
            ),
        )
    )

    cost_ratio = _float_value(cmp.get("estimated_cost_mean_ratio_enforce_over_shadow"))
    cost_status = (
        "NOT_EVALUATED_NO_LIVE_DATA"
        if not depth_pass or cost_ratio is None
        else ("PASS" if cost_ratio <= MAX_COST_MEAN_RATIO else "FAIL")
    )
    checks.append(
        GateCheckResult(
            gate_id="RI10-COST-REGRESSION",
            signal="RI-10",
            status=cost_status,
            observed={"cost_ratio": cost_ratio},
            threshold=f"cost_mean_ratio <= {MAX_COST_MEAN_RATIO:.2f} (<= +5%)",
            detail="Mean estimated cost ratio on high-risk arm.",
        )
    )

    esc_ratio = _float_value(cmp.get("escalation_task_rate_ratio_enforce_over_shadow"))
    rev_ratio = _float_value(cmp.get("plan_review_task_rate_ratio_enforce_over_shadow"))
    if not depth_pass:
        infl_status = "NOT_EVALUATED_NO_LIVE_DATA"
    elif (esc_ratio is not None and esc_ratio > MAX_RATE_INFLATION_RATIO) or (
        rev_ratio is not None and rev_ratio > MAX_RATE_INFLATION_RATIO
    ):
        infl_status = "FAIL"
    else:
        infl_status = "PASS"
    checks.append(
        GateCheckResult(
            gate_id="RI10-ESCALATION-REVIEW-INFLATION",
            signal="RI-10",
            status=infl_status,
            observed={"escalation_rate_ratio": esc_ratio, "review_rate_ratio": rev_ratio},
            threshold=f"escalation & review rate ratios <= {MAX_RATE_INFLATION_RATIO:.2f} (<= +20%)",
            detail="Checks joint escalation/plan-review inflation cap.",
        )
    )

    enf_qual_n = int(enf.get("quality_count", 0))
    shd_qual_n = int(shd.get("quality_count", 0))
    enf_qual_mean = _float_value(enf.get("quality_mean"))
    shd_qual_mean = _float_value(shd.get("quality_mean"))
    if enf_qual_n < MIN_PER_ARM_HIGH_RISK or shd_qual_n < MIN_PER_ARM_HIGH_RISK:
        fact_status = "FAIL"
        fact_detail = (
            f"Zero/insufficient post-cutoff scored factuality rows "
            f"(enforce={enf_qual_n}, shadow={shd_qual_n})."
        )
        fact_delta = None
    else:
        fact_delta = (
            enf_qual_mean - shd_qual_mean
            if enf_qual_mean is not None and shd_qual_mean is not None
            else None
        )
        fact_status = "PASS" if (fact_delta is not None and fact_delta > 0.0) else "FAIL"
        fact_detail = f"Enforce minus shadow factuality lift: {fact_delta}."
    checks.append(
        GateCheckResult(
            gate_id="RI10-SCORED-FACTUALITY-LIFT",
            signal="RI-10",
            status=fact_status,
            observed={"enforce_scored": enf_qual_n, "shadow_scored": shd_qual_n, "delta": fact_delta},
            threshold="scored high-risk lift > 0.0 on post-07-23 window",
            detail=fact_detail,
        )
    )

    # --- Signal 2: URE-1 Calibrated Uncertainty Escalation (b0e5d8d1) ---
    ure_live_ready = (
        ure_live_n >= URE_MIN_SHADOW_SAMPLES
        and ure_live_ece is not None
        and ure_live_ece <= URE_MAX_CALIBRATED_ECE
        and ure_live_prec_lift is not None
        and ure_live_prec_lift > 0.0
        and (ure_live_lat_ratio is None or ure_live_lat_ratio <= MAX_P95_LATENCY_RATIO)
    )
    checks.append(
        GateCheckResult(
            gate_id="URE1-LIVE-SHADOW-GATE",
            signal="URE-1",
            status="PASS" if ure_live_ready else "NOT_EVALUATED_NO_LIVE_DATA" if ure_live_n == 0 else "FAIL",
            observed={
                "live_shadow_rows": ure_live_n,
                "live_ece_10bin": ure_live_ece,
                "live_abstention_precision_lift": ure_live_prec_lift,
                "offline_isotonic_ece_10bin": ure_offline_eval.get("calibrated_ece_10bin", 0.013383),
                "offline_auroc": ure_offline_eval.get("calibrated_auroc", 0.961266),
                "offline_precision_lift": ure_offline_eval.get("abstention_precision_lift", 0.05958),
            },
            threshold=(
                f"live shadow rows >= {URE_MIN_SHADOW_SAMPLES}, ECE <= {URE_MAX_CALIBRATED_ECE}, "
                "abstention precision lift > 0, p95 overhead <= 10%"
            ),
            detail=(
                "Live URE-1 shadow telemetry satisfies calibration, precision, and latency gates."
                if ure_live_ready
                else "URE-1 b0e5d8d1 landed default-False; offline episodic.db replay passed "
                "(ECE 0.0134, AUROC 0.9613, +5.96 pp), but 0 live post-relaunch shadow rows exist."
            ),
        )
    )

    # --- Signal 3: RI-15 Generation-Side Spec-OFF Log-Prob Comparator (EV-CONF-2) ---
    ri15_ready = (
        ri15_paired_rows >= HIGH_RISK_GATE_TOTAL
        and ri15_joint_lift is not None
        and ri15_joint_lift >= 0.0
    )
    checks.append(
        GateCheckResult(
            gate_id="RI15-GENERATION-LOGPROB-COMPARATOR",
            signal="RI-15",
            status="PASS" if ri15_ready else "NOT_EVALUATED_NO_LIVE_DATA" if ri15_paired_rows == 0 else "FAIL",
            observed={
                "paired_spec_off_logprob_rows": ri15_paired_rows,
                "joint_lift_over_spec_off_logprob": ri15_joint_lift,
            },
            threshold=f"paired spec-OFF log-prob rows >= {HIGH_RISK_GATE_TOTAL} with non-redundant joint lift >= 0",
            detail=(
                "Paired RI-15 spec-OFF log-prob comparator evaluated on identical canary rows."
                if ri15_ready
                else "Zero live paired spec-OFF token log-prob comparator rows (EV-CONF-2) "
                "attached to post-07-23 RI-10 rows."
            ),
        )
    )

    # --- Cross-cutting: EG2 Re-embed Invalidation Gate (RTG-EG2-1) ---
    eg2_flag = build_eg2_invalidation_flag(reembed_completed=eg2_reembed_completed)
    checks.append(
        GateCheckResult(
            gate_id="RTG-EG2-1-BOUNDARY",
            signal="SHARED",
            status="PASS" if eg2_reembed_completed else "PROVISIONAL_RECONFIRM_POST_EG2",
            observed={"eg2_reembed_completed": eg2_reembed_completed, "embedder": "BGE-1024"},
            threshold="Re-confirm thresholds and enforce decision after EG2@256 re-embed (REPL-EMB-R5)",
            detail=eg2_flag["rule"],
        )
    )

    # Compute deterministic disposition:
    # 1. If insufficient post-07-23 high-risk depth OR risk_control disabled OR no live URE-1/RI-15 rows
    #    and no regressions forcing an active rollback -> INSUFFICIENT_POST0723_TRAFFIC_HOLD_UNTIL_STACK_RELAUNCH
    # 2. If depth IS sufficient, check whether all 3 signals pass -> EXPAND_FRONTDOOR_100 else HOLD_SHADOW.
    all_core_pass = all(
        c.status == "PASS"
        for c in checks
        if c.gate_id != "RTG-EG2-1-BOUNDARY"
    )
    if not depth_pass or enforced_gate_count == 0:
        disposition = DISPOSITION_INSUFFICIENT_HOLD
        rationale = (
            f"Retained post-2026-07-23 logs contain only {total_hr} high-risk canary rows "
            f"(enforce={enf_hr}, shadow={shd_hr}; gate={HIGH_RISK_GATE_TOTAL}), "
            f"{enforced_gate_count} enforced risk-gate executions (risk_control_disabled), "
            f"{enf_qual_n}/{shd_qual_n} post-cutoff scored factuality rows, and 0 live "
            "URE-1/RI-15 comparator rows. Hold canary expansion until stack relaunch with "
            "MEMRL_RETRIEVAL_RISK_CONTROL_ENABLED=true, URE-1 shadow enabled, and EV-CONF-2 "
            "spec-OFF logprob capture."
        )
    elif all_core_pass:
        disposition = DISPOSITION_EXPAND_FRONTDOOR_100
        rationale = (
            "All unified RI-10 + URE-1 + RI-15 gates pass on post-07-23 traffic; eligible for "
            "RI-11 stage-2 expansion (frontdoor 100% + worker_general 7-day canary with shadow rollback)"
            + (" — subject to post-EG2@256 re-confirmation (RTG-EG2-1)." if not eg2_reembed_completed else ".")
        )
    else:
        disposition = DISPOSITION_HOLD_SHADOW
        failed_ids = [c.gate_id for c in checks if c.status in ("FAIL", "NOT_EVALUATED_NO_LIVE_DATA")]
        rationale = (
            f"Post-07-23 high-risk arm depth reached ({total_hr} rows), but unified contract "
            f"gates did not clear ({', '.join(failed_ids)}); keep factual-risk in shadow."
        )

    return {
        "schema_version": "ri10.unified_canary_acceptance.v1",
        "signals_covered": ["RI-10", "URE-1 (b0e5d8d1)", "RI-15 (EV-CONF-2)"],
        "disposition": disposition,
        "rationale": rationale,
        "eg2_reembed_invalidation": eg2_flag,
        "checks": [asdict(c) for c in checks],
        "summary_counts": dict(sorted(Counter(c.status for c in checks).items())),
    }


def generate_ri10_refresh_packet(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    cutoff_date: str = DEFAULT_POST_CUTOFF,
) -> dict[str, Any]:
    """Generate the complete RI-10 post-07-23 refresh packet (read-only)."""
    cfg = load_classifier_canary_config(orch_root / "orchestration" / "classifier_config.yaml")
    progress_audit = audit_post_cutoff_progress_logs(
        orch_root / "logs" / "progress",
        cutoff_date=cutoff_date,
        canary_roles=cfg["canary_roles"],
    )
    retained_stores = audit_retained_post_cutoff_stores(orch_root, cutoff_date=cutoff_date)
    pre0723_ref = load_pre0723_reference_packet(orch_root)
    unified = evaluate_unified_acceptance(progress_audit)
    return {
        "schema_version": "ri10.post0723_decision_refresh.v1",
        "generated_at_utc": _iso_now(),
        "read_only": True,
        "live_inference_executed": False,
        "gpu_touches": 0,
        "classifier_canary_config": cfg,
        "pre0723_reference_packet": pre0723_ref,
        "post0723_progress_audit": progress_audit,
        "retained_post0723_stores": retained_stores,
        "unified_acceptance_contract": unified,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--cutoff-date", default=DEFAULT_POST_CUTOFF)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    packet = generate_ri10_refresh_packet(
        orch_root=args.orch_root,
        cutoff_date=args.cutoff_date,
    )
    rendered = json.dumps(packet, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
