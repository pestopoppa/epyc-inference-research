"""Consultant device-seconds aggregator over the orchestrator inference tap.

Reads structured tap events from ``inference_tap_events.jsonl`` (and any rotated
``.<n>`` siblings written by ``epyc-orchestrator/src/runtime/inference_tap.py``)
and aggregates consultant llama-server device-seconds across:

1. ``v1_escalation`` request-level receipt events (``consultant_device_seconds`` for
   frontdoor arms A1/A2; ``request_device_seconds`` for consultant-pinned A0).
2. ``timings`` call-level tap events (``(prompt_ms + gen_ms) / 1000.0`` over calls
   served by ``consultant_role``), with frontdoor timings tracked separately.

Unmeasured or missing device-seconds fields are recorded as ``None`` with explicit
audit problems — never fabricated as zero. Torn JSONL lines are skipped and
counted in the returned audit block.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .arms import ARMS, CONSULTANT_ROLE, FRONTDOOR_ROLE

TAP_AGGREGATOR_SCHEMA = "ufh13-tap-consultant-ds/v1"
_SESSION_ARM_RE = re.compile(r"^ufh13-.+-(A0|A1|A2)-[0-9a-f]{12}$")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _rotated_tap_paths(events_path: Path) -> list[Path]:
    """Return rotated files oldest-first followed by the active events file."""
    rotated: list[tuple[int, Path]] = []
    prefix = events_path.name + "."
    if events_path.parent.is_dir():
        for candidate in events_path.parent.iterdir():
            if not candidate.name.startswith(prefix):
                continue
            suffix = candidate.name[len(prefix) :]
            if suffix.isdigit():
                rotated.append((int(suffix), candidate))
    rotated.sort(key=lambda item: item[0], reverse=True)
    paths = [p for _, p in rotated if p.is_file()]
    if events_path.is_file():
        paths.append(events_path)
    return paths


def iter_tap_events(
    events_path: Path,
    *,
    since_epoch: float = 0.0,
    until_epoch: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read structured tap events from ``events_path`` and rotated siblings."""
    paths = _rotated_tap_paths(events_path)
    events: list[dict[str, Any]] = []
    torn_lines = 0
    non_dict_lines = 0
    total_lines = 0
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                total_lines += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    torn_lines += 1
                    continue
                if not isinstance(obj, dict):
                    non_dict_lines += 1
                    continue
                ts = _num(obj.get("ts_epoch"))
                if ts is not None:
                    if ts < since_epoch:
                        continue
                    if until_epoch is not None and ts > until_epoch:
                        continue
                events.append(obj)
    events.sort(key=lambda e: _num(e.get("ts_epoch")) or 0.0)
    audit = {
        "events_path": str(events_path),
        "files_read": [str(p) for p in paths],
        "total_nonempty_lines": total_lines,
        "parsed_events": len(events),
        "torn_lines": torn_lines,
        "non_dict_lines": non_dict_lines,
    }
    return events, audit


def _extract_session_id(event: Mapping[str, Any]) -> str | None:
    req_keys = event.get("request_keys")
    if isinstance(req_keys, Mapping):
        sid = req_keys.get("x_session_id")
        if isinstance(sid, str) and sid:
            return sid
    for key in ("x_session_id", "session_id"):
        val = event.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _infer_arm(
    event: Mapping[str, Any],
    session_id: str | None,
    *,
    consultant_role: str = CONSULTANT_ROLE,
) -> str:
    explicit = event.get("arm")
    if isinstance(explicit, str) and explicit in ARMS:
        return explicit
    if session_id:
        match = _SESSION_ARM_RE.match(session_id)
        if match:
            return match.group(1)
    if event.get("event") == "v1_escalation":
        from_role = event.get("from_role")
        disabled_reason = event.get("disabled_reason")
        requested = event.get("requested")
        if from_role == consultant_role or disabled_reason == "role_override":
            return "A0"
        if requested == "off" or disabled_reason == "x_escalation_off":
            return "A1"
        if requested is not None:
            return "A2"
    return "unknown"


def _v1_receipt_consultant_seconds(
    event: Mapping[str, Any],
    *,
    arm: str,
    consultant_role: str = CONSULTANT_ROLE,
) -> tuple[float | None, float | None, list[str]]:
    """Return ``(consultant_ds, request_ds, problems)`` for one ``v1_escalation`` tap event."""
    problems: list[str] = []
    req_ds = _num(event.get("request_device_seconds"))
    if req_ds is None:
        problems.append("request_device_seconds_missing")

    is_a0 = arm == "A0" or event.get("from_role") == consultant_role
    if is_a0:
        if event.get("from_role") != consultant_role:
            problems.append(f"a0_from_role_{event.get('from_role')}_not_{consultant_role}")
        return req_ds, req_ds, problems

    cons_ds = _num(event.get("consultant_device_seconds"))
    if cons_ds is not None:
        return cons_ds, req_ds, problems

    steps = event.get("steps")
    if isinstance(steps, list):
        step_sum = 0.0
        saw_step_problem = False
        for step in steps:
            if not isinstance(step, dict):
                continue
            is_cons = bool(step.get("consultant")) or step.get("to_role") == consultant_role
            if not is_cons:
                continue
            step_ds = _num(step.get("device_seconds"))
            if step_ds is None:
                p_ms = _num(step.get("prompt_ms"))
                g_ms = _num(step.get("gen_ms"))
                if p_ms is not None and g_ms is not None:
                    step_ds = (p_ms + g_ms) / 1000.0
            if step_ds is None:
                saw_step_problem = True
            else:
                step_sum += step_ds
        if not saw_step_problem:
            return round(step_sum, 6), req_ds, problems

    problems.append("consultant_device_seconds_missing")
    return None, req_ds, problems


def _timings_event_seconds(event: Mapping[str, Any]) -> float | None:
    """Compute ``(prompt_ms + gen_ms) / 1000.0`` for one tap ``timings`` event."""
    prompt_ms = _num(event.get("prompt_ms"))
    gen_ms = _num(event.get("gen_ms"))
    if prompt_ms is not None and gen_ms is not None:
        return round(max(0.0, prompt_ms + gen_ms) / 1000.0, 6)
    total_s = _num(event.get("total_s"))
    if total_s is not None:
        return round(max(0.0, total_s), 6)
    return None


def _matches_filter(
    session_id: str | None,
    *,
    session_set: set[str] | None,
    session_prefix: str | None,
) -> bool:
    if session_set is not None and session_id not in session_set:
        return False
    if session_prefix is not None and not (session_id or "").startswith(session_prefix):
        return False
    return True


def aggregate_tap_consultant_seconds(
    events_path: Path,
    *,
    session_ids: Iterable[str] | None = None,
    run_id: str | None = None,
    consultant_role: str = CONSULTANT_ROLE,
    frontdoor_role: str = FRONTDOOR_ROLE,
    since_epoch: float = 0.0,
    until_epoch: float | None = None,
    mismatch_tolerance_s: float = 0.005,
) -> dict[str, Any]:
    """Aggregate consultant device-seconds over ``inference_tap_events.jsonl``.

    Joins ``v1_escalation`` receipt events and ``timings`` call events by
    ``x_session_id`` (or aggregates unfiltered/run-filtered events). When a session
    has both a ``v1_escalation`` receipt and ``timings`` events, both are recorded
    and cross-checked within ``mismatch_tolerance_s``.
    """
    events, read_audit = iter_tap_events(
        events_path,
        since_epoch=since_epoch,
        until_epoch=until_epoch,
    )
    session_set = set(session_ids) if session_ids is not None else None
    session_prefix = f"ufh13-{re.sub(r'[^A-Za-z0-9._-]', '-', run_id)}-" if run_id else None

    v1_count = 0
    timings_count = 0
    by_session: dict[str, dict[str, Any]] = {}
    timings_consultant_total = 0.0
    timings_consultant_calls = 0
    timings_consultant_missing = 0
    timings_frontdoor_total = 0.0
    timings_frontdoor_calls = 0
    timings_prompt_ms_total = 0.0
    timings_gen_ms_total = 0.0
    global_problems: list[str] = []

    def ensure_session(sid: str, arm: str) -> dict[str, Any]:
        entry = by_session.get(sid)
        if entry is None:
            entry = {
                "session_id": sid,
                "arm": arm,
                "v1_receipts": 0,
                "v1_consultant_device_seconds": None,
                "v1_request_device_seconds": None,
                "timings_consultant_calls": 0,
                "timings_consultant_device_seconds": None,
                "timings_frontdoor_calls": 0,
                "timings_frontdoor_device_seconds": None,
                "consultant_device_seconds": None,
                "source": None,
                "cross_check_diff_s": None,
                "problems": [],
                "_v1_cons_sum": 0.0,
                "_v1_req_sum": 0.0,
                "_v1_cons_missing": False,
                "_v1_req_missing": False,
                "_t_cons_sum": 0.0,
                "_t_cons_missing": False,
                "_t_fd_sum": 0.0,
                "_t_fd_missing": False,
            }
            by_session[sid] = entry
        elif entry["arm"] == "unknown" and arm != "unknown":
            entry["arm"] = arm
        return entry

    for idx, event in enumerate(events):
        etype = event.get("event")
        sid = _extract_session_id(event)
        if not _matches_filter(sid, session_set=session_set, session_prefix=session_prefix):
            continue
        session_key = sid or f"<unkeyed:{idx}>"
        arm = _infer_arm(event, sid, consultant_role=consultant_role)

        if etype == "v1_escalation":
            v1_count += 1
            entry = ensure_session(session_key, arm)
            entry["v1_receipts"] += 1
            cons_ds, req_ds, probs = _v1_receipt_consultant_seconds(
                event, arm=entry["arm"], consultant_role=consultant_role
            )
            entry["problems"].extend(probs)
            if cons_ds is None:
                entry["_v1_cons_missing"] = True
            else:
                entry["_v1_cons_sum"] += cons_ds
            if req_ds is None:
                entry["_v1_req_missing"] = True
            else:
                entry["_v1_req_sum"] += req_ds

        elif etype == "timings":
            timings_count += 1
            role = str(event.get("role") or "")
            ds = _timings_event_seconds(event)
            if role == consultant_role:
                entry = ensure_session(session_key, arm)
                entry["timings_consultant_calls"] += 1
                timings_consultant_calls += 1
                if ds is None:
                    entry["_t_cons_missing"] = True
                    entry["problems"].append("timings_consultant_missing")
                    timings_consultant_missing += 1
                else:
                    entry["_t_cons_sum"] += ds
                    timings_consultant_total += ds
                    p_ms = _num(event.get("prompt_ms"))
                    g_ms = _num(event.get("gen_ms"))
                    if p_ms is not None:
                        timings_prompt_ms_total += p_ms
                    if g_ms is not None:
                        timings_gen_ms_total += g_ms
            elif role == frontdoor_role:
                entry = ensure_session(session_key, arm)
                entry["timings_frontdoor_calls"] += 1
                timings_frontdoor_calls += 1
                if ds is None:
                    entry["_t_fd_missing"] = True
                    entry["problems"].append("timings_frontdoor_missing")
                else:
                    entry["_t_fd_sum"] += ds
                    timings_frontdoor_total += ds

    by_arm_acc: dict[str, dict[str, Any]] = {}
    total_cons_ds: float | None = 0.0
    total_req_ds: float | None = 0.0
    measured_sessions = 0
    unmeasured_sessions = 0

    for sid in sorted(by_session):
        entry = by_session[sid]
        if entry["v1_receipts"] > 0:
            if not entry["_v1_cons_missing"]:
                entry["v1_consultant_device_seconds"] = round(entry["_v1_cons_sum"], 6)
            if not entry["_v1_req_missing"]:
                entry["v1_request_device_seconds"] = round(entry["_v1_req_sum"], 6)
        if entry["timings_consultant_calls"] > 0 and not entry["_t_cons_missing"]:
            entry["timings_consultant_device_seconds"] = round(entry["_t_cons_sum"], 6)
        if entry["timings_frontdoor_calls"] > 0 and not entry["_t_fd_missing"]:
            entry["timings_frontdoor_device_seconds"] = round(entry["_t_fd_sum"], 6)

        if entry["v1_receipts"] > 0:
            entry["consultant_device_seconds"] = entry["v1_consultant_device_seconds"]
            entry["source"] = "v1_escalation"
        elif entry["timings_consultant_calls"] > 0:
            entry["consultant_device_seconds"] = entry["timings_consultant_device_seconds"]
            entry["source"] = "timings"
        elif entry["timings_frontdoor_calls"] > 0:
            # Frontdoor-only call observed in timings with zero consultant calls.
            entry["consultant_device_seconds"] = 0.0
            entry["source"] = "timings_frontdoor_only"

        v1_val = entry["v1_consultant_device_seconds"]
        t_val = entry["timings_consultant_device_seconds"]
        if v1_val is not None and t_val is not None:
            diff = round(abs(v1_val - t_val), 6)
            entry["cross_check_diff_s"] = diff
            if diff > mismatch_tolerance_s:
                msg = f"cross_check_mismatch:{sid}:v1={v1_val},timings={t_val}"
                entry["problems"].append("cross_check_mismatch")
                global_problems.append(msg)

        for k in list(entry.keys()):
            if k.startswith("_"):
                del entry[k]
        entry["problems"] = sorted(set(entry["problems"]))

        arm_name = entry["arm"]
        arm_bucket = by_arm_acc.setdefault(
            arm_name,
            {
                "sessions": 0,
                "measured_sessions": 0,
                "unmeasured_sessions": 0,
                "consultant_device_seconds": 0.0,
                "request_device_seconds": 0.0,
                "non_consultant_device_seconds": 0.0,
                "_cons_missing": False,
                "_req_missing": False,
            },
        )
        arm_bucket["sessions"] += 1
        cons_val = entry["consultant_device_seconds"]
        if cons_val is None:
            unmeasured_sessions += 1
            arm_bucket["unmeasured_sessions"] += 1
            arm_bucket["_cons_missing"] = True
            total_cons_ds = None
        else:
            measured_sessions += 1
            arm_bucket["measured_sessions"] += 1
            arm_bucket["consultant_device_seconds"] += cons_val
            if total_cons_ds is not None:
                total_cons_ds += cons_val

        req_val = entry["v1_request_device_seconds"]
        if req_val is None:
            arm_bucket["_req_missing"] = True
            total_req_ds = None
        else:
            arm_bucket["request_device_seconds"] += req_val
            if total_req_ds is not None:
                total_req_ds += req_val

    by_arm: dict[str, dict[str, Any]] = {}
    for arm_name, bucket in sorted(by_arm_acc.items()):
        cons_sum = (
            None if bucket["_cons_missing"] else round(bucket["consultant_device_seconds"], 6)
        )
        req_sum = None if bucket["_req_missing"] else round(bucket["request_device_seconds"], 6)
        non_cons = (
            round(req_sum - cons_sum, 6)
            if cons_sum is not None and req_sum is not None
            else None
        )
        by_arm[arm_name] = {
            "sessions": bucket["sessions"],
            "measured_sessions": bucket["measured_sessions"],
            "unmeasured_sessions": bucket["unmeasured_sessions"],
            "consultant_device_seconds": cons_sum,
            "request_device_seconds": req_sum,
            "non_consultant_device_seconds": non_cons,
        }

    if not by_session:
        total_cons_ds = None
        total_req_ds = None
        global_problems.append("no_matching_tap_events")

    if total_cons_ds is not None:
        total_cons_ds = round(total_cons_ds, 6)
    if total_req_ds is not None:
        total_req_ds = round(total_req_ds, 6)

    timings_cons_out = (
        None
        if (timings_consultant_calls == 0 or timings_consultant_missing > 0)
        else round(timings_consultant_total, 6)
    )

    return {
        "schema": TAP_AGGREGATOR_SCHEMA,
        "consultant_role": consultant_role,
        "frontdoor_role": frontdoor_role,
        "sessions_total": len(by_session),
        "measured_sessions": measured_sessions,
        "unmeasured_sessions": unmeasured_sessions,
        "total_consultant_device_seconds": total_cons_ds,
        "total_request_device_seconds": total_req_ds,
        "by_arm": by_arm,
        "by_session": by_session,
        "timings_summary": {
            "consultant_calls": timings_consultant_calls,
            "consultant_missing": timings_consultant_missing,
            "consultant_prompt_ms_total": round(timings_prompt_ms_total, 3),
            "consultant_gen_ms_total": round(timings_gen_ms_total, 3),
            "consultant_device_seconds": timings_cons_out,
            "frontdoor_calls": timings_frontdoor_calls,
            "frontdoor_device_seconds": (
                round(timings_frontdoor_total, 6) if timings_frontdoor_calls else None
            ),
        },
        "audit": {
            **read_audit,
            "v1_escalation_events": v1_count,
            "timings_events": timings_count,
            "problems": sorted(set(global_problems)),
        },
    }
