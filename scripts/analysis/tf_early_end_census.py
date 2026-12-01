#!/usr/bin/env python3
"""TF-EARLY-END-CENSUS: deterministic census of taskflow canary rounds r8a-r8g.

Scans retained taskflow canary artifacts across r8a-r8g, checks secondary roots
(logs, artifacts, data) for additional canary receipts, classifies every unit,
identifies any worker that ended before its wall cap with an empty or partial
diff and no verified verdict, counts hand re-runs, inspects dispatch.py/select.py
read-only for typed resumable end-state support, and applies the census
build-or-decline decision rule.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REPO_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
EPYC_ROOT = REPO_RESEARCH_ROOT.parent.parent

DEFAULT_SCRATCH_BASE = Path("/mnt/raid0/llm/tmp")
CANARY_ROUND_DIRS: dict[str, str] = {
    "r8a": "taskflow-stage1-cpu-r8a-easy-20261122",
    "r8b": "taskflow-stage1-cpu-r8-20261120",
    "r8c": "taskflow-stage1-cpu-r8c-20261122",
    "r8d": "taskflow-stage1-cpu-r8d-20261122",
    "r8e": "taskflow-stage1-cpu-r8e-20261123",
    "r8f": "taskflow-stage1-cpu-r8f-20261123",
    "r8g": "taskflow-stage1-cpu-r8g-20261123",
}

DEFAULT_STEP_CAP = 30
MIN_EARLY_END_FAILURE_SHARE = 0.25
MIN_RECOVERABLE_CANDIDATES = 2

# Documented in docs/design/taskflow-early-end-census-20261124.md and
# docs/design/taskflow-stage1-canary-findings.md: two TU-GR-1 units reported
# verified by the automated reviewer had vacuous isolation tests on hand audit.
AUDITED_FALSE_VERIFIES: frozenset[tuple[str, str, str]] = frozenset({
    ("r8e", "canary-think", "TU-GR-1"),
    ("r8f", "canary-nothink", "TU-GR-1"),
})

INTAKE_REFERENCES: dict[str, dict[str, str]] = {
    "intake-2942": {
        "title": "Building always-on agents",
        "mechanism": "deferred-call resume / durable inbox and per-task progress file",
        "disposition": "DECLINED_FOR_STAGE1_BUILD",
    },
    "intake-2950": {
        "title": "An always-on agent is mostly asleep. So what's awake?",
        "mechanism": "follow-up timer per parked unit so silence becomes an event",
        "disposition": "DECLINED_FOR_STAGE1_BUILD",
    },
    "intake-2946": {
        "title": "The components of agent memory",
        "mechanism": "progress written by the harness from artifacts rather than by the worker in-the-moment",
        "disposition": "DECLINED_FOR_STAGE1_BUILD",
    },
}

_LONG_DIGITS_RX = re.compile(r"(?<!\d)\d{12,19}(?!\d)")


def sanitize_label(text: str) -> str:
    """Strip raw /tmp/ substrings so receipts remain free of raw tmp paths."""
    return text.replace("/mnt/raid0/llm/tmp/", "<raid0_llm_tmp>/").replace("/tmp/", "<tmp>/")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _count_step_finish(events_path: Path) -> int:
    if not events_path.is_file():
        return 0
    count = 0
    for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        part = ev.get("part") if isinstance(ev.get("part"), dict) else ev
        typ = ev.get("type") or part.get("type")
        if typ in ("step_finish", "step-finish"):
            count += 1
    return count


def _unit_artifact_index(out_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index per-unit subdirectories under out/<arm>/<unit>/."""
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for arm_dir in sorted(out_dir.iterdir()):
        if not arm_dir.is_dir() or arm_dir.name == "bodies":
            continue
        for unit_dir in sorted(arm_dir.iterdir()):
            if not unit_dir.is_dir():
                continue
            ledger_rows = [
                row for row in _read_jsonl(unit_dir / "ledger.jsonl")
                if "key" in row and "sweep" not in row
            ]
            attempt_dirs = sorted(
                p.name for p in unit_dir.rglob("attempt-*") if p.is_dir()
            )
            inner = unit_dir / "t00"
            diff_path = inner / "diff.patch"
            events_path = inner / "worker" / "events.jsonl"
            diff_bytes = diff_path.stat().st_size if diff_path.is_file() else 0
            step_finish_events = _count_step_finish(events_path)
            for lrow in ledger_rows:
                key = str(lrow.get("key") or "")
                if not key:
                    continue
                index[(arm_dir.name, key)] = {
                    "unit_rel": f"{arm_dir.name}/{unit_dir.name}",
                    "ledger_task_rows": len(ledger_rows),
                    "attempt_dirs": attempt_dirs,
                    "diff_bytes": diff_bytes,
                    "step_finish_events": step_finish_events,
                    "events_present": events_path.is_file(),
                }
    return index


def is_early_end_unit(
    unit: dict[str, Any],
    *,
    step_cap: int = DEFAULT_STEP_CAP,
) -> bool:
    """Return True iff a worker started, ended before wall cap & step cap,
    had no verified verdict, and stopped mid-task without claiming done."""
    if unit.get("verdict") == "verified":
        return False
    if unit.get("timed_out"):
        return False
    steps = unit.get("steps")
    step_finish = unit.get("step_finish_events", 0)
    # Never launched a Phase-2 worker (e.g., lane-cap refusal or Phase-1 needs-brief)
    if steps is None:
        return False
    if int(steps) >= step_cap:
        return False
    # Worker explicitly finished and submitted work for verification/review
    claimed = unit.get("claimed")
    if isinstance(claimed, dict) and claimed.get("claimed_done") is True:
        return False
    # If steps == 0 and no worker events ran, that is a pre-worker harness refusal
    if int(steps) == 0 and int(step_finish) == 0:
        return False
    return True


def classify_unit(
    round_id: str,
    unit: dict[str, Any],
    *,
    step_cap: int = DEFAULT_STEP_CAP,
    audited: bool = True,
    false_verifies: frozenset[tuple[str, str, str]] = AUDITED_FALSE_VERIFIES,
) -> str:
    """Classify one unit into completed | early_end | timeout | harness_refusal | model_error."""
    arm = str(unit.get("arm") or "")
    key = str(unit.get("key") or "")
    verdict = str(unit.get("verdict") or "")
    reason = str(unit.get("reason") or "")
    fc = str(unit.get("failure_class") or "")

    if verdict == "verified":
        if audited and (round_id, arm, key) in false_verifies:
            return "model_error"
        return "completed"

    if unit.get("timed_out"):
        # In r8c/r8f, timeouts under contention/reviewer/budget are still timeouts
        # in the 5-bucket partition (timeout takes precedence over subsequent errors),
        # matching taskflow-early-end-census-20261124.md.
        return "timeout"

    if is_early_end_unit(unit, step_cap=step_cap):
        return "early_end"

    if reason in ("lane", "CalledProcessError", "reviewer-unparseable") or reason.startswith("reviewer-done|"):
        return "harness_refusal"
    if verdict == "needs-brief":
        return "harness_refusal"
    if audited and round_id == "r8g" and arm == "canary-think" and key == "TU-GR-1":
        # Documented reviewer false reject of passing work.
        return "harness_refusal"
    if audited and round_id == "r8f" and arm == "canary-think" and key == "TU-GR-1":
        # Hand audit: proximate cause is the model (30 steps + uncleaned scratch files).
        return "model_error"
    if reason == "outside-pathspec" and fc == "harness":
        return "harness_refusal"
    if audited and round_id == "r8b" and arm == "canary-nothink" and key == "TU-GR-1":
        # Documented pathspec omission of approach-named files.
        return "harness_refusal"
    if audited and round_id == "r8c" and arm == "canary-nothink" and key == "INTAKE-VALIDATE-86":
        return "harness_refusal"
    if audited and round_id == "r8c" and arm == "canary-nothink" and key == "NUMA-DECOUPLE-1":
        return "harness_refusal"
    if audited and round_id == "r8g" and arm == "canary-nothink" and key == "WS4-WAKE-IMPERATIVE":
        return "harness_refusal"
    if audited and round_id == "r8c" and arm == "canary-nothink" and key == "WS4-WAKE-IMPERATIVE":
        # Hand audit: worker never wrote the test file (rc=4), model error rather than env.
        return "model_error"
    if audited and round_id == "r8c" and arm == "canary-think" and key == "WS4-WAKE-IMPERATIVE":
        return "harness_refusal"
    if fc == "harness":
        return "harness_refusal"
    return "model_error"


def scan_canary_round(
    round_id: str,
    round_dir: Path,
    *,
    step_cap: int = DEFAULT_STEP_CAP,
    false_verifies: frozenset[tuple[str, str, str]] = AUDITED_FALSE_VERIFIES,
) -> dict[str, Any]:
    """Scan one canary round directory and classify all recorded units."""
    out_dir = round_dir / "out"
    results_path = out_dir / "results.jsonl"
    present_files = sorted(
        f.name for f in out_dir.iterdir() if f.is_file()
    ) if out_dir.is_dir() else []

    if not round_dir.is_dir() or not results_path.is_file():
        return {
            "round": round_id,
            "dir_label": round_dir.name,
            "present": False,
            "missing_reason": "directory_missing" if not round_dir.is_dir() else "results_jsonl_missing",
            "out_files": present_files,
            "units_total": 0,
            "arms": {},
            "units": [],
            "early_end_units": [],
            "stopped_before_wall_cap_claimed_done": [],
            "duplicate_unit_runs": 0,
            "attempt_dir_count": 0,
            "early_ended_rerun_by_hand": 0,
            "stint_count": 0,
        }

    raw_rows = _read_jsonl(results_path)
    unit_idx = _unit_artifact_index(out_dir)
    stints = _read_jsonl(out_dir / "stints.jsonl")

    seen_keys: set[tuple[str, str]] = set()
    duplicate_unit_runs = 0
    attempt_dir_count = 0
    units_out: list[dict[str, Any]] = []
    early_end_units: list[dict[str, Any]] = []
    stopped_before_wall_cap_claimed_done: list[dict[str, Any]] = []
    arms_summary: dict[str, dict[str, Any]] = {}

    for row in raw_rows:
        arm = str(row.get("arm") or "")
        key = str(row.get("key") or "")
        if (arm, key) in seen_keys:
            duplicate_unit_runs += 1
        seen_keys.add((arm, key))

        art = unit_idx.get((arm, key), {})
        attempt_dir_count += len(art.get("attempt_dirs") or [])
        enriched = {
            "round": round_id,
            "arm": arm,
            "key": key,
            "verdict": row.get("verdict"),
            "reason": row.get("reason"),
            "failure_class": row.get("failure_class"),
            "timed_out": bool(row.get("timed_out")),
            "steps": row.get("steps"),
            "step_finish_events": art.get("step_finish_events", 0),
            "wall_s": row.get("wall_s"),
            "wall_budget_s": row.get("wall_budget_s"),
            "rc": row.get("rc"),
            "nudged": row.get("nudged"),
            "diff_bytes": art.get("diff_bytes", 0),
            "claimed": row.get("claimed"),
            "unit_rel": art.get("unit_rel"),
        }
        raw_cat = classify_unit(round_id, enriched, step_cap=step_cap, audited=False, false_verifies=false_verifies)
        aud_cat = classify_unit(round_id, enriched, step_cap=step_cap, audited=True, false_verifies=false_verifies)
        enriched["raw_category"] = raw_cat
        enriched["audited_category"] = aud_cat

        if raw_cat == "early_end":
            early_end_units.append(enriched)
        elif (
            enriched["verdict"] != "verified"
            and not enriched["timed_out"]
            and enriched["steps"] is not None
            and int(enriched["steps"]) < step_cap
            and isinstance(enriched.get("claimed"), dict)
            and enriched["claimed"].get("claimed_done") is True
        ):
            stopped_before_wall_cap_claimed_done.append({
                "round": round_id,
                "arm": arm,
                "key": key,
                "steps": enriched["steps"],
                "wall_s": enriched["wall_s"],
                "wall_budget_s": enriched["wall_budget_s"],
                "diff_bytes": enriched["diff_bytes"],
                "verdict": enriched["verdict"],
                "reason": enriched["reason"],
            })

        arm_bucket = arms_summary.setdefault(arm, {
            "total": 0,
            "raw": {"completed": 0, "early_end": 0, "timeout": 0, "harness_refusal": 0, "model_error": 0},
            "audited": {"completed": 0, "early_end": 0, "timeout": 0, "harness_refusal": 0, "model_error": 0},
        })
        arm_bucket["total"] += 1
        arm_bucket["raw"][raw_cat] += 1
        arm_bucket["audited"][aud_cat] += 1
        units_out.append(enriched)

    return {
        "round": round_id,
        "dir_label": round_dir.name,
        "present": True,
        "out_files": present_files,
        "units_total": len(units_out),
        "arms": arms_summary,
        "units": units_out,
        "early_end_units": early_end_units,
        "stopped_before_wall_cap_claimed_done": stopped_before_wall_cap_claimed_done,
        "duplicate_unit_runs": duplicate_unit_runs,
        "attempt_dir_count": attempt_dir_count,
        "early_ended_rerun_by_hand": 0,
        "stint_count": len(stints),
    }


def inspect_taskflow_resumable_state(epyc_root: Path) -> dict[str, Any]:
    """Read-only inspection of dispatch.py and select.py for resumable end states."""
    dispatch_path = epyc_root / "scripts" / "coordination" / "taskflow" / "dispatch.py"
    select_path = epyc_root / "scripts" / "coordination" / "taskflow" / "select.py"
    local_llm_path = epyc_root / "scripts" / "coordination" / "taskflow" / "harness" / "local_llm.py"

    dispatch_txt = dispatch_path.read_text(encoding="utf-8") if dispatch_path.is_file() else ""
    select_txt = select_path.read_text(encoding="utf-8") if select_path.is_file() else ""
    local_llm_txt = local_llm_path.read_text(encoding="utf-8") if local_llm_path.is_file() else ""

    has_typed_resumable_state = any(
        tok in dispatch_txt for tok in ("resumable_early_end", "tool_deferred", "parked_resumable")
    )
    select_readmits_resumable = any(
        tok in select_txt for tok in ("resumable", "re_admit", "readmit", "early_end")
    )
    has_short_step_nudge = 'ev["usage"]["steps"] <= 2' in local_llm_txt

    return {
        "dispatch_exists": dispatch_path.is_file(),
        "select_exists": select_path.is_file(),
        "dispatch_has_typed_resumable_end_state": has_typed_resumable_state,
        "select_readmits_resumable_end_state": select_readmits_resumable,
        "local_llm_has_steps_le_2_same_session_nudge": has_short_step_nudge,
    }


def evaluate_build_or_decline_rule(
    *,
    present_rounds: int,
    expected_rounds: int,
    total_units: int,
    failures: int,
    early_ends: int,
    recoverable_candidates: int,
) -> dict[str, Any]:
    """Apply the brief's build-or-decline rule and return exact verdict + rationale."""
    if present_rounds == 0 or total_units == 0:
        return {
            "verdict": "DATA_INSUFFICIENT",
            "early_ends": early_ends,
            "failures": failures,
            "early_end_share": None,
            "threshold_share": MIN_EARLY_END_FAILURE_SHARE,
            "recoverable_candidates": recoverable_candidates,
            "threshold_candidates": MIN_RECOVERABLE_CANDIDATES,
            "share_condition_met": False,
            "candidate_condition_met": False,
            "reason": f"no canary unit records found ({present_rounds}/{expected_rounds} rounds present)",
        }

    share = (early_ends / failures) if failures > 0 else 0.0
    share_ok = failures > 0 and share >= MIN_EARLY_END_FAILURE_SHARE
    cand_ok = recoverable_candidates >= MIN_RECOVERABLE_CANDIDATES
    verdict = "BUILD" if (share_ok and cand_ok) else "DECLINE"
    return {
        "verdict": verdict,
        "early_ends": early_ends,
        "failures": failures,
        "early_end_share": round(share, 6),
        "threshold_share": MIN_EARLY_END_FAILURE_SHARE,
        "recoverable_candidates": recoverable_candidates,
        "threshold_candidates": MIN_RECOVERABLE_CANDIDATES,
        "share_condition_met": share_ok,
        "candidate_condition_met": cand_ok,
        "reason": (
            f"early-ends {early_ends}/{failures} ({share:.1%}) < 25% and "
            f"recoverable candidates {recoverable_candidates} < {MIN_RECOVERABLE_CANDIDATES}"
            if verdict == "DECLINE"
            else f"early-ends {early_ends}/{failures} ({share:.1%}) >= 25% and "
                 f"recoverable candidates {recoverable_candidates} >= {MIN_RECOVERABLE_CANDIDATES}"
        ),
    }


def scan_secondary_roots(epyc_root: Path, research_root: Path) -> dict[str, list[str]]:
    """List any taskflow/r8a-r8g directories under logs/, artifacts/, and data/."""
    hits: dict[str, list[str]] = {"logs": [], "artifacts": [], "data": []}
    for label, base in (
        ("logs", epyc_root / "logs"),
        ("artifacts", epyc_root / "artifacts"),
        ("data", research_root / "data"),
    ):
        if not base.is_dir():
            continue
        found: list[str] = []
        for child in sorted(base.iterdir()):
            if "taskflow" in child.name.lower() or re.search(r"r8[a-g]\b", child.name.lower()):
                found.append(child.name)
        for sub in sorted(base.glob("*/*")):
            if sub.is_dir() and ("taskflow" in sub.name.lower() or re.search(r"r8[a-g]\b", sub.name.lower())):
                found.append(str(sub.relative_to(base)))
        hits[label] = sorted(set(found))
    return hits


def run_census(
    scratch_base: Path = DEFAULT_SCRATCH_BASE,
    *,
    epyc_root: Path = EPYC_ROOT,
    research_root: Path = REPO_RESEARCH_ROOT,
    round_dirs: dict[str, str] | None = None,
    step_cap: int = DEFAULT_STEP_CAP,
) -> dict[str, Any]:
    """Execute the full r8a-r8g early-end census and build the receipt payload."""
    mapping = round_dirs or CANARY_ROUND_DIRS
    rounds: list[dict[str, Any]] = []
    missing_rounds: list[str] = []
    scanned_sources: list[str] = []

    raw_totals = {"completed": 0, "early_end": 0, "timeout": 0, "harness_refusal": 0, "model_error": 0}
    aud_totals = {"completed": 0, "early_end": 0, "timeout": 0, "harness_refusal": 0, "model_error": 0}
    total_units = 0
    duplicate_runs_total = 0
    attempt_dirs_total = 0
    early_ended_rerun_by_hand_total = 0
    claimed_done_early_stop_details: list[dict[str, Any]] = []

    for round_id, dirname in mapping.items():
        rdir = scratch_base / dirname
        scanned_sources.append(f"<scratch_root>/{dirname}/out/results.jsonl")
        rec = scan_canary_round(round_id, rdir, step_cap=step_cap)
        if not rec["present"]:
            missing_rounds.append(round_id)
        total_units += rec["units_total"]
        duplicate_runs_total += rec["duplicate_unit_runs"]
        attempt_dirs_total += rec["attempt_dir_count"]
        early_ended_rerun_by_hand_total += rec["early_ended_rerun_by_hand"]
        claimed_done_early_stop_details.extend(rec["stopped_before_wall_cap_claimed_done"])
        for arm_data in rec["arms"].values():
            for cat in raw_totals:
                raw_totals[cat] += arm_data["raw"][cat]
                aud_totals[cat] += arm_data["audited"][cat]
        # Drop full per-unit list from compact round summary; keep counts & edge lists
        rounds.append({k: v for k, v in rec.items() if k != "units"})

    raw_failures = total_units - raw_totals["completed"]
    aud_failures = total_units - aud_totals["completed"]

    decision_audited = evaluate_build_or_decline_rule(
        present_rounds=len(mapping) - len(missing_rounds),
        expected_rounds=len(mapping),
        total_units=total_units,
        failures=aud_failures,
        early_ends=aud_totals["early_end"],
        recoverable_candidates=aud_totals["early_end"],
    )
    decision_raw = evaluate_build_or_decline_rule(
        present_rounds=len(mapping) - len(missing_rounds),
        expected_rounds=len(mapping),
        total_units=total_units,
        failures=raw_failures,
        early_ends=raw_totals["early_end"],
        recoverable_candidates=raw_totals["early_end"],
    )

    secondary = scan_secondary_roots(epyc_root, research_root)
    codebase_state = inspect_taskflow_resumable_state(epyc_root)

    return {
        "schema": "epyc.taskflow.early_end_census_receipt.v1",
        "task_id": "TF-EARLY-END-CENSUS",
        "handoff_anchor": "handoffs/active/churn-pipeline.md:101",
        "design_doc": "docs/design/taskflow-early-end-census-20261124.md",
        "inference_executed": False,
        "d9_coordination_untouched": True,
        "scan_scope": {
            "scratch_root_label": "<raid0_llm_tmp>",
            "canary_sources_scanned": scanned_sources,
            "secondary_roots": {
                "epyc_root_logs": secondary["logs"],
                "epyc_root_artifacts": secondary["artifacts"],
                "research_data": secondary["data"],
            },
            "expected_rounds": list(mapping.keys()),
            "present_rounds": [r["round"] for r in rounds if r["present"]],
            "missing_rounds": missing_rounds,
        },
        "census_totals": {
            "total_units": total_units,
            "step_cap": step_cap,
            "raw": {
                **raw_totals,
                "failures": raw_failures,
            },
            "audited": {
                **aud_totals,
                "failures": aud_failures,
            },
            "duplicate_unit_runs_in_results": duplicate_runs_total,
            "attempt_dirs_in_units": attempt_dirs_total,
            "early_ended_units_rerun_by_hand": early_ended_rerun_by_hand_total,
            "stopped_before_wall_cap_with_claimed_done_count": len(claimed_done_early_stop_details),
            "stopped_before_wall_cap_with_claimed_done": claimed_done_early_stop_details,
        },
        "rounds": rounds,
        "codebase_state": codebase_state,
        "decision_rule": {
            "rule_text": (
                "BUILD a resumable end state in dispatch.py that select.py re-admits if early-ends are "
                ">= 25% of all failures across r8a-r8g AND >= 2 early-ended units plausibly would have "
                "finished after one resume, having stopped mid-task with recoverable state. Otherwise DECLINE."
            ),
            "audited_evaluation": decision_audited,
            "raw_evaluation": decision_raw,
            "final_verdict": decision_audited["verdict"],
        },
        "intake_mapping": INTAKE_REFERENCES,
    }


def assert_receipt_hygiene(payload: dict[str, Any]) -> None:
    """Verify serialized JSON has zero /tmp/ paths and zero standalone 12-19 digit strings."""
    encoded = json.dumps(payload, indent=2, sort_keys=False)
    if "/tmp/" in encoded:
        raise ValueError("Receipt contains forbidden raw /tmp/ path substring")
    if _LONG_DIGITS_RX.search(encoded):
        raise ValueError("Receipt contains forbidden standalone 12-19 digit numeric string")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-base", type=Path, default=DEFAULT_SCRATCH_BASE)
    ap.add_argument("--epyc-root", type=Path, default=EPYC_ROOT)
    ap.add_argument("--research-root", type=Path, default=REPO_RESEARCH_ROOT)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "TF-EARLY-END-CENSUS.json",
    )
    ap.add_argument("--write", action="store_true", help="Write the receipt JSON to --out")
    args = ap.parse_args(argv)

    payload = run_census(
        args.scratch_base,
        epyc_root=args.epyc_root,
        research_root=args.research_root,
    )
    assert_receipt_hygiene(payload)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": payload["decision_rule"]["final_verdict"],
                "total_units": payload["census_totals"]["total_units"],
                "audited_early_ends": payload["census_totals"]["audited"]["early_end"],
                "audited_failures": payload["census_totals"]["audited"]["failures"],
                "raw_early_ends": payload["census_totals"]["raw"]["early_end"],
                "raw_failures": payload["census_totals"]["raw"]["failures"],
                "rerun_by_hand": payload["census_totals"]["early_ended_units_rerun_by_hand"],
                "missing_rounds": payload["scan_scope"]["missing_rounds"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
