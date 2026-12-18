#!/usr/bin/env python3
"""Bounded MANUAL kernel-receipt reviewer for the intake-4249 noisy-incumbent warning (D03-A5).

Pure offline: reads receipt JSON, launches nothing. It never enables or reopens the held
AutoKernel autonomous search loop; a receipt claiming that loop is on is rejected fail-closed.

Receipt shape (all keys optional on input; absence is what gets flagged)::

    {"loop": {"autonomous_loop_enabled": false},
     "trial_started_at": "<ISO8601>",
     "aa_noise_floor": {"unit", "n_pairs", "floor_pct", "same_window", "alternating", "raw_spread_pct"},
     "gate": {"gate_params": {...}, "gate_params_sha256", "frozen_at", "commit_sha"},
     "incumbent": {"n_confirm", "baseline", "remeasured", "drift_tolerance_pct"},
     "candidate": {"delta_pct", "ci_low", "ci_high"}}

Verdicts: PASS_REVIEW, WARN_NOISY_INCUMBENT, REJECT_MISSING_FROZEN_GATE, REJECT_LOOP_NOT_HELD.
Exit codes (CLI): 0 pass, 1 warn, 2 reject, 3 unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = "epyc.autokernel.noisy_incumbent_receipt_check.v1"
PASS_REVIEW = "PASS_REVIEW"
WARN = "WARN_NOISY_INCUMBENT"
REJECT_GATE = "REJECT_MISSING_FROZEN_GATE"
REJECT_LOOP = "REJECT_LOOP_NOT_HELD"
EXIT_CODES = {PASS_REVIEW: 0, WARN: 1, REJECT_GATE: 2, REJECT_LOOP: 2}

AA_REQUIRED = ("unit", "n_pairs", "floor_pct", "same_window", "raw_spread_pct")
GATE_REQUIRED = ("gate_params_sha256", "frozen_at", "commit_sha")
#: at least one key of each group must be present in gate_params (threshold / CI / stop-rule).
GATE_PARAM_GROUPS = {
    "threshold": ("nomination_threshold", "nomination_floor_pct", "min_replication_effect_pct", "threshold_pct"),
    "ci": ("ci_level", "ci_method", "ci"),
    "stop_rule": ("terminal_rule", "stop_rule", "required_replications"),
}
DEFAULT_DRIFT_TOL_PCT = 0.0


def gate_params_hash(params: Mapping[str, Any]) -> str:
    """sha256 over canonical (sorted, compact) JSON of the gate parameters."""
    blob = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _ts(v: Any) -> datetime | None:
    if not isinstance(v, str):
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None


def _flag(code: str, message: str, **detail: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **detail}


def _check_loop(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    loop = r.get("loop")
    enabled = loop.get("autonomous_loop_enabled") if isinstance(loop, Mapping) else None
    if enabled is False:
        return []
    why = "missing" if enabled is None else "enabled"
    return [_flag("LOOP_NOT_HELD", f"autonomous_loop_enabled {why}; must be explicit false (manual/bounded only)")]


def _check_gate(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    g = r.get("gate")
    if not isinstance(g, Mapping):
        return [_flag("GATE_SNAPSHOT_MISSING", "no frozen gate-parameter snapshot")]
    out: list[dict[str, Any]] = []
    for k in GATE_REQUIRED:
        if not g.get(k):
            out.append(_flag("GATE_FIELD_MISSING", f"gate.{k} missing", field=k))
    params = g.get("gate_params")
    if not isinstance(params, Mapping) or not params:
        out.append(_flag("GATE_FIELD_MISSING", "gate.gate_params missing", field="gate_params"))
    else:
        for grp, keys in GATE_PARAM_GROUPS.items():
            if not any(k in params for k in keys):
                out.append(_flag("GATE_PARAM_GROUP_MISSING", f"no {grp} field in gate_params", group=grp))
        want = g.get("gate_params_sha256")
        if want and gate_params_hash(params) != want:
            out.append(_flag("GATE_HASH_MISMATCH", "gate_params mutated vs frozen sha256",
                             expected=want, actual=gate_params_hash(params)))
    frozen, started = _ts(g.get("frozen_at")), _ts(r.get("trial_started_at"))
    if g.get("frozen_at") and frozen is None:
        out.append(_flag("GATE_FROZEN_AT_UNPARSEABLE", "gate.frozen_at not ISO8601"))
    elif frozen and started and (frozen.tzinfo is None) == (started.tzinfo is None) and frozen > started:
        out.append(_flag("GATE_FROZEN_AFTER_TRIAL", "gate frozen after trial start (post-hoc threshold drift)",
                         frozen_at=g.get("frozen_at"), trial_started_at=r.get("trial_started_at")))
    return out


def _check_aa(r: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float | None]:
    aa = r.get("aa_noise_floor")
    if not isinstance(aa, Mapping):
        return [_flag("AA_FLOOR_MISSING", "no alternating A/A noise-floor metadata")], None
    out: list[dict[str, Any]] = []
    for k in AA_REQUIRED:
        if aa.get(k) is None or aa.get(k) == "":
            out.append(_flag("AA_FIELD_MISSING", f"aa_noise_floor.{k} missing", field=k))
    if aa.get("alternating") is not True:
        out.append(_flag("AA_NOT_ALTERNATING", "A/A arms not alternating"))
    if aa.get("same_window") is False:
        out.append(_flag("AA_NOT_SAME_WINDOW", "A/A floor not taken in the same window as the trial"))
    n = _num(aa.get("n_pairs"))
    if n is not None and n < 2:
        out.append(_flag("AA_TOO_FEW_PAIRS", "n_pairs < 2", n_pairs=n))
    floor = _num(aa.get("floor_pct"))
    if floor is not None and floor < 0:
        out.append(_flag("AA_FLOOR_INVALID", "floor_pct negative", floor_pct=floor))
        floor = None
    return out, floor


def _check_incumbent(r: Mapping[str, Any], aa_missing: bool) -> list[dict[str, Any]]:
    inc = r.get("incumbent")
    inc = inc if isinstance(inc, Mapping) else {}
    out: list[dict[str, Any]] = []
    n = _num(inc.get("n_confirm"))
    if n is None or n < 2:
        out.append(_flag("INCUMBENT_UNREPLICATED",
                         "incumbent from un-replicated single-shot high-water mark (winner's curse)",
                         n_incumbent_confirm=n))
    elif aa_missing:
        out.append(_flag("INCUMBENT_NO_AA_FLOOR", "incumbent replicated but no alternating A/A floor"))
    base, now = _num(inc.get("baseline")), _num(inc.get("remeasured"))
    if base is not None and now is not None:
        tol = _num(inc.get("drift_tolerance_pct")) or DEFAULT_DRIFT_TOL_PCT
        if base > 0 and now < base * (1 - tol / 100.0):
            out.append(_flag("INCUMBENT_REGRESSION_TO_MEAN",
                             "incumbent re-measured below its originally recorded baseline",
                             baseline=base, remeasured=now, drop_pct=round((base - now) / base * 100, 4)))
    return out


def _check_candidate(r: Mapping[str, Any], floor: float | None) -> list[dict[str, Any]]:
    c = r.get("candidate")
    c = c if isinstance(c, Mapping) else {}
    delta = _num(c.get("delta_pct"))
    if delta is None:
        return [_flag("CANDIDATE_DELTA_MISSING", "candidate.delta_pct missing")]
    out: list[dict[str, Any]] = []
    if floor is not None and abs(delta) <= floor:
        out.append(_flag("DELTA_WITHIN_AA_FLOOR", "|delta| <= alternating A/A floor", delta_pct=delta, floor_pct=floor))
    lo, hi = _num(c.get("ci_low")), _num(c.get("ci_high"))
    if lo is not None and hi is not None:
        if lo <= 0 <= hi:
            out.append(_flag("CI_OVERLAPS_ZERO", "candidate CI overlaps zero", ci_low=lo, ci_high=hi))
        elif floor is not None and min(abs(lo), abs(hi)) <= floor:
            out.append(_flag("CI_OVERLAPS_FLOOR", "candidate CI overlaps the A/A floor",
                             ci_low=lo, ci_high=hi, floor_pct=floor))
    return out


def review_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return a structured verdict dict for one receipt."""
    loop_f = _check_loop(receipt)
    gate_f = _check_gate(receipt)
    aa_f, floor = _check_aa(receipt)
    aa_missing = any(f["code"] == "AA_FLOOR_MISSING" for f in aa_f)
    warn_f = aa_f + _check_incumbent(receipt, aa_missing) + _check_candidate(receipt, floor)
    if loop_f:
        verdict = REJECT_LOOP
    elif gate_f:
        verdict = REJECT_GATE
    elif warn_f:
        verdict = WARN
    else:
        verdict = PASS_REVIEW
    flags = loop_f + gate_f + warn_f
    checklist = [f"[{'FAIL' if f in loop_f + gate_f else 'WARN'}] {f['code']}: {f['message']}" for f in flags]
    if not flags:
        checklist = ["[ OK ] all noisy-incumbent checks clear"]
    return {"schema": SCHEMA, "verdict": verdict, "exit_code": EXIT_CODES[verdict],
            "flags": flags, "checklist": checklist}


def review_file(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, Mapping):
        raise ValueError("receipt must be a JSON object")
    res = review_receipt(data)
    res["path"] = str(path)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipts", nargs="+", help="receipt JSON files")
    ap.add_argument("--quiet", action="store_true", help="JSON only, no checklist lines")
    args = ap.parse_args(argv)
    worst, results = 0, []
    for p in args.receipts:
        try:
            res = review_file(p)
        except (OSError, ValueError) as e:
            print(f"error: {p}: {e}", file=sys.stderr)
            return 3
        results.append(res)
        worst = max(worst, res["exit_code"])
        if not args.quiet:
            print(f"{p}: {res['verdict']}", file=sys.stderr)
            for line in res["checklist"]:
                print("  " + line, file=sys.stderr)
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2, sort_keys=True))
    return worst


if __name__ == "__main__":
    sys.exit(main())
