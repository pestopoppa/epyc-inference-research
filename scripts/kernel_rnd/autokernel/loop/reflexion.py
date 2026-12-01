"""AK-PM-17: KernelAgent-style reflexion fields on the per-round (attempt) record.

Write-side and observe-only.  Nothing here selects, orders, gates or budgets work; the
planner prompt is NOT changed (the planner does not yet declare an expected outcome, so
`expected_outcome` is null on every row until something declares one).

Per-round fields (`intake-1243#record` schema), all nullable, never invented:

  expected_outcome      what the proposer DECLARED before the run: {"direction":
                        "improve"|"no_change"|"regress", "min_effect_fraction": float|None}
  actual_outcome        derived from the measured Comparison only: {"effect_fraction",
                        "noise_floor_pct", "decisive", "status"}; null without a Comparison
  was_fix_effective     decisive improvement -> True; decisive non-improvement or a result
                        inside the instrument's floor -> False; null when undecidable
                        (uncalibrated surface / kv mismatch / no Comparison)
  was_diagnosis_correct estimate-vs-achieved: the declared expectation compared with the
                        actual outcome; null whenever either side is missing
  lessons / avoid_patterns / try_patterns
                        optional free-text lists declared by the critic or planner; linted
                        here (bounded, non-empty strings), never synthesised

`diagnosis_accuracy` is the statistic the loop could not compute before: correct over rows
whose diagnosis is KNOWN, reported with its coverage so a tiny known subset is not read as
a rate.  `broadcast_view` is the pure next-round digest every worker may be handed; wiring
it into a prompt is a separate, planner-facing change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "reflexion.v1"
REPORT_SCHEMA = "epyc.autokernel.reflexion_gpa_report.v1"
C4_TELEMETRY_FILENAMES = ("c4-rule-telemetry.jsonl", "c4_rule_telemetry.jsonl")
DIRECTIONS = ("improve", "no_change", "regress")
LIST_KEYS = ("lessons", "avoid_patterns", "try_patterns")
MAX_ITEMS = 5
MAX_CHARS = 300


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value \
        and abs(value) != float("inf")


def lint_expected(expected: Any) -> list[str]:
    """Violations of a declared expected_outcome ([] when valid or None)."""
    if expected is None:
        return []
    if not isinstance(expected, Mapping):
        return ["expected_outcome must be an object or null"]
    errors = []
    if expected.get("direction") not in DIRECTIONS:
        errors.append(f"expected_outcome.direction must be one of {DIRECTIONS}")
    floor = expected.get("min_effect_fraction")
    if floor is not None and not (_is_num(floor) and floor >= 0):
        errors.append("expected_outcome.min_effect_fraction must be a non-negative number or null")
    extra = set(expected) - {"direction", "min_effect_fraction"}
    if extra:
        errors.append(f"expected_outcome has unknown keys {sorted(extra)}")
    return errors


def lint_lists(declared: Mapping[str, Any]) -> list[str]:
    errors = []
    for key in LIST_KEYS:
        items = declared.get(key, [])
        if not isinstance(items, (list, tuple)):
            errors.append(f"{key} must be a list")
            continue
        if len(items) > MAX_ITEMS:
            errors.append(f"{key} has more than {MAX_ITEMS} items")
        for item in items:
            if not isinstance(item, str) or not item.strip():
                errors.append(f"{key} items must be non-empty strings")
            elif len(item) > MAX_CHARS:
                errors.append(f"{key} item exceeds {MAX_CHARS} characters")
    return errors


def actual_outcome(comparison: Any, status: str | None) -> dict | None:
    """Measured facts only; null when the round carried no Comparison."""
    if comparison is None:
        return None
    return {"effect_fraction": comparison.effect,
            "noise_floor_pct": comparison.noise_floor_pct,
            "decisive": comparison.decisive, "status": status}


def fix_effective(actual: Mapping[str, Any] | None) -> bool | None:
    if actual is None or actual["decisive"] is None:
        return None
    return bool(actual["decisive"]) and actual["effect_fraction"] > 0


def diagnosis_correct(expected: Mapping[str, Any] | None,
                      actual: Mapping[str, Any] | None) -> bool | None:
    """Declared expectation vs measured outcome; null unless both sides exist."""
    if expected is None or actual is None or actual["decisive"] is None:
        return None
    effect, decisive = actual["effect_fraction"], bool(actual["decisive"])
    direction = expected["direction"]
    if direction == "improve":
        floor = expected.get("min_effect_fraction")
        return decisive and effect > 0 and (floor is None or effect >= floor)
    if direction == "regress":
        return decisive and effect < 0
    return not decisive          # no_change: the result stayed inside the floor


def build(comparison: Any, status: str | None, declared: Mapping[str, Any] | None = None) -> dict:
    """The row's `reflexion` object. `declared` may carry expected_outcome and the lists;
    an invalid declaration is dropped to null and its violations recorded, never repaired."""
    declared = dict(declared or {})
    errors = lint_expected(declared.get("expected_outcome")) + lint_lists(declared)
    bad_expected = bool(lint_expected(declared.get("expected_outcome")))
    expected = None if bad_expected else declared.get("expected_outcome")
    actual = actual_outcome(comparison, status)
    row = {"schema": SCHEMA, "expected_outcome": dict(expected) if expected else None,
           "actual_outcome": actual,
           "was_fix_effective": fix_effective(actual),
           "was_diagnosis_correct": diagnosis_correct(expected, actual)}
    for key in LIST_KEYS:
        items = declared.get(key)
        ok = isinstance(items, (list, tuple)) and not lint_lists({key: items})
        row[key] = [s.strip() for s in items] if ok else []
    row["lint_violations"] = errors
    return row


def diagnosis_accuracy(rows: Iterable[Mapping[str, Any]]) -> dict:
    """Correct / known over rows carrying a reflexion object; `coverage` = known / total."""
    total = known = correct = 0
    for row in rows:
        ref = row.get("reflexion")
        if not isinstance(ref, Mapping):
            continue
        total += 1
        value = ref.get("was_diagnosis_correct")
        if value is not None:
            known += 1
            correct += bool(value)
    return {"rows": total, "known": known, "correct": correct,
            "accuracy": (correct / known) if known else None,
            "coverage": (known / total) if total else None}


def broadcast_view(rows: Iterable[Mapping[str, Any]], limit: int = 10) -> dict:
    """De-duplicated avoid/try/lesson text from the latest `limit` reflexion rows, newest
    first; the digest a next round's workers could all be shown.  Pure, bounded."""
    out: dict[str, list[str]] = {key: [] for key in LIST_KEYS}
    seen = 0
    for row in reversed(list(rows)):
        ref = row.get("reflexion")
        if not isinstance(ref, Mapping):
            continue
        seen += 1
        if seen > limit:
            break
        for key in LIST_KEYS:
            for item in ref.get(key) or []:
                if item not in out[key]:
                    out[key].append(item)
    return out


def _empty_estimate_vs_achieved(*, status: str = "absent",
                                error: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema": "epyc.autokernel.c4_rule_telemetry_fold.v1",
        "status": status,
        "n": 0,
        "mean_rel_error": None,
        "worst_rel_error": None,
        "tasks": 0,
        "tasks_measured": 0,
        "rules": {},
        "note": "mean_rel_error is NOT the accuracy of any single prediction; read worst_rel_error",
    }
    if error is not None:
        out["error"] = error
    return out


def _normalize_c4_fold(fold_data: Mapping[str, Any]) -> dict[str, Any]:
    """Extract GPA estimate-vs-achieved statistics from a C4 fold or error summary."""
    err = fold_data.get("estimate_error")
    err_map = err if isinstance(err, Mapping) else fold_data
    n = int(err_map.get("n") or 0)
    mean_rel = err_map.get("mean_rel_error", err_map.get("mean"))
    worst_rel = err_map.get("worst_rel_error", err_map.get("worst"))
    rules_in = fold_data.get("rules")
    rules_out: dict[str, Any] = {}
    if isinstance(rules_in, Mapping):
        for rule_id, row in sorted(rules_in.items()):
            if isinstance(row, Mapping) and isinstance(row.get("estimate_error"), Mapping):
                rules_out[str(rule_id)] = dict(row["estimate_error"])
    return {
        "schema": str(fold_data.get("schema") or "epyc.autokernel.c4_rule_telemetry_fold.v1"),
        "status": "present" if n > 0 else "empty",
        "n": n,
        "mean_rel_error": mean_rel if n > 0 else None,
        "worst_rel_error": worst_rel if n > 0 else None,
        "tasks": int(fold_data.get("tasks") or 0),
        "tasks_measured": int(fold_data.get("tasks_measured") or 0),
        "rules": rules_out,
        "note": str(fold_data.get("note")
                    or "mean_rel_error is NOT the accuracy of any single prediction; read worst_rel_error"),
    }


def resolve_estimate_vs_achieved(
    *,
    c4_fold: Mapping[str, Any] | None = None,
    c4_records: Iterable[Any] | None = None,
    c4_telemetry_paths: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Resolve RVP-C4-11 GPA estimate-vs-achieved stats; never invents absent telemetry."""
    if c4_fold is not None:
        return _normalize_c4_fold(c4_fold)
    from .. import c4_rule_telemetry

    try:
        if c4_records is not None:
            records = [
                r if isinstance(r, c4_rule_telemetry.RuleRecord)
                else c4_rule_telemetry.RuleRecord.from_dict(r)
                for r in c4_records
            ]
            return _normalize_c4_fold(c4_rule_telemetry.fold(records))
        if c4_telemetry_paths is not None:
            existing = [Path(p) for p in c4_telemetry_paths if Path(p).is_file()]
            if not existing:
                return _empty_estimate_vs_achieved(status="absent")
            records = c4_rule_telemetry.load_records(existing)
            return _normalize_c4_fold(c4_rule_telemetry.fold(records))
    except Exception as exc:
        return _empty_estimate_vs_achieved(
            status="error", error=f"{type(exc).__name__}: {exc}")
    return _empty_estimate_vs_achieved(status="absent")


def diagnosis_and_estimate_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    c4_fold: Mapping[str, Any] | None = None,
    c4_records: Iterable[Any] | None = None,
    c4_telemetry_paths: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """AK-PM-17-S3: report reflexion.diagnosis_accuracy next to RVP-C4-11 estimate-vs-achieved."""
    return {
        "schema": REPORT_SCHEMA,
        "diagnosis_accuracy": diagnosis_accuracy(rows),
        "estimate_vs_achieved": resolve_estimate_vs_achieved(
            c4_fold=c4_fold,
            c4_records=c4_records,
            c4_telemetry_paths=c4_telemetry_paths,
        ),
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Human-readable side-by-side summary of diagnosis_accuracy and estimate_vs_achieved."""
    diag = report.get("diagnosis_accuracy") or {}
    est = report.get("estimate_vs_achieved") or {}
    acc = f"{diag['accuracy']:.1%}" if diag.get("accuracy") is not None else "n/a"
    cov = f"{diag['coverage']:.1%}" if diag.get("coverage") is not None else "null"
    mean_err = (f"{est['mean_rel_error']:.1%}"
                if est.get("mean_rel_error") is not None else "n/a")
    worst_err = (f"{est['worst_rel_error']:.1%}"
                 if est.get("worst_rel_error") is not None else "n/a")
    return (
        f"diagnosis_accuracy: {acc} ({diag.get('correct', 0)}/{diag.get('known', 0)} known, "
        f"rows={diag.get('rows', 0)}, coverage={cov}) | "
        f"estimate_vs_achieved [{est.get('status', 'absent')}]: "
        f"n={est.get('n', 0)}, mean_rel_error={mean_err}, worst_rel_error={worst_err}"
    )


def default_c4_telemetry_paths(store_root: Path | str) -> list[Path]:
    root = Path(store_root)
    return [root / name for name in C4_TELEMETRY_FILENAMES if (root / name).is_file()]


def load_store_rows(store_root: Path | str) -> list[dict[str, Any]]:
    """Read attempt JSON payloads from <store_root>/experiments.db (read-only)."""
    db_path = Path(store_root) / "experiments.db"
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        rows = []
        for (payload,) in conn.execute("SELECT payload FROM experiments ORDER BY rowid"):
            try:
                obj = json.loads(payload)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(obj, dict):
                rows.append(obj)
        return rows
    finally:
        conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report reflexion diagnosis_accuracy next to GPA estimate-vs-achieved.")
    parser.add_argument("store_root", type=Path)
    parser.add_argument("--c4-telemetry", nargs="*", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    paths = (list(args.c4_telemetry) if args.c4_telemetry is not None
             else default_c4_telemetry_paths(args.store_root))
    report = diagnosis_and_estimate_report(
        load_store_rows(args.store_root),
        c4_telemetry_paths=paths or None,
    )
    if args.json:
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
