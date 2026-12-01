#!/usr/bin/env python3
"""Summarize Terminal-Bench 2.1 run results with unsound-task provenance filtering.

Implements benchmark-suites.md:TB21-UNSOUND (provenance: intake-2791):
- Loads and validates `benchmarks/terminal_bench/tb21_unsound_tasks.yaml` fail-closed.
- Reports `full_rate` (`passed / total`) alongside `sound_subset_rate` (excluding
  upstream-tracked TB2.1 unsound tasks) and `strict_sound_subset_rate` (excluding both
  upstream-tracked and nanoeval-reported unsound tasks).
- Explicitly lists every flagged unsound task observed in the run with category and link.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "benchmarks" / "terminal_bench" / "tb21_unsound_tasks.yaml"

VALID_CATEGORIES = frozenset({"upstream_issue", "nanoeval_reported"})
REQUIRED_TASK_FIELDS = ("task", "category", "upstream_url", "provenance", "summary")


class UnsoundRegistryError(ValueError):
    """Raised when the unsound-task registry is missing, unreadable, or malformed."""


class TBRunResultsError(ValueError):
    """Raised when Terminal-Bench run results cannot be parsed."""


@dataclass(frozen=True)
class UnsoundTaskEntry:
    task: str
    category: str
    upstream_url: str
    provenance: str
    summary: str
    upstream_ref: str = ""
    task_checksum: str = ""


@dataclass(frozen=True)
class FlaggedRunTask:
    task: str
    outcome: str
    category: str
    upstream_url: str
    provenance: str


@dataclass(frozen=True)
class TBSummary:
    total_records: int
    passed: int
    failed: int
    errored: int
    full_denominator: int
    full_rate: float | None
    sound_denominator: int
    sound_passed: int
    sound_failed: int
    sound_errored: int
    sound_subset_rate: float | None
    strict_sound_denominator: int
    strict_sound_passed: int
    strict_sound_failed: int
    strict_sound_errored: int
    strict_sound_subset_rate: float | None
    upstream_unsound_in_run: tuple[FlaggedRunTask, ...]
    nanoeval_reported_in_run: tuple[FlaggedRunTask, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["upstream_unsound_in_run"] = [asdict(item) for item in self.upstream_unsound_in_run]
        payload["nanoeval_reported_in_run"] = [asdict(item) for item in self.nanoeval_reported_in_run]
        return payload


def load_unsound_registry(path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, UnsoundTaskEntry]:
    """Load and strictly validate the TB2.1 unsound-task provenance registry."""
    if not path.is_file():
        raise UnsoundRegistryError(f"Unsound-task registry not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise UnsoundRegistryError(f"Malformed YAML in unsound-task registry {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise UnsoundRegistryError(f"Unsound-task registry must be a mapping, got {type(raw).__name__}")

    tasks = raw.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise UnsoundRegistryError("Unsound-task registry must contain a non-empty 'tasks' list")

    entries: dict[str, UnsoundTaskEntry] = {}
    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            raise UnsoundRegistryError(f"Registry tasks[{idx}] must be a mapping")
        for field_name in REQUIRED_TASK_FIELDS:
            val = item.get(field_name)
            if not isinstance(val, str) or not val.strip():
                raise UnsoundRegistryError(
                    f"Registry tasks[{idx}] missing non-empty string field '{field_name}'"
                )

        task_name = item["task"].strip()
        if task_name in entries:
            raise UnsoundRegistryError(f"Duplicate task entry in unsound registry: '{task_name}'")

        category = item["category"].strip()
        if category not in VALID_CATEGORIES:
            raise UnsoundRegistryError(
                f"Invalid category '{category}' for task '{task_name}'; expected one of {sorted(VALID_CATEGORIES)}"
            )

        upstream_url = item["upstream_url"].strip()
        if not upstream_url.startswith("https://"):
            raise UnsoundRegistryError(
                f"Invalid upstream_url '{upstream_url}' for task '{task_name}'; expected https:// URL"
            )

        entries[task_name] = UnsoundTaskEntry(
            task=task_name,
            category=category,
            upstream_url=upstream_url,
            provenance=item["provenance"].strip(),
            summary=item["summary"].strip(),
            upstream_ref=str(item.get("upstream_ref", "")).strip(),
            task_checksum=str(item.get("task_checksum", "")).strip(),
        )

    return entries


def _normalize_outcome(record: dict[str, Any], task_name: str) -> str:
    """Normalize diverse TB / Harbor task outcome encodings to passed|failed|errored."""
    for key in ("outcome", "status", "result"):
        raw = record.get(key)
        if isinstance(raw, str) and raw.strip():
            norm = raw.strip().lower()
            if norm in {"pass", "passed", "ok", "success", "succeeded"}:
                return "passed"
            if norm in {"fail", "failed", "failure"}:
                return "failed"
            if norm in {"error", "errored", "infra_error", "timeout_error"}:
                return "errored"
            raise TBRunResultsError(f"Unrecognized outcome '{raw}' for task '{task_name}'")

    if "passed" in record:
        passed_val = record["passed"]
        if isinstance(passed_val, bool):
            return "passed" if passed_val else "failed"
        raise TBRunResultsError(f"Non-boolean 'passed' value for task '{task_name}'")

    if "reward" in record and isinstance(record["reward"], (int, float)):
        return "passed" if float(record["reward"]) >= 1.0 else "failed"

    raise TBRunResultsError(f"Record for task '{task_name}' has no outcome/status/passed/reward field")


def _extract_task_name(record: dict[str, Any], index: int) -> str:
    for key in ("task", "task_id", "task_name", "name", "id"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise TBRunResultsError(f"Result record at index {index} is missing task identifier")


def parse_tb_results(raw: Any) -> list[tuple[str, str]]:
    """Parse TB run results into a list of (task_name, outcome) pairs."""
    records: list[dict[str, Any]] = []

    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise TBRunResultsError(f"Result entry at index {idx} must be a JSON object")
            records.append(item)
    elif isinstance(raw, dict):
        container_key = next(
            (k for k in ("results", "tasks", "trials", "attempts") if k in raw),
            None,
        )
        if container_key is not None:
            inner = raw[container_key]
            if isinstance(inner, list):
                return parse_tb_results(inner)
            if isinstance(inner, dict):
                return parse_tb_results(inner)
            raise TBRunResultsError(f"Field '{container_key}' must be a list or mapping")

        # Mapping of {task_id: outcome_str | bool | dict}
        out: list[tuple[str, str]] = []
        for task_key, val in raw.items():
            task_name = str(task_key).strip()
            if not task_name:
                raise TBRunResultsError("Empty task key in results mapping")
            if isinstance(val, dict):
                out.append((task_name, _normalize_outcome(val, task_name)))
            elif isinstance(val, bool):
                out.append((task_name, "passed" if val else "failed"))
            elif isinstance(val, str):
                out.append((task_name, _normalize_outcome({"outcome": val}, task_name)))
            else:
                raise TBRunResultsError(f"Unsupported result value type for '{task_name}'")
        if not out:
            raise TBRunResultsError("Run results mapping is empty")
        return out
    else:
        raise TBRunResultsError(f"Run results must be list or object, got {type(raw).__name__}")

    if not records:
        raise TBRunResultsError("Run results list is empty")

    return [
        (task_name := _extract_task_name(rec, idx), _normalize_outcome(rec, task_name))
        for idx, rec in enumerate(records)
    ]


def load_tb_results_file(path: Path) -> list[tuple[str, str]]:
    """Load TB run results from a JSON or JSONL file."""
    if not path.is_file():
        raise TBRunResultsError(f"Results file not found: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise TBRunResultsError(f"Results file is empty: {path}")

    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
        return parse_tb_results(items)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TBRunResultsError(f"Invalid JSON in {path}: {exc}") from exc
    return parse_tb_results(data)


def _rate(passed: int, denom: int) -> float | None:
    return round(passed / denom, 6) if denom > 0 else None


def summarize_tb_run(
    results: list[tuple[str, str]],
    registry: dict[str, UnsoundTaskEntry],
) -> TBSummary:
    """Compute full, sound-subset, and strict-sound-subset pass rates."""
    if not results:
        raise TBRunResultsError("Cannot summarize empty results")

    passed = failed = errored = 0
    sound_passed = sound_failed = sound_errored = 0
    strict_passed = strict_failed = strict_errored = 0
    upstream_flagged: list[FlaggedRunTask] = []
    nanoeval_flagged: list[FlaggedRunTask] = []

    for task_name, outcome in results:
        entry = registry.get(task_name)
        is_upstream = entry is not None and entry.category == "upstream_issue"
        is_nanoeval = entry is not None and entry.category == "nanoeval_reported"

        if outcome == "passed":
            passed += 1
        elif outcome == "failed":
            failed += 1
        elif outcome == "errored":
            errored += 1
        else:
            raise TBRunResultsError(f"Unexpected normalized outcome '{outcome}'")

        if not is_upstream:
            if outcome == "passed":
                sound_passed += 1
            elif outcome == "failed":
                sound_failed += 1
            else:
                sound_errored += 1

        if not is_upstream and not is_nanoeval:
            if outcome == "passed":
                strict_passed += 1
            elif outcome == "failed":
                strict_failed += 1
            else:
                strict_errored += 1

        if entry is not None:
            flagged = FlaggedRunTask(
                task=task_name,
                outcome=outcome,
                category=entry.category,
                upstream_url=entry.upstream_url,
                provenance=entry.provenance,
            )
            if is_upstream:
                upstream_flagged.append(flagged)
            else:
                nanoeval_flagged.append(flagged)

    full_denom = passed + failed
    sound_denom = sound_passed + sound_failed
    strict_denom = strict_passed + strict_failed

    upstream_flagged.sort(key=lambda item: item.task)
    nanoeval_flagged.sort(key=lambda item: item.task)

    return TBSummary(
        total_records=len(results),
        passed=passed,
        failed=failed,
        errored=errored,
        full_denominator=full_denom,
        full_rate=_rate(passed, full_denom),
        sound_denominator=sound_denom,
        sound_passed=sound_passed,
        sound_failed=sound_failed,
        sound_errored=sound_errored,
        sound_subset_rate=_rate(sound_passed, sound_denom),
        strict_sound_denominator=strict_denom,
        strict_sound_passed=strict_passed,
        strict_sound_failed=strict_failed,
        strict_sound_errored=strict_errored,
        strict_sound_subset_rate=_rate(strict_passed, strict_denom),
        upstream_unsound_in_run=tuple(upstream_flagged),
        nanoeval_reported_in_run=tuple(nanoeval_flagged),
    )


def _fmt_rate(rate: float | None, num: int, denom: int) -> str:
    if rate is None:
        return f"N/A ({num}/{denom})"
    return f"{rate * 100:.2f}% ({num}/{denom})"


def format_tb_summary(summary: TBSummary) -> str:
    """Format a human-readable Terminal-Bench summary showing full vs sound rates side by side."""
    full_str = _fmt_rate(summary.full_rate, summary.passed, summary.full_denominator)
    sound_str = _fmt_rate(summary.sound_subset_rate, summary.sound_passed, summary.sound_denominator)
    strict_str = _fmt_rate(
        summary.strict_sound_subset_rate,
        summary.strict_sound_passed,
        summary.strict_sound_denominator,
    )

    lines = [
        "Terminal-Bench 2.1 Summary (intake-2791 unsound-task audit)",
        (
            f"Rates | full_rate: {full_str} | sound_subset_rate: {sound_str} "
            f"| strict_sound_subset_rate: {strict_str}"
        ),
        (
            f"Counts | total_records={summary.total_records} "
            f"passed={summary.passed} failed={summary.failed} errored={summary.errored}"
        ),
    ]

    if summary.upstream_unsound_in_run:
        lines.append("Flagged upstream_issue tasks in run (excluded from sound_subset_rate):")
        for item in summary.upstream_unsound_in_run:
            lines.append(
                f"  - {item.task} [{item.outcome}] ({item.provenance}, {item.upstream_url})"
            )
    else:
        lines.append("Flagged upstream_issue tasks in run: none")

    if summary.nanoeval_reported_in_run:
        lines.append(
            "Flagged nanoeval_reported tasks in run (also excluded from strict_sound_subset_rate):"
        )
        for item in summary.nanoeval_reported_in_run:
            lines.append(
                f"  - {item.task} [{item.outcome}] ({item.provenance}, {item.upstream_url})"
            )
    else:
        lines.append("Flagged nanoeval_reported tasks in run: none")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize Terminal-Bench 2.1 results with sound-subset filtering."
    )
    parser.add_argument("results", type=Path, help="Path to TB run results JSON or JSONL file")
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to tb21_unsound_tasks.yaml registry",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary instead of text")
    args = parser.parse_args(argv)

    try:
        registry = load_unsound_registry(args.registry)
        results = load_tb_results_file(args.results)
        summary = summarize_tb_run(results, registry)
    except (UnsoundRegistryError, TBRunResultsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(format_tb_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
