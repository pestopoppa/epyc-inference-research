#!/usr/bin/env python3
"""EV-35 step 1: offline LiveCodeBench contamination-window audit (no network, no inference).

Reports, per local JSON/JSONL snapshot: problem count, difficulty breakdown,
contest_date min/max/by-quarter, and the split at --cutoff (post = date >= cutoff).
Rows with a missing or unparseable date are counted as undated, never assigned a side.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

DEFAULT_CUTOFF = "2024-04-01"


def _loads_lines(path: Path, digest):
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                yield json.loads(line)


def load_rows(path: Path):
    """Return (row iterator, sha256 object); the hash is complete once rows are consumed."""
    digest = hashlib.sha256()
    if path.suffix == ".jsonl":
        return _loads_lines(path, digest), digest
    raw = path.read_bytes()
    digest.update(raw)
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON list of problem rows")
    return iter(rows), digest


def parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def summarize(rows, cutoff: date) -> dict:
    """Aggregate an iterable of (problem_id, difficulty, date | None)."""
    difficulty, quarters = Counter(), Counter()
    split = {"pre_cutoff": Counter(), "post_cutoff": Counter(), "undated": Counter()}
    ids, dates, count = set(), [], 0
    for problem_id, level, day in rows:
        count += 1
        ids.add(problem_id)
        difficulty[level] += 1
        if day is None:
            split["undated"][level] += 1
            continue
        dates.append(day)
        quarters[f"{day.year}-Q{(day.month - 1) // 3 + 1}"] += 1
        split["pre_cutoff" if day < cutoff else "post_cutoff"][level] += 1
    return {
        "problem_count": count,
        "unique_ids": len(ids),
        "difficulty": dict(sorted(difficulty.items())),
        "contest_date_min": min(dates).isoformat() if dates else None,
        "contest_date_max": max(dates).isoformat() if dates else None,
        "by_quarter": dict(sorted(quarters.items())),
        "split": {
            name: {"count": sum(c.values()), "difficulty": dict(sorted(c.items()))}
            for name, c in split.items()
        },
    }


def _normalize(row: dict, index: int):
    problem_id = row.get("question_id") or row.get("id") or row.get("slug") or index
    level = row.get("difficulty")
    if not level:  # question-pool exports carry a tier instead
        level = {"1": "easy", "2": "medium", "3": "hard"}.get(str(row.get("tier")), "unknown")
    return str(problem_id), str(level).lower(), parse_date(row.get("contest_date"))


def audit(paths, cutoff: str = DEFAULT_CUTOFF) -> dict:
    boundary = date.fromisoformat(cutoff)
    files = []
    for path in map(Path, paths):
        rows, digest = load_rows(path)
        # Keep only the three small fields: rows can be tens of MB each.
        slim = [_normalize(row, i) for i, row in enumerate(rows)]
        files.append({
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
            **summarize(slim, boundary),
        })
    return {"schema": "ev35-lcb-window-audit/1", "cutoff": cutoff, "files": files}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshots", nargs="+", help="local .json or .jsonl files")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="YYYY-MM-DD (default %(default)s)")
    parser.add_argument("--output", type=Path, help="write the receipt here instead of stdout")
    args = parser.parse_args(argv)
    text = json.dumps(audit(args.snapshots, args.cutoff), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
