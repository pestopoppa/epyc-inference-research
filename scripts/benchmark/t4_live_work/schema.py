"""Schema, PII scrubbing, validation and manifest for ``t4.live_work.v1``."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SCHEMA = "t4.live_work.v1"
ARCHETYPES = (
    "pinned_bugfix",
    "log_forensics",
    "diff_review",
    "dispatch_scoping",
    "codebase_audit",
    "tool_compaction",
)
CUTOFF_DATE = "2026-11-25"  # sealed T4 eval: source_date >= CUTOFF_DATE; earlier = UFH/train
DIFFICULTIES = ("frontdoor", "coder", "architect")
REQUIRED_KEYS = (
    "schema", "task_id", "archetype", "difficulty", "requires_worktree",
    "provenance", "prompt", "context", "oracle", "gold_answer",
)
PROVENANCE_KEYS = ("source_kind", "source_date", "repo", "parent_sha", "fix_sha", "session_ref")
TASK_ID_RE = re.compile(r"^t4_(" + "|".join(ARCHETYPES) + r")_[0-9a-f]{8}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----)?", re.S)),
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}")),
    ("api_key_ghp", re.compile(r"\bghp_[A-Za-z0-9]{8,}")),
    ("api_key_aiza", re.compile(r"\bAIza[0-9A-Za-z_\-]{8,}")),
    ("oauth_ya29", re.compile(r"\bya29\.[0-9A-Za-z_\-.]{8,}")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b")),
    ("account_number", re.compile(r"(?<![0-9A-Za-z])\d{12,19}(?![0-9A-Za-z])")),
    ("home_path", re.compile(r"/home/(?!node(?![\w.\-]))[A-Za-z0-9_.\-]+")),
)
_REDACTIONS = {
    "private_key": "[REDACTED_PRIVATE_KEY]",
    "email": "[REDACTED_EMAIL]",
    "account_number": "[REDACTED_NUMBER]",
    "home_path": "/home/[USER]",
}


def scrub_pii(text: str) -> str:
    """Redact PII-like material from ``text``."""
    for name, pat in _PII_PATTERNS:
        text = pat.sub(_REDACTIONS.get(name, "[REDACTED_SECRET]"), text)
    return text


def has_pii(text: str) -> list[str]:
    """Return the names of PII categories detected in ``text``."""
    return [name for name, pat in _PII_PATTERNS if pat.search(text)]


def _flatten_strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _flatten_strings(k) + _flatten_strings(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _flatten_strings(v)]
    return []


def validate_task(task: dict) -> list[str]:
    """Return a list of validation errors (empty == valid)."""
    errs: list[str] = []
    if not isinstance(task, dict):
        return ["task is not a dict"]
    for k in REQUIRED_KEYS:
        if k not in task:
            errs.append(f"missing key: {k}")
    if errs:
        return errs
    if task["schema"] != SCHEMA:
        errs.append(f"bad schema: {task['schema']!r}")
    arch = task["archetype"]
    if arch not in ARCHETYPES:
        errs.append(f"bad archetype: {arch!r}")
    if not isinstance(task["task_id"], str) or not TASK_ID_RE.match(task["task_id"]):
        errs.append(f"bad task_id: {task['task_id']!r}")
    elif arch in ARCHETYPES and not task["task_id"].startswith(f"t4_{arch}_"):
        errs.append("task_id archetype mismatch")
    if task["difficulty"] not in DIFFICULTIES:
        errs.append(f"bad difficulty: {task['difficulty']!r}")
    if not isinstance(task["requires_worktree"], bool):
        errs.append("requires_worktree must be bool")
    elif task["requires_worktree"] and arch not in ("pinned_bugfix", "codebase_audit"):
        errs.append("requires_worktree only allowed for pinned_bugfix/codebase_audit")
    elif arch == "pinned_bugfix" and not task["requires_worktree"]:
        errs.append("pinned_bugfix must require worktree")
    prov = task["provenance"]
    if not isinstance(prov, dict):
        errs.append("provenance must be dict")
    else:
        for k in PROVENANCE_KEYS:
            if k not in prov:
                errs.append(f"provenance missing: {k}")
        sd = prov.get("source_date")
        if not isinstance(sd, str) or not DATE_RE.match(sd):
            errs.append(f"bad source_date: {sd!r}")
        elif sd < CUTOFF_DATE:
            errs.append(f"source_date {sd} < cutoff {CUTOFF_DATE} (reserved for UFH/train)")
    if not isinstance(task["prompt"], str) or not task["prompt"].strip():
        errs.append("prompt must be non-empty str")
    if not isinstance(task["context"], dict):
        errs.append("context must be dict")
    if not isinstance(task["oracle"], dict):
        errs.append("oracle must be dict")
    if not isinstance(task["gold_answer"], (str, dict)):
        errs.append("gold_answer must be str or dict")
    for field in ("prompt", "context", "gold_answer"):
        for s in _flatten_strings(task[field]):
            for cat in has_pii(s):
                msg = f"PII ({cat}) in {field}"
                if msg not in errs:
                    errs.append(msg)
    return errs


def compute_manifest(tasks: list[dict], jsonl_path: Path) -> dict:
    """Aggregate manifest (no raw prompt text)."""
    dates = sorted(t.get("provenance", {}).get("source_date", "") for t in tasks)
    dates = [d for d in dates if d]
    sha = hashlib.sha256(Path(jsonl_path).read_bytes()).hexdigest()
    return {
        "schema": SCHEMA,
        "cutoff_date": CUTOFF_DATE,
        "n_tasks": len(tasks),
        "by_archetype": dict(Counter(t.get("archetype") for t in tasks)),
        "by_difficulty": dict(Counter(t.get("difficulty") for t in tasks)),
        "by_source_kind": dict(Counter(t.get("provenance", {}).get("source_kind") for t in tasks)),
        "date_range": [dates[0], dates[-1]] if dates else None,
        "jsonl_sha256": sha,
        "task_ids": [t.get("task_id") for t in tasks],
    }


def load_jsonl(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


VALID_SPLITS = ("all", "dev", "holdout")


def assign_split(tasks: list[dict]) -> dict[str, str]:
    """Assign stable, archetype-stratified partitions without modifying tasks."""
    groups: dict[str, list[str]] = {}
    for task in tasks:
        groups.setdefault(task["archetype"], []).append(task["task_id"])
    return {task_id: ("holdout" if idx % 3 == 0 else "dev")
            for arch in sorted(groups)
            for idx, task_id in enumerate(sorted(groups[arch]))}


def filter_by_split(tasks: list[dict], split: str = "all") -> list[dict]:
    if split not in VALID_SPLITS:
        raise ValueError(f"invalid split: {split!r}")
    if split == "all":
        return list(tasks)
    assignments = assign_split(tasks)
    return [task for task in tasks if assignments[task["task_id"]] == split]


def summarize_results(rows: list[dict], tasks: list[dict]) -> dict:
    assignments = assign_split(tasks)
    by_arch: dict[str, list[dict]] = {}
    by_split: dict[str, list[dict]] = {"dev": [], "holdout": []}
    for row in rows:
        by_arch.setdefault(row["archetype"], []).append(row)
        by_split[assignments[row["task_id"]]].append(row)

    def stats(group: list[dict]) -> dict:
        n = len(group)
        passed = sum(bool(row.get("passed", row.get("valid", False))) for row in group)
        score = sum(row.get("score", float(bool(row.get("valid", False)))) for row in group)
        return {"n": n, "passed": passed, "mean_score": score / n if n else 0.0,
                "pass_rate": passed / n if n else 0.0}

    return {"per_archetype": {arch: stats(by_arch[arch]) for arch in sorted(by_arch)},
            "split_breakdown": {split: stats(group) for split, group in by_split.items()}}
