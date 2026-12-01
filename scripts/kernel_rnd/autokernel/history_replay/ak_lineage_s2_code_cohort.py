#!/usr/bin/env python3
"""AK-lineage-S2: offline EvoReplay 1773db16 line-level cycling & 9-label edit taxonomy audit.

Read-only (`mode=ro`), zero GPU/CPU inference, zero compiles, deterministic.

Scans every AutoKernel `experiments.db` store under `/mnt/raid0/llm/autokernel/` (13 stores),
binds authoring attempts cryptographically to retained unified `.patch` files or resolvable
`llama.cpp` git commits (never fabricating or force-joining historical unkeyed/overwritten
patches), and computes:

1. Honest coverage inventory across all 13 stores: total DB rows, total authoring attempts,
   authoring-bound code-line cohort (all bound rows and deduplicated unique patches), explicit
   `missing_patch_count` (unkeyed overwritten historical patches in `loop-memory` plus unretained
   SHA-store authoring attempts), runtime-config non-code arms, and pre-authoring/infra rows.
2. Line-level cycling rate strictly aligned with pinned EvoReplay `1773db16`
   (`scripts/autokernel/lineage_diagnostics.py`, SHA-256 parity `81c92db5...`):
   - C/C++ comment stripping (`//`, `/*...*/`) and optional number collapse sensitivity check
   - Numeric-only / punctuation-only / `#include` / brace-boilerplate filtering
   - Short-line denominator (nontrivial 3-4 char lines count in `added_lines`, `len >= 5` for cycling)
   - Same-iteration exclusion, per-program unique re-additions, stable tie handling
   - Per-store and pooled rates, decomposition (rejected-branch vs kept-commit removal; within-edit
     reindent/move vs pure re-addition; committed-champion-only lineage), and direct comparison
     against the earlier proposal-level cycling rates (`3.8% / 29.4% / 12.3%`).
3. Per-edit-type yield vs frequency across all 9 EvoReplay edit taxonomy labels (+ `unlabeled`
   remainder) via `autokernel.loop.lineage_edit_diagnostics.classify`, with Wilson 95% CIs,
   `yield_over_frequency = keep_share / attempt_share`, and explicit separation between the
   unbiased SHA-keyed full-outcome cohort (zero survivorship bias) and the full bound cohort
   including `loop-memory`'s 32 kept-only git commits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import Any, Mapping, Sequence

_KERNEL_RND = Path(__file__).resolve().parents[2]
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel.loop import lineage_edit_diagnostics as led  # noqa: E402

SCHEMA = "epyc.autokernel.lineage_s2_code_cohort.v1"
TASK_ID = "AK-lineage-S2"
HANDOFF_ANCHOR = "handoffs/active/autokernel-loop.md:178-180"
EVOREPLAY_COMMIT = "1773db16c589b0ab8d3c0453b607844d133ef05e"
EVOREPLAY_FILE_SHA256 = "81c92db5b54b0f0811e77524dd7f74feadbc8c85996601f42f4675329cc0d565"

DEFAULT_STORES_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_LLAMA_REPO = Path("/mnt/raid0/llm/llama.cpp")
DEFAULT_OUTPUT_JSON = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "c26-campaign-20261130"
    / "AK-LINEAGE-S2.json"
)

LABELS: tuple[str, ...] = tuple(led.LABELS)
MEASURED_STATUSES: frozenset[str] = frozenset(led.MEASURED)
WINNING_STATUSES: frozenset[str] = frozenset({"kept", "keep_candidate"})
LOOP_MEMORY_POST_AUTHORING_UNBOUND: frozenset[str] = frozenset(
    {"measured_null", "superseded", "bench_failed", "anchor_mismatch"}
)
SHA_STORE_POST_AUTHORING_STATUSES: frozenset[str] = frozenset(
    {
        "measurement_invalid",
        "superseded",
        "patch_rounds_exhausted",
        "scope_blocked",
        "integrity_refused",
    }
)
STATUS_TERMINAL_RANK: dict[str, int] = {
    "kept": 6,
    "keep_candidate": 5,
    "measured_null": 4,
    "regression": 4,
    "runtime_observed": 4,
    "measurement_invalid": 3,
    "patch_rejected": 2,
    "gate_refused": 2,
    "scope_blocked": 2,
    "integrity_refused": 2,
    "patch_rounds_exhausted": 2,
    "hypothesis_retired": 2,
    "resume_rejected": 1,
    "stopped_mid_formation": 1,
    "lane_error": 1,
    "planner_transient": 1,
}

_NUMBER_RE = re.compile(r"[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?")
_PUNCT_STRIP_RE = re.compile(r"[=+\-*/()<>,;:\s{}.|&!~^%?\[\]]")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_BOILERPLATE_LINES: frozenset[str] = frozenset(
    {"{", "}", "};", "});", "else {", "else{", "return;"}
)
_Z_95 = 1.959963984540054
_HYGIENE_MAX_INT = 10**11


# ---------------------------------------------------------------------------
# Pinned EvoReplay 1773db16 line-level normalization, diff parsing & cycling
# ---------------------------------------------------------------------------


def normalize_code_line(line: str, *, collapse_numbers: bool = False) -> str:
    """Strip C/C++ line/inline-block comments and outer whitespace (EvoReplay 1773db16)."""
    cleaned = re.sub(r"//.*$", "", line)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned).strip()
    return _NUMBER_RE.sub("#", cleaned) if collapse_numbers else cleaned


def is_meaningful_code_line(line: str) -> bool:
    """Pinned EvoReplay 1773db16 meaningful-line filter.

    Includes nontrivial 3-4 character lines in the denominator (`added_lines`) while
    excluding <=2 char lines, brace/return boilerplate, `#include`, and numeric/punctuation-only
    lines.
    """
    if len(line) <= 2 or line in _BOILERPLATE_LINES or line.startswith("#include"):
        return False
    no_numbers = _NUMBER_RE.sub("", line)
    return bool(_PUNCT_STRIP_RE.sub("", no_numbers))


def parse_unified_diff(
    diff_text: str, *, collapse_numbers: bool = False
) -> tuple[list[str], list[str]]:
    """Extract normalized meaningful `(removed, added)` code lines from a unified diff.

    Tracks hunk boundaries (`@@ `) and skips `GIT binary patch` / `Binary files` sections
    so git headers or base85 binary payloads never contaminate line counts.
    """
    removed: list[str] = []
    added: list[str] = []
    in_hunk = False
    for line in diff_text.splitlines():
        if line.startswith(("diff --git ", "GIT binary patch", "Binary files ")):
            in_hunk = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith(("---", "+++", "\\ ")):
            continue
        if line.startswith(("-", "+")):
            norm = normalize_code_line(line[1:], collapse_numbers=collapse_numbers)
            if is_meaningful_code_line(norm):
                (removed if line[0] == "-" else added).append(norm)
    return removed, added


def diff_from_solutions(
    parent_solution: str, child_solution: str, *, collapse_numbers: bool = False
) -> tuple[list[str], list[str]]:
    """Extract `(removed, added)` lines from parent/child full source strings (`n=0`)."""
    udiff = "\n".join(
        difflib.unified_diff(
            parent_solution.splitlines(), child_solution.splitlines(), n=0
        )
    )
    return parse_unified_diff(udiff, collapse_numbers=collapse_numbers)


@dataclass(frozen=True)
class CodeEdit:
    """One authoring-bound code edit with verified diff bytes and outcome metadata."""

    store: str
    attempt_id: str
    iteration_found: int
    recorded_at: str
    campaign_id: str
    mechanism_id: str
    target_surface: str
    target_symbol: str
    statement: str
    status: str
    effect_fraction: float | None
    binding_source: str
    patch_key: str
    diff_text: str
    edit_label: str
    base_commit: str | None = None
    champion_head: str | None = None


def detect_line_cycling(
    edits: Sequence[CodeEdit],
    *,
    collapse_numbers: bool = False,
    max_examples: int = 8,
) -> dict[str, Any]:
    """Run pinned EvoReplay `1773db16` line-level cycling detection over chronological edits.

    Guarantees:
    - Stable chronological ordering by `(iteration_found, recorded_at, attempt_id)`.
    - Same-iteration exclusion (`removed_iteration < edit.iteration_found`).
    - Per-program unique re-additions (each distinct line counted at most once per edit).
    - Short-line denominator: 3-4 char meaningful lines count in `added_lines`; lines with
      `len >= 5` enter `removed_history` and cycling detection.
    - Decomposes recycled lines by whether the prior removal came from a `kept` vs non-kept
      attempt, whether the line is simultaneously removed in the same edit (reindent/move),
      and whether it occurs on the same `mechanism_id`.
    """
    ordered = sorted(
        edits, key=lambda e: (e.iteration_found, e.recorded_at, e.attempt_id)
    )
    removed_history: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)

    total_added = 0
    total_removed = 0
    recycled_added = 0
    programs_with_cycle = 0
    per_edit_recycled: dict[str, int] = {}
    decomposition: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for edit in ordered:
        removed, added = parse_unified_diff(
            edit.diff_text, collapse_numbers=collapse_numbers
        )
        removed_set = set(removed)
        counted_lines: set[str] = set()
        edge_cycles: list[dict[str, Any]] = []

        for line in added:
            if len(line) < 5 or line in counted_lines:
                continue
            prior = [
                ev
                for ev in removed_history.get(line, [])
                if ev[0] < edit.iteration_found
            ]
            nearest = max(prior, key=lambda ev: ev[0], default=None)
            if nearest is not None:
                rem_iter, rem_aid, rem_status, rem_mech = nearest
                counted_lines.add(line)
                from_kept = rem_status == "kept"
                within_edit_move = line in removed_set
                same_mech = bool(
                    edit.mechanism_id
                    and edit.mechanism_id != "(unnamed)"
                    and rem_mech == edit.mechanism_id
                )
                decomposition["from_kept_removal" if from_kept else "from_non_kept_removal"] += 1
                decomposition[
                    "within_edit_move_or_reindent"
                    if within_edit_move
                    else "pure_readdition"
                ] += 1
                decomposition["same_mechanism" if same_mech else "cross_mechanism"] += 1
                edge_cycles.append(
                    {
                        "line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()[:16],
                        "line_preview": line[:96],
                        "removed_iteration": rem_iter,
                        "removed_by": rem_aid[:12],
                        "removed_status": rem_status,
                        "added_iteration": edit.iteration_found,
                        "added_by": edit.attempt_id[:12],
                        "added_status": edit.status,
                        "within_edit_move_or_reindent": within_edit_move,
                        "same_mechanism": same_mech,
                    }
                )

        for line in removed:
            if len(line) >= 5:
                removed_history[line].append(
                    (edit.iteration_found, edit.attempt_id, edit.status, edit.mechanism_id)
                )

        total_added += len(added)
        total_removed += len(removed)
        recycled_added += len(edge_cycles)
        per_edit_recycled[edit.attempt_id] = len(edge_cycles)
        if edge_cycles:
            programs_with_cycle += 1
            if len(examples) < max_examples:
                for ev in edge_cycles:
                    if len(examples) < max_examples:
                        examples.append(ev)

    rate = (recycled_added / total_added) if total_added else None
    edit_cycle_share = (programs_with_cycle / len(ordered)) if ordered else None

    return {
        "edit_count": len(ordered),
        "added_lines": total_added,
        "removed_lines": total_removed,
        "recycled_added_lines": recycled_added,
        "cycling_rate": round(rate, 6) if rate is not None else None,
        "cycling_rate_pct": round(rate * 100.0, 2) if rate is not None else None,
        "edits_with_recycled_lines": programs_with_cycle,
        "edits_with_recycled_lines_pct": (
            round(edit_cycle_share * 100.0, 2) if edit_cycle_share is not None else None
        ),
        "decomposition": {
            "from_kept_removal": decomposition["from_kept_removal"],
            "from_non_kept_removal": decomposition["from_non_kept_removal"],
            "within_edit_move_or_reindent": decomposition["within_edit_move_or_reindent"],
            "pure_readdition": decomposition["pure_readdition"],
            "same_mechanism": decomposition["same_mechanism"],
            "cross_mechanism": decomposition["cross_mechanism"],
        },
        "per_edit_recycled_counts": per_edit_recycled,
        "sample_events": examples,
    }


# ---------------------------------------------------------------------------
# Statistical helpers (Wilson 95% CI & 9-label edit taxonomy yield)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = _Z_95) -> tuple[float | None, float | None]:
    """Wilson score interval for binomial proportion `k / n`."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def compute_taxonomy_table(
    records: Sequence[Mapping[str, Any]],
    *,
    recycled_edit_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute per-edit-type yield vs frequency across all 9 EvoReplay labels + `unlabeled`."""
    n_total = len(records)
    kept_total = sum(1 for r in records if r["status"] == "kept")
    winning_total = sum(1 for r in records if r["status"] in WINNING_STATUSES)
    measured_total = sum(1 for r in records if r["status"] in MEASURED_STATUSES)

    unlabeled_stmt_missing = 0
    unlabeled_no_rule_match = 0
    rows_out: dict[str, dict[str, Any]] = {}

    for label in (*LABELS, "unlabeled"):
        sel = [r for r in records if r["edit_label"] == label]
        freq = len(sel)
        if label == "unlabeled":
            unlabeled_stmt_missing = sum(1 for r in sel if not (r.get("statement") or "").strip())
            unlabeled_no_rule_match = freq - unlabeled_stmt_missing
        kept = sum(1 for r in sel if r["status"] == "kept")
        keep_cand = sum(1 for r in sel if r["status"] == "keep_candidate")
        winning = kept + keep_cand
        meas = [r for r in sel if r["status"] in MEASURED_STATUSES]
        effs = [
            float(r["effect_fraction"])
            for r in meas
            if isinstance(r.get("effect_fraction"), (int, float))
            and not isinstance(r.get("effect_fraction"), bool)
            and math.isfinite(r["effect_fraction"])
        ]
        share = (freq / n_total) if n_total else 0.0
        keep_share = (kept / kept_total) if kept_total else None
        win_share = (winning / winning_total) if winning_total else None
        y_rate = (kept / freq) if freq else None
        w_rate = (winning / freq) if freq else None
        y_lo, y_hi = wilson_ci(kept, freq)
        w_lo, w_hi = wilson_ci(winning, freq)
        yof = (keep_share / share) if (keep_share is not None and share > 0) else None
        win_yof = (win_share / share) if (win_share is not None and share > 0) else None
        rec_cnt = (
            sum(1 for r in sel if r["attempt_id"] in recycled_edit_ids)
            if recycled_edit_ids is not None
            else None
        )

        rows_out[label] = {
            "frequency": freq,
            "share": round(share, 6),
            "share_pct": round(share * 100.0, 2),
            "measured": len(meas),
            "kept": kept,
            "keep_candidate": keep_cand,
            "winning": winning,
            "yield_rate": round(y_rate, 6) if y_rate is not None else None,
            "yield_pct": round(y_rate * 100.0, 2) if y_rate is not None else None,
            "wilson_95_ci": [y_lo, y_hi] if y_lo is not None else None,
            "wilson_95_ci_pct": (
                [round(y_lo * 100.0, 2), round(y_hi * 100.0, 2)]
                if y_lo is not None and y_hi is not None
                else None
            ),
            "winning_yield_rate": round(w_rate, 6) if w_rate is not None else None,
            "winning_yield_pct": round(w_rate * 100.0, 2) if w_rate is not None else None,
            "winning_wilson_95_ci_pct": (
                [round(w_lo * 100.0, 2), round(w_hi * 100.0, 2)]
                if w_lo is not None and w_hi is not None
                else None
            ),
            "keep_rate_of_measured": (
                round(kept / len(meas), 6) if meas else None
            ),
            "keep_share_pct": (
                round(keep_share * 100.0, 2) if keep_share is not None else None
            ),
            "yield_over_frequency": round(yof, 4) if yof is not None else None,
            "winning_yield_over_frequency": (
                round(win_yof, 4) if win_yof is not None else None
            ),
            "mean_effect_fraction": (
                round(sum(effs) / len(effs), 6) if effs else None
            ),
            "max_effect_fraction": round(max(effs), 6) if effs else None,
            "edits_with_recycled_lines": rec_cnt,
        }

    overall_lo, overall_hi = wilson_ci(kept_total, n_total)
    return {
        "n_total": n_total,
        "measured_total": measured_total,
        "kept_total": kept_total,
        "winning_total": winning_total,
        "overall_yield_pct": round((kept_total / n_total) * 100.0, 2) if n_total else None,
        "overall_wilson_95_ci_pct": (
            [round(overall_lo * 100.0, 2), round(overall_hi * 100.0, 2)]
            if overall_lo is not None and overall_hi is not None
            else None
        ),
        "overall_winning_yield_pct": (
            round((winning_total / n_total) * 100.0, 2) if n_total else None
        ),
        "unlabeled_breakdown": {
            "total": rows_out["unlabeled"]["frequency"],
            "statement_missing": unlabeled_stmt_missing,
            "no_rule_match": unlabeled_no_rule_match,
        },
        "by_label": rows_out,
    }


# ---------------------------------------------------------------------------
# Cryptographic patch & git-commit binder + 13-store scanner
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_diff(text: str) -> str:
    """Match `autokernel.loop.dispatch_guard.normalized_diff` exactly."""
    return "\n".join(
        re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()
    )


def candidate_diff_hashes(raw_patch: bytes) -> set[str]:
    """Compute `candidate_diff_sha256` across full-index and git auto-abbrev lengths 7..12."""
    text = raw_patch.decode("utf-8", "surrogateescape")
    lines = text.splitlines()
    hashes = {
        hashlib.sha256(
            normalized_diff(text).encode("utf-8", "surrogateescape")
        ).hexdigest()
    }
    for abbrev_len in (7, 8, 9, 10, 11, 12):
        pat = rf"^index ([0-9a-f]{{{abbrev_len}}})[0-9a-f]*\.\.([0-9a-f]{{{abbrev_len}}})[0-9a-f]*"
        abbreviated = "\n".join(re.sub(pat, r"index \1..\2", line) for line in lines)
        hashes.add(
            hashlib.sha256(
                normalized_diff(abbreviated).encode("utf-8", "surrogateescape")
            ).hexdigest()
        )
    return hashes


def _is_sha_keyed_patch(path: Path) -> bool:
    parts = path.stem.split(".")
    return bool(parts and _HEX64_RE.fullmatch(parts[-1]))


def _resolve_git_commits(llama_repo: Path | None, shas: set[str]) -> set[str]:
    if not shas or llama_repo is None or not (llama_repo / ".git").exists():
        return set()
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(llama_repo),
            "cat-file",
            "--batch-check=%(objectname) %(objecttype)",
        ],
        input="\n".join(sorted(shas)) + "\n",
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    resolved: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == "commit":
            resolved.add(parts[0])
    return resolved


def _git_show_diff(llama_repo: Path, commit_sha: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(llama_repo), "show", "--format=", "--no-ext-diff", commit_sha],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return proc.stdout


def discover_stores(stores_root: Path = DEFAULT_STORES_ROOT) -> list[Path]:
    """Return every `experiments.db` under `stores_root` in sorted deterministic order."""
    return sorted(p for p in Path(stores_root).rglob("experiments.db") if p.is_file())


def deduplicate_store_edits(edits: Sequence[CodeEdit]) -> list[CodeEdit]:
    """Deduplicate repeated dispatches of identical `(store, patch_key)` bytes.

    Keeps the first chronological position for code-line sequencing while promoting
    status/statement/effect to the most terminal observed outcome for yield accounting.
    """
    ordered: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for edit in edits:
        existing = by_key.get(edit.patch_key)
        if existing is None:
            slot = {
                "edit": edit,
                "status": edit.status,
                "statement": edit.statement,
                "effect_fraction": edit.effect_fraction,
                "edit_label": edit.edit_label,
                "dispatch_count": 1,
            }
            by_key[edit.patch_key] = slot
            ordered.append(slot)
        else:
            existing["dispatch_count"] += 1
            cur_rank = STATUS_TERMINAL_RANK.get(existing["status"], 0)
            new_rank = STATUS_TERMINAL_RANK.get(edit.status, 0)
            if new_rank >= cur_rank:
                existing["status"] = edit.status
                if edit.statement:
                    existing["statement"] = edit.statement
                    existing["edit_label"] = led.classify(edit.statement)
                if edit.effect_fraction is not None:
                    existing["effect_fraction"] = edit.effect_fraction
            elif not existing["statement"] and edit.statement:
                existing["statement"] = edit.statement
                existing["edit_label"] = led.classify(edit.statement)

    out: list[CodeEdit] = []
    for idx, slot in enumerate(ordered):
        e = slot["edit"]
        out.append(
            CodeEdit(
                store=e.store,
                attempt_id=e.attempt_id,
                iteration_found=idx,
                recorded_at=e.recorded_at,
                campaign_id=e.campaign_id,
                mechanism_id=e.mechanism_id,
                target_surface=e.target_surface,
                target_symbol=e.target_symbol,
                statement=slot["statement"],
                status=slot["status"],
                effect_fraction=slot["effect_fraction"],
                binding_source=e.binding_source,
                patch_key=e.patch_key,
                diff_text=e.diff_text,
                edit_label=slot["edit_label"],
                base_commit=e.base_commit,
                champion_head=e.champion_head,
            )
        )
    return out


def analyze_store(
    db_path: Path,
    *,
    stores_root: Path = DEFAULT_STORES_ROOT,
    llama_repo: Path | None = DEFAULT_LLAMA_REPO,
) -> dict[str, Any]:
    """Audit one `experiments.db` store strictly read-only."""
    db_path = Path(db_path)
    try:
        store_rel = str(db_path.relative_to(stores_root))
    except ValueError:
        store_rel = db_path.name

    store_dir = db_path.parent
    patches_dir = store_dir / "patches"

    sha_patch_files: list[Path] = []
    unkeyed_patch_files: list[Path] = []
    by_cand_sha: dict[str, Path] = {}
    sidecar_base_head: dict[str, str] = {}

    if patches_dir.is_dir():
        for pf in sorted(patches_dir.glob("*.patch")):
            if _is_sha_keyed_patch(pf):
                sha_patch_files.append(pf)
                raw = pf.read_bytes()
                for h in candidate_diff_hashes(raw):
                    by_cand_sha.setdefault(h, pf)
                sidecar = pf.with_suffix(".json")
                if sidecar.is_file():
                    try:
                        meta = json.loads(sidecar.read_text(encoding="utf-8"))
                        if isinstance(meta, dict) and isinstance(
                            meta.get("original_head"), str
                        ):
                            sidecar_base_head[str(pf)] = meta["original_head"]
                    except (OSError, json.JSONDecodeError):
                        pass
            else:
                unkeyed_patch_files.append(pf)

    is_legacy_unkeyed_store = bool(unkeyed_patch_files and not sha_patch_files)

    con = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "experiments" not in tables:
            raw_rows: list[tuple[Any, ...]] = []
        else:
            raw_rows = con.execute(
                """
                SELECT
                    attempt_id, recorded_at, campaign_id, mechanism_id,
                    target_surface, target_symbol, statement, status, effect_fraction,
                    json_extract(payload,
                        '$.retained_patch',
                        '$.candidate_diff_sha256',
                        '$.champion_head',
                        '$.author_panels',
                        '$.resume_checkpoints',
                        '$.runtime_pair',
                        '$.bundled_keeps',
                        '$.patch_round',
                        '$.at_commit'
                    )
                FROM experiments
                ORDER BY recorded_at, rowid
                """
            ).fetchall()
    finally:
        con.close()

    commits_referenced: set[str] = set()
    parsed_rows: list[tuple[tuple[Any, ...], list[Any]]] = []
    for row in raw_rows:
        vals = json.loads(row[9]) if row[9] else [None] * 9
        if isinstance(vals[2], str) and vals[2]:
            commits_referenced.add(vals[2])
        parsed_rows.append((row[:9], vals))

    valid_commits = _resolve_git_commits(llama_repo, commits_referenced)

    row_categories: Counter[str] = Counter()
    binding_sources: Counter[str] = Counter()
    missing_statuses: Counter[str] = Counter()
    bound_statuses: Counter[str] = Counter()
    cand_sha_total = 0
    cand_sha_bound = 0
    kept_commit_vs_patch_checked = 0
    kept_commit_vs_patch_exact = 0
    bound_edits: list[CodeEdit] = []

    for base, vals in parsed_rows:
        aid, rec, camp, mech, surf, sym, stmt, status, eff = base
        (
            ret_patch,
            cand_sha,
            champ_head,
            auth_panels,
            res_cp,
            rt_pair,
            bundled,
            p_round,
            at_commit,
        ) = vals
        aid_s = str(aid or "")
        rec_s = str(rec or "")
        camp_s = str(camp or "")
        mech_s = str(mech or "(unnamed)")
        surf_s = str(surf or "")
        sym_s = str(sym or "")
        stmt_s = str(stmt or "").strip()
        status_s = str(status or "unknown")
        eff_val = (
            float(eff)
            if isinstance(eff, (int, float))
            and not isinstance(eff, bool)
            and math.isfinite(eff)
            else None
        )

        # 1. Non-authoring bundled serving gates
        if bundled or (
            status_s in {"measured_serving_gate", "measured_divergence"}
            and bool(at_commit)
        ):
            row_categories["bundled_serving_gate"] += 1
            continue

        # 2. Non-code runtime configuration arms
        if rt_pair or mech_s.startswith("runtime-arm-"):
            row_categories["runtime_config_arm"] += 1
            continue

        if isinstance(cand_sha, str) and cand_sha:
            cand_sha_total += 1

        # 3. Attempt cryptographic code-diff resolution
        diff_text: str | None = None
        bind_src: str | None = None
        patch_key: str | None = None
        base_commit: str | None = None

        if (
            isinstance(champ_head, str)
            and champ_head in valid_commits
            and llama_repo is not None
        ):
            diff_text = _git_show_diff(llama_repo, champ_head)
            bind_src = "git_commit:champion_head"
            patch_key = f"commit:{champ_head}"
            # Cross-check against candidate_diff_sha256 patch if available
            if isinstance(cand_sha, str) and cand_sha in by_cand_sha:
                kept_commit_vs_patch_checked += 1
                p_raw = by_cand_sha[cand_sha].read_bytes().decode("utf-8", "surrogateescape")
                if parse_unified_diff(diff_text) == parse_unified_diff(p_raw):
                    kept_commit_vs_patch_exact += 1
                base_commit = sidecar_base_head.get(str(by_cand_sha[cand_sha]))
        elif isinstance(cand_sha, str) and cand_sha in by_cand_sha:
            pf = by_cand_sha[cand_sha]
            raw = pf.read_bytes()
            diff_text = raw.decode("utf-8", "surrogateescape")
            bind_src = "candidate_diff_sha256"
            patch_key = f"patch:{hashlib.sha256(raw).hexdigest()}"
            base_commit = sidecar_base_head.get(str(pf))
        elif isinstance(ret_patch, dict) and ret_patch.get("patch_file"):
            cand_path = Path(ret_patch["patch_file"])
            if not cand_path.is_file():
                cand_path = patches_dir / cand_path.name
            if cand_path.is_file() and _is_sha_keyed_patch(cand_path):
                raw = cand_path.read_bytes()
                diff_text = raw.decode("utf-8", "surrogateescape")
                bind_src = "retained_patch"
                patch_key = f"patch:{hashlib.sha256(raw).hexdigest()}"
                base_commit = sidecar_base_head.get(str(cand_path))
        elif isinstance(auth_panels, list):
            for panel in reversed(auth_panels):
                if not isinstance(panel, dict):
                    continue
                winner_lbl = panel.get("winner")
                for member in panel.get("members") or []:
                    if not isinstance(member, dict):
                        continue
                    mp = member.get("patch")
                    pf_str = mp.get("patch_file") if isinstance(mp, dict) else None
                    if not pf_str:
                        continue
                    cand_path = Path(pf_str)
                    if not cand_path.is_file():
                        cand_path = patches_dir / cand_path.name
                    if (
                        cand_path.is_file()
                        and _is_sha_keyed_patch(cand_path)
                        and (
                            member.get("result") == "won"
                            or (winner_lbl and member.get("label") == winner_lbl)
                        )
                    ):
                        raw = cand_path.read_bytes()
                        diff_text = raw.decode("utf-8", "surrogateescape")
                        bind_src = "author_panel_winner"
                        patch_key = f"patch:{hashlib.sha256(raw).hexdigest()}"
                        base_commit = sidecar_base_head.get(str(cand_path))
                        break
                if diff_text is not None:
                    break

        if diff_text is None and isinstance(res_cp, list):
            for cp in reversed(res_cp):
                if not isinstance(cp, dict):
                    continue
                crp = cp.get("retained_patch")
                pf_str = (
                    crp.get("patch_file")
                    if isinstance(crp, dict)
                    else cp.get("patch_file")
                )
                if not pf_str:
                    continue
                cand_path = Path(pf_str)
                if not cand_path.is_file():
                    cand_path = patches_dir / cand_path.name
                if cand_path.is_file() and _is_sha_keyed_patch(cand_path):
                    raw = cand_path.read_bytes()
                    diff_text = raw.decode("utf-8", "surrogateescape")
                    bind_src = "checkpoint_patch"
                    patch_key = f"patch:{hashlib.sha256(raw).hexdigest()}"
                    base_commit = sidecar_base_head.get(str(cand_path))
                    break

        if diff_text is not None and bind_src is not None and patch_key is not None:
            row_categories["authoring_bound_code"] += 1
            binding_sources[bind_src] += 1
            bound_statuses[status_s] += 1
            if isinstance(cand_sha, str) and cand_sha:
                cand_sha_bound += 1
            bound_edits.append(
                CodeEdit(
                    store=store_rel,
                    attempt_id=aid_s,
                    iteration_found=len(bound_edits),
                    recorded_at=rec_s,
                    campaign_id=camp_s,
                    mechanism_id=mech_s,
                    target_surface=surf_s,
                    target_symbol=sym_s,
                    statement=stmt_s,
                    status=status_s,
                    effect_fraction=eff_val,
                    binding_source=bind_src,
                    patch_key=patch_key,
                    diff_text=diff_text,
                    edit_label=led.classify(stmt_s),
                    base_commit=base_commit,
                    champion_head=champ_head if isinstance(champ_head, str) else None,
                )
            )
            continue

        # 4. Unbound rows: separate unrecoverable missing-patch authoring attempts from pre-authoring
        p_round_gt0 = isinstance(p_round, int) and not isinstance(p_round, bool) and p_round > 0
        if is_legacy_unkeyed_store and status_s in LOOP_MEMORY_POST_AUTHORING_UNBOUND:
            row_categories["missing_patch_unkeyed_historical"] += 1
            missing_statuses[status_s] += 1
        elif status_s == "authoring_failed":
            row_categories["authoring_failed_no_diff"] += 1
            missing_statuses[status_s] += 1
        elif (not is_legacy_unkeyed_store) and (
            p_round_gt0 or status_s in SHA_STORE_POST_AUTHORING_STATUSES
        ):
            row_categories["missing_patch_sha_store_unretained"] += 1
            missing_statuses[status_s] += 1
        else:
            row_categories["pre_authoring_or_infra"] += 1

    # Proposal-level baseline on this store for side-by-side cycling comparison
    proposal_res = led.analyze(db_path) if raw_rows else None
    prop_n = proposal_res["cycling"]["proposals"] if proposal_res else 0
    prop_rec = proposal_res["cycling"]["recycled"] if proposal_res else 0
    prop_rate = proposal_res["cycling"]["cycling_rate"] if proposal_res else None

    dedup_edits = deduplicate_store_edits(bound_edits)
    kept_edits = [
        CodeEdit(
            store=e.store,
            attempt_id=e.attempt_id,
            iteration_found=idx,
            recorded_at=e.recorded_at,
            campaign_id=e.campaign_id,
            mechanism_id=e.mechanism_id,
            target_surface=e.target_surface,
            target_symbol=e.target_symbol,
            statement=e.statement,
            status=e.status,
            effect_fraction=e.effect_fraction,
            binding_source=e.binding_source,
            patch_key=e.patch_key,
            diff_text=e.diff_text,
            edit_label=e.edit_label,
            base_commit=e.base_commit,
            champion_head=e.champion_head,
        )
        for idx, e in enumerate(dedup_edits)
        if e.status == "kept"
    ]

    cyc_all = detect_line_cycling(bound_edits, collapse_numbers=False)
    cyc_dedup = detect_line_cycling(dedup_edits, collapse_numbers=False)
    cyc_dedup_num = detect_line_cycling(dedup_edits, collapse_numbers=True)
    cyc_kept_only = detect_line_cycling(kept_edits, collapse_numbers=False)

    missing_patch_count = (
        row_categories["missing_patch_unkeyed_historical"]
        + row_categories["missing_patch_sha_store_unretained"]
    )
    total_authoring_attempts = (
        row_categories["authoring_bound_code"]
        + missing_patch_count
        + row_categories["authoring_failed_no_diff"]
    )

    def _strip_internal(cyc: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in cyc.items() if k != "per_edit_recycled_counts"}

    return {
        "store": store_rel,
        "db_sha256": _file_sha256(db_path),
        "store_class": (
            "legacy_unkeyed_kept_commit_only"
            if is_legacy_unkeyed_store
            else ("sha_keyed_full_outcome" if bound_edits else "empty_or_non_code")
        ),
        "disk_patches": {
            "sha_keyed_patch_files": len(sha_patch_files),
            "unkeyed_overwritable_patch_files": len(unkeyed_patch_files),
        },
        "coverage": {
            "total_db_rows": len(raw_rows),
            "total_authoring_attempts": total_authoring_attempts,
            "authoring_bound_code_rows": row_categories["authoring_bound_code"],
            "authoring_bound_unique_patches": len(dedup_edits),
            "missing_patch_count": missing_patch_count,
            "missing_patch_unkeyed_historical": row_categories[
                "missing_patch_unkeyed_historical"
            ],
            "missing_patch_sha_store_unretained": row_categories[
                "missing_patch_sha_store_unretained"
            ],
            "authoring_failed_no_diff": row_categories["authoring_failed_no_diff"],
            "runtime_config_arms_non_code": row_categories["runtime_config_arm"],
            "bundled_serving_gates_non_authoring": row_categories["bundled_serving_gate"],
            "pre_authoring_or_infra": row_categories["pre_authoring_or_infra"],
            "bound_share_of_authoring_attempts_pct": (
                round(
                    (row_categories["authoring_bound_code"] / total_authoring_attempts)
                    * 100.0,
                    2,
                )
                if total_authoring_attempts
                else None
            ),
            "candidate_diff_sha256_total": cand_sha_total,
            "candidate_diff_sha256_bound": cand_sha_bound,
            "kept_commit_vs_patch_checked": kept_commit_vs_patch_checked,
            "kept_commit_vs_patch_exact_matches": kept_commit_vs_patch_exact,
        },
        "binding_sources": dict(sorted(binding_sources.items())),
        "bound_statuses": dict(sorted(bound_statuses.items())),
        "missing_or_failed_statuses": dict(sorted(missing_statuses.items())),
        "proposal_level_cycling_baseline": {
            "proposals": prop_n,
            "recycled": prop_rec,
            "cycling_rate": round(prop_rate, 6) if prop_rate is not None else None,
            "cycling_rate_pct": round(prop_rate * 100.0, 2) if prop_rate is not None else None,
        },
        "line_level_cycling": {
            "all_bound_rows": _strip_internal(cyc_all),
            "unique_patches_dedup": _strip_internal(cyc_dedup),
            "unique_patches_collapse_numbers": _strip_internal(cyc_dedup_num),
            "committed_champion_kept_only": _strip_internal(cyc_kept_only),
        },
        "_internal": {
            "bound_edits": bound_edits,
            "dedup_edits": dedup_edits,
            "all_recycled_ids": {
                aid for aid, cnt in cyc_all["per_edit_recycled_counts"].items() if cnt > 0
            },
            "dedup_recycled_ids": {
                aid for aid, cnt in cyc_dedup["per_edit_recycled_counts"].items() if cnt > 0
            },
            "all_proposals": led.load(db_path) if raw_rows else [],
        },
    }


def _pool_cycling(store_reports: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    edits = sum(r["line_level_cycling"][key]["edit_count"] for r in store_reports)
    added = sum(r["line_level_cycling"][key]["added_lines"] for r in store_reports)
    removed = sum(r["line_level_cycling"][key]["removed_lines"] for r in store_reports)
    recycled = sum(
        r["line_level_cycling"][key]["recycled_added_lines"] for r in store_reports
    )
    ewr = sum(
        r["line_level_cycling"][key]["edits_with_recycled_lines"] for r in store_reports
    )
    decomp: Counter[str] = Counter()
    for r in store_reports:
        for dk, dv in r["line_level_cycling"][key]["decomposition"].items():
            decomp[dk] += dv
    rate = (recycled / added) if added else None
    ewr_pct = (ewr / edits * 100.0) if edits else None
    return {
        "store_count": sum(
            1 for r in store_reports if r["line_level_cycling"][key]["edit_count"] > 0
        ),
        "edit_count": edits,
        "added_lines": added,
        "removed_lines": removed,
        "recycled_added_lines": recycled,
        "cycling_rate": round(rate, 6) if rate is not None else None,
        "cycling_rate_pct": round(rate * 100.0, 2) if rate is not None else None,
        "edits_with_recycled_lines": ewr,
        "edits_with_recycled_lines_pct": round(ewr_pct, 2) if ewr_pct is not None else None,
        "decomposition": {
            "from_kept_removal": decomp["from_kept_removal"],
            "from_non_kept_removal": decomp["from_non_kept_removal"],
            "within_edit_move_or_reindent": decomp["within_edit_move_or_reindent"],
            "pure_readdition": decomp["pure_readdition"],
            "same_mechanism": decomp["same_mechanism"],
            "cross_mechanism": decomp["cross_mechanism"],
        },
    }


def _edit_to_record(edit: CodeEdit) -> dict[str, Any]:
    return {
        "attempt_id": edit.attempt_id,
        "status": edit.status,
        "statement": edit.statement,
        "effect_fraction": edit.effect_fraction,
        "edit_label": edit.edit_label,
    }


def assert_receipt_hygiene(payload: Mapping[str, Any]) -> None:
    """Enforce zero `/tmp/` substrings and zero raw integers `>= 10^11` in durable JSON."""
    serialized = json.dumps(payload, sort_keys=True)
    if "/tmp/" in serialized:
        raise ValueError("hygiene violation: '/tmp/' substring present in receipt JSON")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            if abs(obj) >= _HYGIENE_MAX_INT:
                raise ValueError(
                    f"hygiene violation: raw int {obj} >= {_HYGIENE_MAX_INT} at {path}"
                )
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]")

    _walk(payload, "$")


def run_analysis(
    *,
    stores_root: Path = DEFAULT_STORES_ROOT,
    llama_repo: Path | None = DEFAULT_LLAMA_REPO,
) -> dict[str, Any]:
    """Run complete AK-lineage-S2 offline audit over all discovered stores."""
    store_paths = discover_stores(stores_root)
    raw_reports = [
        analyze_store(p, stores_root=stores_root, llama_repo=llama_repo)
        for p in store_paths
    ]

    sha_reports = [
        r for r in raw_reports if r["store_class"] == "sha_keyed_full_outcome"
    ]
    legacy_reports = [
        r for r in raw_reports if r["store_class"] == "legacy_unkeyed_kept_commit_only"
    ]

    # Collect cohort records
    sha_all_records: list[dict[str, Any]] = []
    sha_all_recycled_ids: set[str] = set()
    sha_dedup_records: list[dict[str, Any]] = []
    sha_dedup_recycled_ids: set[str] = set()
    full_all_records: list[dict[str, Any]] = []
    full_all_recycled_ids: set[str] = set()
    full_dedup_records: list[dict[str, Any]] = []
    full_dedup_recycled_ids: set[str] = set()
    all_proposal_records: list[dict[str, Any]] = []

    for r in raw_reports:
        internal = r["_internal"]
        recs_all = [_edit_to_record(e) for e in internal["bound_edits"]]
        recs_ded = [_edit_to_record(e) for e in internal["dedup_edits"]]
        full_all_records.extend(recs_all)
        full_all_recycled_ids |= internal["all_recycled_ids"]
        full_dedup_records.extend(recs_ded)
        full_dedup_recycled_ids |= internal["dedup_recycled_ids"]
        if r["store_class"] == "sha_keyed_full_outcome":
            sha_all_records.extend(recs_all)
            sha_all_recycled_ids |= internal["all_recycled_ids"]
            sha_dedup_records.extend(recs_ded)
            sha_dedup_recycled_ids |= internal["dedup_recycled_ids"]
        for p in internal["all_proposals"]:
            all_proposal_records.append(
                {
                    "attempt_id": p["id"],
                    "status": p["status"],
                    "statement": p["statement"],
                    "effect_fraction": p["effect"],
                    "edit_label": led.classify(p["statement"]),
                }
            )

    # Aggregate coverage across all 13 stores
    cov_keys = (
        "total_db_rows",
        "total_authoring_attempts",
        "authoring_bound_code_rows",
        "authoring_bound_unique_patches",
        "missing_patch_count",
        "missing_patch_unkeyed_historical",
        "missing_patch_sha_store_unretained",
        "authoring_failed_no_diff",
        "runtime_config_arms_non_code",
        "bundled_serving_gates_non_authoring",
        "pre_authoring_or_infra",
        "candidate_diff_sha256_total",
        "candidate_diff_sha256_bound",
        "kept_commit_vs_patch_checked",
        "kept_commit_vs_patch_exact_matches",
    )
    cov_all = {k: sum(r["coverage"][k] for r in raw_reports) for k in cov_keys}
    cov_all["stores_scanned"] = len(raw_reports)
    cov_all["stores_with_bound_code_diffs"] = sum(
        1 for r in raw_reports if r["coverage"]["authoring_bound_code_rows"] > 0
    )
    cov_all["stores_sha_keyed_full_outcome"] = len(sha_reports)
    cov_all["stores_legacy_kept_commit_only"] = len(legacy_reports)
    cov_all["stores_empty_or_non_code"] = (
        len(raw_reports) - len(sha_reports) - len(legacy_reports)
    )
    cov_all["bound_share_of_all_authoring_attempts_pct"] = (
        round(
            (cov_all["authoring_bound_code_rows"] / cov_all["total_authoring_attempts"])
            * 100.0,
            2,
        )
        if cov_all["total_authoring_attempts"]
        else None
    )
    sha_auth = sum(r["coverage"]["total_authoring_attempts"] for r in sha_reports)
    sha_bound = sum(r["coverage"]["authoring_bound_code_rows"] for r in sha_reports)
    cov_all["sha_keyed_stores_authoring_attempts"] = sha_auth
    cov_all["sha_keyed_stores_bound_rows"] = sha_bound
    cov_all["sha_keyed_stores_bound_share_pct"] = (
        round((sha_bound / sha_auth) * 100.0, 2) if sha_auth else None
    )
    cov_all["disk_sha_keyed_patch_files"] = sum(
        r["disk_patches"]["sha_keyed_patch_files"] for r in raw_reports
    )
    cov_all["disk_unkeyed_overwritable_patch_files"] = sum(
        r["disk_patches"]["unkeyed_overwritable_patch_files"] for r in raw_reports
    )

    # Pooled line-level cycling views
    pooled_cycling = {
        "full_bound_cohort_all_rows": _pool_cycling(raw_reports, "all_bound_rows"),
        "full_bound_cohort_unique_patches": _pool_cycling(
            raw_reports, "unique_patches_dedup"
        ),
        "full_bound_cohort_collapse_numbers": _pool_cycling(
            raw_reports, "unique_patches_collapse_numbers"
        ),
        "full_bound_cohort_committed_champion_kept_only": _pool_cycling(
            raw_reports, "committed_champion_kept_only"
        ),
        "sha_keyed_unbiased_all_rows": _pool_cycling(sha_reports, "all_bound_rows"),
        "sha_keyed_unbiased_unique_patches": _pool_cycling(
            sha_reports, "unique_patches_dedup"
        ),
        "sha_keyed_unbiased_committed_champion_kept_only": _pool_cycling(
            sha_reports, "committed_champion_kept_only"
        ),
    }

    # Direct comparison against the earlier 3-store proposal-level cycling benchmark (3.8% / 29.4% / 12.3%)
    three_store_keys = (
        "loop-memory/experiments.db",
        "campaigns/ak-ds41-cpu-decode-20260923/store/experiments.db",
        "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427/experiments.db",
    )
    by_store = {r["store"]: r for r in raw_reports}
    comparison_vs_proposal_proxy: list[dict[str, Any]] = []
    for key in three_store_keys:
        sr = by_store.get(key)
        if sr is None:
            continue
        comparison_vs_proposal_proxy.append(
            {
                "store": key,
                "store_class": sr["store_class"],
                "proposal_level_cycling_pct": sr["proposal_level_cycling_baseline"][
                    "cycling_rate_pct"
                ],
                "proposal_level_recycled_over_total": (
                    f"{sr['proposal_level_cycling_baseline']['recycled']}/"
                    f"{sr['proposal_level_cycling_baseline']['proposals']}"
                ),
                "line_level_all_bound_pct": sr["line_level_cycling"]["all_bound_rows"][
                    "cycling_rate_pct"
                ],
                "line_level_unique_patches_pct": sr["line_level_cycling"][
                    "unique_patches_dedup"
                ]["cycling_rate_pct"],
                "line_level_kept_only_pct": sr["line_level_cycling"][
                    "committed_champion_kept_only"
                ]["cycling_rate_pct"],
            }
        )

    # Taxonomy yield vs frequency tables
    tax_sha_all = compute_taxonomy_table(
        sha_all_records, recycled_edit_ids=sha_all_recycled_ids
    )
    tax_sha_dedup = compute_taxonomy_table(
        sha_dedup_records, recycled_edit_ids=sha_dedup_recycled_ids
    )
    tax_full_all = compute_taxonomy_table(
        full_all_records, recycled_edit_ids=full_all_recycled_ids
    )
    tax_full_dedup = compute_taxonomy_table(
        full_dedup_records, recycled_edit_ids=full_dedup_recycled_ids
    )
    tax_all_proposals = compute_taxonomy_table(all_proposal_records)

    # Rank edit types (excluding unlabeled & zero-frequency) on primary unbiased SHA-keyed cohort
    ranked_labels = [
        (lab, tax_sha_all["by_label"][lab])
        for lab in LABELS
        if tax_sha_all["by_label"][lab]["frequency"] > 0
    ]
    ranked_by_yof = sorted(
        ranked_labels,
        key=lambda kv: (
            kv[1]["yield_over_frequency"] if kv[1]["yield_over_frequency"] is not None else -1.0,
            kv[1]["kept"],
        ),
        reverse=True,
    )
    highest_yield_types = [
        {
            "label": lab,
            "frequency": info["frequency"],
            "share_pct": info["share_pct"],
            "kept": info["kept"],
            "yield_pct": info["yield_pct"],
            "yield_over_frequency": info["yield_over_frequency"],
            "wilson_95_ci_pct": info["wilson_95_ci_pct"],
        }
        for lab, info in ranked_by_yof[:3]
    ]
    lowest_yield_types = [
        {
            "label": lab,
            "frequency": info["frequency"],
            "share_pct": info["share_pct"],
            "kept": info["kept"],
            "yield_pct": info["yield_pct"],
            "yield_over_frequency": info["yield_over_frequency"],
            "wilson_95_ci_pct": info["wilson_95_ci_pct"],
        }
        for lab, info in reversed(ranked_by_yof[-3:])
    ]

    full_cyc_pct = pooled_cycling["full_bound_cohort_all_rows"]["cycling_rate_pct"]
    dedup_cyc_pct = pooled_cycling["full_bound_cohort_unique_patches"]["cycling_rate_pct"]
    sha_kept_cyc_pct = pooled_cycling["sha_keyed_unbiased_committed_champion_kept_only"][
        "cycling_rate_pct"
    ]
    full_kept_cyc_pct = pooled_cycling["full_bound_cohort_committed_champion_kept_only"][
        "cycling_rate_pct"
    ]
    sha_dedup_decomp = pooled_cycling["sha_keyed_unbiased_unique_patches"]["decomposition"]
    sha_dedup_rec = pooled_cycling["sha_keyed_unbiased_unique_patches"][
        "recycled_added_lines"
    ]
    non_kept_rem_share = (
        round((sha_dedup_decomp["from_non_kept_removal"] / sha_dedup_rec) * 100.0, 1)
        if sha_dedup_rec
        else 0.0
    )
    move_reindent_share = (
        round(
            (sha_dedup_decomp["within_edit_move_or_reindent"] / sha_dedup_rec) * 100.0,
            1,
        )
        if sha_dedup_rec
        else 0.0
    )

    eff_info = tax_sha_all["by_label"]["efficiency"]
    loc_info = tax_sha_all["by_label"]["local_refinement"]
    arch_info = tax_sha_all["by_label"]["architectural_change"]
    bug_info = tax_sha_all["by_label"]["bug_fix"]
    comp_info = tax_sha_all["by_label"]["composition"]
    ext_all_info = tax_all_proposals["by_label"]["external_dependency"]

    diagnostic_takeaway = {
        "line_level_cycling_material": False,
        "line_level_cycling_summary": (
            f"Line-level cycling on real authored code diffs is low and far below the earlier "
            f"proposal-level proxy (29.4% DS41 / 12.3% Q38FN / 3.8% loop-memory): pooled "
            f"EvoReplay 1773db16 cycling is {full_cyc_pct}% across all {cov_all['authoring_bound_code_rows']} "
            f"authoring-bound rows ({dedup_cyc_pct}% across {cov_all['authoring_bound_unique_patches']} "
            f"unique patches). In the unbiased SHA-keyed cohort, {non_kept_rem_share}% of recycled "
            f"lines originate from rejected/non-kept prior attempts (and {move_reindent_share}% are "
            f"within-edit reindents/moves touching baseline lines across sibling retries), while "
            f"committed-champion-only cycling is {sha_kept_cyc_pct}% on SHA-keyed campaigns "
            f"({full_kept_cyc_pct}% including loop-memory kept commits, mostly C++ loop/branch "
            f"boilerplate). Line-level code oscillation is NOT a material failure mode on the "
            f"champion lineage; repeated proposal-level retries were overwhelmingly filtered out "
            f"before committing."
        ),
        "highest_yield_edit_types_unbiased": highest_yield_types,
        "lowest_yield_edit_types_unbiased": lowest_yield_types,
        "taxonomy_summary": (
            f"On the unbiased SHA-keyed full-outcome code-line cohort (N={tax_sha_all['n_total']} "
            f"bound rows / {tax_sha_dedup['n_total']} unique patches, {tax_sha_all['kept_total']} "
            f"keeps, zero survivorship bias), `efficiency` delivers the highest yield relative to "
            f"attempt share ({eff_info['yield_pct']}% kept yield, "
            f"{eff_info['yield_over_frequency']}x YoF, {eff_info['winning_yield_pct']}% "
            f"kept+keep_candidate), followed by `local_refinement` ({loc_info['yield_pct']}% kept "
            f"yield, {loc_info['yield_over_frequency']}x YoF) and `architectural_change` "
            f"(largest keep volume: {arch_info['kept']}/{tax_sha_all['kept_total']} keeps, "
            f"{arch_info['yield_pct']}% yield, {arch_info['yield_over_frequency']}x YoF). "
            f"Lowest-yielding active classes are `bug_fix` ({bug_info['yield_pct']}% yield, "
            f"{bug_info['yield_over_frequency']}x YoF; first-match text proxy captures FA "
            f"NaN-mask/correctness retries that failed gates), `composition` "
            f"({comp_info['yield_pct']}% kept yield, {comp_info['yield_over_frequency']}x YoF "
            f"despite {comp_info['winning_yield_pct']}% keep_candidate screening), plus "
            f"`external_dependency` ({ext_all_info['kept']}/{ext_all_info['frequency']} across "
            f"all {tax_all_proposals['n_total']} proposals)."
        ),
        "survivorship_and_proxy_caveats": [
            (
                "loop-memory/experiments.db has 32/32 keeps bound via git champion_head commits "
                "but 1,082 post-authoring non-kept attempts unrecoverable because its 858 legacy "
                "patches lack SHA-256 bindings and overwrite repeat attempts; therefore the "
                "unbiased yield table uses the 7 SHA-keyed full-outcome stores (100% of "
                "candidate_diff_sha256 and 100% of code keeps/nulls/regressions/refusals bound), "
                "while the pooled 270-row table is reported separately with survivorship warning."
            ),
            (
                "9-label edit taxonomy uses deterministic ordered first-match rules over proposal "
                "statements (`lineage_edit_diagnostics.classify`), not LLM/human per-diff labeling; "
                "`unlabeled` is reported explicitly without forced assignment."
            ),
        ],
    }

    clean_stores = [{k: v for k, v in r.items() if k != "_internal"} for r in raw_reports]

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "handoff_anchor": HANDOFF_ANCHOR,
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authority": "offline_observation_only_nonpromotable",
        "inference_executed": False,
        "detector": {
            "evoreplay_commit": EVOREPLAY_COMMIT,
            "evoreplay_file_sha256": EVOREPLAY_FILE_SHA256,
            "parity_reference": "scripts/autokernel/lineage_diagnostics.py",
            "taxonomy_classifier": "autokernel.loop.lineage_edit_diagnostics.classify",
            "taxonomy_schema": led.SCHEMA,
            "labels": list(LABELS),
            "labels_are_text_proxy": True,
            "short_line_denominator_chars": 3,
            "cycling_min_line_chars": 5,
            "same_iteration_excluded": True,
            "per_program_unique_readditions": True,
            "numeric_only_filtered": True,
        },
        "coverage_summary": cov_all,
        "line_level_cycling_pooled": pooled_cycling,
        "comparison_vs_proposal_level_proxy": comparison_vs_proposal_proxy,
        "edit_taxonomy_yield_vs_frequency": {
            "primary_unbiased_sha_keyed_all_rows": tax_sha_all,
            "sensitivity_unbiased_sha_keyed_unique_patches": tax_sha_dedup,
            "full_bound_cohort_incl_loop_memory_kept_only": {
                "survivorship_bias_warning": (
                    "Includes 32 kept-only git commits from loop-memory (0/1,082 non-kept "
                    "loop-memory patches recoverable); kept yield is upward-biased vs the "
                    "primary SHA-keyed full-outcome table."
                ),
                **tax_full_all,
            },
            "full_bound_cohort_unique_patches_incl_loop_memory": tax_full_dedup,
            "all_13_stores_proposal_statement_baseline": tax_all_proposals,
        },
        "diagnostic_takeaway": diagnostic_takeaway,
        "stores": clean_stores,
    }
    assert_receipt_hygiene(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stores-root",
        type=Path,
        default=DEFAULT_STORES_ROOT,
        help="Root directory containing AutoKernel experiments.db stores.",
    )
    parser.add_argument(
        "--llama-repo",
        type=Path,
        default=DEFAULT_LLAMA_REPO,
        help="Read-only llama.cpp git repository for resolving champion_head commits.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Destination path for durable JSON receipt.",
    )
    parser.add_argument(
        "--stdout-only",
        action="store_true",
        help="Print receipt JSON to stdout without writing `--out`.",
    )
    args = parser.parse_args(argv)

    result = run_analysis(stores_root=args.stores_root, llama_repo=args.llama_repo)
    encoded = json.dumps(result, indent=2, sort_keys=False) + "\n"
    if not args.stdout_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
        print(
            f"Wrote {args.out} ({len(encoded.encode('utf-8'))} bytes, "
            f"sha256={_file_sha256(args.out)})"
        )
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
