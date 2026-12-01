#!/usr/bin/env python3
"""AP-WM-1: Loop-native least-commitment shadow diagnostics (strictly observe-only).

Offline, strictly read-only shadow diagnostics for ``AP-WM-1``
(``handoffs/active/autopilot-program.md:222``). Reads persisted AutoPilot
journal shards (folding append-only ``supersession`` events in replay order in
memory) and optional AutoKernel archive JSONL files, computes loop-native
least-commitment diagnostics across the trial lineage, and compares them in
shadow mode against observed ``keep_revert_decision`` outcomes.

Hard non-authority contract:
  * Strictly observe-only: NEVER adds or modifies a live selector.
  * ``live_selector_modified`` is permanently ``False``.
  * ``authority_granted`` is permanently ``False``.
  * Never mutates persisted journals, archives, or orchestrator files.
  * Zero live inference, zero GPU touches.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "epyc.ap_wm1_shadow_diagnostics.v1"
PROTOCOL_ID = "AP-WM-1/loop-native-shadow-v1"
TASK_ID = "AP-WM-1"
HANDOFF_SOURCE = "handoffs/active/autopilot-program.md:222"
AUTHORITY = "observe_only"
LIVE_SELECTOR_MODIFIED = False
AUTHORITY_GRANTED = False
LIVE_AUTHORITY = False

DEFAULT_JOURNAL_DIR = Path("/workspace/repos/epyc-orchestrator/orchestration")
DEFAULT_OUTPUT_JSON = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "AP-WM-1-SHADOW-DIAGNOSTICS.json"
)

_SHARD_RX = re.compile(r"^autopilot_journal(?:_(\d+))?\.jsonl$")
_LONG_DIGITS_RX = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_BELIEF_TAG_RX = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)

MIN_FRONTIER_EVAL_TIER = 1
DEFAULT_WINDOW_SIZE = 50
DEFAULT_WINDOW_STRIDE = 25
COLLAPSED_NEFF_THRESHOLD = 1.5
COLLAPSED_DOMINANCE_THRESHOLD = 0.85

DIAGNOSTIC_DIRECTIONS: dict[str, str] = {
    "unsupported_scope_width": "lower",
    "compatible_future_mass": "higher",
    "k_rho": "lower",
    "information_gain": "higher",
    "novelty": "higher",
    "raw_impurity": "lower",
}
NEW_DIAGNOSTICS: tuple[str, ...] = (
    "unsupported_scope_width",
    "compatible_future_mass",
    "k_rho",
)
BASELINE_DIAGNOSTICS: tuple[str, ...] = (
    "information_gain",
    "novelty",
    "raw_impurity",
)


def r6(value: float | None) -> float | None:
    """Round finite floats to at most 6 decimals for durable receipt hygiene."""
    if value is None:
        return None
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        return None
    rounded = round(fval, 6)
    return 0.0 if rounded == 0.0 else rounded


def sanitize_logical_path(path: str | Path) -> str:
    """Replace raw tmp/home/repo prefixes with logical artifact names."""
    s = str(path)
    home = str(Path.home())
    if home and s.startswith(home):
        s = "<home>" + s[len(home) :]
    s = s.replace("/mnt/raid0/llm/tmp/", "<raid0_llm_tmp>/")
    s = s.replace("/mnt/raid0/llm/tmp", "<raid0_llm_tmp>")
    s = s.replace("/tmp/", "<tmp>/")
    s = s.replace("/mnt/raid0/llm/archive/", "<raid0_llm_archive>/")
    s = s.replace("/workspace/repos/", "")
    s = s.replace("/workspace/", "epyc-root/")
    return s


def check_hygiene(obj: Any) -> list[str]:
    """Return any hygiene violations (/tmp/, 12-19 digit tokens, belief tags, float precision)."""
    text = json.dumps(obj, ensure_ascii=False)
    violations: list[str] = []
    if "/tmp/" in text:
        violations.append("standalone_/tmp/_path_present")
    if _LONG_DIGITS_RX.search(text):
        violations.append("long_12_to_19_digit_token_present")
    if _BELIEF_TAG_RX.search(text):
        violations.append("belief_tag_present")

    def _walk(node: Any) -> None:
        if isinstance(node, float):
            if math.isnan(node) or math.isinf(node):
                violations.append("non_finite_float_present")
            elif round(node, 6) != node:
                violations.append("float_exceeds_6_decimals")
        elif isinstance(node, dict):
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for val in node:
                _walk(val)

    _walk(obj)
    return sorted(set(violations))


def assert_hygiene(obj: Any) -> None:
    """Raise ValueError if any receipt hygiene violation is found."""
    violations = check_hygiene(obj)
    if violations:
        raise ValueError("receipt hygiene violation(s): " + ", ".join(violations))


def _shard_batch_index(path: Path) -> int:
    match = _SHARD_RX.match(path.name)
    if not match:
        return 10**9
    return 0 if match.group(1) is None else int(match.group(1))


def discover_journal_shards(journal_dir: Path) -> list[Path]:
    """Return AutoPilot journal JSONL shards in deterministic batch order."""
    if not journal_dir.is_dir():
        return []
    candidates = [
        p for p in journal_dir.iterdir() if p.is_file() and _SHARD_RX.match(p.name)
    ]
    return sorted(candidates, key=lambda p: (_shard_batch_index(p), p.name))


def load_journal_read_only(journal_dir: Path) -> dict[str, Any]:
    """Read journal shards and fold supersession events strictly in memory."""
    shards = discover_journal_shards(journal_dir)
    if not shards:
        raise FileNotFoundError(
            f"no autopilot_journal*.jsonl shards found in {sanitize_logical_path(journal_dir)}"
        )

    raw_trials: list[dict[str, Any]] = []
    supersession_events: list[dict[str, Any]] = []
    event_counts_total: Counter[str] = Counter()
    shard_summaries: list[dict[str, Any]] = []

    for shard_path in shards:
        batch_idx = _shard_batch_index(shard_path)
        raw_lines = 0
        trial_rows = 0
        shard_events: Counter[str] = Counter()
        malformed_count = 0

        with shard_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                raw_lines += 1
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    malformed_count += 1
                    continue
                if not isinstance(record, dict):
                    malformed_count += 1
                    continue

                if record.get("trial_id") is not None:
                    trial_rows += 1
                    raw_trials.append(record)
                else:
                    ev_type = str(
                        record.get("type") or record.get("event_type") or "unknown"
                    )
                    shard_events[ev_type] += 1
                    event_counts_total[ev_type] += 1
                    if ev_type == "supersession":
                        supersession_events.append(record)

        shard_summaries.append(
            {
                "filename": shard_path.name,
                "batch_index": batch_idx,
                "raw_lines": raw_lines,
                "trial_rows": trial_rows,
                "event_counts": dict(sorted(shard_events.items())),
                "malformed_line_count": malformed_count,
            }
        )

    overrides_by_trial: dict[int, dict[str, Any]] = {}
    for ev in supersession_events:
        fields = ev.get("fields")
        targets = ev.get("target_trial_ids")
        if not isinstance(fields, dict) or not isinstance(targets, list):
            continue
        for raw_tid in targets:
            try:
                tid = int(raw_tid)
            except (TypeError, ValueError):
                continue
            slot = overrides_by_trial.setdefault(tid, {})
            for key, val in fields.items():
                slot[str(key)] = val

    folded_trials: list[dict[str, Any]] = []
    superseded_applied_ids: set[int] = set()
    for row in raw_trials:
        merged = dict(row)
        try:
            tid = int(merged["trial_id"])
        except (KeyError, TypeError, ValueError):
            continue
        merged["trial_id"] = tid
        if tid in overrides_by_trial:
            superseded_applied_ids.add(tid)
            merged.update(overrides_by_trial[tid])
        folded_trials.append(merged)

    folded_trials.sort(key=lambda r: (int(r["trial_id"]), str(r.get("timestamp") or "")))

    return {
        "shard_count": len(shards),
        "shard_summaries": shard_summaries,
        "raw_trial_count": len(raw_trials),
        "folded_trials": folded_trials,
        "supersession_event_count": len(supersession_events),
        "superseded_unique_trial_count": len(superseded_applied_ids),
        "event_counts": dict(sorted(event_counts_total.items())),
    }


def load_autokernel_archive_optional(archive_path: Path | None) -> dict[str, Any]:
    """Read an optional AutoKernel archive JSON/JSONL strictly read-only."""
    if archive_path is None:
        return {
            "present": False,
            "path": None,
            "row_count": 0,
            "schema": None,
        }
    if not archive_path.is_file():
        return {
            "present": False,
            "path": sanitize_logical_path(archive_path),
            "row_count": 0,
            "schema": None,
            "note": "archive path not found; skipping optional archive",
        }
    text = archive_path.read_text(encoding="utf-8").strip()
    if not text:
        return {
            "present": True,
            "path": sanitize_logical_path(archive_path),
            "row_count": 0,
            "schema": "empty",
        }
    rows: list[dict[str, Any]] = []
    schema_name: str | None = None
    if archive_path.suffix == ".jsonl":
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        schema_name = "autokernel.jsonl"
    else:
        obj = json.loads(text)
        if isinstance(obj, dict):
            schema_name = str(obj.get("schema") or "json")
            raw_rows = obj.get("rows")
            if isinstance(raw_rows, list):
                rows = [r for r in raw_rows if isinstance(r, dict)]
        elif isinstance(obj, list):
            rows = [r for r in obj if isinstance(r, dict)]
            schema_name = "json_list"
    return {
        "present": True,
        "path": sanitize_logical_path(archive_path),
        "row_count": len(rows),
        "schema": schema_name,
    }


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return default if (math.isnan(f) or math.isinf(f)) else f


def is_measured_trial(row: Mapping[str, Any]) -> bool:
    """RTG-23 guard: distinguish genuine evaluations from unmeasured 0.0 placeholders."""
    ed = row.get("eval_details")
    if isinstance(ed, dict) and ed:
        return True
    return _safe_float(row.get("quality")) > 0.0 or _safe_float(row.get("speed")) > 0.0


def is_clean_trial(row: Mapping[str, Any]) -> bool:
    """True for measured, uncorrupted, non-excluded trials."""
    if not is_measured_trial(row):
        return False
    if row.get("bug_corrupted_by"):
        return False
    dec = str(row.get("keep_revert_decision") or "").strip().lower()
    return dec != "excluded"


def objective_tuple(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return canonical 4D max-objective tuple (quality, speed, -cost, reliability)."""
    return (
        _safe_float(row.get("quality")),
        _safe_float(row.get("speed")),
        -_safe_float(row.get("cost")),
        _safe_float(row.get("reliability")),
    )


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """True iff vector ``a`` Pareto-dominates ``b`` under max-objectives."""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def extract_operator_id(row: Mapping[str, Any]) -> str:
    """Return canonical ``species::action_type`` operator identifier."""
    sp = str(row.get("species") or "unknown").strip() or "unknown"
    act = str(row.get("action_type") or "unknown").strip() or "unknown"
    return f"{sp}::{act}"


def extract_family_id(row: Mapping[str, Any]) -> str:
    """Return fine-grained lineage family ``species::action_type[::target]``."""
    base = extract_operator_id(row)
    cd = row.get("config_diff")
    target: str | None = None
    if isinstance(cd, dict):
        surface = cd.get("surface")
        if isinstance(surface, dict):
            s_val = surface.get("new") or surface.get("old")
            if s_val:
                target = str(s_val)
        elif isinstance(surface, str) and surface:
            target = surface

        if not target and isinstance(cd.get("flags"), dict):
            f_new = cd["flags"].get("new")
            if isinstance(f_new, dict) and f_new:
                target = "flag:" + ",".join(sorted(str(k) for k in f_new)[:2])
        if not target and isinstance(cd.get("params"), dict):
            p_new = cd["params"].get("new")
            if isinstance(p_new, dict) and p_new:
                target = "param:" + ",".join(sorted(str(k) for k in p_new)[:2])
        if not target and isinstance(cd.get("file"), dict):
            file_val = cd["file"].get("new") or cd["file"].get("old")
            if file_val:
                target = "file:" + str(file_val)
    if not target:
        flags = row.get("active_flags")
        if isinstance(flags, list) and flags:
            target = "active:" + ",".join(sorted(str(f) for f in flags)[:2])
    return f"{base}::{target}" if target else base


def _diversity_stats(counts: Mapping[str, int]) -> dict[str, Any]:
    total = sum(counts.values())
    if total <= 0 or not counts:
        return {
            "total": 0,
            "unique": 0,
            "shannon_entropy": 0.0,
            "normalized_entropy": 0.0,
            "effective_count": 0.0,
            "simpson_diversity": 0.0,
            "top1_label": None,
            "top1_share": 0.0,
        }
    probs = [c / total for c in counts.values() if c > 0]
    unique = len(probs)
    entropy = -sum(p * math.log(p) for p in probs)
    norm_entropy = entropy / math.log(unique) if unique > 1 else 0.0
    n_eff = math.exp(entropy)
    simpson = 1.0 - sum(p * p for p in probs)
    top_label, top_count = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return {
        "total": total,
        "unique": unique,
        "shannon_entropy": r6(entropy),
        "normalized_entropy": r6(norm_entropy),
        "effective_count": r6(n_eff),
        "simpson_diversity": r6(simpson),
        "top1_label": top_label,
        "top1_share": r6(top_count / total),
    }


def _quantile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def build_lineage_graph(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reconstruct parent_trial forest safely, isolating back-edges and missing parents."""
    by_id: dict[int, Mapping[str, Any]] = {int(t["trial_id"]): t for t in trials}
    children_map: dict[int, list[int]] = defaultdict(list)
    valid_parent: dict[int, int | None] = {}
    missing_parents: list[dict[str, int]] = []
    back_edges: list[dict[str, int]] = []
    roots: list[int] = []

    for t in trials:
        tid = int(t["trial_id"])
        raw_pid = t.get("parent_trial")
        if raw_pid is None:
            valid_parent[tid] = None
            roots.append(tid)
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            valid_parent[tid] = None
            roots.append(tid)
            continue
        if pid not in by_id:
            missing_parents.append({"trial_id": tid, "parent_trial": pid})
            valid_parent[tid] = None
            roots.append(tid)
        elif pid >= tid:
            # Break historical counter-wrap / non-monotonic back-edges (e.g. trial 0 -> 568).
            back_edges.append({"trial_id": tid, "parent_trial": pid})
            valid_parent[tid] = None
            roots.append(tid)
        else:
            valid_parent[tid] = pid
            children_map[pid].append(tid)

    root_of: dict[int, int] = {}
    depth_of: dict[int, int] = {}
    for t in trials:
        tid = int(t["trial_id"])
        pid = valid_parent[tid]
        if pid is None:
            root_of[tid] = tid
            depth_of[tid] = 0
        else:
            root_of[tid] = root_of.get(pid, pid)
            depth_of[tid] = depth_of.get(pid, 0) + 1

    branch_points = [
        pid for pid, kids in sorted(children_map.items()) if len(kids) >= 2
    ]
    leaves = [int(t["trial_id"]) for t in trials if not children_map.get(int(t["trial_id"]))]
    depths = sorted(float(d) for d in depth_of.values())

    return {
        "by_id": by_id,
        "valid_parent": valid_parent,
        "children_map": {k: sorted(v) for k, v in children_map.items()},
        "root_of": root_of,
        "depth_of": depth_of,
        "summary": {
            "total_nodes": len(trials),
            "root_count": len(roots),
            "resolved_parent_edges": sum(1 for v in valid_parent.values() if v is not None),
            "branch_point_count": len(branch_points),
            "branch_point_ids_sample": branch_points[:20],
            "leaf_count": len(leaves),
            "missing_parent_count": len(missing_parents),
            "back_edge_cycle_breaks": len(back_edges),
            "back_edges_sample": back_edges[:10],
            "max_depth": int(depths[-1]) if depths else 0,
            "median_depth": r6(_quantile(depths, 0.5)),
            "p90_depth": r6(_quantile(depths, 0.9)),
        },
    }


def _collect_subtree(root_id: int, children_map: Mapping[int, Sequence[int]]) -> list[int]:
    """Iterative DFS collecting ``root_id`` and all its DAG descendants."""
    stack = [root_id]
    visited: set[int] = set()
    order: list[int] = []
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for child in reversed(children_map.get(node, ())):
            if child not in visited:
                stack.append(child)
    return order


def compute_branching_and_option_preservation(
    trials: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure Pareto-nondominated sibling preservation, reversibility, and collapse."""
    by_id: Mapping[int, Mapping[str, Any]] = graph["by_id"]
    children_map: Mapping[int, Sequence[int]] = graph["children_map"]

    def _run_frontier_pass(min_tier: int) -> dict[str, Any]:
        frontier_by_tier: dict[int, list[tuple[int, str, str, tuple[float, ...]]]] = (
            defaultdict(list)
        )
        seen_families_by_tier: dict[int, set[str]] = defaultdict(set)
        multi_option_steps = 0
        preserved_steps = 0
        collapsed_to_single_branch_steps = 0
        nondominated_insertions = 0
        nondominated_reverted = 0
        nondominated_kept = 0
        nondominated_other = 0
        nondominated_reverted_ids: list[int] = []
        clean_count = 0

        for row in trials:
            if not is_clean_trial(row):
                continue
            tier = int(row.get("tier") or 0)
            if tier < min_tier:
                continue
            clean_count += 1
            tid = int(row["trial_id"])
            fam = extract_family_id(row)
            dec = str(row.get("keep_revert_decision") or "").strip().lower()
            vec = objective_tuple(row)
            seen_families_by_tier[tier].add(fam)

            fset = frontier_by_tier[tier]
            is_nondom = not any(dominates(fv, vec) for _, _, _, fv in fset)
            if is_nondom:
                nondominated_insertions += 1
                fset = [
                    item for item in fset if not dominates(vec, item[3])
                ]
                fset.append((tid, fam, dec, vec))
                frontier_by_tier[tier] = fset
                if dec == "revert":
                    nondominated_reverted += 1
                    nondominated_reverted_ids.append(tid)
                elif dec == "keep":
                    nondominated_kept += 1
                else:
                    nondominated_other += 1

            # Check option preservation once >= 2 distinct families have appeared in tier.
            if len(seen_families_by_tier[tier]) >= 2:
                multi_option_steps += 1
                nondom_families = {item[1] for item in fset}
                if len(nondom_families) >= 2:
                    preserved_steps += 1
                else:
                    collapsed_to_single_branch_steps += 1

        # Reversibility: among reverted clean trials, how often is the same family revisited later?
        last_seen_by_fam: dict[str, int] = {}
        clean_tier_rows = [
            r
            for r in trials
            if is_clean_trial(r) and int(r.get("tier") or 0) >= min_tier
        ]
        for idx, r in enumerate(clean_tier_rows):
            last_seen_by_fam[extract_family_id(r)] = idx
        reverted_total = 0
        revisited_after_revert = 0
        for idx, r in enumerate(clean_tier_rows):
            if str(r.get("keep_revert_decision") or "").strip().lower() == "revert":
                reverted_total += 1
                if last_seen_by_fam.get(extract_family_id(r), -1) > idx:
                    revisited_after_revert += 1

        final_frontier_sizes = {
            f"tier_{t}": len(fset) for t, fset in sorted(frontier_by_tier.items())
        }
        final_frontier_families = {
            f"tier_{t}": len({item[1] for item in fset})
            for t, fset in sorted(frontier_by_tier.items())
        }

        return {
            "clean_measured_trial_count": clean_count,
            "multi_option_decision_steps": multi_option_steps,
            "nondominated_sibling_lineage_preserved_steps": preserved_steps,
            "collapsed_to_single_lineage_steps": collapsed_to_single_branch_steps,
            "nondominated_sibling_preservation_rate": r6(
                preserved_steps / multi_option_steps if multi_option_steps else None
            ),
            "single_branch_collapse_rate": r6(
                collapsed_to_single_branch_steps / multi_option_steps
                if multi_option_steps
                else None
            ),
            "nondominated_at_insertion_count": nondominated_insertions,
            "nondominated_kept_count": nondominated_kept,
            "nondominated_reverted_count": nondominated_reverted,
            "nondominated_other_count": nondominated_other,
            "nondominated_reverted_rate": r6(
                nondominated_reverted / nondominated_insertions
                if nondominated_insertions
                else None
            ),
            "nondominated_reverted_trial_ids_sample": nondominated_reverted_ids[:25],
            "reverted_trial_count": reverted_total,
            "reverted_family_revisited_count": revisited_after_revert,
            "reversibility_revisit_rate": r6(
                revisited_after_revert / reverted_total if reverted_total else None
            ),
            "final_frontier_sizes_by_tier": final_frontier_sizes,
            "final_frontier_distinct_families_by_tier": final_frontier_families,
        }

    # Explicit parent_trial branching-point preservation (essential on branching trees).
    branch_nodes_evaluated = 0
    branch_nodes_with_nondom_siblings = 0
    branch_nodes_preserving_nondom_siblings = 0
    branch_nodes_collapsed_to_single_keep = 0

    for pid, child_ids in sorted(children_map.items()):
        if len(child_ids) < 2:
            continue
        clean_kids = [by_id[cid] for cid in child_ids if cid in by_id and is_clean_trial(by_id[cid])]
        if len(clean_kids) < 2:
            continue
        branch_nodes_evaluated += 1
        vecs = [(int(k["trial_id"]), str(k.get("keep_revert_decision") or "").strip().lower(), objective_tuple(k)) for k in clean_kids]
        nondom_kids = [
            (tid, dec)
            for tid, dec, v in vecs
            if not any(dominates(ov, v) for otid, _, ov in vecs if otid != tid)
        ]
        if len(nondom_kids) >= 2:
            branch_nodes_with_nondom_siblings += 1
            kept_nondom = [tid for tid, dec in nondom_kids if dec == "keep"]
            if len(kept_nondom) >= 2:
                branch_nodes_preserving_nondom_siblings += 1
            elif len(kept_nondom) == 1 and any(dec == "revert" for _, dec in nondom_kids):
                branch_nodes_collapsed_to_single_keep += 1

    return {
        "primary_tier_ge_1": _run_frontier_pass(MIN_FRONTIER_EVAL_TIER),
        "all_clean_measured_sensitivity": _run_frontier_pass(0),
        "parent_tree_branch_points": {
            "branch_points_with_ge2_clean_children": branch_nodes_evaluated,
            "branch_points_with_ge2_nondominated_siblings": branch_nodes_with_nondom_siblings,
            "branch_points_keeping_ge2_nondominated_siblings": branch_nodes_preserving_nondom_siblings,
            "branch_points_collapsed_to_single_kept_branch": branch_nodes_collapsed_to_single_keep,
            "tree_sibling_preservation_rate": r6(
                branch_nodes_preserving_nondom_siblings / branch_nodes_with_nondom_siblings
                if branch_nodes_with_nondom_siblings
                else None
            ),
        },
    }


def compute_rolling_diversity(
    trials: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
) -> dict[str, Any]:
    """Compute global and rolling-window lineage entropy and operator diversity."""
    root_of: Mapping[int, int] = graph["root_of"]
    global_species = Counter(str(t.get("species") or "unknown") for t in trials)
    global_ops = Counter(extract_operator_id(t) for t in trials)
    global_fams = Counter(extract_family_id(t) for t in trials)
    global_roots = Counter(str(root_of.get(int(t["trial_id"]), t["trial_id"])) for t in trials)

    clean_trials = [t for t in trials if is_clean_trial(t)]
    clean_fams = Counter(extract_family_id(t) for t in clean_trials)
    clean_ops = Counter(extract_operator_id(t) for t in clean_trials)

    n = len(trials)
    eff_win = max(1, min(window_size, n)) if n else 0
    stride = max(1, window_stride)

    windows: list[dict[str, Any]] = []
    if n > 0:
        starts = list(range(0, max(1, n - eff_win + 1), stride))
        if starts and starts[-1] + eff_win < n:
            starts.append(max(0, n - eff_win))
        for start in starts:
            chunk = trials[start : start + eff_win]
            sp_stats = _diversity_stats(Counter(str(t.get("species") or "unknown") for t in chunk))
            op_stats = _diversity_stats(Counter(extract_operator_id(t) for t in chunk))
            fam_stats = _diversity_stats(Counter(extract_family_id(t) for t in chunk))
            root_stats = _diversity_stats(
                Counter(str(root_of.get(int(t["trial_id"]), t["trial_id"])) for t in chunk)
            )
            species_collapsed = (
                (sp_stats["effective_count"] or 0.0) < COLLAPSED_NEFF_THRESHOLD
                or (sp_stats["top1_share"] or 0.0) >= COLLAPSED_DOMINANCE_THRESHOLD
            )
            family_collapsed = (
                (fam_stats["effective_count"] or 0.0) < COLLAPSED_NEFF_THRESHOLD
                or (fam_stats["top1_share"] or 0.0) >= COLLAPSED_DOMINANCE_THRESHOLD
            )
            windows.append(
                {
                    "trial_id_start": int(chunk[0]["trial_id"]),
                    "trial_id_end": int(chunk[-1]["trial_id"]),
                    "count": len(chunk),
                    "species_effective_count": sp_stats["effective_count"],
                    "species_shannon_entropy": sp_stats["shannon_entropy"],
                    "species_top1_share": sp_stats["top1_share"],
                    "species_top1_label": sp_stats["top1_label"],
                    "operator_effective_count": op_stats["effective_count"],
                    "family_effective_count": fam_stats["effective_count"],
                    "family_shannon_entropy": fam_stats["shannon_entropy"],
                    "family_top1_share": fam_stats["top1_share"],
                    "lineage_root_effective_count": root_stats["effective_count"],
                    "species_collapsed": species_collapsed,
                    "family_collapsed": family_collapsed,
                }
            )

    def _agg(key: str) -> dict[str, Any]:
        vals = sorted(float(w[key]) for w in windows if w[key] is not None)
        if not vals:
            return {"min": None, "median": None, "mean": None, "max": None}
        return {
            "min": r6(vals[0]),
            "median": r6(_quantile(vals, 0.5)),
            "mean": r6(sum(vals) / len(vals)),
            "max": r6(vals[-1]),
        }

    n_win = len(windows)
    sp_collapsed_cnt = sum(1 for w in windows if w["species_collapsed"])
    fam_collapsed_cnt = sum(1 for w in windows if w["family_collapsed"])

    return {
        "window_size": window_size,
        "window_stride": window_stride,
        "collapsed_neff_threshold": COLLAPSED_NEFF_THRESHOLD,
        "collapsed_dominance_threshold": COLLAPSED_DOMINANCE_THRESHOLD,
        "global_all_trials": {
            "species": _diversity_stats(global_species),
            "operator": _diversity_stats(global_ops),
            "family": _diversity_stats(global_fams),
            "lineage_root": _diversity_stats(global_roots),
        },
        "global_clean_measured": {
            "operator": _diversity_stats(clean_ops),
            "family": _diversity_stats(clean_fams),
        },
        "rolling_windows": {
            "window_count": n_win,
            "species_collapsed_windows": sp_collapsed_cnt,
            "species_collapsed_window_rate": r6(sp_collapsed_cnt / n_win if n_win else None),
            "family_collapsed_windows": fam_collapsed_cnt,
            "family_collapsed_window_rate": r6(fam_collapsed_cnt / n_win if n_win else None),
            "species_effective_count_summary": _agg("species_effective_count"),
            "operator_effective_count_summary": _agg("operator_effective_count"),
            "family_effective_count_summary": _agg("family_effective_count"),
            "family_entropy_summary": _agg("family_shannon_entropy"),
            "lineage_root_effective_count_summary": _agg("lineage_root_effective_count"),
            "windows_preview": windows[:12] + (windows[-4:] if len(windows) > 16 else windows[12:]),
        },
    }


def compute_premature_commitment_regret(
    trials: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    *,
    min_tier: int = MIN_FRONTIER_EVAL_TIER,
) -> dict[str, Any]:
    """Detect premature commitment where an abandoned branch's family later outperforms."""
    by_id: Mapping[int, Mapping[str, Any]] = graph["by_id"]
    children_map: Mapping[int, Sequence[int]] = graph["children_map"]

    clean = [
        r
        for r in trials
        if is_clean_trial(r) and int(r.get("tier") or 0) >= min_tier
    ]

    latest_kept_by_tier: dict[int, Mapping[str, Any]] = {}
    evaluated_reverts: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for idx, row in enumerate(clean):
        tier = int(row.get("tier") or 0)
        dec = str(row.get("keep_revert_decision") or "").strip().lower()
        if dec == "keep":
            latest_kept_by_tier[tier] = row
        elif dec == "revert" and tier in latest_kept_by_tier:
            evaluated_reverts.append((idx, row, latest_kept_by_tier[tier]))

    family_regrets: list[dict[str, Any]] = []
    regret_families: set[str] = set()
    for idx, rev_row, kept_row in evaluated_reverts:
        rev_fam = extract_family_id(rev_row)
        tier = int(rev_row.get("tier") or 0)
        kept_vec = objective_tuple(kept_row)
        later_winner: Mapping[str, Any] | None = None
        for j in range(idx + 1, len(clean)):
            cand = clean[j]
            if int(cand.get("tier") or 0) != tier:
                continue
            if extract_family_id(cand) == rev_fam and dominates(objective_tuple(cand), kept_vec):
                later_winner = cand
                break
        if later_winner is not None:
            regret_families.add(rev_fam)
            wv = objective_tuple(later_winner)
            family_regrets.append(
                {
                    "reverted_trial_id": int(rev_row["trial_id"]),
                    "committed_trial_id": int(kept_row["trial_id"]),
                    "later_outperforming_trial_id": int(later_winner["trial_id"]),
                    "tier": tier,
                    "abandoned_family": rev_fam,
                    "committed_family": extract_family_id(kept_row),
                    "quality_delta": r6(wv[0] - kept_vec[0]),
                    "speed_delta": r6(wv[1] - kept_vec[1]),
                    "reliability_delta": r6(wv[3] - kept_vec[3]),
                }
            )

    # Explicit parent_trial branch-point regret (when a parent branches into keep vs revert subtrees).
    tree_branch_conflicts = 0
    tree_regret_count = 0
    tree_regret_examples: list[dict[str, Any]] = []
    for pid, child_ids in sorted(children_map.items()):
        if len(child_ids) < 2:
            continue
        kept_kids = [
            by_id[cid]
            for cid in child_ids
            if cid in by_id
            and str(by_id[cid].get("keep_revert_decision") or "").strip().lower() == "keep"
        ]
        rev_kids = [
            by_id[cid]
            for cid in child_ids
            if cid in by_id
            and str(by_id[cid].get("keep_revert_decision") or "").strip().lower() == "revert"
        ]
        if not kept_kids or not rev_kids:
            continue
        tree_branch_conflicts += 1
        committed_vecs = [
            objective_tuple(by_id[nid])
            for kk in kept_kids
            for nid in _collect_subtree(int(kk["trial_id"]), children_map)
            if nid in by_id and is_clean_trial(by_id[nid])
        ]
        if not committed_vecs:
            continue
        found_tree_regret = False
        for rk in rev_kids:
            rk_id = int(rk["trial_id"])
            rk_fam = extract_family_id(rk)
            rk_sub = [
                by_id[nid]
                for nid in _collect_subtree(rk_id, children_map)
                if nid in by_id and is_clean_trial(by_id[nid])
            ]
            # Also check later same-family clean trials if subtree terminated immediately.
            later_same_fam = [
                r
                for r in clean
                if int(r["trial_id"]) > rk_id and extract_family_id(r) == rk_fam
            ]
            candidates = rk_sub + later_same_fam
            for cand in candidates:
                cv = objective_tuple(cand)
                if all(dominates(cv, kv) for kv in committed_vecs):
                    found_tree_regret = True
                    tree_regret_examples.append(
                        {
                            "branch_parent_trial_id": pid,
                            "abandoned_child_trial_id": rk_id,
                            "abandoned_family": rk_fam,
                            "outperforming_trial_id": int(cand["trial_id"]),
                        }
                    )
                    break
            if found_tree_regret:
                break
        if found_tree_regret:
            tree_regret_count += 1

    return {
        "family_lineage_regret": {
            "scope": f"clean_measured_tier_ge_{min_tier}",
            "evaluated_revert_events": len(evaluated_reverts),
            "premature_commitment_regret_count": len(family_regrets),
            "premature_commitment_regret_rate": r6(
                len(family_regrets) / len(evaluated_reverts) if evaluated_reverts else None
            ),
            "unique_regret_families": sorted(regret_families),
            "examples_sample": family_regrets[:15],
        },
        "tree_branch_regret": {
            "branch_points_with_keep_and_revert": tree_branch_conflicts,
            "tree_regret_count": tree_regret_count,
            "tree_premature_commitment_regret_rate": r6(
                tree_regret_count / tree_branch_conflicts
                if tree_branch_conflicts
                else None
            ),
            "examples_sample": tree_regret_examples[:10],
        },
    }


def _kendall_tau(x: Sequence[float], y: Sequence[float]) -> float | None:
    concordant = discordant = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            prod = (x[i] - x[j]) * (y[i] - y[j])
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = concordant + discordant
    return None if denom == 0 else (concordant - discordant) / denom


def compute_shadow_comparison(
    trials: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare least-commitment shadow diagnostics against observed keep/revert decisions."""
    by_id: Mapping[int, Mapping[str, Any]] = graph["by_id"]

    # Confusion matrix: observed keep/revert vs frontier nondomination at insertion (clean tier>=1)
    frontier_by_tier: dict[int, list[tuple[float, ...]]] = defaultdict(list)
    decision_counts: Counter[str] = Counter()
    cm = {
        "nondominated_keep": 0,
        "nondominated_revert": 0,
        "dominated_keep": 0,
        "dominated_revert": 0,
    }

    # Per-trial AP-WM-1 diagnostic scores & recoded scores for clean decided trials (keep/revert)
    fam_counts: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()
    fam_reverts: Counter[str] = Counter()
    op_reverts: Counter[str] = Counter()
    seen_targets: set[str] = set()
    op_to_targets: dict[str, set[str]] = defaultdict(set)

    # First pass over all clean trials to gather representation aliasing map
    for row in trials:
        if not is_clean_trial(row):
            continue
        op = extract_operator_id(row)
        fam = extract_family_id(row)
        op_to_targets[op].add(fam)

    records: list[dict[str, Any]] = []
    for row in trials:
        dec = str(row.get("keep_revert_decision") or "").strip().lower() or "(empty)"
        decision_counts[dec] += 1
        if not is_clean_trial(row):
            continue
        tier = int(row.get("tier") or 0)
        if tier < MIN_FRONTIER_EVAL_TIER:
            continue

        vec = objective_tuple(row)
        fset = frontier_by_tier[tier]
        is_nondom = not any(dominates(fv, vec) for fv in fset)
        if is_nondom:
            fset = [fv for fv in fset if not dominates(vec, fv)]
            fset.append(vec)
            frontier_by_tier[tier] = fset

        if dec in ("keep", "revert"):
            key = f"{'nondominated' if is_nondom else 'dominated'}_{dec}"
            cm[key] += 1

        fam = extract_family_id(row)
        op = extract_operator_id(row)
        fam_counts[fam] += 1
        op_counts[op] += 1

        # 1. unsupported_scope_width (lower=better): missingness + unseen target indicator
        hm = row.get("harness_metrics")
        missingness = 0.0
        if isinstance(hm, dict) and isinstance(hm.get("summary"), dict):
            missingness = _safe_float(hm["summary"].get("missingness"), 0.0)
        unseen_bonus = 0.0 if fam in seen_targets else 1.0
        seen_targets.add(fam)
        unsupported_width = missingness + unseen_bonus
        unsupported_width_recoded = missingness + (0.0 if op_counts[op] > 1 else 1.0)

        # 2. compatible_future_mass (higher=better): non-zero suites fraction * (1 if nondom else 0.5)
        ed = row.get("eval_details")
        psq = ed.get("per_suite_quality") if isinstance(ed, dict) else None
        if isinstance(psq, dict) and psq:
            non_zero_suites = sum(1 for v in psq.values() if _safe_float(v) > 0.0) / len(psq)
        else:
            non_zero_suites = min(1.0, _safe_float(row.get("reliability"), 0.0))
        compat_mass = non_zero_suites * (1.0 if is_nondom else 0.5)
        compat_mass_recoded = non_zero_suites * (1.0 if _safe_float(row.get("reliability")) >= 0.8 else 0.5)

        # 3. k_rho (lower=better): log-cardinality of distinct sub-targets aliasing onto operator
        alias_count = max(1, len(op_to_targets.get(op, {fam})))
        k_rho_val = math.log(alias_count)
        k_rho_recoded = math.log(max(1, len(op_to_targets.get(op, {op}))))

        # 4. information_gain baseline (higher=better): |quality - parent_quality|
        pid = row.get("parent_trial")
        parent_q = _safe_float(by_id[int(pid)].get("quality")) if isinstance(pid, int) and pid in by_id else 0.0
        info_gain = abs(_safe_float(row.get("quality")) - parent_q)

        # 5. novelty baseline (higher=better): 1 / count(family)
        novelty_val = 1.0 / fam_counts[fam]
        novelty_recoded = 1.0 / op_counts[op]

        # 6. raw_impurity baseline (lower=better): cumulative prior revert rate in family
        prior_total = max(1, fam_counts[fam] - 1)
        raw_imp = fam_reverts[fam] / prior_total if fam_counts[fam] > 1 else 0.5
        prior_op_total = max(1, op_counts[op] - 1)
        raw_imp_recoded = op_reverts[op] / prior_op_total if op_counts[op] > 1 else 0.5

        if dec == "revert":
            fam_reverts[fam] += 1
            op_reverts[op] += 1

        if dec in ("keep", "revert"):
            outcome = 1.0 if dec == "keep" else 0.0
            records.append(
                {
                    "trial_id": int(row["trial_id"]),
                    "species": str(row.get("species") or "unknown"),
                    "outcome": outcome,
                    "diagnostics": {
                        "unsupported_scope_width": unsupported_width,
                        "compatible_future_mass": compat_mass,
                        "k_rho": k_rho_val,
                        "information_gain": info_gain,
                        "novelty": novelty_val,
                        "raw_impurity": raw_imp,
                    },
                    "recoded": {
                        "unsupported_scope_width": unsupported_width_recoded,
                        "compatible_future_mass": compat_mass_recoded,
                        "k_rho": k_rho_recoded,
                        "information_gain": info_gain,
                        "novelty": novelty_recoded,
                        "raw_impurity": raw_imp_recoded,
                    },
                }
            )

    # Evaluate each diagnostic against observed keep(1)/revert(0)
    diagnostic_eval: dict[str, Any] = {}
    if records:
        outcomes = [r["outcome"] for r in records]
        for metric, direction in DIAGNOSTIC_DIRECTIONS.items():
            sign = 1.0 if direction == "higher" else -1.0
            preds = [sign * r["diagnostics"][metric] for r in records]
            rec_preds = [sign * r["recoded"][metric] for r in records]
            tau = _kendall_tau(preds, outcomes)
            rec_tau = _kendall_tau(preds, rec_preds)

            # Conditional predictive value: mean(outcome | top-half) - mean(outcome | bottom-half)
            paired = sorted(zip(preds, outcomes), key=lambda kv: kv[0])
            mid = len(paired) // 2
            bottom = [y for _, y in paired[:mid]]
            top = [y for _, y in paired[mid:]]
            cpv = (sum(top) / len(top) - sum(bottom) / len(bottom)) if (top and bottom) else 0.0

            # Sign error against centered outcome (outcome - 0.5) vs centered pred
            mean_p = sum(preds) / len(preds)
            sign_errs = [
                abs(y - 0.5) if (p - mean_p) * (y - 0.5) <= 0 else 0.0
                for p, y in zip(preds, outcomes)
            ]
            sorted_errs = sorted(sign_errs)
            diagnostic_eval[metric] = {
                "direction": direction,
                "effective_pair_count": len(records),
                "kendall_tau_vs_keep": r6(tau),
                "conditional_predictive_value": r6(cpv),
                "mean_sign_error": r6(sum(sign_errs) / len(sign_errs)),
                "p90_sign_error": r6(_quantile(sorted_errs, 0.9)),
                "worst_sign_error": r6(sorted_errs[-1]),
                "recoding_kendall_stability": r6(rec_tau),
            }

    baseline_cpv = max(
        (diagnostic_eval.get(m, {}).get("conditional_predictive_value") or 0.0)
        for m in BASELINE_DIAGNOSTICS
    )
    independent_new: list[str] = []
    for m in NEW_DIAGNOSTICS:
        st = diagnostic_eval.get(m, {})
        if (
            (st.get("recoding_kendall_stability") or 0.0) >= 0.95
            and (st.get("effective_pair_count") or 0) >= 5
            and (st.get("conditional_predictive_value") or 0.0) >= baseline_cpv + 0.05
        ):
            independent_new.append(m)

    recommendation = (
        "offline_independent_signal_observed_retain_observe_only"
        if independent_new
        else "retain_simpler_baseline"
    )

    total_decided_clean = sum(cm.values())
    agreement = (
        (cm["nondominated_keep"] + cm["dominated_revert"]) / total_decided_clean
        if total_decided_clean
        else None
    )

    return {
        "authority": AUTHORITY,
        "live_selector_modified": LIVE_SELECTOR_MODIFIED,
        "authority_granted": AUTHORITY_GRANTED,
        "live_authority": LIVE_AUTHORITY,
        "observed_decision_counts_all_trials": dict(sorted(decision_counts.items())),
        "clean_tier_ge_1_nondominated_vs_decision": {
            **cm,
            "total_decided_clean_trials": total_decided_clean,
            "shadow_agreement_rate": r6(agreement),
        },
        "ap_wm1_protocol_metrics": diagnostic_eval,
        "independent_new_diagnostics": independent_new,
        "protocol_recommendation": recommendation,
    }


def run_shadow_diagnostics(
    *,
    journal_dir: Path = DEFAULT_JOURNAL_DIR,
    archive_jsonl: Path | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
) -> dict[str, Any]:
    """Run full strictly read-only AP-WM-1 shadow diagnostics and return receipt dict."""
    loaded = load_journal_read_only(journal_dir)
    trials: list[dict[str, Any]] = loaded["folded_trials"]
    archive_info = load_autokernel_archive_optional(archive_jsonl)
    graph = build_lineage_graph(trials)
    branching = compute_branching_and_option_preservation(trials, graph)
    diversity = compute_rolling_diversity(
        trials, graph, window_size=window_size, window_stride=window_stride
    )
    regret = compute_premature_commitment_regret(trials, graph)
    shadow = compute_shadow_comparison(trials, graph)

    tier_counts = Counter(int(t.get("tier") or 0) for t in trials)
    measured_count = sum(1 for t in trials if is_measured_trial(t))
    clean_count = sum(1 for t in trials if is_clean_trial(t))

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "task_id": TASK_ID,
        "handoff_source": HANDOFF_SOURCE,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authority": AUTHORITY,
        "live_selector_modified": LIVE_SELECTOR_MODIFIED,
        "authority_granted": AUTHORITY_GRANTED,
        "live_authority": LIVE_AUTHORITY,
        "read_only": True,
        "inference_executed": False,
        "gpu_touches": 0,
        "inputs": {
            "journal_dir": sanitize_logical_path(journal_dir),
            "shard_count": loaded["shard_count"],
            "shards": loaded["shard_summaries"],
            "raw_trial_count": loaded["raw_trial_count"],
            "folded_trial_count": len(trials),
            "supersession_event_count": loaded["supersession_event_count"],
            "superseded_unique_trial_count": loaded["superseded_unique_trial_count"],
            "event_counts": loaded["event_counts"],
            "autokernel_archive": archive_info,
        },
        "cohort_summary": {
            "folded_trial_count": len(trials),
            "measured_trial_count": measured_count,
            "clean_measured_trial_count": clean_count,
            "tier_counts": {f"tier_{k}": v for k, v in sorted(tier_counts.items())},
        },
        "lineage_graph": graph["summary"],
        "option_preservation_and_branching": branching,
        "lineage_entropy_and_operator_diversity": diversity,
        "premature_commitment_regret": regret,
        "shadow_comparison": shadow,
    }
    assert_hygiene(payload)
    return payload


def render_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a concise, strictly observe-only Markdown summary of AP-WM-1 diagnostics."""
    inp = report["inputs"]
    opt = report["option_preservation_and_branching"]["primary_tier_ge_1"]
    div = report["lineage_entropy_and_operator_diversity"]
    reg = report["premature_commitment_regret"]["family_lineage_regret"]
    shd = report["shadow_comparison"]
    cm = shd["clean_tier_ge_1_nondominated_vs_decision"]
    lines = [
        "# AP-WM-1 Loop-Native Least-Commitment Shadow Diagnostics",
        "",
        f"- **Authority:** `{report['authority']}` (`live_selector_modified={report['live_selector_modified']}`, `authority_granted={report['authority_granted']}`)",
        f"- **Journal Shards:** {inp['shard_count']} shards, `{inp['folded_trial_count']}` folded trials (`{inp['supersession_event_count']}` supersessions over `{inp['superseded_unique_trial_count']}` unique trials)",
        f"- **Lineage Graph:** `{report['lineage_graph']['resolved_parent_edges']}` parent edges, `{report['lineage_graph']['root_count']}` roots, `{report['lineage_graph']['branch_point_count']}` multi-child branch points",
        f"- **Pareto Sibling Preservation (clean tier>=1):** `{opt['nondominated_sibling_preservation_rate']}` ({opt['nondominated_sibling_lineage_preserved_steps']}/{opt['multi_option_decision_steps']} multi-option steps); non-dominated yet reverted: `{opt['nondominated_reverted_count']}/{opt['nondominated_at_insertion_count']}` (`{opt['nondominated_reverted_rate']}`)",
        f"- **Rolling Window Diversity (W={div['window_size']}, S={div['window_stride']}):** species-collapsed windows `{div['rolling_windows']['species_collapsed_windows']}/{div['rolling_windows']['window_count']}` (`{div['rolling_windows']['species_collapsed_window_rate']}`), family-collapsed `{div['rolling_windows']['family_collapsed_windows']}/{div['rolling_windows']['window_count']}`",
        f"- **Premature-Commitment Regret (clean tier>=1):** `{reg['premature_commitment_regret_count']}/{reg['evaluated_revert_events']}` (`{reg['premature_commitment_regret_rate']}`)",
        f"- **Shadow vs Keep/Revert Agreement (clean tier>=1):** `{cm['shadow_agreement_rate']}` (`nondominated_keep={cm['nondominated_keep']}`, `nondominated_revert={cm['nondominated_revert']}`, `dominated_keep={cm['dominated_keep']}`, `dominated_revert={cm['dominated_revert']}`)",
        f"- **Protocol Recommendation:** `{shd['protocol_recommendation']}`",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run strictly read-only AP-WM-1 loop-native least-commitment shadow diagnostics."
    )
    parser.add_argument(
        "--journal-dir",
        type=Path,
        default=DEFAULT_JOURNAL_DIR,
        help="Directory containing autopilot_journal*.jsonl shards (read-only).",
    )
    parser.add_argument(
        "--archive-jsonl",
        type=Path,
        default=None,
        help="Optional AutoKernel archive JSON/JSONL path (read-only).",
    )
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full analysis in memory and print summary without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_shadow_diagnostics(
        journal_dir=args.journal_dir,
        archive_jsonl=args.archive_jsonl,
        window_size=args.window_size,
        window_stride=args.window_stride,
    )
    summary = {
        "task_id": report["task_id"],
        "authority": report["authority"],
        "live_selector_modified": report["live_selector_modified"],
        "authority_granted": report["authority_granted"],
        "folded_trial_count": report["inputs"]["folded_trial_count"],
        "supersession_event_count": report["inputs"]["supersession_event_count"],
        "nondominated_sibling_preservation_rate": report["option_preservation_and_branching"][
            "primary_tier_ge_1"
        ]["nondominated_sibling_preservation_rate"],
        "nondominated_reverted_count": report["option_preservation_and_branching"][
            "primary_tier_ge_1"
        ]["nondominated_reverted_count"],
        "premature_commitment_regret_rate": report["premature_commitment_regret"][
            "family_lineage_regret"
        ]["premature_commitment_regret_rate"],
        "protocol_recommendation": report["shadow_comparison"]["protocol_recommendation"],
    }
    if not args.dry_run:
        rendered_json = json.dumps(report, indent=2) + "\n"
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered_json, encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(render_markdown_summary(report), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
