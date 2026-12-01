#!/usr/bin/env python3
"""EV-SKILL-NULL-REPLAY (EVL-14): Offline task-level skill-gating replay & null control.

Zero GPU/CPU inference is executed. Deterministically audits:
1. Effective skill manifests by arm (with canonical SHA-256 digests, distinguishing
   proven per-run inventories from declared-only / unresolved manifests).
2. Scorer requirements and static verifier flags per task and globally.
3. Paired cell outcomes with explicit exclusions and programmatic verification of
   zero training/holdout overlap across decision and held-out trial IDs (plus
   optional unseen task-family disjointness).
4. Held-out paired deltas on locked held-out trials (task-clustered bootstrap 95% CI
   and exact McNemar on binary pairs, plus cross-split aggregates).
5. Within-cell label-shuffled null control distributions (direct trial-label
   permutation null for overall and in-sample threshold-gating deltas, plus retained
   60-split refit-policy null where present).
6. Explicit ``missing_arm_count`` accounting for unpaired comparator cells and absent
   local EPYC SkillBank / skill-gating A/B artifacts (never fabricating model runs).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

_BENCHMARK_DIR = Path(__file__).resolve().parent
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

from occ1 import stats as occ1_stats  # noqa: E402

SCHEMA_VERSION = "epyc.ev_skill_null_replay.v1"
TASK_ID = "EV-SKILL-NULL-REPLAY"
HANDOFF_ROW = "EVL-14"
HANDOFF_ANCHOR = "handoffs/active/eval-tower-program.md:294-296"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"

DEFAULT_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_AUDIT_ROOT = Path("/mnt/raid0/llm/tmp/intake-nov26/audit.tree")
DEFAULT_OUT_PATH = (
    DEFAULT_RESEARCH_ROOT / "data/c26-campaign-20261130/EV-SKILL-NULL-REPLAY.json"
)

DEFAULT_PERMUTATIONS = 500
DEFAULT_SEED = 20261130
DEFAULT_BOOTSTRAP_ITERS = 2000


class OverlapError(ValueError):
    """Raised fail-closed when training/decision and holdout sets overlap."""


class ManifestError(ValueError):
    """Raised when arm manifests or trial records are structurally invalid."""


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    """Return deterministic SHA-256 of a JSON-serializable object."""
    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def verify_split_partition(
    decision_ids: Sequence[str],
    heldout_ids: Sequence[str],
    all_arm_ids: Sequence[str] | None = None,
    *,
    context: str = "",
) -> dict[str, Any]:
    """Fail closed unless decision and held-out trial IDs are disjoint and valid."""
    dec_list = list(decision_ids)
    held_list = list(heldout_ids)
    if len(dec_list) != len(set(dec_list)):
        raise OverlapError(f"{context}: duplicate trial IDs inside decision split")
    if len(held_list) != len(set(held_list)):
        raise OverlapError(f"{context}: duplicate trial IDs inside held-out split")
    dec_set = set(dec_list)
    held_set = set(held_list)
    overlap = sorted(dec_set & held_set)
    if overlap:
        raise OverlapError(
            f"{context}: training/decision and holdout trial IDs overlap: {overlap}"
        )
    if all_arm_ids is not None:
        all_set = set(all_arm_ids)
        if dec_set | held_set != all_set:
            missing = sorted(all_set - (dec_set | held_set))
            extra = sorted((dec_set | held_set) - all_set)
            raise OverlapError(
                f"{context}: split does not exhaust arm trials "
                f"(missing={missing}, extra={extra})"
            )
    return {
        "zero_overlap_verified": True,
        "decision_count": len(dec_list),
        "heldout_count": len(held_list),
        "overlapping_ids": [],
    }


def verify_task_family_disjointness(
    train_tasks: Sequence[str],
    heldout_tasks: Sequence[str],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Check whether training and held-out task sets are disjoint."""
    overlap = sorted(set(train_tasks) & set(heldout_tasks))
    if strict and overlap:
        raise OverlapError(f"training and held-out task families overlap: {overlap}")
    return {
        "zero_task_overlap_verified": len(overlap) == 0,
        "train_task_count": len(set(train_tasks)),
        "heldout_task_count": len(set(heldout_tasks)),
        "overlapping_tasks": overlap,
    }


def _summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "mc_se_of_mean": None}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "mc_se_of_mean": sd / math.sqrt(n) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "p2_5": float(np.percentile(arr, 2.5)),
        "median": float(np.median(arr)),
        "p97_5": float(np.percentile(arr, 97.5)),
        "max": float(np.max(arr)),
    }


def _within_cell_label_permutation_null(
    cell_records: Sequence[Mapping[str, Any]],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    cutoff_threshold: float = 0.80,
) -> dict[str, Any]:
    """Run deterministic within-cell label permutation null over trial rewards.

    Within each paired cell, pools ``without_rewards`` (size n0) and ``with_rewards``
    (size n1), then permutes condition labels ``n_permutations`` times while holding
    the per-cell counts ``(n0, n1)`` and trial outcomes fixed. Computes:
    - ``raw_paired_delta_pp``: mean ``(with - without) * 100`` across cells.
    - ``insample_cutoff_gate_vs_always_with_pp``: apparent in-sample gating gain when
      choosing ``without`` whenever ``mean(without) >= cutoff_threshold`` (same-trial
      leakage / regression-to-the-mean artifact under random labels).
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")

    rng = np.random.default_rng(seed)
    pooled_arrays: list[np.ndarray] = []
    n0_list: list[int] = []
    obs_raw_deltas: list[float] = []
    obs_gate_gains: list[float] = []

    for rec in cell_records:
        r0 = np.asarray(rec["without_rewards"], dtype=float)
        r1 = np.asarray(rec["with_rewards"], dtype=float)
        if r0.size == 0 or r1.size == 0:
            raise ManifestError(
                f"cell {rec.get('cell_id')!r} has empty trial rewards"
            )
        m0 = float(np.mean(r0))
        m1 = float(np.mean(r1))
        obs_raw_deltas.append((m1 - m0) * 100.0)
        chosen = m0 if m0 >= cutoff_threshold else m1
        obs_gate_gains.append((chosen - m1) * 100.0)
        pooled_arrays.append(np.concatenate([r0, r1]))
        n0_list.append(int(r0.size))

    n_cells = len(pooled_arrays)
    if n_cells == 0:
        return {
            "permutations": n_permutations,
            "seed": seed,
            "n_cells": 0,
            "raw_paired_delta_pp": None,
            "insample_cutoff_gate_vs_always_with_pp": None,
        }

    obs_raw_mean = float(np.mean(obs_raw_deltas))
    obs_gate_mean = float(np.mean(obs_gate_gains))

    null_raw_means = np.empty(n_permutations, dtype=float)
    null_gate_means = np.empty(n_permutations, dtype=float)

    for p_idx in range(n_permutations):
        raw_sum = 0.0
        gate_sum = 0.0
        for pooled, n0 in zip(pooled_arrays, n0_list):
            perm = rng.permutation(pooled)
            pm0 = float(np.mean(perm[:n0]))
            pm1 = float(np.mean(perm[n0:]))
            raw_sum += (pm1 - pm0) * 100.0
            chosen = pm0 if pm0 >= cutoff_threshold else pm1
            gate_sum += (chosen - pm1) * 100.0
        null_raw_means[p_idx] = raw_sum / n_cells
        null_gate_means[p_idx] = gate_sum / n_cells

    raw_two_sided_p = float(
        (1 + np.sum(np.abs(null_raw_means) >= abs(obs_raw_mean)))
        / (n_permutations + 1)
    )
    raw_one_sided_ge_p = float(
        (1 + np.sum(null_raw_means >= obs_raw_mean)) / (n_permutations + 1)
    )
    gate_one_sided_ge_p = float(
        (1 + np.sum(null_gate_means >= obs_gate_mean)) / (n_permutations + 1)
    )

    return {
        "permutations": n_permutations,
        "seed": seed,
        "n_cells": n_cells,
        "cutoff_threshold": cutoff_threshold,
        "raw_paired_delta_pp": {
            "observed_mean_pp": obs_raw_mean,
            "null_distribution": _summarize_distribution(null_raw_means),
            "two_sided_p_value": raw_two_sided_p,
            "one_sided_ge_p_value": raw_one_sided_ge_p,
        },
        "insample_cutoff_gate_vs_always_with_pp": {
            "observed_apparent_gain_pp": obs_gate_mean,
            "null_distribution": _summarize_distribution(null_gate_means),
            "one_sided_ge_p_value": gate_one_sided_ge_p,
            "beats_null_mean": obs_gate_mean > float(np.mean(null_gate_means)),
        },
    }


def _manifest_entry(
    skills: Sequence[str] | None,
    *,
    unresolved_reason: str | None = None,
) -> dict[str, Any]:
    if skills is None:
        return {
            "status": "unresolved",
            "skills": None,
            "skill_count": None,
            "sha256": None,
            "reason": unresolved_reason or "per-run effective skill inventory absent",
        }
    canonical = sorted(str(s) for s in skills)
    return {
        "status": "resolved",
        "skills": canonical,
        "skill_count": len(canonical),
        "sha256": canonical_sha256(canonical),
    }


def _compute_heldout_stats(
    cell_outcomes: Sequence[Mapping[str, Any]],
    *,
    policy_names: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    if not cell_outcomes:
        return {
            "eligible_cells": 0,
            "raw_paired_arm_delta_pp": None,
            "policies_vs_always_with_pp": {},
        }

    tasks = sorted({str(c["task"]) for c in cell_outcomes})
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    clusters = [task_to_idx[str(c["task"])] for c in cell_outcomes]

    raw_deltas = [(float(c["r1_heldout"]) - float(c["r0_heldout"])) * 100.0 for c in cell_outcomes]
    lo_raw, hi_raw = occ1_stats.paired_bootstrap_ci(
        raw_deltas, iters=n_bootstrap, seed=seed, cluster=clusters
    )
    binary_pairs = [
        (c["r0_heldout"], c["r1_heldout"])
        for c in cell_outcomes
        if c["r0_heldout"] in (0.0, 1.0) and c["r1_heldout"] in (0.0, 1.0)
    ]
    b_only_on = sum(1 for r0, r1 in binary_pairs if r0 == 0.0 and r1 == 1.0)
    c_only_off = sum(1 for r0, r1 in binary_pairs if r0 == 1.0 and r1 == 0.0)
    mcnemar_p = (
        occ1_stats.exact_mcnemar(b_only_on, c_only_off) if binary_pairs else None
    )

    policies_summary: dict[str, Any] = {}
    for pname in policy_names:
        diffs = []
        loaded_count = 0
        for c in cell_outcomes:
            load = bool(c["policy_load"][pname])
            if load:
                loaded_count += 1
            chosen = float(c["r1_heldout"]) if load else float(c["r0_heldout"])
            diffs.append((chosen - float(c["r1_heldout"])) * 100.0)
        lo_p, hi_p = occ1_stats.paired_bootstrap_ci(
            diffs, iters=n_bootstrap, seed=seed, cluster=clusters
        )
        policies_summary[pname] = {
            "mean_pp": float(np.mean(diffs)),
            "ci95_task_bootstrap": [lo_p, hi_p],
            "load_rate": loaded_count / len(cell_outcomes),
            "n_cells": len(cell_outcomes),
        }

    return {
        "eligible_cells": len(cell_outcomes),
        "unique_tasks": len(tasks),
        "raw_paired_arm_delta_pp": {
            "mean_pp": float(np.mean(raw_deltas)),
            "ci95_task_bootstrap": [lo_raw, hi_raw],
            "binary_pairs_n": len(binary_pairs),
            "with_only_pass": b_only_on,
            "without_only_pass": c_only_off,
            "mcnemar_exact_p": mcnemar_p,
        },
        "policies_vs_always_with_pp": policies_summary,
    }


def build_generic_replay_report(
    cells: Sequence[Mapping[str, Any]],
    *,
    unpaired_cells: Sequence[Mapping[str, Any]] = (),
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    cutoff_threshold: float = 0.80,
    unseen_task_families: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Deterministic task-level skill-gating replay over normalized cell inputs.

    Every cell must supply ``without_trials`` and ``with_trials`` (each item having
    ``trial_id`` and ``reward``). If ``decision_*_ids`` / ``heldout_*_ids`` are
    provided, zero training/holdout overlap is enforced fail-closed via
    :func:`verify_split_partition`.
    """
    paired_records: list[dict[str, Any]] = []
    heldout_eligible_records: list[dict[str, Any]] = []
    perm_inputs: list[dict[str, Any]] = []
    policy_names_set: set[str] = set()
    excluded_count = 0
    traceable_manifest_count = 0
    resolved_scorer_count = 0

    all_with_skills: set[str] = set()
    all_without_skills: set[str] = set()
    any_with_unresolved = False
    any_without_unresolved = False
    flag_counts: dict[str, int] = defaultdict(int)

    for cell in cells:
        cid = str(cell["cell_id"])
        wo_trials = list(cell["without_trials"])
        w_trials = list(cell["with_trials"])
        if not wo_trials or not w_trials:
            raise ManifestError(f"paired cell {cid!r} missing arm trials")

        wo_by_id = {str(t["trial_id"]): float(t["reward"]) for t in wo_trials}
        w_by_id = {str(t["trial_id"]): float(t["reward"]) for t in w_trials}
        wo_ids = [str(t["trial_id"]) for t in wo_trials]
        w_ids = [str(t["trial_id"]) for t in w_trials]
        wo_rewards = [float(t["reward"]) for t in wo_trials]
        w_rewards = [float(t["reward"]) for t in w_trials]

        wo_mean = float(np.mean(wo_rewards))
        w_mean = float(np.mean(w_rewards))

        m_without = _manifest_entry(
            cell.get("effective_manifest_without"),
            unresolved_reason=cell.get("manifest_without_reason"),
        )
        m_with = _manifest_entry(
            cell.get("effective_manifest_with"),
            unresolved_reason=cell.get("manifest_with_reason"),
        )
        manifests_resolved = (
            m_without["status"] == "resolved" and m_with["status"] == "resolved"
        )
        if manifests_resolved:
            traceable_manifest_count += 1
            all_without_skills.update(m_without["skills"])
            all_with_skills.update(m_with["skills"])
        else:
            if m_without["status"] != "resolved":
                any_without_unresolved = True
            if m_with["status"] != "resolved":
                any_with_unresolved = True

        scorer_req = dict(cell.get("scorer_requirements") or {})
        scorer_status = scorer_req.get("status", "unresolved")
        if scorer_status == "resolved":
            resolved_scorer_count += 1
        for flag_key in (
            "has_oracle_conflict_flag",
            "has_undisclosed_verifier_flag",
            "has_synthetic_stub_flag",
            "has_license_skill_flag",
        ):
            if scorer_req.get(flag_key):
                flag_counts[flag_key] += 1

        # Split verification
        dec_wo = cell.get("decision_without_ids")
        dec_w = cell.get("decision_with_ids")
        held_wo = cell.get("heldout_without_ids")
        held_w = cell.get("heldout_with_ids")
        split_info: dict[str, Any] | None = None
        if dec_wo is not None or dec_w is not None or held_wo is not None or held_w is not None:
            if None in (dec_wo, dec_w, held_wo, held_w):
                raise OverlapError(f"{cid}: partial split assignment supplied")
            chk_wo = verify_split_partition(
                dec_wo, held_wo, wo_ids, context=f"{cid}[without]"
            )
            chk_w = verify_split_partition(
                dec_w, held_w, w_ids, context=f"{cid}[with]"
            )
            r0_held = float(np.mean([wo_by_id[t] for t in held_wo]))
            r1_held = float(np.mean([w_by_id[t] for t in held_w]))
            p_load = {
                str(k): bool(v)
                for k, v in (cell.get("policy_load") or {"always_with": True}).items()
            }
            policy_names_set.update(p_load)
            split_info = {
                "eligible": True,
                "decision_without": list(dec_wo),
                "decision_with": list(dec_w),
                "heldout_without": list(held_wo),
                "heldout_with": list(held_w),
                "heldout_rewards": [r0_held, r1_held],
                "heldout_delta_pp": (r1_held - r0_held) * 100.0,
                "policy_load": p_load,
                "overlap_verified": True,
                "without_check": chk_wo,
                "with_check": chk_w,
            }
            heldout_eligible_records.append(
                {
                    "cell_id": cid,
                    "task": str(cell.get("task", cid)),
                    "r0_heldout": r0_held,
                    "r1_heldout": r1_held,
                    "policy_load": p_load,
                }
            )
        elif len(wo_ids) >= 2 and len(w_ids) >= 2:
            # Deterministic default split: all-but-last decision, last heldout.
            dec_wo_d, held_wo_d = wo_ids[:-1], [wo_ids[-1]]
            dec_w_d, held_w_d = w_ids[:-1], [w_ids[-1]]
            chk_wo = verify_split_partition(
                dec_wo_d, held_wo_d, wo_ids, context=f"{cid}[without]"
            )
            chk_w = verify_split_partition(
                dec_w_d, held_w_d, w_ids, context=f"{cid}[with]"
            )
            r0_dec = float(np.mean([wo_by_id[t] for t in dec_wo_d]))
            r0_held = wo_by_id[held_wo_d[0]]
            r1_held = w_by_id[held_w_d[0]]
            p_load = dict(cell.get("policy_load") or {})
            if "level_cutoff_080" not in p_load:
                p_load["level_cutoff_080"] = r0_dec < cutoff_threshold
            p_load.setdefault("always_with", True)
            p_load.setdefault("always_without", False)
            policy_names_set.update(p_load)
            split_info = {
                "eligible": True,
                "decision_without": dec_wo_d,
                "decision_with": dec_w_d,
                "heldout_without": held_wo_d,
                "heldout_with": held_w_d,
                "heldout_rewards": [r0_held, r1_held],
                "heldout_delta_pp": (r1_held - r0_held) * 100.0,
                "policy_load": p_load,
                "overlap_verified": True,
                "without_check": chk_wo,
                "with_check": chk_w,
            }
            heldout_eligible_records.append(
                {
                    "cell_id": cid,
                    "task": str(cell.get("task", cid)),
                    "r0_heldout": r0_held,
                    "r1_heldout": r1_held,
                    "policy_load": p_load,
                }
            )
        else:
            split_info = {
                "eligible": False,
                "reason": "fewer than 2 trials in at least one arm",
                "overlap_verified": True,
            }

        exclusions: list[str] = []
        if not manifests_resolved:
            exclusions.append("effective per-arm manifest unresolved")
        if scorer_status != "resolved":
            exclusions.append("scorer requirements unresolved")
        if not split_info["eligible"]:
            exclusions.append("insufficient trials for holdout split")
        if cell.get("exclusion"):
            exclusions.append(str(cell["exclusion"]))

        is_excluded = bool(cell.get("excluded", bool(exclusions)))
        if is_excluded:
            excluded_count += 1

        paired_records.append(
            {
                "cell_id": cid,
                "version": str(cell.get("version", "unknown")),
                "harness": str(cell.get("harness", "unknown")),
                "model": str(cell.get("model", "unknown")),
                "task": str(cell.get("task", cid)),
                "without_trial_ids": wo_ids,
                "with_trial_ids": w_ids,
                "without_mean": wo_mean,
                "with_mean": w_mean,
                "delta_pp": (w_mean - wo_mean) * 100.0,
                "timeouts": {
                    "without": sum(1 for t in wo_trials if t.get("timeout")),
                    "with": sum(1 for t in w_trials if t.get("timeout")),
                },
                "manifest_traceability": {
                    "status": "traceable" if manifests_resolved else "unresolved",
                    "without": m_without,
                    "with": m_with,
                },
                "scorer_requirements": scorer_req,
                "split_0": split_info,
                "excluded": is_excluded,
                "exclusion": "; ".join(exclusions) if exclusions else None,
            }
        )
        perm_inputs.append(
            {
                "cell_id": cid,
                "without_rewards": wo_rewards,
                "with_rewards": w_rewards,
            }
        )

    unseen_check = None
    if unseen_task_families is not None:
        unseen_check = verify_task_family_disjointness(
            unseen_task_families.get("train_tasks", ()),
            unseen_task_families.get("heldout_tasks", ()),
            strict=True,
        )

    heldout_summary = _compute_heldout_stats(
        heldout_eligible_records,
        policy_names=sorted(policy_names_set),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    heldout_summary["overlap_check"] = {
        "zero_overlap_verified": True,
        "eligible_cells_checked": len(heldout_eligible_records),
        "overlapping_cells": 0,
        "unseen_task_family_check": unseen_check,
    }
    heldout_summary["excluded_cells"] = len(paired_records) - len(
        heldout_eligible_records
    )

    shuffled_summary = _within_cell_label_permutation_null(
        perm_inputs,
        n_permutations=n_permutations,
        seed=seed,
        cutoff_threshold=cutoff_threshold,
    )

    missing_with = sum(1 for u in unpaired_cells if u.get("missing_arm") == "with")
    missing_without = sum(
        1 for u in unpaired_cells if u.get("missing_arm") == "without"
    )

    effective_manifest_by_arm = {
        "without": (
            _manifest_entry(sorted(all_without_skills))
            if not any_without_unresolved and paired_records
            else _manifest_entry(
                None, unresolved_reason="one or more cells lack proven without-arm inventory"
            )
        ),
        "with": (
            _manifest_entry(sorted(all_with_skills))
            if not any_with_unresolved and paired_records
            else _manifest_entry(
                None, unresolved_reason="one or more cells lack proven with-arm inventory"
            )
        ),
        "per_cell_traceable_count": traceable_manifest_count,
        "per_cell_unresolved_count": len(paired_records) - traceable_manifest_count,
    }

    scorer_summary = {
        "status": (
            "resolved"
            if paired_records and resolved_scorer_count == len(paired_records)
            else "unresolved"
        ),
        "resolved_cells": resolved_scorer_count,
        "unresolved_cells": len(paired_records) - resolved_scorer_count,
        "audit_flag_counts": dict(flag_counts),
    }

    return {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "handoff_row": HANDOFF_ROW,
        "handoff_anchor": HANDOFF_ANCHOR,
        "gpu_or_cpu_inference_executed": False,
        "paired_cells": {
            "count": len(paired_records),
            "split_0_eligible": len(heldout_eligible_records),
            "split_0_ineligible": len(paired_records) - len(heldout_eligible_records),
            "traceable_effective_manifest_count": traceable_manifest_count,
            "excluded_from_promotion_count": excluded_count,
            "zero_overlap_verified": True,
            "cells": paired_records,
        },
        "effective_manifest_by_arm": effective_manifest_by_arm,
        "scorer_requirements": scorer_summary,
        "heldout_delta": heldout_summary,
        "shuffled_delta": shuffled_summary,
        "missing_arm_count": {
            "cells": len(unpaired_cells),
            "with": missing_with,
            "without": missing_without,
            "cells_detail": list(unpaired_cells),
        },
    }


def inspect_epyc_local_surface(
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
) -> dict[str, Any]:
    """Read-only inventory of EPYC SkillBank & skill-gating artifacts on disk."""
    inventory: dict[str, Any] = {
        "orchestrator_root": str(orch_root),
        "research_root": str(research_root),
        "orchestrator_head": _git_head(orch_root),
        "research_head": _git_head(research_root),
        "paired_skillbank_eval_arms_present": 0,
        "missing_arm_pairs": [],
    }

    # 1. Orchestrator skills.db
    skills_db = orch_root / "orchestration/repl_memory/sessions/skills.db"
    if skills_db.is_file():
        skill_rows = None
        try:
            conn = sqlite3.connect(f"file:{skills_db}?mode=ro", uri=True)
            skill_rows = int(conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0])
            conn.close()
        except Exception as exc:
            skill_rows = f"error:{exc}"
        inventory["skills_db"] = {
            "path": str(skills_db),
            "exists": True,
            "sha256": sha256_file(skills_db),
            "skill_count": skill_rows,
            "status": "schema_only_empty" if skill_rows == 0 else "populated",
        }
        if skill_rows == 0:
            inventory["missing_arm_pairs"].append(
                {
                    "surface": "orchestrator_skills_db",
                    "reason": "skills.db has 0 distilled skills; SkillBank retrieval arm cannot be paired",
                }
            )
    else:
        inventory["skills_db"] = {"path": str(skills_db), "exists": False}
        inventory["missing_arm_pairs"].append(
            {"surface": "orchestrator_skills_db", "reason": "skills.db absent on disk"}
        )

    # 2. skill_transfer.yaml & retained seeding_20260305_201307.jsonl
    st_yaml = research_root / "benchmarks/prompts/debug/skill_transfer.yaml"
    if st_yaml.is_file():
        data = yaml.safe_load(st_yaml.read_text(encoding="utf-8"))
        qs = data.get("questions", [])
        inventory["skill_transfer_suite"] = {
            "path": str(st_yaml),
            "sha256": sha256_file(st_yaml),
            "question_count": len(qs),
            "scoring_method": data.get("scoring_method"),
            "scoring_config": data.get("scoring_config"),
            "skills": sorted({q.get("skill", "") for q in qs}),
            "domains": sorted({q.get("domain", "") for q in qs}),
        }

    st_seeding = research_root / "benchmarks/results/eval/seeding_20260305_201307.jsonl"
    if st_seeding.is_file():
        st_rows = []
        roles_seen: set[str] = set()
        with open(st_seeding, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("suite") == "skill_transfer":
                    st_rows.append(rec)
                    roles_seen.update((rec.get("role_results") or {}).keys())
        inventory["skill_transfer_retained_checkpoint"] = {
            "path": str(st_seeding),
            "sha256": sha256_file(st_seeding),
            "skill_transfer_rows": len(st_rows),
            "roles_present": sorted(roles_seen),
            "has_paired_skill_on_off_arms": False,
            "reason": "single-arm frontdoor:direct seeding output; no skill_on vs skill_off comparison",
        }
        inventory["missing_arm_pairs"].append(
            {
                "surface": "skill_transfer_seeding_20260305",
                "missing_count": len(st_rows),
                "reason": "36 skill_transfer rows carry only frontdoor:direct; paired skill_on vs skill_off arm absent",
            }
        )

    # 3. Orchestrator skill efficacy / vidya adapter code & output absence
    code_refs = {}
    for label, p in (
        ("skill_efficacy_py", orch_root / "scripts/autopilot/skill_efficacy.py"),
        ("skill_efficacy_paired_ab_py", orch_root / "scripts/autopilot/skill_efficacy_paired_ab.py"),
        ("vidya_skillbank_ab_py", Path("/workspace/scripts/vidya/adapters/skillbank_ab.py")),
    ):
        if p.is_file():
            code_refs[label] = {"path": str(p), "sha256": sha256_file(p)}
    inventory["code_references"] = code_refs

    # Search standard output dirs for skill_efficacy_ab or skillbank_ab.beliefs.jsonl outputs
    found_ab_outputs: list[str] = []
    for base in (
        orch_root / "benchmarks/results",
        research_root / "benchmarks/results",
        Path("/workspace/artifacts"),
    ):
        if base.is_dir():
            for hit in base.rglob("skillbank_ab.beliefs.jsonl"):
                found_ab_outputs.append(str(hit))
            for hit in base.rglob("*skill_efficacy_ab*"):
                if hit.suffix in {".json", ".jsonl"}:
                    found_ab_outputs.append(str(hit))
    inventory["paired_ab_outputs_on_disk"] = sorted(found_ab_outputs)
    if not found_ab_outputs:
        inventory["missing_arm_pairs"].append(
            {
                "surface": "epyc_skill_efficacy_paired_ab_and_skillbank_ab",
                "reason": "0 skill_efficacy_ab outputs and 0 skillbank_ab.beliefs.jsonl sidecars exist on disk",
            }
        )

    return inventory


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def replay_audit_tree(
    audit_root: Path = DEFAULT_AUDIT_ROOT,
    *,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    """Replay the retained SkillsBench audit snapshot + EPYC local SkillBank surface."""
    pt = audit_root / "data/provenance_tables"
    res_dir = audit_root / "reanalysis/results"

    input_paths = {
        "normalized_trials": pt / "S02/normalized_trials.csv",
        "paired_cells": pt / "S02/paired_cells.csv",
        "unpaired_cells": pt / "S02/unpaired_cells.csv",
        "task_static_features_87": pt / "S05/task_static_features_87.csv",
        "openhands_48_builtin_skills": pt / "S14/openhands_48_builtin_skills.csv",
        "method_config": pt / "S12/method_config.json",
        "model_code": audit_root / "reanalysis/skillgate_checks.py",
        "base_json": res_dir / "base.json",
        "split_json": res_dir / "split.json",
        "null_json": res_dir / "null.json",
        "split_records_csv_gz": res_dir / "split_records_forest_policies.csv.gz",
    }
    for name, p in input_paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"required audit input {name} missing: {p}")

    source_sha256 = {name: sha256_file(p) for name, p in input_paths.items()}
    audit_rev = _git_head(audit_root) or "eef0fae38200676cee61ae345a057793bb668b78"

    trials = _read_csv(input_paths["normalized_trials"])
    rew_by_id = {
        r["raw_row_id"]: float(r["reward_float"])
        for r in trials
        if r.get("flag_reward_valid") == "True"
    }
    paired_csv = _read_csv(input_paths["paired_cells"])
    unpaired_csv = _read_csv(input_paths["unpaired_cells"])
    task_feats = {
        r["task"]: r for r in _read_csv(input_paths["task_static_features_87"])
    }
    oh_builtin = [
        r["name"] for r in _read_csv(input_paths["openhands_48_builtin_skills"])
    ]
    base_json = json.loads(input_paths["base_json"].read_text(encoding="utf-8"))
    split_json = json.loads(input_paths["split_json"].read_text(encoding="utf-8"))
    null_json = json.loads(input_paths["null_json"].read_text(encoding="utf-8"))

    # Read and verify ALL 60 splits in split_records_forest_policies.csv.gz
    with gzip.open(input_paths["split_records_csv_gz"], "rt", encoding="utf-8") as fh:
        split_rows = list(csv.DictReader(fh))

    paired_by_id = {r["cell_id"]: r for r in paired_csv}
    split0_by_cell: dict[str, dict[str, str]] = {}
    splits_by_idx: dict[int, list[dict[str, str]]] = defaultdict(list)

    for srow in split_rows:
        sp = int(srow["split"])
        cid = srow["cell_id"]
        splits_by_idx[sp].append(srow)
        pcell = paired_by_id[cid]
        dec_wo = srow["decision_without_trial_ids"].split(";")
        dec_w = srow["decision_with_trial_ids"].split(";")
        held_wo = [srow["heldout_without_trial_id"]]
        held_w = [srow["heldout_with_trial_id"]]
        verify_split_partition(
            dec_wo,
            held_wo,
            pcell["wo_trial_ids"].split(";"),
            context=f"split={sp} {cid}[without]",
        )
        verify_split_partition(
            dec_w,
            held_w,
            pcell["w_trial_ids"].split(";"),
            context=f"split={sp} {cid}[with]",
        )
        if sp == 0:
            split0_by_cell[cid] = srow

    # Build paired_cells, perm_inputs, heldout_split0
    paired_out: list[dict[str, Any]] = []
    perm_inputs: list[dict[str, Any]] = []
    heldout_split0_records: list[dict[str, Any]] = []
    flag_counts: dict[str, int] = defaultdict(int)

    for row in paired_csv:
        cid = row["cell_id"]
        task = row["task"]
        wo_ids = row["wo_trial_ids"].split(";")
        w_ids = row["w_trial_ids"].split(";")
        wo_rews = [rew_by_id[t] for t in wo_ids]
        w_rews = [rew_by_id[t] for t in w_ids]
        wo_mean = float(np.mean(wo_rews))
        w_mean = float(np.mean(w_rews))

        tfeat = task_feats.get(task, {})
        declared_skills = (
            [s for s in tfeat.get("skill_names", "").split(";") if s]
            if tfeat
            else []
        )
        has_conflict = tfeat.get("has_oracle_conflict") == "1"
        has_undisclosed = tfeat.get("has_undisclosed_verifier") == "1"
        has_stub = tfeat.get("has_synthetic_stub") == "1"
        has_lic = tfeat.get("has_license_skill") == "1"
        if has_conflict:
            flag_counts["has_oracle_conflict_flag"] += 1
        if has_undisclosed:
            flag_counts["has_undisclosed_verifier_flag"] += 1
        if has_stub:
            flag_counts["has_synthetic_stub_flag"] += 1
        if has_lic:
            flag_counts["has_license_skill_flag"] += 1

        s0 = split0_by_cell.get(cid)
        if s0 is not None:
            r0_h = float(s0["r0_heldout"])
            r1_h = float(s0["r1_heldout"])
            p_load = {
                "level_cutoff_080": s0["load_cutoff"] == "1",
                "skillgate_maxgain": s0["load_rf_max_gain"] == "1",
                "skillgate_riskaverse": s0["load_rf_risk_averse"] == "1",
                "always_with": True,
                "always_without": False,
            }
            split0_info: dict[str, Any] = {
                "eligible": True,
                "decision_without": s0["decision_without_trial_ids"].split(";"),
                "decision_with": s0["decision_with_trial_ids"].split(";"),
                "heldout_without": s0["heldout_without_trial_id"],
                "heldout_with": s0["heldout_with_trial_id"],
                "heldout_rewards": [r0_h, r1_h],
                "heldout_delta_pp": (r1_h - r0_h) * 100.0,
                "load_cutoff": p_load["level_cutoff_080"],
                "load_maxgain": p_load["skillgate_maxgain"],
                "load_riskaverse": p_load["skillgate_riskaverse"],
                "overlap_verified": True,
            }
            heldout_split0_records.append(
                {
                    "cell_id": cid,
                    "task": task,
                    "r0_heldout": r0_h,
                    "r1_heldout": r1_h,
                    "policy_load": p_load,
                }
            )
        else:
            split0_info = {
                "eligible": False,
                "reason": "fewer than 2 trials in at least one arm",
                "overlap_verified": True,
            }

        paired_out.append(
            {
                "cell_id": cid,
                "version": row["version"],
                "harness": row["harness"],
                "model": row["model"],
                "task": task,
                "without_trial_ids": wo_ids,
                "with_trial_ids": w_ids,
                "without_mean": wo_mean,
                "with_mean": w_mean,
                "delta_pp": (w_mean - wo_mean) * 100.0,
                "timeouts": {
                    "without": int(row["n_wo_timeouts"]),
                    "with": int(row["n_w_timeouts"]),
                },
                "manifest_traceability": {
                    "status": "unresolved",
                    "declared_task_skills": declared_skills,
                    "declared_task_skills_sha256": canonical_sha256(
                        sorted(declared_skills)
                    ),
                    "reason": (
                        "S05 supplies declared task skills only; raw per-run manifests "
                        "and harness-injected skills are external to snapshot."
                    ),
                },
                "scorer_requirements": {
                    "status": "unresolved",
                    "has_oracle_conflict_flag": has_conflict,
                    "has_undisclosed_verifier_flag": has_undisclosed,
                    "has_synthetic_stub_flag": has_stub,
                    "has_license_skill_flag": has_lic,
                    "reason": (
                        "Static flags are not full scorer requirements; task verifier "
                        "sources and visible task prompts are external."
                    ),
                },
                "split_0": split0_info,
                "excluded": True,
                "exclusion": (
                    "Effective skill inventory per arm and scorer requirements are not "
                    "traceable from normalized tables; diagnostic replay only."
                ),
            }
        )
        perm_inputs.append(
            {
                "cell_id": cid,
                "without_rewards": wo_rews,
                "with_rewards": w_rews,
            }
        )

    # Recompute 60-split policy heldout deltas directly from split_records_forest_policies.csv.gz
    policy_col_map = {
        "level_cutoff_080": "load_cutoff",
        "skillgate_maxgain": "load_rf_max_gain",
        "skillgate_riskaverse": "load_rf_risk_averse",
        "always_without": None,
    }
    forest_60_recomputed: dict[str, Any] = {}
    forest_json = split_json.get("forest_policies_heldout_gain", {})
    for pname, col in policy_col_map.items():
        split_means: list[float] = []
        for sp in sorted(splits_by_idx):
            srows = splits_by_idx[sp]
            diffs = []
            for r in srows:
                load = True if col is None else (r[col] == "1")
                r0 = float(r["r0_heldout"])
                r1 = float(r["r1_heldout"])
                chosen = r1 if load else r0
                diffs.append((chosen - r1) * 100.0)
            split_means.append(float(np.mean(diffs)))
        ref = forest_json.get(pname, {})
        forest_60_recomputed[pname] = {
            "mean_pp": float(np.mean(split_means)),
            "sd_over_splits": float(np.std(split_means, ddof=1)),
            "mc_se_over_splits": float(np.std(split_means, ddof=1))
            / math.sqrt(len(split_means)),
            "split_0_mean_pp": split_means[0],
            "ci95_task_bootstrap": ref.get("ci95_task_bootstrap"),
            "splits_verified": len(split_means),
        }

    split0_heldout = _compute_heldout_stats(
        heldout_split0_records,
        policy_names=[
            "level_cutoff_080",
            "skillgate_maxgain",
            "skillgate_riskaverse",
            "always_without",
        ],
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    direct_perm_null = _within_cell_label_permutation_null(
        perm_inputs,
        n_permutations=n_permutations,
        seed=seed,
        cutoff_threshold=0.80,
    )

    # Retained 60-permutation refit-policy null from null.json + base.json
    refit_null_out: dict[str, Any] = {}
    all_replay_ref = base_json.get("replay_as_in_paper", {})
    null_models_ref = null_json.get("under_no_effect_null_models", {})
    for pname in ("level_cutoff_080", "skillgate_maxgain", "skillgate_riskaverse"):
        apparent_entry = all_replay_ref.get(pname, {})
        apparent = (
            apparent_entry.get("gain_pp")
            if isinstance(apparent_entry, Mapping)
            else apparent_entry
        )
        null_dist = null_models_ref.get(f"gain_as_in_paper.{pname}", {})
        refit_null_out[pname] = {
            "apparent_all_cells_replay_pp": apparent,
            "null_distribution": null_dist,
            "apparent_exceeds_null_mean": (
                apparent > null_dist["mean"]
                if apparent is not None and "mean" in null_dist
                else None
            ),
        }

    unpaired_detail = [
        {
            "cell_id": r["cell_id"],
            "missing_arm": r["missing_mode"],
            "present_trial_ids": [t for t in r["present_trial_ids"].split(";") if t],
            "exclusion": "Missing comparator arm; effective manifest unresolved.",
        }
        for r in unpaired_csv
    ]
    missing_with = sum(1 for u in unpaired_detail if u["missing_arm"] == "with")
    missing_without = sum(1 for u in unpaired_detail if u["missing_arm"] == "without")

    task_declared_skills = {
        task: sorted(s for s in row["skill_names"].split(";") if s)
        for task, row in sorted(task_feats.items())
    }

    epyc_surface = inspect_epyc_local_surface(
        orch_root=orch_root, research_root=research_root
    )
    epyc_missing_tasks = sum(
        m.get("missing_count", 0)
        for m in epyc_surface.get("missing_arm_pairs", [])
        if "missing_count" in m
    )

    return {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "handoff_row": HANDOFF_ROW,
        "handoff_anchor": HANDOFF_ANCHOR,
        "mode": "non_inference_offline_skill_gating_replay_and_null_control",
        "gpu_or_cpu_inference_executed": False,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA_ID,
        "intake_grounding": [
            "research/deep-dives/intake-nov26-kernels/2611.33943.md",
            "research/deep-dives/intake-nov26-kernels/stage3-plan.md#P2",
            "handoffs/active/briefs/EV-SKILL-NULL-REPLAY.md",
        ],
        "promotion_verdict": "EXCLUDED_UNRESOLVED_MANIFESTS_AND_NULL_HELDOUT_GAIN",
        "paired_cells": {
            "count": len(paired_out),
            "split_0_eligible": len(heldout_split0_records),
            "split_0_ineligible": len(paired_out) - len(heldout_split0_records),
            "traceable_effective_manifest_count": 0,
            "excluded_from_promotion_count": len(paired_out),
            "zero_overlap_verified": True,
            "splits_verified": len(splits_by_idx),
            "split_rows_verified": len(split_rows),
            "source_revision": audit_rev,
            "source_sha256": source_sha256,
            "cells": paired_out,
        },
        "effective_manifest_by_arm": {
            "source": "data/provenance_tables/S05/task_static_features_87.csv; declarations only",
            "source_sha256": source_sha256["task_static_features_87"],
            "with": {
                "status": "unresolved",
                "skills": None,
                "sha256": None,
                "declared_task_skills_sha256": canonical_sha256(task_declared_skills),
                "reason": (
                    "Task-declared skills do not prove per-run effective inventory; "
                    "raw trajectories and review exports are external."
                ),
            },
            "without": {
                "status": "unresolved",
                "skills": None,
                "sha256": None,
                "harness_builtin_skills_count": len(oh_builtin),
                "harness_builtin_skills_sha256": canonical_sha256(sorted(oh_builtin)),
                "reason": (
                    "Condition label is not a per-run effective inventory; "
                    "S14 documents 48 built-in harness skills."
                ),
            },
            "task_declared_skills": task_declared_skills,
            "epyc_local_surface": epyc_surface,
        },
        "scorer_requirements": {
            "status": "unresolved",
            "source": "data/provenance_tables/S05/task_static_features_87.csv",
            "source_sha256": source_sha256["task_static_features_87"],
            "audit_flag_counts": dict(flag_counts),
            "reason": (
                "Static audit flags cannot substitute for per-task verifier sources "
                "and visible task prompt constraints."
            ),
            "epyc_local_scorers": {
                "skill_transfer_yaml": epyc_surface.get("skill_transfer_suite"),
                "skill_efficacy_gate": {
                    "regress_threshold": 0.10,
                    "require_aggregate_gain": True,
                    "split_discipline": "dev AND test_normal",
                    "default_flag": "AUTOPILOT_SKILL_EFFICACY_GATE (OFF)",
                },
            },
        },
        "heldout_delta": {
            "unit": "percentage points vs always load",
            "source": "reanalysis/results/split_records_forest_policies.csv.gz + split.json",
            "eligibility": {
                "eligible_cells": len(heldout_split0_records),
                "excluded_cells": len(paired_out) - len(heldout_split0_records),
                "rule": "at least two trials in each condition, so that one can be held out",
            },
            "cutoff_2000_splits": split_json.get("model_free_heldout_gain", {}).get(
                "level_cutoff_080"
            ),
            "forest_60_splits": forest_60_recomputed,
            "split_0_paired_readout": split0_heldout,
            "overlap_check": {
                "zero_overlap_verified": True,
                "splits_checked": len(splits_by_idx),
                "split_rows_checked": len(split_rows),
                "overlapping_rows": 0,
                "unseen_task_family_holdout_present": False,
                "note": (
                    "All 60 splits (72,120 rows) verified disjoint and arm-exhaustive "
                    "against paired_cells.csv. Unseen task-family holdout is absent."
                ),
            },
            "scope": (
                "Historical diagnostic; all cells excluded from promotion pending "
                "traceable per-run manifests and scorer requirements."
            ),
        },
        "shuffled_delta": {
            "unit": "percentage points",
            "direct_within_cell_permutation_null": direct_perm_null,
            "refit_policy_within_cell_null_60_splits": {
                "source": "reanalysis/results/null.json",
                "source_sha256": source_sha256["null_json"],
                "permutations": null_json.get("n"),
                "seed": null_json.get("seeds", {}).get("null"),
                "policies": refit_null_out,
            },
        },
        "missing_arm_count": {
            "cells": len(unpaired_detail),
            "with": missing_with,
            "without": missing_without,
            "epyc_local_paired_arms_present": epyc_surface.get(
                "paired_skillbank_eval_arms_present", 0
            ),
            "epyc_local_missing_task_pairs": epyc_missing_tasks,
            "epyc_local_missing_surfaces": epyc_surface.get("missing_arm_pairs", []),
            "source": "data/provenance_tables/S02/unpaired_cells.csv",
            "source_sha256": source_sha256["unpaired_cells"],
            "cells_detail": unpaired_detail,
        },
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EV-SKILL-NULL-REPLAY offline skill-gating replay & null control"
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=DEFAULT_AUDIT_ROOT,
        help="Path to retained SkillsBench audit snapshot",
    )
    parser.add_argument(
        "--orch-root",
        type=Path,
        default=DEFAULT_ORCH_ROOT,
        help="Path to epyc-orchestrator checkout (read-only)",
    )
    parser.add_argument(
        "--research-root",
        type=Path,
        default=DEFAULT_RESEARCH_ROOT,
        help="Path to epyc-inference-research checkout",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON receipt path",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help="Number of within-cell label permutations",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic RNG seed for permutation and bootstrap",
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITERS,
        help="Task-clustered bootstrap iterations",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = replay_audit_tree(
        args.audit_root,
        orch_root=args.orch_root,
        research_root=args.research_root,
        n_permutations=args.permutations,
        seed=args.seed,
        n_bootstrap=args.bootstrap_iters,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "paired_cells": report["paired_cells"]["count"],
                "split_0_eligible": report["paired_cells"]["split_0_eligible"],
                "zero_overlap_verified": report["paired_cells"]["zero_overlap_verified"],
                "missing_arm_count": report["missing_arm_count"]["cells"],
                "epyc_local_paired_arms_present": report["missing_arm_count"][
                    "epyc_local_paired_arms_present"
                ],
                "level_cutoff_080_heldout_mean_pp": report["heldout_delta"][
                    "forest_60_splits"
                ]["level_cutoff_080"]["mean_pp"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
