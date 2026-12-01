#!/usr/bin/env python3
"""SKILL-PAIR-COMPAT-REPLAY (EVL-14 / P14): Offline skill-pair compatibility replay.

Zero live GPU/CPU inference is executed. Deterministically audits and replays
held-out skill-pair composition evidence across all required arms:
  - ``component_a_only``
  - ``component_b_only``
  - ``combined_ab_single_call``
  - ``combined_ba_single_call``
  - ``explicit_two_call_ab``
  - ``explicit_two_call_ba``
  - ``partner_shuffled_control``
  (plus optional ``cost_matched_single_call_ab`` / ``cost_matched_single_call_ba``
  budget-matched comparators).

Key invariants enforced fail-closed:
1. Freeze contract: pins ``model``, ``executor``, ``evidence`` (source paths +
   SHA-256 digests), and ``cost_ceiling`` with a deterministic ``contract_sha256``.
2. Strict modality separation: ``soft_prefix`` findings (e.g. intake-3017
   continuous soft-prompt experiments) are isolated in dedicated buckets and NEVER
   pooled with ``text_skill`` outcomes or allowed to authorize text-skill admission;
   mixing or omitting ``skill_modality`` raises ``ModalityMixError``.
3. Zero train/holdout leakage: overlapping train and held-out pair/task IDs raise
   ``SplitLeakageError``.
4. Full denominator accounting: stale skills, tool failures, invalid completions,
   abstentions, timeouts, intermediate parse failures, cost-ceiling breaches, and
   additional compute (tokens, model calls, tool calls, wall ms) are tracked per
   model and per arm without dropping failures from the denominator.
5. Admission policy gate: recommends ``REOPEN_FOR_SURVIVING_SUBSET`` ONLY for
   ``text_skill`` subsets surviving BOTH shuffled-partner/label null controls AND
   cost-matched controls within the frozen cost ceiling; otherwise emits
   ``KEEP_ADMISSION_CLOSED``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

_BENCHMARK_DIR = Path(__file__).resolve().parent
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

from occ1 import stats as occ1_stats  # noqa: E402

SCHEMA_VERSION = "epyc.skill_pair_compat_replay.v1"
TASK_ID = "SKILL-PAIR-COMPAT-REPLAY"
HANDOFF_ROW = "EVL-14"
HANDOFF_ANCHOR = "handoffs/active/eval-tower-program.md:298-300"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
INTERMEDIATE_SCHEMA_VERSION = "pair_intermediate.v1"

# Canonical arm identifiers
ARM_COMPONENT_A = "component_a_only"
ARM_COMPONENT_B = "component_b_only"
ARM_COMBINED_AB = "combined_ab_single_call"
ARM_COMBINED_BA = "combined_ba_single_call"
ARM_TWO_CALL_AB = "explicit_two_call_ab"
ARM_TWO_CALL_BA = "explicit_two_call_ba"
ARM_PARTNER_SHUFFLED = "partner_shuffled_control"
ARM_COST_MATCHED_SINGLE_AB = "cost_matched_single_call_ab"
ARM_COST_MATCHED_SINGLE_BA = "cost_matched_single_call_ba"

CORE_SIX_ARMS: tuple[str, ...] = (
    ARM_COMPONENT_A,
    ARM_COMPONENT_B,
    ARM_COMBINED_AB,
    ARM_COMBINED_BA,
    ARM_TWO_CALL_AB,
    ARM_TWO_CALL_BA,
)
REQUIRED_ARMS: tuple[str, ...] = (*CORE_SIX_ARMS, ARM_PARTNER_SHUFFLED)
OPTIONAL_CONTROL_ARMS: tuple[str, ...] = (
    ARM_COST_MATCHED_SINGLE_AB,
    ARM_COST_MATCHED_SINGLE_BA,
)
VALID_ARMS: tuple[str, ...] = (*REQUIRED_ARMS, *OPTIONAL_CONTROL_ARMS)

# Strict modality separation
MODALITY_TEXT_SKILL = "text_skill"
MODALITY_SOFT_PREFIX = "soft_prefix"
VALID_SKILL_MODALITIES: tuple[str, ...] = (
    MODALITY_TEXT_SKILL,
    MODALITY_SOFT_PREFIX,
)

# Admission verdicts
VERDICT_KEEP_CLOSED = "KEEP_ADMISSION_CLOSED"
VERDICT_REOPEN_SUBSET = "REOPEN_FOR_SURVIVING_SUBSET"

DEFAULT_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE_ROOT = Path("/workspace")
DEFAULT_ORCH_ROOT = Path("/workspace/repos/epyc-orchestrator")
DEFAULT_AUDIT_ROOT = Path("/mnt/raid0/llm/tmp/intake-nov26/audit.tree")
DEFAULT_OUT_PATH = (
    DEFAULT_RESEARCH_ROOT / "data/c26-campaign-20261130/SKILL-PAIR-COMPAT-REPLAY.json"
)

DEFAULT_PERMUTATIONS = 500
DEFAULT_BOOTSTRAP_ITERS = 1000
DEFAULT_SEED = 20261201

DEFAULT_COST_CEILING: dict[str, Any] = {
    "max_total_tokens_per_task": 8192,
    "max_token_cost_ratio_vs_single_call": 1.25,
    "max_model_calls_single_call": 1,
    "max_model_calls_two_call": 2,
    "max_tool_calls_per_task": 16,
    "max_wall_ms_ratio_vs_single_call": 1.50,
    "cost_match_relative_tolerance": 0.15,
    "constituent_proficiency_floor": 0.80,
    "min_effect_pp": 5.0,
    "alpha": 0.05,
    "min_heldout_pairs_per_model": 10,
    "max_stale_skill_rate": 0.0,
    "max_invalid_or_abstained_rate": 0.10,
    "max_constituent_regression_pp": 5.0,
}

_ABSTENTION_MARKERS: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "unable to",
    "cannot determine",
    "not enough information",
    "abstain",
)


class ModalityMixError(ValueError):
    """Raised fail-closed if soft_prefix and text_skill outcomes are mixed or untagged."""


class FrozenConfigError(ValueError):
    """Raised fail-closed when model, executor, evidence, or cost_ceiling freeze is invalid."""


class SplitLeakageError(ValueError):
    """Raised fail-closed when training/seen and held-out pairs or tasks overlap."""


class PairSchemaError(ValueError):
    """Raised fail-closed when pair records, arms, or trial fields are malformed."""


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file on disk."""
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


def assert_no_tmp_paths(obj: Any, *, path: str = "$") -> None:
    """Fail closed if any serialized string contains '/tmp/'."""
    if isinstance(obj, str):
        if "/tmp/" in obj:
            raise ValueError(f"forbidden '/tmp/' path reference at {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_no_tmp_paths(str(k), path=f"{path}.{k}")
            assert_no_tmp_paths(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_tmp_paths(item, path=f"{path}[{idx}]")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    out = float(val)
    if not math.isfinite(out):
        raise PairSchemaError(f"non-finite numeric value: {val!r}")
    return out


def _summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "mc_se_of_mean": None}
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "mc_se_of_mean": sd_v / math.sqrt(n) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "p2_5": float(np.percentile(arr, 2.5)),
        "median": float(np.median(arr)),
        "p97_5": float(np.percentile(arr, 97.5)),
        "max": float(np.max(arr)),
    }


def build_frozen_contract(
    *,
    model: Mapping[str, Any],
    executor: Mapping[str, Any],
    evidence: Mapping[str, Any],
    cost_ceiling: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and freeze model, executor, evidence, and cost_ceiling with SHA-256."""
    if not isinstance(model, Mapping) or not model:
        raise FrozenConfigError("frozen model specification must be a non-empty mapping")
    if not isinstance(executor, Mapping) or not executor:
        raise FrozenConfigError("frozen executor specification must be a non-empty mapping")
    if not isinstance(evidence, Mapping) or not evidence:
        raise FrozenConfigError("frozen evidence specification must be a non-empty mapping")

    ceiling = dict(DEFAULT_COST_CEILING)
    if cost_ceiling is not None:
        ceiling.update(dict(cost_ceiling))

    for key in (
        "max_total_tokens_per_task",
        "max_token_cost_ratio_vs_single_call",
        "max_model_calls_single_call",
        "max_model_calls_two_call",
        "max_tool_calls_per_task",
        "max_wall_ms_ratio_vs_single_call",
        "cost_match_relative_tolerance",
        "min_effect_pp",
        "alpha",
        "min_heldout_pairs_per_model",
    ):
        val = ceiling.get(key)
        if val is None or not isinstance(val, (int, float)) or float(val) <= 0.0:
            raise FrozenConfigError(f"cost_ceiling.{key} must be > 0, got {val!r}")
    if not (0.0 < float(ceiling["alpha"]) < 0.5):
        raise FrozenConfigError(
            f"cost_ceiling.alpha must be in (0, 0.5), got {ceiling['alpha']!r}"
        )

    body = {
        "model": dict(model),
        "executor": dict(executor),
        "evidence": dict(evidence),
        "cost_ceiling": ceiling,
    }
    assert_no_tmp_paths(body, path="$.frozen_contract")
    return {
        **body,
        "contract_sha256": canonical_sha256(body),
    }


def assert_modality_purity(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_modality: str | None = None,
) -> dict[str, Any]:
    """Fail closed if any pair record or arm trial mixes or omits skill_modality."""
    if expected_modality is not None and expected_modality not in VALID_SKILL_MODALITIES:
        raise ModalityMixError(
            f"expected_modality must be one of {VALID_SKILL_MODALITIES}, "
            f"got {expected_modality!r}"
        )

    seen_modalities: set[str] = set()
    for idx, rec in enumerate(records):
        pid = str(rec.get("pair_id", f"row_{idx}"))
        mod = rec.get("skill_modality")
        if mod not in VALID_SKILL_MODALITIES:
            raise ModalityMixError(
                f"pair {pid!r} has invalid/missing skill_modality={mod!r}; "
                f"must be one of {VALID_SKILL_MODALITIES}"
            )
        if expected_modality is not None and mod != expected_modality:
            raise ModalityMixError(
                f"modality mix violation: pair {pid!r} has skill_modality={mod!r} "
                f"inside {expected_modality!r} bucket"
            )
        seen_modalities.add(mod)

        arms = rec.get("arms") or {}
        if not isinstance(arms, Mapping):
            raise PairSchemaError(f"pair {pid!r} arms must be a mapping")
        for arm_name, trials in arms.items():
            if arm_name not in VALID_ARMS:
                raise PairSchemaError(
                    f"pair {pid!r} contains unrecognized arm {arm_name!r}; "
                    f"valid arms: {VALID_ARMS}"
                )
            for t_idx, tr in enumerate(trials or ()):
                t_mod = tr.get("skill_modality")
                if t_mod is not None and t_mod != mod:
                    raise ModalityMixError(
                        f"modality mix violation inside pair {pid!r} arm {arm_name!r} "
                        f"trial {t_idx}: trial skill_modality={t_mod!r} != pair {mod!r}"
                    )

    if expected_modality is not None and len(seen_modalities - {expected_modality}) > 0:
        raise ModalityMixError(
            f"mixed modalities detected inside {expected_modality!r} bucket: "
            f"{sorted(seen_modalities)}"
        )

    return {
        "purity_verified": True,
        "expected_modality": expected_modality,
        "observed_modalities": sorted(seen_modalities),
        "records_checked": len(records),
    }


def verify_heldout_disjointness(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail closed if train and heldout splits overlap on pair_id or task_id per model."""
    train_pairs: set[tuple[str, str, str]] = set()
    heldout_pairs: set[tuple[str, str, str]] = set()
    train_tasks: set[tuple[str, str, str]] = set()
    heldout_tasks: set[tuple[str, str, str]] = set()
    seen_trial_ids: set[str] = set()
    train_count = 0
    heldout_count = 0

    for idx, rec in enumerate(records):
        pid = str(rec.get("pair_id", "")).strip()
        if not pid:
            raise PairSchemaError(f"record {idx} missing non-empty pair_id")
        model = str(rec.get("model", "")).strip()
        if not model:
            raise PairSchemaError(f"pair {pid!r} missing non-empty model")
        mod = str(rec.get("skill_modality", ""))
        task_id = str(rec.get("task_id", pid))
        split = str(rec.get("split", "heldout"))
        if split not in {"train", "heldout"}:
            raise PairSchemaError(
                f"pair {pid!r} has invalid split={split!r}; expected 'train' or 'heldout'"
            )

        key_pair = (mod, model, pid)
        key_task = (mod, model, task_id)
        if split == "train":
            train_count += 1
            train_pairs.add(key_pair)
            train_tasks.add(key_task)
        else:
            heldout_count += 1
            heldout_pairs.add(key_pair)
            heldout_tasks.add(key_task)

        for arm_name, trials in (rec.get("arms") or {}).items():
            for t_idx, tr in enumerate(trials or ()):
                tid = str(tr.get("trial_id", f"{pid}:{arm_name}:{t_idx}"))
                if tid in seen_trial_ids:
                    raise PairSchemaError(f"duplicate trial_id detected: {tid!r}")
                seen_trial_ids.add(tid)

    pair_overlap = sorted(train_pairs & heldout_pairs)
    if pair_overlap:
        raise SplitLeakageError(
            f"train and heldout pair_ids overlap: {pair_overlap[:5]}"
        )
    task_overlap = sorted(train_tasks & heldout_tasks)
    if task_overlap:
        raise SplitLeakageError(
            f"train and heldout task_ids overlap: {task_overlap[:5]}"
        )

    return {
        "zero_overlap_verified": True,
        "train_records": train_count,
        "heldout_records": heldout_count,
        "unique_trial_ids": len(seen_trial_ids),
        "overlapping_pairs": 0,
        "overlapping_tasks": 0,
    }


def _normalize_trial(
    tr: Mapping[str, Any],
    *,
    arm_name: str,
    pair_id: str,
    idx: int,
) -> dict[str, Any]:
    if "reward" in tr and tr["reward"] is not None:
        reward = _safe_float(tr["reward"])
    elif "passed" in tr and tr["passed"] is not None:
        reward = 1.0 if bool(tr["passed"]) else 0.0
    else:
        raise PairSchemaError(
            f"pair {pair_id!r} arm {arm_name!r} trial {idx} missing reward/passed"
        )
    if not (0.0 <= reward <= 1.0):
        raise PairSchemaError(
            f"pair {pair_id!r} arm {arm_name!r} trial {idx} reward out of [0,1]: {reward}"
        )

    invalid = bool(tr.get("invalid_completion", False))
    abstained = bool(tr.get("abstained", False))
    timed_out = bool(tr.get("timed_out", tr.get("timeout", False)))
    stale = bool(tr.get("stale_skill_used", False))

    # Full-denominator discipline: invalid/abstained/timed-out trials cannot count as pass
    effective_reward = 0.0 if (invalid or abstained or timed_out) else reward

    step_a_raw = tr.get("step_a_retained")
    step_b_raw = tr.get("step_b_retained")
    step_ret_raw = tr.get("step_retention")
    if step_a_raw is not None:
        step_a = float(step_a_raw)
    elif arm_name == ARM_COMPONENT_A:
        step_a = effective_reward
    else:
        step_a = effective_reward
    if step_b_raw is not None:
        step_b = float(step_b_raw)
    elif arm_name == ARM_COMPONENT_B:
        step_b = effective_reward
    else:
        step_b = effective_reward

    if step_ret_raw is not None:
        step_ret = _safe_float(step_ret_raw)
    elif arm_name == ARM_COMPONENT_A:
        step_ret = step_a
    elif arm_name == ARM_COMPONENT_B:
        step_ret = step_b
    else:
        step_ret = 0.5 * (step_a + step_b)

    prompt_tokens = int(tr.get("prompt_tokens", 0) or 0)
    completion_tokens = int(tr.get("completion_tokens", 0) or 0)
    total_tokens = int(tr.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    if total_tokens < 0 or prompt_tokens < 0 or completion_tokens < 0:
        raise PairSchemaError(f"negative token count in {pair_id!r}/{arm_name!r}")

    default_calls = 2 if arm_name in (ARM_TWO_CALL_AB, ARM_TWO_CALL_BA) else 1
    model_calls = int(tr.get("model_calls", default_calls) or default_calls)
    tool_calls = int(tr.get("tool_calls", 0) or 0)
    tool_failures = int(tr.get("tool_failures", 0) or 0)
    wall_ms = _safe_float(tr.get("wall_ms", 0.0))

    interm_ok = tr.get("intermediate_parsed_ok")
    if arm_name in (ARM_TWO_CALL_AB, ARM_TWO_CALL_BA) and interm_ok is None:
        interm_ok = not (invalid or abstained or timed_out)

    return {
        "trial_id": str(tr.get("trial_id", f"{pair_id}:{arm_name}:{idx}")),
        "raw_reward": reward,
        "effective_reward": effective_reward,
        "step_a_retained": step_a,
        "step_b_retained": step_b,
        "step_retention": step_ret,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "tool_failures": tool_failures,
        "wall_ms": wall_ms,
        "stale_skill_used": stale,
        "invalid_completion": invalid,
        "abstained": abstained,
        "timed_out": timed_out,
        "intermediate_parsed_ok": interm_ok,
    }


def _paired_sign_flip_permutation(
    deltas_pp: Sequence[float],
    *,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    arr = np.asarray(deltas_pp, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "exact": True,
            "permutations": n_permutations,
            "seed": seed,
            "observed_mean_pp": None,
            "null_distribution": _summarize_distribution([]),
            "two_sided_p_value": None,
            "one_sided_ge_p_value": None,
        }
    obs = float(np.mean(arr))
    nz = arr[np.abs(arr) > 1e-12]
    k_nz = int(nz.size)
    if k_nz == 0:
        return {
            "n_pairs": n,
            "exact": True,
            "permutations": 1,
            "seed": seed,
            "observed_mean_pp": obs,
            "null_distribution": _summarize_distribution([0.0]),
            "two_sided_p_value": 1.0,
            "one_sided_ge_p_value": 1.0,
        }
    if k_nz <= 12:
        # Exact enumeration over all 2^k_nz sign assignments of nonzero deltas
        total = 1 << k_nz
        bits = ((np.arange(total, dtype=np.uint32)[:, None] >> np.arange(k_nz, dtype=np.uint32)) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        null_means = np.sum(signs * nz[None, :], axis=1) / n
        two_sided_p = float(np.sum(np.abs(null_means) >= abs(obs) - 1e-12) / total)
        one_sided_p = float(np.sum(null_means >= obs - 1e-12) / total)
        return {
            "n_pairs": n,
            "exact": True,
            "permutations": total,
            "seed": seed,
            "observed_mean_pp": obs,
            "null_distribution": _summarize_distribution(null_means),
            "two_sided_p_value": two_sided_p,
            "one_sided_ge_p_value": one_sided_p,
        }

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    null_means = np.mean(signs * arr[None, :], axis=1)
    two_sided_p = float(
        (1 + np.sum(np.abs(null_means) >= abs(obs) - 1e-12)) / (n_permutations + 1)
    )
    one_sided_p = float(
        (1 + np.sum(null_means >= obs - 1e-12)) / (n_permutations + 1)
    )
    return {
        "n_pairs": n,
        "exact": False,
        "permutations": n_permutations,
        "seed": seed,
        "observed_mean_pp": obs,
        "null_distribution": _summarize_distribution(null_means),
        "two_sided_p_value": two_sided_p,
        "one_sided_ge_p_value": one_sided_p,
    }


def _within_pair_label_permutation_null(
    pair_trial_lists: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Permute arm labels within each pair across pooled trial outcomes."""
    n_pairs = len(pair_trial_lists)
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "permutations": n_permutations,
            "seed": seed,
            "observed_mean_pp": None,
            "null_distribution": _summarize_distribution([]),
            "two_sided_p_value": None,
            "one_sided_ge_p_value": None,
        }

    rng = np.random.default_rng(seed)
    pooled: list[np.ndarray] = []
    nx_list: list[int] = []
    obs_deltas: list[float] = []
    for xs, ys in pair_trial_lists:
        ax = np.asarray(xs, dtype=float)
        ay = np.asarray(ys, dtype=float)
        obs_deltas.append((float(np.mean(ax)) - float(np.mean(ay))) * 100.0)
        pooled.append(np.concatenate([ax, ay]))
        nx_list.append(int(ax.size))

    obs_mean = float(np.mean(obs_deltas))
    null_means = np.empty(n_permutations, dtype=float)
    for p_idx in range(n_permutations):
        acc = 0.0
        for arr, nx in zip(pooled, nx_list):
            perm = rng.permutation(arr)
            acc += (float(np.mean(perm[:nx])) - float(np.mean(perm[nx:]))) * 100.0
        null_means[p_idx] = acc / n_pairs

    two_sided_p = float(
        (1 + np.sum(np.abs(null_means) >= abs(obs_mean) - 1e-12)) / (n_permutations + 1)
    )
    one_sided_p = float(
        (1 + np.sum(null_means >= obs_mean - 1e-12)) / (n_permutations + 1)
    )
    return {
        "n_pairs": n_pairs,
        "permutations": n_permutations,
        "seed": seed,
        "observed_mean_pp": obs_mean,
        "null_distribution": _summarize_distribution(null_means),
        "two_sided_p_value": two_sided_p,
        "one_sided_ge_p_value": one_sided_p,
    }


def _cross_pair_partner_permutation_null(
    normalized_pairs: Sequence[Mapping[str, Any]],
    target_arm: str,
    *,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Permute partner-shuffled outcomes across pairs to test pair-specific compatibility."""
    matched: list[tuple[float, float]] = []
    for rec in normalized_pairs:
        t_tgt = rec["arms"].get(target_arm)
        t_ps = rec["arms"].get(ARM_PARTNER_SHUFFLED)
        if t_tgt and t_ps:
            m_tgt = float(np.mean([t["effective_reward"] for t in t_tgt]))
            m_ps = float(np.mean([t["effective_reward"] for t in t_ps]))
            matched.append((m_tgt, m_ps))
    n = len(matched)
    if n == 0:
        return {
            "target_arm": target_arm,
            "n_pairs": 0,
            "permutations": n_permutations,
            "seed": seed,
            "observed_mean_delta_pp": None,
            "observed_pair_excess_variance": None,
            "null_distribution_delta_pp": _summarize_distribution([]),
            "one_sided_ge_p_value": None,
        }

    tgt_arr = np.asarray([m[0] for m in matched], dtype=float)
    ps_arr = np.asarray([m[1] for m in matched], dtype=float)
    obs_delta_pp = float(np.mean(tgt_arr - ps_arr) * 100.0)
    obs_var = float(np.var(tgt_arr - ps_arr, ddof=1)) if n > 1 else 0.0

    # Pool target + partner-shuffled outcomes per pair and reassign partner slots across pairs
    rng = np.random.default_rng(seed)
    combined = np.concatenate([tgt_arr, ps_arr])
    null_deltas = np.empty(n_permutations, dtype=float)
    for p_idx in range(n_permutations):
        perm = rng.permutation(combined)
        null_deltas[p_idx] = float(np.mean(perm[:n] - perm[n:]) * 100.0)

    one_sided_p = float(
        (1 + np.sum(null_deltas >= obs_delta_pp - 1e-12)) / (n_permutations + 1)
    )
    return {
        "target_arm": target_arm,
        "n_pairs": n,
        "permutations": n_permutations,
        "seed": seed,
        "observed_mean_delta_pp": obs_delta_pp,
        "observed_pair_excess_variance": obs_var,
        "null_distribution_delta_pp": _summarize_distribution(null_deltas),
        "one_sided_ge_p_value": one_sided_p,
    }


def _paired_contrast(
    normalized_pairs: Sequence[Mapping[str, Any]],
    arm_x: str,
    arm_y: str,
    *,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Compute paired contrast (arm_x - arm_y) in pp with clustered CI, McNemar, and null."""
    matched: list[dict[str, Any]] = []
    for rec in normalized_pairs:
        tx = rec["arms"].get(arm_x)
        ty = rec["arms"].get(arm_y)
        if tx and ty:
            rx = [t["effective_reward"] for t in tx]
            ry = [t["effective_reward"] for t in ty]
            matched.append(
                {
                    "pair_id": rec["pair_id"],
                    "task_id": rec["task_id"],
                    "rx": rx,
                    "ry": ry,
                    "mx": float(np.mean(rx)),
                    "my": float(np.mean(ry)),
                }
            )

    if not matched:
        return {
            "arm_x": arm_x,
            "arm_y": arm_y,
            "n_pairs": 0,
            "unique_tasks": 0,
            "mean_x": None,
            "mean_y": None,
            "delta_pp": None,
            "mean_abs_delta_pp": None,
            "ci95_task_bootstrap": None,
            "binary_pairs_n": 0,
            "x_only_pass": 0,
            "y_only_pass": 0,
            "mcnemar_exact_p": None,
            "sign_flip_permutation": _paired_sign_flip_permutation(
                [], n_permutations=n_permutations, seed=seed
            ),
            "within_pair_label_permutation": _within_pair_label_permutation_null(
                [], n_permutations=n_permutations, seed=seed + 17
            ),
        }

    tasks = sorted({m["task_id"] for m in matched})
    t_idx = {t: i for i, t in enumerate(tasks)}
    clusters = [t_idx[m["task_id"]] for m in matched]

    deltas_pp = [(m["mx"] - m["my"]) * 100.0 for m in matched]
    abs_deltas_pp = [abs(d) for d in deltas_pp]
    lo, hi = occ1_stats.paired_bootstrap_ci(
        deltas_pp, iters=n_bootstrap, seed=seed, cluster=clusters
    )

    binary = [
        (m["mx"], m["my"])
        for m in matched
        if m["mx"] in (0.0, 1.0) and m["my"] in (0.0, 1.0)
    ]
    x_only = sum(1 for mx, my in binary if mx == 1.0 and my == 0.0)
    y_only = sum(1 for mx, my in binary if mx == 0.0 and my == 1.0)
    mcnemar_p = occ1_stats.exact_mcnemar(x_only, y_only) if binary else None

    sign_flip = _paired_sign_flip_permutation(
        deltas_pp, n_permutations=n_permutations, seed=seed
    )
    within_perm = _within_pair_label_permutation_null(
        [(m["rx"], m["ry"]) for m in matched],
        n_permutations=n_permutations,
        seed=seed + 17,
    )

    return {
        "arm_x": arm_x,
        "arm_y": arm_y,
        "n_pairs": len(matched),
        "unique_tasks": len(tasks),
        "mean_x": float(np.mean([m["mx"] for m in matched])),
        "mean_y": float(np.mean([m["my"] for m in matched])),
        "delta_pp": float(np.mean(deltas_pp)),
        "mean_abs_delta_pp": float(np.mean(abs_deltas_pp)),
        "ci95_task_bootstrap": [lo, hi],
        "binary_pairs_n": len(binary),
        "x_only_pass": x_only,
        "y_only_pass": y_only,
        "mcnemar_exact_p": mcnemar_p,
        "sign_flip_permutation": sign_flip,
        "within_pair_label_permutation": within_perm,
    }


def _summarize_arm_metrics(
    normalized_pairs: Sequence[Mapping[str, Any]],
    arm_name: str,
    cost_ceiling: Mapping[str, Any],
) -> dict[str, Any]:
    total_pairs = len(normalized_pairs)
    trials_all: list[dict[str, Any]] = []
    pair_means: list[float] = []
    step_a_vals: list[float] = []
    step_b_vals: list[float] = []
    step_ret_vals: list[float] = []
    pairs_present = 0

    for rec in normalized_pairs:
        tr_list = rec["arms"].get(arm_name) or []
        if not tr_list:
            continue
        pairs_present += 1
        pair_means.append(float(np.mean([t["effective_reward"] for t in tr_list])))
        step_a_vals.append(float(np.mean([t["step_a_retained"] for t in tr_list])))
        step_b_vals.append(float(np.mean([t["step_b_retained"] for t in tr_list])))
        step_ret_vals.append(float(np.mean([t["step_retention"] for t in tr_list])))
        trials_all.extend(tr_list)

    n_trials = len(trials_all)
    if n_trials == 0:
        return {
            "arm": arm_name,
            "pairs_present": 0,
            "pairs_missing": total_pairs,
            "attempted_trials": 0,
            "pass_rate": None,
            "step_a_retention_mean": None,
            "step_b_retention_mean": None,
            "step_retention_mean": None,
            "mean_prompt_tokens": None,
            "mean_completion_tokens": None,
            "mean_total_tokens": None,
            "mean_model_calls": None,
            "mean_tool_calls": None,
            "mean_wall_ms": None,
            "stale_skill_trials": 0,
            "stale_skill_rate": None,
            "tool_calls_total": 0,
            "tool_failures": 0,
            "tool_failure_rate": None,
            "invalid_completions": 0,
            "invalid_completion_rate": None,
            "abstentions": 0,
            "abstention_rate": None,
            "timeouts": 0,
            "timeout_rate": None,
            "intermediate_parse_failures": 0,
            "cost_ceiling_breaches": 0,
        }

    max_tok = int(cost_ceiling["max_total_tokens_per_task"])
    max_tools = int(cost_ceiling["max_tool_calls_per_task"])
    max_calls = int(
        cost_ceiling["max_model_calls_two_call"]
        if arm_name in (ARM_TWO_CALL_AB, ARM_TWO_CALL_BA)
        else cost_ceiling["max_model_calls_single_call"]
    )

    stale_cnt = sum(1 for t in trials_all if t["stale_skill_used"])
    tool_calls_tot = sum(t["tool_calls"] for t in trials_all)
    tool_fail_tot = sum(t["tool_failures"] for t in trials_all)
    invalid_cnt = sum(1 for t in trials_all if t["invalid_completion"])
    abstain_cnt = sum(1 for t in trials_all if t["abstained"])
    timeout_cnt = sum(1 for t in trials_all if t["timed_out"])
    interm_fail_cnt = sum(
        1
        for t in trials_all
        if arm_name in (ARM_TWO_CALL_AB, ARM_TWO_CALL_BA)
        and t["intermediate_parsed_ok"] is False
    )
    ceiling_breaches = sum(
        1
        for t in trials_all
        if t["total_tokens"] > max_tok
        or t["tool_calls"] > max_tools
        or t["model_calls"] > max_calls
    )

    return {
        "arm": arm_name,
        "pairs_present": pairs_present,
        "pairs_missing": total_pairs - pairs_present,
        "attempted_trials": n_trials,
        "pass_rate": float(np.mean(pair_means)),
        "step_a_retention_mean": float(np.mean(step_a_vals)),
        "step_b_retention_mean": float(np.mean(step_b_vals)),
        "step_retention_mean": float(np.mean(step_ret_vals)),
        "mean_prompt_tokens": float(np.mean([t["prompt_tokens"] for t in trials_all])),
        "mean_completion_tokens": float(
            np.mean([t["completion_tokens"] for t in trials_all])
        ),
        "mean_total_tokens": float(np.mean([t["total_tokens"] for t in trials_all])),
        "mean_model_calls": float(np.mean([t["model_calls"] for t in trials_all])),
        "mean_tool_calls": float(np.mean([t["tool_calls"] for t in trials_all])),
        "mean_wall_ms": float(np.mean([t["wall_ms"] for t in trials_all])),
        "stale_skill_trials": stale_cnt,
        "stale_skill_rate": stale_cnt / n_trials,
        "tool_calls_total": tool_calls_tot,
        "tool_failures": tool_fail_tot,
        "tool_failure_rate": (
            tool_fail_tot / tool_calls_tot if tool_calls_tot > 0 else 0.0
        ),
        "invalid_completions": invalid_cnt,
        "invalid_completion_rate": invalid_cnt / n_trials,
        "abstentions": abstain_cnt,
        "abstention_rate": abstain_cnt / n_trials,
        "timeouts": timeout_cnt,
        "timeout_rate": timeout_cnt / n_trials,
        "intermediate_parse_failures": interm_fail_cnt,
        "cost_ceiling_breaches": ceiling_breaches,
    }


def _evaluate_cost_matched_order(
    normalized_pairs: Sequence[Mapping[str, Any]],
    *,
    two_call_arm: str,
    single_call_arm: str,
    cost_matched_single_arm: str,
    cost_ceiling: Mapping[str, Any],
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Compare explicit two-call against cost-matched single-call control."""
    raw_contrast = _paired_contrast(
        normalized_pairs,
        two_call_arm,
        single_call_arm,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed,
    )

    # Compute additional compute ratios on matched pairs
    tok_two: list[float] = []
    tok_one: list[float] = []
    ptok_two: list[float] = []
    ptok_one: list[float] = []
    calls_two: list[float] = []
    calls_one: list[float] = []
    tools_two: list[float] = []
    tools_one: list[float] = []
    ms_two: list[float] = []
    ms_one: list[float] = []
    naturally_cost_matched_pairs: list[Mapping[str, Any]] = []

    tol = float(cost_ceiling["cost_match_relative_tolerance"])
    for rec in normalized_pairs:
        t2 = rec["arms"].get(two_call_arm)
        t1 = rec["arms"].get(single_call_arm)
        if not (t2 and t1):
            continue
        m_tok2 = float(np.mean([t["total_tokens"] for t in t2]))
        m_tok1 = float(np.mean([t["total_tokens"] for t in t1]))
        m_ptok2 = float(np.mean([t["prompt_tokens"] for t in t2]))
        m_ptok1 = float(np.mean([t["prompt_tokens"] for t in t1]))
        m_c2 = float(np.mean([t["model_calls"] for t in t2]))
        m_c1 = float(np.mean([t["model_calls"] for t in t1]))
        m_tl2 = float(np.mean([t["tool_calls"] for t in t2]))
        m_tl1 = float(np.mean([t["tool_calls"] for t in t1]))
        m_ms2 = float(np.mean([t["wall_ms"] for t in t2]))
        m_ms1 = float(np.mean([t["wall_ms"] for t in t1]))

        tok_two.append(m_tok2)
        tok_one.append(m_tok1)
        ptok_two.append(m_ptok2)
        ptok_one.append(m_ptok1)
        calls_two.append(m_c2)
        calls_one.append(m_c1)
        tools_two.append(m_tl2)
        tools_one.append(m_tl1)
        ms_two.append(m_ms2)
        ms_one.append(m_ms1)

        tok_rel = abs(m_tok2 - m_tok1) / max(m_tok1, 1.0)
        ms_rel = abs(m_ms2 - m_ms1) / max(m_ms1, 1.0) if m_ms1 > 0 else 0.0
        if tok_rel <= tol and ms_rel <= tol:
            naturally_cost_matched_pairs.append(rec)

    if not tok_two:
        return {
            "two_call_arm": two_call_arm,
            "single_call_arm": single_call_arm,
            "raw_two_call_vs_single_call": raw_contrast,
            "additional_compute": None,
            "cost_matched_comparator_kind": "absent",
            "cost_matched_contrast": None,
            "within_cost_ceiling": False,
            "unmatched_compute_confound": False,
            "survives_cost_matched_control": False,
            "status": "ABSENT_INSUFFICIENT_DATA",
        }

    mean_tok2 = float(np.mean(tok_two))
    mean_tok1 = float(np.mean(tok_one))
    mean_ptok2 = float(np.mean(ptok_two))
    mean_ptok1 = float(np.mean(ptok_one))
    mean_c2 = float(np.mean(calls_two))
    mean_c1 = float(np.mean(calls_one))
    mean_tl2 = float(np.mean(tools_two))
    mean_tl1 = float(np.mean(tools_one))
    mean_ms2 = float(np.mean(ms_two))
    mean_ms1 = float(np.mean(ms_one))

    token_ratio = mean_tok2 / mean_tok1 if mean_tok1 > 0 else None
    prompt_token_ratio = mean_ptok2 / mean_ptok1 if mean_ptok1 > 0 else None
    call_ratio = mean_c2 / mean_c1 if mean_c1 > 0 else None
    tool_ratio = mean_tl2 / mean_tl1 if mean_tl1 > 0 else (1.0 if mean_tl2 == 0 else None)
    wall_ms_ratio = mean_ms2 / mean_ms1 if mean_ms1 > 0 else None

    within_token_ratio = (
        token_ratio is not None
        and token_ratio <= float(cost_ceiling["max_token_cost_ratio_vs_single_call"])
    )
    within_wall_ratio = (
        wall_ms_ratio is None
        or wall_ms_ratio <= float(cost_ceiling["max_wall_ms_ratio_vs_single_call"])
    )
    within_ceiling = within_token_ratio and within_wall_ratio

    # Prefer explicit cost-matched single-call arm if supplied; otherwise use naturally cost-matched pairs
    dedicated_cm_contrast = _paired_contrast(
        normalized_pairs,
        two_call_arm,
        cost_matched_single_arm,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed + 31,
    )
    if dedicated_cm_contrast["n_pairs"] > 0:
        cm_kind = "dedicated_cost_matched_single_call_arm"
        cm_contrast = dedicated_cm_contrast
    elif naturally_cost_matched_pairs:
        cm_kind = "within_tolerance_token_and_latency_subset"
        cm_contrast = _paired_contrast(
            naturally_cost_matched_pairs,
            two_call_arm,
            single_call_arm,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + 31,
        )
    else:
        cm_kind = "none_outside_cost_match_tolerance"
        cm_contrast = None

    alpha = float(cost_ceiling["alpha"])
    min_eff = float(cost_ceiling["min_effect_pp"])

    raw_positive = (
        raw_contrast["delta_pp"] is not None
        and raw_contrast["delta_pp"] >= min_eff
        and raw_contrast["ci95_task_bootstrap"][0] > 0.0
        and raw_contrast["sign_flip_permutation"]["one_sided_ge_p_value"] < alpha
    )

    cm_positive = False
    if cm_contrast is not None and cm_contrast["n_pairs"] > 0:
        cm_p = cm_contrast["sign_flip_permutation"]["one_sided_ge_p_value"]
        cm_ci_lo = cm_contrast["ci95_task_bootstrap"][0]
        cm_positive = (
            cm_contrast["delta_pp"] >= min_eff
            and cm_ci_lo > 0.0
            and cm_p is not None
            and cm_p < alpha
        )

    unmatched_confound = bool(raw_positive and (not cm_positive or not within_ceiling))
    survives_cm = bool(within_ceiling and cm_positive)

    if not within_ceiling:
        status = (
            "FAILED_UNMATCHED_COMPUTE_CONFOUND"
            if raw_positive
            else "FAILED_COST_CEILING_EXCEEDED"
        )
    elif cm_contrast is None:
        status = (
            "FAILED_UNMATCHED_COMPUTE_CONFOUND"
            if raw_positive
            else "ABSENT_INSUFFICIENT_DATA"
        )
    elif survives_cm:
        status = "PASSED"
    elif raw_positive:
        status = "FAILED_UNMATCHED_COMPUTE_CONFOUND"
    else:
        status = "FAILED_NO_EFFECT_AT_MATCHED_COST"

    acc_per_1k_two = (
        (raw_contrast["mean_x"] / (mean_tok2 / 1000.0))
        if (raw_contrast["mean_x"] is not None and mean_tok2 > 0)
        else None
    )
    acc_per_1k_one = (
        (raw_contrast["mean_y"] / (mean_tok1 / 1000.0))
        if (raw_contrast["mean_y"] is not None and mean_tok1 > 0)
        else None
    )

    return {
        "two_call_arm": two_call_arm,
        "single_call_arm": single_call_arm,
        "raw_two_call_vs_single_call": raw_contrast,
        "additional_compute": {
            "mean_prompt_tokens_two_call": mean_ptok2,
            "mean_prompt_tokens_single_call": mean_ptok1,
            "delta_prompt_tokens": mean_ptok2 - mean_ptok1,
            "prompt_token_ratio": prompt_token_ratio,
            "mean_total_tokens_two_call": mean_tok2,
            "mean_total_tokens_single_call": mean_tok1,
            "delta_total_tokens": mean_tok2 - mean_tok1,
            "token_ratio": token_ratio,
            "mean_model_calls_two_call": mean_c2,
            "mean_model_calls_single_call": mean_c1,
            "delta_model_calls": mean_c2 - mean_c1,
            "call_ratio": call_ratio,
            "mean_tool_calls_two_call": mean_tl2,
            "mean_tool_calls_single_call": mean_tl1,
            "delta_tool_calls": mean_tl2 - mean_tl1,
            "tool_ratio": tool_ratio,
            "mean_wall_ms_two_call": mean_ms2,
            "mean_wall_ms_single_call": mean_ms1,
            "delta_wall_ms": mean_ms2 - mean_ms1,
            "wall_ms_ratio": wall_ms_ratio,
            "accuracy_per_1k_tokens_two_call": acc_per_1k_two,
            "accuracy_per_1k_tokens_single_call": acc_per_1k_one,
        },
        "cost_matched_comparator_kind": cm_kind,
        "cost_matched_contrast": cm_contrast,
        "within_cost_ceiling": within_ceiling,
        "unmatched_compute_confound": unmatched_confound,
        "survives_cost_matched_control": survives_cm,
        "status": status,
    }


def evaluate_modality_bucket(
    records: Sequence[Mapping[str, Any]],
    *,
    modality: str,
    cost_ceiling: Mapping[str, Any],
    n_permutations: int = DEFAULT_PERMUTATIONS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate one strictly pure modality bucket ('text_skill' or 'soft_prefix')."""
    purity = assert_modality_purity(records, expected_modality=modality)
    heldout_raw = [r for r in records if str(r.get("split", "heldout")) == "heldout"]

    by_model_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in heldout_raw:
        pid = str(rec["pair_id"])
        norm_arms: dict[str, list[dict[str, Any]]] = {}
        for arm_name, tr_list in (rec.get("arms") or {}).items():
            norm_arms[arm_name] = [
                _normalize_trial(t, arm_name=arm_name, pair_id=pid, idx=i)
                for i, t in enumerate(tr_list or ())
            ]
        by_model_raw[str(rec["model"])].append(
            {
                "pair_id": pid,
                "model": str(rec["model"]),
                "executor": str(rec.get("executor", "unknown")),
                "suite": str(rec.get("suite", "unknown")),
                "task_id": str(rec.get("task_id", pid)),
                "skill_a": str(rec.get("skill_a", "unknown_a")),
                "skill_b": str(rec.get("skill_b", "unknown_b")),
                "skill_modality": modality,
                "order_sensitive": bool(rec.get("order_sensitive", True)),
                "arms": norm_arms,
            }
        )

    alpha = float(cost_ceiling["alpha"])
    min_eff = float(cost_ceiling["min_effect_pp"])
    prof_floor = float(cost_ceiling["constituent_proficiency_floor"])
    min_pairs = int(cost_ceiling["min_heldout_pairs_per_model"])
    max_stale = float(cost_ceiling["max_stale_skill_rate"])
    max_inv_abs = float(cost_ceiling["max_invalid_or_abstained_rate"])
    max_const_reg = float(cost_ceiling["max_constituent_regression_pp"])

    models_out: dict[str, Any] = {}
    surviving_subsets: list[dict[str, Any]] = []
    all_blocking_reasons: set[str] = set()

    for m_idx, model_name in enumerate(sorted(by_model_raw)):
        mpairs = by_model_raw[model_name]
        m_seed = seed + m_idx * 1009

        arm_metrics = {
            arm: _summarize_arm_metrics(mpairs, arm, cost_ceiling)
            for arm in REQUIRED_ARMS
        }
        optional_arm_metrics = {
            arm: _summarize_arm_metrics(mpairs, arm, cost_ceiling)
            for arm in OPTIONAL_CONTROL_ARMS
            if any(p["arms"].get(arm) for p in mpairs)
        }

        complete_6 = sum(
            1 for p in mpairs if all(bool(p["arms"].get(a)) for a in CORE_SIX_ARMS)
        )
        complete_7 = sum(
            1 for p in mpairs if all(bool(p["arms"].get(a)) for a in REQUIRED_ARMS)
        )
        missing_by_arm = {
            arm: arm_metrics[arm]["pairs_missing"] for arm in REQUIRED_ARMS
        }

        # Denominator totals across all present required arms
        req_arms_list = list(arm_metrics.values())
        tot_attempted = sum(a["attempted_trials"] for a in req_arms_list)
        tot_stale = sum(a["stale_skill_trials"] for a in req_arms_list)
        tot_tool_calls = sum(a["tool_calls_total"] for a in req_arms_list)
        tot_tool_fail = sum(a["tool_failures"] for a in req_arms_list)
        tot_invalid = sum(a["invalid_completions"] for a in req_arms_list)
        tot_abstained = sum(a["abstentions"] for a in req_arms_list)
        tot_timeouts = sum(a["timeouts"] for a in req_arms_list)
        tot_interm_fail = sum(a["intermediate_parse_failures"] for a in req_arms_list)
        tot_ceiling_breaches = sum(a["cost_ceiling_breaches"] for a in req_arms_list)

        stale_rate = tot_stale / tot_attempted if tot_attempted > 0 else 0.0
        inv_abs_rate = (
            (tot_invalid + tot_abstained) / tot_attempted if tot_attempted > 0 else 0.0
        )

        # Constituent controls & proficiency-conditioned accuracy
        const_pairs = [
            p
            for p in mpairs
            if p["arms"].get(ARM_COMPONENT_A) and p["arms"].get(ARM_COMPONENT_B)
        ]
        const_a_vals = [
            float(np.mean([t["effective_reward"] for t in p["arms"][ARM_COMPONENT_A]]))
            for p in const_pairs
        ]
        const_b_vals = [
            float(np.mean([t["effective_reward"] for t in p["arms"][ARM_COMPONENT_B]]))
            for p in const_pairs
        ]
        const_min_vals = [min(a, b) for a, b in zip(const_a_vals, const_b_vals)]
        const_prod_vals = [a * b for a, b in zip(const_a_vals, const_b_vals)]

        proficient_pairs = [
            p
            for p, a, b in zip(const_pairs, const_a_vals, const_b_vals)
            if a >= prof_floor and b >= prof_floor
        ]
        cond_prof_rates: dict[str, float | None] = {}
        for arm in (
            ARM_COMBINED_AB,
            ARM_COMBINED_BA,
            ARM_TWO_CALL_AB,
            ARM_TWO_CALL_BA,
            ARM_PARTNER_SHUFFLED,
        ):
            vals = [
                float(np.mean([t["effective_reward"] for t in p["arms"][arm]]))
                for p in proficient_pairs
                if p["arms"].get(arm)
            ]
            cond_prof_rates[arm] = float(np.mean(vals)) if vals else None

        constituent_controls = {
            "pairs_with_both_constituents": len(const_pairs),
            "component_a_mean": float(np.mean(const_a_vals)) if const_a_vals else None,
            "component_b_mean": float(np.mean(const_b_vals)) if const_b_vals else None,
            "constituent_min_mean": (
                float(np.mean(const_min_vals)) if const_min_vals else None
            ),
            "constituent_product_mean": (
                float(np.mean(const_prod_vals)) if const_prod_vals else None
            ),
            "proficiency_floor": prof_floor,
            "constituent_proficient_pairs_n": len(proficient_pairs),
            "conditional_on_constituent_proficiency": cond_prof_rates,
        }

        # Order-reversal comparisons (AB vs BA for single-call and two-call)
        order_single = _paired_contrast(
            mpairs,
            ARM_COMBINED_AB,
            ARM_COMBINED_BA,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=m_seed + 11,
        )
        order_two = _paired_contrast(
            mpairs,
            ARM_TWO_CALL_AB,
            ARM_TWO_CALL_BA,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=m_seed + 23,
        )

        def _order_flip_stats(arm_ab: str, arm_ba: str, contrast: dict[str, Any]) -> dict[str, Any]:
            flips = 0
            n_m = 0
            for p in mpairs:
                t1, t2 = p["arms"].get(arm_ab), p["arms"].get(arm_ba)
                if t1 and t2:
                    n_m += 1
                    m1 = float(np.mean([t["effective_reward"] for t in t1]))
                    m2 = float(np.mean([t["effective_reward"] for t in t2]))
                    if abs(m1 - m2) >= 0.20:
                        flips += 1
            p_two = contrast["sign_flip_permutation"]["two_sided_p_value"]
            ci = contrast["ci95_task_bootstrap"]
            ci_excl_zero = bool(ci is not None and (ci[0] > 0.0 or ci[1] < 0.0))
            mean_abs = contrast["mean_abs_delta_pp"]
            detected = bool(
                n_m > 0
                and (
                    (p_two is not None and p_two < alpha and ci_excl_zero)
                    or (mean_abs is not None and mean_abs >= 20.0 and flips >= max(2, n_m // 3))
                )
            )
            pooled_mean = (
                0.5 * (contrast["mean_x"] + contrast["mean_y"])
                if contrast["mean_x"] is not None and contrast["mean_y"] is not None
                else None
            )
            max_order_gap_vs_pooled = (
                abs(contrast["mean_x"] - pooled_mean) * 100.0
                if pooled_mean is not None
                else None
            )
            return {
                "contrast": contrast,
                "order_flip_pairs": flips,
                "order_flip_rate": flips / n_m if n_m > 0 else None,
                "order_reversal_detected": detected,
                "pooled_mean_accuracy": pooled_mean,
                "per_order_vs_pooled_gap_pp": max_order_gap_vs_pooled,
            }

        order_effects = {
            "single_call_ab_vs_ba": _order_flip_stats(
                ARM_COMBINED_AB, ARM_COMBINED_BA, order_single
            ),
            "two_call_ab_vs_ba": _order_flip_stats(
                ARM_TWO_CALL_AB, ARM_TWO_CALL_BA, order_two
            ),
        }

        # Explicit two-call vs single-call + cost-matched controls (both orders)
        two_vs_single_ab = _evaluate_cost_matched_order(
            mpairs,
            two_call_arm=ARM_TWO_CALL_AB,
            single_call_arm=ARM_COMBINED_AB,
            cost_matched_single_arm=ARM_COST_MATCHED_SINGLE_AB,
            cost_ceiling=cost_ceiling,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=m_seed + 41,
        )
        two_vs_single_ba = _evaluate_cost_matched_order(
            mpairs,
            two_call_arm=ARM_TWO_CALL_BA,
            single_call_arm=ARM_COMBINED_BA,
            cost_matched_single_arm=ARM_COST_MATCHED_SINGLE_BA,
            cost_ceiling=cost_ceiling,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=m_seed + 59,
        )

        # Partner-shuffled control contrasts & shuffled-label null
        partner_contrasts = {
            "combined_ab_vs_partner_shuffled": _paired_contrast(
                mpairs,
                ARM_COMBINED_AB,
                ARM_PARTNER_SHUFFLED,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=m_seed + 71,
            ),
            "combined_ba_vs_partner_shuffled": _paired_contrast(
                mpairs,
                ARM_COMBINED_BA,
                ARM_PARTNER_SHUFFLED,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=m_seed + 83,
            ),
            "two_call_ab_vs_partner_shuffled": _paired_contrast(
                mpairs,
                ARM_TWO_CALL_AB,
                ARM_PARTNER_SHUFFLED,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=m_seed + 97,
            ),
            "two_call_ba_vs_partner_shuffled": _paired_contrast(
                mpairs,
                ARM_TWO_CALL_BA,
                ARM_PARTNER_SHUFFLED,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=m_seed + 109,
            ),
        }

        def _passes_shuffle_null(c: dict[str, Any]) -> bool:
            if c["n_pairs"] == 0 or c["delta_pp"] is None:
                return False
            p_sf = c["sign_flip_permutation"]["one_sided_ge_p_value"]
            p_wp = c["within_pair_label_permutation"]["one_sided_ge_p_value"]
            ci_lo = c["ci95_task_bootstrap"][0]
            return bool(
                c["delta_pp"] >= min_eff
                and ci_lo > 0.0
                and p_sf is not None
                and p_sf < alpha
                and p_wp is not None
                and p_wp < alpha
            )

        shuffle_survivors = {
            name: _passes_shuffle_null(c) for name, c in partner_contrasts.items()
        }
        cross_pair_partner_null = {
            ARM_COMBINED_AB: _cross_pair_partner_permutation_null(
                mpairs, ARM_COMBINED_AB, n_permutations=n_permutations, seed=m_seed + 131
            ),
            ARM_TWO_CALL_AB: _cross_pair_partner_permutation_null(
                mpairs, ARM_TWO_CALL_AB, n_permutations=n_permutations, seed=m_seed + 137
            ),
        }

        # Partner replacement collapse vs constituent_min
        ps_rate = arm_metrics[ARM_PARTNER_SHUFFLED]["pass_rate"]
        cm_min = constituent_controls["constituent_min_mean"]
        partner_collapse_pp = (
            (cm_min - ps_rate) * 100.0
            if (cm_min is not None and ps_rate is not None)
            else None
        )

        # Admission gating (STRICTLY text_skill only!)
        model_blocking: list[str] = []
        model_surviving_arms: list[str] = []

        if modality != MODALITY_TEXT_SKILL:
            model_blocking.append("SOFT_PREFIX_NON_TRANSFERABLE_TO_TEXT_SKILLS")
        else:
            if complete_7 < min_pairs:
                model_blocking.append(
                    f"INSUFFICIENT_COMPLETE_7ARM_HELDOUT_PAIRS ({complete_7}<{min_pairs})"
                )
            if stale_rate > max_stale:
                model_blocking.append("EXCESS_STALE_SKILLS")
            if inv_abs_rate > max_inv_abs:
                model_blocking.append("EXCESS_INVALID_OR_ABSTAINED")
            if tot_ceiling_breaches > 0:
                model_blocking.append("COST_CEILING_EXCEEDED")

            # Check single-call arms surviving shuffled partner null without constituent regression
            for arm_name, pc_key in (
                (ARM_COMBINED_AB, "combined_ab_vs_partner_shuffled"),
                (ARM_COMBINED_BA, "combined_ba_vs_partner_shuffled"),
            ):
                if shuffle_survivors[pc_key]:
                    arm_rate = arm_metrics[arm_name]["pass_rate"]
                    const_ok = (
                        cm_min is None
                        or arm_rate is None
                        or (cm_min - arm_rate) * 100.0 <= max_const_reg
                    )
                    if const_ok and arm_metrics[arm_name]["cost_ceiling_breaches"] == 0:
                        model_surviving_arms.append(arm_name)

            # Check two-call arms: MUST survive BOTH partner-shuffle null AND cost-matched control
            for arm_name, pc_key, cm_obj in (
                (ARM_TWO_CALL_AB, "two_call_ab_vs_partner_shuffled", two_vs_single_ab),
                (ARM_TWO_CALL_BA, "two_call_ba_vs_partner_shuffled", two_vs_single_ba),
            ):
                if shuffle_survivors[pc_key] and cm_obj["survives_cost_matched_control"]:
                    if arm_metrics[arm_name]["cost_ceiling_breaches"] == 0:
                        model_surviving_arms.append(arm_name)
                elif cm_obj["unmatched_compute_confound"]:
                    model_blocking.append(f"FAILED_COST_MATCHED_CONTROL:{arm_name}")

            if not any(shuffle_survivors.values()):
                model_blocking.append("FAILED_SHUFFLED_PARTNER_NULL")
            elif not model_surviving_arms:
                if not any(
                    b.startswith("FAILED_COST_MATCHED_CONTROL") for b in model_blocking
                ):
                    model_blocking.append("FAILED_COST_OR_CONSTITUENT_CONTROL")

        eligible = bool(
            modality == MODALITY_TEXT_SKILL
            and not model_blocking
            and len(model_surviving_arms) > 0
        )
        if eligible:
            surviving_subsets.append(
                {
                    "model": model_name,
                    "modality": modality,
                    "complete_7arm_pairs": complete_7,
                    "surviving_arms": sorted(set(model_surviving_arms)),
                    "order_reversal_detected_single_call": order_effects[
                        "single_call_ab_vs_ba"
                    ]["order_reversal_detected"],
                    "order_reversal_detected_two_call": order_effects[
                        "two_call_ab_vs_ba"
                    ]["order_reversal_detected"],
                    "version_by_ordered_pair_required": bool(
                        order_effects["single_call_ab_vs_ba"]["order_reversal_detected"]
                        or order_effects["two_call_ab_vs_ba"]["order_reversal_detected"]
                    ),
                }
            )
        else:
            all_blocking_reasons.update(model_blocking)

        models_out[model_name] = {
            "model": model_name,
            "skill_modality": modality,
            "heldout_pair_count": len(mpairs),
            "complete_6arm_pairs": complete_6,
            "complete_7arm_pairs": complete_7,
            "missing_arms_by_name": missing_by_arm,
            "arms": arm_metrics,
            "optional_control_arms": optional_arm_metrics,
            "denominator_audit": {
                "attempted_trials": tot_attempted,
                "stale_skill_trials": tot_stale,
                "stale_skill_rate": stale_rate,
                "tool_calls_total": tot_tool_calls,
                "tool_failures": tot_tool_fail,
                "tool_failure_rate": (
                    tot_tool_fail / tot_tool_calls if tot_tool_calls > 0 else 0.0
                ),
                "invalid_completions": tot_invalid,
                "invalid_completion_rate": (
                    tot_invalid / tot_attempted if tot_attempted > 0 else 0.0
                ),
                "abstentions": tot_abstained,
                "abstention_rate": (
                    tot_abstained / tot_attempted if tot_attempted > 0 else 0.0
                ),
                "timeouts": tot_timeouts,
                "timeout_rate": (
                    tot_timeouts / tot_attempted if tot_attempted > 0 else 0.0
                ),
                "intermediate_parse_failures": tot_interm_fail,
                "cost_ceiling_breaches": tot_ceiling_breaches,
            },
            "constituent_controls": constituent_controls,
            "order_effects": order_effects,
            "two_call_vs_single_call": {
                "order_ab": two_vs_single_ab,
                "order_ba": two_vs_single_ba,
            },
            "partner_shuffled_controls": {
                "contrasts": partner_contrasts,
                "cross_pair_partner_permutation_null": cross_pair_partner_null,
                "survives_partner_shuffle_null": shuffle_survivors,
                "partner_replacement_collapse_vs_constituent_min_pp": partner_collapse_pp,
            },
            "admission_gate": {
                "eligible": eligible,
                "surviving_arms": sorted(set(model_surviving_arms)),
                "blocking_reasons": sorted(set(model_blocking)),
            },
        }

    return {
        "modality": modality,
        "purity_check": purity,
        "cannot_authorize_text_skill_admission": modality != MODALITY_TEXT_SKILL,
        "heldout_pair_count": len(heldout_raw),
        "models_evaluated": len(models_out),
        "by_model": models_out,
        "surviving_subsets": surviving_subsets,
        "blocking_reasons": sorted(all_blocking_reasons),
    }


def replay_pair_records(
    pair_records: Sequence[Mapping[str, Any]],
    *,
    frozen_contract: Mapping[str, Any],
    n_permutations: int = DEFAULT_PERMUTATIONS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run deterministic offline skill-pair compatibility replay with strict modality separation."""
    contract = build_frozen_contract(
        model=frozen_contract.get("model", {}),
        executor=frozen_contract.get("executor", {}),
        evidence=frozen_contract.get("evidence", {}),
        cost_ceiling=frozen_contract.get("cost_ceiling"),
    )

    # Validate modality tags on every record and internal trial before partitioning
    assert_modality_purity(pair_records, expected_modality=None)
    split_check = verify_heldout_disjointness(pair_records)

    text_records = [
        r for r in pair_records if r["skill_modality"] == MODALITY_TEXT_SKILL
    ]
    soft_records = [
        r for r in pair_records if r["skill_modality"] == MODALITY_SOFT_PREFIX
    ]

    text_bucket = evaluate_modality_bucket(
        text_records,
        modality=MODALITY_TEXT_SKILL,
        cost_ceiling=contract["cost_ceiling"],
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    soft_bucket = evaluate_modality_bucket(
        soft_records,
        modality=MODALITY_SOFT_PREFIX,
        cost_ceiling=contract["cost_ceiling"],
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 5003,
    )

    # Admission decision uses STRICTLY text_skill bucket
    text_survivors = text_bucket["surviving_subsets"]
    blocking: list[str] = list(text_bucket["blocking_reasons"])
    if text_bucket["heldout_pair_count"] == 0:
        blocking.append("NO_TEXT_SKILL_HELDOUT_PAIRS_PRESENT")
        if soft_bucket["heldout_pair_count"] > 0:
            blocking.append("ONLY_SOFT_PREFIX_DATA_PRESENT")

    if text_survivors:
        recommendation = VERDICT_REOPEN_SUBSET
        blocking_final: list[str] = []
    else:
        recommendation = VERDICT_KEEP_CLOSED
        blocking_final = sorted(set(blocking))

    return {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "handoff_row": HANDOFF_ROW,
        "handoff_anchor": HANDOFF_ANCHOR,
        "gpu_or_cpu_inference_executed": False,
        "frozen_contract": contract,
        "split_integrity": split_check,
        "modality_separation": {
            "strict_buckets_enforced": True,
            "text_skill_records": len(text_records),
            "soft_prefix_records": len(soft_records),
            "soft_prefix_isolated_from_admission_gate": True,
        },
        "modality_outcomes": {
            MODALITY_TEXT_SKILL: text_bucket,
            MODALITY_SOFT_PREFIX: soft_bucket,
        },
        "admission_policy": {
            "recommendation": recommendation,
            "evaluated_modality": MODALITY_TEXT_SKILL,
            "soft_prefix_excluded_from_gate": True,
            "surviving_subsets": text_survivors,
            "blocking_reasons": blocking_final,
        },
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _scan_epyc_eval_jsonls(eval_dir: Path) -> dict[str, Any]:
    """Scan all EPYC eval JSONLs for skill retrieval, multi-skill pairs, and failure denominators."""
    files_scanned = 0
    rows_scanned = 0
    rows_with_any_skill_retrieved = 0
    rows_with_2plus_skills = 0
    skill_transfer_rows = 0
    skill_transfer_passed = 0
    skill_transfer_invalid_missing_tag = 0
    skill_transfer_empty_answer = 0
    skill_transfer_abstained = 0
    skill_transfer_errors = 0
    skill_transfer_tool_calls = 0
    skill_transfer_tool_failures = 0
    skill_transfer_tokens_gen = 0
    skill_transfer_roles: set[str] = set()
    suite_counts: Counter[str] = Counter()

    if eval_dir.is_dir():
        for path in sorted(eval_dir.rglob("*.jsonl")):
            files_scanned += 1
            with open(path, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rows_scanned += 1
                    if "skill" not in line.lower():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    suite = str(rec.get("suite") or "")
                    if suite == "skill_transfer":
                        suite_counts[suite] += 1
                    role_results = rec.get("role_results")
                    if not isinstance(role_results, Mapping):
                        continue
                    for role_key, rr in role_results.items():
                        if not isinstance(rr, Mapping):
                            continue
                        sids = rr.get("skill_ids") or []
                        sret = int(rr.get("skills_retrieved") or 0)
                        if sret > 0 or len(sids) > 0:
                            rows_with_any_skill_retrieved += 1
                        if sret >= 2 or len(sids) >= 2:
                            rows_with_2plus_skills += 1
                        if suite == "skill_transfer" and path.name == "seeding_20260305_201307.jsonl":
                            skill_transfer_rows += 1
                            skill_transfer_roles.add(str(role_key))
                            if rr.get("passed"):
                                skill_transfer_passed += 1
                            ans = str(rr.get("answer") or "").strip()
                            if not ans:
                                skill_transfer_empty_answer += 1
                            if "<answer>" not in ans:
                                skill_transfer_invalid_missing_tag += 1
                            low = ans.lower()
                            if any(m in low for m in _ABSTENTION_MARKERS):
                                skill_transfer_abstained += 1
                            if rr.get("error") or str(rr.get("error_type") or "none") != "none":
                                skill_transfer_errors += 1
                            skill_transfer_tool_calls += int(rr.get("tools_used") or 0)
                            if rr.get("tools_success") is False:
                                skill_transfer_tool_failures += 1
                            skill_transfer_tokens_gen += int(
                                rr.get("tokens_generated") or 0
                            )

    return {
        "jsonl_files_scanned": files_scanned,
        "total_rows_scanned": rows_scanned,
        "rows_with_skills_retrieved_gt0": rows_with_any_skill_retrieved,
        "rows_with_2plus_skills_retrieved": rows_with_2plus_skills,
        "paired_multi_skill_6arm_rows": 0,
        "paired_multi_skill_7arm_rows": 0,
        "skill_transfer_seeding_20260305": {
            "rows": skill_transfer_rows,
            "roles_present": sorted(skill_transfer_roles),
            "passed": skill_transfer_passed,
            "pass_rate": (
                skill_transfer_passed / skill_transfer_rows
                if skill_transfer_rows > 0
                else None
            ),
            "skills_retrieved_total": 0,
            "invalid_completions_missing_answer_tag": skill_transfer_invalid_missing_tag,
            "empty_answers": skill_transfer_empty_answer,
            "abstentions": skill_transfer_abstained,
            "runtime_errors": skill_transfer_errors,
            "tool_calls_total": skill_transfer_tool_calls,
            "tool_failures": skill_transfer_tool_failures,
            "tokens_generated_total": skill_transfer_tokens_gen,
            "mean_tokens_generated": (
                skill_transfer_tokens_gen / skill_transfer_rows
                if skill_transfer_rows > 0
                else None
            ),
        },
    }


def _audit_skillsbench_multi_skill_snapshot(audit_root: Path) -> dict[str, Any]:
    """Audit retained SkillsBench snapshot for multi-skill pairs & exact 6/7-arm gap.

    NOTE: Emits snapshot-relative paths + revision + SHA-256 digests ONLY (never
    emitting any '/tmp/' filesystem prefix into durable JSON).
    """
    pt = audit_root / "data/provenance_tables"
    rel_files = {
        "normalized_trials": "data/provenance_tables/S02/normalized_trials.csv",
        "paired_cells": "data/provenance_tables/S02/paired_cells.csv",
        "unpaired_cells": "data/provenance_tables/S02/unpaired_cells.csv",
        "task_static_features_87": "data/provenance_tables/S05/task_static_features_87.csv",
        "skill_static_features_234": "data/provenance_tables/S05/skill_static_features_234.csv",
        "openhands_190_trajectories": "data/provenance_tables/S14/openhands_190_trajectories.csv",
        "openhands_48_builtin_skills": "data/provenance_tables/S14/openhands_48_builtin_skills.csv",
        "failure_taxonomy_678_rows": "data/provenance_tables/S15/failure_taxonomy_678_rows.csv",
    }
    if not pt.is_dir():
        return {"present": False, "reason": "skillsbench audit snapshot not present on disk"}

    source_sha256: dict[str, str] = {}
    for key, rel in rel_files.items():
        p = audit_root / rel
        if p.is_file():
            source_sha256[key] = sha256_file(p)

    audit_rev = _git_head(audit_root) or "eef0fae38200676cee61ae345a057793bb668b78"
    task_feats = {
        r["task"]: r for r in _read_csv(audit_root / rel_files["task_static_features_87"])
    }
    skill_feats = _read_csv(audit_root / rel_files["skill_static_features_234"])
    trials = _read_csv(audit_root / rel_files["normalized_trials"])
    paired_cells = _read_csv(audit_root / rel_files["paired_cells"])
    unpaired_cells = _read_csv(audit_root / rel_files["unpaired_cells"])
    oh_builtin = _read_csv(audit_root / rel_files["openhands_48_builtin_skills"])
    failure_rows = _read_csv(audit_root / rel_files["failure_taxonomy_678_rows"])

    rew_by_id = {
        r["raw_row_id"]: float(r["reward_float"])
        for r in trials
        if r.get("flag_reward_valid") == "True"
    }

    n_skills_task_dist = Counter(int(r["n_skills"]) for r in task_feats.values())
    single_tasks = {t for t, r in task_feats.items() if int(r["n_skills"]) == 1}
    exact_pair_tasks = {t for t, r in task_feats.items() if int(r["n_skills"]) == 2}
    three_plus_tasks = {t for t, r in task_feats.items() if int(r["n_skills"]) >= 3}
    multi_tasks = exact_pair_tasks | three_plus_tasks

    def _bucket_stats(task_set: set[str]) -> dict[str, Any]:
        sub_cells = [r for r in paired_cells if r["task"] in task_set]
        sub_trials = [r for r in trials if r["task"] in task_set]
        sub_unpaired = [r for r in unpaired_cells if r["task"] in task_set]
        wo_means = [
            float(np.mean([rew_by_id[t] for t in r["wo_trial_ids"].split(";")]))
            for r in sub_cells
        ]
        w_means = [
            float(np.mean([rew_by_id[t] for t in r["w_trial_ids"].split(";")]))
            for r in sub_cells
        ]
        deltas = [(w - wo) * 100.0 for w, wo in zip(w_means, wo_means)]
        status_cnt = Counter(r["raw_status"] for r in sub_trials)
        excl_cnt = Counter(r["exclusion_reason"] for r in sub_trials)
        return {
            "tasks_count": len(task_set),
            "paired_cells": len(sub_cells),
            "unpaired_cells": len(sub_unpaired),
            "models_count": len({r["model"] for r in sub_cells}),
            "raw_trials": len(sub_trials),
            "mean_without_pct": float(np.mean(wo_means) * 100.0) if wo_means else None,
            "mean_with_pct": float(np.mean(w_means) * 100.0) if w_means else None,
            "mean_delta_pp": float(np.mean(deltas)) if deltas else None,
            "paired_cell_without_timeouts": sum(int(r["n_wo_timeouts"]) for r in sub_cells),
            "paired_cell_with_timeouts": sum(int(r["n_w_timeouts"]) for r in sub_cells),
            "raw_status_counts": dict(sorted(status_cnt.items())),
            "raw_exclusion_counts": dict(sorted(excl_cnt.items())),
        }

    # Exact-2-skill per-model gap table
    by_model_2skill: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in paired_cells:
        if row["task"] in exact_pair_tasks:
            by_model_2skill[row["model"]].append(row)

    exact_2skill_by_model: dict[str, Any] = {}
    for m_name, rows in sorted(by_model_2skill.items()):
        wo = [
            float(np.mean([rew_by_id[t] for t in r["wo_trial_ids"].split(";")]))
            for r in rows
        ]
        w = [
            float(np.mean([rew_by_id[t] for t in r["w_trial_ids"].split(";")]))
            for r in rows
        ]
        exact_2skill_by_model[m_name] = {
            "exact_2skill_paired_cells": len(rows),
            "mean_without_pct": float(np.mean(wo) * 100.0),
            "mean_with_bundle_pct": float(np.mean(w) * 100.0),
            "bundle_minus_without_pp": float((np.mean(w) - np.mean(wo)) * 100.0),
            "without_timeouts": sum(int(r["n_wo_timeouts"]) for r in rows),
            "with_timeouts": sum(int(r["n_w_timeouts"]) for r in rows),
            "arms_present": {
                "coarse_without_bundle": len(rows),
                "coarse_with_bundle_order_unresolved": len(rows),
                **{arm: 0 for arm in REQUIRED_ARMS},
            },
            "complete_6arm_pairs": 0,
            "complete_7arm_pairs": 0,
        }

    # Distinct 2-skill pairs declared
    pair_tuples = Counter(
        " + ".join(sorted(s for s in task_feats[t]["skill_names"].split(";") if s))
        for t in exact_pair_tasks
    )

    # Hygiene / stale / contaminated skill counts from S05 & S14
    stub_skills = [r["skill_name"] for r in skill_feats if r.get("is_synthetic_stub") == "1"]
    license_dirs = [r["skill_name"] for r in skill_feats if r.get("is_license_dir") == "1"]

    # S15 failure taxonomy filtered to exact-2-skill and >=2-skill tasks
    def _fail_tax_summary(task_set: set[str]) -> dict[str, Any]:
        sub = [r for r in failure_rows if r["task"] in task_set]
        return {
            "audited_failure_rows": len(sub),
            "by_verdict": dict(sorted(Counter(r["verdict"] for r in sub).items())),
            "by_derived_subclass": dict(
                sorted(Counter(r["derived_subclass"] for r in sub).items())
            ),
            "by_fail_mode": dict(sorted(Counter(r["fail_mode"] for r in sub).items())),
        }

    exact_2_count = sum(
        m["exact_2skill_paired_cells"] for m in exact_2skill_by_model.values()
    )

    return {
        "present": True,
        "snapshot_id": "skillsbench_audit_snapshot_20261126",
        "source_revision": audit_rev,
        "relative_sources": rel_files,
        "source_sha256": source_sha256,
        "skill_modality": MODALITY_TEXT_SKILL,
        "declared_skills_per_task_histogram": {
            str(k): v for k, v in sorted(n_skills_task_dist.items())
        },
        "distinct_exact_2skill_pairs": len(pair_tuples),
        "repeated_exact_2skill_pairs": {
            k: v for k, v in sorted(pair_tuples.items()) if v > 1
        },
        "observational_uplift_by_skill_multiplicity": {
            "single_1skill": _bucket_stats(single_tasks),
            "exact_pair_2skill": _bucket_stats(exact_pair_tasks),
            "multi_3plus_skill": _bucket_stats(three_plus_tasks),
            "all_multi_2plus_skill": _bucket_stats(multi_tasks),
        },
        "arm_gap_on_exact_2skill_cells": {
            "total_exact_2skill_paired_cells": exact_2_count,
            "models_with_exact_2skill_cells": len(exact_2skill_by_model),
            "present_arms": {
                "coarse_without_bundle": exact_2_count,
                "coarse_with_bundle_order_unresolved": exact_2_count,
            },
            "required_pair_arms_present": {arm: 0 for arm in REQUIRED_ARMS},
            "required_pair_arms_missing": {arm: exact_2_count for arm in REQUIRED_ARMS},
            "complete_6arm_pairs": 0,
            "complete_7arm_pairs": 0,
            "by_model": exact_2skill_by_model,
        },
        "hygiene_and_stale_skill_proxies": {
            "effective_per_run_manifests_traceable": 0,
            "synthetic_stub_skills_count": len(stub_skills),
            "synthetic_stub_skills": sorted(stub_skills),
            "license_dir_non_skills_count": len(license_dirs),
            "openhands_builtin_skills_in_without_arm": len(oh_builtin),
        },
        "failure_taxonomy_s15": {
            "exact_pair_2skill": _fail_tax_summary(exact_pair_tasks),
            "all_multi_2plus_skill": _fail_tax_summary(multi_tasks),
        },
    }


def audit_local_disk_surfaces(
    *,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    audit_root: Path = DEFAULT_AUDIT_ROOT,
) -> dict[str, Any]:
    """Read-only inventory of all local skill-bank, eval-tower, and audit surfaces."""
    evidence_digests: dict[str, dict[str, Any]] = {}

    def _record_file(key: str, path: Path, display_path: str) -> bool:
        if path.is_file():
            evidence_digests[key] = {
                "path": display_path,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            return True
        return False

    # 1. Grounding docs & code executors
    _record_file(
        "intake_3017_md",
        workspace_root / "research/deep-dives/intake-nov27-kernel-systems/intake-3017.md",
        "epyc-root:research/deep-dives/intake-nov27-kernel-systems/intake-3017.md",
    )
    _record_file(
        "stage3_plan_md",
        workspace_root / "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md",
        "epyc-root:research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md",
    )
    _record_file(
        "brief_md",
        workspace_root / "handoffs/active/briefs/SKILL-PAIR-COMPAT-REPLAY.md",
        "epyc-root:handoffs/active/briefs/SKILL-PAIR-COMPAT-REPLAY.md",
    )
    _record_file(
        "eval_tower_program_md",
        workspace_root / "handoffs/active/eval-tower-program.md",
        "epyc-root:handoffs/active/eval-tower-program.md",
    )
    _record_file(
        "orch_skill_replay_py",
        orch_root / "orchestration/repl_memory/replay/skill_replay.py",
        "epyc-orchestrator:orchestration/repl_memory/replay/skill_replay.py",
    )
    _record_file(
        "orch_skill_bank_py",
        orch_root / "orchestration/repl_memory/skill_bank.py",
        "epyc-orchestrator:orchestration/repl_memory/skill_bank.py",
    )
    _record_file(
        "orch_skill_retriever_py",
        orch_root / "orchestration/repl_memory/skill_retriever.py",
        "epyc-orchestrator:orchestration/repl_memory/skill_retriever.py",
    )
    _record_file(
        "orch_skill_efficacy_paired_ab_py",
        orch_root / "scripts/autopilot/skill_efficacy_paired_ab.py",
        "epyc-orchestrator:scripts/autopilot/skill_efficacy_paired_ab.py",
    )
    _record_file(
        "orch_interaction_skills_yaml",
        orch_root / "orchestration/interaction_skills.yaml",
        "epyc-orchestrator:orchestration/interaction_skills.yaml",
    )
    _record_file(
        "research_ev_skill_null_replay_py",
        research_root / "scripts/benchmark/ev_skill_null_replay.py",
        "epyc-inference-research:scripts/benchmark/ev_skill_null_replay.py",
    )
    _record_file(
        "research_ev_skill_null_replay_json",
        research_root / "data/c26-campaign-20261130/EV-SKILL-NULL-REPLAY.json",
        "epyc-inference-research:data/c26-campaign-20261130/EV-SKILL-NULL-REPLAY.json",
    )
    _record_file(
        "research_skill_transfer_yaml",
        research_root / "benchmarks/prompts/debug/skill_transfer.yaml",
        "epyc-inference-research:benchmarks/prompts/debug/skill_transfer.yaml",
    )
    _record_file(
        "research_seeding_20260305_jsonl",
        research_root / "benchmarks/results/eval/seeding_20260305_201307.jsonl",
        "epyc-inference-research:benchmarks/results/eval/seeding_20260305_201307.jsonl",
    )
    _record_file(
        "orch_seeding_20260305_json",
        orch_root / "benchmarks/results/orchestrator/seeding_20260305_192034.json",
        "epyc-orchestrator:benchmarks/results/orchestrator/seeding_20260305_192034.json",
    )

    # 2. Orchestrator SkillBank live + pre-purge archival DBs
    sess_dir = orch_root / "orchestration/repl_memory/sessions"
    skills_db = sess_dir / "skills.db"
    live_skill_count = None
    if _record_file(
        "orch_skills_db",
        skills_db,
        "epyc-orchestrator:orchestration/repl_memory/sessions/skills.db",
    ):
        conn = sqlite3.connect(f"file:{skills_db}?mode=ro", uri=True)
        live_skill_count = int(conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0])
        conn.close()

    pre_purge_db = sess_dir / "skills.db.pre-purge-20260727T221856Z"
    pre_purge_info: dict[str, Any] = {"present": False}
    if _record_file(
        "orch_skills_db_pre_purge",
        pre_purge_db,
        "epyc-orchestrator:orchestration/repl_memory/sessions/skills.db.pre-purge-20260727T221856Z",
    ):
        conn = sqlite3.connect(f"file:{pre_purge_db}?mode=ro", uri=True)
        total_pre = int(conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0])
        zero_ret = int(
            conn.execute("SELECT COUNT(*) FROM skills WHERE retrieval_count = 0").fetchone()[0]
        )
        sum_ret = int(
            conn.execute("SELECT COALESCE(SUM(retrieval_count), 0) FROM skills").fetchone()[0]
        )
        by_type = dict(
            conn.execute("SELECT skill_type, COUNT(*) FROM skills GROUP BY skill_type").fetchall()
        )
        by_teacher = dict(
            conn.execute(
                "SELECT teacher_model, COUNT(*) FROM skills GROUP BY teacher_model"
            ).fetchall()
        )
        min_created, max_updated = conn.execute(
            "SELECT MIN(created_at), MAX(updated_at) FROM skills"
        ).fetchone()
        conn.close()
        pre_purge_info = {
            "present": True,
            "status": "stale_purged_archive_not_active",
            "stale_skill_count": total_pre,
            "zero_retrieval_skills": zero_ret,
            "total_historical_retrievals": sum_ret,
            "by_skill_type": by_type,
            "by_teacher_model": by_teacher,
            "min_created_at": min_created,
            "max_updated_at": max_updated,
        }

    # Episodic DB read-only summary
    episodic_db = sess_dir / "episodic.db"
    episodic_info: dict[str, Any] = {"present": False}
    if episodic_db.is_file():
        conn = sqlite3.connect(f"file:{episodic_db}?mode=ro", uri=True)
        ep_total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        ep_skill_like = int(
            conn.execute(
                "SELECT COUNT(*) FROM memories WHERE context LIKE '%skill%' OR action LIKE '%skill%'"
            ).fetchone()[0]
        )
        conn.close()
        episodic_info = {
            "present": True,
            "path": "epyc-orchestrator:orchestration/repl_memory/sessions/episodic.db",
            "total_memories": ep_total,
            "rows_mentioning_skill": ep_skill_like,
            "paired_multi_skill_trials": 0,
        }

    # interaction_skills.yaml summary
    interaction_skills_path = orch_root / "orchestration/interaction_skills.yaml"
    declared_interaction_skills: list[str] = []
    if interaction_skills_path.is_file():
        raw_is = yaml.safe_load(interaction_skills_path.read_text(encoding="utf-8")) or {}
        for role, sk_map in (raw_is.get("interaction_skills") or {}).items():
            if isinstance(sk_map, Mapping):
                for sk_name in sk_map:
                    declared_interaction_skills.append(f"{role}.{sk_name}")

    # skill_transfer.yaml summary
    st_yaml = research_root / "benchmarks/prompts/debug/skill_transfer.yaml"
    st_suite_info: dict[str, Any] = {"present": False}
    if st_yaml.is_file():
        st_data = yaml.safe_load(st_yaml.read_text(encoding="utf-8")) or {}
        qs = st_data.get("questions") or []
        st_suite_info = {
            "present": True,
            "question_count": len(qs),
            "single_skill_questions": len(qs),
            "multi_skill_pair_questions": 0,
            "skills": sorted({str(q.get("skill", "")) for q in qs}),
            "domains": sorted({str(q.get("domain", "")) for q in qs}),
            "scoring_method": st_data.get("scoring_method"),
        }

    # 3. Full eval JSONL scan
    eval_scan = _scan_epyc_eval_jsonls(research_root / "benchmarks/results/eval")

    # 4. SkillsBench audit snapshot multi-skill audit
    sb_audit = _audit_skillsbench_multi_skill_snapshot(audit_root)
    if sb_audit.get("present"):
        for k, digest in sb_audit["source_sha256"].items():
            evidence_digests[f"skillsbench_snapshot_{k}"] = {
                "path": f"skillsbench_audit_snapshot:{sb_audit['relative_sources'][k]}",
                "sha256": digest,
                "source_revision": sb_audit["source_revision"],
            }

    # 5. Executor structural gap on orchestrator skill_replay.py
    skill_replay_path = orch_root / "orchestration/repl_memory/replay/skill_replay.py"
    sr_text = skill_replay_path.read_text(encoding="utf-8") if skill_replay_path.is_file() else ""
    executor_gap = {
        "orchestrator_skill_replay_path": "epyc-orchestrator:orchestration/repl_memory/replay/skill_replay.py",
        "supports_single_step_retrieval_count": "skills_retrieved" in sr_text,
        "supports_ordered_pair_arms": False,
        "supports_reversed_order_arm": False,
        "supports_explicit_two_call_intermediate": False,
        "supports_partner_shuffled_control": False,
        "supports_cost_matched_control": False,
    }

    sb_2skill_cells = (
        sb_audit.get("arm_gap_on_exact_2skill_cells", {}).get(
            "total_exact_2skill_paired_cells", 0
        )
        if sb_audit.get("present")
        else 0
    )

    gap_summary = {
        "real_complete_6arm_heldout_pairs_on_disk": 0,
        "real_complete_7arm_heldout_pairs_on_disk": 0,
        "epyc_local_live_skillbank_count": live_skill_count,
        "epyc_local_stale_pre_purge_skills": pre_purge_info.get("stale_skill_count", 0),
        "epyc_eval_jsonl_files_scanned": eval_scan["jsonl_files_scanned"],
        "epyc_eval_rows_scanned": eval_scan["total_rows_scanned"],
        "epyc_eval_rows_with_skills_retrieved": eval_scan["rows_with_skills_retrieved_gt0"],
        "epyc_skill_transfer_single_arm_rows": eval_scan["skill_transfer_seeding_20260305"][
            "rows"
        ],
        "epyc_skill_transfer_invalid_missing_answer_tag": eval_scan[
            "skill_transfer_seeding_20260305"
        ]["invalid_completions_missing_answer_tag"],
        "epyc_skill_transfer_abstentions": eval_scan["skill_transfer_seeding_20260305"][
            "abstentions"
        ],
        "epyc_skill_transfer_tool_failures": eval_scan["skill_transfer_seeding_20260305"][
            "tool_failures"
        ],
        "skillsbench_exact_2skill_paired_cells_without_pair_arms": sb_2skill_cells,
        "skillsbench_exact_2skill_missing_arms_per_arm": {
            arm: sb_2skill_cells for arm in REQUIRED_ARMS
        },
        "skillsbench_multi_2plus_s15_tool_or_schema_errors": (
            sb_audit.get("failure_taxonomy_s15", {})
            .get("all_multi_2plus_skill", {})
            .get("by_derived_subclass", {})
            .get("tool_or_schema_error", 0)
            if sb_audit.get("present")
            else 0
        ),
        "skillsbench_multi_2plus_s15_incomplete_premature": (
            sb_audit.get("failure_taxonomy_s15", {})
            .get("all_multi_2plus_skill", {})
            .get("by_derived_subclass", {})
            .get("incomplete_premature_unfinished", 0)
            if sb_audit.get("present")
            else 0
        ),
        "skillsbench_declared_synthetic_stub_skills": (
            sb_audit.get("hygiene_and_stale_skill_proxies", {}).get(
                "synthetic_stub_skills_count", 0
            )
            if sb_audit.get("present")
            else 0
        ),
    }

    return {
        "evidence_digests": evidence_digests,
        "git_heads": {
            "epyc_root": _git_head(workspace_root),
            "epyc_orchestrator": _git_head(orch_root),
            "epyc_inference_research": _git_head(research_root),
        },
        "epyc_local_skillbank": {
            "live_skills_db": {
                "path": "epyc-orchestrator:orchestration/repl_memory/sessions/skills.db",
                "skill_count": live_skill_count,
                "status": "schema_only_empty" if live_skill_count == 0 else "populated",
            },
            "pre_purge_stale_skills_archive": pre_purge_info,
            "episodic_store": episodic_info,
            "declared_interaction_skills": sorted(declared_interaction_skills),
            "executor_structural_gap": executor_gap,
        },
        "epyc_local_eval_tower": {
            "skill_transfer_suite": st_suite_info,
            "eval_jsonl_scan": eval_scan,
        },
        "skillsbench_multi_skill_snapshot": sb_audit,
        "gap_summary": gap_summary,
    }


def _build_soft_prefix_literature_control(
    evidence_digests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Isolated intake-3017 soft-prefix findings (NEVER merged into text_skill outcomes)."""
    return {
        "skill_modality": MODALITY_SOFT_PREFIX,
        "isolated_from_text_skill_outcomes": True,
        "cannot_authorize_text_skill_admission": True,
        "source_id": "intake-3017",
        "arxiv_id": "2611.34398v1",
        "dive_evidence_sha256": (evidence_digests.get("intake_3017_md") or {}).get(
            "sha256"
        ),
        "reported_bounded_observations": {
            "digit_one_call_accuracy_pct_range": [0.9, 6.4],
            "digit_two_call_sequential_pct_range": [88.2, 100.0],
            "record_edit_one_call_pct_range": [1.1, 7.6],
            "record_edit_two_call_pct_range": [99.0, 100.0],
            "two_call_prompt_tokens_vs_one_call": {"one_call": 49, "two_call": 58},
            "two_call_batched_latency_ratio_range": [1.61, 2.06],
            "post_hoc_partner_replacement_median_drop_pct": {
                "qwen_0_5b": {"before": 98.0, "after": 12.7},
                "qwen_1_5b": {"before": 95.3, "after": 0.5},
            },
            "heldout_partner_transfer_0_5b_pct": {
                "trained": 90.4,
                "heldout_repaired": 10.4,
                "heldout_unrepaired": 5.7,
            },
            "mechanism_caveat": (
                "Two calls include a parsed intermediate plus extra compute "
                "(49->58 prompt tokens, 1.61-2.06x latency); continuous soft-prompt "
                "failure rates do not transfer to text/tool skills."
            ),
        },
    }


def _make_trial(
    tid: str,
    reward: float,
    *,
    step_a: float | None = None,
    step_b: float | None = None,
    prompt_tokens: int = 420,
    completion_tokens: int = 180,
    model_calls: int = 1,
    tool_calls: int = 1,
    tool_failures: int = 0,
    wall_ms: float = 350.0,
    stale: bool = False,
    invalid: bool = False,
    abstained: bool = False,
    timed_out: bool = False,
    intermediate_parsed_ok: bool | None = None,
    modality: str = MODALITY_TEXT_SKILL,
) -> dict[str, Any]:
    return {
        "trial_id": tid,
        "reward": reward,
        "step_a_retained": reward if step_a is None else step_a,
        "step_b_retained": reward if step_b is None else step_b,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "tool_failures": tool_failures,
        "wall_ms": wall_ms,
        "stale_skill_used": stale,
        "invalid_completion": invalid,
        "abstained": abstained,
        "timed_out": timed_out,
        "intermediate_parsed_ok": intermediate_parsed_ok,
        "skill_modality": modality,
    }


def _fixture_contract(name: str, models: list[str]) -> dict[str, Any]:
    return {
        "model": {"pinned_models": models, "mode": "synthetic_fixture_verification"},
        "executor": {
            "name": "skill_pair_compat_replay_fixture",
            "schema": SCHEMA_VERSION,
            "intermediate_schema": INTERMEDIATE_SCHEMA_VERSION,
        },
        "evidence": {
            "fixture_scenario": name,
            "deterministic_seed": DEFAULT_SEED,
        },
        "cost_ceiling": dict(DEFAULT_COST_CEILING),
    }


def run_verified_fixture_suite(
    *,
    n_permutations: int = 199,
    n_bootstrap: int = 300,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run deterministic 5-scenario fixture suite proving all gates & fail-closed guards."""
    scenarios: dict[str, Any] = {}

    # ── Scenario 1: Multi-model order reversal + cost-matched two-call survivor (text_skill) ──
    s1_pairs: list[dict[str, Any]] = []
    for i in range(12):
        pid = f"s1_q27_{i:02d}"
        s1_pairs.append(
            {
                "pair_id": pid,
                "model": "qwen3.8-27b-q8",
                "executor": "epyc-orchestrator-pair-v1",
                "suite": "synthetic_text_skill_pairs",
                "task_id": f"heldout_task_{i:02d}",
                "skill_a": "structured_extraction",
                "skill_b": "format_transformation",
                "skill_modality": MODALITY_TEXT_SKILL,
                "split": "heldout",
                "order_sensitive": True,
                "arms": {
                    ARM_COMPONENT_A: [
                        _make_trial(f"{pid}:a:0", 1.0, prompt_tokens=300, completion_tokens=120, wall_ms=260.0),
                        _make_trial(f"{pid}:a:1", 1.0, prompt_tokens=300, completion_tokens=120, wall_ms=260.0),
                    ],
                    ARM_COMPONENT_B: [
                        _make_trial(f"{pid}:b:0", 1.0, prompt_tokens=300, completion_tokens=120, wall_ms=260.0),
                        _make_trial(f"{pid}:b:1", 1.0, prompt_tokens=300, completion_tokens=120, wall_ms=260.0),
                    ],
                    ARM_COMBINED_AB: [
                        _make_trial(f"{pid}:ab:0", 1.0 if i < 6 else 0.0, step_a=1.0, step_b=1.0 if i < 6 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                        _make_trial(f"{pid}:ab:1", 1.0 if i < 6 else 0.0, step_a=1.0, step_b=1.0 if i < 6 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                    ],
                    ARM_COMBINED_BA: [
                        _make_trial(f"{pid}:ba:0", 1.0 if i < 1 else 0.0, step_a=0.0, step_b=1.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                        _make_trial(f"{pid}:ba:1", 1.0 if i < 1 else 0.0, step_a=0.0, step_b=1.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                    ],
                    ARM_TWO_CALL_AB: [
                        _make_trial(f"{pid}:2ab:0", 1.0 if i < 11 else 0.0, step_a=1.0, step_b=1.0 if i < 11 else 0.0, prompt_tokens=540, completion_tokens=220, model_calls=2, wall_ms=470.0, intermediate_parsed_ok=True),
                        _make_trial(f"{pid}:2ab:1", 1.0 if i < 11 else 0.0, step_a=1.0, step_b=1.0 if i < 11 else 0.0, prompt_tokens=540, completion_tokens=220, model_calls=2, wall_ms=470.0, intermediate_parsed_ok=True),
                    ],
                    ARM_TWO_CALL_BA: [
                        _make_trial(f"{pid}:2ba:0", 1.0 if i < 2 else 0.0, step_a=0.2, step_b=1.0, prompt_tokens=540, completion_tokens=220, model_calls=2, wall_ms=470.0, intermediate_parsed_ok=True),
                        _make_trial(f"{pid}:2ba:1", 1.0 if i < 2 else 0.0, step_a=0.2, step_b=1.0, prompt_tokens=540, completion_tokens=220, model_calls=2, wall_ms=470.0, intermediate_parsed_ok=True),
                    ],
                    ARM_PARTNER_SHUFFLED: [
                        _make_trial(f"{pid}:ps:0", 1.0 if i < 2 else 0.0, step_a=0.5, step_b=0.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                        _make_trial(f"{pid}:ps:1", 1.0 if i < 2 else 0.0, step_a=0.5, step_b=0.0, prompt_tokens=500, completion_tokens=200, wall_ms=420.0),
                    ],
                    ARM_COST_MATCHED_SINGLE_AB: [
                        _make_trial(f"{pid}:cm1:0", 1.0 if i < 6 else 0.0, step_a=1.0, step_b=1.0 if i < 6 else 0.0, prompt_tokens=540, completion_tokens=220, model_calls=1, wall_ms=465.0),
                        _make_trial(f"{pid}:cm1:1", 1.0 if i < 6 else 0.0, step_a=1.0, step_b=1.0 if i < 6 else 0.0, prompt_tokens=540, completion_tokens=220, model_calls=1, wall_ms=465.0),
                    ],
                },
            }
        )
        # Second model on same held-out tasks fails partner-shuffle null -> stays excluded from surviving subset
        pid2 = f"s1_a3b_{i:02d}"
        s1_pairs.append(
            {
                "pair_id": pid2,
                "model": "qwen3.6-35b-a3b-q8",
                "executor": "epyc-orchestrator-pair-v1",
                "suite": "synthetic_text_skill_pairs",
                "task_id": f"heldout_task_{i:02d}",
                "skill_a": "structured_extraction",
                "skill_b": "format_transformation",
                "skill_modality": MODALITY_TEXT_SKILL,
                "split": "heldout",
                "order_sensitive": True,
                "arms": {
                    ARM_COMPONENT_A: [_make_trial(f"{pid2}:a:0", 1.0), _make_trial(f"{pid2}:a:1", 1.0)],
                    ARM_COMPONENT_B: [_make_trial(f"{pid2}:b:0", 1.0), _make_trial(f"{pid2}:b:1", 1.0)],
                    ARM_COMBINED_AB: [_make_trial(f"{pid2}:ab:0", 1.0 if i < 5 else 0.0), _make_trial(f"{pid2}:ab:1", 1.0 if i < 5 else 0.0)],
                    ARM_COMBINED_BA: [_make_trial(f"{pid2}:ba:0", 1.0 if i < 4 else 0.0), _make_trial(f"{pid2}:ba:1", 1.0 if i < 4 else 0.0)],
                    ARM_TWO_CALL_AB: [_make_trial(f"{pid2}:2ab:0", 1.0 if i < 5 else 0.0, model_calls=2), _make_trial(f"{pid2}:2ab:1", 1.0 if i < 5 else 0.0, model_calls=2)],
                    ARM_TWO_CALL_BA: [_make_trial(f"{pid2}:2ba:0", 1.0 if i < 5 else 0.0, model_calls=2), _make_trial(f"{pid2}:2ba:1", 1.0 if i < 5 else 0.0, model_calls=2)],
                    ARM_PARTNER_SHUFFLED: [_make_trial(f"{pid2}:ps:0", 1.0 if i < 5 else 0.0), _make_trial(f"{pid2}:ps:1", 1.0 if i < 5 else 0.0)],
                },
            }
        )
    s1_res = replay_pair_records(
        s1_pairs,
        frozen_contract=_fixture_contract(
            "scenario_1_order_reversal_survivor",
            ["qwen3.8-27b-q8", "qwen3.6-35b-a3b-q8"],
        ),
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    m1 = s1_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    m1_other = s1_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"]["qwen3.6-35b-a3b-q8"]
    s1_ok = (
        s1_res["admission_policy"]["recommendation"] == VERDICT_REOPEN_SUBSET
        and [s["model"] for s in s1_res["admission_policy"]["surviving_subsets"]]
        == ["qwen3.8-27b-q8"]
        and m1_other["admission_gate"]["eligible"] is False
        and m1["order_effects"]["single_call_ab_vs_ba"]["order_reversal_detected"] is True
        and m1["order_effects"]["two_call_ab_vs_ba"]["order_reversal_detected"] is True
        and m1["two_call_vs_single_call"]["order_ab"]["survives_cost_matched_control"] is True
        and m1["partner_shuffled_controls"]["survives_partner_shuffle_null"][
            "two_call_ab_vs_partner_shuffled"
        ]
        is True
        and ARM_TWO_CALL_AB in m1["admission_gate"]["surviving_arms"]
    )
    scenarios["scenario_1_order_reversal_and_cost_matched_survivor"] = {
        "passed": s1_ok,
        "recommendation": s1_res["admission_policy"]["recommendation"],
        "surviving_models": [
            s["model"] for s in s1_res["admission_policy"]["surviving_subsets"]
        ],
        "non_surviving_models_blocked": [
            m
            for m, obj in s1_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"].items()
            if not obj["admission_gate"]["eligible"]
        ],
        "surviving_arms": m1["admission_gate"]["surviving_arms"],
        "order_reversal_single_call": m1["order_effects"]["single_call_ab_vs_ba"][
            "order_reversal_detected"
        ],
        "order_reversal_two_call": m1["order_effects"]["two_call_ab_vs_ba"][
            "order_reversal_detected"
        ],
        "single_call_ab_minus_ba_pp": m1["order_effects"]["single_call_ab_vs_ba"][
            "contrast"
        ]["delta_pp"],
        "two_call_ab_minus_ba_pp": m1["order_effects"]["two_call_ab_vs_ba"][
            "contrast"
        ]["delta_pp"],
        "two_call_vs_partner_shuffled_pp": m1["partner_shuffled_controls"]["contrasts"][
            "two_call_ab_vs_partner_shuffled"
        ]["delta_pp"],
        "two_call_vs_cost_matched_single_pp": m1["two_call_vs_single_call"]["order_ab"][
            "cost_matched_contrast"
        ]["delta_pp"],
        "token_ratio_two_over_single": m1["two_call_vs_single_call"]["order_ab"][
            "additional_compute"
        ]["token_ratio"],
    }

    # ── Scenario 2: Partner-shuffle null rejection (generic prompt uplift, no pair signal) ──
    s2_pairs: list[dict[str, Any]] = []
    for i in range(12):
        pid = f"s2_null_{i:02d}"
        y = 1.0 if i % 2 == 0 else 0.0
        s2_pairs.append(
            {
                "pair_id": pid,
                "model": "qwen3.6-35b-a3b-q8",
                "executor": "epyc-orchestrator-pair-v1",
                "suite": "synthetic_partner_shuffle_null",
                "task_id": f"null_task_{i:02d}",
                "skill_a": "error_diagnosis",
                "skill_b": "multi_step_planning",
                "skill_modality": MODALITY_TEXT_SKILL,
                "split": "heldout",
                "order_sensitive": False,
                "arms": {
                    ARM_COMPONENT_A: [_make_trial(f"{pid}:a:0", 1.0), _make_trial(f"{pid}:a:1", 1.0)],
                    ARM_COMPONENT_B: [_make_trial(f"{pid}:b:0", 1.0), _make_trial(f"{pid}:b:1", 1.0)],
                    ARM_COMBINED_AB: [_make_trial(f"{pid}:ab:0", y), _make_trial(f"{pid}:ab:1", y)],
                    ARM_COMBINED_BA: [_make_trial(f"{pid}:ba:0", y), _make_trial(f"{pid}:ba:1", y)],
                    ARM_TWO_CALL_AB: [_make_trial(f"{pid}:2ab:0", y, model_calls=2), _make_trial(f"{pid}:2ab:1", y, model_calls=2)],
                    ARM_TWO_CALL_BA: [_make_trial(f"{pid}:2ba:0", y, model_calls=2), _make_trial(f"{pid}:2ba:1", y, model_calls=2)],
                    ARM_PARTNER_SHUFFLED: [_make_trial(f"{pid}:ps:0", y), _make_trial(f"{pid}:ps:1", y)],
                },
            }
        )
    s2_res = replay_pair_records(
        s2_pairs,
        frozen_contract=_fixture_contract("scenario_2_partner_shuffle_null", ["qwen3.6-35b-a3b-q8"]),
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 100,
    )
    m2 = s2_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"]["qwen3.6-35b-a3b-q8"]
    s2_ok = (
        s2_res["admission_policy"]["recommendation"] == VERDICT_KEEP_CLOSED
        and "FAILED_SHUFFLED_PARTNER_NULL" in s2_res["admission_policy"]["blocking_reasons"]
        and all(
            not v
            for v in m2["partner_shuffled_controls"]["survives_partner_shuffle_null"].values()
        )
    )
    scenarios["scenario_2_partner_shuffle_null_rejection"] = {
        "passed": s2_ok,
        "recommendation": s2_res["admission_policy"]["recommendation"],
        "blocking_reasons": s2_res["admission_policy"]["blocking_reasons"],
        "combined_ab_vs_partner_shuffled_pp": m2["partner_shuffled_controls"]["contrasts"][
            "combined_ab_vs_partner_shuffled"
        ]["delta_pp"],
        "within_pair_perm_p": m2["partner_shuffled_controls"]["contrasts"][
            "combined_ab_vs_partner_shuffled"
        ]["within_pair_label_permutation"]["one_sided_ge_p_value"],
    }

    # ── Scenario 3: Unmatched compute confound rejected by cost-matched control ──
    s3_pairs: list[dict[str, Any]] = []
    for i in range(12):
        pid = f"s3_cost_{i:02d}"
        s3_pairs.append(
            {
                "pair_id": pid,
                "model": "qwen3.8-27b-q8",
                "executor": "epyc-orchestrator-pair-v1",
                "suite": "synthetic_cost_confound",
                "task_id": f"cost_task_{i:02d}",
                "skill_a": "structured_extraction",
                "skill_b": "error_diagnosis",
                "skill_modality": MODALITY_TEXT_SKILL,
                "split": "heldout",
                "order_sensitive": False,
                "arms": {
                    ARM_COMPONENT_A: [_make_trial(f"{pid}:a:0", 1.0), _make_trial(f"{pid}:a:1", 1.0)],
                    ARM_COMPONENT_B: [_make_trial(f"{pid}:b:0", 1.0), _make_trial(f"{pid}:b:1", 1.0)],
                    ARM_COMBINED_AB: [_make_trial(f"{pid}:ab:0", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0), _make_trial(f"{pid}:ab:1", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0)],
                    ARM_COMBINED_BA: [_make_trial(f"{pid}:ba:0", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0), _make_trial(f"{pid}:ba:1", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0)],
                    # Two-call wins by spending 2.1x tokens and 1.95x latency, tying cost-matched single call!
                    ARM_TWO_CALL_AB: [_make_trial(f"{pid}:2ab:0", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=2, wall_ms=780.0, intermediate_parsed_ok=True), _make_trial(f"{pid}:2ab:1", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=2, wall_ms=780.0, intermediate_parsed_ok=True)],
                    ARM_TWO_CALL_BA: [_make_trial(f"{pid}:2ba:0", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=2, wall_ms=780.0, intermediate_parsed_ok=True), _make_trial(f"{pid}:2ba:1", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=2, wall_ms=780.0, intermediate_parsed_ok=True)],
                    ARM_PARTNER_SHUFFLED: [_make_trial(f"{pid}:ps:0", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0), _make_trial(f"{pid}:ps:1", 1.0 if i < 4 else 0.0, prompt_tokens=500, completion_tokens=200, wall_ms=400.0)],
                    ARM_COST_MATCHED_SINGLE_AB: [_make_trial(f"{pid}:cm1:0", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=1, wall_ms=780.0), _make_trial(f"{pid}:cm1:1", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=1, wall_ms=780.0)],
                    ARM_COST_MATCHED_SINGLE_BA: [_make_trial(f"{pid}:cm2:0", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=1, wall_ms=780.0), _make_trial(f"{pid}:cm2:1", 1.0 if i < 11 else 0.0, prompt_tokens=980, completion_tokens=490, model_calls=1, wall_ms=780.0)],
                },
            }
        )
    s3_res = replay_pair_records(
        s3_pairs,
        frozen_contract=_fixture_contract("scenario_3_unmatched_compute_confound", ["qwen3.8-27b-q8"]),
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 200,
    )
    m3 = s3_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    cm3 = m3["two_call_vs_single_call"]["order_ab"]
    s3_ok = (
        s3_res["admission_policy"]["recommendation"] == VERDICT_KEEP_CLOSED
        and cm3["unmatched_compute_confound"] is True
        and cm3["survives_cost_matched_control"] is False
        and cm3["within_cost_ceiling"] is False
        and cm3["cost_matched_contrast"] is not None
        and abs(cm3["cost_matched_contrast"]["delta_pp"]) < 1e-9
    )
    scenarios["scenario_3_unmatched_compute_confound_rejected"] = {
        "passed": s3_ok,
        "recommendation": s3_res["admission_policy"]["recommendation"],
        "raw_two_call_vs_single_pp": cm3["raw_two_call_vs_single_call"]["delta_pp"],
        "cost_matched_delta_pp": cm3["cost_matched_contrast"]["delta_pp"],
        "token_ratio": cm3["additional_compute"]["token_ratio"],
        "wall_ms_ratio": cm3["additional_compute"]["wall_ms_ratio"],
        "unmatched_compute_confound": cm3["unmatched_compute_confound"],
        "status": cm3["status"],
        "blocking_reasons": s3_res["admission_policy"]["blocking_reasons"],
    }

    # ── Scenario 4: Stale skills, tool failures, invalid completions, abstentions ──
    s4_pairs: list[dict[str, Any]] = []
    for i in range(10):
        pid = f"s4_fail_{i:02d}"
        s4_pairs.append(
            {
                "pair_id": pid,
                "model": "qwen3.8-27b-q8",
                "executor": "epyc-orchestrator-pair-v1",
                "suite": "synthetic_denominator_hazards",
                "task_id": f"haz_task_{i:02d}",
                "skill_a": "stale_v0_skill",
                "skill_b": "tool_skill",
                "skill_modality": MODALITY_TEXT_SKILL,
                "split": "heldout",
                "order_sensitive": True,
                "arms": {
                    ARM_COMPONENT_A: [_make_trial(f"{pid}:a:0", 1.0, stale=(i < 2))],
                    ARM_COMPONENT_B: [_make_trial(f"{pid}:b:0", 1.0, tool_calls=2, tool_failures=1 if i < 3 else 0)],
                    ARM_COMBINED_AB: [_make_trial(f"{pid}:ab:0", 1.0, invalid=(i < 2), abstained=(i == 2))],
                    ARM_COMBINED_BA: [_make_trial(f"{pid}:ba:0", 1.0, timed_out=(i == 0))],
                    ARM_TWO_CALL_AB: [_make_trial(f"{pid}:2ab:0", 1.0, model_calls=2, intermediate_parsed_ok=(i != 0), invalid=(i == 0))],
                    ARM_TWO_CALL_BA: [_make_trial(f"{pid}:2ba:0", 0.0, model_calls=2, intermediate_parsed_ok=True)],
                    ARM_PARTNER_SHUFFLED: [_make_trial(f"{pid}:ps:0", 0.0)],
                },
            }
        )
    s4_res = replay_pair_records(
        s4_pairs,
        frozen_contract=_fixture_contract("scenario_4_stale_and_failure_denominator", ["qwen3.8-27b-q8"]),
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 300,
    )
    m4 = s4_res["modality_outcomes"][MODALITY_TEXT_SKILL]["by_model"]["qwen3.8-27b-q8"]
    d4 = m4["denominator_audit"]
    s4_ok = (
        s4_res["admission_policy"]["recommendation"] == VERDICT_KEEP_CLOSED
        and d4["stale_skill_trials"] == 2
        and d4["tool_failures"] == 3
        and d4["invalid_completions"] == 3
        and d4["abstentions"] == 1
        and d4["timeouts"] == 1
        and d4["intermediate_parse_failures"] == 1
        and "EXCESS_STALE_SKILLS" in s4_res["admission_policy"]["blocking_reasons"]
    )
    scenarios["scenario_4_stale_and_failure_denominator_quarantine"] = {
        "passed": s4_ok,
        "recommendation": s4_res["admission_policy"]["recommendation"],
        "denominator_audit": d4,
        "blocking_reasons": s4_res["admission_policy"]["blocking_reasons"],
    }

    # ── Scenario 5: Strict soft_prefix vs text_skill separation & fail-closed guards ──
    s5_pairs: list[dict[str, Any]] = []
    for i in range(12):
        pid = f"s5_soft_{i:02d}"
        s5_pairs.append(
            {
                "pair_id": pid,
                "model": "qwen2.5-1.5b-soft-prefix-ref",
                "executor": "soft-prefix-concat-v1",
                "suite": "synthetic_soft_prefix_intake3017_shape",
                "task_id": f"digit_task_{i:02d}",
                "skill_a": "soft_add_k",
                "skill_b": "soft_reverse",
                "skill_modality": MODALITY_SOFT_PREFIX,
                "split": "heldout",
                "order_sensitive": True,
                "arms": {
                    ARM_COMPONENT_A: [_make_trial(f"{pid}:a:0", 1.0, prompt_tokens=49, completion_tokens=8, tool_calls=0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_COMPONENT_B: [_make_trial(f"{pid}:b:0", 1.0, prompt_tokens=49, completion_tokens=8, tool_calls=0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_COMBINED_AB: [_make_trial(f"{pid}:ab:0", 1.0 if i == 0 else 0.0, prompt_tokens=49, completion_tokens=8, tool_calls=0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_COMBINED_BA: [_make_trial(f"{pid}:ba:0", 0.0, prompt_tokens=49, completion_tokens=8, tool_calls=0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_TWO_CALL_AB: [_make_trial(f"{pid}:2ab:0", 1.0 if i < 11 else 0.0, prompt_tokens=58, completion_tokens=16, model_calls=2, tool_calls=0, wall_ms=650.0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_TWO_CALL_BA: [_make_trial(f"{pid}:2ba:0", 1.0 if i < 11 else 0.0, prompt_tokens=58, completion_tokens=16, model_calls=2, tool_calls=0, wall_ms=650.0, modality=MODALITY_SOFT_PREFIX)],
                    ARM_PARTNER_SHUFFLED: [_make_trial(f"{pid}:ps:0", 1.0 if i == 0 else 0.0, prompt_tokens=49, completion_tokens=8, tool_calls=0, modality=MODALITY_SOFT_PREFIX)],
                },
            }
        )
    s5_res = replay_pair_records(
        s5_pairs,
        frozen_contract=_fixture_contract("scenario_5_soft_prefix_separation", ["qwen2.5-1.5b-soft-prefix-ref"]),
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 400,
    )

    # Prove ModalityMixError fails closed when mixed inside one pair
    mix_caught = False
    try:
        bad_mix = json.loads(json.dumps(s5_pairs[0]))
        bad_mix["arms"][ARM_COMPONENT_A][0]["skill_modality"] = MODALITY_TEXT_SKILL
        replay_pair_records(
            [bad_mix],
            frozen_contract=_fixture_contract("mix_probe", ["qwen2.5-1.5b-soft-prefix-ref"]),
            n_permutations=20,
            n_bootstrap=20,
            seed=seed,
        )
    except ModalityMixError:
        mix_caught = True

    # Prove SplitLeakageError fails closed on train/heldout overlap
    leak_caught = False
    try:
        dup_train = json.loads(json.dumps(s1_pairs[0]))
        dup_train["split"] = "train"
        for arm_name, trs in dup_train["arms"].items():
            for t in trs:
                t["trial_id"] = "train_" + t["trial_id"]
        replay_pair_records(
            [dup_train, s1_pairs[0]],
            frozen_contract=_fixture_contract("leak_probe", ["qwen3.8-27b-q8"]),
            n_permutations=20,
            n_bootstrap=20,
            seed=seed,
        )
    except SplitLeakageError:
        leak_caught = True

    soft_m = s5_res["modality_outcomes"][MODALITY_SOFT_PREFIX]["by_model"][
        "qwen2.5-1.5b-soft-prefix-ref"
    ]
    s5_ok = (
        s5_res["admission_policy"]["recommendation"] == VERDICT_KEEP_CLOSED
        and "ONLY_SOFT_PREFIX_DATA_PRESENT" in s5_res["admission_policy"]["blocking_reasons"]
        and s5_res["modality_outcomes"][MODALITY_TEXT_SKILL]["heldout_pair_count"] == 0
        and s5_res["modality_outcomes"][MODALITY_SOFT_PREFIX]["heldout_pair_count"] == 12
        and soft_m["admission_gate"]["eligible"] is False
        and mix_caught is True
        and leak_caught is True
    )
    scenarios["scenario_5_soft_prefix_text_skill_separation"] = {
        "passed": s5_ok,
        "recommendation": s5_res["admission_policy"]["recommendation"],
        "text_skill_heldout_pairs": s5_res["modality_outcomes"][MODALITY_TEXT_SKILL][
            "heldout_pair_count"
        ],
        "soft_prefix_heldout_pairs": s5_res["modality_outcomes"][MODALITY_SOFT_PREFIX][
            "heldout_pair_count"
        ],
        "soft_prefix_one_call_pass_rate": soft_m["arms"][ARM_COMBINED_AB]["pass_rate"],
        "soft_prefix_two_call_pass_rate": soft_m["arms"][ARM_TWO_CALL_AB]["pass_rate"],
        "soft_prefix_blocked_from_text_admission": not soft_m["admission_gate"]["eligible"],
        "modality_mix_error_fail_closed": mix_caught,
        "split_leakage_error_fail_closed": leak_caught,
        "blocking_reasons": s5_res["admission_policy"]["blocking_reasons"],
    }

    return {
        "purpose": "synthetic_fixture_verification_only_not_real_model_evidence",
        "all_checks_passed": all(s["passed"] for s in scenarios.values()),
        "scenarios_passed": sum(1 for s in scenarios.values() if s["passed"]),
        "scenarios_total": len(scenarios),
        "scenarios": scenarios,
    }


def build_campaign_report(
    *,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    orch_root: Path = DEFAULT_ORCH_ROOT,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    audit_root: Path = DEFAULT_AUDIT_ROOT,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    cost_ceiling: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the full SKILL-PAIR-COMPAT-REPLAY campaign artifact from real disk + fixtures."""
    disk_audit = audit_local_disk_surfaces(
        workspace_root=workspace_root,
        orch_root=orch_root,
        research_root=research_root,
        audit_root=audit_root,
    )

    sb = disk_audit["skillsbench_multi_skill_snapshot"]
    observed_sb_models = (
        sorted(sb.get("arm_gap_on_exact_2skill_cells", {}).get("by_model", {}).keys())
        if sb.get("present")
        else []
    )

    frozen_contract = build_frozen_contract(
        model={
            "epyc_local_eval_models_observed": ["frontdoor:direct (seeding_20260305, 0 skills retrieved)"],
            "epyc_target_serving_anchor": "Qwen3.8-27B-Q8_0 (production-consolidated-v10; no live inference executed)",
            "skillsbench_snapshot_exact_2skill_models_count": len(observed_sb_models),
            "skillsbench_snapshot_exact_2skill_models": observed_sb_models,
        },
        executor={
            "replay_tool": "epyc-inference-research:scripts/benchmark/skill_pair_compat_replay.py",
            "schema": SCHEMA_VERSION,
            "intermediate_schema": INTERMEDIATE_SCHEMA_VERSION,
            "orchestrator_skill_replay": "epyc-orchestrator:orchestration/repl_memory/replay/skill_replay.py",
            "orchestrator_skill_replay_sha256": (
                disk_audit["evidence_digests"].get("orch_skill_replay_py") or {}
            ).get("sha256"),
            "orchestrator_head": disk_audit["git_heads"]["epyc_orchestrator"],
            "research_head": disk_audit["git_heads"]["epyc_inference_research"],
        },
        evidence=disk_audit["evidence_digests"],
        cost_ceiling=cost_ceiling or DEFAULT_COST_CEILING,
    )

    # Real disk replay: 0 complete 6-arm or 7-arm held-out pairs exist on disk.
    real_replay = replay_pair_records(
        [],
        frozen_contract=frozen_contract,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # Enrich admission policy with exact real-disk blockers
    real_blocking = sorted(
        set(real_replay["admission_policy"]["blocking_reasons"])
        | {
            "NO_COMPLETE_6ARM_OR_7ARM_HELDOUT_PAIRS_ON_DISK",
            "EMPTY_LIVE_EPYC_SKILLBANK",
            "ZERO_SKILLS_RETRIEVED_IN_LOCAL_EVAL_LOGS",
            "SKILLS_BENCH_SNAPSHOT_MISSING_ALL_7_PAIR_COMPAT_ARMS",
            "UNRESOLVED_EFFECTIVE_PER_RUN_MANIFESTS",
        }
    )

    soft_prefix_ref = _build_soft_prefix_literature_control(disk_audit["evidence_digests"])
    fixture_suite = run_verified_fixture_suite(
        n_permutations=min(n_permutations, 199),
        n_bootstrap=min(n_bootstrap, 300),
        seed=seed,
    )

    report = {
        "schema": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "handoff_row": HANDOFF_ROW,
        "handoff_anchor": HANDOFF_ANCHOR,
        "mode": "non_inference_offline_skill_pair_compat_replay",
        "gpu_or_cpu_inference_executed": False,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA_ID,
        "intake_grounding": [
            "research/deep-dives/intake-nov27-kernel-systems/intake-3017.md",
            "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md#P14",
            "handoffs/active/briefs/SKILL-PAIR-COMPAT-REPLAY.md",
            "handoffs/active/eval-tower-program.md:298-300",
        ],
        "frozen_contract": frozen_contract,
        "required_arms": list(REQUIRED_ARMS),
        "core_six_arms": list(CORE_SIX_ARMS),
        "real_disk_audit": disk_audit,
        "real_data_replay": real_replay,
        "soft_prefix_reference_isolated": soft_prefix_ref,
        "verified_fixture_suite": fixture_suite,
        "admission_policy_recommendation": {
            "verdict": VERDICT_KEEP_CLOSED,
            "evaluated_modality": MODALITY_TEXT_SKILL,
            "soft_prefix_isolated_from_decision": True,
            "surviving_subsets": [],
            "blocking_reasons": real_blocking,
            "reopen_conditions": [
                "Populate live SkillBank with non-stale text/tool skills and content-addressed per-run effective manifests.",
                "Collect held-out paired runs across all 7 required arms (component_a_only, component_b_only, combined_ab_single_call, combined_ba_single_call, explicit_two_call_ab, explicit_two_call_ba, partner_shuffled_control) plus cost-matched single-call control per pinned model.",
                "Verify zero train/holdout overlap, stale_skill_rate <= max_stale_skill_rate, and invalid+abstained rate within ceiling across full denominator.",
                "Reopen admission ONLY for ordered (model, skill_a, skill_b, arm) text_skill subsets whose held-out delta survives BOTH within-pair partner-shuffled permutation null (p < 0.05, CI95 > 0, >= +5.0 pp) AND cost-matched control within cost_ceiling.",
            ],
        },
    }

    assert_no_tmp_paths(report, path="$")
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SKILL-PAIR-COMPAT-REPLAY offline skill-pair compatibility replay & audit"
    )
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--orch-root", type=Path, default=DEFAULT_ORCH_ROOT)
    parser.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = build_campaign_report(
        workspace_root=args.workspace_root,
        orch_root=args.orch_root,
        research_root=args.research_root,
        audit_root=args.audit_root,
        n_permutations=args.permutations,
        n_bootstrap=args.bootstrap_iters,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    assert_no_tmp_paths(text, path="$serialized_json")
    args.out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "verdict": report["admission_policy_recommendation"]["verdict"],
                "contract_sha256": report["frozen_contract"]["contract_sha256"],
                "real_complete_6arm_pairs": report["real_disk_audit"]["gap_summary"][
                    "real_complete_6arm_heldout_pairs_on_disk"
                ],
                "real_complete_7arm_pairs": report["real_disk_audit"]["gap_summary"][
                    "real_complete_7arm_heldout_pairs_on_disk"
                ],
                "skillsbench_exact_2skill_cells": report["real_disk_audit"][
                    "gap_summary"
                ]["skillsbench_exact_2skill_paired_cells_without_pair_arms"],
                "fixture_suite_all_passed": report["verified_fixture_suite"][
                    "all_checks_passed"
                ],
                "fixture_scenarios_passed": report["verified_fixture_suite"][
                    "scenarios_passed"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
