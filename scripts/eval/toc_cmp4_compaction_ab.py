#!/usr/bin/env python3
"""TOC-CMP-4 Pre-Registered Compaction A/B Statistical Evaluator & Power Verifier.

Pure offline deterministic statistical module implementing the TOC-CMP-4 protocol
(`docs/design/toc-cmp-4-compaction-ab-preregistration.md`):

- Fail-closed validation of paired compaction A/B datasets:
  - >= 30 valid paired compaction points per model,
  - R in [8, 12] paired repeats per (model, point, arm),
  - all 3 required arms (`raw_tail`, `summary`, `fifo`) paired per boundary stratum
    (`early`, `middle`, `late`) and shared repeat index/seed.
- Primary endpoint: `blocked_actions_per_step` (BAPS, lower is better), MDE = 0.10.
- Boundary-stratified cluster bootstrap (B >= 10,000 deterministic replicates) preserving
  within-point arm pairing and repeat clusters, reporting 95% BCa and percentile CIs,
  conservative Bonferroni family-wise intervals, two-sided empirical p-values,
  Holm-Bonferroni adjusted p-values across the 3 pairwise contrasts, and MDE clearance.
- Co-primary reliability & quality metrics: exact unbiased hypergeometric `Pass^3`
  (C(s, 3) / C(R, 3)) alongside `Pass^1` accuracy, biased `p_hat^3` calibration check,
  and explicit non-termination rate.
- Deterministic analytic + Monte-Carlo power verifier (`verify_mde_power`).

Zero live model inference is performed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import nct, norm, t as student_t

SCHEMA_VERSION: str = "toc_cmp4.ab_report.v1"
PROTOCOL_ID: str = "TOC-CMP-4"

REQUIRED_ARMS: tuple[str, ...] = ("raw_tail", "summary", "fifo")
ARM_PAIRS: tuple[tuple[str, str], ...] = (
    ("raw_tail", "summary"),
    ("raw_tail", "fifo"),
    ("summary", "fifo"),
)
REQUIRED_STRATA: tuple[str, ...] = ("early", "middle", "late")

MIN_POINTS_PER_MODEL: int = 30
MIN_REPEATS: int = 8
MAX_REPEATS: int = 12
POST_BOUNDARY_ACTION_WINDOW: int = 5

DEFAULT_MDE: float = 0.10
DEFAULT_ALPHA: float = 0.05
DEFAULT_TARGET_POWER: float = 0.80
DEFAULT_N_BOOT: int = 10_000
DEFAULT_SEED: int = 42


class CompactionABValidationError(ValueError):
    """Raised when experiment inputs violate fail-closed TOC-CMP-4 invariants."""


@dataclass(frozen=True)
class PointArmCluster:
    """Validated repeat cluster for one (model, point, arm)."""

    baps_values: tuple[float, ...]
    correct_flags: tuple[bool, ...]
    non_terminal_flags: tuple[bool, ...]
    repeat_ids: tuple[int, ...]

    @property
    def repeats(self) -> int:
        return len(self.baps_values)

    @property
    def baps_mean(self) -> float:
        return float(sum(self.baps_values) / len(self.baps_values))

    @property
    def successes(self) -> int:
        return sum(1 for flag in self.correct_flags if flag)

    @property
    def non_terminal_count(self) -> int:
        return sum(1 for flag in self.non_terminal_flags if flag)

    @property
    def pass_at_1(self) -> float:
        return self.successes / self.repeats

    @property
    def pass_pow_3(self) -> float:
        return compute_pass_k(self.successes, self.repeats, k=3)

    @property
    def biased_p_hat_cubed(self) -> float:
        return (self.successes / self.repeats) ** 3

    @property
    def non_termination_rate(self) -> float:
        return self.non_terminal_count / self.repeats


@dataclass(frozen=True)
class PairedCompactionPoint:
    """One paired compaction point across all three arms."""

    model_id: str
    point_id: str
    stratum: str
    boundary_turn: int | None
    arms: dict[str, PointArmCluster]


@dataclass(frozen=True)
class ValidatedModelDataset:
    """Validated dataset for a single model."""

    model_id: str
    points: tuple[PairedCompactionPoint, ...]
    voided_points_by_stratum: dict[str, int]
    strata_counts: dict[str, int]


def _is_bool(val: Any) -> bool:
    return type(val) is bool


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def compute_baps(post_boundary_actions: Sequence[Mapping[str, Any]]) -> float | None:
    """Compute BAPS over up to the first 5 post-boundary actions.

    Deliberate log re-reads (`deliberate_reread=True`) occupy a slot in the
    first-five denominator and are excluded from the blocked/error numerator.
    Returns None when zero post-boundary actions exist (never scores 0.0).
    """
    window = list(post_boundary_actions)[:POST_BOUNDARY_ACTION_WINDOW]
    if not window:
        return None

    blocked_count = 0
    for idx, action in enumerate(window):
        if not isinstance(action, Mapping):
            raise CompactionABValidationError(f"action[{idx}] must be a mapping")
        blocked = action.get("blocked")
        error = action.get("error")
        reread = action.get("deliberate_reread", False)
        if not (_is_bool(blocked) and _is_bool(error) and _is_bool(reread)):
            raise CompactionABValidationError(
                f"action[{idx}] flags blocked, error, deliberate_reread must be booleans"
            )
        if not reread and (blocked or error):
            blocked_count += 1
    return blocked_count / len(window)


def compute_pass_k(successes: int, repeats: int, k: int = 3) -> float:
    """Exact unbiased hypergeometric Pass^k estimator C(s, k) / C(R, k)."""
    if not (_is_strict_int(successes) and _is_strict_int(repeats) and _is_strict_int(k)):
        raise ValueError("successes, repeats, and k must be strict integers")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if repeats < k:
        raise ValueError(f"repeats ({repeats}) must be >= k ({k})")
    if successes < 0 or successes > repeats:
        raise ValueError(f"successes ({successes}) must be in [0, {repeats}]")
    return math.comb(successes, k) / math.comb(repeats, k)


def compute_pass_k_calibration(successes: int, repeats: int, k: int = 3) -> dict[str, float]:
    """Compare unbiased C(s,k)/C(R,k) against biased plugin (s/R)^k."""
    unbiased = compute_pass_k(successes, repeats, k=k)
    pass_at_1 = successes / repeats
    biased = pass_at_1**k
    return {
        "k": float(k),
        "successes": float(successes),
        "repeats": float(repeats),
        "pass_at_1": pass_at_1,
        "unbiased_pass_pow_k": unbiased,
        "biased_p_hat_pow_k": biased,
        "bias_difference": biased - unbiased,
    }


def _extract_runs(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> Sequence[Mapping[str, Any]]:
    if isinstance(rows, Mapping):
        runs = rows.get("runs")
        if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)):
            raise CompactionABValidationError("mapping input must contain a 'runs' list")
        return runs
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise CompactionABValidationError("rows must be a sequence of run objects")
    return rows


def validate_experiment_design(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> dict[str, ValidatedModelDataset]:
    """Fail-closed validation of TOC-CMP-4 compaction A/B design invariants.

    Enforces per model:
      - >= 30 valid paired compaction points,
      - all 3 required arms (`raw_tail`, `summary`, `fifo`) present per point,
      - R in [8, 12] repeats per (model, point, arm),
      - identical repeat IDs and (when present) shared repeat seeds across arms,
      - consistent boundary stratum (`early`, `middle`, `late`) and `boundary_turn`,
      - valid finite BAPS in [0, 1], strict boolean `correct` and `non_terminal`.
    """
    raw_rows = _extract_runs(rows)
    if not raw_rows:
        raise CompactionABValidationError("input contains zero rows")

    by_model_strata: dict[str, dict[str, str]] = {}
    by_model_bturn: dict[str, dict[str, int | None]] = {}
    voided_points: dict[str, set[str]] = {}

    for idx, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            raise CompactionABValidationError(f"row[{idx}] must be a mapping")

        model_id = row.get("model_id", row.get("model"))
        if not isinstance(model_id, str) or not model_id.strip():
            raise CompactionABValidationError(f"row[{idx}]: missing non-empty model_id")

        point_id = row.get("point_id")
        if not isinstance(point_id, str) or not point_id.strip():
            raise CompactionABValidationError(f"row[{idx}]: missing non-empty point_id")

        stratum = row.get("stratum")
        if stratum not in REQUIRED_STRATA:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}): invalid stratum {stratum!r}; "
                f"expected one of {REQUIRED_STRATA}"
            )

        strata_map = by_model_strata.setdefault(model_id, {})
        if strata_map.setdefault(point_id, stratum) != stratum:
            raise CompactionABValidationError(
                f"{model_id}/{point_id}: unpaired/inconsistent boundary stratum "
                f"({strata_map[point_id]} vs {stratum})"
            )

        bturn_raw = row.get("boundary_turn")
        if bturn_raw is not None:
            if not _is_strict_int(bturn_raw) or bturn_raw < 0:
                raise CompactionABValidationError(
                    f"row[{idx}] ({model_id}/{point_id}): boundary_turn must be int >= 0"
                )
        bturn_map = by_model_bturn.setdefault(model_id, {})
        if point_id not in bturn_map:
            bturn_map[point_id] = bturn_raw
        elif bturn_map[point_id] != bturn_raw:
            raise CompactionABValidationError(
                f"{model_id}/{point_id}: unpaired/inconsistent boundary_turn "
                f"({bturn_map[point_id]} vs {bturn_raw})"
            )

        valid_flag = row.get("valid", True)
        void_flag = row.get("void_point", False)
        if not _is_bool(valid_flag) or not _is_bool(void_flag):
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}): valid and void_point must be booleans"
            )

        if void_flag or row.get("status") == "void_point":
            if row.get("valid") is True:
                raise CompactionABValidationError(
                    f"{model_id}/{point_id}: void_point marker cannot have valid=True"
                )
            voided_points.setdefault(model_id, set()).add(point_id)

    grouped: dict[str, dict[str, dict[str, dict[int, tuple[float, bool, bool, int | None]]]]] = {
        model_id: {
            point_id: {arm: {} for arm in REQUIRED_ARMS}
            for point_id in sorted(strata_map)
            if point_id not in voided_points.get(model_id, set())
        }
        for model_id, strata_map in by_model_strata.items()
    }

    for idx, row in enumerate(raw_rows):
        model_id = row.get("model_id", row.get("model"))
        point_id = row["point_id"]
        if point_id in voided_points.get(model_id, set()):
            continue

        if row.get("valid", True) is not True:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}): non-voided row has valid=False"
            )

        arm = row.get("arm")
        if arm not in REQUIRED_ARMS:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}): invalid arm {arm!r}; "
                f"expected one of {REQUIRED_ARMS}"
            )

        repeat = row.get("repeat")
        if not _is_strict_int(repeat) or repeat < 0:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}): repeat must be int >= 0"
            )

        arm_bucket = grouped[model_id][point_id][arm]
        if repeat in arm_bucket:
            raise CompactionABValidationError(
                f"{model_id}/{point_id}/{arm}: duplicate repeat {repeat}"
            )

        baps = row.get("baps")
        if not _is_finite_number(baps):
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                "baps must be a finite number"
            )
        baps_f = float(baps)
        if baps_f < 0.0 or baps_f > 1.0:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                f"baps={baps_f} out of [0, 1]"
            )

        correct = row.get("correct")
        if not _is_bool(correct):
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                "correct must be strict boolean"
            )

        non_terminal = row.get("non_terminal", False)
        if not _is_bool(non_terminal):
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                "non_terminal must be strict boolean"
            )
        if non_terminal and correct:
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                "non_terminal=True cannot score correct=True"
            )

        row_seed = row.get("seed")
        if row_seed is not None and not _is_strict_int(row_seed):
            raise CompactionABValidationError(
                f"row[{idx}] ({model_id}/{point_id}/{arm}/r={repeat}): "
                "seed must be integer when provided"
            )

        arm_bucket[repeat] = (baps_f, correct, non_terminal, row_seed)

    datasets: dict[str, ValidatedModelDataset] = {}
    for model_id in sorted(grouped):
        model_points_map = grouped[model_id]
        paired_points: list[PairedCompactionPoint] = []
        strata_counts: dict[str, int] = {s: 0 for s in REQUIRED_STRATA}
        void_counts: dict[str, int] = {s: 0 for s in REQUIRED_STRATA}
        for void_pid in voided_points.get(model_id, set()):
            void_counts[by_model_strata[model_id][void_pid]] += 1

        for point_id in sorted(model_points_map):
            by_arm = model_points_map[point_id]
            missing_arms = [arm for arm in REQUIRED_ARMS if not by_arm[arm]]
            if missing_arms:
                raise CompactionABValidationError(
                    f"{model_id}/{point_id}: missing required arm(s) {missing_arms}"
                )

            ref_repeats = tuple(sorted(by_arm[REQUIRED_ARMS[0]]))
            for arm in REQUIRED_ARMS:
                arm_repeats = tuple(sorted(by_arm[arm]))
                if len(arm_repeats) < MIN_REPEATS or len(arm_repeats) > MAX_REPEATS:
                    raise CompactionABValidationError(
                        f"{model_id}/{point_id}/{arm}: repeat count {len(arm_repeats)} "
                        f"outside [{MIN_REPEATS}, {MAX_REPEATS}]"
                    )
                if arm_repeats != ref_repeats:
                    raise CompactionABValidationError(
                        f"{model_id}/{point_id}: unpaired repeat IDs across arms "
                        f"({REQUIRED_ARMS[0]}={ref_repeats} vs {arm}={arm_repeats})"
                    )

            for r_id in ref_repeats:
                seeds = [by_arm[arm][r_id][3] for arm in REQUIRED_ARMS]
                non_null_seeds = {s for s in seeds if s is not None}
                if non_null_seeds and (any(s is None for s in seeds) or len(non_null_seeds) > 1):
                    raise CompactionABValidationError(
                        f"{model_id}/{point_id}/r={r_id}: "
                        f"mismatched repeat seeds across arms {seeds}"
                    )

            stratum = by_model_strata[model_id][point_id]
            strata_counts[stratum] += 1
            clusters = {
                arm: PointArmCluster(
                    baps_values=tuple(by_arm[arm][r][0] for r in ref_repeats),
                    correct_flags=tuple(by_arm[arm][r][1] for r in ref_repeats),
                    non_terminal_flags=tuple(by_arm[arm][r][2] for r in ref_repeats),
                    repeat_ids=ref_repeats,
                )
                for arm in REQUIRED_ARMS
            }
            paired_points.append(
                PairedCompactionPoint(
                    model_id=model_id,
                    point_id=point_id,
                    stratum=stratum,
                    boundary_turn=by_model_bturn[model_id][point_id],
                    arms=clusters,
                )
            )

        if len(paired_points) < MIN_POINTS_PER_MODEL:
            raise CompactionABValidationError(
                f"{model_id}: only {len(paired_points)} valid paired compaction points; "
                f"requires >= {MIN_POINTS_PER_MODEL}"
            )

        datasets[model_id] = ValidatedModelDataset(
            model_id=model_id,
            points=tuple(paired_points),
            voided_points_by_stratum=void_counts,
            strata_counts=strata_counts,
        )

    return datasets


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        candidate = (m - rank) * float(p_values[orig_idx])
        running_max = min(1.0, max(running_max, candidate))
        adjusted[orig_idx] = running_max
    return adjusted


def _empirical_two_sided_p(boot_values: np.ndarray) -> float:
    n_boot = len(boot_values)
    le_zero = int(np.sum(boot_values <= 0.0))
    ge_zero = int(np.sum(boot_values >= 0.0))
    return float(min(1.0, 2.0 * (1 + min(le_zero, ge_zero)) / (n_boot + 1)))


def _stratified_jackknife_acceleration(
    point_values: np.ndarray,
    strata_idx_groups: list[np.ndarray],
) -> float:
    n_total = len(point_values)
    if n_total <= 1:
        return 0.0
    influences = np.zeros(n_total, dtype=np.float64)
    for idxs in strata_idx_groups:
        n_s = len(idxs)
        if n_s <= 1:
            continue
        stratum_vals = point_values[idxs]
        stratum_mean = float(np.mean(stratum_vals))
        weight = n_s / (n_total * (n_s - 1))
        influences[idxs] = weight * (stratum_vals - stratum_mean)
    sq_sum = float(np.sum(influences**2))
    if sq_sum <= 1e-24:
        return 0.0
    cube_sum = float(np.sum(influences**3))
    return cube_sum / (6.0 * (sq_sum**1.5))


def _compute_ci_bundle(
    theta_hat: float,
    boot_values: np.ndarray,
    point_values: np.ndarray,
    strata_idx_groups: list[np.ndarray],
    alpha: float,
    n_contrasts: int,
) -> dict[str, list[float]]:
    if np.all(boot_values == boot_values[0]):
        exact = [float(theta_hat), float(theta_hat)]
        return {
            "ci_95_percentile": exact,
            "ci_95_bca": exact,
            "ci_bonferroni_familywise": exact,
        }

    p_lo = alpha / 2.0
    p_hi = 1.0 - alpha / 2.0
    pct_ci = [
        float(np.quantile(boot_values, p_lo)),
        float(np.quantile(boot_values, p_hi)),
    ]

    bonf_alpha = alpha / n_contrasts
    bonf_ci = [
        float(np.quantile(boot_values, bonf_alpha / 2.0)),
        float(np.quantile(boot_values, 1.0 - bonf_alpha / 2.0)),
    ]

    n_boot = len(boot_values)
    prop_less = float(np.mean(boot_values < theta_hat) + 0.5 * np.mean(boot_values == theta_hat))
    eps = 1.0 / (2.0 * n_boot)
    prop_less = min(1.0 - eps, max(eps, prop_less))
    z0 = float(norm.ppf(prop_less))
    acc = _stratified_jackknife_acceleration(point_values, strata_idx_groups)

    bca_bounds: list[float] = []
    for target_p in (p_lo, p_hi):
        z_p = float(norm.ppf(target_p))
        denom = 1.0 - acc * (z0 + z_p)
        if abs(denom) < 1e-12 or not math.isfinite(denom):
            bca_bounds.append(float(np.quantile(boot_values, target_p)))
        else:
            adj_p = float(norm.cdf(z0 + (z0 + z_p) / denom))
            adj_p = min(1.0, max(0.0, adj_p))
            bca_bounds.append(float(np.quantile(boot_values, adj_p)))
    if bca_bounds[0] > bca_bounds[1]:
        bca_bounds = sorted(bca_bounds)

    return {
        "ci_95_percentile": pct_ci,
        "ci_95_bca": bca_bounds,
        "ci_bonferroni_familywise": bonf_ci,
    }


def _generate_stratified_cluster_indices(
    strata_idx_groups: list[np.ndarray],
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Draw (n_boot, n_points) indices resampling paired points within boundary strata."""
    rng = np.random.default_rng(seed)
    chunks = [
        rng.choice(idxs, size=(n_boot, len(idxs)), replace=True)
        for idxs in strata_idx_groups
        if len(idxs) > 0
    ]
    return np.hstack(chunks)


def _extract_model_arrays(
    dataset: ValidatedModelDataset,
) -> tuple[dict[str, dict[str, np.ndarray]], list[np.ndarray]]:
    """Build point-level metric arrays per arm and stratum index groups."""
    points = dataset.points
    strata_idx_groups = [
        np.array(
            [i for i, pt in enumerate(points) if pt.stratum == stratum],
            dtype=np.int64,
        )
        for stratum in REQUIRED_STRATA
    ]
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for arm in REQUIRED_ARMS:
        arrays[arm] = {
            "baps": np.array([pt.arms[arm].baps_mean for pt in points], dtype=np.float64),
            "pass_at_1": np.array([pt.arms[arm].pass_at_1 for pt in points], dtype=np.float64),
            "pass_pow_3": np.array([pt.arms[arm].pass_pow_3 for pt in points], dtype=np.float64),
            "biased_p_hat_cubed": np.array(
                [pt.arms[arm].biased_p_hat_cubed for pt in points], dtype=np.float64
            ),
            "non_termination_rate": np.array(
                [pt.arms[arm].non_termination_rate for pt in points], dtype=np.float64
            ),
        }
    return arrays, strata_idx_groups


def _max_allowable_paired_sd(
    n_points: int,
    mde: float,
    alpha: float,
    target_power: float,
) -> float:
    df = n_points - 1
    if df < 1:
        return 0.0
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    z_power = float(norm.ppf(target_power))
    return float(mde * math.sqrt(n_points) / (t_crit + z_power))


def _compute_contrast_bundle(
    point_arrays: dict[str, dict[str, np.ndarray]],
    strata_idx_groups: list[np.ndarray],
    boot_indices: np.ndarray,
    alpha: float,
    mde: float,
    seed: int,
    target_power: float = DEFAULT_TARGET_POWER,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute coherent joint bootstrap statistics for all 3 canonical arm pairs."""
    n_points = boot_indices.shape[1]
    n_boot = boot_indices.shape[0]
    n_contrasts = len(ARM_PAIRS)

    # Precompute bootstrap replicate means for each arm on primary BAPS.
    boot_baps_means: dict[str, np.ndarray] = {
        arm: np.mean(point_arrays[arm]["baps"][boot_indices], axis=1)
        for arm in REQUIRED_ARMS
    }

    raw_p_values: list[float] = []
    pair_boot_deltas: dict[tuple[str, str], np.ndarray] = {}
    pair_point_deltas: dict[tuple[str, str], np.ndarray] = {}
    for arm_a, arm_b in ARM_PAIRS:
        pt_delta = point_arrays[arm_a]["baps"] - point_arrays[arm_b]["baps"]
        bt_delta = boot_baps_means[arm_a] - boot_baps_means[arm_b]
        pair_point_deltas[(arm_a, arm_b)] = pt_delta
        pair_boot_deltas[(arm_a, arm_b)] = bt_delta
        raw_p_values.append(_empirical_two_sided_p(bt_delta))

    holm_ps = holm_bonferroni_adjust(raw_p_values)
    max_sd_alpha05 = _max_allowable_paired_sd(n_points, mde, alpha, target_power)
    max_sd_holm1 = _max_allowable_paired_sd(n_points, mde, alpha / n_contrasts, target_power)
    floor_effect = all(float(np.mean(point_arrays[arm]["baps"])) == 0.0 for arm in REQUIRED_ARMS)

    results: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, (arm_a, arm_b) in enumerate(ARM_PAIRS):
        pt_delta = pair_point_deltas[(arm_a, arm_b)]
        bt_delta = pair_boot_deltas[(arm_a, arm_b)]
        theta_hat = float(np.mean(pt_delta))
        cis = _compute_ci_bundle(
            theta_hat=theta_hat,
            boot_values=bt_delta,
            point_values=pt_delta,
            strata_idx_groups=strata_idx_groups,
            alpha=alpha,
            n_contrasts=n_contrasts,
        )
        ci_bca = cis["ci_95_bca"]
        ci_pct = cis["ci_95_percentile"]
        ci_bonf = cis["ci_bonferroni_familywise"]
        bca_excl_zero = bool(ci_bca[0] > 0.0 or ci_bca[1] < 0.0)
        pct_excl_zero = bool(ci_pct[0] > 0.0 or ci_pct[1] < 0.0)
        clears_mde_mag = bool(
            abs(theta_hat) >= mde or math.isclose(abs(theta_hat), mde, rel_tol=1e-12, abs_tol=1e-12)
        )
        p_raw = float(raw_p_values[idx])
        p_holm = float(holm_ps[idx])
        paired_sd = float(np.std(pt_delta, ddof=1)) if n_points > 1 else 0.0
        underpowered = bool(paired_sd > max_sd_holm1)

        if floor_effect:
            verdict = "floor_effect"
            mde_cleared = False
        elif p_holm <= alpha and bca_excl_zero and clears_mde_mag:
            verdict = "effect_detected"
            mde_cleared = True
        elif p_holm <= alpha and bca_excl_zero:
            verdict = "statistically_significant_below_mde"
            mde_cleared = False
        else:
            verdict = "no_effect_established"
            mde_cleared = False

        results[(arm_a, arm_b)] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "contrast": f"{arm_a} - {arm_b}",
            "metric": "blocked_actions_per_step",
            "delta": theta_hat,
            "boot_se": float(np.std(bt_delta, ddof=1)),
            "paired_diff_sd": paired_sd,
            "max_allowable_sd_alpha_05": max_sd_alpha05,
            "max_allowable_sd_holm_step1": max_sd_holm1,
            "underpowered_for_mde": underpowered,
            "ci_95_bca": ci_bca,
            "ci_95_percentile": ci_pct,
            "ci_bonferroni_familywise": ci_bonf,
            "ci_excludes_zero_bca": bca_excl_zero,
            "ci_excludes_zero_percentile": pct_excl_zero,
            "p_value_two_sided": p_raw,
            "holm_adjusted_p": p_holm,
            "mde_threshold": float(mde),
            "clears_mde_magnitude": clears_mde_mag,
            "mde_cleared": mde_cleared,
            "verdict": verdict,
            "n_points": int(n_points),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    return results


def boundary_stratified_bootstrap(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    arm_a: str,
    arm_b: str,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    mde: float = DEFAULT_MDE,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Run boundary-stratified cluster bootstrap for contrast (arm_a - arm_b).

    Uses the joint 3-arm stratified replicate schedule from `seed` so Holm-Bonferroni
    adjusted p-values are strictly coherent with `evaluate_compaction_ab`.
    """
    if arm_a not in REQUIRED_ARMS or arm_b not in REQUIRED_ARMS or arm_a == arm_b:
        raise CompactionABValidationError(
            f"arm_a and arm_b must be distinct members of {REQUIRED_ARMS}, "
            f"got ({arm_a!r}, {arm_b!r})"
        )
    if not _is_strict_int(n_boot) or n_boot < 100:
        raise ValueError(f"n_boot must be an integer >= 100, got {n_boot}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed must be a strict integer, got {seed!r}")

    datasets = validate_experiment_design(rows)
    if model_id is None:
        if len(datasets) != 1:
            raise CompactionABValidationError(
                f"multiple models present ({sorted(datasets)}); pass model_id explicitly"
            )
        target_model = next(iter(datasets))
    else:
        if model_id not in datasets:
            raise CompactionABValidationError(f"unknown model_id {model_id!r}")
        target_model = model_id

    dataset = datasets[target_model]
    point_arrays, strata_idx_groups = _extract_model_arrays(dataset)
    boot_indices = _generate_stratified_cluster_indices(strata_idx_groups, n_boot=n_boot, seed=seed)
    bundle = _compute_contrast_bundle(
        point_arrays=point_arrays,
        strata_idx_groups=strata_idx_groups,
        boot_indices=boot_indices,
        alpha=alpha,
        mde=mde,
        seed=seed,
    )

    if (arm_a, arm_b) in bundle:
        res = dict(bundle[(arm_a, arm_b)])
    else:
        # Reverse sign cleanly while preserving identical p-values and magnitude checks.
        rev = bundle[(arm_b, arm_a)]
        res = dict(rev)
        res["arm_a"] = arm_a
        res["arm_b"] = arm_b
        res["contrast"] = f"{arm_a} - {arm_b}"
        res["delta"] = -rev["delta"]
        res["ci_95_bca"] = [-rev["ci_95_bca"][1], -rev["ci_95_bca"][0]]
        res["ci_95_percentile"] = [-rev["ci_95_percentile"][1], -rev["ci_95_percentile"][0]]
        res["ci_bonferroni_familywise"] = [
            -rev["ci_bonferroni_familywise"][1],
            -rev["ci_bonferroni_familywise"][0],
        ]
    res["model_id"] = target_model
    res["strata_counts"] = dict(dataset.strata_counts)
    return res


def verify_mde_power(
    n_points: int = MIN_POINTS_PER_MODEL,
    repeats: int = MIN_REPEATS,
    mde: float = DEFAULT_MDE,
    within_sd: float = 0.25,
    between_sd: float = 0.12,
    n_sim: int = 1000,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = DEFAULT_TARGET_POWER,
    n_contrasts: int = 3,
) -> dict[str, Any]:
    """Deterministic analytic + Monte-Carlo power check for TOC-CMP-4 MDE = 0.10.

    Models hierarchical paired differences d_{i,r} = -mde + u_i + e_{i,r} with
    u_i ~ N(0, between_sd^2) and e_{i,r} ~ N(0, within_sd^2).
    """
    if not _is_strict_int(n_points) or n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")
    if not _is_strict_int(repeats) or repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if not _is_strict_int(n_sim) or n_sim < 10:
        raise ValueError(f"n_sim must be >= 10, got {n_sim}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed must be strict int, got {seed!r}")
    if mde <= 0.0 or within_sd < 0.0 or between_sd < 0.0:
        raise ValueError("mde must be > 0 and SDs must be >= 0")

    point_diff_sd = math.sqrt(between_sd**2 + (within_sd**2) / repeats)
    se_mean = point_diff_sd / math.sqrt(n_points)
    df = n_points - 1
    ncp = mde / se_mean if se_mean > 0 else math.inf

    alpha_holm1 = alpha / n_contrasts
    t_crit_05 = float(student_t.ppf(1.0 - alpha / 2.0, df))
    t_crit_holm1 = float(student_t.ppf(1.0 - alpha_holm1 / 2.0, df))

    analytic_power_05 = (
        1.0
        if math.isinf(ncp)
        else float(1.0 - nct.cdf(t_crit_05, df, ncp) + nct.cdf(-t_crit_05, df, ncp))
    )
    analytic_power_holm1 = (
        1.0
        if math.isinf(ncp)
        else float(1.0 - nct.cdf(t_crit_holm1, df, ncp) + nct.cdf(-t_crit_holm1, df, ncp))
    )

    rng = np.random.default_rng(seed)
    u = rng.normal(loc=0.0, scale=between_sd, size=(n_sim, n_points))
    e = rng.normal(loc=0.0, scale=within_sd, size=(n_sim, n_points, repeats))
    point_noise = u + np.mean(e, axis=2)

    # Alternative: true effect = -mde
    alt_points = -mde + point_noise
    alt_mean = np.mean(alt_points, axis=1)
    alt_sd = np.std(alt_points, axis=1, ddof=1)
    alt_se = alt_sd / math.sqrt(n_points)
    with np.errstate(divide="ignore", invalid="ignore"):
        alt_t = np.where(alt_se > 0.0, alt_mean / alt_se, np.sign(alt_mean) * np.inf)

    mc_power_05 = float(np.mean(np.abs(alt_t) >= t_crit_05))
    mc_power_holm1 = float(np.mean(np.abs(alt_t) >= t_crit_holm1))

    # Null calibration: true effect = 0.0
    null_mean = np.mean(point_noise, axis=1)
    null_sd = np.std(point_noise, axis=1, ddof=1)
    null_se = null_sd / math.sqrt(n_points)
    with np.errstate(divide="ignore", invalid="ignore"):
        null_t = np.where(null_se > 0.0, null_mean / null_se, 0.0)
    mc_null_type1_05 = float(np.mean(np.abs(null_t) >= t_crit_05))
    mc_null_type1_holm1 = float(np.mean(np.abs(null_t) >= t_crit_holm1))

    max_sd_05 = _max_allowable_paired_sd(n_points, mde, alpha, target_power)
    max_sd_holm1 = _max_allowable_paired_sd(n_points, mde, alpha_holm1, target_power)
    design_compliant = bool(
        n_points >= MIN_POINTS_PER_MODEL and MIN_REPEATS <= repeats <= MAX_REPEATS
    )
    power_meets_target = bool(
        analytic_power_05 >= target_power
        and mc_power_05 >= target_power
        and analytic_power_holm1 >= target_power
        and mc_power_holm1 >= target_power
    )

    return {
        "protocol_id": PROTOCOL_ID,
        "n_points": int(n_points),
        "repeats": int(repeats),
        "mde": float(mde),
        "within_sd": float(within_sd),
        "between_sd": float(between_sd),
        "point_diff_sd": float(point_diff_sd),
        "se_mean": float(se_mean),
        "max_allowable_point_diff_sd_alpha_05": max_sd_05,
        "max_allowable_point_diff_sd_holm_step1": max_sd_holm1,
        "alpha": float(alpha),
        "alpha_holm_step1": float(alpha_holm1),
        "target_power": float(target_power),
        "n_sim": int(n_sim),
        "seed": int(seed),
        "analytic_power_alpha_05": analytic_power_05,
        "analytic_power_holm_step1": analytic_power_holm1,
        "mc_power_alpha_05": mc_power_05,
        "mc_power_holm_step1": mc_power_holm1,
        "mc_mean_observed_delta": float(np.mean(alt_mean)),
        "mc_mean_observed_point_sd": float(np.mean(alt_sd)),
        "mc_null_type1_error_alpha_05": mc_null_type1_05,
        "mc_null_type1_error_holm_step1": mc_null_type1_holm1,
        "design_compliant": design_compliant,
        "power_meets_target": power_meets_target,
    }


def _summarize_arm_metrics(
    dataset: ValidatedModelDataset,
    point_arrays: dict[str, dict[str, np.ndarray]],
    strata_idx_groups: list[np.ndarray],
    boot_indices: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Summarize BAPS, Pass^1, Pass^3 (unbiased + biased calibration), and NA rate per arm."""
    n_contrasts = len(ARM_PAIRS)
    arm_reports: dict[str, Any] = {}
    for arm in REQUIRED_ARMS:
        arr = point_arrays[arm]
        arm_report: dict[str, Any] = {}
        for metric_key, output_key in (
            ("baps", "blocked_actions_per_step"),
            ("pass_at_1", "pass_at_1_accuracy"),
            ("pass_pow_3", "pass_pow_3"),
            ("non_termination_rate", "non_termination_rate"),
        ):
            vals = arr[metric_key]
            mean_val = float(np.mean(vals))
            sd_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            boot_vals = np.mean(vals[boot_indices], axis=1)
            cis = _compute_ci_bundle(
                theta_hat=mean_val,
                boot_values=boot_vals,
                point_values=vals,
                strata_idx_groups=strata_idx_groups,
                alpha=alpha,
                n_contrasts=n_contrasts,
            )
            arm_report[output_key] = {
                "mean": mean_val,
                "sd_across_points": sd_val,
                "ci_95_bca": cis["ci_95_bca"],
                "ci_95_percentile": cis["ci_95_percentile"],
            }

        biased_mean = float(np.mean(arr["biased_p_hat_cubed"]))
        unbiased_mean = arm_report["pass_pow_3"]["mean"]
        arm_report["pass_pow_3"]["biased_p_hat_cubed_mean"] = biased_mean
        arm_report["pass_pow_3"]["unbiased_minus_biased_delta"] = unbiased_mean - biased_mean

        total_repeats = sum(pt.arms[arm].repeats for pt in dataset.points)
        total_successes = sum(pt.arms[arm].successes for pt in dataset.points)
        total_non_terminal = sum(pt.arms[arm].non_terminal_count for pt in dataset.points)
        arm_report["counts"] = {
            "n_points": len(dataset.points),
            "total_repeats": total_repeats,
            "total_successes": total_successes,
            "total_non_terminal": total_non_terminal,
        }

        by_stratum: dict[str, Any] = {}
        for stratum, idxs in zip(REQUIRED_STRATA, strata_idx_groups):
            if len(idxs) == 0:
                by_stratum[stratum] = {
                    "n_points": 0,
                    "total_repeats": 0,
                    "blocked_actions_per_step": None,
                    "pass_at_1_accuracy": None,
                    "pass_pow_3": None,
                    "biased_p_hat_cubed": None,
                    "non_termination_rate": None,
                }
            else:
                stratum_pts = [dataset.points[int(i)].arms[arm] for i in idxs]
                by_stratum[stratum] = {
                    "n_points": int(len(idxs)),
                    "total_repeats": sum(c.repeats for c in stratum_pts),
                    "blocked_actions_per_step": float(np.mean(arr["baps"][idxs])),
                    "pass_at_1_accuracy": float(np.mean(arr["pass_at_1"][idxs])),
                    "pass_pow_3": float(np.mean(arr["pass_pow_3"][idxs])),
                    "biased_p_hat_cubed": float(np.mean(arr["biased_p_hat_cubed"][idxs])),
                    "non_termination_rate": float(np.mean(arr["non_termination_rate"][idxs])),
                }
        arm_report["by_stratum"] = by_stratum
        arm_reports[arm] = arm_report
    return arm_reports


def _secondary_contrast_delta(
    point_arrays: dict[str, dict[str, np.ndarray]],
    strata_idx_groups: list[np.ndarray],
    boot_indices: np.ndarray,
    arm_a: str,
    arm_b: str,
    metric_key: str,
    alpha: float,
) -> dict[str, Any]:
    pt_delta = point_arrays[arm_a][metric_key] - point_arrays[arm_b][metric_key]
    bt_delta = np.mean(point_arrays[arm_a][metric_key][boot_indices], axis=1) - np.mean(
        point_arrays[arm_b][metric_key][boot_indices], axis=1
    )
    theta_hat = float(np.mean(pt_delta))
    cis = _compute_ci_bundle(
        theta_hat=theta_hat,
        boot_values=bt_delta,
        point_values=pt_delta,
        strata_idx_groups=strata_idx_groups,
        alpha=alpha,
        n_contrasts=len(ARM_PAIRS),
    )
    return {
        "delta": theta_hat,
        "ci_95_bca": cis["ci_95_bca"],
        "ci_95_percentile": cis["ci_95_percentile"],
        "p_value_two_sided": _empirical_two_sided_p(bt_delta),
    }


def evaluate_compaction_ab(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    mde: float = DEFAULT_MDE,
) -> dict[str, Any]:
    """Evaluate a complete pre-registered TOC-CMP-4 compaction A/B dataset.

    Models are evaluated strictly separately (never pooled). Emits schema
    `toc_cmp4.ab_report.v1`.
    """
    if not _is_strict_int(n_boot) or n_boot < 100:
        raise ValueError(f"n_boot must be an integer >= 100, got {n_boot}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed must be a strict integer, got {seed!r}")

    datasets = validate_experiment_design(rows)
    model_reports: dict[str, Any] = {}

    for model_id, dataset in datasets.items():
        point_arrays, strata_idx_groups = _extract_model_arrays(dataset)
        boot_indices = _generate_stratified_cluster_indices(
            strata_idx_groups, n_boot=n_boot, seed=seed
        )
        arm_summaries = _summarize_arm_metrics(
            dataset=dataset,
            point_arrays=point_arrays,
            strata_idx_groups=strata_idx_groups,
            boot_indices=boot_indices,
            alpha=alpha,
        )
        baps_contrasts = _compute_contrast_bundle(
            point_arrays=point_arrays,
            strata_idx_groups=strata_idx_groups,
            boot_indices=boot_indices,
            alpha=alpha,
            mde=mde,
            seed=seed,
        )

        contrasts_out: dict[str, Any] = {}
        for arm_a, arm_b in ARM_PAIRS:
            key = f"{arm_a} - {arm_b}"
            entry = dict(baps_contrasts[(arm_a, arm_b)])
            entry["pass_at_1_accuracy"] = _secondary_contrast_delta(
                point_arrays, strata_idx_groups, boot_indices, arm_a, arm_b, "pass_at_1", alpha
            )
            entry["pass_pow_3"] = _secondary_contrast_delta(
                point_arrays, strata_idx_groups, boot_indices, arm_a, arm_b, "pass_pow_3", alpha
            )
            entry["non_termination_rate"] = _secondary_contrast_delta(
                point_arrays,
                strata_idx_groups,
                boot_indices,
                arm_a,
                arm_b,
                "non_termination_rate",
                alpha,
            )
            contrasts_out[key] = entry

        floor_effect = all(
            arm_summaries[arm]["blocked_actions_per_step"]["mean"] == 0.0 for arm in REQUIRED_ARMS
        )
        any_mde_cleared = any(c["mde_cleared"] for c in contrasts_out.values())
        any_sub_mde_sig = any(
            c["verdict"] == "statistically_significant_below_mde" for c in contrasts_out.values()
        )
        any_underpowered = any(c["underpowered_for_mde"] for c in contrasts_out.values())

        if floor_effect:
            overall_verdict = "floor_effect"
        elif any_mde_cleared:
            overall_verdict = "effect_detected"
        elif any_sub_mde_sig:
            overall_verdict = "statistically_significant_below_mde"
        elif any_underpowered:
            overall_verdict = "underpowered_no_effect"
        else:
            overall_verdict = "no_effect_established"

        repeat_counts = sorted(
            {pt.arms[arm].repeats for pt in dataset.points for arm in REQUIRED_ARMS}
        )
        all_strata_min_10 = all(dataset.strata_counts[s] >= 10 for s in REQUIRED_STRATA)

        model_reports[model_id] = {
            "model_id": model_id,
            "n_paired_points": len(dataset.points),
            "repeats_per_arm_values": repeat_counts,
            "strata_counts": dict(dataset.strata_counts),
            "voided_points_by_stratum": dict(dataset.voided_points_by_stratum),
            "all_strata_min_10": all_strata_min_10,
            "floor_effect": floor_effect,
            "any_contrast_underpowered": any_underpowered,
            "overall_verdict": overall_verdict,
            "arms": arm_summaries,
            "contrasts": contrasts_out,
        }

    return {
        "schema": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "metric_direction": {
            "blocked_actions_per_step": "lower_is_better",
            "pass_at_1_accuracy": "higher_is_better",
            "pass_pow_3": "higher_is_better",
            "non_termination_rate": "lower_is_better",
        },
        "arms": list(REQUIRED_ARMS),
        "strata": list(REQUIRED_STRATA),
        "mde": float(mde),
        "alpha": float(alpha),
        "multiplicity_adjustment": "holm_bonferroni_3_contrasts",
        "bootstrap": {
            "method": "boundary_stratified_paired_cluster",
            "n_boot": int(n_boot),
            "seed": int(seed),
        },
        "models": model_reports,
    }


def generate_synthetic_ab_dataset(
    model_id: str = "qwen3.6-35b-a3b-q8_0",
    n_points: int = 30,
    repeats: int = 8,
    seed: int = DEFAULT_SEED,
    arm_baps_means: Mapping[str, float] | None = None,
    arm_success_probs: Mapping[str, float] | None = None,
    between_sd: float = 0.08,
    within_sd: float = 0.18,
    non_terminal_prob: float = 0.0,
) -> list[dict[str, Any]]:
    """Deterministic synthetic paired dataset generator for offline tests & verification."""
    if arm_baps_means is None:
        arm_baps_means = {"raw_tail": 0.30, "summary": 0.18, "fifo": 0.28}
    if arm_success_probs is None:
        arm_success_probs = {"raw_tail": 0.65, "summary": 0.78, "fifo": 0.62}

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_points):
        stratum = REQUIRED_STRATA[p_idx % len(REQUIRED_STRATA)]
        point_id = f"pt_{p_idx:03d}"
        boundary_turn = {"early": 6, "middle": 14, "late": 22}[stratum] + (p_idx // 3)
        point_baps_offset = float(rng.normal(0.0, between_sd))
        point_logit_offset = float(rng.normal(0.0, 0.25))

        for r_idx in range(repeats):
            shared_repeat_seed = int(seed * 10_000 + p_idx * 100 + r_idx)
            shared_baps_noise = float(rng.normal(0.0, within_sd * 0.5))
            for arm in REQUIRED_ARMS:
                arm_noise = float(rng.normal(0.0, within_sd * 0.7))
                baps_val = float(
                    np.clip(
                        arm_baps_means[arm] + point_baps_offset + shared_baps_noise + arm_noise,
                        0.0,
                        1.0,
                    )
                )
                is_non_terminal = bool(rng.random() < non_terminal_prob)
                if is_non_terminal:
                    correct = False
                else:
                    clipped_p = max(1e-4, min(1.0 - 1e-4, float(arm_success_probs[arm])))
                    logit = math.log(clipped_p / (1.0 - clipped_p))
                    eff_p = 1.0 / (1.0 + math.exp(-(logit + point_logit_offset)))
                    correct = bool(rng.random() < eff_p)

                rows.append(
                    {
                        "model_id": model_id,
                        "point_id": point_id,
                        "stratum": stratum,
                        "boundary_turn": boundary_turn,
                        "arm": arm,
                        "repeat": r_idx,
                        "seed": shared_repeat_seed,
                        "baps": baps_val,
                        "correct": correct,
                        "non_terminal": is_non_terminal,
                        "valid": True,
                    }
                )
    return rows


def _load_input_rows(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _write_or_print_json(payload: dict[str, Any], output_path: Path | None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate paired compaction A/B JSON/JSONL"
    )
    eval_parser.add_argument("input", type=Path, help="Input JSON or JSONL file")
    eval_parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    eval_parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    eval_parser.add_argument("--mde", type=float, default=DEFAULT_MDE)
    eval_parser.add_argument("--output", type=Path, default=None)

    power_parser = subparsers.add_parser("power", help="Run deterministic MDE power verification")
    power_parser.add_argument("--n-points", type=int, default=MIN_POINTS_PER_MODEL)
    power_parser.add_argument("--repeats", type=int, default=MIN_REPEATS)
    power_parser.add_argument("--mde", type=float, default=DEFAULT_MDE)
    power_parser.add_argument("--within-sd", type=float, default=0.25)
    power_parser.add_argument("--between-sd", type=float, default=0.12)
    power_parser.add_argument("--n-sim", type=int, default=1000)
    power_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    power_parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        rows = _load_input_rows(args.input)
        report = evaluate_compaction_ab(
            rows,
            n_boot=args.n_boot,
            seed=args.seed,
            alpha=args.alpha,
            mde=args.mde,
        )
        _write_or_print_json(report, args.output)
        return 0

    if args.command == "power":
        power_report = verify_mde_power(
            n_points=args.n_points,
            repeats=args.repeats,
            mde=args.mde,
            within_sd=args.within_sd,
            between_sd=args.between_sd,
            n_sim=args.n_sim,
            seed=args.seed,
        )
        _write_or_print_json(power_report, args.output)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
