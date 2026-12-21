#!/usr/bin/env python3
"""Eval Tower summary schema validator and denominator/monotonicity auditor.

Validates JSON summaries emitted by ``scripts/coordination/taskflow/canary_perf_summary.py``
and Eval Tower summary envelopes against ``EV-CENSOR-DENOM-MAJK-1`` / ``EV-25`` invariants:

1. Right-censoring & denominator hygiene (``intake-3055``, ``intake-3088``):
   timeouts, refusals, and parse failures are strictly included in ``decided``
   and never silently dropped; ``saved_artifact_pass_rate`` fails closed over
   ``timeout_count`` (or is ``None`` when no timeouts were artifact-checked).
2. Dual weighting (``intake-3055``): both ``task_weighted_pass_rate`` and
   ``session_pooled_pass_rate`` (plus ``weighting_gap``) are present and
   mathematically consistent.
3. Paired ``Maj@K`` vs ``Pass@K`` (``EV-25``, ``intake-3077``): validates exact
   Chen et al. unbiased ``Pass@K``, binary hypergeometric / answer plurality
   ``Maj@K``, ``pass_minus_maj``, and ``sharpening_ratio``.
4. Item-difficulty monotonicity / profile-flattening (``intake-3088``): validates
   semantic stratum ordering, inversion detection, Spearman rank correlation,
   mid-band flattening, and ceiling/floor saturation distinction.

Zero GPU/CPU inference is executed; all checks are deterministic and offline.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# Canonical token sets matching scripts/coordination/taskflow/canary_perf_summary.py.
PASS_VERDICTS: frozenset[str] = frozenset({"verified", "accepted"})
TIMEOUT_TOKENS: frozenset[str] = frozenset(
    {"timeout", "timed_out", "timed-out", "wall_timeout", "wall-timeout"}
)
REFUSAL_TOKENS: frozenset[str] = frozenset(
    {"refused", "refusal", "worker-refused", "worker_refused", "safety_refusal", "safety-refusal"}
)
PARSE_FAIL_TOKENS: frozenset[str] = frozenset(
    {
        "parse_fail",
        "parse-fail",
        "parse_failed",
        "parse-failed",
        "unparseable",
        "invalid_parse",
        "invalid-parse",
        "format_error",
        "format-error",
    }
)
SAVED_ARTIFACT_PASS_TOKENS: frozenset[str] = frozenset({"verified", "accepted", "pass", "passed", "ok"})
SAVED_ARTIFACT_FAIL_TOKENS: frozenset[str] = frozenset({"rejected", "fail", "failed", "error", "timeout"})

DIFFICULTY_ORDER: dict[str, float] = {
    "very_easy": 0.0,
    "trivial": 0.0,
    "easy": 1.0,
    "medium": 2.0,
    "moderate": 2.0,
    "hard": 3.0,
    "difficult": 3.0,
    "very_hard": 4.0,
    "expert": 4.0,
    "extreme": 4.0,
}
_DIFF_LEVEL_RE = re.compile(r"^(?:l|d|s|level|tier|stratum)[_\-\s]?(\d+(?:\.\d+)?)$", re.I)

VALID_MAJ_MODES: frozenset[str] = frozenset({"binary_majority", "answer_majority", "mixed"})
VALID_TASK_MAJ_MODES: frozenset[str] = frozenset({"binary_majority", "answer_majority"})
VALID_STRATA_FLAGS: frozenset[str] = frozenset(
    {
        "ok",
        "flattened",
        "non_monotonic",
        "non_monotonic_and_flattened",
        "ceiling_saturated",
        "floor_saturated",
    }
)
ANOMALY_STRATA_FLAGS: frozenset[str] = frozenset(
    {"flattened", "non_monotonic", "non_monotonic_and_flattened"}
)

REQUIRED_SUMMARY_KEYS: tuple[str, ...] = (
    "n",
    "verdicts",
    "passed",
    "rejected",
    "decided",
    "pass_rate",
    "session_pooled_pass_rate",
    "task_weighted_pass_rate",
    "task_count",
    "weighting_gap",
    "finished_only_pass_rate",
    "timeout_count",
    "timeout_rate",
    "saved_artifact_checked_count",
    "saved_artifact_passed_count",
    "saved_artifact_pass_rate",
    "refusal_count",
    "refusal_rate",
    "parse_fail_count",
    "parse_fail_rate",
    "maj_vs_pass_at_k",
    "difficulty_strata_monotonicity",
    "rejected_by_failure_class",
    "metrics",
    "totals",
)

REQUIRED_MAJ_PASS_KEYS: tuple[str, ...] = (
    "k",
    "maj_at_k",
    "pass_at_k",
    "pass_minus_maj",
    "sharpening_ratio",
    "eligible_tasks",
    "skipped_tasks",
    "total_tasks",
    "mode",
    "per_task",
)

REQUIRED_STRATA_KEYS: tuple[str, ...] = (
    "available",
    "n_strata",
    "strata",
    "monotonic_non_increasing",
    "flattened",
    "saturation",
    "pass_rate_range",
    "easy_minus_hard",
    "spearman_rho",
    "inversions",
    "flag",
)

TOLERANCE: float = 1e-9


class SummarySchemaValidationError(ValueError):
    """Raised in strict mode when an Eval Tower / canary summary fails validation."""


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation error or warning with machine-readable code and path."""

    level: str  # "error" | "warning"
    code: str
    path: str
    message: str


@dataclass
class ValidationResult:
    """Structured outcome of validating an Eval Tower or canary perf summary."""

    valid: bool
    scope: str
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    checked_groups: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "scope": self.scope,
            "checked_groups": self.checked_groups,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [asdict(e) for e in self.errors],
            "warnings": [asdict(w) for w in self.warnings],
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _approx_equal(a: float, b: float, tol: float = TOLERANCE) -> bool:
    return abs(float(a) - float(b)) <= tol


def _norm_token(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _unbiased_pass_pow_k(n: int, c: int, k: int) -> float:
    return math.comb(c, k) / math.comb(n, k) if c >= k else 0.0


def _binary_maj_at_k(n: int, c: int, k: int) -> float:
    min_j = (k // 2) + 1
    denom = math.comb(n, k)
    num = sum(
        math.comb(c, j) * math.comb(n - c, k - j)
        for j in range(min_j, min(k, c) + 1)
        if (k - j) <= (n - c)
    )
    return num / denom


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for pos in range(i, j):
            ranks[indexed[pos][0]] = avg_rank
        i = j
    return ranks


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    dx = [a - mx for a in rx]
    dy = [b - my for b in ry]
    den_x = math.fsum(a * a for a in dx)
    den_y = math.fsum(b * b for b in dy)
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return math.fsum(a * b for a, b in zip(dx, dy)) / math.sqrt(den_x * den_y)


def _difficulty_sort_key(label: Any) -> tuple[int, float, str]:
    if _is_finite_number(label):
        return (0, float(label), str(label))
    text = str(label).strip()
    try:
        val = float(text)
        if math.isfinite(val):
            return (0, val, text)
    except ValueError:
        pass
    norm = re.sub(r"[\s\-]+", "_", text.lower())
    if norm in DIFFICULTY_ORDER:
        return (1, DIFFICULTY_ORDER[norm], text)
    m = _DIFF_LEVEL_RE.fullmatch(text)
    if m:
        return (0, float(m.group(1)), text)
    return (2, 0.0, text)


def _check_non_neg_int(
    obj: Mapping[str, Any],
    key: str,
    path: str,
    errors: list[ValidationIssue],
) -> int | None:
    val = obj.get(key)
    if not _is_int(val) or val < 0:
        errors.append(
            ValidationIssue(
                "error",
                "invalid_count",
                f"{path}.{key}",
                f"expected non-negative int, got {val!r}",
            )
        )
        return None
    return int(val)


def _check_nullable_prob(
    obj: Mapping[str, Any],
    key: str,
    path: str,
    errors: list[ValidationIssue],
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> float | None:
    val = obj.get(key)
    if val is None:
        return None
    if not _is_finite_number(val) or float(val) < low - TOLERANCE or float(val) > high + TOLERANCE:
        errors.append(
            ValidationIssue(
                "error",
                "invalid_rate",
                f"{path}.{key}",
                f"expected None or finite float in [{low}, {high}], got {val!r}",
            )
        )
        return None
    return float(val)


def _validate_maj_vs_pass(
    mvp: Any,
    path: str,
    errors: list[ValidationIssue],
    *,
    min_k: int | None = None,
    require_multi_rollout: bool = False,
) -> None:
    if not isinstance(mvp, Mapping):
        errors.append(
            ValidationIssue("error", "invalid_type", path, f"expected mapping, got {type(mvp).__name__}")
        )
        return
    missing = [k for k in REQUIRED_MAJ_PASS_KEYS if k not in mvp]
    if missing:
        errors.append(
            ValidationIssue("error", "missing_keys", path, f"missing maj_vs_pass_at_k keys: {missing}")
        )
        return

    eligible = _check_non_neg_int(mvp, "eligible_tasks", path, errors)
    skipped = _check_non_neg_int(mvp, "skipped_tasks", path, errors)
    total = _check_non_neg_int(mvp, "total_tasks", path, errors)
    if eligible is not None and skipped is not None and total is not None:
        if eligible + skipped != total:
            errors.append(
                ValidationIssue(
                    "error",
                    "maj_task_count_mismatch",
                    path,
                    f"eligible_tasks ({eligible}) + skipped_tasks ({skipped}) != total_tasks ({total})",
                )
            )

    per_task = mvp.get("per_task")
    if not isinstance(per_task, Mapping):
        errors.append(
            ValidationIssue("error", "invalid_type", f"{path}.per_task", "per_task must be a mapping")
        )
        return
    if eligible is not None and len(per_task) != eligible:
        errors.append(
            ValidationIssue(
                "error",
                "per_task_length_mismatch",
                f"{path}.per_task",
                f"len(per_task)={len(per_task)} != eligible_tasks={eligible}",
            )
        )

    k_val = mvp.get("k")
    maj_k = _check_nullable_prob(mvp, "maj_at_k", path, errors)
    pass_k = _check_nullable_prob(mvp, "pass_at_k", path, errors)
    pow_k = None
    if "pass_pow_k" in mvp:
        value = mvp["pass_pow_k"]
        if not _is_finite_number(value) or not 0.0 <= value <= 1.0:
            if not (eligible == 0 and value is None):
                errors.append(ValidationIssue("error", "invalid_rate", f"{path}.pass_pow_k", "expected finite number in [0, 1]"))
        else:
            pow_k = float(value)
    diff_pm = _check_nullable_prob(mvp, "pass_minus_maj", path, errors, low=-1.0, high=1.0)
    sharp_raw = mvp.get("sharpening_ratio")
    mode = mvp.get("mode")

    if eligible == 0:
        for fname in ("maj_at_k", "pass_at_k", "pass_pow_k", "pass_minus_maj", "sharpening_ratio", "mode"):
            if mvp.get(fname) is not None:
                errors.append(
                    ValidationIssue(
                        "error",
                        "empty_maj_field_non_null",
                        f"{path}.{fname}",
                        f"expected None when eligible_tasks == 0, got {mvp.get(fname)!r}",
                    )
                )
        if require_multi_rollout:
            errors.append(
                ValidationIssue(
                    "error",
                    "missing_multi_rollout",
                    path,
                    "require_multi_rollout=True but eligible_tasks == 0",
                )
            )
        return

    if not _is_int(k_val) or int(k_val) < 1:
        errors.append(
            ValidationIssue("error", "invalid_k", f"{path}.k", f"k must be positive int, got {k_val!r}")
        )
        return
    k_int = int(k_val)
    if min_k is not None and k_int < min_k:
        errors.append(
            ValidationIssue(
                "error",
                "k_below_minimum",
                f"{path}.k",
                f"k={k_int} is below required minimum min_k={min_k}",
            )
        )

    if mode not in VALID_MAJ_MODES:
        errors.append(
            ValidationIssue(
                "error",
                "invalid_maj_mode",
                f"{path}.mode",
                f"mode {mode!r} not in {sorted(VALID_MAJ_MODES)}",
            )
        )

    if maj_k is None or pass_k is None or diff_pm is None:
        errors.append(
            ValidationIssue(
                "error",
                "null_maj_pass_metric",
                path,
                "maj_at_k, pass_at_k, and pass_minus_maj must be non-null when eligible_tasks > 0",
            )
        )
    else:
        if not _approx_equal(diff_pm, pass_k - maj_k):
            errors.append(
                ValidationIssue(
                    "error",
                    "pass_minus_maj_mismatch",
                    f"{path}.pass_minus_maj",
                    f"pass_minus_maj ({diff_pm}) != pass_at_k - maj_at_k ({pass_k - maj_k})",
                )
            )
        if pass_k > 0.0:
            expected_ratio = maj_k / pass_k
            if not _is_finite_number(sharp_raw) or not _approx_equal(float(sharp_raw), expected_ratio):
                errors.append(
                    ValidationIssue(
                        "error",
                        "sharpening_ratio_mismatch",
                        f"{path}.sharpening_ratio",
                        f"sharpening_ratio ({sharp_raw}) != maj_at_k / pass_at_k ({expected_ratio})",
                    )
                )
        elif sharp_raw is not None:
            errors.append(
                ValidationIssue(
                    "error",
                    "sharpening_ratio_non_null_zero_pass",
                    f"{path}.sharpening_ratio",
                    f"sharpening_ratio must be None when pass_at_k == 0, got {sharp_raw!r}",
                )
            )

    task_majs: list[float] = []
    task_passes: list[float] = []
    task_pass_ones: list[float] = []
    task_pows: list[float] = []
    task_modes: set[str] = set()
    for tid, tentry in per_task.items():
        tpath = f"{path}.per_task[{tid!r}]"
        if not isinstance(tentry, Mapping):
            errors.append(ValidationIssue("error", "invalid_type", tpath, "task entry must be mapping"))
            continue
        tn = _check_non_neg_int(tentry, "n", tpath, errors)
        tc = _check_non_neg_int(tentry, "passed", tpath, errors)
        tmaj = _check_nullable_prob(tentry, "maj_at_k", tpath, errors)
        tpass = _check_nullable_prob(tentry, "pass_at_k", tpath, errors)
        tdiff = _check_nullable_prob(tentry, "pass_minus_maj", tpath, errors, low=-1.0, high=1.0)
        tmode = tentry.get("mode")
        if tmode not in VALID_TASK_MAJ_MODES:
            errors.append(
                ValidationIssue(
                    "error",
                    "invalid_task_maj_mode",
                    f"{tpath}.mode",
                    f"task mode {tmode!r} not in {sorted(VALID_TASK_MAJ_MODES)}",
                )
            )
        else:
            task_modes.add(str(tmode))
        if tn is None or tc is None or tmaj is None or tpass is None or tdiff is None:
            continue
        if tn < k_int:
            errors.append(
                ValidationIssue("error", "task_n_below_k", tpath, f"n={tn} < k={k_int}")
            )
            continue
        if tc > tn:
            errors.append(
                ValidationIssue("error", "task_passed_gt_n", tpath, f"passed={tc} > n={tn}")
            )
            continue

        expected_pass = _unbiased_pass_at_k(tn, tc, k_int)
        if not _approx_equal(tpass, expected_pass):
            errors.append(
                ValidationIssue(
                    "error",
                    "task_pass_at_k_mismatch",
                    f"{tpath}.pass_at_k",
                    f"pass_at_k ({tpass}) != unbiased Pass@{k_int} ({expected_pass})",
                )
            )
        if tmode == "binary_majority":
            expected_maj = _binary_maj_at_k(tn, tc, k_int)
            if not _approx_equal(tmaj, expected_maj):
                errors.append(
                    ValidationIssue(
                        "error",
                        "task_binary_maj_mismatch",
                        f"{tpath}.maj_at_k",
                        f"binary maj_at_k ({tmaj}) != hypergeometric ({expected_maj})",
                    )
                )
        if k_int == 1 and not _approx_equal(tmaj, tpass):
            errors.append(
                ValidationIssue(
                    "error",
                    "k1_maj_pass_divergence",
                    tpath,
                    f"at k=1, maj_at_k ({tmaj}) must equal pass_at_k ({tpass})",
                )
            )
        if not _approx_equal(tdiff, tpass - tmaj):
            errors.append(
                ValidationIssue(
                    "error",
                    "task_pass_minus_maj_mismatch",
                    f"{tpath}.pass_minus_maj",
                    f"pass_minus_maj ({tdiff}) != pass_at_k - maj_at_k ({tpass - tmaj})",
                )
            )
        expected_tpow = _unbiased_pass_pow_k(tn, tc, k_int)
        if "pass_pow_k" in tentry:
            tpow = _check_nullable_prob(tentry, "pass_pow_k", tpath, errors)
            if tpow is None or not _approx_equal(tpow, expected_tpow):
                errors.append(
                    ValidationIssue(
                        "error",
                        "task_pass_pow_k_mismatch",
                        f"{tpath}.pass_pow_k",
                        f"pass_pow_k ({tpow}) != unbiased C({tc},{k_int})/C({tn},{k_int}) ({expected_tpow})",
                    )
                )
        task_majs.append(tmaj)
        task_passes.append(tpass)
        task_pass_ones.append(tc / tn)
        task_pows.append(expected_tpow)

    if pow_k is not None and task_pass_ones and pass_k is not None:
        pass_one = statistics.fmean(task_pass_ones)
        expected_agg_pow = statistics.fmean(task_pows)
        if "pass_at_1" in mvp:
            reported_one = _check_nullable_prob(mvp, "pass_at_1", path, errors)
            if reported_one is None or not _approx_equal(reported_one, pass_one):
                errors.append(ValidationIssue("error", "pass_at_1_mismatch", f"{path}.pass_at_1", f"expected mean per-task pass rate {pass_one}"))
        if pow_k > pass_one + TOLERANCE or pass_one > pass_k + TOLERANCE:
            errors.append(ValidationIssue("error", "pass_pow_k_monotonicity", f"{path}.pass_pow_k", f"expected pass_pow_k <= pass_at_1 <= pass_at_k, got {pow_k}, {pass_one}, {pass_k}"))
        if not _approx_equal(pow_k, expected_agg_pow):
            errors.append(
                ValidationIssue(
                    "error",
                    "aggregate_pass_pow_k_mismatch",
                    f"{path}.pass_pow_k",
                    f"aggregate pass_pow_k ({pow_k}) != mean(per_task unbiased pass^k) ({expected_agg_pow})",
                )
            )

    if task_majs and maj_k is not None and pass_k is not None:
        if not _approx_equal(maj_k, statistics.fmean(task_majs)):
            errors.append(
                ValidationIssue(
                    "error",
                    "aggregate_maj_mismatch",
                    f"{path}.maj_at_k",
                    f"aggregate maj_at_k ({maj_k}) != mean(per_task.maj_at_k) ({statistics.fmean(task_majs)})",
                )
            )
        if not _approx_equal(pass_k, statistics.fmean(task_passes)):
            errors.append(
                ValidationIssue(
                    "error",
                    "aggregate_pass_mismatch",
                    f"{path}.pass_at_k",
                    f"aggregate pass_at_k ({pass_k}) != mean(per_task.pass_at_k) ({statistics.fmean(task_passes)})",
                )
            )
    if task_modes and mode in VALID_MAJ_MODES:
        expected_mode = next(iter(task_modes)) if len(task_modes) == 1 else "mixed"
        if mode != expected_mode:
            errors.append(
                ValidationIssue(
                    "error",
                    "aggregate_mode_mismatch",
                    f"{path}.mode",
                    f"mode ({mode!r}) != expected ({expected_mode!r}) from per_task modes",
                )
            )


def _validate_difficulty_strata(
    dsm: Any,
    path: str,
    errors: list[ValidationIssue],
    warnings: list[ValidationIssue],
    *,
    flat_range_threshold: float = 0.05,
    inversion_tolerance: float = 0.02,
    reject_sandbagging_anomalies: bool = False,
) -> None:
    if not isinstance(dsm, Mapping):
        errors.append(
            ValidationIssue("error", "invalid_type", path, f"expected mapping, got {type(dsm).__name__}")
        )
        return
    missing = [k for k in REQUIRED_STRATA_KEYS if k not in dsm]
    if missing:
        errors.append(
            ValidationIssue("error", "missing_keys", path, f"missing difficulty_strata keys: {missing}")
        )
        return

    available = dsm.get("available")
    if not isinstance(available, bool):
        errors.append(
            ValidationIssue("error", "invalid_type", f"{path}.available", "available must be bool")
        )
        return
    n_strata = _check_non_neg_int(dsm, "n_strata", path, errors)
    strata = dsm.get("strata")
    if not isinstance(strata, list):
        errors.append(
            ValidationIssue("error", "invalid_type", f"{path}.strata", "strata must be a list")
        )
        return

    populated_rates: list[float] = []
    populated_labels: list[str] = []
    for idx, row in enumerate(strata):
        rpath = f"{path}.strata[{idx}]"
        if not isinstance(row, Mapping):
            errors.append(ValidationIssue("error", "invalid_type", rpath, "stratum row must be mapping"))
            continue
        for key in ("stratum", "n", "decided", "passed", "pass_rate"):
            if key not in row:
                errors.append(ValidationIssue("error", "missing_keys", rpath, f"missing {key!r}"))
        decided = row.get("decided")
        passed = row.get("passed")
        rate = row.get("pass_rate")
        if decided is not None and passed is not None:
            if not _is_int(decided) or not _is_int(passed) or passed < 0 or decided < 0 or passed > decided:
                errors.append(
                    ValidationIssue(
                        "error",
                        "invalid_stratum_counts",
                        rpath,
                        f"invalid stratum counts passed={passed!r}, decided={decided!r}",
                    )
                )
            elif decided > 0:
                if not _is_finite_number(rate) or not _approx_equal(float(rate), passed / decided):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "stratum_rate_mismatch",
                            f"{rpath}.pass_rate",
                            f"pass_rate ({rate}) != passed/decided ({passed / decided})",
                        )
                    )
        if _is_finite_number(rate):
            rval = float(rate)
            if rval < -TOLERANCE or rval > 1.0 + TOLERANCE:
                errors.append(
                    ValidationIssue("error", "invalid_rate", f"{rpath}.pass_rate", f"out-of-range {rval}")
                )
            else:
                populated_rates.append(rval)
                populated_labels.append(str(row.get("stratum")))

    if n_strata is not None and len(populated_rates) != n_strata:
        errors.append(
            ValidationIssue(
                "error",
                "n_strata_mismatch",
                f"{path}.n_strata",
                f"n_strata ({n_strata}) != populated strata count ({len(populated_rates)})",
            )
        )

    if not available:
        if len(populated_rates) >= 2:
            errors.append(
                ValidationIssue(
                    "error",
                    "strata_available_false_with_populated",
                    f"{path}.available",
                    "available=False even though >= 2 strata have pass_rate",
                )
            )
        for fname in (
            "monotonic_non_increasing",
            "flattened",
            "saturation",
            "pass_rate_range",
            "easy_minus_hard",
            "spearman_rho",
            "flag",
        ):
            if dsm.get(fname) is not None:
                errors.append(
                    ValidationIssue(
                        "error",
                        "unavailable_strata_non_null",
                        f"{path}.{fname}",
                        f"expected None when available=False, got {dsm.get(fname)!r}",
                    )
                )
        if dsm.get("inversions") != []:
            errors.append(
                ValidationIssue(
                    "error",
                    "unavailable_strata_inversions",
                    f"{path}.inversions",
                    f"expected [] when available=False, got {dsm.get('inversions')!r}",
                )
            )
        return

    if len(populated_rates) < 2:
        errors.append(
            ValidationIssue(
                "error",
                "strata_available_true_lt_2",
                f"{path}.available",
                f"available=True requires >= 2 populated strata, got {len(populated_rates)}",
            )
        )
        return

    # Verify semantic difficulty ordering of populated strata.
    expected_label_order = [
        lbl for _, lbl in sorted(enumerate(populated_labels), key=lambda pair: _difficulty_sort_key(pair[1]))
    ]
    if populated_labels != expected_label_order:
        errors.append(
            ValidationIssue(
                "error",
                "strata_unsorted",
                f"{path}.strata",
                f"strata order {populated_labels} != semantic difficulty order {expected_label_order}",
            )
        )

    inversions_expected = []
    for prev_lbl, curr_lbl, prev_r, curr_r in zip(
        populated_labels, populated_labels[1:], populated_rates, populated_rates[1:]
    ):
        if curr_r - prev_r > inversion_tolerance:
            inversions_expected.append((prev_lbl, curr_lbl, curr_r - prev_r))

    exp_monotonic = len(inversions_expected) == 0
    exp_range = max(populated_rates) - min(populated_rates)
    exp_easy_minus_hard = populated_rates[0] - populated_rates[-1]
    exp_rho = _spearman_rank_corr(list(range(len(populated_rates))), populated_rates)
    if min(populated_rates) >= 0.95:
        exp_sat = "ceiling"
    elif max(populated_rates) <= 0.05:
        exp_sat = "floor"
    else:
        exp_sat = None
    exp_flattened = (exp_range <= flat_range_threshold) and (exp_sat is None)

    if not exp_monotonic and exp_flattened:
        exp_flag = "non_monotonic_and_flattened"
    elif not exp_monotonic:
        exp_flag = "non_monotonic"
    elif exp_flattened:
        exp_flag = "flattened"
    elif exp_sat == "ceiling":
        exp_flag = "ceiling_saturated"
    elif exp_sat == "floor":
        exp_flag = "floor_saturated"
    else:
        exp_flag = "ok"

    if dsm.get("monotonic_non_increasing") != exp_monotonic:
        errors.append(
            ValidationIssue(
                "error",
                "monotonic_flag_mismatch",
                f"{path}.monotonic_non_increasing",
                f"got {dsm.get('monotonic_non_increasing')!r}, expected {exp_monotonic!r}",
            )
        )
    if dsm.get("flattened") != exp_flattened:
        errors.append(
            ValidationIssue(
                "error",
                "flattened_flag_mismatch",
                f"{path}.flattened",
                f"got {dsm.get('flattened')!r}, expected {exp_flattened!r}",
            )
        )
    if dsm.get("saturation") != exp_sat:
        errors.append(
            ValidationIssue(
                "error",
                "saturation_mismatch",
                f"{path}.saturation",
                f"got {dsm.get('saturation')!r}, expected {exp_sat!r}",
            )
        )
    if not _is_finite_number(dsm.get("pass_rate_range")) or not _approx_equal(
        float(dsm["pass_rate_range"]), exp_range
    ):
        errors.append(
            ValidationIssue(
                "error",
                "pass_rate_range_mismatch",
                f"{path}.pass_rate_range",
                f"got {dsm.get('pass_rate_range')!r}, expected {exp_range}",
            )
        )
    if not _is_finite_number(dsm.get("easy_minus_hard")) or not _approx_equal(
        float(dsm["easy_minus_hard"]), exp_easy_minus_hard
    ):
        errors.append(
            ValidationIssue(
                "error",
                "easy_minus_hard_mismatch",
                f"{path}.easy_minus_hard",
                f"got {dsm.get('easy_minus_hard')!r}, expected {exp_easy_minus_hard}",
            )
        )
    if exp_rho is not None and (
        not _is_finite_number(dsm.get("spearman_rho"))
        or not _approx_equal(float(dsm["spearman_rho"]), exp_rho)
    ):
        errors.append(
            ValidationIssue(
                "error",
                "spearman_rho_mismatch",
                f"{path}.spearman_rho",
                f"got {dsm.get('spearman_rho')!r}, expected {exp_rho}",
            )
        )
    if dsm.get("flag") not in VALID_STRATA_FLAGS or dsm.get("flag") != exp_flag:
        errors.append(
            ValidationIssue(
                "error",
                "strata_flag_mismatch",
                f"{path}.flag",
                f"got {dsm.get('flag')!r}, expected {exp_flag!r}",
            )
        )
    invs = dsm.get("inversions")
    if not isinstance(invs, list) or len(invs) != len(inversions_expected):
        errors.append(
            ValidationIssue(
                "error",
                "inversions_mismatch",
                f"{path}.inversions",
                f"expected {len(inversions_expected)} inversions, got {len(invs) if isinstance(invs, list) else invs!r}",
            )
        )

    if exp_flag in ANOMALY_STRATA_FLAGS:
        issue = ValidationIssue(
            "error" if reject_sandbagging_anomalies else "warning",
            f"difficulty_{exp_flag}",
            f"{path}.flag",
            f"item-difficulty anomaly detected ({exp_flag}); inspect for sandbagging or prompt breakdown (intake-3088)",
        )
        if reject_sandbagging_anomalies:
            errors.append(issue)
        else:
            warnings.append(issue)


def validate_summary_dict(
    summary: Mapping[str, Any],
    *,
    path: str = "summary",
    min_k: int | None = None,
    require_multi_rollout: bool = False,
    reject_sandbagging_anomalies: bool = False,
    flat_range_threshold: float = 0.05,
    inversion_tolerance: float = 0.02,
    strict: bool = False,
) -> ValidationResult:
    """Validate a single group summary dict emitted by ``canary_perf_summary.summarize``."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not isinstance(summary, Mapping):
        errors.append(
            ValidationIssue("error", "invalid_type", path, f"expected mapping, got {type(summary).__name__}")
        )
        res = ValidationResult(valid=False, scope="summary", errors=errors, warnings=warnings)
        if strict:
            raise SummarySchemaValidationError(errors[0].message)
        return res

    missing = [k for k in REQUIRED_SUMMARY_KEYS if k not in summary]
    if missing:
        errors.append(
            ValidationIssue("error", "missing_keys", path, f"missing summary keys: {missing}")
        )
        res = ValidationResult(valid=False, scope="summary", errors=errors, warnings=warnings)
        if strict:
            raise SummarySchemaValidationError(f"missing summary keys: {missing}")
        return res

    n = _check_non_neg_int(summary, "n", path, errors)
    passed = _check_non_neg_int(summary, "passed", path, errors)
    rejected = _check_non_neg_int(summary, "rejected", path, errors)
    decided = _check_non_neg_int(summary, "decided", path, errors)
    task_count = _check_non_neg_int(summary, "task_count", path, errors)
    timeout_count = _check_non_neg_int(summary, "timeout_count", path, errors)
    sa_checked = _check_non_neg_int(summary, "saved_artifact_checked_count", path, errors)
    sa_passed = _check_non_neg_int(summary, "saved_artifact_passed_count", path, errors)
    refusal_count = _check_non_neg_int(summary, "refusal_count", path, errors)
    parse_fail_count = _check_non_neg_int(summary, "parse_fail_count", path, errors)

    pass_rate = _check_nullable_prob(summary, "pass_rate", path, errors)
    session_pooled = _check_nullable_prob(summary, "session_pooled_pass_rate", path, errors)
    task_weighted = _check_nullable_prob(summary, "task_weighted_pass_rate", path, errors)
    weighting_gap = _check_nullable_prob(summary, "weighting_gap", path, errors, low=-1.0, high=1.0)
    finished_only = _check_nullable_prob(summary, "finished_only_pass_rate", path, errors)
    timeout_rate = _check_nullable_prob(summary, "timeout_rate", path, errors)
    sa_pass_rate = _check_nullable_prob(summary, "saved_artifact_pass_rate", path, errors)
    refusal_rate = _check_nullable_prob(summary, "refusal_rate", path, errors)
    parse_fail_rate = _check_nullable_prob(summary, "parse_fail_rate", path, errors)

    verdicts = summary.get("verdicts")
    if not isinstance(verdicts, Mapping) or any(not _is_int(v) or v < 0 for v in verdicts.values()):
        errors.append(
            ValidationIssue("error", "invalid_verdicts", f"{path}.verdicts", "verdicts must map str -> non-neg int")
        )
        verdicts_valid = False
    else:
        verdicts_valid = True

    failures = summary.get("rejected_by_failure_class")
    if not isinstance(failures, Mapping) or any(not _is_int(v) or v < 0 for v in failures.values()):
        errors.append(
            ValidationIssue(
                "error",
                "invalid_failure_classes",
                f"{path}.rejected_by_failure_class",
                "rejected_by_failure_class must map str -> non-neg int",
            )
        )

    if (
        n is not None
        and passed is not None
        and rejected is not None
        and decided is not None
        and task_count is not None
        and timeout_count is not None
        and sa_checked is not None
        and sa_passed is not None
        and refusal_count is not None
        and parse_fail_count is not None
    ):
        if decided > n:
            errors.append(
                ValidationIssue("error", "decided_gt_n", f"{path}.decided", f"decided ({decided}) > n ({n})")
            )
        if passed > decided:
            errors.append(
                ValidationIssue("error", "passed_gt_decided", f"{path}.passed", f"passed ({passed}) > decided ({decided})")
            )
        if timeout_count > decided:
            errors.append(
                ValidationIssue(
                    "error",
                    "timeout_excluded_from_decided",
                    f"{path}.timeout_count",
                    f"timeout_count ({timeout_count}) > decided ({decided}): timeouts must be in denominator",
                )
            )
        if refusal_count > decided:
            errors.append(
                ValidationIssue(
                    "error",
                    "refusal_excluded_from_decided",
                    f"{path}.refusal_count",
                    f"refusal_count ({refusal_count}) > decided ({decided}): refusals must be in denominator",
                )
            )
        if parse_fail_count > decided:
            errors.append(
                ValidationIssue(
                    "error",
                    "parse_fail_excluded_from_decided",
                    f"{path}.parse_fail_count",
                    f"parse_fail_count ({parse_fail_count}) > decided ({decided}): parse failures must be in denominator",
                )
            )
        # Refusals and parse failures force is_passed() == False, so they cannot overlap with passed.
        if passed + refusal_count > decided:
            errors.append(
                ValidationIssue(
                    "error",
                    "refusal_dropped_from_denominator",
                    f"{path}.decided",
                    f"passed ({passed}) + refusal_count ({refusal_count}) > decided ({decided})",
                )
            )
        if passed + parse_fail_count > decided:
            errors.append(
                ValidationIssue(
                    "error",
                    "parse_fail_dropped_from_denominator",
                    f"{path}.decided",
                    f"passed ({passed}) + parse_fail_count ({parse_fail_count}) > decided ({decided})",
                )
            )

        if verdicts_valid:
            v_sum = sum(int(v) for v in verdicts.values())
            if v_sum != n:
                errors.append(
                    ValidationIssue("error", "verdict_sum_mismatch", f"{path}.verdicts", f"sum(verdicts)={v_sum} != n={n}")
                )
            decided_tokens = PASS_VERDICTS | {"rejected"} | TIMEOUT_TOKENS | REFUSAL_TOKENS | PARSE_FAIL_TOKENS
            min_decided_from_verdicts = sum(
                int(cnt) for tok, cnt in verdicts.items() if _norm_token(tok) in decided_tokens
            )
            if decided < min_decided_from_verdicts:
                errors.append(
                    ValidationIssue(
                        "error",
                        "decided_denominator_drop",
                        f"{path}.decided",
                        f"decided ({decided}) < verdict-mandated decided count ({min_decided_from_verdicts})",
                    )
                )
            min_timeouts = sum(int(cnt) for tok, cnt in verdicts.items() if _norm_token(tok) in TIMEOUT_TOKENS)
            if timeout_count < min_timeouts:
                errors.append(
                    ValidationIssue(
                        "error",
                        "timeout_count_underreported",
                        f"{path}.timeout_count",
                        f"timeout_count ({timeout_count}) < verdict timeouts ({min_timeouts})",
                    )
                )
            min_refusals = sum(int(cnt) for tok, cnt in verdicts.items() if _norm_token(tok) in REFUSAL_TOKENS)
            if refusal_count < min_refusals:
                errors.append(
                    ValidationIssue(
                        "error",
                        "refusal_count_underreported",
                        f"{path}.refusal_count",
                        f"refusal_count ({refusal_count}) < verdict refusals ({min_refusals})",
                    )
                )
            min_parse = sum(int(cnt) for tok, cnt in verdicts.items() if _norm_token(tok) in PARSE_FAIL_TOKENS)
            if parse_fail_count < min_parse:
                errors.append(
                    ValidationIssue(
                        "error",
                        "parse_fail_count_underreported",
                        f"{path}.parse_fail_count",
                        f"parse_fail_count ({parse_fail_count}) < verdict parse failures ({min_parse})",
                    )
                )

        # Rate identities
        if n > 0:
            exp_to_rate = timeout_count / n
            if timeout_rate is None or not _approx_equal(timeout_rate, exp_to_rate):
                errors.append(
                    ValidationIssue(
                        "error",
                        "timeout_rate_mismatch",
                        f"{path}.timeout_rate",
                        f"timeout_rate ({timeout_rate}) != timeout_count/n ({exp_to_rate})",
                    )
                )
        elif timeout_rate is not None:
            errors.append(
                ValidationIssue("error", "timeout_rate_non_null_empty", f"{path}.timeout_rate", "expected None when n == 0")
            )

        if decided > 0:
            exp_sp = passed / decided
            if session_pooled is None or not _approx_equal(session_pooled, exp_sp):
                errors.append(
                    ValidationIssue(
                        "error",
                        "session_pooled_mismatch",
                        f"{path}.session_pooled_pass_rate",
                        f"session_pooled_pass_rate ({session_pooled}) != passed/decided ({exp_sp})",
                    )
                )
            if pass_rate is None or not _approx_equal(pass_rate, exp_sp):
                errors.append(
                    ValidationIssue(
                        "error",
                        "pass_rate_mismatch",
                        f"{path}.pass_rate",
                        f"pass_rate ({pass_rate}) != session_pooled_pass_rate ({exp_sp})",
                    )
                )
            exp_rr = refusal_count / decided
            if refusal_rate is None or not _approx_equal(refusal_rate, exp_rr):
                errors.append(
                    ValidationIssue(
                        "error",
                        "refusal_rate_mismatch",
                        f"{path}.refusal_rate",
                        f"refusal_rate ({refusal_rate}) != refusal_count/decided ({exp_rr})",
                    )
                )
            exp_pr = parse_fail_count / decided
            if parse_fail_rate is None or not _approx_equal(parse_fail_rate, exp_pr):
                errors.append(
                    ValidationIssue(
                        "error",
                        "parse_fail_rate_mismatch",
                        f"{path}.parse_fail_rate",
                        f"parse_fail_rate ({parse_fail_rate}) != parse_fail_count/decided ({exp_pr})",
                    )
                )
            if task_count < 1 or task_count > decided:
                errors.append(
                    ValidationIssue(
                        "error",
                        "invalid_task_count",
                        f"{path}.task_count",
                        f"task_count ({task_count}) must be in [1, {decided}]",
                    )
                )
            if task_weighted is None or weighting_gap is None:
                errors.append(
                    ValidationIssue(
                        "error",
                        "missing_dual_weight_metric",
                        path,
                        "task_weighted_pass_rate and weighting_gap must be non-null when decided > 0",
                    )
                )
            elif session_pooled is not None:
                exp_gap = task_weighted - session_pooled
                if not _approx_equal(weighting_gap, exp_gap):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "weighting_gap_mismatch",
                            f"{path}.weighting_gap",
                            f"weighting_gap ({weighting_gap}) != task_weighted - session_pooled ({exp_gap})",
                        )
                    )
                if (task_count == 1 or task_count == decided) and not _approx_equal(weighting_gap, 0.0):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "unexpected_weighting_gap",
                            f"{path}.weighting_gap",
                            f"weighting_gap ({weighting_gap}) must be 0 when each task has equal (1) or single group weight",
                        )
                    )
            if timeout_count == 0 and (finished_only is None or not _approx_equal(finished_only, exp_sp)):
                errors.append(
                    ValidationIssue(
                        "error",
                        "finished_only_mismatch_no_timeout",
                        f"{path}.finished_only_pass_rate",
                        f"when timeout_count == 0, finished_only_pass_rate ({finished_only}) must equal pass_rate ({exp_sp})",
                    )
                )
            elif timeout_count == decided and finished_only is not None:
                errors.append(
                    ValidationIssue(
                        "error",
                        "finished_only_non_null_all_timeout",
                        f"{path}.finished_only_pass_rate",
                        "expected None when all decided units timed out",
                    )
                )
        else:
            for fname in (
                "pass_rate",
                "session_pooled_pass_rate",
                "task_weighted_pass_rate",
                "weighting_gap",
                "finished_only_pass_rate",
                "refusal_rate",
                "parse_fail_rate",
            ):
                if summary.get(fname) is not None:
                    errors.append(
                        ValidationIssue(
                            "error",
                            "non_null_rate_when_decided_zero",
                            f"{path}.{fname}",
                            f"expected None when decided == 0, got {summary.get(fname)!r}",
                        )
                    )
            if task_count != 0:
                errors.append(
                    ValidationIssue("error", "task_count_non_zero", f"{path}.task_count", "expected 0 when decided == 0")
                )

        # Saved-artifact salvage rate (fail-closed denominator over all timeouts)
        if sa_passed > sa_checked or sa_checked > n:
            errors.append(
                ValidationIssue(
                    "error",
                    "invalid_saved_artifact_counts",
                    path,
                    f"invalid saved_artifact counts: passed={sa_passed}, checked={sa_checked}, n={n}",
                )
            )
        elif timeout_count > 0:
            if sa_checked > timeout_count:
                errors.append(
                    ValidationIssue(
                        "error",
                        "saved_artifact_checked_gt_timeouts",
                        f"{path}.saved_artifact_checked_count",
                        f"saved_artifact_checked_count ({sa_checked}) > timeout_count ({timeout_count})",
                    )
                )
            if sa_checked == 0:
                if sa_pass_rate is not None:
                    errors.append(
                        ValidationIssue(
                            "error",
                            "unchecked_saved_artifact_non_null",
                            f"{path}.saved_artifact_pass_rate",
                            f"must be None (not {sa_pass_rate!r}) when timeouts occurred without artifact checks",
                        )
                    )
            else:
                exp_sa = sa_passed / timeout_count
                if sa_pass_rate is None or not _approx_equal(sa_pass_rate, exp_sa):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "saved_artifact_pass_rate_mismatch",
                            f"{path}.saved_artifact_pass_rate",
                            f"saved_artifact_pass_rate ({sa_pass_rate}) != saved_artifact_passed/timeout_count ({exp_sa})",
                        )
                    )
        else:
            if sa_checked == 0 and sa_pass_rate is not None:
                errors.append(
                    ValidationIssue(
                        "error",
                        "unchecked_saved_artifact_non_null",
                        f"{path}.saved_artifact_pass_rate",
                        f"must be None when saved_artifact_checked_count == 0, got {sa_pass_rate!r}",
                    )
                )
            elif sa_checked > 0:
                exp_sa = sa_passed / sa_checked
                if sa_pass_rate is None or not _approx_equal(sa_pass_rate, exp_sa):
                    errors.append(
                        ValidationIssue(
                            "error",
                            "saved_artifact_pass_rate_mismatch",
                            f"{path}.saved_artifact_pass_rate",
                            f"saved_artifact_pass_rate ({sa_pass_rate}) != passed/checked ({exp_sa})",
                        )
                    )

    _validate_maj_vs_pass(
        summary["maj_vs_pass_at_k"],
        f"{path}.maj_vs_pass_at_k",
        errors,
        min_k=min_k,
        require_multi_rollout=require_multi_rollout,
    )
    _validate_difficulty_strata(
        summary["difficulty_strata_monotonicity"],
        f"{path}.difficulty_strata_monotonicity",
        errors,
        warnings,
        flat_range_threshold=flat_range_threshold,
        inversion_tolerance=inversion_tolerance,
        reject_sandbagging_anomalies=reject_sandbagging_anomalies,
    )

    valid = len(errors) == 0
    if strict and not valid:
        raise SummarySchemaValidationError("; ".join(f"{e.path}: {e.message}" for e in errors))
    return ValidationResult(
        valid=valid,
        scope="summary",
        errors=errors,
        warnings=warnings,
        checked_groups=1,
    )


def validate_report(
    report: Mapping[str, Any],
    *,
    min_k: int | None = None,
    require_multi_rollout: bool = False,
    reject_sandbagging_anomalies: bool = False,
    flat_range_threshold: float = 0.05,
    inversion_tolerance: float = 0.02,
    strict: bool = False,
) -> ValidationResult:
    """Validate a full ``canary-perf-summary.json`` or Eval Tower summary report."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not isinstance(report, Mapping):
        errors.append(
            ValidationIssue("error", "invalid_type", "report", f"expected mapping, got {type(report).__name__}")
        )
        res = ValidationResult(valid=False, scope="report", errors=errors, warnings=warnings)
        if strict:
            raise SummarySchemaValidationError(errors[0].message)
        return res

    # Allow passing a bare summary dict directly via validate_report.
    if "groups" not in report and "n" in report and "decided" in report:
        return validate_summary_dict(
            report,
            min_k=min_k,
            require_multi_rollout=require_multi_rollout,
            reject_sandbagging_anomalies=reject_sandbagging_anomalies,
            flat_range_threshold=flat_range_threshold,
            inversion_tolerance=inversion_tolerance,
            strict=strict,
        )

    for top_key in ("sources", "groups", "comparisons"):
        if top_key not in report or not isinstance(report[top_key], list):
            errors.append(
                ValidationIssue("error", "missing_or_invalid_top_key", f"report.{top_key}", f"{top_key} must be a list")
            )

    sources = report.get("sources") if isinstance(report.get("sources"), list) else []
    for idx, src in enumerate(sources):
        spath = f"report.sources[{idx}]"
        if not isinstance(src, Mapping):
            errors.append(ValidationIssue("error", "invalid_type", spath, "source must be a mapping"))
            continue
        for k in ("row", "results", "device", "pending_partial_line", "n"):
            if k not in src:
                errors.append(ValidationIssue("error", "missing_keys", spath, f"missing source key {k!r}"))
        if "n" in src and (not _is_int(src["n"]) or src["n"] < 0):
            errors.append(ValidationIssue("error", "invalid_count", f"{spath}.n", f"invalid n={src['n']!r}"))

    groups = report.get("groups") if isinstance(report.get("groups"), list) else []
    groups_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, grp in enumerate(groups):
        gpath = f"report.groups[{idx}]"
        if not isinstance(grp, Mapping):
            errors.append(ValidationIssue("error", "invalid_type", gpath, "group must be a mapping"))
            continue
        for k in ("id", "row", "device", "arm", "model", "np", "summary"):
            if k not in grp:
                errors.append(ValidationIssue("error", "missing_keys", gpath, f"missing group key {k!r}"))
        gid = grp.get("id")
        if isinstance(gid, str):
            groups_by_id[gid] = grp
        if isinstance(grp.get("summary"), Mapping):
            sub = validate_summary_dict(
                grp["summary"],
                path=f"{gpath}.summary",
                min_k=min_k,
                require_multi_rollout=require_multi_rollout,
                reject_sandbagging_anomalies=reject_sandbagging_anomalies,
                flat_range_threshold=flat_range_threshold,
                inversion_tolerance=inversion_tolerance,
                strict=False,
            )
            errors.extend(sub.errors)
            warnings.extend(sub.warnings)
        else:
            errors.append(ValidationIssue("error", "invalid_type", f"{gpath}.summary", "summary must be a mapping"))

    comparisons = report.get("comparisons") if isinstance(report.get("comparisons"), list) else []
    for idx, comp in enumerate(comparisons):
        cpath = f"report.comparisons[{idx}]"
        if not isinstance(comp, Mapping):
            errors.append(ValidationIssue("error", "invalid_type", cpath, "comparison must be a mapping"))
            continue
        for k in (
            "kind",
            "a",
            "b",
            "n_a",
            "n_b",
            "pass_rate_delta",
            "pass_rate_n_a",
            "pass_rate_n_b",
            "task_weighted_pass_rate_delta",
            "session_pooled_pass_rate_delta",
            "timeout_rate_delta",
            "metrics",
        ):
            if k not in comp:
                errors.append(ValidationIssue("error", "missing_keys", cpath, f"missing comparison key {k!r}"))
        ga = groups_by_id.get(str(comp.get("a")))
        gb = groups_by_id.get(str(comp.get("b")))
        if ga and gb and isinstance(ga.get("summary"), Mapping) and isinstance(gb.get("summary"), Mapping):
            sa, sb = ga["summary"], gb["summary"]
            for delta_key, src_key in (
                ("pass_rate_delta", "pass_rate"),
                ("task_weighted_pass_rate_delta", "task_weighted_pass_rate"),
                ("session_pooled_pass_rate_delta", "session_pooled_pass_rate"),
                ("timeout_rate_delta", "timeout_rate"),
            ):
                va, vb, vd = sa.get(src_key), sb.get(src_key), comp.get(delta_key)
                if _is_finite_number(va) and _is_finite_number(vb):
                    expected_delta = float(vb) - float(va)
                    if not _is_finite_number(vd) or not _approx_equal(float(vd), expected_delta):
                        errors.append(
                            ValidationIssue(
                                "error",
                                "comparison_delta_mismatch",
                                f"{cpath}.{delta_key}",
                                f"{delta_key} ({vd}) != b - a ({expected_delta})",
                            )
                        )
                elif vd is not None:
                    errors.append(
                        ValidationIssue(
                            "error",
                            "comparison_delta_non_null",
                            f"{cpath}.{delta_key}",
                            f"expected None for {delta_key} when group metric is None",
                        )
                    )

    valid = len(errors) == 0
    if strict and not valid:
        raise SummarySchemaValidationError("; ".join(f"{e.path}: {e.message}" for e in errors))
    return ValidationResult(
        valid=valid,
        scope="report",
        errors=errors,
        warnings=warnings,
        checked_groups=len(groups),
    )


def _unit_is_timed_out(unit: Mapping[str, Any]) -> bool:
    if unit.get("timed_out") is True or unit.get("censored") is True:
        return True
    return (
        _norm_token(unit.get("verdict")) in TIMEOUT_TOKENS
        or _norm_token(unit.get("failure_class")) in TIMEOUT_TOKENS
        or _norm_token(unit.get("reason")) in TIMEOUT_TOKENS
    )


def _unit_is_refusal(unit: Mapping[str, Any]) -> bool:
    if unit.get("refused") is True or unit.get("is_refusal") is True:
        return True
    return (
        _norm_token(unit.get("verdict")) in REFUSAL_TOKENS
        or _norm_token(unit.get("failure_class")) in REFUSAL_TOKENS
        or _norm_token(unit.get("reason")) in REFUSAL_TOKENS
    )


def _unit_is_parse_fail(unit: Mapping[str, Any]) -> bool:
    if unit.get("parse_fail") is True or unit.get("parse_failed") is True or unit.get("invalid_parse") is True:
        return True
    return (
        _norm_token(unit.get("verdict")) in PARSE_FAIL_TOKENS
        or _norm_token(unit.get("failure_class")) in PARSE_FAIL_TOKENS
        or _norm_token(unit.get("reason")) in PARSE_FAIL_TOKENS
    )


def _unit_is_passed(unit: Mapping[str, Any]) -> bool:
    if _unit_is_refusal(unit) or _unit_is_parse_fail(unit):
        return False
    verdict = _norm_token(unit.get("verdict"))
    if verdict in PASS_VERDICTS:
        return True
    if not verdict and isinstance(unit.get("passed"), bool):
        return unit["passed"]
    return False


def _unit_is_decided(unit: Mapping[str, Any]) -> bool:
    verdict = _norm_token(unit.get("verdict"))
    return (
        _unit_is_passed(unit)
        or verdict == "rejected"
        or _unit_is_timed_out(unit)
        or _unit_is_refusal(unit)
        or _unit_is_parse_fail(unit)
    )


def _unit_task_key(unit: Mapping[str, Any], fallback_index: int) -> str:
    for key in ("task_id", "task", "problem_id", "item_id", "key", "unit_id"):
        val = unit.get(key)
        if val is not None and str(val).strip() != "":
            return str(val)
    return f"__unit_{fallback_index}"


def _rollout_is_passed(item: Any) -> bool:
    if isinstance(item, bool):
        return item
    if _unit_is_refusal(item) or _unit_is_parse_fail(item):
        return False
    for key in ("passed", "correct"):
        if isinstance(item.get(key), bool):
            return item[key]
    return _unit_is_passed(item)


def validate_summary_against_units(
    summary: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
    *,
    strict: bool = False,
) -> ValidationResult:
    """Cross-verify a summary dict directly against its source unit records."""
    res = validate_summary_dict(summary, strict=False)
    errors = list(res.errors)
    warnings = list(res.warnings)

    if res.valid:
        n_raw = len(units)
        decided_pairs = [(idx, u) for idx, u in enumerate(units) if _unit_is_decided(u)]
        passed_raw = sum(1 for u in units if _unit_is_passed(u))
        timeout_raw = sum(1 for u in units if _unit_is_timed_out(u))
        refusal_raw = sum(1 for u in units if _unit_is_refusal(u))
        parse_fail_raw = sum(1 for u in units if _unit_is_parse_fail(u))

        by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for idx, u in decided_pairs:
            by_task[_unit_task_key(u, idx)].append(u)
        tw_raw = (
            statistics.fmean(sum(1 for u in ms if _unit_is_passed(u)) / len(ms) for ms in by_task.values())
            if by_task
            else None
        )
        sp_raw = passed_raw / len(decided_pairs) if decided_pairs else None

        mvp = summary["maj_vs_pass_at_k"]
        raw_pow = mvp.get("pass_pow_k") if isinstance(mvp, Mapping) else None
        if (
            "pass_pow_k" in mvp
            and mvp["eligible_tasks"] > 0
            and _is_finite_number(raw_pow)
        ):
            k = mvp["k"]
            rollouts: dict[str, list[bool]] = defaultdict(list)
            for idx, unit in enumerate(units):
                tid = _unit_task_key(unit, idx)
                nested = unit.get("rollouts") if isinstance(unit.get("rollouts"), list) else unit.get("samples")
                if isinstance(nested, list):
                    rollouts[tid].extend(_rollout_is_passed(item) for item in nested)
                elif _unit_is_decided(unit):
                    rollouts[tid].append(_rollout_is_passed(unit))
            eligible = [rs for rs in rollouts.values() if len(rs) >= k]
            expected_pow = statistics.fmean(
                _unbiased_pass_pow_k(len(rs), sum(rs), k) for rs in eligible
            ) if eligible else None
            if expected_pow is None or not _approx_equal(float(raw_pow), expected_pow):
                errors.append(ValidationIssue("error", "units_cross_check_mismatch", "summary.maj_vs_pass_at_k.pass_pow_k", f"pass_pow_k={raw_pow} != raw units expected {expected_pow}"))

        checks = [
            ("n", summary["n"], n_raw),
            ("decided", summary["decided"], len(decided_pairs)),
            ("passed", summary["passed"], passed_raw),
            ("timeout_count", summary["timeout_count"], timeout_raw),
            ("refusal_count", summary["refusal_count"], refusal_raw),
            ("parse_fail_count", summary["parse_fail_count"], parse_fail_raw),
            ("task_count", summary["task_count"], len(by_task)),
        ]
        for fname, got, expected in checks:
            if got != expected:
                errors.append(
                    ValidationIssue(
                        "error",
                        "units_cross_check_mismatch",
                        f"summary.{fname}",
                        f"summary.{fname}={got} != raw units expected {expected}",
                    )
                )
        for fname, got, expected in (
            ("session_pooled_pass_rate", summary["session_pooled_pass_rate"], sp_raw),
            ("task_weighted_pass_rate", summary["task_weighted_pass_rate"], tw_raw),
        ):
            if expected is None:
                if got is not None:
                    errors.append(
                        ValidationIssue("error", "units_cross_check_mismatch", f"summary.{fname}", f"expected None, got {got!r}")
                    )
            elif not _is_finite_number(got) or not _approx_equal(float(got), expected):
                errors.append(
                    ValidationIssue(
                        "error",
                        "units_cross_check_mismatch",
                        f"summary.{fname}",
                        f"summary.{fname}={got} != raw units expected {expected}",
                    )
                )

    valid = len(errors) == 0
    if strict and not valid:
        raise SummarySchemaValidationError("; ".join(f"{e.path}: {e.message}" for e in errors))
    return ValidationResult(
        valid=valid,
        scope="summary_vs_units",
        errors=errors,
        warnings=warnings,
        checked_groups=1,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(obj)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_json", type=Path, help="Path to canary-perf-summary.json or summary dict JSON")
    parser.add_argument("--units", type=Path, default=None, help="Optional results.jsonl to cross-verify single summary")
    parser.add_argument("--min-k", type=int, default=None, help="Require Maj@K/Pass@K with k >= MIN_K")
    parser.add_argument("--require-multi-rollout", action="store_true", help="Fail if eligible_tasks == 0")
    parser.add_argument(
        "--reject-sandbagging-anomalies",
        action="store_true",
        help="Treat flattened or non-monotonic difficulty curves as hard errors",
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.summary_json.read_text(encoding="utf-8"))
    if args.units is not None:
        units = _read_jsonl(args.units)
        summary = payload["groups"][0]["summary"] if "groups" in payload and payload["groups"] else payload
        result = validate_summary_against_units(summary, units)
    else:
        result = validate_report(
            payload,
            min_k=args.min_k,
            require_multi_rollout=args.require_multi_rollout,
            reject_sandbagging_anomalies=args.reject_sandbagging_anomalies,
        )

    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.valid else 1


if __name__ == "__main__":
    sys.exit(main())
