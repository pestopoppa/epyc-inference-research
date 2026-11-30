"""Fail-closed sample-census and truncation contamination guards for UFH-13.

Inspired by ``emit_results.py`` and ``emit_robustness.py`` (``intake-3155``): raw JSONL
evaluation logs can be silently contaminated by follow-up ``avg@k`` appends, duplicate
``(arm, item_id)`` writes, mismatched task counts across arms, missing arms, placeholder
rows, torn JSONL lines, or silent ``finish_reason == "length"`` truncation.

The guard runs before scoring and fails closed (raises ``ContaminationError``, a subclass
of ``IncompleteRun``) whenever any contamination is detected unless explicitly waived by
the caller's flags (``allow_incomplete`` for partial per-item coverage, ``allow_truncation``
for generation-length truncation). Even when waived, every anomaly is recorded in the
returned census/guard report and never hidden silently.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from .suite import Item

GUARD_SCHEMA = "ufh13-contamination-guard/v1"
DEFAULT_ARM_NAMES = ("A0", "A1", "A2")


class IncompleteRun(RuntimeError):
    """Raised when required (arm, item) records are missing from a scored run."""


class ContaminationError(IncompleteRun):
    """Fail-closed guard error for sample-census, arm, or truncation contamination."""

    def __init__(
        self,
        message: str,
        *,
        violations: Sequence[str] = (),
        census: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.violations = list(violations)
        self.census = census or {}


def is_truncated_record(row: dict[str, Any]) -> bool:
    """True when a record indicates generation length truncation."""
    if row.get("truncated") is True:
        return True
    finish = row.get("finish_reason")
    if finish is None:
        finish = row.get("finish")
    return isinstance(finish, str) and finish.strip().lower() == "length"


def is_placeholder_record(row: dict[str, Any]) -> bool:
    """True when a record is an explicit placeholder row (``emit_robustness.py`` pattern)."""
    return row.get("placeholder") is True


def _sample_index(row: dict[str, Any]) -> int:
    raw = row.get("sample", 0)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return -1
    return raw


def audit_contamination(
    items: Sequence[Item],
    records: Sequence[dict[str, Any]],
    *,
    expected_arms: Sequence[str] = DEFAULT_ARM_NAMES,
    fanout_arms: Sequence[str] = (),
    expected_samples_per_item: int = 1,
    file_audit: dict[str, Any] | None = None,
    max_truncation_rate: float = 0.0,
    allow_incomplete: bool = False,
    allow_truncation: bool = False,
    manifest_items: Sequence[str] | None = None,
    manifest_run_id: str | None = None,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Audit multi-arm records for sample-census, arm, and truncation contamination.

    Returns a JSON-serializable census/guard report. When ``fail_closed`` is True (default),
    raises ``ContaminationError`` on any unwaived violation.
    """
    violations: list[str] = []
    warnings: list[str] = []

    if not items:
        violations.append("empty_item_suite")

    all_expected_arms: list[str] = list(expected_arms)
    for arm in fanout_arms:
        if arm not in all_expected_arms:
            all_expected_arms.append(arm)

    expected_ids = {item.item_id for item in items}
    item_suite_by_id = {item.item_id: item.suite for item in items}
    expected_by_suite = dict(Counter(item.suite for item in items))
    n_expected = len(items)

    # 1. File-level JSONL truncation / corruption audit (from read_records_with_audit).
    torn_lines = 0
    torn_line_numbers: list[int] = []
    malformed_lines = 0
    schema_mismatch_lines = 0
    if file_audit is not None:
        torn_lines = int(file_audit.get("torn_line_count", 0))
        torn_line_numbers = list(file_audit.get("torn_line_numbers") or [])
        malformed_lines = int(file_audit.get("malformed_line_count", 0))
        schema_mismatch_lines = int(file_audit.get("schema_mismatch_count", 0))
        if torn_lines > 0:
            violations.append(f"torn_jsonl_lines:{torn_lines}")
        if malformed_lines > 0:
            violations.append(f"malformed_jsonl_lines:{malformed_lines}")
        if schema_mismatch_lines > 0:
            violations.append(f"schema_mismatch_lines:{schema_mismatch_lines}")

    # 2. Manifest item-set consistency.
    if manifest_items is not None:
        m_list = list(manifest_items)
        if len(m_list) != n_expected or set(m_list) != expected_ids:
            violations.append(
                f"manifest_items_mismatch:manifest={len(m_list)},suite={n_expected}"
            )

    # 3. Pilot leakage, run_id mixing, and structural key checks.
    pilot_rows = 0
    missing_arm_field = 0
    missing_item_id_field = 0
    run_ids: set[str] = set()
    by_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in all_expected_arms}
    unexpected_arms_seen: set[str] = set()

    for row in records:
        if row.get("pilot") is True:
            pilot_rows += 1
            continue
        rid = row.get("run_id")
        if rid is not None:
            run_ids.add(str(rid))
        arm = row.get("arm")
        if not isinstance(arm, str) or not arm:
            missing_arm_field += 1
            continue
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            missing_item_id_field += 1
            continue
        if arm in by_arm_rows:
            by_arm_rows[arm].append(row)
        else:
            unexpected_arms_seen.add(arm)

    if pilot_rows > 0:
        violations.append(f"pilot_rows_in_scored_run:{pilot_rows}")
    if missing_arm_field > 0:
        violations.append(f"missing_arm_field:{missing_arm_field}")
    if missing_item_id_field > 0:
        violations.append(f"missing_item_id_field:{missing_item_id_field}")
    if len(run_ids) > 1:
        violations.append("mixed_run_ids:" + ",".join(sorted(run_ids)))
    if manifest_run_id is not None and run_ids and run_ids != {str(manifest_run_id)}:
        violations.append(
            f"manifest_run_id_mismatch:manifest={manifest_run_id},"
            f"records={','.join(sorted(run_ids))}"
        )

    observed_arms = sorted(
        {arm for arm, arm_rows in by_arm_rows.items() if arm_rows} | unexpected_arms_seen
    )
    missing_arms = [arm for arm in all_expected_arms if not by_arm_rows[arm]]
    unexpected_arms = sorted(unexpected_arms_seen)
    if missing_arms:
        violations.append("missing_arms:" + ",".join(missing_arms))
    if unexpected_arms:
        violations.append("unexpected_arms:" + ",".join(unexpected_arms))

    # 4. Per-arm sample census & truncation audit (emit_results.py discipline).
    per_arm: dict[str, dict[str, Any]] = {}
    unique_counts: dict[str, int] = {}
    total_missing_records = 0
    truncation_arms_failing: list[str] = []

    for arm in all_expected_arms:
        arm_rows = by_arm_rows[arm]
        per_item_rows: dict[str, list[dict[str, Any]]] = {}
        unexpected_items: list[str] = []
        placeholder_count = 0
        truncated_item_ids: set[str] = set()
        sample_indices: set[int] = set()
        invalid_sample_count = 0

        for row in arm_rows:
            item_id = row["item_id"]
            if is_placeholder_record(row):
                placeholder_count += 1
            s_idx = _sample_index(row)
            if s_idx < 0:
                invalid_sample_count += 1
            else:
                sample_indices.add(s_idx)
            if item_id not in expected_ids:
                unexpected_items.append(item_id)
                continue
            per_item_rows.setdefault(item_id, []).append(row)
            if is_truncated_record(row):
                truncated_item_ids.add(item_id)

        counts_per_present_item = [len(rows_i) for rows_i in per_item_rows.values()]
        sample_counts_hist = Counter(counts_per_present_item)
        sample_counts_json = {str(k): v for k, v in sorted(sample_counts_hist.items())}
        duplicate_rows = sum(
            max(0, c - expected_samples_per_item) for c in counts_per_present_item
        )
        missing_item_ids = [item.item_id for item in items if item.item_id not in per_item_rows]
        n_unique = len(per_item_rows)
        unique_counts[arm] = n_unique
        total_missing_records += len(missing_item_ids)

        by_suite_counts = dict(
            Counter(item_suite_by_id[iid] for iid in per_item_rows)
        )
        trunc_count = len(truncated_item_ids)
        trunc_rate = (trunc_count / n_expected) if n_expected else 0.0

        per_arm[arm] = {
            "rows_unfiltered": len(arm_rows),
            "unique_expected_items": n_unique,
            "expected_items": n_expected,
            "missing_items": len(missing_item_ids),
            "duplicate_item_rows": duplicate_rows,
            "unexpected_item_ids": sorted(set(unexpected_items)),
            "unexpected_item_row_count": len(unexpected_items),
            "sample_indices_observed": sorted(sample_indices),
            "sample_counts_unfiltered": sample_counts_json,
            "placeholder_rows": placeholder_count,
            "truncated_rows": trunc_count,
            "truncation_rate": round(trunc_rate, 6),
            "truncated_item_ids": sorted(truncated_item_ids),
            "by_suite_counts": by_suite_counts,
        }

        if unexpected_items:
            violations.append(f"unexpected_item_ids:{arm}:{len(unexpected_items)}")
        if placeholder_count > 0:
            violations.append(f"placeholder_rows:{arm}:{placeholder_count}")
        if invalid_sample_count > 0:
            violations.append(f"invalid_sample_index:{arm}:{invalid_sample_count}")
        if duplicate_rows > 0:
            violations.append(
                f"sample_census_excess:{arm}:duplicates={duplicate_rows},"
                f"counts={sample_counts_json}"
            )
        expected_indices = set(range(expected_samples_per_item))
        if arm_rows and sample_indices and not sample_indices.issubset(expected_indices):
            violations.append(
                f"sample_index_contamination:{arm}:observed={sorted(sample_indices)},"
                f"expected={sorted(expected_indices)}"
            )
        if trunc_rate > max_truncation_rate:
            truncation_arms_failing.append(f"{arm}={trunc_count}/{n_expected}")

    # 5. Cross-arm task-count & missing-record checks.
    counts_set = set(unique_counts.values())
    arms_task_counts_match = bool(unique_counts) and counts_set == {n_expected}
    if not missing_arms and total_missing_records > 0:
        count_summary = ",".join(f"{a}={unique_counts[a]}" for a in all_expected_arms)
        if len(counts_set) > 1:
            msg = f"mismatched_task_counts:{count_summary}"
            if allow_incomplete:
                warnings.append(msg)
            else:
                violations.append(msg)
        miss_msg = f"missing_records:{total_missing_records}"
        if allow_incomplete:
            warnings.append(miss_msg)
        else:
            violations.append(miss_msg)

    # 6. Generation-length truncation checks.
    trunc_rates = [per_arm[a]["truncation_rate"] for a in all_expected_arms]
    max_trunc_rate = max(trunc_rates) if trunc_rates else 0.0
    min_trunc_rate = min(trunc_rates) if trunc_rates else 0.0
    trunc_rate_gap = round(max_trunc_rate - min_trunc_rate, 6)
    if truncation_arms_failing:
        trunc_msg = "length_truncation:" + ",".join(truncation_arms_failing)
        if allow_truncation:
            warnings.append(trunc_msg)
        else:
            violations.append(trunc_msg)

    if violations:
        status = "contaminated"
    elif warnings:
        if any(w.startswith("length_truncation:") for w in warnings) and any(
            w.startswith(("missing_records:", "mismatched_task_counts:")) for w in warnings
        ):
            status = "incomplete_and_truncation_allowed"
        elif any(w.startswith("length_truncation:") for w in warnings):
            status = "truncation_allowed"
        else:
            status = "incomplete_allowed"
    else:
        status = "clean"

    report: dict[str, Any] = {
        "schema": GUARD_SCHEMA,
        "status": status,
        "fail_closed": fail_closed,
        "expected_arms": all_expected_arms,
        "observed_arms": observed_arms,
        "missing_arms": missing_arms,
        "unexpected_arms": unexpected_arms,
        "expected_items_per_arm": n_expected,
        "expected_samples_per_item": expected_samples_per_item,
        "expected_by_suite": expected_by_suite,
        "arms_task_counts_match": arms_task_counts_match,
        "torn_jsonl_lines": torn_lines,
        "torn_jsonl_line_numbers": torn_line_numbers,
        "malformed_jsonl_lines": malformed_lines,
        "schema_mismatch_lines": schema_mismatch_lines,
        "mixed_run_ids": sorted(run_ids),
        "pilot_rows_found": pilot_rows,
        "max_truncation_rate": round(max_trunc_rate, 6),
        "truncation_rate_gap": trunc_rate_gap,
        "max_truncation_rate_threshold": max_truncation_rate,
        "allow_incomplete": allow_incomplete,
        "allow_truncation": allow_truncation,
        "per_arm": per_arm,
        "violations": violations,
        "warnings": warnings,
    }

    if fail_closed and violations:
        raise ContaminationError(
            f"UFH-13 contamination guard refused run ({len(violations)} violation(s)): "
            + "; ".join(violations),
            violations=violations,
            census=report,
        )
    return report
