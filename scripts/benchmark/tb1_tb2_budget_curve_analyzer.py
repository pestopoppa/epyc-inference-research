#!/usr/bin/env python3
"""TB-1 / TB-2 Multi-Budget Curve, Uncensored b_top Gate & Single-Setting Analyzer.

Offline deterministic analyzer implementing the Multi-Budget Evaluation Protocol
(``TB-MULTIBUDGET-1``, ``TB-1``, ``TB-2`` in ``handoffs/active/context-and-token-economy.md``):

- Enforces minimum 3 fresh budgets (``|B| >= 3``); refuses single-budget evaluations
  and post-hoc prefix slicing from a single ``b_top`` run (``SINGLE_BUDGET_INADMISSIBLE``).
- Enforces uncensored top-budget gate: ``truncation_rate(b_top) <= 0.05`` (target ``0.00``).
  Any ``b_top`` cell with ``truncation_rate > 0.05`` is marked ``CENSORED_INCONCLUSIVE``;
  truncated/non-terminated outputs are never scored as valid accuracy.
- Computes full per-cell schema: ``overall_accuracy``, ``finished_only_accuracy``,
  ``mean_completion_tokens``, ``median_completion_tokens``, ``p95_completion_tokens``,
  ``truncation_rate``, ``parse_failure_rate``, ``non_termination_rate``,
  ``quality_per_1k_tokens``, and ``budget_kind``.
- Detects ``overall_accuracy`` vs ``finished_only_accuracy`` divergence and false plateaus.
- Detects budget internalization (``budget_internalized``) via plateau-below-baseline
  or underfilled-tokens-below-baseline branches.
- Extracts ``TB-1`` knees (lowest budget with ``truncation_rate < 0.05`` and accuracy
  within ``max(0.95 * b_top, b_top - 0.01)``) and provides an idempotent ``(id, seed)``
  resume filter returning only lower-budget truncated items for higher budgets.
- Evaluates ``TB-2`` single mostly-ok setting hypothesis (``>= 90%`` of max-budget
  accuracy across all evaluated models/suites, reporting ``quality_per_1k_tokens``).
- Enforces the adoption gate across BOTH ``overall_accuracy`` and
  ``finished_only_accuracy`` with uncensored ``b_top``.

Zero live inference is performed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "epyc.tb1_tb2_budget_curve_analysis.v1"

BUDGET_KINDS: tuple[str, ...] = (
    "server_cap_thinking_budget_tokens",
    "server_cap_max_tokens",
    "reasoning_effort_tier",
    "prompt_cue",
)

MIN_BUDGETS = 3
TOP_BUDGET_MAX_TRUNCATION_RATE = 0.05
KNEE_MAX_TRUNCATION_RATE = 0.05  # strict < 0.05 per TB-1
KNEE_REL_ACCURACY_MIN = 0.95
KNEE_PP_GAP_MAX = 0.01
INTERNALIZATION_PLATEAU_MAX_PP = 0.005
INTERNALIZATION_TOKEN_UNDERFILL_RATIO = 0.70
TB2_MIN_REL_ACCURACY = 0.90
ADOPTION_OP_NON_INFERIORITY_PP = 0.01
ADOPTION_TOP_MAX_COLLAPSE_PP = 0.025
FALSE_PLATEAU_DIVERGENCE_THRESHOLD = 0.02
EPS = 1e-12

_NON_TERM_FINISH_REASONS = frozenset({"timeout", "error", "aborted", "cancelled", "unknown"})
_NON_TERM_STATUSES = frozenset({"NA", "UNKNOWN", "TIMEOUT", "ERROR"})
_DERIVED_MODES = frozenset({"derived", "nested_prefix", "post_hoc_slice"})


class BudgetCurveError(ValueError):
    """Raised when input records or budget configurations violate protocol invariants."""


@dataclass(frozen=True)
class ItemRecord:
    """Normalized generation record for one ``(model, arm, suite, budget, id, seed)`` unit."""

    item_id: str
    seed: int
    model: str
    arm: str
    suite: str
    budget: int
    budget_kind: str
    completion_tokens: int
    reasoning_tokens: int | None
    answer_tokens: int | None
    is_finished: bool
    is_truncated: bool
    is_non_terminated: bool
    is_parse_failure: bool
    effective_correct: bool
    raw_correct: bool
    post_hoc_sliced: bool
    derived_from_budget: int | None = None
    carried_forward_from_budget: int | None = None
    cell_tag: str | None = None


@dataclass(frozen=True)
class CellSummary:
    """Required per-cell metrics for ``(model, arm, suite, budget)``."""

    model: str
    arm: str
    suite: str
    budget: int
    budget_kind: str
    n_items: int
    n_finished: int
    n_truncated: int
    n_non_terminated: int
    n_parse_failure: int
    overall_accuracy: float
    finished_only_accuracy: float | None
    accuracy_divergence: float | None
    mean_completion_tokens: float
    median_completion_tokens: float
    p95_completion_tokens: float
    mean_reasoning_tokens: float | None
    mean_answer_tokens: float | None
    truncation_rate: float
    parse_failure_rate: float
    non_termination_rate: float
    quality_per_1k_tokens: float | None
    top_budget_uncensored_eligible: bool
    post_hoc_sliced: bool
    prompt_cue_unverified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 100], matching NumPy's default method."""
    if not values:
        raise BudgetCurveError("cannot compute percentile of empty sequence")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _validate_budget_kind(raw_kind: Any, default_budget_kind: str | None) -> str:
    kind = raw_kind if raw_kind is not None else default_budget_kind
    if not isinstance(kind, str) or kind not in BUDGET_KINDS:
        raise BudgetCurveError(
            f"invalid or missing budget_kind {kind!r}; expected one of {BUDGET_KINDS}"
        )
    return kind


def _has_unclosed_think(text: str, reasoning: str, finish_reason: str, row: Mapping[str, Any]) -> bool:
    if bool(row.get("unclosed_think")):
        return True
    if "<think>" in text and "</think>" not in text:
        return True
    if finish_reason == "length" and bool(reasoning) and not text.strip():
        return True
    return False


def _extract_token_splits(
    row: Mapping[str, Any], completion_tokens: int
) -> tuple[int | None, int | None]:
    r_tok = row.get("reasoning_tokens")
    if r_tok is None and row.get("think_tokens") is not None:
        method = str(row.get("think_tokens_method") or "").strip().lower()
        if method != "none":
            r_tok = row.get("think_tokens")
    reasoning_tokens = int(r_tok) if r_tok is not None else None

    a_tok = row.get("answer_tokens")
    if a_tok is not None:
        answer_tokens: int | None = int(a_tok)
    elif reasoning_tokens is not None:
        answer_tokens = max(0, completion_tokens - reasoning_tokens)
    else:
        answer_tokens = None
    return reasoning_tokens, answer_tokens


def normalize_item_record(
    row: Mapping[str, Any],
    *,
    default_budget_kind: str | None = None,
) -> ItemRecord:
    """Normalize a raw JSONL dict into a fail-closed ``ItemRecord``."""
    raw_id = row.get("id") if row.get("id") is not None else row.get("item_id", row.get("question_id"))
    if raw_id is None or str(raw_id) == "":
        raise BudgetCurveError("record missing required item identifier ('id' / 'item_id')")
    item_id = str(raw_id)

    raw_seed = row.get("seed", 0)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError) as exc:
            raise BudgetCurveError(f"invalid seed {raw_seed!r} for item {item_id}") from exc
    else:
        seed = raw_seed

    raw_budget = row.get("budget") if row.get("budget") is not None else row.get("budget_tokens")
    if raw_budget is None or isinstance(raw_budget, bool):
        raise BudgetCurveError(f"record {item_id} missing valid integer budget")
    budget = int(raw_budget)
    if budget <= 0:
        raise BudgetCurveError(f"record {item_id} budget must be > 0, got {budget}")

    budget_kind = _validate_budget_kind(row.get("budget_kind"), default_budget_kind)

    model = str(row.get("model") or row.get("model_id") or "default")
    arm = str(row.get("arm") or row.get("policy_or_effort_arm") or row.get("policy") or row.get("level") or "default")
    suite = str(row.get("suite") or "default")

    finish_reason = str(row.get("finish_reason") or "").strip().lower()
    status = str(row.get("status") or "").strip().upper()
    text = str(row.get("text") if row.get("text") is not None else (row.get("content") or ""))
    reasoning = str(row.get("reasoning") if row.get("reasoning") is not None else (row.get("reasoning_content") or ""))

    unclosed_think = _has_unclosed_think(text, reasoning, finish_reason, row)
    is_truncated = bool(row.get("truncated")) or finish_reason == "length" or unclosed_think

    explicit_finished = row.get("finished")
    is_non_terminated = (
        bool(row.get("non_terminated"))
        or bool(row.get("timeout"))
        or bool(row.get("error"))
        or status in _NON_TERM_STATUSES
        or finish_reason in _NON_TERM_FINISH_REASONS
        or (explicit_finished is False and not is_truncated)
    )
    is_finished = (not is_truncated) and (not is_non_terminated) and (explicit_finished is not False)

    if row.get("parse_failure") is not None:
        is_parse_failure = bool(row["parse_failure"])
    elif is_finished and "extracted" in row:
        ext = row.get("extracted")
        is_parse_failure = ext is None or (isinstance(ext, str) and ext.strip() == "")
    else:
        is_parse_failure = False

    raw_correct = bool(row.get("correct", False))
    # Hard rule: truncated, non-terminated, or parse-failed items are NEVER valid accuracy.
    effective_correct = bool(raw_correct and is_finished and not is_parse_failure)

    raw_ct = row.get("completion_tokens", 0)
    completion_tokens = int(raw_ct) if raw_ct is not None else 0
    reasoning_tokens, answer_tokens = _extract_token_splits(row, completion_tokens)

    derived_from = row.get("derived_from_budget")
    derived_from_budget = int(derived_from) if derived_from is not None else None
    mode = str(row.get("mode") or "").strip().lower()
    post_hoc_sliced = (
        bool(row.get("post_hoc_sliced"))
        or bool(row.get("nested_prefix_derived"))
        or bool(row.get("is_derived"))
        or mode in _DERIVED_MODES
        or (derived_from_budget is not None and derived_from_budget != budget)
    )

    cell_tag = str(row["cell"]) if row.get("cell") is not None else None

    return ItemRecord(
        item_id=item_id,
        seed=seed,
        model=model,
        arm=arm,
        suite=suite,
        budget=budget,
        budget_kind=budget_kind,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        is_finished=is_finished,
        is_truncated=is_truncated,
        is_non_terminated=is_non_terminated,
        is_parse_failure=is_parse_failure,
        effective_correct=effective_correct,
        raw_correct=raw_correct,
        post_hoc_sliced=post_hoc_sliced,
        derived_from_budget=derived_from_budget,
        cell_tag=cell_tag,
    )


def _coerce_records(
    items: Sequence[ItemRecord | Mapping[str, Any]],
    *,
    default_budget_kind: str | None = None,
) -> list[ItemRecord]:
    out: list[ItemRecord] = []
    for item in items:
        if isinstance(item, ItemRecord):
            out.append(item)
        else:
            out.append(normalize_item_record(item, default_budget_kind=default_budget_kind))
    return out


def load_jsonl_records(
    path: Path,
    *,
    default_budget_kind: str | None = None,
    exclude_cells: Sequence[str] = (),
) -> list[ItemRecord]:
    """Load JSONL item records from disk (read-only)."""
    excluded = {c.strip() for c in exclude_cells if c.strip()}
    records: list[ItemRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise BudgetCurveError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(raw, Mapping):
                raise BudgetCurveError(f"expected JSON object at {path}:{line_no}")
            cell_tag = raw.get("cell")
            if cell_tag is not None and str(cell_tag) in excluded:
                continue
            records.append(normalize_item_record(raw, default_budget_kind=default_budget_kind))
    return records


def summarize_cell(
    records: Sequence[ItemRecord | Mapping[str, Any]],
    *,
    default_budget_kind: str | None = None,
    prompt_cue_length_trained: bool = False,
) -> CellSummary:
    """Compute required per-cell statistics for one ``(model, arm, suite, budget)`` cell."""
    coerced = _coerce_records(records, default_budget_kind=default_budget_kind)
    if not coerced:
        raise BudgetCurveError("cannot summarize empty cell")

    first = coerced[0]
    seen_keys: set[tuple[str, int]] = set()
    budget_kinds: set[str] = set()
    for rec in coerced:
        if (rec.model, rec.arm, rec.suite, rec.budget) != (
            first.model,
            first.arm,
            first.suite,
            first.budget,
        ):
            raise BudgetCurveError(
                "summarize_cell requires homogeneous (model, arm, suite, budget) records"
            )
        key = (rec.item_id, rec.seed)
        if key in seen_keys:
            raise BudgetCurveError(
                f"duplicate (id, seed)={key!r} in cell ({first.model}, {first.arm}, {first.suite}, {first.budget})"
            )
        seen_keys.add(key)
        budget_kinds.add(rec.budget_kind)

    if len(budget_kinds) != 1:
        raise BudgetCurveError(f"mixed budget_kind values within one cell: {sorted(budget_kinds)}")
    budget_kind = next(iter(budget_kinds))

    n_items = len(coerced)
    finished_items = [r for r in coerced if r.is_finished]
    n_finished = len(finished_items)
    n_truncated = sum(1 for r in coerced if r.is_truncated)
    n_non_terminated = sum(1 for r in coerced if r.is_non_terminated)
    n_parse_failure = sum(1 for r in coerced if r.is_parse_failure)

    overall_accuracy = sum(1 for r in coerced if r.effective_correct) / n_items
    finished_only_accuracy = (
        sum(1 for r in finished_items if r.effective_correct) / n_finished
        if n_finished > 0
        else None
    )
    accuracy_divergence = (
        finished_only_accuracy - overall_accuracy
        if finished_only_accuracy is not None
        else None
    )

    tokens = [float(r.completion_tokens) for r in coerced]
    mean_completion_tokens = statistics.fmean(tokens)
    median_completion_tokens = statistics.median(tokens)
    p95_completion_tokens = _percentile(tokens, 95.0)

    r_tokens = [float(r.reasoning_tokens) for r in coerced if r.reasoning_tokens is not None]
    a_tokens = [float(r.answer_tokens) for r in coerced if r.answer_tokens is not None]
    mean_reasoning_tokens = statistics.fmean(r_tokens) if len(r_tokens) == n_items else None
    mean_answer_tokens = statistics.fmean(a_tokens) if len(a_tokens) == n_items else None

    truncation_rate = n_truncated / n_items
    parse_failure_rate = n_parse_failure / n_items
    non_termination_rate = n_non_terminated / n_items
    quality_per_1k_tokens = (
        (overall_accuracy * 1000.0) / mean_completion_tokens
        if mean_completion_tokens > 0.0
        else None
    )

    return CellSummary(
        model=first.model,
        arm=first.arm,
        suite=first.suite,
        budget=first.budget,
        budget_kind=budget_kind,
        n_items=n_items,
        n_finished=n_finished,
        n_truncated=n_truncated,
        n_non_terminated=n_non_terminated,
        n_parse_failure=n_parse_failure,
        overall_accuracy=overall_accuracy,
        finished_only_accuracy=finished_only_accuracy,
        accuracy_divergence=accuracy_divergence,
        mean_completion_tokens=mean_completion_tokens,
        median_completion_tokens=median_completion_tokens,
        p95_completion_tokens=p95_completion_tokens,
        mean_reasoning_tokens=mean_reasoning_tokens,
        mean_answer_tokens=mean_answer_tokens,
        truncation_rate=truncation_rate,
        parse_failure_rate=parse_failure_rate,
        non_termination_rate=non_termination_rate,
        quality_per_1k_tokens=quality_per_1k_tokens,
        top_budget_uncensored_eligible=truncation_rate <= TOP_BUDGET_MAX_TRUNCATION_RATE + EPS,
        post_hoc_sliced=any(r.post_hoc_sliced for r in coerced),
        prompt_cue_unverified=(budget_kind == "prompt_cue" and not prompt_cue_length_trained),
    )


def apply_idempotent_resume_carry_forward(
    records: Sequence[ItemRecord | Mapping[str, Any]],
    *,
    default_budget_kind: str | None = None,
) -> list[ItemRecord]:
    """Carry cleanly-finished items forward to higher budgets within each curve.

    Never derives lower budgets from higher budgets (post-hoc slicing remains strictly forbidden).
    """
    coerced = _coerce_records(records, default_budget_kind=default_budget_kind)
    grouped: dict[tuple[str, str, str], list[ItemRecord]] = defaultdict(list)
    for rec in coerced:
        grouped[(rec.model, rec.arm, rec.suite)].append(rec)

    expanded: list[ItemRecord] = []
    for _key, recs in grouped.items():
        budgets = sorted({r.budget for r in recs})
        by_budget: dict[int, dict[tuple[str, int], ItemRecord]] = {b: {} for b in budgets}
        for r in recs:
            by_budget[r.budget][(r.item_id, r.seed)] = r

        finished_so_far: dict[tuple[str, int], ItemRecord] = {}
        for b in budgets:
            current = dict(by_budget[b])
            for item_key, prev in finished_so_far.items():
                if item_key not in current:
                    current[item_key] = ItemRecord(
                        item_id=prev.item_id,
                        seed=prev.seed,
                        model=prev.model,
                        arm=prev.arm,
                        suite=prev.suite,
                        budget=b,
                        budget_kind=prev.budget_kind,
                        completion_tokens=prev.completion_tokens,
                        reasoning_tokens=prev.reasoning_tokens,
                        answer_tokens=prev.answer_tokens,
                        is_finished=prev.is_finished,
                        is_truncated=prev.is_truncated,
                        is_non_terminated=prev.is_non_terminated,
                        is_parse_failure=prev.is_parse_failure,
                        effective_correct=prev.effective_correct,
                        raw_correct=prev.raw_correct,
                        post_hoc_sliced=prev.post_hoc_sliced,
                        derived_from_budget=prev.derived_from_budget,
                        carried_forward_from_budget=prev.carried_forward_from_budget or prev.budget,
                        cell_tag=prev.cell_tag,
                    )
            for item_key, r in current.items():
                if r.is_finished and not r.is_truncated:
                    finished_so_far[item_key] = r
            expanded.extend(current.values())
    return expanded


def filter_resume_items(
    items: Sequence[tuple[str, int] | Mapping[str, Any]],
    completed_records: Sequence[ItemRecord | Mapping[str, Any]],
    *,
    target_budget: int,
    model: str | None = None,
    arm: str | None = None,
    suite: str | None = None,
    default_budget_kind: str | None = None,
    include_non_terminated: bool = False,
) -> list[tuple[str, int]]:
    """Idempotent ``(id, seed)`` resume filter for TB-1 multi-budget sweeps.

    - Skips any ``(id, seed)`` already completed at ``target_budget``.
    - If lower-budget records (``budget < target_budget``) exist for the cohort,
      returns ONLY items whose latest lower-budget run truncated (plus non-terminated
      items if ``include_non_terminated=True``).
    - If no lower-budget records exist yet (initial lowest budget), returns all items
      not yet recorded at ``target_budget``.
    """
    if target_budget <= 0:
        raise BudgetCurveError(f"target_budget must be > 0, got {target_budget}")

    normalized_items: list[tuple[str, int]] = []
    seen_items: set[tuple[str, int]] = set()
    for item in items:
        if isinstance(item, tuple):
            item_id, seed = str(item[0]), int(item[1])
        else:
            raw_id = item.get("id") if item.get("id") is not None else item.get("item_id", item.get("question_id"))
            if raw_id is None:
                raise BudgetCurveError("item missing id")
            item_id, seed = str(raw_id), int(item.get("seed", 0))
        key = (item_id, seed)
        if key not in seen_items:
            seen_items.add(key)
            normalized_items.append(key)

    coerced = _coerce_records(completed_records, default_budget_kind=default_budget_kind)
    relevant = [
        r
        for r in coerced
        if (model is None or r.model == model)
        and (arm is None or r.arm == arm)
        and (suite is None or r.suite == suite)
    ]

    done_at_target = {(r.item_id, r.seed) for r in relevant if r.budget == target_budget}
    lower_by_item: dict[tuple[str, int], list[ItemRecord]] = defaultdict(list)
    has_any_lower_budget_records = False
    for r in relevant:
        if r.budget < target_budget:
            has_any_lower_budget_records = True
            lower_by_item[(r.item_id, r.seed)].append(r)

    pending: list[tuple[str, int]] = []
    for key in normalized_items:
        if key in done_at_target:
            continue
        if not has_any_lower_budget_records:
            pending.append(key)
            continue
        prior = lower_by_item.get(key)
        if not prior:
            continue
        latest_prior = max(prior, key=lambda r: r.budget)
        if latest_prior.is_truncated or (include_non_terminated and latest_prior.is_non_terminated):
            pending.append(key)
    return pending


def _knee_threshold(top_acc: float) -> float:
    if top_acc <= 0.0:
        return 0.0
    return min(KNEE_REL_ACCURACY_MIN * top_acc, top_acc - KNEE_PP_GAP_MAX)


def _find_knee(cells: Sequence[CellSummary], *, metric: str) -> int | None:
    if not cells:
        return None
    top_val = getattr(cells[-1], metric)
    if top_val is None:
        return None
    thresh = _knee_threshold(float(top_val))
    for cell in cells:
        val = getattr(cell, metric)
        if val is None:
            continue
        if cell.truncation_rate < KNEE_MAX_TRUNCATION_RATE - EPS and float(val) >= thresh - EPS:
            return cell.budget
    return None


def _detect_false_plateau(
    cells: Sequence[CellSummary],
    *,
    knee_budget: int | None,
    finished_only_knee_budget: int | None,
) -> tuple[bool, list[str], float]:
    """Detect divergence between ``overall_accuracy`` and ``finished_only_accuracy``."""
    divergences = [
        abs(c.accuracy_divergence) for c in cells if c.accuracy_divergence is not None
    ]
    max_abs_div = max(divergences) if divergences else 0.0
    reasons: list[str] = []

    if len(cells) >= 2:
        top = cells[-1]
        low = cells[0]
        top_fin = top.finished_only_accuracy
        low_fin = low.finished_only_accuracy
        if top_fin is not None and low_fin is not None:
            fin_span = abs(top_fin - low_fin)
            overall_gain = top.overall_accuracy - low.overall_accuracy
            if fin_span <= KNEE_PP_GAP_MAX + EPS and overall_gain > FALSE_PLATEAU_DIVERGENCE_THRESHOLD + EPS:
                reasons.append(
                    f"finished_only_accuracy flat (span={fin_span:.4f}) while overall_accuracy climbs (+{overall_gain:.4f}) as truncation falls"
                )

            top_overall_thresh = _knee_threshold(top.overall_accuracy)
            fin_thresh = _knee_threshold(top_fin)
            for cell in cells[:-1]:
                c_fin = cell.finished_only_accuracy
                if c_fin is None:
                    continue
                fin_looks_plateaued = c_fin >= fin_thresh - EPS or abs(c_fin - top_fin) <= KNEE_PP_GAP_MAX + EPS
                overall_suppressed = (
                    cell.truncation_rate >= KNEE_MAX_TRUNCATION_RATE - EPS
                    or cell.overall_accuracy < top_overall_thresh - EPS
                )
                if fin_looks_plateaued and overall_suppressed:
                    reasons.append(
                        f"budget={cell.budget}: finished_only_accuracy={c_fin:.4f} masks truncation_rate={cell.truncation_rate:.4f} / overall_accuracy={cell.overall_accuracy:.4f}"
                    )

    if knee_budget != finished_only_knee_budget and (
        knee_budget is not None or finished_only_knee_budget is not None
    ):
        reasons.append(
            f"knee divergence: overall={knee_budget} vs finished_only={finished_only_knee_budget}"
        )

    if max_abs_div > FALSE_PLATEAU_DIVERGENCE_THRESHOLD + EPS and not reasons:
        reasons.append(
            f"max |finished_only_accuracy - overall_accuracy| = {max_abs_div:.4f} > {FALSE_PLATEAU_DIVERGENCE_THRESHOLD:.4f}"
        )

    return bool(reasons), reasons, max_abs_div


def analyze_budget_curve(
    records_or_cells: Sequence[ItemRecord | Mapping[str, Any] | CellSummary],
    *,
    nested_derivation_valid: bool | None = None,
    carry_forward_finished: bool = False,
    default_budget_kind: str | None = None,
    prompt_cue_length_trained: bool = False,
) -> dict[str, Any]:
    """Analyze a single ``(model, arm, suite)`` multi-budget curve per TB-1 & TB-MULTIBUDGET-1."""
    if not records_or_cells:
        raise BudgetCurveError("analyze_budget_curve received no records or cells")

    if all(isinstance(x, CellSummary) for x in records_or_cells):
        cells = sorted(records_or_cells, key=lambda c: c.budget)  # type: ignore[arg-type]
    else:
        coerced = _coerce_records(
            records_or_cells,  # type: ignore[arg-type]
            default_budget_kind=default_budget_kind,
        )
        if carry_forward_finished:
            coerced = apply_idempotent_resume_carry_forward(coerced)
        by_budget: dict[int, list[ItemRecord]] = defaultdict(list)
        for r in coerced:
            by_budget[r.budget].append(r)
        cells = [
            summarize_cell(
                by_budget[b],
                prompt_cue_length_trained=prompt_cue_length_trained,
            )
            for b in sorted(by_budget)
        ]

    identities = {(c.model, c.arm, c.suite) for c in cells}
    if len(identities) != 1:
        raise BudgetCurveError(
            f"analyze_budget_curve requires a single (model, arm, suite) curve, got {sorted(identities)}"
        )
    model, arm, suite = next(iter(identities))

    fresh_cells = [c for c in cells if not c.post_hoc_sliced]
    sliced_cells = [c for c in cells if c.post_hoc_sliced]
    b_top_cell = cells[-1]
    budgets = [c.budget for c in cells]

    rejection_reasons: list[str] = []
    single_budget_inadmissible = False
    post_hoc_slicing_detected = bool(sliced_cells) or (nested_derivation_valid is False)

    if post_hoc_slicing_detected:
        single_budget_inadmissible = True
        if sliced_cells:
            rejection_reasons.append(
                f"post-hoc sliced budgets rejected: {[c.budget for c in sliced_cells]}"
            )
        if nested_derivation_valid is False:
            rejection_reasons.append("nested_derivation_valid=false (post-hoc prefix check failed)")

    if len(fresh_cells) == 1:
        single_budget_inadmissible = True
        rejection_reasons.append(
            f"single fresh budget only ({fresh_cells[0].budget}); single-budget evaluations are inadmissible"
        )
    elif len(fresh_cells) < MIN_BUDGETS:
        rejection_reasons.append(
            f"only {len(fresh_cells)} fresh budget(s) evaluated; require >= {MIN_BUDGETS}"
        )

    b_top_uncensored = (
        b_top_cell.truncation_rate <= TOP_BUDGET_MAX_TRUNCATION_RATE + EPS
        and b_top_cell.finished_only_accuracy is not None
    )

    if single_budget_inadmissible:
        status = "SINGLE_BUDGET_INADMISSIBLE"
        admissible = False
    elif len(fresh_cells) < MIN_BUDGETS:
        status = "INSUFFICIENT_BUDGETS"
        admissible = False
    elif not b_top_uncensored:
        status = "CENSORED_INCONCLUSIVE"
        admissible = False
        rejection_reasons.append(
            f"b_top={b_top_cell.budget} truncation_rate={b_top_cell.truncation_rate:.4f} > {TOP_BUDGET_MAX_TRUNCATION_RATE:.2f}"
        )
    else:
        admissible = True
        status = "VALID"

    knee_budget: int | None = None
    finished_only_knee_budget: int | None = None
    if admissible:
        knee_budget = _find_knee(fresh_cells, metric="overall_accuracy")
        finished_only_knee_budget = _find_knee(fresh_cells, metric="finished_only_accuracy")
        status = "KNEE_FOUND" if knee_budget is not None else "NO_KNEE_FOUND"

    false_plateau_detected, false_plateau_reasons, max_abs_div = _detect_false_plateau(
        cells,
        knee_budget=knee_budget,
        finished_only_knee_budget=finished_only_knee_budget,
    )

    warnings: list[str] = []
    if any(c.prompt_cue_unverified for c in cells):
        warnings.append("prompt_cue_unverified_without_length_training")
    if false_plateau_detected:
        warnings.append("overall_vs_finished_accuracy_divergence_or_false_plateau")

    top_acc = b_top_cell.overall_accuracy
    min_ge90_budget = next(
        (
            c.budget
            for c in fresh_cells
            if c.overall_accuracy >= TB2_MIN_REL_ACCURACY * top_acc - EPS
        ),
        None,
    )

    return {
        "model": model,
        "arm": arm,
        "suite": suite,
        "budgets": budgets,
        "fresh_budgets": [c.budget for c in fresh_cells],
        "b_top": b_top_cell.budget,
        "b_mid": fresh_cells[len(fresh_cells) // 2].budget if len(fresh_cells) >= MIN_BUDGETS else None,
        "status": status,
        "admissible": admissible,
        "single_budget_inadmissible": single_budget_inadmissible,
        "post_hoc_slicing_detected": post_hoc_slicing_detected,
        "b_top_uncensored": b_top_uncensored,
        "b_top_truncation_rate": b_top_cell.truncation_rate,
        "b_top_overall_accuracy": b_top_cell.overall_accuracy,
        "b_top_finished_only_accuracy": b_top_cell.finished_only_accuracy,
        "knee_budget": knee_budget,
        "finished_only_knee_budget": finished_only_knee_budget,
        "tb2_min_budget_ge90pct_of_max": min_ge90_budget if b_top_uncensored and admissible else None,
        "false_plateau_detected": false_plateau_detected,
        "false_plateau_reasons": false_plateau_reasons,
        "max_abs_accuracy_divergence": max_abs_div,
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "cells": [c.to_dict() for c in cells],
    }


def _curve_cell_map(curve: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {int(c["budget"]): c for c in curve["cells"]}


def detect_budget_internalization(
    *,
    acc_cand_mid: float,
    acc_cand_top: float,
    acc_base_top: float,
    mean_completion_tokens_cand_top: float,
    b_top: int,
) -> dict[str, Any]:
    """Evaluate exact TB-MULTIBUDGET-1 budget-internalization guard formula."""
    if b_top <= 0:
        raise BudgetCurveError(f"b_top must be > 0, got {b_top}")
    gain_mid_to_top = acc_cand_top - acc_cand_mid
    cand_vs_base_top = acc_cand_top - acc_base_top
    fill_ratio = mean_completion_tokens_cand_top / float(b_top)

    branch_plateau = (gain_mid_to_top <= INTERNALIZATION_PLATEAU_MAX_PP + EPS) and (
        acc_cand_top < acc_base_top - EPS
    )
    branch_underfill = (fill_ratio < INTERNALIZATION_TOKEN_UNDERFILL_RATIO - EPS) and (
        acc_cand_top < acc_base_top - EPS
    )
    return {
        "budget_internalized": bool(branch_plateau or branch_underfill),
        "branch_plateau_below_base": bool(branch_plateau),
        "branch_underfill_below_base": bool(branch_underfill),
        "acc_cand_gain_mid_to_top": gain_mid_to_top,
        "acc_cand_vs_base_top_delta": cand_vs_base_top,
        "cand_top_token_fill_ratio": fill_ratio,
    }


def evaluate_budget_internalization(
    cand_curve: Mapping[str, Any],
    base_curve: Mapping[str, Any],
    *,
    b_mid: int | None = None,
) -> dict[str, Any]:
    """Check ``budget_internalized`` comparing a candidate curve against a baseline curve."""
    if not cand_curve.get("admissible") or not base_curve.get("admissible"):
        status = (
            "CENSORED_INCONCLUSIVE"
            if (not cand_curve.get("b_top_uncensored") or not base_curve.get("b_top_uncensored"))
            and not cand_curve.get("single_budget_inadmissible")
            and not base_curve.get("single_budget_inadmissible")
            else "INADMISSIBLE"
        )
        return {
            "status": status,
            "budget_internalized": None,
            "reason": "candidate or baseline curve failed admissibility / uncensored b_top gate",
        }

    cand_cells = _curve_cell_map(cand_curve)
    base_cells = _curve_cell_map(base_curve)
    b_top = int(cand_curve["b_top"])
    if int(base_curve["b_top"]) != b_top:
        raise BudgetCurveError(
            f"candidate b_top={b_top} does not match baseline b_top={base_curve['b_top']}"
        )

    chosen_mid = int(b_mid) if b_mid is not None else int(cand_curve["b_mid"])
    if chosen_mid not in cand_cells or chosen_mid >= b_top:
        raise BudgetCurveError(f"invalid b_mid={chosen_mid} for b_top={b_top}")

    cand_mid = cand_cells[chosen_mid]
    cand_top = cand_cells[b_top]
    base_top = base_cells[b_top]

    overall_res = detect_budget_internalization(
        acc_cand_mid=float(cand_mid["overall_accuracy"]),
        acc_cand_top=float(cand_top["overall_accuracy"]),
        acc_base_top=float(base_top["overall_accuracy"]),
        mean_completion_tokens_cand_top=float(cand_top["mean_completion_tokens"]),
        b_top=b_top,
    )

    fin_res: dict[str, Any] | None = None
    if (
        cand_mid.get("finished_only_accuracy") is not None
        and cand_top.get("finished_only_accuracy") is not None
        and base_top.get("finished_only_accuracy") is not None
    ):
        fin_res = detect_budget_internalization(
            acc_cand_mid=float(cand_mid["finished_only_accuracy"]),
            acc_cand_top=float(cand_top["finished_only_accuracy"]),
            acc_base_top=float(base_top["finished_only_accuracy"]),
            mean_completion_tokens_cand_top=float(cand_top["mean_completion_tokens"]),
            b_top=b_top,
        )

    return {
        "status": "EVALUATED",
        "b_mid": chosen_mid,
        "b_top": b_top,
        **overall_res,
        "finished_only_check": fin_res,
        "terminal_rung_promotion_blocked": overall_res["budget_internalized"],
    }


def evaluate_tb2_single_setting(curves: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Test TB-2 'single mostly-ok setting' hypothesis across all evaluated models/suites.

    Returns ``SINGLE_DEFAULT_SUPPORTED``, ``PER_TASK_MATRIX_NEEDED``,
    ``CENSORED_INCONCLUSIVE``, ``SINGLE_BUDGET_INADMISSIBLE``, or ``INSUFFICIENT_BUDGETS``.
    """
    if not curves:
        raise BudgetCurveError("evaluate_tb2_single_setting requires at least one curve")

    if any(c.get("single_budget_inadmissible") for c in curves):
        return {
            "status": "SINGLE_BUDGET_INADMISSIBLE",
            "recommended_single_budget": None,
            "per_curve_summary": [
                {
                    "model": c["model"],
                    "arm": c["arm"],
                    "suite": c["suite"],
                    "status": c["status"],
                }
                for c in curves
            ],
        }

    if any(len(c.get("fresh_budgets", ())) < MIN_BUDGETS for c in curves):
        return {
            "status": "INSUFFICIENT_BUDGETS",
            "recommended_single_budget": None,
            "per_curve_summary": [
                {
                    "model": c["model"],
                    "arm": c["arm"],
                    "suite": c["suite"],
                    "status": c["status"],
                }
                for c in curves
            ],
        }

    if any(not c.get("b_top_uncensored") for c in curves):
        censored = [
            f"{c['model']}/{c['arm']}/{c['suite']}@b_top={c['b_top']}"
            for c in curves
            if not c.get("b_top_uncensored")
        ]
        return {
            "status": "CENSORED_INCONCLUSIVE",
            "recommended_single_budget": None,
            "censored_curves": censored,
            "per_curve_summary": [
                {
                    "model": c["model"],
                    "arm": c["arm"],
                    "suite": c["suite"],
                    "b_top": c["b_top"],
                    "b_top_truncation_rate": c["b_top_truncation_rate"],
                    "b_top_uncensored": c["b_top_uncensored"],
                }
                for c in curves
            ],
        }

    cell_maps = [_curve_cell_map(c) for c in curves]
    common_budgets = sorted(set.intersection(*(set(c["fresh_budgets"]) for c in curves)))
    # Exclude the vacuous tautology where candidate b equals b_top for every evaluated curve.
    candidate_budgets = [
        b for b in common_budgets if any(b < int(c["b_top"]) for c in curves)
    ]

    budget_evaluations: list[dict[str, Any]] = []
    passing_budgets: list[int] = []
    for b in candidate_budgets:
        all_pass = True
        curve_rows: list[dict[str, Any]] = []
        qpt_values: list[float] = []
        for c, cmap in zip(curves, cell_maps):
            cell = cmap[b]
            top_acc = float(c["b_top_overall_accuracy"])
            rel_acc = float(cell["overall_accuracy"]) / top_acc if top_acc > 0.0 else 1.0
            passes = float(cell["overall_accuracy"]) >= TB2_MIN_REL_ACCURACY * top_acc - EPS
            if not passes:
                all_pass = False
            qpt = cell.get("quality_per_1k_tokens")
            if qpt is not None:
                qpt_values.append(float(qpt))
            curve_rows.append(
                {
                    "model": c["model"],
                    "arm": c["arm"],
                    "suite": c["suite"],
                    "overall_accuracy": cell["overall_accuracy"],
                    "finished_only_accuracy": cell["finished_only_accuracy"],
                    "b_top_overall_accuracy": top_acc,
                    "relative_to_b_top": rel_acc,
                    "quality_per_1k_tokens": qpt,
                    "truncation_rate": cell["truncation_rate"],
                    "passes_90pct": passes,
                }
            )
        if all_pass:
            passing_budgets.append(b)
        budget_evaluations.append(
            {
                "budget": b,
                "all_curves_ge_90pct": all_pass,
                "mean_quality_per_1k_tokens": statistics.fmean(qpt_values) if qpt_values else None,
                "min_quality_per_1k_tokens": min(qpt_values) if qpt_values else None,
                "curves": curve_rows,
            }
        )

    per_curve_summary = []
    for c, cmap in zip(curves, cell_maps):
        top_cell = cmap[int(c["b_top"])]
        min_b = c.get("tb2_min_budget_ge90pct_of_max")
        min_cell = cmap[min_b] if min_b is not None else None
        per_curve_summary.append(
            {
                "model": c["model"],
                "arm": c["arm"],
                "suite": c["suite"],
                "b_top": c["b_top"],
                "b_top_overall_accuracy": c["b_top_overall_accuracy"],
                "b_top_quality_per_1k_tokens": top_cell.get("quality_per_1k_tokens"),
                "min_budget_ge90pct_of_max": min_b,
                "min_budget_quality_per_1k_tokens": (
                    min_cell.get("quality_per_1k_tokens") if min_cell is not None else None
                ),
            }
        )

    if passing_budgets:
        # Prefer the lowest budget meeting >=90% across all models/suites (or highest qpt tie-break).
        best_budget = passing_budgets[0]
        return {
            "status": "SINGLE_DEFAULT_SUPPORTED",
            "recommended_single_budget": best_budget,
            "passing_budgets": passing_budgets,
            "budget_evaluations": budget_evaluations,
            "per_curve_summary": per_curve_summary,
        }

    return {
        "status": "PER_TASK_MATRIX_NEEDED",
        "recommended_single_budget": None,
        "passing_budgets": [],
        "budget_evaluations": budget_evaluations,
        "per_curve_summary": per_curve_summary,
    }


def evaluate_adoption_gate(
    cand_curve: Mapping[str, Any],
    base_curve: Mapping[str, Any],
    *,
    operating_budget: int | None = None,
    b_mid: int | None = None,
    terminal_rung_mode: bool = False,
    prompt_cue_length_trained: bool = False,
) -> dict[str, Any]:
    """Evaluate Multi-Budget Adoption Gate comparing candidate vs baseline curves."""
    if cand_curve.get("single_budget_inadmissible") or base_curve.get("single_budget_inadmissible"):
        return {"status": "SINGLE_BUDGET_INADMISSIBLE", "adopted": False}
    if not cand_curve.get("b_top_uncensored") or not base_curve.get("b_top_uncensored"):
        return {
            "status": "CENSORED_INCONCLUSIVE",
            "adopted": False,
            "rejection_reasons": ["uncensored b_top gate failed (truncation_rate > 0.05)"],
        }
    if not cand_curve.get("admissible") or not base_curve.get("admissible"):
        return {"status": "INSUFFICIENT_BUDGETS", "adopted": False}

    cand_cells = _curve_cell_map(cand_curve)
    base_cells = _curve_cell_map(base_curve)
    b_top = int(cand_curve["b_top"])
    if int(base_curve["b_top"]) != b_top:
        raise BudgetCurveError(
            f"candidate b_top={b_top} differs from baseline b_top={base_curve['b_top']}"
        )

    shared_non_top = sorted((set(cand_cells) & set(base_cells)) - {b_top})
    if operating_budget is None:
        if not shared_non_top:
            raise BudgetCurveError("no shared operating budget below b_top between candidate and baseline")
        b_op = (
            int(cand_curve["b_mid"])
            if cand_curve.get("b_mid") in shared_non_top
            else shared_non_top[len(shared_non_top) // 2]
        )
    else:
        b_op = int(operating_budget)
        if b_op not in cand_cells or b_op not in base_cells:
            raise BudgetCurveError(f"operating_budget={b_op} missing from candidate or baseline")

    c_op, b_op_cell = cand_cells[b_op], base_cells[b_op]
    c_top, b_top_cell = cand_cells[b_top], base_cells[b_top]

    c_op_fin = c_op.get("finished_only_accuracy")
    b_op_fin = b_op_cell.get("finished_only_accuracy")
    c_top_fin = c_top.get("finished_only_accuracy")
    b_top_fin = b_top_cell.get("finished_only_accuracy")

    op_overall_ok = float(c_op["overall_accuracy"]) >= float(b_op_cell["overall_accuracy"]) - ADOPTION_OP_NON_INFERIORITY_PP - EPS
    op_finished_ok = (
        c_op_fin is not None
        and b_op_fin is not None
        and float(c_op_fin) >= float(b_op_fin) - ADOPTION_OP_NON_INFERIORITY_PP - EPS
    )

    median_tokens_improved = float(c_op["median_completion_tokens"]) < float(b_op_cell["median_completion_tokens"]) - EPS

    top_overall_ok = float(c_top["overall_accuracy"]) >= float(b_top_cell["overall_accuracy"]) - ADOPTION_TOP_MAX_COLLAPSE_PP - EPS
    top_finished_ok = (
        c_top_fin is not None
        and b_top_fin is not None
        and float(c_top_fin) >= float(b_top_fin) - ADOPTION_TOP_MAX_COLLAPSE_PP - EPS
    )

    intern = evaluate_budget_internalization(cand_curve, base_curve, b_mid=b_mid)
    budget_internalized = bool(intern.get("budget_internalized"))

    rejection_reasons: list[str] = []
    if not op_overall_ok:
        rejection_reasons.append("b_op overall_accuracy non-inferiority failed (> 1.0 pp drop)")
    if not op_finished_ok:
        rejection_reasons.append("b_op finished_only_accuracy non-inferiority failed (> 1.0 pp drop or null)")
    if not median_tokens_improved:
        rejection_reasons.append("median_completion_tokens did not improve at b_op")
    if not top_overall_ok:
        rejection_reasons.append("b_top overall_accuracy collapsed > 2.5 pp")
    if not top_finished_ok:
        rejection_reasons.append("b_top finished_only_accuracy collapsed > 2.5 pp or null")
    if terminal_rung_mode and budget_internalized:
        rejection_reasons.append("budget_internalized blocks terminal reasoning rung promotion")

    warnings: list[str] = []
    if c_op.get("budget_kind") == "prompt_cue" and not prompt_cue_length_trained:
        warnings.append("prompt_cue_unverified_without_length_training")
    if budget_internalized and not terminal_rung_mode:
        warnings.append("budget_internalized_terminal_promotion_blocked")

    adopted = len(rejection_reasons) == 0
    return {
        "status": "ADOPT" if adopted else "REJECT",
        "adopted": adopted,
        "operating_budget": b_op,
        "b_top": b_top,
        "budget_internalized": budget_internalized,
        "terminal_rung_promotion_blocked": budget_internalized,
        "internalization_detail": intern,
        "checks": {
            "b_top_uncensored": True,
            "b_op_overall_non_inferior": op_overall_ok,
            "b_op_finished_only_non_inferior": op_finished_ok,
            "median_completion_tokens_improved": median_tokens_improved,
            "b_top_overall_no_collapse": top_overall_ok,
            "b_top_finished_only_no_collapse": top_finished_ok,
        },
        "deltas": {
            "b_op_overall_accuracy_delta": float(c_op["overall_accuracy"]) - float(b_op_cell["overall_accuracy"]),
            "b_op_finished_only_accuracy_delta": (
                float(c_op_fin) - float(b_op_fin)
                if c_op_fin is not None and b_op_fin is not None
                else None
            ),
            "b_op_median_completion_tokens_delta": (
                float(c_op["median_completion_tokens"]) - float(b_op_cell["median_completion_tokens"])
            ),
            "b_top_overall_accuracy_delta": float(c_top["overall_accuracy"]) - float(b_top_cell["overall_accuracy"]),
            "b_top_finished_only_accuracy_delta": (
                float(c_top_fin) - float(b_top_fin)
                if c_top_fin is not None and b_top_fin is not None
                else None
            ),
        },
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
    }


def analyze_dataset(
    records: Sequence[ItemRecord | Mapping[str, Any]],
    *,
    nested_derivation_valid: bool | None = None,
    baseline_arm: str | None = None,
    operating_budget: int | None = None,
    carry_forward_finished: bool = False,
    default_budget_kind: str | None = None,
    prompt_cue_length_trained: bool = False,
) -> dict[str, Any]:
    """Analyze a full multi-model / multi-arm / multi-suite record collection."""
    coerced = _coerce_records(records, default_budget_kind=default_budget_kind)
    if not coerced:
        raise BudgetCurveError("dataset contains no records")

    if carry_forward_finished:
        coerced = apply_idempotent_resume_carry_forward(coerced)

    grouped: dict[tuple[str, str, str], list[ItemRecord]] = defaultdict(list)
    for rec in coerced:
        grouped[(rec.model, rec.arm, rec.suite)].append(rec)

    curves = [
        analyze_budget_curve(
            grouped[key],
            nested_derivation_valid=nested_derivation_valid,
            carry_forward_finished=False,
            prompt_cue_length_trained=prompt_cue_length_trained,
        )
        for key in sorted(grouped)
    ]

    tb2_result = evaluate_tb2_single_setting(curves)

    comparisons: list[dict[str, Any]] = []
    if baseline_arm is not None:
        by_ms: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        for c in curves:
            by_ms[(c["model"], c["suite"])][c["arm"]] = c
        for (model, suite), arms_map in sorted(by_ms.items()):
            if baseline_arm not in arms_map:
                continue
            base_c = arms_map[baseline_arm]
            for arm_name, cand_c in sorted(arms_map.items()):
                if arm_name == baseline_arm:
                    continue
                gate = evaluate_adoption_gate(
                    cand_c,
                    base_c,
                    operating_budget=operating_budget,
                    prompt_cue_length_trained=prompt_cue_length_trained,
                )
                comparisons.append(
                    {
                        "model": model,
                        "suite": suite,
                        "baseline_arm": baseline_arm,
                        "candidate_arm": arm_name,
                        **gate,
                    }
                )

    return {
        "schema": SCHEMA_VERSION,
        "n_records": len(coerced),
        "n_curves": len(curves),
        "nested_derivation_valid": nested_derivation_valid,
        "curves": curves,
        "tb2_single_setting": tb2_result,
        "comparisons": comparisons,
    }


def _build_dry_run_fixture() -> list[dict[str, Any]]:
    """Deterministic in-memory fixture exercising TB-1, TB-2, internalization, and censoring."""
    records: list[dict[str, Any]] = []
    budgets = (4096, 8192, 16384, 32768)

    def _emit_arm(
        model: str,
        arm: str,
        suite: str,
        correct_by_b: dict[int, int],
        trunc_by_b: dict[int, int],
        tokens_by_b: dict[int, int],
    ) -> None:
        n_items = 20
        for b in budgets:
            n_corr = correct_by_b[b]
            n_trunc = trunc_by_b[b]
            tok = tokens_by_b[b]
            for i in range(n_items):
                is_tr = i < n_trunc
                records.append(
                    {
                        "id": f"{suite}_{i:02d}",
                        "seed": 42,
                        "model": model,
                        "arm": arm,
                        "suite": suite,
                        "budget": b,
                        "budget_kind": "server_cap_max_tokens",
                        "completion_tokens": b if is_tr else tok,
                        "finished": not is_tr,
                        "truncated": is_tr,
                        "finish_reason": "length" if is_tr else "stop",
                        "correct": (not is_tr) and (i >= n_trunc and (i - n_trunc) < n_corr),
                    }
                )

    # Baseline reaches 17/20 (0.85) at 16k and 18/20 (0.90) at 32k; uncensored b_top.
    _emit_arm(
        "qwen38_27b",
        "baseline",
        "olympiadbench_hard",
        {4096: 10, 8192: 14, 16384: 17, 32768: 18},
        {4096: 6, 8192: 2, 16384: 0, 32768: 0},
        {4096: 3000, 8192: 6000, 16384: 11000, 32768: 25000},
    )
    # Candidate reduces tokens at 16k without b_top collapse or internalization.
    _emit_arm(
        "qwen38_27b",
        "concise_v1",
        "olympiadbench_hard",
        {4096: 11, 8192: 15, 16384: 17, 32768: 18},
        {4096: 4, 8192: 1, 16384: 0, 32768: 0},
        {4096: 2200, 8192: 4500, 16384: 8000, 32768: 23500},
    )
    return records


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-jsonl", type=Path, help="Input JSONL file of per-item records.")
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic synthetic self-check with zero external I/O.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional summary.json sidecar (reads nested_derivation_valid if present).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON file.")
    parser.add_argument(
        "--default-budget-kind",
        choices=BUDGET_KINDS,
        default=None,
        help="Fallback budget_kind for legacy records omitting budget_kind.",
    )
    parser.add_argument(
        "--exclude-cells",
        type=str,
        default="",
        help="Comma-separated cell tags (e.g. 'CHK') excluded from curve aggregation.",
    )
    parser.add_argument("--baseline-arm", type=str, default=None, help="Baseline arm name.")
    parser.add_argument("--operating-budget", type=int, default=None, help="Operating budget b_op.")
    parser.add_argument(
        "--carry-forward-finished",
        action="store_true",
        help="Carry cleanly-finished items forward to higher budgets.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    nested_valid: bool | None = None
    if args.summary_json is not None:
        summary_data = json.loads(args.summary_json.read_text(encoding="utf-8"))
        if "nested_derivation_valid" in summary_data:
            nested_valid = summary_data["nested_derivation_valid"]

    if args.dry_run:
        raw_records = _build_dry_run_fixture()
        report = analyze_dataset(
            raw_records,
            baseline_arm=args.baseline_arm or "baseline",
            operating_budget=args.operating_budget or 16384,
            carry_forward_finished=args.carry_forward_finished,
        )
        report["dry_run"] = True
    else:
        exclude = [x.strip() for x in args.exclude_cells.split(",") if x.strip()]
        records = load_jsonl_records(
            args.input_jsonl,
            default_budget_kind=args.default_budget_kind,
            exclude_cells=exclude,
        )
        report = analyze_dataset(
            records,
            nested_derivation_valid=nested_valid,
            baseline_arm=args.baseline_arm,
            operating_budget=args.operating_budget,
            carry_forward_finished=args.carry_forward_finished,
        )
        report["dry_run"] = False

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
