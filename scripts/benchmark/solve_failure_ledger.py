#!/usr/bin/env python3
"""Observe-only task-level solve-failure ledger (TU-LED-1).

Classifies recorded task outcomes into explicit failure buckets
(``ran_out_of_time``, ``failed_verification``, ``no_valid_tool_call``,
``other_error``, plus ``passed``), computes tool-call validity and repair
recovery percentages, attributes token cost spent on still-failing tasks, and
renders paired baseline-vs-candidate comparisons reporting BOTH gains
(fail->pass) and give-backs (pass->fail) without cancelling them out.

Strictly observe-only: never mutates input files, live routing tables, or
gating state.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import sys
from typing import Any

SCHEMA_VERSION = "epyc.tu_led_1_solve_failure_ledger.v1"

_PASS_TOKENS: frozenset[str] = frozenset(
    {"passed", "pass", "verified", "accepted", "ok", "solved", "success"}
)
_TIMEOUT_TOKENS: frozenset[str] = frozenset(
    {
        "timeout",
        "timed_out",
        "timed-out",
        "wall_timeout",
        "wall-timeout",
        "terminal_timeout",
        "ran_out_of_time",
        "deadline_exceeded",
        "time_limit_exceeded",
        "max_turns",
        "max_steps",
    }
)
_NO_VALID_TOOL_TOKENS: frozenset[str] = frozenset(
    {
        "no_valid_tool_call",
        "invalid_tool_call",
        "malformed_tool_call",
        "tool_parse_error",
        "tool_schema_error",
        "schema_error",
        "parse_fail",
        "parse-fail",
        "parse_failed",
        "parse-failed",
        "parse_error",
        "unparseable",
        "format_error",
        "format-error",
    }
)
_VERIFICATION_TOKENS: frozenset[str] = frozenset(
    {
        "failed_verification",
        "verification",
        "verification_failed",
        "assertion",
        "assertion_failed",
        "test_failure",
        "tests_failed",
        "wrong_answer",
        "grader",
        "grading_failed",
        "rejected",
        "fail",
        "failed",
    }
)
_OTHER_ERROR_TOKENS: frozenset[str] = frozenset(
    {
        "infrastructure",
        "infra_error",
        "server_error",
        "runtime_error",
        "refused",
        "refusal",
        "worker_refused",
        "worker-refused",
        "safety_refusal",
        "safety-refusal",
        "crashed",
        "crash",
        "unresolved_outcome",
    }
)
_TIMEOUT_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "deadline exceeded",
    "504 gateway",
    "ran out of time",
    "max turns",
    "max_turns",
    "time limit",
)
_TOOL_VALIDITY_KEYS: tuple[str, ...] = (
    "valid",
    "is_valid",
    "argument_validation",
    "accepted",
    "schema_valid",
)


class FailureBucket(str, Enum):
    """Canonical task-level terminal outcome buckets for TU-LED-1."""

    PASSED = "passed"
    RAN_OUT_OF_TIME = "ran_out_of_time"
    FAILED_VERIFICATION = "failed_verification"
    NO_VALID_TOOL_CALL = "no_valid_tool_call"
    OTHER_ERROR = "other_error"


FAILING_BUCKETS: tuple[FailureBucket, ...] = (
    FailureBucket.RAN_OUT_OF_TIME,
    FailureBucket.FAILED_VERIFICATION,
    FailureBucket.NO_VALID_TOOL_CALL,
    FailureBucket.OTHER_ERROR,
)


def _round_float(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _strict_int(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    return None


def _strict_float(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(float(value)) and float(value) >= 0.0:
        return round(float(value), 6)
    return None


def _strict_bool(value: Any) -> bool | None:
    if type(value) is bool:
        return value
    return None


def _norm_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().lower().replace(" ", "_")


def _extract_tokens_spent(record: Mapping[str, Any]) -> int | None:
    for key in ("tokens_spent", "total_tokens", "graph_episode_tokens"):
        val = _strict_int(record.get(key))
        if val is not None:
            return val

    usage = record.get("usage")
    if isinstance(usage, Mapping):
        total = _strict_int(usage.get("total_tokens"))
        if total is None:
            total = _strict_int(usage.get("reported_total_tokens"))
        if total is not None:
            return total
        prompt = _strict_int(usage.get("prompt_tokens"))
        completion = _strict_int(usage.get("completion_tokens"))
        if prompt is not None and completion is not None:
            return prompt + completion

    tokens_used = _strict_int(record.get("tokens_used"))
    tokens_generated = _strict_int(record.get("tokens_generated"))
    if tokens_used is not None and tokens_used > 0:
        return tokens_used
    if tokens_generated is not None:
        return tokens_generated
    return tokens_used


def _extract_call_validity(call: Any) -> bool | None:
    if not isinstance(call, Mapping):
        return None
    for key in _TOOL_VALIDITY_KEYS:
        val = _strict_bool(call.get(key))
        if val is not None:
            return val
    return None


def _extract_tool_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    explicit_first = _strict_bool(record.get("first_try_valid_call"))
    if explicit_first is None:
        explicit_first = _strict_bool(record.get("first_try_valid"))
    explicit_had_invalid = _strict_bool(record.get("had_invalid_tool_call"))
    if explicit_had_invalid is None:
        explicit_had_invalid = _strict_bool(record.get("needed_repair"))
    explicit_repaired = _strict_bool(record.get("repair_recovered"))
    if explicit_repaired is None:
        explicit_repaired = _strict_bool(record.get("repaired"))

    tools_used = _strict_int(record.get("tools_used"))
    if tools_used is None:
        tools_used = _strict_int(record.get("tool_calls_attempted"))
    valid_calls = _strict_int(record.get("valid_tool_calls"))
    invalid_calls = _strict_int(record.get("invalid_tool_calls"))
    if invalid_calls is None:
        invalid_calls = _strict_int(record.get("malformed"))
        if invalid_calls is None:
            invalid_calls = _strict_int(record.get("malformed_tool_calls"))

    tool_calls = record.get("tool_calls")
    first_from_calls: bool | None = None
    had_invalid_from_calls: bool | None = None
    repaired_from_calls: bool | None = None
    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
        validities = [_extract_call_validity(c) for c in tool_calls]
        if validities and validities[0] is not None:
            first_from_calls = validities[0]
        known = [v for v in validities if v is not None]
        if known:
            if valid_calls is None:
                valid_calls = sum(1 for v in known if v is True)
            if invalid_calls is None:
                invalid_calls = sum(1 for v in known if v is False)
            if tools_used is None:
                tools_used = len(tool_calls)
            saw_invalid = False
            recovered = False
            for v in validities:
                if v is False:
                    saw_invalid = True
                elif v is True and saw_invalid:
                    recovered = True
            had_invalid_from_calls = saw_invalid
            if saw_invalid:
                repaired_from_calls = recovered

    first_try_valid = explicit_first if explicit_first is not None else first_from_calls

    had_invalid: bool | None
    if explicit_had_invalid is not None:
        had_invalid = explicit_had_invalid
    elif had_invalid_from_calls is not None:
        had_invalid = had_invalid_from_calls
    elif invalid_calls is not None:
        had_invalid = invalid_calls > 0
    elif first_try_valid is False:
        had_invalid = True
    elif first_try_valid is True and invalid_calls == 0:
        had_invalid = False
    else:
        had_invalid = None

    repair_recovered: bool | None
    if explicit_repaired is not None:
        repair_recovered = explicit_repaired
    elif not had_invalid:
        repair_recovered = None
    elif repaired_from_calls is not None:
        repair_recovered = repaired_from_calls
    elif valid_calls is not None:
        repair_recovered = valid_calls > 0
    else:
        repair_recovered = None

    return {
        "first_try_valid_call": first_try_valid,
        "had_invalid_tool_call": had_invalid,
        "repair_recovered": repair_recovered,
        "tools_used": tools_used,
        "valid_tool_calls": valid_calls,
        "invalid_tool_calls": invalid_calls,
    }


def _determine_passed(record: Mapping[str, Any]) -> bool | None:
    for key in ("passed", "task_success", "quality_match", "solved"):
        val = _strict_bool(record.get(key))
        if val is not None:
            return val
    verdict = _norm_token(record.get("verdict"))
    if verdict in _PASS_TOKENS:
        return True
    if verdict in (_TIMEOUT_TOKENS | _NO_VALID_TOOL_TOKENS | _VERIFICATION_TOKENS | _OTHER_ERROR_TOKENS):
        return False
    status = _norm_token(record.get("status"))
    if status in _PASS_TOKENS:
        return True
    if status in (_TIMEOUT_TOKENS | _NO_VALID_TOOL_TOKENS | _VERIFICATION_TOKENS | _OTHER_ERROR_TOKENS):
        return False
    return None


def classify_failure_bucket(
    record: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> FailureBucket:
    """Classify a task outcome into a canonical ``FailureBucket``.

    Can be called with a mapping ``record``, keyword fields, or both (kwargs
    override keys in ``record`` without mutating ``record``).
    """
    merged: dict[str, Any] = dict(record) if record is not None else {}
    merged.update(kwargs)

    for bucket_key in ("bucket", "failure_bucket"):
        raw_bucket = merged.get(bucket_key)
        if isinstance(raw_bucket, FailureBucket):
            return raw_bucket
        norm_b = _norm_token(raw_bucket)
        if norm_b:
            try:
                return FailureBucket(norm_b)
            except ValueError:
                pass

    passed = _determine_passed(merged)
    timed_out = _strict_bool(merged.get("timed_out")) is True or (
        _strict_bool(merged.get("ran_out_of_time")) is True
    )
    completion_state = _norm_token(merged.get("completion_state"))
    status = _norm_token(merged.get("status"))
    verdict = _norm_token(merged.get("verdict"))
    error_type = _norm_token(merged.get("error_type"))
    failure_reason = _norm_token(merged.get("failure_reason"))
    stop_reason = _norm_token(merged.get("stop_reason"))
    error_text = str(merged.get("error") or "").strip()
    error_lower = error_text.lower()

    is_timeout = (
        timed_out
        or completion_state == "terminal_timeout"
        or any(
            tok in _TIMEOUT_TOKENS
            for tok in (status, verdict, error_type, failure_reason, stop_reason)
            if tok
        )
        or any(sub in error_lower for sub in _TIMEOUT_ERROR_SUBSTRINGS)
    )
    if is_timeout:
        return FailureBucket.RAN_OUT_OF_TIME

    has_blocking_error = bool(error_text) or (
        error_type not in ("", "none") and error_type not in _VERIFICATION_TOKENS
    )
    if passed is True and not has_blocking_error:
        return FailureBucket.PASSED

    tool_metrics = _extract_tool_metrics(merged)
    valid_calls = tool_metrics["valid_tool_calls"]
    invalid_calls = tool_metrics["invalid_tool_calls"]
    tools_used = tool_metrics["tools_used"]
    requires_tool_call = _strict_bool(merged.get("requires_tool_call")) is True or (
        _strict_bool(merged.get("expected_tool_call")) is True
    )
    no_valid_flag = _strict_bool(merged.get("no_valid_tool_call")) is True
    edits_applied = _strict_int(merged.get("edits_applied")) or 0

    is_no_valid_tool_call = (
        no_valid_flag
        or any(
            tok in _NO_VALID_TOOL_TOKENS
            for tok in (status, verdict, error_type, failure_reason, stop_reason)
            if tok
        )
        or (requires_tool_call and (valid_calls or 0) == 0)
        or (valid_calls == 0 and ((tools_used or 0) > 0 or (invalid_calls or 0) > 0))
        or ((invalid_calls or 0) > 0 and valid_calls is None and edits_applied == 0 and (tools_used or 0) == 0)
    )
    if is_no_valid_tool_call:
        return FailureBucket.NO_VALID_TOOL_CALL

    failed_verification_flag = (
        _strict_bool(merged.get("failed_verification")) is True
        or _strict_bool(merged.get("verifier_passed")) is False
        or _strict_bool(merged.get("tests_passed")) is False
        or _strict_bool(merged.get("verification_passed")) is False
    )
    if failed_verification_flag or any(
        tok in _VERIFICATION_TOKENS for tok in (error_type, failure_reason) if tok
    ):
        return FailureBucket.FAILED_VERIFICATION

    if any(
        tok in _OTHER_ERROR_TOKENS
        for tok in (status, verdict, error_type, failure_reason, stop_reason)
        if tok
    ) or bool(error_text):
        return FailureBucket.OTHER_ERROR

    if passed is False or verdict in _VERIFICATION_TOKENS or status in _VERIFICATION_TOKENS:
        return FailureBucket.FAILED_VERIFICATION

    return FailureBucket.OTHER_ERROR


@dataclass(frozen=True)
class TaskOutcome:
    """Normalized observe-only outcome for one evaluated task."""

    task_id: str
    passed: bool | None
    bucket: FailureBucket
    tokens_spent: int | None = None
    first_try_valid_call: bool | None = None
    had_invalid_tool_call: bool | None = None
    repair_recovered: bool | None = None
    arm: str | None = None
    suite: str | None = None
    seed: int | None = None
    tools_used: int | None = None
    valid_tool_calls: int | None = None
    invalid_tool_calls: int | None = None
    elapsed_seconds: float | None = None
    error_type: str | None = None
    error: str | None = None
    source_format: str = "generic"

    @property
    def is_failing(self) -> bool:
        return self.bucket != FailureBucket.PASSED

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "bucket": self.bucket.value,
            "tokens_spent": self.tokens_spent,
            "first_try_valid_call": self.first_try_valid_call,
            "had_invalid_tool_call": self.had_invalid_tool_call,
            "repair_recovered": self.repair_recovered,
            "arm": self.arm,
            "suite": self.suite,
            "seed": self.seed,
            "tools_used": self.tools_used,
            "valid_tool_calls": self.valid_tool_calls,
            "invalid_tool_calls": self.invalid_tool_calls,
            "elapsed_seconds": self.elapsed_seconds,
            "error_type": self.error_type,
            "error": self.error,
            "source_format": self.source_format,
        }


class _DictAccessibleMixin:
    """Provide read-only dict-style subscripting over summary dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def __getitem__(self, key: str) -> Any:
        data = self.to_dict()
        if key not in data:
            raise KeyError(key)
        return data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def keys(self) -> Sequence[str]:
        return tuple(self.to_dict().keys())


@dataclass(frozen=True)
class LedgerSummary(_DictAccessibleMixin):
    """Aggregate observe-only failure-ledger summary for a single run/arm."""

    schema: str
    observe_only: bool
    total_tasks: int
    passed_tasks: int
    failing_tasks: int
    pass_rate_pct: float | None
    bucket_counts: dict[str, int]
    bucket_rates_pct: dict[str, float | None]
    first_try_valid_call_pct: float | None
    first_try_valid_call_valid: int
    first_try_valid_call_measured: int
    first_try_valid_call_unmeasured: int
    repair_recovery_pct: float | None
    repair_eligible_tasks: int
    repair_recovered_tasks: int
    repair_unmeasured_tasks: int
    tokens_spent_on_still_failing_tasks: int
    tokens_spent_by_bucket: dict[str, int]
    tokens_spent_total: int
    tokens_spent_on_passed_tasks: int
    failing_tasks_with_known_tokens: int
    failing_tasks_with_unknown_tokens: int
    per_task: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedComparison(_DictAccessibleMixin):
    """Paired baseline-vs-candidate ledger comparison preserving gains & give-backs."""

    schema: str
    observe_only: bool
    paired_tasks: int
    unpaired_baseline_only: list[str]
    unpaired_candidate_only: list[str]
    gains: int
    give_backs: int
    net_gain: int
    unchanged_pass: int
    unchanged_fail: int
    gain_task_ids: list[str]
    give_back_task_ids: list[str]
    bucket_transitions: dict[str, dict[str, int]]
    still_failing_tokens_baseline: int
    still_failing_tokens_candidate: int
    still_failing_tokens_delta: int
    still_failing_tokens_by_bucket_baseline: dict[str, int]
    still_failing_tokens_by_bucket_candidate: dict[str, int]
    first_try_valid_call_pct_baseline: float | None
    first_try_valid_call_pct_candidate: float | None
    first_try_valid_call_pct_delta: float | None
    repair_recovery_pct_baseline: float | None
    repair_recovery_pct_candidate: float | None
    repair_recovery_pct_delta: float | None
    baseline_summary: LedgerSummary
    candidate_summary: LedgerSummary
    per_task_transitions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["baseline_summary"] = self.baseline_summary.to_dict()
        data["candidate_summary"] = self.candidate_summary.to_dict()
        return data


def _extract_task_id(record: Mapping[str, Any]) -> str:
    for key in ("task_id", "question_id", "instance_id", "prompt_id", "case_id", "id"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if type(val) is int:
            return str(val)
    raise ValueError("record is missing a non-empty task identifier (task_id/question_id/instance_id/prompt_id/case_id/id)")


def normalize_record(
    raw: TaskOutcome | Mapping[str, Any],
    *,
    role: str | None = None,
    source_format: str | None = None,
) -> TaskOutcome:
    """Normalize a single task record into a ``TaskOutcome`` without mutating inputs."""
    if isinstance(raw, TaskOutcome):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"expected Mapping or TaskOutcome, got {type(raw).__name__}")

    # Agentic SWE wrapped summary: {"summary": {...}}
    if "summary" in raw and isinstance(raw["summary"], Mapping) and "task_id" not in raw:
        return _normalize_agentic_swe_summary(raw["summary"], source_format=source_format or "agentic_swe_summary")

    # EPYC 3-way record when caller targets a specific role directly
    if "role_results" in raw and isinstance(raw["role_results"], Mapping):
        outcomes = normalize_three_way_record(raw, role=role)
        if not outcomes:
            raise ValueError(f"no role_results matched role={role!r}")
        return outcomes[0]

    task_id = _extract_task_id(raw)
    passed = _determine_passed(raw)
    bucket = classify_failure_bucket(raw)
    if bucket == FailureBucket.PASSED:
        passed = True
    elif passed is None:
        passed = False

    tool_metrics = _extract_tool_metrics(raw)
    tokens_spent = _extract_tokens_spent(raw)
    elapsed = _strict_float(raw.get("elapsed_seconds"))
    if elapsed is None:
        elapsed = _strict_float(raw.get("elapsed_s"))
    if elapsed is None:
        elapsed = _strict_float(raw.get("wall_s"))
    if elapsed is None:
        elapsed = _strict_float(raw.get("server_elapsed_s"))

    arm = raw.get("arm") or raw.get("role")
    suite = raw.get("suite")
    seed = _strict_int(raw.get("seed"))
    error_type = raw.get("error_type")
    error = raw.get("error")

    detected_format = source_format or str(raw.get("source_format") or "generic")
    return TaskOutcome(
        task_id=task_id,
        passed=passed,
        bucket=bucket,
        tokens_spent=tokens_spent,
        first_try_valid_call=tool_metrics["first_try_valid_call"],
        had_invalid_tool_call=tool_metrics["had_invalid_tool_call"],
        repair_recovered=tool_metrics["repair_recovered"],
        arm=str(arm) if isinstance(arm, str) and arm else None,
        suite=str(suite) if isinstance(suite, str) and suite else None,
        seed=seed,
        tools_used=tool_metrics["tools_used"],
        valid_tool_calls=tool_metrics["valid_tool_calls"],
        invalid_tool_calls=tool_metrics["invalid_tool_calls"],
        elapsed_seconds=elapsed,
        error_type=str(error_type) if isinstance(error_type, str) and error_type else None,
        error=str(error) if error is not None and str(error) else None,
        source_format=detected_format,
    )


def _normalize_agentic_swe_summary(
    summary: Mapping[str, Any],
    *,
    turns: Sequence[Mapping[str, Any]] = (),
    source_format: str = "agentic_swe_summary",
) -> TaskOutcome:
    task_id = _extract_task_id(summary)
    status = _norm_token(summary.get("status"))
    edits_applied = _strict_int(summary.get("edits_applied")) or 0
    edits_failed = _strict_int(summary.get("edits_failed")) or 0
    malformed = _strict_int(summary.get("malformed")) or 0
    turns_used = _strict_int(summary.get("turns_used")) or len(turns)

    first_try_valid: bool | None = None
    had_invalid: bool | None = None
    repair_recovered: bool | None = None
    valid_calls: int | None = None
    invalid_calls: int | None = malformed if "malformed" in summary else None

    if turns:
        actions = [_norm_token(t.get("action")) for t in turns if isinstance(t, Mapping)]
        if actions:
            first_try_valid = actions[0] != "malformed"
            saw_malformed = any(a == "malformed" for a in actions)
            had_invalid = saw_malformed
            valid_calls = sum(1 for a in actions if a and a != "malformed")
            invalid_calls = sum(1 for a in actions if a == "malformed")
            if saw_malformed:
                saw_bad = False
                recovered = False
                for a in actions:
                    if a == "malformed":
                        saw_bad = True
                    elif saw_bad and a:
                        recovered = True
                repair_recovered = recovered
    elif turns_used > 0 and "malformed" in summary:
        if malformed == 0:
            first_try_valid = True
            had_invalid = False
        elif edits_applied == 0 and edits_failed == 0:
            first_try_valid = False
            had_invalid = True
            repair_recovered = False
        else:
            had_invalid = True

    passed = _strict_bool(summary.get("passed"))
    if passed is None:
        if status in _PASS_TOKENS or (status in {"submitted", "patch_ready"} and _strict_bool(summary.get("verifier_passed")) is True):
            passed = True
        else:
            passed = False

    synth = dict(summary)
    synth["passed"] = passed
    synth["valid_tool_calls"] = valid_calls if valid_calls is not None else (edits_applied if edits_applied > 0 else None)
    synth["invalid_tool_calls"] = invalid_calls
    synth["tools_used"] = turns_used if turns_used > 0 else None

    bucket = classify_failure_bucket(synth)
    return TaskOutcome(
        task_id=task_id,
        passed=(bucket == FailureBucket.PASSED),
        bucket=bucket,
        tokens_spent=_extract_tokens_spent(summary),
        first_try_valid_call=first_try_valid,
        had_invalid_tool_call=had_invalid,
        repair_recovered=repair_recovered,
        arm=str(summary["arm"]) if isinstance(summary.get("arm"), str) else None,
        suite="swebench",
        seed=_strict_int(summary.get("seed")),
        tools_used=turns_used if turns_used > 0 else None,
        valid_tool_calls=valid_calls,
        invalid_tool_calls=invalid_calls,
        elapsed_seconds=_strict_float(summary.get("wall_s")),
        error_type=status or None,
        error=str(summary.get("error")) if summary.get("error") else None,
        source_format=source_format,
    )


def normalize_three_way_record(
    raw: Mapping[str, Any],
    *,
    role: str | None = None,
) -> list[TaskOutcome]:
    """Extract one or more ``TaskOutcome`` rows from a 3-way/seeding record."""
    question_id = _extract_task_id(raw)
    suite = raw.get("suite")
    role_results = raw.get("role_results")
    if not isinstance(role_results, Mapping):
        raise ValueError("3-way record missing role_results mapping")

    selected_roles = [role] if role is not None else list(role_results.keys())
    outcomes: list[TaskOutcome] = []
    for role_key in selected_roles:
        if role_key not in role_results:
            continue
        payload = role_results[role_key]
        if not isinstance(payload, Mapping):
            continue
        # When projecting a single requested role, preserve raw question_id so
        # paired comparisons across roles share identical task_ids.
        tid = question_id if role is not None or len(role_results) == 1 else f"{question_id}::{role_key}"
        merged = dict(payload)
        merged["task_id"] = tid
        merged["arm"] = role_key
        if suite is not None and "suite" not in merged:
            merged["suite"] = suite
        outcomes.append(normalize_record(merged, source_format="epyc_3way_eval"))
    return outcomes


def _normalize_comparison_payload(payload: Mapping[str, Any]) -> list[TaskOutcome]:
    suite = payload.get("suite")
    results = payload.get("results")
    if not isinstance(results, Sequence):
        return []
    outcomes: list[TaskOutcome] = []
    for item in results:
        if not isinstance(item, Mapping):
            continue
        merged = dict(item)
        if suite is not None and "suite" not in merged:
            merged["suite"] = suite
        if "arm" not in merged and isinstance(item.get("orchestrator_routed_to"), str):
            merged["arm"] = item["orchestrator_routed_to"]
        outcomes.append(normalize_record(merged, source_format="orchestrator_comparison"))
    return outcomes


def _iter_records_from_payload(
    payload: Any,
    *,
    role: str | None = None,
) -> Iterator[TaskOutcome]:
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_records_from_payload(item, role=role)
        return
    if not isinstance(payload, Mapping):
        raise ValueError(f"unsupported JSON record type: {type(payload).__name__}")

    if "role_results" in payload and isinstance(payload["role_results"], Mapping):
        yield from normalize_three_way_record(payload, role=role)
        return

    if "results" in payload and isinstance(payload["results"], list):
        sample = payload["results"][0] if payload["results"] else None
        if isinstance(sample, Mapping) and "role_results" in sample:
            for row in payload["results"]:
                yield from normalize_three_way_record(row, role=role)
            return
        if isinstance(sample, Mapping) and "prompt_id" in sample and "quality_match" in sample:
            yield from _normalize_comparison_payload(payload)
            return
        for row in payload["results"]:
            yield normalize_record(row, role=role)
        return

    for list_key in ("records", "tasks", "rows", "episodes", "per_task"):
        if list_key in payload and isinstance(payload[list_key], list):
            for row in payload[list_key]:
                yield normalize_record(row, role=role)
            return

    yield normalize_record(payload, role=role)


def load_records_with_diagnostics(
    path: str | Path,
    *,
    role: str | None = None,
    skip_malformed: bool = False,
) -> tuple[list[TaskOutcome], list[dict[str, Any]]]:
    """Load and normalize records from a JSON or JSONL file (read-only).

    Returns ``(outcomes, malformed_entries)``. When ``skip_malformed=False``
    (default), invalid JSON or structurally invalid records raise ``ValueError``.
    """
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return [], []

    malformed: list[dict[str, Any]] = []
    outcomes: list[TaskOutcome] = []

    # Full JSON object or array (single-document JSON)
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            items = parsed if isinstance(parsed, list) else [parsed]
            for idx, item in enumerate(items, 1):
                try:
                    outcomes.extend(_iter_records_from_payload(item, role=role))
                except (TypeError, ValueError) as exc:
                    if not skip_malformed:
                        raise ValueError(f"{src}:item {idx}: {exc}") from exc
                    malformed.append({"line": idx, "reason": str(exc)})
            return outcomes, malformed

    # JSONL stream (also handles agentic SWE turn+summary trajectories)
    swe_turns: list[Mapping[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if not skip_malformed:
                raise ValueError(f"{src}:{lineno}: invalid JSON: {exc}") from exc
            malformed.append({"line": lineno, "reason": f"invalid JSON: {exc}"})
            continue
        if not isinstance(obj, Mapping):
            if not skip_malformed:
                raise ValueError(f"{src}:{lineno}: expected JSON object, got {type(obj).__name__}")
            malformed.append({"line": lineno, "reason": f"expected object, got {type(obj).__name__}"})
            continue
        if "turn" in obj and "action" in obj and "task_id" not in obj and "question_id" not in obj:
            swe_turns.append(obj)
            continue
        if "summary" in obj and isinstance(obj["summary"], Mapping) and "task_id" not in obj:
            try:
                outcomes.append(
                    _normalize_agentic_swe_summary(
                        obj["summary"], turns=swe_turns, source_format="agentic_swe_trajectory"
                    )
                )
                swe_turns = []
            except (TypeError, ValueError) as exc:
                if not skip_malformed:
                    raise ValueError(f"{src}:{lineno}: {exc}") from exc
                malformed.append({"line": lineno, "reason": str(exc)})
            continue
        try:
            outcomes.extend(_iter_records_from_payload(obj, role=role))
        except (TypeError, ValueError) as exc:
            if not skip_malformed:
                raise ValueError(f"{src}:{lineno}: {exc}") from exc
            malformed.append({"line": lineno, "reason": str(exc)})

    return outcomes, malformed


def load_records(
    path: str | Path,
    *,
    role: str | None = None,
    skip_malformed: bool = False,
) -> list[TaskOutcome]:
    """Load normalized ``TaskOutcome`` records from a JSON or JSONL file."""
    outcomes, _ = load_records_with_diagnostics(path, role=role, skip_malformed=skip_malformed)
    return outcomes


def compute_ledger_summary(
    records: Iterable[TaskOutcome | Mapping[str, Any]],
) -> LedgerSummary:
    """Compute the observe-only failure ledger summary over normalized task outcomes."""
    outcomes = [normalize_record(rec) for rec in records]
    total = len(outcomes)
    bucket_counts: dict[str, int] = {b.value: 0 for b in FailureBucket}
    tokens_by_bucket: dict[str, int] = {b.value: 0 for b in FailureBucket}

    ft_valid = 0
    ft_measured = 0
    rep_eligible = 0
    rep_recovered = 0
    rep_unmeasured = 0

    failing_known_tokens = 0
    failing_unknown_tokens = 0
    tokens_total = 0
    tokens_passed = 0
    tokens_failing = 0

    per_task: list[dict[str, Any]] = []
    for outcome in outcomes:
        bval = outcome.bucket.value
        bucket_counts[bval] += 1

        if outcome.tokens_spent is not None:
            tokens_total += outcome.tokens_spent
            tokens_by_bucket[bval] += outcome.tokens_spent
            if outcome.is_failing:
                tokens_failing += outcome.tokens_spent
                failing_known_tokens += 1
            else:
                tokens_passed += outcome.tokens_spent
        elif outcome.is_failing:
            failing_unknown_tokens += 1

        if outcome.first_try_valid_call is not None:
            ft_measured += 1
            if outcome.first_try_valid_call:
                ft_valid += 1

        if outcome.had_invalid_tool_call is True:
            if outcome.repair_recovered is not None:
                rep_eligible += 1
                if outcome.repair_recovered:
                    rep_recovered += 1
            else:
                rep_unmeasured += 1

        per_task.append(outcome.to_dict())

    passed_tasks = bucket_counts[FailureBucket.PASSED.value]
    failing_tasks = total - passed_tasks

    bucket_rates = {
        b.value: (_round_float(100.0 * bucket_counts[b.value] / total) if total > 0 else None)
        for b in FailureBucket
    }
    pass_rate = _round_float(100.0 * passed_tasks / total) if total > 0 else None
    ft_pct = _round_float(100.0 * ft_valid / ft_measured) if ft_measured > 0 else None
    rep_pct = _round_float(100.0 * rep_recovered / rep_eligible) if rep_eligible > 0 else None

    return LedgerSummary(
        schema=SCHEMA_VERSION,
        observe_only=True,
        total_tasks=total,
        passed_tasks=passed_tasks,
        failing_tasks=failing_tasks,
        pass_rate_pct=pass_rate,
        bucket_counts=bucket_counts,
        bucket_rates_pct=bucket_rates,
        first_try_valid_call_pct=ft_pct,
        first_try_valid_call_valid=ft_valid,
        first_try_valid_call_measured=ft_measured,
        first_try_valid_call_unmeasured=total - ft_measured,
        repair_recovery_pct=rep_pct,
        repair_eligible_tasks=rep_eligible,
        repair_recovered_tasks=rep_recovered,
        repair_unmeasured_tasks=rep_unmeasured,
        tokens_spent_on_still_failing_tasks=tokens_failing,
        tokens_spent_by_bucket=tokens_by_bucket,
        tokens_spent_total=tokens_total,
        tokens_spent_on_passed_tasks=tokens_passed,
        failing_tasks_with_known_tokens=failing_known_tokens,
        failing_tasks_with_unknown_tokens=failing_unknown_tokens,
        per_task=per_task,
    )


def _index_outcomes(
    outcomes: Sequence[TaskOutcome],
    label: str,
) -> dict[tuple[str, int | None], TaskOutcome]:
    indexed: dict[tuple[str, int | None], TaskOutcome] = {}
    for outcome in outcomes:
        key = (outcome.task_id, outcome.seed)
        if key in indexed:
            raise ValueError(f"duplicate task identity in {label}: task_id={outcome.task_id!r}, seed={outcome.seed!r}")
        indexed[key] = outcome
    return indexed


def _format_pair_id(key: tuple[str, int | None]) -> str:
    task_id, seed = key
    return task_id if seed is None else f"{task_id}#seed={seed}"


def _delta(candidate_val: float | None, baseline_val: float | None) -> float | None:
    if candidate_val is None or baseline_val is None:
        return None
    return _round_float(candidate_val - baseline_val)


def compare_paired_ledgers(
    baseline_records: Iterable[TaskOutcome | Mapping[str, Any]],
    candidate_records: Iterable[TaskOutcome | Mapping[str, Any]],
) -> PairedComparison:
    """Compare baseline vs candidate outcomes with explicit gains AND give-backs."""
    baseline_outcomes = [normalize_record(rec) for rec in baseline_records]
    candidate_outcomes = [normalize_record(rec) for rec in candidate_records]

    baseline_summary = compute_ledger_summary(baseline_outcomes)
    candidate_summary = compute_ledger_summary(candidate_outcomes)

    base_map = _index_outcomes(baseline_outcomes, "baseline")
    cand_map = _index_outcomes(candidate_outcomes, "candidate")

    # Preserve baseline order for paired keys, then append any remaining keys deterministically.
    seen_keys: set[tuple[str, int | None]] = set()
    ordered_keys: list[tuple[str, int | None]] = []
    for o in baseline_outcomes:
        key = (o.task_id, o.seed)
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_keys.append(key)
    for o in candidate_outcomes:
        key = (o.task_id, o.seed)
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_keys.append(key)

    unpaired_baseline_only: list[str] = []
    unpaired_candidate_only: list[str] = []
    gains = 0
    give_backs = 0
    unchanged_pass = 0
    unchanged_fail = 0
    gain_task_ids: list[str] = []
    give_back_task_ids: list[str] = []
    transitions_counter: dict[str, Counter[str]] = defaultdict(Counter)
    per_task_transitions: list[dict[str, Any]] = []

    for key in ordered_keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        label = _format_pair_id(key)
        if b is None:
            unpaired_candidate_only.append(label)
            continue
        if c is None:
            unpaired_baseline_only.append(label)
            continue

        b_pass = b.bucket == FailureBucket.PASSED
        c_pass = c.bucket == FailureBucket.PASSED

        if not b_pass and c_pass:
            gains += 1
            outcome_transition = "gain"
            gain_task_ids.append(label)
        elif b_pass and not c_pass:
            give_backs += 1
            outcome_transition = "give_back"
            give_back_task_ids.append(label)
        elif b_pass and c_pass:
            unchanged_pass += 1
            outcome_transition = "unchanged_pass"
        else:
            unchanged_fail += 1
            outcome_transition = "unchanged_fail"

        transitions_counter[b.bucket.value][c.bucket.value] += 1
        tokens_delta = (
            (c.tokens_spent - b.tokens_spent)
            if (b.tokens_spent is not None and c.tokens_spent is not None)
            else None
        )
        per_task_transitions.append(
            {
                "task_id": b.task_id,
                "seed": b.seed,
                "baseline_bucket": b.bucket.value,
                "candidate_bucket": c.bucket.value,
                "baseline_passed": b_pass,
                "candidate_passed": c_pass,
                "outcome_transition": outcome_transition,
                "bucket_shifted": b.bucket != c.bucket,
                "baseline_tokens_spent": b.tokens_spent,
                "candidate_tokens_spent": c.tokens_spent,
                "tokens_delta": tokens_delta,
                "baseline_first_try_valid_call": b.first_try_valid_call,
                "candidate_first_try_valid_call": c.first_try_valid_call,
                "baseline_repair_recovered": b.repair_recovered,
                "candidate_repair_recovered": c.repair_recovered,
            }
        )

    bucket_transitions = {
        from_b: dict(sorted(to_counts.items()))
        for from_b, to_counts in sorted(transitions_counter.items())
    }
    paired_tasks = gains + give_backs + unchanged_pass + unchanged_fail

    return PairedComparison(
        schema=SCHEMA_VERSION,
        observe_only=True,
        paired_tasks=paired_tasks,
        unpaired_baseline_only=unpaired_baseline_only,
        unpaired_candidate_only=unpaired_candidate_only,
        gains=gains,
        give_backs=give_backs,
        net_gain=gains - give_backs,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        gain_task_ids=gain_task_ids,
        give_back_task_ids=give_back_task_ids,
        bucket_transitions=bucket_transitions,
        still_failing_tokens_baseline=baseline_summary.tokens_spent_on_still_failing_tasks,
        still_failing_tokens_candidate=candidate_summary.tokens_spent_on_still_failing_tasks,
        still_failing_tokens_delta=(
            candidate_summary.tokens_spent_on_still_failing_tasks
            - baseline_summary.tokens_spent_on_still_failing_tasks
        ),
        still_failing_tokens_by_bucket_baseline=dict(baseline_summary.tokens_spent_by_bucket),
        still_failing_tokens_by_bucket_candidate=dict(candidate_summary.tokens_spent_by_bucket),
        first_try_valid_call_pct_baseline=baseline_summary.first_try_valid_call_pct,
        first_try_valid_call_pct_candidate=candidate_summary.first_try_valid_call_pct,
        first_try_valid_call_pct_delta=_delta(
            candidate_summary.first_try_valid_call_pct,
            baseline_summary.first_try_valid_call_pct,
        ),
        repair_recovery_pct_baseline=baseline_summary.repair_recovery_pct,
        repair_recovery_pct_candidate=candidate_summary.repair_recovery_pct,
        repair_recovery_pct_delta=_delta(
            candidate_summary.repair_recovery_pct,
            baseline_summary.repair_recovery_pct,
        ),
        baseline_summary=baseline_summary,
        candidate_summary=candidate_summary,
        per_task_transitions=per_task_transitions,
    )


def _fmt_pct(val: float | None) -> str:
    return "unmeasured" if val is None else f"{val:.2f}%"


def _fmt_opt(val: Any) -> str:
    return "-" if val is None else str(val)


def render_markdown_report(
    report: LedgerSummary | PairedComparison,
    *,
    title: str | None = None,
) -> str:
    """Render a deterministic Markdown ledger report for single-arm or paired mode."""
    lines: list[str] = []
    if isinstance(report, PairedComparison):
        heading = title or "TU-LED-1 Observe-Only Paired Solve-Failure Ledger"
        lines.extend(
            [
                f"# {heading}",
                "",
                f"- Schema: `{report.schema}` (observe-only: `{report.observe_only}`)",
                f"- Paired tasks: **{report.paired_tasks}** (unpaired baseline: {len(report.unpaired_baseline_only)}, unpaired candidate: {len(report.unpaired_candidate_only)})",
                "",
                "## Paired Gains vs Give-Backs",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Gains (`fail -> pass`) | {report.gains} |",
                f"| Give-backs (`pass -> fail`) | {report.give_backs} |",
                f"| Net gain (`gains - give_backs`) | {report.net_gain:+d} |",
                f"| Unchanged pass | {report.unchanged_pass} |",
                f"| Unchanged fail | {report.unchanged_fail} |",
                f"| Still-failing tokens (baseline) | {report.still_failing_tokens_baseline} |",
                f"| Still-failing tokens (candidate) | {report.still_failing_tokens_candidate} |",
                f"| Still-failing tokens delta | {report.still_failing_tokens_delta:+d} |",
                f"| First-try valid call % (baseline -> candidate) | {_fmt_pct(report.first_try_valid_call_pct_baseline)} -> {_fmt_pct(report.first_try_valid_call_pct_candidate)} |",
                f"| Repair recovery % (baseline -> candidate) | {_fmt_pct(report.repair_recovery_pct_baseline)} -> {_fmt_pct(report.repair_recovery_pct_candidate)} |",
                "",
                f"- **Gain task IDs (`fail -> pass`)**: {', '.join(report.gain_task_ids) if report.gain_task_ids else 'none'}",
                f"- **Give-back task IDs (`pass -> fail`)**: {', '.join(report.give_back_task_ids) if report.give_back_task_ids else 'none'}",
                "",
                "## Bucket-to-Bucket Transitions",
                "",
                "| Baseline Bucket | Candidate Bucket | Tasks |",
                "| --- | --- | ---: |",
            ]
        )
        if report.bucket_transitions:
            for from_b, to_map in report.bucket_transitions.items():
                for to_b, count in to_map.items():
                    lines.append(f"| `{from_b}` | `{to_b}` | {count} |")
        else:
            lines.append("| - | - | 0 |")

        lines.extend(
            [
                "",
                "## Failure Buckets & Failing-Task Tokens (Baseline vs Candidate)",
                "",
                "| Bucket | Baseline Tasks | Candidate Tasks | Baseline Tokens | Candidate Tokens |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for bucket in FailureBucket:
            bval = bucket.value
            lines.append(
                f"| `{bval}` | {report.baseline_summary.bucket_counts[bval]} "
                f"| {report.candidate_summary.bucket_counts[bval]} "
                f"| {report.baseline_summary.tokens_spent_by_bucket[bval]} "
                f"| {report.candidate_summary.tokens_spent_by_bucket[bval]} |"
            )

        lines.extend(
            [
                "",
                "## Per-Task Paired Attribution",
                "",
                "| Task ID | Baseline Bucket | Candidate Bucket | Transition | Baseline Tokens | Candidate Tokens |",
                "| --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for row in report.per_task_transitions:
            lines.append(
                f"| `{row['task_id']}` | `{row['baseline_bucket']}` | `{row['candidate_bucket']}` "
                f"| `{row['outcome_transition']}` | {_fmt_opt(row['baseline_tokens_spent'])} "
                f"| {_fmt_opt(row['candidate_tokens_spent'])} |"
            )
        lines.append("")
        return "\n".join(lines)

    if isinstance(report, LedgerSummary):
        heading = title or "TU-LED-1 Observe-Only Solve-Failure Ledger"
        lines.extend(
            [
                f"# {heading}",
                "",
                f"- Schema: `{report.schema}` (observe-only: `{report.observe_only}`)",
                "",
                "## Headline Metrics",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Total tasks | {report.total_tasks} |",
                f"| Passed tasks | {report.passed_tasks} |",
                f"| Failing tasks | {report.failing_tasks} |",
                f"| Pass rate | {_fmt_pct(report.pass_rate_pct)} |",
                f"| First-try valid call % | {_fmt_pct(report.first_try_valid_call_pct)} ({report.first_try_valid_call_valid}/{report.first_try_valid_call_measured}) |",
                f"| Repair recovery % | {_fmt_pct(report.repair_recovery_pct)} ({report.repair_recovered_tasks}/{report.repair_eligible_tasks}) |",
                f"| Tokens spent on still-failing tasks | {report.tokens_spent_on_still_failing_tasks} |",
                "",
                "## Bucket Breakdown",
                "",
                "| Bucket | Tasks | Share | Tokens Spent |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for bucket in FailureBucket:
            bval = bucket.value
            lines.append(
                f"| `{bval}` | {report.bucket_counts[bval]} "
                f"| {_fmt_pct(report.bucket_rates_pct[bval])} "
                f"| {report.tokens_spent_by_bucket[bval]} |"
            )

        lines.extend(
            [
                "",
                "## Per-Task Attribution",
                "",
                "| Task ID | Bucket | Passed | Tokens Spent | First-Try Valid | Repaired | Error Type |",
                "| --- | --- | --- | ---: | --- | --- | --- |",
            ]
        )
        for row in report.per_task:
            lines.append(
                f"| `{row['task_id']}` | `{row['bucket']}` | `{row['passed']}` "
                f"| {_fmt_opt(row['tokens_spent'])} | {_fmt_opt(row['first_try_valid_call'])} "
                f"| {_fmt_opt(row['repair_recovered'])} | {_fmt_opt(row['error_type'])} |"
            )
        lines.append("")
        return "\n".join(lines)

    raise TypeError(f"expected LedgerSummary or PairedComparison, got {type(report).__name__}")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Observe-only task-level solve-failure ledger (TU-LED-1).",
    )
    parser.add_argument("--input", type=Path, help="Single-arm JSON/JSONL input file.")
    parser.add_argument("--baseline", type=Path, help="Baseline JSON/JSONL file for paired comparison.")
    parser.add_argument("--candidate", type=Path, help="Candidate JSON/JSONL file for paired comparison.")
    parser.add_argument("--role", type=str, default=None, help="Optional role filter for single-arm 3-way inputs.")
    parser.add_argument("--baseline-role", type=str, default=None, help="Optional role filter for --baseline 3-way input.")
    parser.add_argument("--candidate-role", type=str, default=None, help="Optional role filter for --candidate 3-way input.")
    parser.add_argument("--out-json", type=Path, default=None, help="Path to write deterministic JSON ledger.")
    parser.add_argument("--out-md", type=Path, default=None, help="Path to write Markdown ledger report.")
    parser.add_argument("--title", type=str, default=None, help="Optional Markdown report title.")
    parser.add_argument("--skip-malformed", action="store_true", help="Skip malformed JSONL lines instead of failing closed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    has_single = args.input is not None
    has_base = args.baseline is not None
    has_cand = args.candidate is not None

    if has_single and (has_base or has_cand):
        parser.error("use either --input OR (--baseline and --candidate), not both")
    if has_base != has_cand:
        parser.error("paired comparison requires both --baseline and --candidate")
    if not has_single and not has_base:
        parser.error("provide either --input OR (--baseline and --candidate)")

    if has_single:
        records = load_records(args.input, role=args.role, skip_malformed=args.skip_malformed)
        report: LedgerSummary | PairedComparison = compute_ledger_summary(records)
    else:
        baseline_records = load_records(
            args.baseline, role=args.baseline_role, skip_malformed=args.skip_malformed
        )
        candidate_records = load_records(
            args.candidate, role=args.candidate_role, skip_malformed=args.skip_malformed
        )
        report = compare_paired_ledgers(baseline_records, candidate_records)

    payload_text = json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n"
    md_text = render_markdown_report(report, title=args.title)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload_text, encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json is None and args.out_md is None:
        sys.stdout.write(payload_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
