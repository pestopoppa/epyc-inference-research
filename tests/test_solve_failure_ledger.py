#!/usr/bin/env python3
"""Unit and CLI tests for TU-LED-1 observe-only solve-failure ledger."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import solve_failure_ledger as sfl  # noqa: E402
from solve_failure_ledger import (  # noqa: E402
    FailureBucket,
    TaskOutcome,
    classify_failure_bucket,
    compare_paired_ledgers,
    compute_ledger_summary,
    load_records,
    load_records_with_diagnostics,
    main,
    normalize_record,
    render_markdown_report,
)


def test_classify_failure_bucket_all_buckets_and_precedence() -> None:
    assert classify_failure_bucket({"passed": True}) == FailureBucket.PASSED
    assert classify_failure_bucket({"verdict": "verified"}) == FailureBucket.PASSED
    assert classify_failure_bucket({"quality_match": True}) == FailureBucket.PASSED

    # Timeout precedence over passed=True or no_valid_tool_call
    assert classify_failure_bucket({"passed": True, "timed_out": True}) == FailureBucket.RAN_OUT_OF_TIME
    assert (
        classify_failure_bucket({"completion_state": "terminal_timeout", "no_valid_tool_call": True})
        == FailureBucket.RAN_OUT_OF_TIME
    )
    assert classify_failure_bucket({"status": "max_turns", "passed": False}) == FailureBucket.RAN_OUT_OF_TIME
    assert (
        classify_failure_bucket({"passed": False, "error": "Request timed out after 120s"})
        == FailureBucket.RAN_OUT_OF_TIME
    )

    # No valid tool call detection across schemas
    assert classify_failure_bucket({"passed": False, "no_valid_tool_call": True}) == FailureBucket.NO_VALID_TOOL_CALL
    assert (
        classify_failure_bucket({"passed": False, "requires_tool_call": True, "valid_tool_calls": 0})
        == FailureBucket.NO_VALID_TOOL_CALL
    )
    assert (
        classify_failure_bucket(
            {"passed": False, "tool_calls": [{"valid": False}, {"valid": False}]}
        )
        == FailureBucket.NO_VALID_TOOL_CALL
    )
    assert (
        classify_failure_bucket({"passed": False, "error_type": "tool_parse_error"})
        == FailureBucket.NO_VALID_TOOL_CALL
    )

    # Verification failures
    assert classify_failure_bucket({"passed": False}) == FailureBucket.FAILED_VERIFICATION
    assert classify_failure_bucket({"verifier_passed": False}) == FailureBucket.FAILED_VERIFICATION
    assert (
        classify_failure_bucket({"passed": False, "error_type": "assertion"})
        == FailureBucket.FAILED_VERIFICATION
    )

    # Other errors (e.g. HTTP 500 infrastructure, refusal, unresolved)
    assert (
        classify_failure_bucket({"passed": False, "error_type": "infrastructure", "error": "500 Internal Server Error"})
        == FailureBucket.OTHER_ERROR
    )
    assert classify_failure_bucket({"verdict": "refused"}) == FailureBucket.OTHER_ERROR
    assert classify_failure_bucket({}) == FailureBucket.OTHER_ERROR


def test_first_try_valid_call_and_repair_recovery_metrics() -> None:
    records = [
        # 1. Valid on first try, passed -> counts in first_try_valid, not repair-eligible
        {
            "task_id": "t1",
            "passed": True,
            "tokens_spent": 100,
            "tool_calls": [{"name": "search", "valid": True}],
        },
        # 2. Invalid first try, repaired on second try, passed -> first_try=False, repaired=True
        {
            "task_id": "t2",
            "passed": True,
            "tokens_spent": 250,
            "tool_calls": [{"name": "search", "valid": False}, {"name": "search", "valid": True}],
        },
        # 3. Invalid first try, never recovered, failed no_valid_tool_call -> first_try=False, repaired=False
        {
            "task_id": "t3",
            "passed": False,
            "tokens_spent": 400,
            "tool_calls": [{"name": "exec", "valid": False}, {"name": "exec", "valid": False}],
        },
        # 4. Valid first try, failed verification -> first_try=True, not repair-eligible
        {
            "task_id": "t4",
            "passed": False,
            "tokens_spent": 300,
            "tool_calls": [{"name": "exec", "valid": True}],
        },
        # 5. Tool validity unmeasured (no tool calls recorded), ran out of time
        {
            "task_id": "t5",
            "passed": False,
            "timed_out": True,
            "tokens_spent": 500,
        },
    ]

    summary = compute_ledger_summary(records)
    assert summary.total_tasks == 5
    assert summary.passed_tasks == 2
    assert summary.failing_tasks == 3
    assert summary.pass_rate_pct == 40.0

    # 2 out of 4 measured tasks had a valid first tool call -> 50.0%
    assert summary.first_try_valid_call_valid == 2
    assert summary.first_try_valid_call_measured == 4
    assert summary.first_try_valid_call_unmeasured == 1
    assert summary.first_try_valid_call_pct == 50.0

    # 2 tasks had invalid tool calls (t2, t3); 1 recovered (t2) -> 50.0%
    assert summary.repair_eligible_tasks == 2
    assert summary.repair_recovered_tasks == 1
    assert summary.repair_recovery_pct == 50.0

    # Tokens spent on still-failing tasks: t3(400) + t4(300) + t5(500) = 1200
    assert summary.tokens_spent_on_still_failing_tasks == 1200
    assert summary.tokens_spent_on_passed_tasks == 350
    assert summary.tokens_spent_total == 1550
    assert summary.tokens_spent_by_bucket == {
        "passed": 350,
        "ran_out_of_time": 500,
        "failed_verification": 300,
        "no_valid_tool_call": 400,
        "other_error": 0,
    }
    assert len(summary.per_task) == 5


def test_tokens_ignore_bools_and_negative_values() -> None:
    records = [
        {"task_id": "t_bool", "passed": False, "tokens_spent": True},
        {"task_id": "t_neg", "passed": False, "tokens_spent": -50},
        {"task_id": "t_usage", "passed": False, "usage": {"prompt_tokens": 120, "completion_tokens": 80}},
    ]
    summary = compute_ledger_summary(records)
    assert summary.tokens_spent_on_still_failing_tasks == 200
    assert summary.failing_tasks_with_known_tokens == 1
    assert summary.failing_tasks_with_unknown_tokens == 2


def test_paired_comparison_gains_givebacks_non_cancellation_and_symmetry() -> None:
    baseline = [
        {"task_id": "t1", "passed": False, "tokens_spent": 300, "first_try_valid_call": False, "had_invalid_tool_call": True, "repair_recovered": False, "no_valid_tool_call": True},
        {"task_id": "t2", "passed": False, "timed_out": True, "tokens_spent": 900},
        {"task_id": "t3", "passed": True, "tokens_spent": 150, "first_try_valid_call": True},
        {"task_id": "t4", "passed": True, "tokens_spent": 120, "first_try_valid_call": True},
        {"task_id": "t5", "passed": False, "tokens_spent": 200},
        {"task_id": "t_base_only", "passed": False, "tokens_spent": 50},
    ]
    candidate = [
        {"task_id": "t1", "passed": True, "tokens_spent": 180, "first_try_valid_call": True},  # gain
        {"task_id": "t2", "passed": True, "tokens_spent": 400, "first_try_valid_call": True},  # gain
        {"task_id": "t3", "passed": False, "timed_out": True, "tokens_spent": 1000},           # give-back
        {"task_id": "t4", "passed": False, "tokens_spent": 250, "no_valid_tool_call": True},   # give-back
        {"task_id": "t5", "passed": False, "timed_out": True, "tokens_spent": 600},            # bucket shift
        {"task_id": "t_cand_only", "passed": True, "tokens_spent": 90},
    ]

    base_snap = copy.deepcopy(baseline)
    cand_snap = copy.deepcopy(candidate)

    cmp_fwd = compare_paired_ledgers(baseline, candidate)
    # Must never mutate inputs
    assert baseline == base_snap
    assert candidate == cand_snap

    # Non-cancellation: 2 gains and 2 give-backs must BOTH appear, even though net_gain == 0
    assert cmp_fwd.paired_tasks == 5
    assert cmp_fwd.gains == 2
    assert cmp_fwd.give_backs == 2
    assert cmp_fwd.net_gain == 0
    assert cmp_fwd.gain_task_ids == ["t1", "t2"]
    assert cmp_fwd.give_back_task_ids == ["t3", "t4"]
    assert cmp_fwd.unchanged_pass == 0
    assert cmp_fwd.unchanged_fail == 1
    assert cmp_fwd.unpaired_baseline_only == ["t_base_only"]
    assert cmp_fwd.unpaired_candidate_only == ["t_cand_only"]

    assert cmp_fwd.bucket_transitions == {
        "failed_verification": {"ran_out_of_time": 1},
        "no_valid_tool_call": {"passed": 1},
        "passed": {"no_valid_tool_call": 1, "ran_out_of_time": 1},
        "ran_out_of_time": {"passed": 1},
    }
    assert cmp_fwd.still_failing_tokens_baseline == 1450  # 300 + 900 + 200 + 50
    assert cmp_fwd.still_failing_tokens_candidate == 1850  # 1000 + 250 + 600
    assert cmp_fwd.still_failing_tokens_delta == 400

    # Symmetry under baseline <-> candidate swap
    cmp_rev = compare_paired_ledgers(candidate, baseline)
    assert cmp_rev.gains == cmp_fwd.give_backs
    assert cmp_rev.give_backs == cmp_fwd.gains
    assert cmp_rev.net_gain == -cmp_fwd.net_gain
    assert cmp_rev.still_failing_tokens_baseline == cmp_fwd.still_failing_tokens_candidate
    assert cmp_rev.still_failing_tokens_candidate == cmp_fwd.still_failing_tokens_baseline
    assert cmp_rev.still_failing_tokens_delta == -cmp_fwd.still_failing_tokens_delta
    for from_b, to_map in cmp_fwd.bucket_transitions.items():
        for to_b, count in to_map.items():
            assert cmp_rev.bucket_transitions[to_b][from_b] == count


def test_paired_comparison_rejects_duplicate_task_and_supports_seeds() -> None:
    with pytest.raises(ValueError, match="duplicate task identity"):
        compare_paired_ledgers(
            [{"task_id": "dup", "passed": True}, {"task_id": "dup", "passed": False}],
            [{"task_id": "dup", "passed": True}],
        )

    cmp_seeded = compare_paired_ledgers(
        [
            {"task_id": "q1", "seed": 1, "passed": False, "tokens_spent": 100},
            {"task_id": "q1", "seed": 2, "passed": True, "tokens_spent": 80},
        ],
        [
            {"task_id": "q1", "seed": 1, "passed": True, "tokens_spent": 90},
            {"task_id": "q1", "seed": 2, "passed": False, "tokens_spent": 110},
        ],
    )
    assert cmp_seeded.paired_tasks == 2
    assert cmp_seeded.gains == 1
    assert cmp_seeded.give_backs == 1
    assert cmp_seeded.gain_task_ids == ["q1#seed=1"]
    assert cmp_seeded.give_back_task_ids == ["q1#seed=2"]


def test_empty_and_malformed_record_handling(tmp_path: Path) -> None:
    empty_summary = compute_ledger_summary([])
    assert empty_summary.total_tasks == 0
    assert empty_summary.pass_rate_pct is None
    assert empty_summary.first_try_valid_call_pct is None
    assert empty_summary.repair_recovery_pct is None
    assert empty_summary.tokens_spent_on_still_failing_tasks == 0

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n  \n", encoding="utf-8")
    assert load_records(empty_file) == []

    malformed_file = tmp_path / "mixed.jsonl"
    malformed_file.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "ok1", "passed": True, "tokens_spent": 42}),
                "{not valid json",
                json.dumps([1, 2, 3]),
                json.dumps({"passed": False}),  # missing task_id
                json.dumps({"task_id": "ok2", "passed": False, "tokens_spent": 99}),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_records(malformed_file)

    loaded, errors = load_records_with_diagnostics(malformed_file, skip_malformed=True)
    assert [r.task_id for r in loaded] == ["ok1", "ok2"]
    assert len(errors) == 3

    # Non-finite float resilience
    outcome = normalize_record(
        {"task_id": "nan_case", "passed": False, "elapsed_seconds": math.nan, "tokens_spent": 10}
    )
    assert outcome.elapsed_seconds is None
    assert outcome.tokens_spent == 10


def test_native_epyc_schemas_and_agentic_swe_trajectory(tmp_path: Path) -> None:
    # 1. EPYC 3-way JSONL schema
    three_way_file = tmp_path / "3way.jsonl"
    three_way_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "suite": "mbpp",
                        "question_id": "mbpp_1",
                        "role_results": {
                            "frontdoor:direct": {
                                "passed": False,
                                "error": None,
                                "error_type": "none",
                                "tokens_generated": 210,
                                "tools_used": 0,
                            },
                            "frontdoor:repl": {
                                "passed": True,
                                "error": None,
                                "error_type": "none",
                                "tokens_generated": 150,
                                "tools_used": 1,
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "suite": "gpqa",
                        "question_id": "gpqa_1",
                        "role_results": {
                            "frontdoor:direct": {
                                "passed": True,
                                "error": None,
                                "error_type": "none",
                                "tokens_generated": 110,
                            },
                            "frontdoor:repl": {
                                "passed": False,
                                "error": "Server error '500 Internal Server Error'",
                                "error_type": "infrastructure",
                                "tokens_generated": 0,
                            },
                        },
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    direct = load_records(three_way_file, role="frontdoor:direct")
    repl = load_records(three_way_file, role="frontdoor:repl")
    cmp_3way = compare_paired_ledgers(direct, repl)
    assert cmp_3way.gains == 1
    assert cmp_3way.give_backs == 1
    assert cmp_3way.bucket_transitions == {
        "failed_verification": {"passed": 1},
        "passed": {"other_error": 1},
    }
    # 3-way files do not carry schema-level tool validation -> must remain unmeasured (None)
    assert cmp_3way.first_try_valid_call_pct_baseline is None
    assert cmp_3way.repair_recovery_pct_baseline is None

    # 2. Agentic SWE trajectory JSONL
    swe_file = tmp_path / "swe_traj.jsonl"
    swe_file.write_text(
        "\n".join(
            [
                json.dumps({"turn": 1, "action": "malformed"}),
                json.dumps({"turn": 2, "action": "bash"}),
                json.dumps(
                    {
                        "summary": {
                            "instance_id": "django__django-1",
                            "status": "max_turns",
                            "turns_used": 2,
                            "edits_applied": 0,
                            "edits_failed": 0,
                            "malformed": 1,
                            "wall_s": 12.5,
                        }
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    swe_outcomes = load_records(swe_file)
    assert len(swe_outcomes) == 1
    assert isinstance(swe_outcomes[0], TaskOutcome)
    assert swe_outcomes[0].bucket == FailureBucket.RAN_OUT_OF_TIME
    assert swe_outcomes[0].first_try_valid_call is False
    assert swe_outcomes[0].had_invalid_tool_call is True
    assert swe_outcomes[0].repair_recovered is True


def test_cli_end_to_end_single_and_paired(tmp_path: Path) -> None:
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    base_path.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "t1", "passed": False, "tokens_spent": 120, "no_valid_tool_call": True, "first_try_valid_call": False, "had_invalid_tool_call": True, "repair_recovered": False}),
                json.dumps({"task_id": "t2", "passed": True, "tokens_spent": 80, "first_try_valid_call": True}),
            ]
        ),
        encoding="utf-8",
    )
    cand_path.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "t1", "passed": True, "tokens_spent": 100, "first_try_valid_call": False, "had_invalid_tool_call": True, "repair_recovered": True}),
                json.dumps({"task_id": "t2", "passed": False, "timed_out": True, "tokens_spent": 500, "first_try_valid_call": True}),
            ]
        ),
        encoding="utf-8",
    )

    single_json = tmp_path / "single.json"
    single_md = tmp_path / "single.md"
    assert main(["--input", str(base_path), "--out-json", str(single_json), "--out-md", str(single_md)]) == 0
    single_data = json.loads(single_json.read_text(encoding="utf-8"))
    assert single_data["schema"] == sfl.SCHEMA_VERSION
    assert single_data["observe_only"] is True
    assert single_data["tokens_spent_on_still_failing_tasks"] == 120
    assert "no_valid_tool_call" in single_md.read_text(encoding="utf-8")

    pair_json = tmp_path / "pair.json"
    pair_md = tmp_path / "pair.md"
    assert (
        main(
            [
                "--baseline",
                str(base_path),
                "--candidate",
                str(cand_path),
                "--out-json",
                str(pair_json),
                "--out-md",
                str(pair_md),
            ]
        )
        == 0
    )
    pair_data = json.loads(pair_json.read_text(encoding="utf-8"))
    assert pair_data["gains"] == 1
    assert pair_data["give_backs"] == 1
    assert pair_data["net_gain"] == 0
    assert pair_data["still_failing_tokens_baseline"] == 120
    assert pair_data["still_failing_tokens_candidate"] == 500
    pair_md_text = pair_md.read_text(encoding="utf-8")
    assert "Gains (`fail -> pass`)" in pair_md_text
    assert "Give-backs (`pass -> fail`)" in pair_md_text

    # Markdown renderer works directly on summary & comparison objects
    md_from_obj = render_markdown_report(compute_ledger_summary(load_records(base_path)))
    assert "Headline Metrics" in md_from_obj

    with pytest.raises(SystemExit):
        main(["--baseline", str(base_path)])


def test_real_recorded_3way_eval_artifact_replay_if_present() -> None:
    artifact = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "eval" / "3way_20260410_080518.jsonl"
    if not artifact.is_file():
        pytest.skip("recorded 3way eval artifact not present in this checkout")
    direct = load_records(artifact, role="frontdoor:direct")
    repl = load_records(artifact, role="frontdoor:repl")
    cmp = compare_paired_ledgers(direct, repl)
    assert cmp.paired_tasks == 99
    assert cmp.gains == 14
    assert cmp.give_backs == 25
    assert cmp.net_gain == -11
    assert cmp.still_failing_tokens_baseline > 0
    assert cmp.still_failing_tokens_candidate > 0
