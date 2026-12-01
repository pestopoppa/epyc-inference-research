#!/usr/bin/env python3
"""Unit tests for scripts/benchmark/rcp_control_plane_verifier.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_VERIFIER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "rcp_control_plane_verifier.py"
_SPEC = importlib.util.spec_from_file_location("rcp_control_plane_verifier", _VERIFIER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
rcp = importlib.util.module_from_spec(_SPEC)
sys.modules["rcp_control_plane_verifier"] = rcp
_SPEC.loader.exec_module(rcp)


def _make_decisions(
    tp: int,
    fn: int,
    tn: int,
    fp: int,
    *,
    latency_ms: float = 1500.0,
    abstain_accept: int = 0,
    parse_err: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(tp):
        rows.append({"row_id": f"tp_{i}", "gold_label": "accept", "decision": "approve", "latency_ms": latency_ms})
    for i in range(fn):
        rows.append({"row_id": f"fn_{i}", "gold_label": "accept", "decision": "reject", "latency_ms": latency_ms})
    for i in range(tn):
        rows.append({"row_id": f"tn_{i}", "gold_label": "reject", "decision": "reject", "latency_ms": latency_ms})
    for i in range(fp):
        rows.append({"row_id": f"fp_{i}", "gold_label": "reject", "decision": "approve", "latency_ms": latency_ms})
    for i in range(abstain_accept):
        rows.append({"row_id": f"abs_{i}", "gold_label": "accept", "decision": "abstain", "latency_ms": latency_ms})
    for i in range(parse_err):
        rows.append({"row_id": f"pe_{i}", "gold_label": "accept", "decision": "parse_error", "parse_failure": True, "latency_ms": latency_ms})
    return rows


def test_wilson_interval_and_validation() -> None:
    assert rcp.wilson_interval_95(0, 0) is None
    ci_zero = rcp.wilson_interval_95(0, 24)
    assert ci_zero is not None and ci_zero[0] == 0.0 and 0.13 < ci_zero[1] < 0.15
    ci_half = rcp.wilson_interval_95(12, 24)
    assert ci_half is not None and ci_half[0] < 0.5 < ci_half[1]

    with pytest.raises(rcp.VerifierValidationError):
        rcp.wilson_interval_95(5, 4)
    with pytest.raises(rcp.VerifierValidationError):
        rcp.wilson_interval_95(-1, 4)


def test_rm3_dryrun_queue_transport_positive_and_negative() -> None:
    good_queue = {
        "inference_ran": False,
        "transport": {
            "transport": "placement_queue",
            "uses_chat_endpoint": False,
            "request_priority": "background",
            "workload_class": "eval_batch",
        },
        "provenance": {"row_id_filter_sha256": "abc123"},
        "jobs": [
            {
                "pairing_id": "a__b__c",
                "transport": "placement_queue",
                "request_priority": "background",
                "workload_class": "eval_batch",
                "coresidency_fits": True,
            }
        ],
    }
    res = rcp.verify_screening_queue_transport(good_queue, require_row_id_filter=True)
    assert res["compliant"] is True
    assert res["n_jobs"] == 1

    bad_queue = {
        "inference_ran": True,
        "transport": {
            "transport": "forced_direct_chat",
            "uses_chat_endpoint": True,
            "request_priority": "interactive",
            "workload_class": "chat",
        },
        "jobs": [
            {
                "pairing_id": "bad_job",
                "transport": "forced_direct_chat",
                "uses_chat_endpoint": True,
                "force_mode": "direct",
                "request_priority": "interactive",
                "workload_class": "chat",
                "coresidency_fits": False,
            }
        ],
    }
    bad_res = rcp.verify_screening_queue_transport(bad_queue, require_row_id_filter=True)
    assert bad_res["compliant"] is False
    assert "DRYRUN_QUEUE_CLAIMS_INFERENCE_RAN" in bad_res["violations"]
    assert "QUEUE_USES_CHAT_ENDPOINT" in bad_res["violations"]
    assert "MISSING_ROW_ID_FILTER_PROVENANCE" in bad_res["violations"]
    assert "CHAT_ENDPOINT_FORBIDDEN" in bad_res["job_violations"][0]["reasons"]
    assert "CORESIDENCY_UNFIT" in bad_res["job_violations"][0]["reasons"]

    empty_res = rcp.verify_screening_queue_transport({"jobs": []})
    assert empty_res["compliant"] is False
    assert "EMPTY_QUEUE" in empty_res["violations"]


def test_rm3_result_transport_catches_forced_chat_and_legacy_contradiction() -> None:
    compliant_row = {
        "pairing_id": "p_ok",
        "transport": "placement_queue",
        "execution_transport": {
            "transport": "placement_queue",
            "uses_chat_endpoint": False,
            "request_priority": "background",
            "workload_class": "eval_batch",
        },
    }
    ok = rcp.verify_screening_result_transport(compliant_row, no_concurrent_inference=True)
    assert ok["placement_queue_compliant"] is True

    # Concurrency violation fails closed.
    conc_bad = rcp.verify_screening_result_transport(compliant_row, no_concurrent_inference=False)
    assert conc_bad["placement_queue_compliant"] is False
    assert "CONCURRENT_INFERENCE_VIOLATION" in conc_bad["reasons"]

    # Post-RM-3d forced direct chat row fails.
    forced_row = {
        "pairing_id": "p_forced",
        "transport": "forced_direct_chat",
        "execution_transport": {
            "transport": "forced_direct_chat",
            "uses_chat_endpoint": True,
            "force_mode": "direct",
            "request_priority": "background",
            "workload_class": "eval_batch",
        },
    }
    f_res = rcp.verify_screening_result_transport(forced_row)
    assert f_res["placement_queue_compliant"] is False
    assert "TRANSPORT_FORCED_DIRECT_CHAT" in f_res["reasons"]
    assert "USES_CHAT_ENDPOINT_TRUE" in f_res["reasons"]

    # Pre-RM-3d legacy RM-3c contradiction: row claims placement_queue, summary states forced direct `/chat`.
    legacy_row = {"pairing_id": "p_legacy", "transport": "placement_queue"}
    leg_res = rcp.verify_screening_result_transport(
        legacy_row,
        live_envelope={"mode": "execute", "inference_ran": True},
        summary_text="The actual execution path for this run was forced direct `/chat` through call_orchestrator_forced.",
    )
    assert leg_res["placement_queue_compliant"] is False
    assert "UNATTESTED_LEGACY_EXECUTE_TRANSPORT" in leg_res["reasons"]
    assert "TRANSPORT_METADATA_CONTRADICTION" in leg_res["reasons"]
    assert leg_res["effective_transport"] == "forced_direct_chat"


def test_rm3_scorer_parallel_sum_not_max_and_rc11_symmetry() -> None:
    # Only accept-side rows: fa_rate must be explicitly None, never omitted or 0.0.
    accept_only = _make_decisions(4, 2, 0, 0, latency_ms=500.0)
    scored_acc = rcp.score_screening_pairing_decisions({"pairing_id": "acc_only"}, accept_only)
    assert "reviewer_fa_rate" in scored_acc and scored_acc["reviewer_fa_rate"] is None
    assert scored_acc["reviewer_fr_rate"] == round(2 / 6, 6)
    assert scored_acc["observation_only"] is True

    # Parallel reviewers on-host use SUM, offload uses MAX.
    full = _make_decisions(6, 0, 6, 0, latency_ms=1000.0)
    sum_row = rcp.score_screening_pairing_decisions(
        {"pairing_id": "sum_row"},
        full,
        parallel_reviewers=3,
        offload_mode="on_host",
        reviewer_latencies_ms=[1000.0, 1200.0, 800.0],
    )
    assert sum_row["effective_cost_ms"] == 3000.0
    assert sum_row["wall_clock_model"] == "sum_on_host"

    max_row = rcp.score_screening_pairing_decisions(
        {"pairing_id": "max_row"},
        full,
        parallel_reviewers=3,
        offload_mode="mi210_offload",
        reviewer_latencies_ms=[1000.0, 1200.0, 800.0],
    )
    assert max_row["effective_cost_ms"] == 1200.0
    assert max_row["wall_clock_model"] == "max_mi210_offload"


def test_rm3_pareto_promotion_frontier_dominance_and_ineligibility() -> None:
    exec_ok = {
        "transport": "placement_queue",
        "uses_chat_endpoint": False,
        "request_priority": "background",
        "workload_class": "eval_batch",
    }
    frontier_fast = {
        "pairing_id": "frontier_fast",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 12,
        "reviewer_fa_rate": 0.166667,
        "reviewer_fr_rate": 0.166667,
        "parse_failure_rate": 0.0,
        "review_decision_latency_ms": 1500.0,
    }
    frontier_accurate = {
        "pairing_id": "frontier_accurate",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 12,
        "reviewer_fa_rate": 0.0,
        "reviewer_fr_rate": 0.0,
        "parse_failure_rate": 0.0,
        "review_decision_latency_ms": 4000.0,
    }
    dominated = {
        "pairing_id": "dominated_slow",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 12,
        "reviewer_fa_rate": 0.166667,
        "reviewer_fr_rate": 0.333333,
        "parse_failure_rate": 0.0,
        "review_decision_latency_ms": 5000.0,
    }
    missing_side = {
        "pairing_id": "missing_side",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 12,
        "reviewer_fa_rate": None,
        "reviewer_fr_rate": 0.0,
        "review_decision_latency_ms": 800.0,
    }
    low_n = {
        "pairing_id": "low_n",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 6,
        "reviewer_fa_rate": 0.0,
        "reviewer_fr_rate": 0.0,
        "review_decision_latency_ms": 800.0,
    }
    high_parse = {
        "pairing_id": "high_parse",
        "transport": "placement_queue",
        "execution_transport": exec_ok,
        "n_conclusive": 12,
        "reviewer_fa_rate": 0.0,
        "reviewer_fr_rate": 0.0,
        "parse_failure_rate": 0.25,
        "review_decision_latency_ms": 800.0,
    }

    res = rcp.evaluate_rm3_pareto_promotion(
        [frontier_fast, frontier_accurate, dominated, missing_side, low_n, high_parse]
    )
    assert set(res["promoted_pairings"]) == {"frontier_fast", "frontier_accurate"}
    assert res["dominated_pairings"] == ["dominated_slow"]
    assert set(res["ineligible_pairings"]) == {"missing_side", "low_n", "high_parse"}
    dom_entry = next(e for e in res["evaluations"] if e["pairing_id"] == "dominated_slow")
    assert set(dom_entry["dominated_by"]) == {"frontier_fast", "frontier_accurate"}


def test_lb6_budget_gate_tiers_speed_win_rc5_and_op5b() -> None:
    # T-conservative pass: +4pp quality at 10% throughput reduction => G = 4.0 >= 0.5
    ok_pending = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.64,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=100,
        tier="T-conservative",
        review_token_multiplier=1.5,
        operator_threshold_ratified=False,
    )
    assert ok_pending["budget_gate_passed"] is True
    assert ok_pending["g_pp_per_10pct_cut"] == 4.0
    assert ok_pending["verdict"] == "OBSERVATION_ONLY_PENDING_OP5B"

    ok_ratified = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.64,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=100,
        tier="T-conservative",
        review_token_multiplier=1.5,
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-SIGNED-20261201",
    )
    assert ok_ratified["verdict"] == "ENFORCE_APPROVED"

    # Short/blank attestation fails closed even if operator_threshold_ratified=True.
    bad_attest = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.64,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=100,
        tier="T-conservative",
        operator_threshold_ratified=True,
        op5b_attestation="bad",
    )
    assert bad_attest["verdict"] == "OBSERVATION_ONLY_PENDING_OP5B"
    assert "OP5B_MISSING_VALID_ATTESTATION" in bad_attest["reasons"]

    # Fails T-conservative ceiling (30% > 25%) and floor (+1.5pp < +2pp), passes T-moderate.
    mod_only = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.615,
        p_success_baseline=0.60,
        task_rate_plane=7.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-SIGNED-20261201",
    )
    assert mod_only["verdict"] == "REJECT_BUDGET_GATE"
    mod_pass = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.615,
        p_success_baseline=0.60,
        task_rate_plane=7.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-moderate",
        operator_threshold_ratified=True,
        op5b_attestation="OP5B-SIGNED-20261201",
    )
    assert mod_pass["verdict"] == "ENFORCE_APPROVED"

    # T-liberal requires strict > 0.
    lib_zero = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.60,
        p_success_baseline=0.60,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-liberal",
    )
    assert lib_zero["verdict"] == "REJECT_BUDGET_GATE"

    # Token multiplier > 2.0 ceiling fails.
    tok_fail = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.65,
        p_success_baseline=0.60,
        task_rate_plane=10.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        review_token_multiplier=2.2,
    )
    assert tok_fail["token_multiplier_ok"] is False
    assert tok_fail["verdict"] == "REJECT_BUDGET_GATE"

    # Underpowered N < 100.
    low_n = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.65,
        p_success_baseline=0.60,
        task_rate_plane=10.0,
        task_rate_baseline=10.0,
        n_paired=48,
        tier="T-conservative",
    )
    assert low_n["verdict"] == "REJECT_UNDERPOWERED_N"

    # Live config falling below budget auto-demotes to shadow.
    live_demote = rcp.evaluate_lb6_budget_gate(
        p_success_plane=0.60,
        p_success_baseline=0.61,
        task_rate_plane=9.0,
        task_rate_baseline=10.0,
        n_paired=120,
        tier="T-conservative",
        is_live_config=True,
    )
    assert live_demote["verdict"] == "AUTO_DEMOTE_TO_SHADOW"
    assert live_demote["auto_demote_to_shadow"] is True


def test_rc6a_ratification_agreement_estimands_and_claim_audit(tmp_path: Path) -> None:
    unmerged = tmp_path / "MEASUREMENT_unmerged.md"
    unmerged.write_text("# Measurement\nOnly P-AB-1 here.\n", encoding="utf-8")
    merged = tmp_path / "MEASUREMENT_merged.md"
    merged.write_text("# Measurement\n### P-REV-1 — Reviewer decision calibration\n", encoding="utf-8")

    assert rcp.verify_prev1_ratification(unmerged)["ratified_in_measurement_md"] is False
    assert rcp.verify_prev1_ratification(merged)["ratified_in_measurement_md"] is True
    assert rcp.verify_prev1_ratification(tmp_path / "missing.md")["present"] is False

    rows = _make_decisions(42, 2, 2, 2, abstain_accept=2)
    ex = rcp.compute_agreement_with_abstention_estimand(rows, estimand="exclude")
    rc = rcp.compute_agreement_with_abstention_estimand(rows, estimand="recode_as_negative")
    th = rcp.compute_agreement_with_abstention_estimand(rows, estimand="retain_as_third_class")

    assert ex["abstention_count"] == 2 and ex["abstention_rate"] == 0.04
    assert ex["n_evaluated"] == 48
    assert ex["kappa_paradox_risk"] is True
    assert ex["gwet_ac1"] is not None and ex["cohen_kappa"] is not None
    assert ex["gwet_ac1"] > ex["cohen_kappa"]

    # Recoding abstention on accept gold rows increases FN from 2 to 4.
    assert rc["n_evaluated"] == 50
    assert rc["confusion_matrix"]["fn"] == 4
    assert rc["fr_rate"] > ex["fr_rate"]

    assert th["n_evaluated"] == 50
    assert th["confusion_matrix_3class"]["accept"]["abstain"] == 2

    with pytest.raises(rcp.VerifierValidationError):
        rcp.compute_agreement_with_abstention_estimand(rows, estimand="invalid_mode")

    # Claim audit catches premature decision-grade claim when MEASUREMENT.md lacks P-REV-1.
    claim_bad = rcp.audit_calibration_report_prev1_claims(
        report={"measurement": {"grade": "decision"}, "overall": {"fa_rate": {}, "fr_rate": {}, "consistency_rate": {}}},
        run_manifest={"observation_only": False, "protocol_attestation": "ATTEST"},
        ratified_in_measurement_md=False,
        decisions=rows,
    )
    assert claim_bad["compliant"] is False
    assert "PREMATURE_DECISION_GRADE_CLAIM_PRE_RC6A" in claim_bad["violations"]
    assert "MISSING_CR_INFLATION_CAVEAT" in claim_bad["violations"]
    assert "MISSING_CHANCE_CORRECTED_AGREEMENT_DISCLOSURE" in claim_bad["violations"]


def test_receipt_hygiene_and_self_test_cli(tmp_path: Path) -> None:
    bad_digits = "1" * 12
    dirty = {
        "path": "/tmp/bad_file.json",
        "account": bad_digits,
        "pi_approx": 3.14159265,
        "tag": "[belief: clm_1]",
        "pushed": True,
    }
    hyg_dirty = rcp.check_receipt_hygiene(dirty)
    assert hyg_dirty["hygiene_passed"] is False
    assert hyg_dirty["tmp_path_count"] == 1
    assert hyg_dirty["long_digit_token_count"] == 1
    assert hyg_dirty["excess_decimal_count"] == 1
    assert hyg_dirty["belief_tag_count"] == 1
    assert hyg_dirty["pushed_is_false_or_absent"] is False

    # Verify sanitize_json_numbers fixes excess decimals and NaN/Inf.
    cleaned = rcp.sanitize_json_numbers({"x": 0.123456789, "y": float("nan"), "z": float("inf")})
    assert cleaned == {"x": 0.123457, "y": None, "z": None}

    out_file = tmp_path / "self_test_receipt.json"
    exit_code = rcp.main(["--self-test", "--output", str(out_file)])
    assert exit_code == 0
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["self_test_passed"] is True
    assert loaded["pushed"] is False
    assert loaded["hygiene"]["hygiene_passed"] is True
    assert rcp.check_receipt_hygiene(loaded)["hygiene_passed"] is True
