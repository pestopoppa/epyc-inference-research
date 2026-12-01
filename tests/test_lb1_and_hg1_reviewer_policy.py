"""Unit tests for LB-1 RD-12 regression attribution and HG-1 threshold policy."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from scripts.eval import hg1_confidence_threshold_policy as hg1
from scripts.eval import lb1_rd12_regression_attribution as lb1
from scripts.eval import rcp_two_regime_monitor as rcp


# ---------------------------------------------------------------------------
# LB-1: RD-12 Regression Attribution Tests
# ---------------------------------------------------------------------------


def test_lb1_additivity_invariant_across_all_call_types():
    cfg = lb1.AttributionModelConfig(
        prefill_tps=200.0,
        decode_tps=20.0,
        min_prompt_tokens=60,
        min_output_tokens=12,
        uncontended_plan_review_service_ms=1800.0,
    )
    calls = [
        # 1. Dedicated RD-12 style uncontended call
        lb1.ReviewCallRecord(
            call_id="c1",
            session_id="s1",
            task_id="t1",
            domain="code",
            role="architect_general",
            mode="review_candidate",
            status="request_changes",
            wall_ms=8050.0,
            latency_ms=8000.0,
            tokens_in=260,
            tokens_out=52,
            assumed_uncontended=True,
        ),
        # 2. Server-timed call with prompt_ms + predicted_ms + residual queue
        lb1.ReviewCallRecord(
            call_id="c2",
            session_id="s2",
            task_id="t2",
            domain="code",
            role="architect_critic",
            mode="serving_call",
            status="ok",
            wall_ms=45000.0,
            latency_ms=45000.0,
            tokens_in=24060,
            tokens_out=64,
            prompt_ms=35000.0,
            predicted_ms=5000.0,
            assumed_uncontended=False,
        ),
        # 3. Region lock timeout call
        lb1.ReviewCallRecord(
            call_id="c3",
            session_id="s3",
            task_id="t3",
            domain="chat",
            role="architect_general",
            mode="serving_call",
            status="error",
            wall_ms=180000.0,
            latency_ms=180000.0,
            tokens_in=0,
            tokens_out=0,
            is_model_call_failure=True,
            is_lock_timeout=True,
        ),
    ]
    cohort = lb1.attribute_cohort("mixed_test", calls, n_tasks=3, baseline_off_wall_ms=1.5, config=cfg)
    assert cohort.additivity_error_ms < 1e-9
    assert (
        cohort.prompt_count_ms + cohort.prompt_length_ms + cohort.architect_queue_ms
        == pytest.approx(cohort.total_wall_ms, abs=1e-9)
    )
    assert (
        cohort.prompt_count_share + cohort.prompt_length_share + cohort.architect_queue_share
        == pytest.approx(1.0, abs=1e-9)
    )
    assert cohort.net_regression_ms == pytest.approx(cohort.total_wall_ms - 1.5, abs=1e-9)


def test_lb1_dominance_ranking_separates_count_length_and_queue_regimes():
    cfg = lb1.AttributionModelConfig(prefill_tps=250.0, decode_tps=20.0, min_prompt_tokens=60, min_output_tokens=12)

    count_calls = [
        lb1.ReviewCallRecord(
            call_id=f"cnt-{i}",
            session_id=f"s-{i}",
            task_id=f"t-{i}",
            domain="chat",
            role="architect_general",
            mode="review_candidate",
            status="approve",
            wall_ms=7005.0,
            latency_ms=7000.0,
            tokens_in=90,
            tokens_out=20,
            assumed_uncontended=True,
        )
        for i in range(10)
    ]
    c_attr = lb1.attribute_cohort("count_dom", count_calls, n_tasks=10, config=cfg)
    assert c_attr.dominant_driver == "plan_review_prompt_count"
    assert c_attr.prompt_count_share > 0.85

    length_calls = [
        lb1.ReviewCallRecord(
            call_id=f"len-{i}",
            session_id=f"s-{i}",
            task_id=f"t-{i}",
            domain="code",
            role="architect_critic",
            mode="serving_call",
            status="ok",
            wall_ms=42050.0,
            latency_ms=42050.0,
            tokens_in=24000,
            tokens_out=64,
            prompt_ms=36000.0,
            predicted_ms=6000.0,
        )
        for i in range(5)
    ]
    l_attr = lb1.attribute_cohort("length_dom", length_calls, n_tasks=5, config=cfg)
    assert l_attr.dominant_driver == "prompt_length_prefill_decode"
    assert l_attr.prompt_length_share > 0.90

    queue_calls = [
        lb1.ReviewCallRecord(
            call_id=f"q-{i}",
            session_id=f"s-{i}",
            task_id=f"t-{i}",
            domain="live",
            role="architect_general",
            mode="plan_review",
            status="ok",
            wall_ms=181000.0,
            latency_ms=181000.0,
            tokens_in=150,
            tokens_out=30,
            assumed_uncontended=False,
        )
        for i in range(5)
    ]
    q_attr = lb1.attribute_cohort("queue_dom", queue_calls, n_tasks=5, config=cfg)
    assert q_attr.dominant_driver == "architect_queueing_contention"
    assert q_attr.architect_queue_share > 0.95


def test_lb1_counterfactual_reduces_calls_and_wall_deterministically():
    calls = [
        lb1.ReviewCallRecord(
            call_id=f"rd-{i}",
            session_id=f"rr50-rr50-{i:03d}",
            task_id=f"rr50-{i:03d}",
            domain="chat",
            role="architect_general",
            mode="review_candidate",
            status="request_changes",
            wall_ms=8020.0,
            latency_ms=8015.0,
            tokens_in=192,
            tokens_out=42,
            assumed_uncontended=True,
        )
        for i in range(50)
    ]
    sim_a = lb1.simulate_lb3_counterfactual(calls, sample_rate=0.25, sampling_seed=0, quick_mode_enabled=True)
    sim_b = lb1.simulate_lb3_counterfactual(calls, sample_rate=0.25, sampling_seed=0, quick_mode_enabled=True)
    assert sim_a == sim_b
    assert sim_a["retained_calls"] < sim_a["baseline_calls"]
    assert sim_a["counterfactual_wall_ms"] < sim_a["baseline_wall_ms"]
    assert sim_a["wall_reduction_pct"] > 70.0


def test_lb1_ingests_real_rd12_and_live_artifacts():
    if not lb1.DEFAULT_RD12_SHADOW_REPORT.exists():
        pytest.skip("epyc-orchestrator RD-12 artifacts not present")

    report = lb1.run_full_lb1_analysis()
    audit = report["rd12_telemetry_audit"]
    assert audit["raw_reported_n_decisions"] == 137
    assert audit["dedup_logical_calls"] == 50
    assert audit["double_counting_ratio_latency"] == pytest.approx(2.0, rel=1e-4)
    assert audit["double_counting_ratio_tokens_in"] == pytest.approx(2.0, rel=1e-4)

    primary = report["rd12_primary_attribution"]
    assert primary["n_calls"] == 50
    assert primary["additivity_error_ms"] < 1e-6
    assert primary["dominant_driver"] == "plan_review_prompt_count"
    assert primary["decomposition_shares"]["architect_queue_share"] < 0.01

    live = report["live_and_serving_regimes"]
    assert live["events_post_rd12_aug28"]["dominant_driver"] == "architect_queueing_contention"
    assert live["serving_calls_architect_general"]["dominant_driver"] == "architect_queueing_contention"
    assert live["serving_calls_architect_critic"]["dominant_driver"] == "prompt_length_prefill_decode"


# ---------------------------------------------------------------------------
# HG-1: Per-Domain Confidence Threshold Policy Tests
# ---------------------------------------------------------------------------


def test_hg1_wilson_and_metric_parity_with_rcp_two_regime_monitor():
    lo, hi = hg1.wilson_interval(48, 48)
    assert lo > 0.92 and hi == pytest.approx(1.0)
    assert hg1.wilson_interval(0, 0) == (0.0, 1.0)

    # Synthetic reviewer decisions with well-separated confidence.
    rows = []
    for i in range(60):
        # 30 low-conf wrong/rejects, 30 high-conf right/approves
        if i < 30:
            rows.append(
                {
                    "domain": "code",
                    "decision": "approve" if i % 2 == 0 else "reject",
                    "gold_label": "reject" if i % 2 == 0 else "accept",
                    "confidence": 0.65,
                    "reviewer_model_quant": "test_rev",
                }
            )
        else:
            rows.append(
                {
                    "domain": "code",
                    "decision": "approve",
                    "gold_label": "accept",
                    "confidence": 0.95,
                    "reviewer_model_quant": "test_rev",
                }
            )

    curve = hg1.build_reliability_curve(rows, domain="code", exact_points=True, min_domain_n=30, min_bucket_n=20)
    assert curve.n_calibrated == 60
    corrs = [0] * 30 + [1] * 30
    confs = [0.65] * 30 + [0.95] * 30
    assert curve.ece == pytest.approx(rcp.compute_ece(corrs, confs, n_bins=10), abs=1e-9)
    assert curve.brier == pytest.approx(rcp.compute_brier_score(corrs, confs), abs=1e-9)
    assert curve.roc_auc_verdict_correctness == pytest.approx(rcp.compute_roc_auc(corrs, confs), abs=1e-9)


def test_hg1_insufficient_n_and_pending_domains_fail_closed():
    small_rows = [
        {
            "domain": "math",
            "decision": "approve",
            "gold_label": "accept",
            "confidence": 0.98,
            "reviewer_model_quant": "test_rev",
        }
        for _ in range(12)
    ]
    small_curve = hg1.build_reliability_curve(
        small_rows, domain="math", exact_points=True, min_domain_n=30, min_bucket_n=20
    )
    assert small_curve.insufficient_n is True
    assert small_curve.calibration_status == "INSUFFICIENT_N"
    small_policy = hg1.synthesize_domain_threshold_policy(small_curve, min_domain_n=30, min_bucket_n=20)
    assert small_policy.status == "INSUFFICIENT_N"
    assert small_policy.auto_accept_threshold is None
    assert small_policy.require_objective_verifier_or_human_gate is True

    empty_curve = hg1.build_reliability_curve([], domain="thinking")
    assert empty_curve.calibration_status == "CALIBRATION_PENDING_POST_RELAUNCH"
    empty_policy = hg1.synthesize_domain_threshold_policy(empty_curve)
    assert empty_policy.status == "CALIBRATION_PENDING_POST_RELAUNCH"
    assert empty_policy.auto_accept_threshold is None


def test_hg1_intake_1502_held_out_split_and_no_sharpening_rules():
    fit_rows = [{"candidate_id": "c1", "source_group": "suite_a"}]
    overlap_id = [{"candidate_id": "c1", "source_group": "suite_b"}]
    overlap_group = [{"candidate_id": "c2", "source_group": "suite_a"}]
    disjoint = [{"candidate_id": "c2", "source_group": "suite_b"}]

    hg1.validate_held_out_calibration_split(fit_rows, disjoint)
    with pytest.raises(rcp.PolicyViolationError, match="intake-1502"):
        hg1.validate_held_out_calibration_split(fit_rows, overlap_id)
    with pytest.raises(rcp.PolicyViolationError, match="intake-1502"):
        hg1.validate_held_out_calibration_split(fit_rows, overlap_group)

    with pytest.raises(rcp.PolicyViolationError, match="Sharpening temperature"):
        hg1.apply_temperature_scaling([0.8, 0.9], temperature=0.5)

    # Fit on overconfident probabilities: T >= 1.0 must never sharpen below 1.0.
    best_t, pre_nll, post_nll = hg1.fit_temperature_no_sharpening(
        [0.95] * 20 + [0.95] * 20,
        [1] * 20 + [0] * 20,
        fit_rows=fit_rows,
        eval_rows=disjoint,
    )
    assert best_t >= 1.0
    assert post_nll <= pre_nll + 1e-12


def test_hg1_calibrated_policy_synthesis_and_hg2_hg3_override_invariance():
    # Construct a genuinely calibrated domain curve (low ECE, high Wilson lower bound at 0.95).
    rows = []
    for i in range(40):
        # Bucket 0.70: 28/40 = 70% accurate
        is_good = i < 28
        rows.append(
            {
                "domain": "code",
                "decision": "approve" if is_good else "reject",
                "gold_label": "accept" if is_good else "accept",  # 12 FR, 0 FA
                "confidence": 0.70,
            }
        )
    for i in range(50):
        # Bucket 0.95: 49/50 = 98% accurate (Wilson lo ~ 0.895 >= 0.85, FA = 0)
        is_ok = i < 49
        rows.append(
            {
                "domain": "code",
                "decision": "approve" if is_ok else "reject",
                "gold_label": "accept",
                "confidence": 0.95,
            }
        )

    curve = hg1.build_reliability_curve(rows, domain="code", exact_points=True, min_domain_n=30, min_bucket_n=20)
    assert curve.ece is not None and curve.ece <= 0.05
    policy = hg1.synthesize_domain_threshold_policy(curve, min_domain_n=30, min_bucket_n=20)
    assert policy.status == "CALIBRATED_ACTIVE"
    assert policy.auto_accept_threshold == pytest.approx(0.95)
    assert policy.require_objective_verifier_or_human_gate is False

    # Normal high-confidence approve with no conflict auto-accepts.
    ok_res = hg1.evaluate_threshold_decision(
        policy,
        reviewer_decision="approve",
        confidence=0.98,
        verifier_conclusiveness="conclusive",
        verifier_outcome="pass",
    )
    assert ok_res.auto_accepted is True
    assert ok_res.policy_action == "AUTO_ACCEPT"

    # HG-3 invariance: every protected action escalates even at confidence=1.0.
    for pa in sorted(hg1.HG3_PROTECTED_ACTION_CLASSES):
        pa_res = hg1.evaluate_threshold_decision(
            policy,
            reviewer_decision="approve",
            confidence=1.0,
            protected_action_class=pa,
        )
        assert pa_res.escalated is True
        assert pa_res.auto_accepted is False
        assert pa_res.reason_code == "PROTECTED_ACTION_GATE"

    # HG-2 invariance: conclusive verifier disagreement overrides auto_accept even at confidence=1.0.
    fa_conflict = hg1.evaluate_threshold_decision(
        policy,
        reviewer_decision="approve",
        confidence=1.0,
        verifier_conclusiveness="conclusive",
        verifier_outcome="fail",
    )
    assert fa_conflict.escalated is True
    assert fa_conflict.auto_accepted is False
    assert fa_conflict.rd3_event == "fa_candidate"
    assert fa_conflict.reason_code == "VERIFIER_DISAGREEMENT_CONCLUSIVE"

    fr_conflict = hg1.evaluate_threshold_decision(
        policy,
        reviewer_decision="reject",
        confidence=0.99,
        verifier_conclusiveness="conclusive",
        verifier_outcome="pass",
    )
    assert fr_conflict.escalated is True
    assert fr_conflict.rd3_event == "fr_candidate"

    # Inconclusive verifier stays with the calibrated reviewer policy.
    inconc = hg1.evaluate_threshold_decision(
        policy,
        reviewer_decision="approve",
        confidence=0.97,
        verifier_conclusiveness="inconclusive",
        verifier_outcome="fail",
    )
    assert inconc.auto_accepted is True
    assert inconc.escalated is False


def test_hg1_ingests_real_h4_h5_artifacts_from_disk():
    ablation_dir = Path("/workspace/repos/epyc-inference-research/data/reviewer_model_ablations")
    if not ablation_dir.exists():
        pytest.skip("H4/H5 ablation artifacts not present")

    report = hg1.run_full_hg1_analysis()
    assert report["total_h4_h5_rows_on_disk"] == 482
    assert report["per_domain_policies"]["code"]["status"] == "OBSERVED_MISCALIBRATED_FAIL_CLOSED"
    assert report["per_domain_policies"]["code"]["auto_accept_threshold"] is None
    assert math.isfinite(report["per_domain_curves"]["code"]["ece"])

    for pending_dom in ("chat", "general", "hotpotqa", "instruction_precision", "math", "simpleqa", "thinking"):
        assert report["per_domain_policies"][pending_dom]["status"] == "CALIBRATION_PENDING_POST_RELAUNCH"
        assert report["per_domain_policies"][pending_dom]["auto_accept_threshold"] is None
