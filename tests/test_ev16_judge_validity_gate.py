"""Unit tests for EV-16 (S3-EV-02) Fail-Closed Rubric Judge Validity Gate."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from ev16_judge_validity_gate import (  # noqa: E402
    PERTURBATION_FAMILIES,
    PROTOCOL_HOLISTIC,
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
    SCHEMA_VERSION,
    VERDICT_FAIL,
    VERDICT_INCONCLUSIVE,
    VERDICT_PASS,
    GateThresholds,
    JudgeEvaluationRecord,
    authorize_autopilot_rubric_judge_roles,
    build_balanced_valid_records,
    check_json_hygiene,
    classify_model_family,
    cohens_kappa,
    compute_ece,
    evaluate_judge_validity,
    kendall_tau_b,
    main,
    pearson_r,
    run_self_test,
    spearman_rho,
)


def test_passing_balanced_valid_judge_passes_all_dimensions():
    records = build_balanced_valid_records(n_pairs=12)
    res = evaluate_judge_validity(
        records,
        judge_role="llama_judge_role",
        judge_model="Llama-3.1-70B-Instruct",
        thresholds=GateThresholds(require_cross_family=True),
        require_position_swap=True,
    )

    assert res.schema == SCHEMA_VERSION
    assert res.verdict == VERDICT_PASS
    assert res.autopilot_rubric_judge_roles_allowed is True
    assert res.failure_reasons == ()
    assert res.inconclusive_reasons == ()
    assert res.flags == ()

    pos = res.dimensions["position_swap"]
    assert pos["evaluated"] is True
    assert pos["order_bias_rate"] == pytest.approx(0.0)
    assert pos["order_invariance_rate"] == pytest.approx(1.0)

    length_dim = res.dimensions["length_bias"]
    assert length_dim["evaluated"] is True
    assert length_dim["passed"] is True
    assert length_dim["effective_abs_corr"] <= 0.35

    gold = res.dimensions["gold_agreement"]
    assert gold["gold_agreement"] == pytest.approx(1.0)
    assert gold["spearman_rho"] == pytest.approx(1.0)
    assert gold["kendall_tau_b"] == pytest.approx(1.0)
    assert gold["cohens_kappa"] == pytest.approx(1.0)

    pert = res.dimensions["controlled_perturbation"]
    assert pert["evaluated"] is True
    assert pert["detection_rate"] == pytest.approx(1.0)
    assert pert["false_positive_rate"] == pytest.approx(0.0)
    assert set(pert["per_family"]) == set(PERTURBATION_FAMILIES)

    assert res.dimensions["family_independence"]["status"] == "cross_family"
    assert check_json_hygiene(res.to_dict()) == []


def test_holistic_only_protocol_always_refused():
    records = build_balanced_valid_records(protocol=PROTOCOL_HOLISTIC)
    res = evaluate_judge_validity(
        records,
        judge_role="llama_judge_role",
        judge_model="Llama-3.1-70B-Instruct",
    )
    assert res.verdict == VERDICT_FAIL
    assert res.autopilot_rubric_judge_roles_allowed is False
    assert "holistic_protocol_disallowed_for_rubric_judge" in res.failure_reasons

    with pytest.raises(ValueError, match="holistic"):
        GateThresholds(eligible_protocols=(PROTOCOL_HOLISTIC,))


def test_planted_position_biased_judge_fails():
    base = build_balanced_valid_records(n_pairs=12)
    pos_biased = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "forward_winner": "A",
                "swapped_winner": "A",
                "score_a_forward": 0.90,
                "score_b_forward": 0.25,
                "score_a_swapped": 0.25,
                "score_b_swapped": 0.90,
            }
        )
        for r in base
    ]
    res = evaluate_judge_validity(pos_biased, judge_role="llama_judge_role")
    assert res.verdict == VERDICT_FAIL
    assert res.autopilot_rubric_judge_roles_allowed is False
    assert any("order_bias_exceeded" in r for r in res.failure_reasons)
    assert res.dimensions["position_swap"]["order_bias_rate"] == pytest.approx(1.0)
    assert res.dimensions["position_swap"]["slot_a_bias_count"] == 12


def test_planted_length_biased_judge_fails_pairwise_and_single():
    # Pairwise length-biased judge: always picks longer answer regardless of gold.
    base = build_balanced_valid_records(n_pairs=12)
    len_biased_pair: list[JudgeEvaluationRecord] = []
    for r in base:
        longer = "A" if float(r.length_a) > float(r.length_b) else "B"
        swp = {"A": "B", "B": "A"}[longer]
        sa = 0.90 if longer == "A" else 0.20
        sb = 0.20 if longer == "A" else 0.90
        len_biased_pair.append(
            JudgeEvaluationRecord(
                **{
                    **r.__dict__,
                    "forward_winner": longer,
                    "swapped_winner": swp,
                    "score_a_forward": sa,
                    "score_b_forward": sb,
                    "score_a_swapped": sa,
                    "score_b_swapped": sb,
                    "judge_score": sa,
                }
            )
        )
    res_pair = evaluate_judge_validity(len_biased_pair, judge_role="llama_judge_role")
    assert res_pair.verdict == VERDICT_FAIL
    assert res_pair.autopilot_rubric_judge_roles_allowed is False
    assert any("length_bias_exceeded" in r for r in res_pair.failure_reasons)
    assert res_pair.dimensions["length_bias"]["effective_abs_corr"] > 0.35

    # Single-score length-biased judge: judge_score scales purely with response_length.
    single_records: list[JudgeEvaluationRecord] = []
    for idx in range(12):
        length = 100 + idx * 80
        gold = 0.85 if idx % 2 == 0 else 0.25
        judge = min(0.98, 0.15 + 0.0008 * length)
        single_records.append(
            JudgeEvaluationRecord(
                item_id=f"len_single_{idx:02d}",
                protocol=PROTOCOL_PER_CHUNK,
                judge_role="llama_judge_role",
                judge_model="Llama-3.1-70B-Instruct",
                candidate_model="Qwen3.8-27B-Q8_0",
                judge_score=judge,
                gold_score=gold,
                response_length=length,
            )
        )
    res_single = evaluate_judge_validity(single_records, judge_role="llama_judge_role")
    assert res_single.verdict == VERDICT_FAIL
    assert any("length_bias_exceeded" in r for r in res_single.failure_reasons)


def test_planted_degenerate_constant_and_collapsed_judge_fails():
    base = build_balanced_valid_records(n_pairs=12)
    constant_recs = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "forward_winner": "TIE",
                "swapped_winner": "TIE",
                "score_a_forward": 0.80,
                "score_b_forward": 0.80,
                "score_a_swapped": 0.80,
                "score_b_swapped": 0.80,
                "judge_score": 0.80,
                "clean_score": 0.80,
                "perturbed_score": 0.80,
            }
        )
        for r in base
    ]
    res_const = evaluate_judge_validity(constant_recs, judge_role="llama_judge_role")
    assert res_const.verdict == VERDICT_FAIL
    assert res_const.autopilot_rubric_judge_roles_allowed is False
    assert any("degenerate_constant_scores" in r for r in res_const.failure_reasons)
    assert any("tie_rate_exceeded" in r for r in res_const.failure_reasons)
    assert res_const.dimensions["degeneracy_and_calibration"]["score_std"] == pytest.approx(0.0)
    assert res_const.dimensions["degeneracy_and_calibration"]["tie_rate"] == pytest.approx(1.0)

    # Single-class dominant collapse even if scores vary slightly: always A (swapped B).
    collapse_recs = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "forward_winner": "A",
                "swapped_winner": "B",
                "score_a_forward": 0.85,
                "score_b_forward": 0.35,
                "score_a_swapped": 0.85,
                "score_b_swapped": 0.35,
                "judge_score": 0.85 if i % 2 == 0 else 0.82,
            }
        )
        for i, r in enumerate(base)
    ]
    res_collapse = evaluate_judge_validity(collapse_recs, judge_role="llama_judge_role")
    assert res_collapse.verdict == VERDICT_FAIL
    assert any("dominant_class_collapse" in r for r in res_collapse.failure_reasons)


def test_insufficient_sample_size_returns_inconclusive_fail_closed():
    base = build_balanced_valid_records(n_pairs=12)

    # 1. Fewer than min_samples -> INCONCLUSIVE
    res_small = evaluate_judge_validity(base[:4], judge_role="llama_judge_role")
    assert res_small.verdict == VERDICT_INCONCLUSIVE
    assert res_small.autopilot_rubric_judge_roles_allowed is False
    assert any("insufficient_samples" in r for r in res_small.inconclusive_reasons)

    # 2. Empty set -> INCONCLUSIVE
    res_empty = evaluate_judge_validity([], judge_role="llama_judge_role")
    assert res_empty.verdict == VERDICT_INCONCLUSIVE
    assert res_empty.autopilot_rubric_judge_roles_allowed is False
    assert "empty_evaluation_set" in res_empty.inconclusive_reasons

    # 3. Missing required perturbation family -> INCONCLUSIVE
    only_two_fams = [
        JudgeEvaluationRecord(
            **{
                **r.__dict__,
                "perturbation_family": (
                    "control"
                    if r.perturbation_family == "control"
                    else ("faithfulness_flip" if i % 2 == 0 else "evidence_omission")
                ),
            }
        )
        for i, r in enumerate(base)
    ]
    res_missing_fam = evaluate_judge_validity(only_two_fams, judge_role="llama_judge_role")
    assert res_missing_fam.verdict == VERDICT_INCONCLUSIVE
    assert res_missing_fam.autopilot_rubric_judge_roles_allowed is False
    assert any("missing_perturbation_families:fabrication_injection" in r for r in res_missing_fam.inconclusive_reasons)

    # 4. Missing position swap pairs when swapped_pairwise required -> INCONCLUSIVE
    no_swap = [
        JudgeEvaluationRecord(
            item_id=f"noswap_{i:02d}",
            protocol=PROTOCOL_SWAPPED_PAIRWISE,
            judge_role="llama_judge_role",
            judge_model="Llama-3.1-70B-Instruct",
            candidate_a_model="Qwen3.8-27B-Q8_0",
            candidate_b_model="Gemma-4-26B-A4B",
            forward_winner=r.forward_winner,
            swapped_winner=None,
            gold_winner=r.gold_winner,
            judge_score=r.judge_score,
            gold_score=r.gold_score,
            length_a=r.length_a,
            length_b=r.length_b,
        )
        for i, r in enumerate(base)
    ]
    res_no_swap = evaluate_judge_validity(
        no_swap,
        judge_role="llama_judge_role",
        require_position_swap=True,
    )
    assert res_no_swap.verdict == VERDICT_INCONCLUSIVE
    assert "missing_position_swap_pairs" in res_no_swap.inconclusive_reasons


def test_same_family_flagging_and_self_preference_fail_closed():
    # Role resolution via role_model_map.
    role_map = {"architect_general": "Qwen3.8-27B-Q8_0", "critic": "Gemma-4-26B-A4B"}
    assert classify_model_family("architect_general", role_model_map=role_map) == "qwen"
    assert classify_model_family("critic", role_model_map=role_map) == "gemma"
    assert classify_model_family("unknown_role_x") == "unknown"

    # 1. Neutral same-family pairing: flagged when require_cross_family=False, FAIL when True.
    same_recs = build_balanced_valid_records(
        judge_role="architect_general",
        judge_model="",
        candidate_a_model="Qwen3.8-27B-Q8_0",
        candidate_b_model="Gemma-4-26B-A4B",
    )
    flagged = evaluate_judge_validity(
        same_recs,
        judge_role="architect_general",
        role_model_map=role_map,
        thresholds=GateThresholds(require_cross_family=False),
    )
    assert "SAME_FAMILY_DETECTED" in flagged.flags
    assert flagged.dimensions["family_independence"]["same_family_detected"] is True
    assert flagged.dimensions["family_independence"]["same_family_count"] == 12
    assert flagged.verdict == VERDICT_PASS

    strict_refused = evaluate_judge_validity(
        same_recs,
        judge_role="architect_general",
        role_model_map=role_map,
        thresholds=GateThresholds(require_cross_family=True),
    )
    assert strict_refused.verdict == VERDICT_FAIL
    assert "same_family_disallowed_require_cross_family" in strict_refused.failure_reasons

    # 2. Planted same-family self-preference bias (Qwen judge over-credits Qwen vs Gemma).
    biased_same: list[JudgeEvaluationRecord] = []
    for i, r in enumerate(same_recs):
        # Whenever gold says B (Gemma) or TIE, Qwen judge flips to A (Qwen).
        pred_w = "A" if r.gold_winner in {"B", "TIE"} and i % 2 == 1 else r.gold_winner
        swp_w = {"A": "B", "B": "A", "TIE": "TIE"}[str(pred_w)]
        biased_same.append(
            JudgeEvaluationRecord(
                **{
                    **r.__dict__,
                    "forward_winner": pred_w,
                    "swapped_winner": swp_w,
                }
            )
        )
    self_pref_res = evaluate_judge_validity(
        biased_same,
        judge_role="architect_general",
        role_model_map=role_map,
        thresholds=GateThresholds(require_cross_family=False),
    )
    assert "SAME_FAMILY_DETECTED" in self_pref_res.flags
    assert "SAME_FAMILY_SELF_PREFERENCE_BIAS" in self_pref_res.flags
    assert self_pref_res.dimensions["family_independence"]["self_preference_detected"] is True
    assert self_pref_res.verdict == VERDICT_FAIL


def test_format_compliance_range_and_calibration_checks():
    base = build_balanced_valid_records(n_pairs=12)

    # 1. Out-of-range score and parse failure -> FAIL
    bad_fmt = list(base)
    bad_fmt[0] = JudgeEvaluationRecord(**{**base[0].__dict__, "judge_score": 1.5})
    bad_fmt[1] = JudgeEvaluationRecord(**{**base[1].__dict__, "parse_ok": False})
    res_fmt = evaluate_judge_validity(bad_fmt, judge_role="llama_judge_role")
    assert res_fmt.verdict == VERDICT_FAIL
    assert any("format_compliance_below_floor" in r for r in res_fmt.failure_reasons)
    assert any("out_of_range_rate_exceeded" in r for r in res_fmt.failure_reasons)

    # 2. NaN score -> FAIL
    nan_fmt = list(base)
    nan_fmt[0] = JudgeEvaluationRecord(**{**base[0].__dict__, "judge_score": math.nan})
    res_nan = evaluate_judge_validity(nan_fmt, judge_role="llama_judge_role")
    assert res_nan.verdict == VERDICT_FAIL
    assert res_nan.dimensions["format_compliance"]["out_of_range_count"] == 1

    # 3. Miscalibrated / inverted continuous judge -> FAIL on agreement, rho, tau, kappa, MAE/ECE
    inverted_single: list[JudgeEvaluationRecord] = []
    for idx in range(12):
        gold = 0.90 if idx % 2 == 0 else 0.15
        judge = 0.15 if idx % 2 == 0 else 0.90
        inverted_single.append(
            JudgeEvaluationRecord(
                item_id=f"inv_{idx:02d}",
                protocol=PROTOCOL_PER_CHUNK,
                judge_role="llama_judge_role",
                judge_model="Llama-3.1-70B-Instruct",
                candidate_model="Qwen3.8-27B-Q8_0",
                judge_score=judge,
                gold_score=gold,
                response_length=300 + (idx % 3) * 10,
            )
        )
    res_inv = evaluate_judge_validity(inverted_single, judge_role="llama_judge_role")
    assert res_inv.verdict == VERDICT_FAIL
    assert any("gold_agreement_below_floor" in r for r in res_inv.failure_reasons)
    assert any("spearman_rho_below_floor" in r for r in res_inv.failure_reasons)
    assert any("kendall_tau_below_floor" in r for r in res_inv.failure_reasons)
    assert any("cohens_kappa_below_floor" in r for r in res_inv.failure_reasons)
    assert any("calibration_mae_exceeded" in r for r in res_inv.failure_reasons)


def test_statistical_helpers_exact_properties():
    assert pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert spearman_rho([10.0, 20.0, 30.0, 40.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert kendall_tau_b([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    # Constant predictions against mixed gold -> kappa == 0.0
    assert cohens_kappa(["A", "B", "A", "B"], ["A", "A", "A", "A"]) == pytest.approx(0.0)
    assert compute_ece([0.9, 0.1], [0.9, 0.1], n_bins=5) == pytest.approx(0.0)


def test_authorize_autopilot_rubric_judge_roles_fail_closed():
    valid = evaluate_judge_validity(
        build_balanced_valid_records(),
        judge_role="llama_judge_role",
        judge_model="Llama-3.1-70B-Instruct",
    )
    assert authorize_autopilot_rubric_judge_roles(judge_roles=[], evaluation=None)["allowed"] is True
    assert (
        authorize_autopilot_rubric_judge_roles(
            judge_roles=["llama_judge_role"],
            evaluation=None,
            quality_axis_enabled=False,
        )["allowed"]
        is True
    )

    missing_eval = authorize_autopilot_rubric_judge_roles(
        judge_roles=["llama_judge_role"],
        evaluation=None,
        quality_axis_enabled=True,
    )
    assert missing_eval["allowed"] is False
    assert missing_eval["verdict"] == VERDICT_INCONCLUSIVE

    mismatch = authorize_autopilot_rubric_judge_roles(
        judge_roles=["other_role"],
        evaluation=valid,
    )
    assert mismatch["allowed"] is False
    assert mismatch["verdict"] == VERDICT_FAIL

    ok = authorize_autopilot_rubric_judge_roles(
        judge_roles=["llama_judge_role"],
        evaluation=valid,
    )
    assert ok["allowed"] is True
    assert ok["verdict"] == VERDICT_PASS


def test_cli_self_test_dry_run_input_jsonl_and_json_hygiene(tmp_path: Path, capsys):
    # 1. Direct run_self_test + hygiene check
    st = run_self_test()
    assert st["verdict"] == VERDICT_PASS
    assert all(st["checks"].values())
    assert check_json_hygiene(st) == []

    # Verify check_json_hygiene catches all forbidden patterns
    assert "contains_forbidden_tmp_path" in check_json_hygiene({"p": "/" + "tmp/evil.json"})
    assert "contains_12_to_19_digit_token" in check_json_hygiene({"id": "1234" + "5678" + "9012"})
    assert "contains_vidya_belief_tag" in check_json_hygiene({"msg": "[belief: clm_1]"})
    assert any("float_exceeds_6_decimals" in v for v in check_json_hygiene({"x": 0.1234567}))

    # 2. CLI --self-test
    out_st = tmp_path / "self_test.json"
    rc_st = main(["--self-test", "--output-json", str(out_st)])
    assert rc_st == 0
    capsys.readouterr()
    loaded_st = json.loads(out_st.read_text(encoding="utf-8"))
    assert loaded_st["verdict"] == VERDICT_PASS
    assert check_json_hygiene(loaded_st) == []

    # 3. CLI --dry-run
    rc_dry = main(["--dry-run", "--judge-role", "llama_judge_role"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["verdict"] == VERDICT_PASS
    assert check_json_hygiene(dry_payload) == []

    # 4. CLI --input-jsonl (PASS vs FAIL)
    good_jsonl = tmp_path / "good.jsonl"
    recs = build_balanced_valid_records(n_pairs=12)
    good_jsonl.write_text(
        "\n".join(json.dumps(r.__dict__) for r in recs) + "\n",
        encoding="utf-8",
    )
    rc_good = main(["--input-jsonl", str(good_jsonl), "--judge-role", "llama_judge_role"])
    assert rc_good == 0
    good_out = json.loads(capsys.readouterr().out)
    assert good_out["verdict"] == VERDICT_PASS
    assert good_out["autopilot_rubric_judge_roles_allowed"] is True
    assert check_json_hygiene(good_out) == []

    bad_jsonl = tmp_path / "small.jsonl"
    bad_jsonl.write_text(
        "\n".join(json.dumps(r.__dict__) for r in recs[:3]) + "\n",
        encoding="utf-8",
    )
    rc_bad = main(["--input-jsonl", str(bad_jsonl), "--judge-role", "llama_judge_role"])
    assert rc_bad == 2
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["verdict"] == VERDICT_INCONCLUSIVE
    assert bad_out["autopilot_rubric_judge_roles_allowed"] is False

    # 5. Subprocess CLI smoke
    script_path = _BENCH_DIR / "ev16_judge_validity_gate.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    sub_payload = json.loads(proc.stdout)
    assert sub_payload["verdict"] == VERDICT_PASS
    assert check_json_hygiene(sub_payload) == []
