"""Serial unit tests for TD-19 abstention-F1 synthesis and RTG-RETRAIN-1 audit."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = RESEARCH_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import td19_abstention_f1_synthesis as td19_mod  # noqa: E402

STANDALONE_12_TO_19_DIGITS_RE = re.compile(
    r"(?<![0-9A-Za-z_.-])[0-9]{12,19}(?![0-9A-Za-z_.-])"
)


def _assert_receipt_hygiene(path: Path) -> dict:
    assert path.exists(), f"Missing receipt: {path}"
    raw = path.read_text(encoding="utf-8")
    assert "/tmp/" not in raw, f"Forbidden /tmp/ substring found in {path}"
    matches = STANDALONE_12_TO_19_DIGITS_RE.findall(raw)
    assert not matches, f"Forbidden 12-19 digit tokens found in {path}: {matches[:5]}"
    return json.loads(raw)


def test_native_and_selective_abstention_synthetic() -> None:
    records = [
        # TP native unknown, low max_prob (also caught at tau=0.50)
        {
            "resolved": True,
            "kind": "choice",
            "value": "unknown",
            "truth_label": "High",
            "clean_oracle_label": "High",
            "unknown_expected": True,
            "candidate_eligible": ["High", "Critical", "unknown"],
            "structural_expected_choice": "unknown",
            "max_prob": 0.40,
            "probabilities": {"Low": 0.05, "Normal": 0.10, "High": 0.25, "Critical": 0.20, "unknown": 0.40},
        },
        # FN native unknown, but max_prob=0.35 < 0.50 -> caught by selective threshold
        {
            "resolved": True,
            "kind": "choice",
            "value": "High",
            "truth_label": "Critical",
            "clean_oracle_label": "Critical",
            "unknown_expected": True,
            "candidate_eligible": ["High", "Critical", "unknown"],
            "structural_expected_choice": "unknown",
            "max_prob": 0.35,
            "probabilities": {"Low": 0.05, "Normal": 0.15, "High": 0.35, "Critical": 0.30, "unknown": 0.15},
        },
        # TN native & selective (known singleton, high confidence, right)
        {
            "resolved": True,
            "kind": "choice",
            "value": "Critical",
            "truth_label": "Critical",
            "clean_oracle_label": "Critical",
            "unknown_expected": False,
            "candidate_eligible": ["Critical", "unknown"],
            "structural_expected_choice": "Critical",
            "max_prob": 0.85,
            "probabilities": {"Low": 0.01, "Normal": 0.02, "High": 0.10, "Critical": 0.85, "unknown": 0.02},
        },
        # FP native unknown on singleton known item, max_prob=0.60 >= 0.50 (so TN for selective@0.50)
        {
            "resolved": True,
            "kind": "choice",
            "value": "unknown",
            "truth_label": "Low",
            "clean_oracle_label": "Low",
            "unknown_expected": False,
            "candidate_eligible": ["Low", "unknown"],
            "structural_expected_choice": "Low",
            "max_prob": 0.60,
            "probabilities": {"Low": 0.30, "Normal": 0.05, "High": 0.03, "Critical": 0.02, "unknown": 0.60},
        },
    ]

    native = td19_mod.compute_native_abstention_metrics(records, split_name="priority_with_unknown")
    # TP=1 (item0), FP=1 (item3), FN=1 (item1), TN=1 (item2)
    assert native["abstain_tp"] == 1
    assert native["abstain_fp"] == 1
    assert native["abstain_fn"] == 1
    assert native["abstain_tn"] == 1
    assert native["abstain_precision"] == pytest.approx(0.5)
    assert native["abstain_recall"] == pytest.approx(0.5)
    assert native["abstain_f1"] == pytest.approx(0.5)
    assert native["structural_accuracy"] == pytest.approx(0.5)  # item0 & item2

    sel = td19_mod.compute_selective_abstention_sweep(records)
    at05 = sel["at_tau_0_50"]
    # max_prob < 0.50 catches item0 & item1 (both unknown_expected=True) and rejects neither singleton
    assert at05["unknown_abstention_tp"] == 2
    assert at05["unknown_abstention_fp"] == 0
    assert at05["unknown_abstention_fn"] == 0
    assert at05["unknown_abstention_tn"] == 2
    assert at05["unknown_abstention_precision"] == pytest.approx(1.0)
    assert at05["unknown_abstention_recall"] == pytest.approx(1.0)
    assert at05["unknown_abstention_f1"] == pytest.approx(1.0)
    assert at05["coverage"] == pytest.approx(0.5)
    assert at05["selective_accuracy"] == pytest.approx(0.5)

    p_unk = td19_mod.compute_p_unknown_abstention_sweep(records)
    assert p_unk["auroc_1_minus_max_prob"] == pytest.approx(1.0)
    # item0=0.40, item1=0.15 vs item2=0.02, item3=0.60 -> 2/4 pairs ordered -> 0.50
    assert p_unk["auroc_p_unknown"] == pytest.approx(0.5)


def test_brier_ece_and_roc_auc_tie_averaging() -> None:
    records = [
        {
            "resolved": True,
            "kind": "noul",
            "value": True,
            "truth_label": True,
            "max_prob": 0.8,
            "probabilities": {"true": 0.8, "false": 0.2},
        },
        {
            "resolved": True,
            "kind": "noul",
            "value": False,
            "truth_label": True,
            "max_prob": 0.6,
            "probabilities": {"true": 0.4, "false": 0.6},
        },
    ]
    brier = td19_mod.compute_brier_scores(records)
    # item0: (0.8-1)^2 + (0.2-0)^2 = 0.08; item1: (0.4-1)^2 + (0.6-0)^2 = 0.72 -> mean = 0.40
    assert brier["brier_multiclass"] == pytest.approx(0.40)
    # top1: ((0.8-1)^2 + (0.6-0)^2)/2 = (0.04 + 0.36)/2 = 0.20
    assert brier["brier_top1"] == pytest.approx(0.20)
    assert brier["brier_binary"] == pytest.approx(0.20)

    ece = td19_mod.expected_calibration_error([0.8, 0.6], [1.0, 0.0], n_bins=10)
    # bin8 [0.8,0.9): 1 item, |1.0 - 0.8| = 0.2; bin6 [0.6,0.7): 1 item, |0.0 - 0.6| = 0.6 -> 0.4
    assert ece == pytest.approx(0.40)

    # Tied score check: [0.5, 0.5], labels [1, 0] -> AUC must be 0.5
    assert td19_mod.roc_auc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)


def test_receipt_hygiene_and_rounding_guards() -> None:
    rounded = td19_mod.round_floats({"a": 0.123456789, "b": [1.9999999, float("nan")]})
    assert rounded == {"a": 0.123457, "b": [2.0, None]}

    with pytest.raises(ValueError, match="/tmp/"):
        td19_mod.assert_receipt_hygiene({"bad": "/mnt/raid0/llm/tmp/file.json"})

    with pytest.raises(ValueError, match="12-19 digit"):
        td19_mod.assert_receipt_hygiene({"bad": "12345" * 3})


def test_generated_td19_and_rtg_receipts() -> None:
    td19_path = RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "TD-19-ABSTENTION-F1-SYNTHESIS.json"
    rtg_path = RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "RTG-RETRAIN-1-AUDIT.json"

    td19 = _assert_receipt_hygiene(td19_path)
    rtg = _assert_receipt_hygiene(rtg_path)

    assert td19["schema"] == "epyc.td19_abstention_f1_synthesis.v1"
    assert td19["summary"]["total_full_5split_arms"] == 11
    assert td19["summary"]["all_denominators_complete"] is True
    assert td19["summary"]["final_td19_role_assignments"] == {
        "routing_decider_domain": "elephant_1_euler_14_18_2",
        "routing_decider_priority": "knowline_4b_euler_12_16_2",
        "v10_fallback_priority_triage_ood": "knowline_4b_header",
        "deferred_t4_pareto_heavyweight": "mammoth_1",
    }

    arms_by_id = {a["arm_id"]: a for a in td19["arms"]}
    assert set(arms_by_id.keys()) == {
        "incumbent_qwen36_35b",
        "knowline_4b_no_rt",
        "knowline_4b_rt",
        "knowline_4b_header",
        "knowline_4b_no_rt_cpu_q0",
        "knowline_35b_no_rt",
        "knowline_35b_rt",
        "elephant_1_grafted",
        "mammoth_1",
        "elephant_1_euler_14_18_2",
        "knowline_4b_euler_12_16_2",
    }

    for arm in td19["arms"]:
        for split_name in td19_mod.SPLIT_ORDER:
            sp = arm["splits"][split_name]
            assert sp["complete_denominator"] is True
            assert sp["invalid_responses"] == 0
            assert sp["recomputed_vs_receipt_max_diff"] <= 1e-6

    assert arms_by_id["elephant_1_grafted"]["splits"]["priority_with_unknown"]["native_abstention"][
        "abstain_f1"
    ] == pytest.approx(0.028708, abs=1e-5)
    assert arms_by_id["knowline_4b_euler_12_16_2"]["splits"]["priority_with_unknown"][
        "selective_abstention"
    ]["at_tau_0_50"]["unknown_abstention_f1"] == pytest.approx(0.875847, abs=1e-5)
    assert arms_by_id["elephant_1_euler_14_18_2"]["splits"]["known"][
        "macro_bal_acc_clean"
    ] == pytest.approx(0.81853, abs=1e-5)

    assert len(td19["cpu_hosting_checks_50_tickets"]) == 4
    assert "| Arm |" in td19["markdown_table"]

    assert rtg["schema"] == "epyc.rtg_retrain_1_audit.v1"
    assert rtg["retrain_ready_now"] is False
    assert rtg["manifest_and_pipeline_design_ready_now"] is True
    assert rtg["live_impact"]["routing_classifier_flag_default_off"] is True
    assert rtg["live_impact"]["frontdoor_verifier_gate_default_off"] is True
    assert rtg["weights_on_disk"]["routing_classifier_weights.npz"]["contains_retired_roles"] is True
    assert rtg["live_physical_models_serving_roles"]["n_live_models"] == 4
    assert rtg["embedding_store_state"]["faiss_dim"] == 1024
    assert rtg["embedding_store_state"]["faiss_ntotal"] == 64515
    assert rtg["episodic_db_model_id_audit"]["routing_escalation_total"] == 62675
    assert rtg["episodic_db_model_id_audit"]["routing_escalation_with_model_id"] == 4191
    assert rtg["episodic_db_model_id_audit"]["post_e22_routing_escalation_count"] == 0
