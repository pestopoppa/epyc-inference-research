from __future__ import annotations

from pathlib import Path

from scripts.analysis import hg4_escalation_audit_protocol as hg4

RECS = [
    {"disagreement_cause": "missing_context"},
    {"disagreement_cause": "policy_ambiguity"},
    {"disagreement_cause": "model_error"},
    {"outcome_history": [{"disagreement_cause": "infra_failure"}]},
    {"disagreement_cause": None},
    {"disagreement_cause": "MODEL_ERROR"},
    {"id": 1},
]


def test_breakdown_all_causes() -> None:
    s = hg4.summarize_disagreement_causes(RECS)
    c = s["disagreement_cause_counts"]
    assert {k: c[k] for k in hg4.DISAGREEMENT_CAUSES} == dict.fromkeys(hg4.DISAGREEMENT_CAUSES, 1)
    assert c["unclassified"] == 2 and c["invalid"] == 1
    assert s["retraining_eligible_model_error_count"] == 1


def test_outcome_history_latest_wins_and_direct_wins() -> None:
    hist = {"outcome_history": [{"disagreement_cause": "model_error"}, {"disagreement_cause": "infra_failure"}]}
    assert hg4.extract_disagreement_cause(hist) == "infra_failure"
    both = {"disagreement_cause": "model_error", **hist}
    assert hg4.extract_disagreement_cause(both) == "model_error"


def test_retraining_fail_closed() -> None:
    assert hg4.is_retraining_eligible({"disagreement_cause": "model_error"})
    for r in ({}, {"disagreement_cause": "x"}, {"disagreement_cause": ["model_error"]}, "model_error", None):
        assert not hg4.is_retraining_eligible(r)


def test_legacy_backward_compat(tmp_path: Path) -> None:
    pkg = hg4.build_hg4_decision_package(orch_root=tmp_path)
    b = pkg["disagreement_cause_breakdown"]
    assert b["disagreement_cause_counts"] == dict.fromkeys(hg4.DISAGREEMENT_CAUSES, 0)
    assert b["retraining_eligible_model_error_count"] == 0
    assert "operator_decision_package" in pkg and "sampling_cadence_grid_nominal" in pkg
