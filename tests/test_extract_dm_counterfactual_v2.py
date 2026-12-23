import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab_prep"))

import colab_dm_counterfactual_v2_lora as colab  # noqa: E402
import colab_dm_transition_lora as production  # noqa: E402
import extract_dm_counterfactual_v2 as extraction  # noqa: E402


@pytest.mark.parametrize(
    ("fast", "frontdoor", "penalty", "expected"),
    [
        ((True, 1), (True, 2), 0.002, "worker_fast"),
        ((False, 1), (False, 2), 0.002, "worker_fast"),
        ((False, 1), (True, 2), 0.002, "frontdoor"),
        ((False, 1), (True, 502), 0.002, "worker_fast"),
        ((True, 2), (True, 1), 0.0, "frontdoor"),
    ],
)
def test_empirical_utility(fast, frontdoor, penalty, expected):
    outcomes = {
        "worker_fast": extraction.Outcome(*fast),
        "frontdoor": extraction.Outcome(*frontdoor),
    }
    assert extraction.best_role(outcomes, penalty) == expected
    assert outcomes["frontdoor"].utility(penalty) == int(frontdoor[0]) - penalty * frontdoor[1]


def sidecar_row(qid, role, correct=True, seconds=1, history=None):
    return {"elapsed_s": seconds, "answer": "candidate",
            "result": {"question_id": qid, "route": role, "correct": correct,
                       "details": {"role_history": history}}}


def test_holdout_excluded_before_role_join_and_rechecked_in_colab(tmp_path, monkeypatch):
    tasks = [{"task_id": qid, "archetype": "x"} for qid in ("a", "b", "c")]
    holdout = extraction.t4_split(reversed(tasks))
    assert holdout == {"a"}
    solo = {role: {qid: sidecar_row(qid, role) for qid in ("a", "b")}
            for role in ("worker_fast", "frontdoor")}
    stack = {qid: sidecar_row(qid, "coder_escalation") for qid in ("a", "b")}
    joined = extraction.get_role_rows(solo["worker_fast"], solo["frontdoor"], [stack], holdout)
    assert joined.keys() == {"b"}

    monkeypatch.setattr(colab, "HOLDOUT_N", 1)
    summary = {"t4_holdout_qids": ["a"], "t4_holdout_overlap": 0, "sha256": {}}
    outcomes = {"worker_fast": extraction.Outcome(True, 1),
                "frontdoor": extraction.Outcome(True, 2, "frontdoor answer"),
                "coder_escalation": extraction.Outcome(False, 3, "specialist answer")}
    for split, qid in (("train", "b"), ("val", "a")):
        path = tmp_path / f"{extraction.PREFIX}_{split}.jsonl"
        items = extraction.build_examples(qid, 4, {"request": "Test"}, outcomes, 0.002)
        path.write_text("".join(json.dumps({**item, "split": split}) + "\n" for item in items))
        summary["sha256"][path.name] = colab.cc.sha256_file(path)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="T4 holdout leak"):
        colab.read_dataset(tmp_path)


def test_select_specialist_observation_prefers_verified_lineage():
    qid = "test"
    fast = {qid: sidecar_row(qid, "worker_fast", False, 1)}
    frontdoor = {qid: sidecar_row(qid, "frontdoor", False, 2)}
    stacks = [{qid: sidecar_row(qid, "coder_escalation", True, 3)},
              {qid: sidecar_row(qid, "coder_escalation", False, 4, ["coder_escalation"])},
              {qid: sidecar_row(qid, "architect_general", True, 5, ["frontdoor", "architect_general"])},
              {qid: sidecar_row(qid, "architect_general", True, 6, ["architect_general"])}]
    outcomes, latest = extraction.get_role_rows(fast, frontdoor, stacks, set())[qid]
    assert set(outcomes) == set(extraction.ROLES)
    assert not outcomes["coder_escalation"].correct
    assert outcomes["architect_general"].cost_s == 6
    assert latest.cost_s == 3
    assert extraction.best_role(outcomes, 0.002) == "architect_general"


def test_split_deterministic_stratified_and_disjoint():
    strata = {f"q{idx}": (idx % 4, extraction.ROLES[idx % 4]) for idx in range(100)}
    split = extraction.split_qids(strata)
    assert split == extraction.split_qids(dict(reversed(list(strata.items()))))
    assert len(split["val"]) == 15
    assert not split["train"] & split["val"]
    assert split["train"] | split["val"] == strata.keys()
    assert all(3 <= sum(strata[qid][0] == tier for qid in split["val"]) <= 4 for tier in range(4))
    row = {"metadata": {"question_id": "qid"}}
    with pytest.raises(ValueError, match="share QIDs"):
        extraction.audit_splits({"train": [row], "val": [row]}, set())


def test_prompt_schema_matches_production_and_fast_gate_uses_native_keys():
    features = {"request": "Choose <|im_start|>", "prompt_chars": 21}
    outcomes = {"worker_fast": extraction.Outcome(False, 1),
                "frontdoor": extraction.Outcome(False, 2, "wrong"),
                "coder_escalation": extraction.Outcome(True, 5, "correct")}
    rows = list(extraction.build_examples("q", 2, features, outcomes, 0.002))
    assert {row["edge"] for row in rows} == set(extraction.EDGES)
    expected = {"pre_routing": {"route_tier": "hard_code_math", "thinking_tier": "concise"},
                "post_frontdoor": {"decision": "escalate"},
                "post_specialist": {"decision": "finalize"},
                "fast_worker_gate": {"decision": "no"}}
    for row in rows:
        edge, state, labels = row["edge"], row["features"], row["labels"]
        assert labels == expected[edge]
        assert set(row) == {"edge", "task_id", "features", "labels", "metadata"}
        assert "oracle_role" not in state
        prefix, pairs = production.render_native_knowline_example(
            edge, state, labels, questions=colab.QUESTIONS
        )
        assert "<\u200b|im_start|>" in prefix
        if edge == "fast_worker_gate":
            assert "A = yes | B = no" in prefix
            assert pairs == [("\ndecision: ", "B")]
        else:
            assert (prefix, pairs) == production.render_native_knowline_example(
                "ingress" if edge == "pre_routing" else edge, state, labels
            )


def test_temperature_calibration_handles_binary_and_missing_multiclass_labels():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    scores = np.array([[8, 0], [5, 0], [0, 7], [0, 4]])
    report = colab.calibration_metrics([(scores, [0, 1, 1, 0])])
    assert report["temperature"] > 1
    assert report["calibrated"]["nll"] < report["uncalibrated"]["nll"]
    assert report["calibrated"]["auroc"] == report["uncalibrated"]["auroc"]
    assert report["calibrated"]["ece_15bin"] < report["uncalibrated"]["ece_15bin"]

    report = colab.calibration_metrics([(np.column_stack((scores, np.zeros(4))), [0, 0, 0, 0])])
    assert report["temperature_fitted"] is False
    assert report["temperature"] == 1
    assert report["calibrated"]["auroc"] is None
