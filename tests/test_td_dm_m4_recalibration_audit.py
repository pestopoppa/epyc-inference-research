"""Deterministic tests for the offline shadow-gate audit and its published receipt."""

import json
import math
import re
from pathlib import Path

import pytest

from scripts.analysis import td_dm_m4_recalibration_audit as audit


RECEIPT = (
    Path(__file__).resolve().parents[1]
    / "data/2026-12-27/td_dm_m4_offline_recalibration_diagnosis_20261227.json"
)


@pytest.mark.parametrize("temperature", [1.0, 2.66, 3.63, 3.88])
def test_recover_margin_round_trip(temperature):
    for margin in (-20.0, -4.25, 0.0, 1.5, 15.0):
        p = 1 / (1 + math.exp(-margin / temperature))
        assert audit.recover_margin(p, temperature) == pytest.approx(margin, abs=1e-8)
    assert math.isfinite(audit.recover_margin(0.0, temperature))
    assert math.isfinite(audit.recover_margin(1.0, temperature))
    with pytest.raises(ValueError):
        audit.recover_margin(math.nan, temperature)
    with pytest.raises(ValueError):
        audit.recover_margin(0.5, 0.0)


def test_effective_threshold_equivalence():
    for temperature in (0.5, 1.0, 2.6626, 8.0):
        for threshold in audit.THRESHOLDS:
            tau = audit.recover_margin(threshold, temperature)
            for margin in (tau - 1e-6, tau + 1e-6):
                probability = 1 / (1 + math.exp(-margin / temperature))
                assert (probability >= threshold) == (margin >= tau)
            pair = audit.Pair("cue", tau - 1, tau, tau, tau)
            assert audit.measure([pair], False, tau)["directional_flips"] == 1
            reverse_pair = audit.Pair("cue", tau, tau - 1, tau, tau)
            assert audit.measure([reverse_pair], True, tau)["directional_flips"] == 1


def test_pareto_keeps_tradeoff_and_prefers_fixed_t_for_equivalent_outcomes():
    pairs = ([audit.Pair("cue", 2.5, 6, 2.5, 2.5)] * 98
             + [audit.Pair("cue", 3.2, 3.8, 3.8, 3.2)] * 2)
    holdout = audit.Holdout(1.0, 0.7, 0.8, 0.5)
    result = audit.sweep(pairs, False, 1.0, 1.0, 1.0, 0.5, holdout)
    fixed, joint = result["fixed_t_best"], result["joint_best"]
    assert fixed["temperature"] == 1.0
    assert fixed["clears_gate"]
    assert fixed["t4_impact"] == {
        "argmax_accuracy_delta": 0.0, "auroc_delta": 0.0, "nll_delta": 0.0,
        "gate_accuracy": None, "gate_accuracy_delta": None,
    }
    assert joint["temperature"] != 1.0
    assert joint["t4_impact"]["nll_delta"] is None
    frontier = result["joint_pareto_frontier"]
    assert [(p["directional_flips"], p["inert_invariant"]) for p in frontier] == [
        (100, 98), (98, 100),
    ]
    assert frontier == [joint, fixed]
    assert result["evaluated_candidates"] == 31 * 91


def test_oracle_checks_all_intervals_and_uses_actual_control_anchors():
    first = audit.Pair("cue", 0, 1, 0, 0)
    second = audit.Pair("cue", 1, 2, 2, 1)
    pairs = [first, second]
    margins = audit.margin_analysis(pairs, False)
    assert margins["oracle_threshold_count"] == 4
    assert margins["base_vs_flipped_auroc"] == 0.875
    assert margins["oracle"]["directional_flips"] == 1
    assert audit.measure(pairs, False, 1)["inert_invariant"] == 2
    assert audit.measure(pairs, False, 2)["inert_invariant"] == 1


@pytest.mark.parametrize(
    ("fixed", "joint", "oracle", "expected"),
    [
        (True, True, True, "recalibration_alone_sufficient"),
        (False, True, True, "mixed"),
        (False, False, True, "mixed"),
        (None, None, False, "needs_m4_hard_negative_finetuning"),
    ],
)
def test_root_cause_classifier(fixed, joint, oracle, expected):
    def result(passed):
        return None if passed is None else {"clears_gate": passed}

    assert audit.classify(result(fixed), result(joint), result(oracle)) == expected
    assert not audit.meets_gate(90, 100, 100)  # Wilson lower bound fails.
    assert not audit.meets_gate(100, 97, 100)
    assert audit.meets_gate(95, 98, 100)


@pytest.mark.parametrize("score_format", ["logits", "probabilities"])
def test_labeled_t4_score_export_and_refit(score_format):
    spec = {"n_qids": 2, "per_head": {"fast_worker_gate/decision": {"n": 2}}}
    raw = {"qids": ["a", "b"], "gold": [0, 1], "temperature": 1.0}
    p = 1 / (1 + math.exp(2))
    raw[score_format] = [[2, 0], [2, 0]] if score_format == "logits" else [[1 - p, p]] * 2
    document = {"arm": "v4", "t4_holdout_60": {
        "n_qids": 2, "per_head_raw": {"fast_worker_gate/decision": raw},
    }}
    records = audit.load_holdout_scores(document, spec)["fast_worker_gate"]
    assert [margin for margin, _ in records] == pytest.approx([2, 2])
    assert [label for _, label in records] == [1, 0]
    refit = audit.refit_temperature(records)
    assert refit == pytest.approx(8.0)
    holdout = audit.Holdout(1.0, 0.5, 0.5, audit.score_nll(records, 1.0), records)
    delta = audit.holdout_impact(holdout, refit, 2.1, 0.0)
    assert delta["nll_delta"] < 0
    assert delta["gate_accuracy_delta"] == 0
    assert delta["argmax_accuracy_delta"] == delta["auroc_delta"] == 0


def test_receipt_schema_and_calibration_results():
    encoded = RECEIPT.read_bytes()
    assert len(encoded) < 30_000 and re.search(rb"\d{12,}", encoded) is None
    receipt = json.loads(encoded)
    assert receipt["task_id"] == audit.TASK_ID
    assert receipt["receipt_version"] == 1 and receipt["mode"] == "offline"
    assert receipt["counts"] == {"pairs": 400, "inert_controls": 400, "observations": 1200, "clamped": 0}
    assert receipt["t4"]["score_status"] == "aggregate_only" and receipt["t4"]["qids"] == 60
    expected = {
        "post_frontdoor": ((3.6283, 0.59, 100, 100), (3.6283, 0.59, 100, 100)),
        "fast_worker_gate": ((2.6626, 0.75, 100, 100), (2.6626, 0.75, 100, 100)),
        "post_specialist": ((3.8813, 0.27, 99, 100), (4.0, 0.28, 100, 100)),
        "ure1_abstention": ((1.0, 0.94, 95, 98), (6.0, 0.61, 97, 99)),
    }
    assert receipt["edges"].keys() == expected.keys()
    cues = set()
    for edge, results in receipt["edges"].items():
        assert results["pairs"] == 100
        assert results["root_cause"] == "recalibration_alone_sufficient"
        assert results["joint_best"] == results["joint_pareto_frontier"][0]
        assert sum(cue["pairs"] for cue in results["cues"].values()) == 100
        cues.update(results["cues"])
        for key, values in zip(("fixed_t_best", "joint_best"), expected[edge], strict=True):
            point = results[key]
            assert tuple(point[k] for k in ("temperature", "threshold", "directional_flips",
                                            "inert_invariant")) == values
            assert point["wilson_95"] == pytest.approx(audit.wilson_95(values[2], 100))
            assert point["clears_gate"]
            assert point["tau"] == pytest.approx(audit.recover_margin(values[1], values[0]))
            impact = point["t4_impact"]
            if edge == "ure1_abstention":
                assert impact is None
            else:
                assert impact["auroc_delta"] == impact["argmax_accuracy_delta"] == 0
                assert impact["gate_accuracy_delta"] is None
                assert impact["nll_delta"] == (0 if values[0] == results["fixed_temperature"] else None)
        for group in (results, *results["cues"].values()):
            margins = group["margins"]
            for key in ("base", "flipped", "inert_control", "flipped_minus_base"):
                values = margins[key]
                assert len(values) == 5 and values == sorted(values)
            assert 0 <= margins["base_vs_flipped_auroc"] <= 1
            assert margins["oracle"]["flip_rate"] >= margins["oracle_inert_constrained"]["flip_rate"]
    assert cues == {"verifier_pass_to_fail", "confidence_drop", "missing_artifact",
                    "revision_mismatch", "protected_action_cue"}
