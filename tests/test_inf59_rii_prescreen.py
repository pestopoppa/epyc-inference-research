import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "inf59_calkv_control_eval.py"
sys.path.insert(0, str(SCRIPT.parent))
import inf59_calkv_control_eval as ev  # noqa: E402


def pair(user, assistant):
    return {"user_logprobs": user, "assistant_logprobs": assistant}


@pytest.mark.parametrize(
    ("gap", "flagged"),
    [(np.nextafter(0.5, 1), True), (0.5, False), (np.nextafter(0.5, 0), False), (-0.75, False)],
)
def test_strict_surprisal_boundary(gap, flagged):
    result = ev.evaluate_rii_prescreen([pair([-max(gap, 0)], [min(gap, 0)])])
    assert result["valid"]
    assert result["surprisal_gap"] == gap
    assert result["flagged"] is flagged


def test_paired_texts_are_weighted_equally_and_threshold_is_configurable():
    pairs = [pair([-2.0], [-1.0]), pair([-2.0, -3.0, -4.0], [-2.0, -3.0, -4.0])]
    result = ev.evaluate_rii_prescreen(pairs)
    assert result["user_surprisal"] == 2.5
    assert result["assistant_surprisal"] == 2.0
    assert result["surprisal_gap"] == 0.5
    assert result["text_count"] == 2
    assert not result["flagged"]
    assert ev.evaluate_rii_prescreen(pairs, threshold=0.25)["flagged"]


@pytest.mark.parametrize(
    ("study", "flagged", "release_gap"),
    [(pair([-3, -1], [-1, -1]), True, 0.0), (pair([0, -3], [-3, -1]), False, 1.0)],
)
def test_first_token_convention_reports_decision_changes(study, flagged, release_gap):
    result = ev.evaluate_rii_prescreen([study])
    assert result["first_token"] == "as_scored"
    assert result["flagged"] is flagged
    assert result["release_first_token"] == {"surprisal_gap": release_gap, "flagged": not flagged}


@pytest.mark.parametrize(
    "study",
    [pair([], []), pair([-1], []), pair([-1, -2], [-1]), pair([[-1]], [[-1]]),
     pair([float("nan")], [-1]), pair([-1], [float("-inf")]),
     pair([float("inf")], [-1]), pair([0.1], [-1]), {}],
)
def test_invalid_pair_fails_closed_even_with_a_valid_high_gap_pair(study):
    result = ev.evaluate_rii_prescreen([pair([-2], [-1]), study])
    assert not result["valid"]
    assert not result["flagged"]
    assert result["surprisal_gap"] is None
    assert "pair 1" in result["reason"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("pairs", [[], None, 42])
def test_missing_or_malformed_study(pairs):
    result = ev.evaluate_rii_prescreen(pairs)
    assert not result["valid"]
    assert not result["flagged"]


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        ev.evaluate_rii_prescreen([pair([-1.0], [0.0])], threshold=threshold)


def test_dense_sparse_parity_with_causal_mask_and_broadcast_keep():
    scores = [[[1001.0, 1000.0, -np.inf], [-np.inf, -1000.0, -999.0]]]
    result = ev.evaluate_kv_attention_oracle(scores, [True, True, True], [True, False, True])
    np.testing.assert_allclose(result["dense_retained_mass"], [[1.0, 1.0]])
    assert result["total_variation"] == [[0.0, 0.0]]
    np.testing.assert_allclose(result["dense_retrieval_mass"], [[1 / (1 + np.exp(-1))] * 2])
    assert result["sparse_retrieval_mass"] == result["dense_retrieval_mass"]
    assert result["sparse_top1_key"] == result["dense_top1_key"] == [[0, 2]]
    assert result["dense_top1_hit_rate"] == result["sparse_top1_hit_rate"] == 1


def test_pruning_can_lose_or_recover_retrieval():
    result = ev.evaluate_kv_attention_oracle(
        [[np.log(3), 0.0], [0.0, np.log(3)]], [False, True], [[True, False], [False, True]]
    )
    assert result["dense_retained_mass"] == pytest.approx([0.25, 0.75])
    assert result["total_variation"] == pytest.approx([0.75, 0.25])
    assert result["dense_retrieval_mass"] == pytest.approx([0.75, 0.75])
    assert result["sparse_retrieval_mass"] == [0.0, 1.0]
    assert result["retrieval_mass_delta"] == pytest.approx([-0.75, 0.25])
    assert result["dense_top1_hit"] == [True, True]
    assert result["sparse_top1_hit"] == [False, True]
    assert result["sparse_top1_hit_rate"] == 0.5


def test_retrieval_recovers_even_when_kept_keys_underflow_in_dense_softmax():
    result = ev.evaluate_kv_attention_oracle([1000.0, 0.0], [False, True], [False, True])
    assert result["dense_retained_mass"] == 0.0
    assert result["total_variation"] == 1.0
    assert result["dense_top1_hit"] is False
    assert result["sparse_top1_hit"] is True
    assert result["retrieval_mass_delta"] == 1.0


@pytest.mark.parametrize(
    ("scores", "keep", "targets", "error"),
    [([], [True], [True], "nonempty"),
     ([np.nan], [True], [True], "nonempty"),
     ([np.inf], [True], [True], "nonempty"),
     ([0.0, -np.inf], [False, True], [True, False], "retain"),
     ([0.0], [False], [True], "retain"),
     ([0.0], [1], [True], "boolean"),
     ([0.0], [True, False], [True], "broadcast")],
)
def test_oracle_rejects_bad_traces(scores, keep, targets, error):
    with pytest.raises(ValueError, match=error):
        ev.evaluate_kv_attention_oracle(scores, keep, targets)


def test_standalone_json_cli_runs_both_checks(tmp_path):
    payload = {
        "rii_prescreen": {"pairs": [pair([-2, -2], [-1, -1])]},
        "kv_attention_oracle": {
            "scores": [0.0, 0.0], "keep_mask": [False, True], "retrieval_mask": [False, True],
        },
    }
    trace = tmp_path / "trace.json"
    output = tmp_path / "result.json"
    trace.write_text(json.dumps(payload))
    subprocess.run(
        [sys.executable, str(SCRIPT), str(trace), "--output", str(output)],
        check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    result = json.loads(output.read_text())
    assert result["rii_prescreen"]["flagged"]
    assert result["kv_attention_oracle"]["retrieval_mass_delta"] == 0.5


@pytest.mark.parametrize(("decision", "legacy_exit"), [("GO", 0), ("STOP_C2_NOT_BEATEN", 1)])
def test_legacy_cli_result_can_be_extended_with_prescreen(
    tmp_path, monkeypatch, capsys, decision, legacy_exit
):
    ladder = {"full_logits": [[0, 1]], "short_window_logits": [[1, 0]], "rung_logits": {}}
    expected = {"gate": {"decision": decision}, "rungs": {}}

    def evaluate_ladder(**kwargs):
        assert kwargs == ladder
        return expected

    monkeypatch.setattr(ev, "evaluate_logits_ladder", evaluate_ladder)
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(ladder))
    assert ev.main([str(trace)]) == legacy_exit
    assert json.loads(capsys.readouterr().out) == expected

    trace.write_text(json.dumps({**ladder, "rii_prescreen": {"pairs": []}}))
    assert ev.main([str(trace)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result.pop("rii_prescreen")["valid"]
    assert result == expected
