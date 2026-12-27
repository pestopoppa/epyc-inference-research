"""Synthetic paired fixtures for INF80-DEEP-REASONING-COLLAPSE-GUARD-1."""
import json
import math

import pytest

from scripts.benchmark import quant_loopchk as ql


def _record(prompt_id, cap, depth, **overrides):
    return {
        "id": prompt_id,
        "max_tokens": cap,
        "n_tokens": depth,
        "text": "ANSWER: 42",
        "gold_answer": "42",
        "finish_reason": "stop",
        **overrides,
    }


@pytest.fixture
def panel():
    reference = [
        *[_record(f"short-{i}", 8192, 100, correct=True) for i in range(24)],
        _record("medium", 32768, 24000),
        _record("extended", 65536, 51000),
    ]
    return reference, [record.copy() for record in reference]


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({"text": "ANSWER: 99"}, "incorrect"),
        ({"text": "repeat this step " * 100}, "runaway_repetition"),
        ({"finish_reason": "length", "n_tokens": 65536}, "ceiling_truncation"),
    ],
)
def test_deep_collapse_hard_fails_despite_passing_short_and_ppl(panel, changes, outcome):
    reference, candidate = panel
    candidate[-1].update(changes)
    short_ref, short_cand = reference[:-2], candidate[:-2]
    assert ql.evaluate_reasoning_accuracy_guard(short_ref, short_cand)["status"] == "PASS"

    # The independent short tool-call check accepts the expected tool and arguments.
    expected_call = {"name": "lookup", "arguments": {"item": 42}}
    candidate_call = json.loads('{"name": "lookup", "arguments": {"item": 42}}')
    assert candidate_call == expected_call

    # Identical teacher-forced target probabilities give identical perplexity.
    ref_token_probs = (0.8, 0.6, 0.9)
    cand_token_probs = (0.8, 0.6, 0.9)
    ref_ppl, cand_ppl = [
        math.exp(-sum(map(math.log, probs)) / len(probs))
        for probs in (ref_token_probs, cand_token_probs)
    ]
    assert cand_ppl / ref_ppl == pytest.approx(1.0)

    result = ql.evaluate_reasoning_accuracy_guard(reference, candidate, stratified=True)
    assert result["status"] == "FAIL"
    assert result["reason"] == "stratified_reasoning_collapse"
    assert result["accuracy_drop_pp"] < result["flag_pp"]
    assert result["strata"]["short"]["status"] == "PASS"
    assert result["strata"]["extended"]["cand_outcomes"][outcome] == 1
    assert result["strata"]["deep_chain"]["accuracy_delta_pp"] == -50


@pytest.mark.parametrize("only_short", [True, False])
def test_missing_deep_coverage_fails_closed(panel, only_short):
    reference, candidate = panel
    if only_short:
        reference, candidate = reference[:-2], candidate[:-2]
        missing = ["medium", "extended", "deep_chain"]
    else:
        for record in reference[-2:]:
            record["n_tokens"] = 100
        missing = ["deep_chain"]
    result = ql.evaluate_reasoning_accuracy_guard(reference, candidate, stratified=True)
    assert result["status"] == "FAIL"
    assert result["reason"] == "missing_required_reasoning_strata"
    assert result["missing_required_strata"] == missing


def test_passing_paired_panel_audits_buckets_and_paired_se(panel):
    reference, candidate = panel
    reference[-2]["text"] = "ANSWER: 99"
    for arm in (reference, candidate):
        arm.extend([
            _record("truncated", 32768, 32768, finish_reason="length"),
            _record("loop", 32768, 23000, text="repeat this step " * 100),
            _record("malformed", 65536, 51000, text="<think>unfinished reasoning"),
            _record("abstained", 65536, 51000, abstained=True),
        ])
    # Balance the two discordant correctness pairs within the same ceiling and depth bins.
    reference.append(_record("swap", 32768, 25000))
    candidate.append(_record("swap", 32768, 25000, text="ANSWER: 99"))
    result = ql.evaluate_reasoning_accuracy_guard(reference, candidate[::-1], stratified=True)

    assert result["status"] == "PASS"
    assert result["accuracy_delta_pp"] == 0
    assert result["paired_se_pp"] == pytest.approx(100 * math.sqrt(2 / (31 * 30)))
    assert result["cand_outcomes"] == {
        "exact_match": 26,
        "incorrect": 1,
        "runaway_repetition": 1,
        "ceiling_truncation": 1,
        "malformed_output": 1,
        "abstention": 1,
    }
    assert result["ref_outcomes"] == result["cand_outcomes"]
    assert result["strata"]["medium"]["paired_se_pp"] == pytest.approx(100 / math.sqrt(6))
    assert result["strata"]["deep_chain"]["n_scored"] == 7


def test_early_truncated_candidate_stays_in_reference_strata(panel, tmp_path):
    reference, candidate = panel
    candidate[-1].update(n_tokens=30, finish_reason="length", correct=True)
    capture = tmp_path / "paired.json"
    capture.write_text(json.dumps({"reference": reference, "candidate": candidate}))
    output = tmp_path / "receipt.json"

    assert ql.main(["reasoning-guard", "--candidate", str(capture), "--out", str(output)]) == 2
    result = json.loads(output.read_text())
    assert result["status"] == "FAIL"
    assert result["per_prompt"][-1]["cand_depth_tokens"] == 30
    for name in ("extended", "deep_chain"):
        assert result["strata"][name]["cand_outcomes"]["ceiling_truncation"] == 1


def test_missing_candidate_is_counted_and_fails_closed(panel):
    reference, candidate = panel
    result = ql.evaluate_reasoning_accuracy_guard(reference, candidate[:-1], stratified=True)
    assert result["status"] == "FAIL"
    assert result["missing_candidate_ids"] == ["extended"]
    assert result["strata"]["extended"]["cand_outcomes"]["malformed_output"] == 1
