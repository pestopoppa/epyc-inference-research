"""M-12b: five-ability discriminating core, separate columns, and the rescore receipt."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/benchmark"))

import rescore_m12b_beam_core as rescore  # noqa: E402
from score_beam_run import (  # noqa: E402
    DISCRIMINATING_CORE_ABILITIES as CORE,
    SEPARATE_REPORT_ABILITIES as SEPARATE,
    score_judged_payload,
)

RECEIPT = REPO / "data/c26-campaign-20261208/M12B-BEAM-FIVE-ABILITY-RESCORE.json"


def _summary(verdicts: dict) -> dict:
    return score_judged_payload({"records": [
        {"question_id": f"q_{a}_{i}", "ability": a, "nugget_verdicts": [v]}
        for a, values in verdicts.items() for i, v in enumerate(values)]})["summary"]


def _base(non_core: float) -> dict:
    core = dict(zip(CORE, ([1.0], [0.5], [0.0], [1.0], [0.5, 1.0, 1.0])))
    return {**core, **{a: [non_core] for a in SEPARATE}}


@pytest.mark.parametrize("ability", SEPARATE)
def test_non_core_swing_moves_legacy_headline_but_not_core(ability):
    low, high = _base(0.0), _base(0.0)
    high[ability] = [1.0]
    a, b = _summary(low), _summary(high)
    assert a["five_ability_core_mean"] == b["five_ability_core_mean"]
    assert b["headline"] > a["headline"]


def test_core_is_unweighted_over_abilities_and_all_non_core_reported():
    summary = _summary(_base(1.0))
    assert summary["five_ability_core_mean"] == pytest.approx((1 + 0.5 + 0 + 1 + 5 / 6) / 5)
    assert summary["five_ability_core_breakdown"]["summarization"]["n"] == 3
    assert set(summary["separate_abilities"]) == set(SEPARATE)
    assert all(c == {"mean": 1.0, "n": 1} for c in summary["separate_abilities"].values())
    assert summary["abstention_excluded_from_core"] is True


def test_incomplete_core_has_no_mean():
    verdicts = _base(1.0)
    del verdicts["summarization"]
    assert _summary(verdicts)["five_ability_core_mean"] is None


def test_ability_aliases_are_normalised():
    verdicts = _base(1.0)
    verdicts["Summarisation"] = verdicts.pop("summarization")
    verdicts["Knowledge-Update"] = verdicts.pop("knowledge_update")
    assert _summary(verdicts)["five_ability_core_mean"] is not None


def test_paired_comparison_is_seeded_and_refuses_misalignment():
    a = {f"beam_1_{ab}_0": (ab, 1.0) for ab in CORE}
    b = {q: (ab, 0.0) for q, (ab, _) in a.items()}
    out = rescore.paired_comparison(a, b, resamples=50)
    assert out == rescore.paired_comparison(a, b, resamples=50)
    assert out["paired_mean_delta"] == 1.0
    assert out["sign_test"]["p_two_sided"] == out["mcnemar_exact"]["p_two_sided"] == 0.0625
    b.popitem()
    with pytest.raises(ValueError):
        rescore.paired_comparison(a, b)


def test_receipt_schema_and_internal_consistency():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["schema"] == rescore.SCHEMA
    assert receipt["inference_performed"] is False
    assert set(receipt["arms"]) == {"full", "rag", "trace"}
    for arm in receipt["arms"].values():
        assert arm["n_questions"] == 400
        assert all(len(ref["sha256"]) == 64 and ref["path"] for ref in arm["inputs"].values())
        table = arm["per_ability"]
        assert set(table) == set(CORE) | set(SEPARATE)
        assert all({"n", "mean", "truncated"} <= set(c) for c in table.values())
        assert sum(c["truncated"] for c in table.values()) == arm["truncated_rows"]
        assert arm["five_ability_core_mean"] == pytest.approx(
            sum(table[a]["mean"] for a in CORE) / 5)
        assert arm["legacy_ten_ability_macro_mean"] == pytest.approx(
            sum(c["mean"] for c in table.values()) / 10)
    comparisons = receipt["paired_core_comparisons"]
    assert set(comparisons) == {"trace_vs_full", "trace_vs_rag", "rag_vs_full"}
    for name, c in comparisons.items():
        x, y = name.split("_vs_")
        assert c["n_paired"] == 200
        assert c["paired_mean_delta"] == pytest.approx(
            receipt["arms"][x]["five_ability_core_mean"]
            - receipt["arms"][y]["five_ability_core_mean"])
    audit = receipt["receipt_gap_audit"]
    assert audit["m12b_satisfied"] is False
    assert "dataset_sha256" in audit["missing_receipt_fields"]
    assert audit["checks"]["dataset_sha256"]["status"] == "missing"
