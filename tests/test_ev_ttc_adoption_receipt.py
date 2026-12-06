"""Evidence gates and reproduction of the pinned public rebuttal."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ttc_receipt", ROOT / "scripts/benchmark/ev_ttc_adoption_receipt.py")
ttc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ttc)


def claim(n=400):
    items = [{"id": str(i), "baseline": i % 2 == 0, "candidate": i % 3 == 0,
              "baseline_stopped": True, "candidate_stopped": True} for i in range(n)]
    return {"paired_outcomes": {"items": items},
            "identity_or_rerun_arm": {"type": "same_config_rerun", "items": items},
            "both_stopped_subset": {"item_ids": [x["id"] for x in items]},
            "wall_clock_per_correct": {"baseline": 2.0, "candidate": 3.0}}


@pytest.mark.parametrize("field", ttc.REQUIRED_FIELDS)
def test_missing_fields_fail_closed(field):
    evidence = claim()
    assert ttc.validate_claim(evidence) == (True, [])
    del evidence[field]
    valid, errors = ttc.validate_claim(evidence)
    assert not valid and field in errors


def test_minimum_n_and_bad_evidence():
    assert not ttc.validate_claim(claim(399))[0]
    evidence = claim()
    evidence["wall_clock_per_correct"]["candidate"] = float("nan")
    assert not ttc.validate_claim(evidence)[0]
    evidence = claim()
    evidence["both_stopped_subset"]["item_ids"] = []
    assert not ttc.validate_claim(evidence)[0]


def test_exact_power():
    assert ttc.required_paired_n(44 / 475, 0.05) == 312
    assert ttc.required_paired_n(20 / 175, 0.05) == 380
    with pytest.raises(ValueError):
        ttc.required_paired_n(0.01, 0.05)


def test_public_trace_receipt():
    path = ROOT / "data/c26-campaign-20261206/EV-TTC-ADOPTION-RECEIPT-1.json"
    receipt = json.loads(path.read_text())
    assert receipt["source"]["sha256"] == ttc.SOURCE_SHA256
    score = ttc.score_pairs(receipt["paired_outcomes"]["items"])
    assert score == receipt["paired_outcomes"]["score"]
    assert (score["n"], score["baseline_solved"], score["candidate_solved"],
            score["gained"], score["lost"], score["mcnemar_exact_p"]) == (
                475, 368, 368, 22, 22, 1.0)
    assert score["paired_95_ci"][0] < 0 < score["paired_95_ci"][1]
    assert not ttc.validate_claim(receipt)[0]
