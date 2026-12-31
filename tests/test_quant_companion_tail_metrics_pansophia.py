import json
import math

import pytest

from scripts.analysis.pansophia_calibration_loader import (
    PROVENANCE_TABLE,
    calibration_config,
    load_calibration_prompts,
)
from scripts.analysis.quant_companion_tail_metrics import (
    score_positions,
    synthetic_validation,
    truncated_kl,
)


def test_synthetic_validation_and_receipt():
    result = synthetic_validation()
    assert result["argmax_flips"] == result["high_margin_flips"] == 10
    assert result["positions"] == result["high_margin_positions"] == 1000
    assert result["argmax_flip_rate"] == result["high_margin_flip_rate"] == 0.01
    assert result["mean_tv"] == 0.005
    assert result["cvar_90"] == 0.05
    assert result["cvar_99"] == 0.5
    assert result["cvar_90_positions"] == 100
    assert result["cvar_99_positions"] == 10
    receipt = PROVENANCE_TABLE.with_name("synthetic_validation_receipt.json")
    assert result == json.loads(receipt.read_text())


def test_ceiling_tails_and_margin_filter():
    reference = [(0.75, 0.25), (0.5625, 0.4375)] + [(0.75, 0.25)] * 9
    candidate = [row[::-1] for row in reference[:2]] + reference[2:]
    result = score_positions(reference, candidate, margin_threshold=0.5)
    assert result["tv_by_position"] == [0.5, 0.125] + [0.0] * 9
    assert result["cvar_90"] == 0.3125
    assert result["cvar_99"] == 0.5
    assert result["argmax_flips"] == 2
    assert result["high_margin_positions"] == 10
    assert result["high_margin_flips"] == 1
    assert result["high_margin_flip_rate"] == 1 / 11
    assert result["high_margin_conditional_flip_rate"] == 0.1


def test_ties_and_empty_confident_denominator():
    result = score_positions([(0.5, 0.5)], [(0.25, 0.75)], margin_threshold=0.1)
    assert result["argmax_flips"] == 1
    assert result["high_margin_flips"] == 0
    assert result["high_margin_conditional_flip_rate"] is None


def test_truncated_kl_coarsens_negative_tail_contribution():
    p, q = (0.75, 0.125, 0.125), (0.25, 0.25, 0.5)
    bound = truncated_kl({2: math.log(p[0])}, {2: math.log(q[0])})
    full = sum(a * math.log(a / b) for a, b in zip(p, q))
    assert bound["lower_bound"] is True
    assert bound["top_k"] == 1
    assert bound["kl_nats"] == pytest.approx(0.5 * math.log(3))
    assert bound["kl_nats"] < full < p[0] * math.log(p[0] / q[0])
    assert truncated_kl({2: math.log(p[0])}, {2: math.log(p[0])})["kl_nats"] == 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_inputs_raise(bad):
    row = (0.75, 0.25)
    for p, q in [(row, (bad, 0.25)), ((bad, 0.25), row)]:
        with pytest.raises(ValueError):
            score_positions([p], [q], margin_threshold=0.5)
    with pytest.raises(ValueError):
        score_positions([row], [row], margin_threshold=bad)
    for p, q in [(bad, -1.0), (-1.0, bad)]:
        with pytest.raises(ValueError):
            truncated_kl({0: p}, {0: q})


def test_invalid_shapes_and_infinite_kl():
    with pytest.raises(ValueError):
        score_positions([(0.5, 0.5)], [], margin_threshold=0)
    with pytest.raises(ValueError):
        score_positions([(0.5, 0.5)], [(0.5, 0.4, 0.1)], margin_threshold=0)
    with pytest.raises(ValueError):
        truncated_kl({0: -1}, {1: -1})
    with pytest.raises(ValueError, match="mass exceeds"):
        truncated_kl({0: 0, 1: 0}, {0: -1, 1: -1})
    with pytest.raises(ValueError, match="infinite"):
        truncated_kl({0: -1}, {0: 0})


def test_pansophia_provenance():
    table = json.loads(PROVENANCE_TABLE.read_text())
    assert table["card_license"] == "other"
    assert table["redistribution"] is False
    sources = {entry["source"]: entry for entry in table["sources"]}
    assert len(sources) == len(table["sources"]) == 30
    assert all(entry["redistribution"] is False for entry in sources.values())
    assert sources["facebook/natural_reasoning"]["card_license"] == "cc-by-nc-4.0"
    assert sources["CohereLabs/Global-MMLU"]["card_license"] == "apache-2.0"
    assert sources["HuggingFaceH4/MATH-500"]["card_license"] is None
    assert sources["HuggingFaceH4/MATH-500"]["terms_status"] == "unresolved"


@pytest.mark.parametrize("blend", ["balanced", "multilingual"])
def test_adapter_uses_export_split_and_filters_sources(blend):
    source = "CohereLabs/Global-MMLU"
    rows = [
        {"source": source, "config": "es", "split": "test",
         "text": "synthetic plain", "text_chatml": "synthetic serialized"},
        {"source": "HuggingFaceH4/MATH-500", "text": "synthetic excluded"},
    ]
    options = dict(blend=blend, size_mb=5, config=f"{blend}-5mb", approved_sources={source})
    assert list(load_calibration_prompts(rows, split="train", **options)) == ["synthetic plain"]
    assert list(load_calibration_prompts(
        rows, split="train", text_field="text_chatml", **options
    )) == ["synthetic serialized"]
    with pytest.raises(ValueError, match="local export"):
        list(load_calibration_prompts(rows, split="test", **options))
    with pytest.raises(ValueError, match="local export"):
        list(load_calibration_prompts(rows, split="train", **(options | {"config": "heldout"})))
    with pytest.raises(ValueError, match="approved_sources"):
        list(load_calibration_prompts(rows, split="train", **(options | {"approved_sources": []})))
    with pytest.raises(ValueError, match="blank"):
        list(load_calibration_prompts([{"source": source, "text": " "}], split="train", **options))


@pytest.mark.parametrize(("blend", "size"), [("heldout", 5), ("balanced", 2), ("balanced", True)])
def test_invalid_calibration_configs(blend, size):
    with pytest.raises(ValueError):
        calibration_config(blend, size)
