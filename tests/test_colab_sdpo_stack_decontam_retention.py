import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import sdpo_stack_decontam_retention as m  # noqa: E402


def test_uniform_rank16_and_optout():
    s = m.build_lora_spec(4)
    assert s["r"] == 16 and s["lora_alpha"] == 32 and set(s["layer_ranks"].values()) == {16}
    with pytest.raises(m.SpecError):
        m.build_lora_spec(4, layer_ranks={0: 32})
    with pytest.raises(m.SpecError):
        m.build_lora_spec(4, rank=8)
    ok = m.build_lora_spec(4, layer_ranks={0: 32}, nonuniform_justification="ablation-early-heavy")
    assert ok["layer_ranks"][0] == 32
    bad = dict(s, lora_alpha=16)
    with pytest.raises(m.SpecError):
        m.validate_lora_spec(bad)


def test_assistant_only_budget():
    ex = [{"prompt_ids": [1] * 10, "response_ids": [2] * 3}, {"prompt_ids": [1] * 5, "response_ids": [2] * 4}]
    assert m.build_labels([1, 1], [7])[:2] == [-100, -100]
    r = m.token_budget_report(ex, budget=7)
    assert r["supervised_tokens"] == 7 and r["total_tokens"] == 22 and r["within_budget"]
    assert not m.token_budget_report(ex, budget=6)["within_budget"]


HELD = [{"id": "h1", "text": "Natalia sold clips to 48 of her friends in April and then half as many in May", "suite": "gsm8k"}]
LONG = "Natalia sold clips to 48 of her friends in April and then half as many in May plus some more words"


def rows():
    return [
        {"id": "a", "text": "totally unrelated alpha", "source": "GSM8K"},
        {"id": "b", "text": "Natalia sold clips to 48 of her friends in April, and then half as many in May!", "source": "x"},
        {"id": "c", "text": LONG, "source": "x"},
        {"id": "d", "text": "keep me one two three four five six seven", "source": "x"},
        {"id": "e", "text": "Keep me,  one two three four five six seven", "source": "x"},
        {"id": "f", "text": "another distinct row entirely", "source": "y"},
    ]


def test_four_stages():
    res = m.run_four_stage_decontamination(rows(), HELD, k=5, overlap_threshold=0.5)
    assert res.drop_counts == {"source_overlap": 1, "exact_hash": 1, "ngram_overlap": 1, "within_split_dedup": 1}
    assert [r["id"] for r in res.retained] == ["d", "f"]
    assert res.receipt["retained_ids"] == ["d", "f"]
    assert res.dropped["exact_hash"] == ["b"]


def mk(t, ins, tool):
    return {"target": t, "guards": {"instruction": {"pass": ins, "total": 100}, "tool_calling": {"pass": tool, "total": 100}}}


def test_retention_pass_and_hold():
    base = {42: mk(0.3, 80, 70), 137: mk(0.3, 80, 70)}
    good = {42: mk(0.4, 80, 70), 137: mk(0.5, 81, 70)}
    r = m.evaluate_stage_retention(base, good)
    assert r["stacked_decision"] == "PROMOTE_STACK" and abs(r["A"] - 0.15) < 1e-9
    assert abs(r["N"] - (r["A"] + r["B"])) < 1e-9
    bad = {42: mk(0.6, 80, 70), 137: mk(0.6, 60, 70)}
    r = m.evaluate_stage_retention(base, bad)
    assert r["stacked_decision"] == "HOLD_KEEP_BASE" and r["base_deployable"] and r["slips"]
    assert r["guards"]["instruction@137"]["stacked_pass"] == 60
    r = m.evaluate_stage_retention(base, good, guard_floor=0.9)
    assert r["stacked_decision"] == "HOLD_KEEP_BASE"
    with pytest.raises(m.SpecError):
        m.evaluate_stage_retention(base, good, seeds=(1, 2))


def test_bundle(tmp_path):
    base = {42: mk(0.3, 80, 70), 137: mk(0.3, 80, 70)}
    ret = m.evaluate_stage_retention(base, base)
    ex = [{"prompt_ids": [1] * 4, "response_ids": [2] * 2}]
    m.build_offline_bundle(tmp_path, spec=m.build_lora_spec(2), examples=ex, rows=rows(), heldout=HELD,
                           retention=ret, token_budget=10, k=5)
    assert m.validate_offline_bundle(tmp_path) == []
    m.build_offline_bundle(tmp_path, spec=m.build_lora_spec(2), examples=ex, rows=rows(), heldout=HELD,
                           token_budget=1, k=5)
    assert "token budget exceeded" in m.validate_offline_bundle(tmp_path)
    assert m.validate_offline_bundle(tmp_path / "none") == ["missing receipt"]
