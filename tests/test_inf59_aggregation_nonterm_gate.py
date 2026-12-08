import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "inf59_gate", ROOT / "scripts/benchmark/inf59_aggregation_nonterm_gate.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

FIXTURE = g.build_fixture(n_filler=100)


def _fmt(gold):
    return ", ".join(gold) if isinstance(gold, list) else str(gold)


def _records(wrong=0, unfinished=0):
    out = []
    for n, item in enumerate(FIXTURE):
        rec = {"item_id": item["item_id"], "finish_reason": "stop", "hit_max_steps": False,
               "output": f"reasoning\nANSWER: {_fmt(item['gold'])}"}
        if n < unfinished:
            rec.update(finish_reason="length", output="still counting")
        elif n < unfinished + wrong:
            rec["output"] = "ANSWER: nothing"
        out.append(rec)
    return out


def _gate(candidate, baseline=None, **kw):
    return g.evaluate_inf59_gate(candidate, baseline or _records(), FIXTURE, **kw)


def test_fixture_deterministic_and_gold_derivable_from_scattered_facts():
    assert FIXTURE == g.build_fixture(n_filler=100)
    assert len(FIXTURE) == 60 and {i["op"] for i in FIXTURE} == set(g.OPS)
    for item in FIXTURE:
        assert all(f in item["prompt"] for f in item["facts"])
        q = item["prompt"].split("Question: ")[1]
        if item["op"] in ("count", "sum"):
            depot = re.search(r"depot (\w+)\?", q).group(1)
            vals = [int(m) for m in re.findall(rf"depot {depot} received (\d+)", item["prompt"])]
            assert item["gold"] == (len(vals) if item["op"] == "count" else sum(vals))
        else:
            a, b = (set(re.findall(rf"team {t} holds the (\w+)", item["prompt"]))
                    for t in ("Alpha", "Beta"))
            assert item["gold"] == sorted(a | b if item["op"] == "union" else a & b)


def test_exact_partial_miss_scoring():
    item = {"op": "union", "gold": ["a", "b", "c", "d"]}
    assert g.score_answer(item, "D, c, b, a.")["exact"] == 1.0
    part = g.score_answer(item, "a, b, x")
    assert part["exact"] == 0.0 and part["recall"] == 0.5
    assert part["f1"] == pytest.approx(4 / 7)
    assert g.score_answer(item, "x, y")["f1"] == 0.0
    num = {"op": "sum", "gold": 1200}
    assert g.score_answer(num, "1,200")["exact"] == 1.0
    assert g.score_answer(num, "1200 or 1300")["exact"] == 0.0


@pytest.mark.parametrize("patch,reason", [
    ({"finish_reason": "length"}, "length"),
    ({"finish_reason": None}, "abnormal_finish"),
    ({"hit_max_steps": True}, "max_steps"),
    ({"output": "no terminal line"}, "missing_terminal_answer"),
    ({"output": "ANSWER: 3\nwait, let me recount"}, "missing_terminal_answer"),
])
def test_unfinished_is_separate_from_wrong(patch, reason):
    item = {"op": "count", "gold": 3}
    base = {"finish_reason": "stop", "hit_max_steps": False, "output": "ANSWER: 3"}
    assert g.classify(item, base)["status"] == g.CORRECT
    assert g.classify(item, {**base, "output": "ANSWER: 4"})["status"] == g.WRONG
    got = g.classify(item, {**base, **patch})
    assert got["status"] == g.UNFINISHED and reason in got["reasons"]


def test_full_pass_at_the_boundary():
    res = _gate(_records(wrong=3))
    assert res["verdict"] == "PASS", res["failures"]
    assert res["delta_non_termination_rate"] == 0.0


def test_refuses_nontermination_when_finished_accuracy_passes():
    res = _gate(_records(unfinished=7))
    assert res["verdict"] == "FAIL"
    assert res["aggregation_accuracy_drop_finished"] == 0.0
    assert {"non_termination_rate", "delta_non_termination_rate"} <= set(res["failures"])
    assert res["candidate"]["counts"][g.WRONG] == 0


def test_refuses_accuracy_when_everything_terminates():
    res = _gate(_records(wrong=4))
    assert res["failures"] == ["aggregation_accuracy_drop_finished",
                               "aggregation_accuracy_drop_all"]


def test_delta_ceiling_and_combined_loss():
    assert _gate(_records(unfinished=4))["failures"] == [
        "aggregation_accuracy_drop_all", "delta_non_termination_rate"]


def test_fail_closed_inputs():
    good = _records()
    for bad in (good[:-1], good + good[:1], []):
        assert _gate(bad)["verdict"] == "FAIL"
    for kw in ({"max_drop": 0.2}, {"max_nonterm_rate": float("nan")}):
        assert _gate(good, **kw)["verdict"] == "FAIL"
    assert g.evaluate_inf59_gate(good, good, FIXTURE[:10])["verdict"] == "FAIL"
    assert "baseline_uninformative" in _gate(good, _records(wrong=20))["failures"]


def test_prereg_positive_and_negative():
    m = g.build_memento_prereg()
    assert g.validate_memento_prereg(m) == []
    assert g.validate_memento_prereg(m, for_execution=True)
    ready = {**m, "ea_pool_screen_receipt_sha256": "a" * 64, "pooled_arm": "CE10"}
    assert g.validate_memento_prereg(ready, for_execution=True) == []
    for patch in ({"keep_ratio": 0.5}, {"eviction_unit": "per_head"}, {"arms": ["FULL"]},
                  {"pooled_arm": "E1"}, {"ea_pool_screen_receipt_sha256": "x"}, {"extra": 1}):
        assert g.validate_memento_prereg({**ready, **patch}), patch
    assert g.validate_memento_prereg({k: v for k, v in m.items() if k != "futility"})
    assert g.validate_memento_prereg(None)


def test_doc_manifest_matches_code():
    doc = (ROOT / "docs/design/inf59_aggregation_nonterm_and_memento_gate_20261208.md").read_text()
    block = re.search(r"```json\n(.*?)```", doc, re.DOTALL).group(1)
    assert json.loads(block) == g.build_memento_prereg()
