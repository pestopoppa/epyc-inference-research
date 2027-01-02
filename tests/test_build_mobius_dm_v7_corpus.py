import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab_prep"))
import build_mobius_dm_v7_corpus as b

OUT = Path("/mnt/raid0/llm/tmp/s4_mobius_v7_work/dataset_v7")


def load(name):
    return [json.loads(x) for x in (OUT / name).read_text().splitlines()]


def test_cost_bucket_boundaries():
    assert [b.cost_bucket(t) for t in (0, 128, 129, 512, 513, 1536, 1537)] == [
        "short", "short", "med", "med", "long", "long", "xlong"]


def test_truncation():
    assert b.truncate_prompt("a" * 6000) == "a" * 6000
    p = "h" * 3500 + "m" * 3000 + "t" * 2200
    t = b.truncate_prompt(p)
    assert t.startswith("h" * 3500) and t.endswith("t" * 2200) and b.TRUNC in t
    a = b.truncate_answer("x" * 2000 + "y" * 2000 + "z" * 1200)
    assert a.startswith("x" * 2000) and a.endswith("z" * 1200) and b.TRUNC in a
    assert b.truncate_answer("short") == "short"


def test_split_disjoint_and_stratified():
    qids = [f"q{i}" for i in range(200)]
    strata = {q: ("T1" if i % 2 else "T2", i % 5 == 0) for i, q in enumerate(qids)}
    s = b.stratified_split(qids, strata, seed=42)
    sets = [set(v) for v in s.values()]
    assert sum(len(x) for x in sets) == 200 and len(set().union(*sets)) == 200
    assert s == b.stratified_split(qids, strata, seed=42)


def _aggs(pass_map):
    return {m: {"pass_rate": 1.0 if p else 0.0, "n_obs": 1, "majority_pass": "yes" if p else "no",
                "median_tokens": 100.0, "median_latency_ms": 5.0, "answer": "ans", "answer_correct": p,
                "answer_tokens": 100} for m, p in pass_map.items()}


def test_no_oracle_leak_post_specialist():
    rows = b.build_rows("q", "T1", "s", "prompt", _aggs(
        {"worker_fast": 0, "frontdoor": 0, "coder_escalation": 1, "architect_general": 0}))
    ps = [r for r in rows if r["edge"] == "post_specialist"]
    assert {r["features"]["executing_role"] for r in ps} == {"coder_escalation", "architect_general"}
    assert "oracle_role" not in json.dumps(rows)
    pre = rows[0]["labels"]
    assert pre["route_tier"] == "hard_code_math" and pre["fast_worker_gate"] == "no"


@pytest.mark.skipif(not OUT.exists(), reason="build output missing")
def test_real_output():
    hold = b.load_holdout()
    assert len(hold) == 60
    ids = {}
    for k in ("train", "calib", "val"):
        rows = load(f"{k}.jsonl")
        ids[k] = {r["task_id"] for r in rows}
        for r in rows:
            assert r["task_id"] not in hold
            f = r["features"]
            if r["edge"] == "post_specialist":
                assert f["executing_role"] in ("coder_escalation", "architect_general")
                assert "oracle_role" not in json.dumps(r) and "specialist_role" not in json.dumps(r)
            assert len(f["request"]) <= 6000 + len(b.TRUNC)
    assert not (ids["train"] & ids["calib"] or ids["train"] & ids["val"] or ids["calib"] & ids["val"])
    for k in ("calib", "val"):
        for r in load(f"{k}_paired_4way.jsonl"):
            assert r["task_id"] in ids[k] and set(r["outcomes"]) == set(b.ROLES)
    for r in load("hardneg_val.jsonl"):
        assert "oracle_role" not in json.dumps(r) and r["metadata"]["question_id"] not in hold
    s = json.loads((OUT / "summary.json").read_text())
    assert s["t4_holdout_overlap"] == 0 and s["holdout_check"]["equals_holdout"]
    assert set(s["cost_bucket_medians"]) == set(b.ROLES)
