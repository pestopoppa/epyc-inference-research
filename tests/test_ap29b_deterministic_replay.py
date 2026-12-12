"""Synthetic deterministic replay checks; never opens production journals."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "ap29b", Path(__file__).resolve().parents[1] / "scripts/benchmark/ap29b_deterministic_replay.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def row(identity, quality=1, reliability=1, cost=.5, speed=1):
    return dict(id=identity, quality=quality, reliability=reliability, cost=cost, speed=speed)


def test_gates_and_pareto():
    rows = [row("bad", reliability=.1, speed=100), row("a", speed=2),
            row("b", speed=1), row("c", quality=.1, speed=100)]
    assert [r["id"] for r in m.lexicographic(rows, .5, .5)] == ["a", "b"]
    assert m.lexicographic(rows, 2, 1) == []
    assert m.passes(rows[1], 1, 1)


def test_chapter08_formula():
    assert m.scalarized(1, 2, .15) == pytest.approx(.85)
    assert m.scalarized(.3, 5, .15) == pytest.approx(-.3)
    assert m.scalarized(0, 100, .15) == 0
    assert m.scalarized(-.3, 100, .15) == -.3
    assert m.scalarized(1, .5, .15) == 1
    assert m.scalarized(.1, 100, 1) == -1


def test_rank_math():
    a = list("abcd")
    assert m.agreement(a, a)["kendall_tau"] == 1
    rev = m.agreement(a, a[::-1])
    assert rev["kendall_tau"] == -1
    assert rev["spearman_rho"] == -1
    assert rev["overlap"]["1"]["count"] == 0
    assert rev["overlap"]["5"] == {"count": 4, "denominator": 4}
    swap = m.agreement(a, list("bacd"))
    assert swap["kendall_tau"] == pytest.approx(2/3)
    assert swap["spearman_rho"] == pytest.approx(.8)
    assert m.agreement(["x"], ["x"])["kendall_tau"] is None
    with pytest.raises(ValueError):
        m.agreement(["x", "x"], ["x", "x"])


def test_era_audit(tmp_path):
    base = dict(row("x"), metric_schema_version=1,
                eval_details=dict(objective_policy_live="legacy", speed_metric_mode="batch"))
    rows = [base, dict(base, eval_details=dict(objective_policy_live="legacy",
                                              speed_metric_mode="request")),
            dict(base, metric_schema_version="1"), dict(base, bug_corrupted_by="bug"),
            dict(base, metric_schema_version=2), dict(base, quality=None)]
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n{bad\nnull\n")
    groups, counts, sources, v2 = m.audit([p])
    assert len(groups) == 3
    assert sum(c["count"] for c in counts) == 8
    assert len(v2) == 1
    assert sources[0]["lines"] == 8
    assert m.era(base) != m.era(rows[2])


def test_quantiles_and_abstention():
    assert m.quantile([0, 1, 2, 3], .75) == 2.25
    r = dict(row("a"), timestamp="", eval_details={})
    result = m.replay({(2, "policy", "speed"): [r]})
    assert all(x["status"] == "unmeasured_cost_abstain" for x in result)
