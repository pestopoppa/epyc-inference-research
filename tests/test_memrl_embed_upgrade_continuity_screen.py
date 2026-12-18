"""Synthetic-data tests for the J2 continuity screen (numpy only; no faiss needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import memrl_embed_upgrade_continuity_screen as m  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RECEIPT = REPO / "data/s2-dec18-audit-recovery-20261218/MEMRL-EMBED-UPGRADE-CONTINUITY-SCREEN-1"


def _meta(n_keys=60, per=3):
    rows = []
    i = 0
    for k in range(n_keys):
        for j in range(per):
            rows.append({"idx": i, "id": f"id{i}", "key": f"k{k:03d}", "action": "a", "outcome": "success",
                         "action_type": "routing", "q_value": 0.5, "created_at": f"2026-01-{1 + k // 3:02d}T{j:02d}:00:00"})
            i += 1
    return rows


def test_split_disjoint_and_validator():
    sp = m.build_split(_meta(), n_queries=10, n_cal=20, min_corpus=10)
    rep = m.validate_split(sp, n_queries=10)
    assert rep["key_overlap_query_corpus"] == 0 and len(sp["cal"]) == 20
    sp["corpus"].append(sp["queries"][0])  # inject leakage
    with pytest.raises(AssertionError):
        m.validate_split(sp, n_queries=10)


def test_split_too_small_corpus():
    with pytest.raises(ValueError):
        m.build_split(_meta(), n_queries=10, n_cal=20, min_corpus=10_000)


def _pairs(n=400, ds=32, dd=16, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, ds)).astype(np.float32)
    w = rng.standard_normal((ds, dd)).astype(np.float32)
    return m.l2norm(x), m.l2norm(x @ w + noise * rng.standard_normal((n, dd)).astype(np.float32))


def test_procrustes_rank_bound_both_orientations():
    x, y = _pairs()
    for a, b in ((x, y), (y, x)):
        for n in (5, 10, 40):
            f = m.fit_procrustes(a[:n], b[:n])
            assert f["rank"] <= min(n - 1, a.shape[1], b.shape[1])
            assert np.linalg.matrix_rank(f["W"]) <= f["rank"]


def test_ridge_fit_uses_only_calibration_and_recovers():
    x, y = _pairs()
    f = m.fit_ridge(x[:300], y[:300])
    pred = m.apply_affine(f, x[300:])
    cos = (pred * y[300:]).sum(1).mean()
    assert cos > 0.8
    f2 = m.fit_ridge(x[:300], y[:300])  # deterministic, test rows never used
    assert np.allclose(f["W"], f2["W"])


def test_shuffled_control_degrades():
    x, y = _pairs()
    good, _ = m.make_mapper("ridge_regression", x[:200], y[:200])
    bad, _ = m.make_mapper("shuffled_ridge_regression", x[:200], y[:200])
    cg = (good(x[300:]) * y[300:]).sum(1).mean()
    cb = (bad(x[300:]) * y[300:]).sum(1).mean()
    assert cg > cb + 0.3


def test_unaligned_and_mean_shift_shapes():
    x, y = _pairs()
    for meth in ("unaligned", "mean_shift"):
        f, _ = m.make_mapper(meth, x[:20], y[:20])
        assert f(x[:3]).shape == (3, y.shape[1])


def test_metrics_perfect_and_disjoint():
    gold = np.arange(20).reshape(2, 10)
    nd, rc = m.ndcg_recall(gold, gold)
    assert np.allclose(nd, 1) and np.allclose(rc, 1)
    nd, rc = m.ndcg_recall(gold, gold + 100)
    assert np.allclose(nd, 0) and np.allclose(rc, 0)


def test_bootstrap_ci_contains_mean_and_is_seeded():
    d = np.random.default_rng(1).normal(-0.05, 0.1, 500)
    a, b = m.paired_bootstrap(d), m.paired_bootstrap(d)
    assert a == b and a["lb95"] < a["mean"] < a["ub95"]


def _cand(**kw):
    c = {"orientation": "query_to_old", "n_cal": 100, "method": "ridge_regression", "ndcg_mean": 0.99,
         "ndcg_delta_lb": -0.005, "route_delta_lb_pp": -0.5, "critical_miss_delta": 0, "p95_ms": 0.2}
    c.update(kw)
    return c


@pytest.mark.parametrize("kw,speed", [
    ({}, 3.0),
])
def test_decide_go(kw, speed):
    assert m.decide([_cand(**kw)], {("query_to_old", 100): 0.0}, speed)["verdict"] == "GO"


@pytest.mark.parametrize("kw,speed", [
    ({"ndcg_delta_lb": -0.02}, 3.0), ({"route_delta_lb_pp": -1.5}, 3.0), ({"critical_miss_delta": 1}, 3.0),
    ({"p95_ms": 1.5}, 3.0), ({}, 1.5), ({"ndcg_mean": 0.02}, 3.0),
])
def test_decide_drop(kw, speed):
    assert m.decide([_cand(**kw)], {("query_to_old", 100): 0.0}, speed)["verdict"] == "DROP"


def test_decide_leakage_drops():
    assert m.decide([_cand()], {}, 3.0, leakage_ok=False)["verdict"] == "DROP"


def test_latency_helper_and_route_outcomes():
    lat = m.latency_ms(lambda v: v @ np.ones((8, 4), np.float32), 8, n=50)
    assert lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]
    top = np.array([[0, 1, 2, 3, 4]])
    sims = np.ones((1, 5))
    ok, crit, _ = m.route_outcomes(top, sims, np.array(["x"] * 5, dtype=object), np.full(5, 0.9),
                                   ["y"], ["success"], np.array([True]))
    assert ok[0] == 0 and crit[0] == 1
    ok, crit, _ = m.route_outcomes(top, sims, np.array(["x"] * 5, dtype=object), np.full(5, 0.9),
                                   ["y"], ["success"], np.array([False]))
    assert ok[0] == 0 and crit[0] == 0  # invalid stays in the denominator


def test_pii_scan():
    assert m.pii_scan("x " + "123456" + "789012" + " y") and not m.pii_scan("abc" + "1" * 11)


@pytest.mark.skipif(not RECEIPT.with_suffix(".json").exists(), reason="receipt not generated")
def test_committed_receipt_schema_and_no_pii():
    txt = RECEIPT.with_suffix(".json").read_text()
    md = RECEIPT.with_suffix(".md").read_text()
    assert not m.pii_scan(txt) and not m.pii_scan(md)
    r = json.loads(txt)
    assert r["verdict"] in ("GO", "DROP")
    assert r["split"]["n_total"] == 1000 and r["split"]["n_valid"] + r["split"]["n_invalid_or_abstain"] == 1000
    assert r["split"]["n_corpus"] >= 10000 and r["split"]["key_overlap_query_corpus"] == 0
    assert len(r["raw_outputs"]["sha256"]) == 64 and r["raw_outputs"]["lines"] > 0
    assert r["cost"]["full_reembed_wall_s"] > 0
    for x in r["results"]:
        if x["method"] == "rank_limited_procrustes":
            assert x["rank"] <= x["n_cal"] - 1
