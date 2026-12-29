"""Offline tests for DS41F-HOPT-BELADY-AND-MAYA-REPLAY-1 (synthetic, CPU-only)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hopt_mod", REPO / "scripts/analysis/ds41f_hopt_belady_maya_replay.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def _rand_trace(t=200, k=6, ne=64, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(ne, k, replace=False) for _ in range(t)])


def test_belady_dominates_and_horizon_monotone_to_belady():
    ids = _rand_trace()
    r = {n: m.sim_layer(ids, 16, "opt", h)[0] for n, h in [("1", 1), ("3", 3), ("inf", None)]}
    lru = m.sim_layer(ids, 16, "lru")[0]
    lfu = m.sim_layer(ids, 16, "lfu")[0]
    assert r["inf"] >= max(lru, lfu, r["1"], r["3"])
    assert r["inf"] >= m.sim_layer(ids, 16, "opt", 10_000)[0] - 0  # large horizon == Belady
    assert m.sim_layer(ids, 16, "opt", 10_000)[0] == r["inf"]


def test_belady_exact_tiny_case():
    ids = np.array([[0], [1], [2], [0], [1]])
    # slots=2: Belady evicts 1? sequence 0,1,2(evict 1->farthest? next uses: 0@3,1@4 -> evict 1),0 hit,1 miss => 1 hit
    assert m.sim_layer(ids, 2, "opt", None)[0] == 1
    assert m.sim_layer(ids, 2, "lru")[0] == 0


def test_single_owner_invariant():
    o = m.ShardOwnership(n_layers=2, n_expert=8)
    o.promote((0, 3))
    assert o.check()["shards"] == 16
    with pytest.raises(AssertionError):
        o.migrate((0, 3), ("node", 0), ("gpu", 0))  # stale source -> double-owner attempt
    o.demote((0, 3))
    assert o.owner[(0, 3)] == o.home[(0, 3)]
    o.owner.pop((1, 1))
    with pytest.raises(AssertionError):
        o.check()


def test_crossover_monotone_in_load_and_512mib_cap():
    c = m.maya_crossover()
    assert c["hot_slots_total"] * m.EXPERT_BYTES <= 512 * m.MIB
    h = [r["breakeven_hot_hit_rate"] for r in c["rows"]]
    assert all(a > b for a, b in zip(h, h[1:]))
    assert 0 < h[-1] < h[0] < 1


def test_window_union_cardinality_and_m5_trigger():
    t = np.tile(_rand_trace(4, ne=384)[:2], (400, 1))[:, None, :]  # alternating 2 rows -> large overlap
    t = np.repeat(t, 1, axis=1)
    st = m.window_union_stats(np.concatenate([t] * 1)[: m.ROWS], windows=(4,))
    w = st["windows"]["4"]
    assert w["mean_union"] <= 12 and w["m5_trigger_fires"]
    rnd = np.stack([_rand_trace(m.ROWS, ne=384, seed=5)], axis=1)
    assert m.window_union_stats(rnd, windows=(2,))["windows"]["2"]["mean_drop_pct"] < 5


def test_basalt_default_off_and_fixed_denominator():
    sc = m.synth_scores()
    res = np.zeros(6, bool)
    keep, w, d = m.tail_filter(sc, res, 0.5, 0.5)  # disabled by default
    assert keep.all() and d == 0 and np.isclose(w.sum(), 1.0)
    keep, w, d = m.tail_filter(sc, res, 0.05, 0.10, enabled=True)
    assert (~keep).any() and d <= 0.10
    # fixed denominator: surviving weights unchanged, sum < 1 unless renormalised
    assert np.allclose(w[keep], sc[keep] / sc.sum()) and np.isclose(w.sum(), 1 - d)
    _, w2, _ = m.tail_filter(sc, res, 0.05, 0.10, enabled=True, renormalize=True)
    assert np.isclose(w2.sum(), 1.0)
    # resident experts are never dropped
    keep, _, _ = m.tail_filter(sc, np.ones(6, bool), 0.5, 0.5, enabled=True)
    assert keep.all()


def test_dual_stats_and_overlap_synthetic():
    tr = _rand_trace(m.ROWS, ne=384, seed=3)[:, None, :]
    ds = m.dual_stats(tr, 39)
    assert set(ds["accepted_row_hit_rate"]) == {"demand_all_rows", "accepted_only"}
    ov = m.draft_overlap(tr[:80], positions=2)
    assert len(ov["positions"]) == 2 and ov["positions"][0]["draft_overlap"] > ov["positions"][0]["last_token_overlap"]


def test_receipt_if_present():
    p = REPO / "data/c26-campaign-20261130/DS41F-HOPT-BELADY-AND-MAYA-REPLAY-1.json"
    if not p.exists():
        pytest.skip("receipt not generated")
    assert p.stat().st_size < 200_000
    r = json.loads(p.read_text())
    for d in ("code", "prose"):
        for row in r["a_policy_hit_rates"][d].values():
            assert row["Belady-OPT"] >= max(row["LRU"], row["LFU"], row["H-OPT-H3"], row["ELDR-ExactClassLRU"])
            assert row["H-OPT-H3"] >= row["H-OPT-H1"] - 0.005
    assert "SSD" in r["scope"]["ssd_tier"] or "REMOVED" in r["scope"]["ssd_tier"]
