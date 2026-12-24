import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import kv_atp_ref_controller as m  # noqa: E402


@pytest.fixture(scope="module")
def tr():
    return m.synth_trace(L=6, H=4, Q=6, T=200, D=8, seed=1)


def test_atp_cap_bypass_floor_window(tr):
    cfg = m.ATPConfig(cap=0.5, window=20)
    keep, info = m.atp_select(tr, cfg)
    L, _, T = tr.dims
    assert keep.sum(1).max() <= int(0.5 * T)
    assert keep[:, -20:].all()
    assert keep[0].sum() == keep[1].sum() == int(0.5 * T)  # bypassed -> cap
    assert info[0]["tau"] is None and info[2]["tau"] is not None
    assert 0 < info[2]["tau"] <= 1
    floor = int(np.ceil(0.10 * (T - 20)))
    assert all(keep[li].sum() - 20 >= floor for li in range(L))
    k2, _ = m.atp_select(tr, cfg)
    assert np.array_equal(keep, k2)


def test_atp_entropy_and_short_context_fallback(tr):
    assert m.log_norm_entropy(np.full(10, 0.1)) == pytest.approx(1.0)
    assert m.log_norm_entropy(np.array([1.0, 0, 0, 0])) == 0.0
    keep, info = m.atp_select(tr, m.ATPConfig(cap=0.1, window=128))
    assert keep.sum(1).max() <= int(0.1 * 200) and info[0]["fallback_window_clamp"]


def test_value_norm_uses_value_norm():
    r = np.random.default_rng(0)
    attn = np.full((1, 1, 1, 8), 1 / 8)
    vals = np.ones((1, 1, 8, 2))
    vals[0, 0, 5] = 100.0
    t = m.Trace(attn, vals, r.integers(0, 9, 8))
    keep = m.uniform_select(t, np.array([1]), window=0, sink=0, vnorm=True)
    assert keep[0, 0].tolist() == [i == 5 for i in range(8)]
    assert m.uniform_select(t, np.array([1]), 0, 0, vnorm=False)[0, 0].sum() == 1
    assert m.value_norm_select(t, cap=0.5, window=0, sink=0)[0, 0, 5]


def test_adakv_global_topb_threshold(tr):
    L, H, T = tr.dims
    B = np.full(L, 80 * H)
    k = m.adakv_select(tr, B, window=4, sink=2)
    assert (k.sum(axis=(1, 2)) == B).all()
    s = m._head_scores(tr, 0, False)
    free = ~m._protected(T, 4, 2)
    sel = s[k[0] & free]
    rej = s[~k[0] & np.tile(free, (H, 1))]
    assert sel.min() >= rej.max()  # single layer-wide threshold
    assert len({int(x) for x in k[0].sum(1)}) > 1  # heads non-uniform


def test_blind_protocol_leakage():
    t = m.synth_trace(L=2, H=2, Q=2, T=32, seed=3)
    p = m.BlindContextProtocol()
    with pytest.raises(m.LeakageError):
        p.present_query([1, 2])
    p.compress(t, lambda x: x.dims)
    p.present_query([-1, -2])
    assert p.assert_blind(t)
    with pytest.raises(m.LeakageError):
        p.compress(t, lambda x: x.dims)
    q = t.context_ids[5:8].copy()
    p2 = m.BlindContextProtocol()
    p2.compress(t, lambda x: 0)
    p2.present_query(q)
    with pytest.raises(m.LeakageError):
        p2.assert_blind(t)


def test_receipt_schema_iso_vs_matched(tr, tmp_path):
    r = m.build_receipt(tr, cap=0.5, window=16)
    assert m.validate_receipt(r)
    L, H, T = tr.dims
    for meth in m.METHODS:
        a = r["iso_cap"][meth]
        assert a["nominal_cap_entries"] == L * H * int(0.5 * T)
        assert a["effective_retained_entries"] <= a["nominal_cap_entries"]
    atp = r["iso_cap"]["atp"]
    assert atp["effective_retained_entries"] <= atp["nominal_cap_entries"]
    mr = r["matched_retention"]
    assert mr["atp"]["effective_retained_entries"] == atp["effective_retained_entries"]
    for meth in ("value_norm", "adakv_topb", "uniform"):
        assert mr[meth]["effective_retained_entries"] == atp["effective_retained_entries"]
    bad = json.loads(json.dumps(r))
    bad["protocol"]["query_leakage"] = 1
    with pytest.raises(ValueError):
        m.validate_receipt(bad)
    assert len(json.dumps(r)) < 100_000


def test_peaked_atp_compresses_below_cap():
    t = m.synth_trace(L=6, H=4, Q=6, T=200, D=8, seed=2, peaked=True)
    r = m.build_receipt(t, cap=0.5, window=16)
    a = r["iso_cap"]["atp"]
    assert a["effective_retained_entries"] < a["nominal_cap_entries"]
    mr = r["matched_retention"]
    for meth in ("value_norm", "adakv_topb", "uniform"):
        assert mr[meth]["effective_retained_entries"] == a["effective_retained_entries"]
        assert r["iso_cap"][meth]["effective_retained_entries"] > a["effective_retained_entries"]


def test_path_b_differs_from_path_a():
    t = m.synth_trace(L=4, H=4, Q=4, T=120, D=8, seed=4, peaked=True)
    cfg = m.ATPConfig(cap=0.5, window=10, smooth=1)
    k0, i0 = m.atp_select(t, cfg)
    vals = t.values.copy()
    vals[:, :, 30:34] *= 50.0  # Path B only; attn (Path A) untouched
    k1, i1 = m.atp_select(m.Trace(t.attn, vals, t.context_ids), cfg)
    for a, b in zip(i0, i1):
        assert (a["C"], a["S"], a["tau"]) == (b["C"], b["S"], b["tau"])
    assert not np.array_equal(k0, k1)
