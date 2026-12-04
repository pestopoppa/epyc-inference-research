"""Unit tests for scripts/ds41_verify_p5_cost_controller.py (DS41-VERIFY-4 P5 controller replay). Synthetic fixtures only."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_verify_p5_cost_controller.py"
_spec = importlib.util.spec_from_file_location("ds41_p5", _P)
p5 = importlib.util.module_from_spec(_spec)
sys.modules["ds41_p5"] = p5
_spec.loader.exec_module(p5)

L, K, E = 3, 2, 16


def _windows(seed=0, n=3, T=40):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ids = np.empty((T, L, K), np.int16)
        cur = np.stack([rng.choice(E, K, replace=False) for _ in range(L)])
        for t in range(T):
            if rng.random() < 0.3:
                cur = np.stack([rng.choice(E, K, replace=False) for _ in range(L)])
            ids[t] = cur
        acc = rng.random(T) < 0.6
        out.append(p5.Window(ids, acc))
    return out


def test_prf():
    assert p5.prf(3, 4, 6) == pytest.approx((0.5, 0.75, 0.6))
    assert p5.prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_cycle_and_sunk_d0():
    ids = np.zeros((4, 1, 2), np.int16)
    ids[:, 0, 1] = [1, 2, 3, 4]
    w = p5.Window(ids, np.array([0, 1, 1, 0], bool))
    cm = p5.CostModel(c_base=1.0, c_expert=1.0, c_draft=0.1, c_sunk=0.5)
    assert p5.cycle(w, 0, 0, cm, 2) == (1, pytest.approx(1 + 1 + 0.5), 1, 0)
    tk, c, nt, d = p5.cycle(w, 0, 3, cm, 2)   # accepts rows 1,2 then rejects row 3; union {0,1,2,3,4}
    assert (tk, nt, d) == (3, 3, 3) and c == pytest.approx(1 + 5 / 2 + 0.3)
    assert p5.cycle(w, 2, 4, cm, 2)[3] == 1     # clipped to window tail


@pytest.mark.parametrize("name", p5.CONTROLLERS)
def test_each_controller_regret_nonneg_and_metrics(name):
    wins = _windows()
    res = p5.run_all(wins, k=K, pred_k=4)
    r = res["controllers"][name]
    assert r["renewal_regret"] >= -1e-12
    assert r["tokens"] == sum(w.T for w in wins)
    assert 0 <= r["topk_recall"] <= 1 and 0 <= r["topk_f1"] <= 1
    assert sum(r["depth_histogram"].values()) == r["cycles"]


def test_oracle_dominates_every_fixed_depth():
    wins = _windows(seed=3)
    cm, kn = p5.CostModel(), L * K
    orc = p5.oracle_rate(wins, cm, kn)
    for d in range(p5.D_MAX + 1):
        tok = cost = 0.0
        for w in wins:
            t = 0
            while t < w.T:
                tk, c, t, _ = p5.cycle(w, t, d, cm, kn)
                tok, cost = tok + tk, cost + c
        assert orc >= tok / cost - 1e-12


def test_controller_behaviours():
    cm = p5.CostModel()
    a = p5.AdaSpecNP(L, L * K, cm, 4)
    a.alpha = 0.95
    assert a.depth() == p5.D_MAX
    a.alpha = 0.05
    assert a.depth() == 0
    f = p5.FateR4Floor(L, L * K, cm, 4)
    assert f.depth() == 0                             # no history -> floor
    s = [frozenset({1, 2})] * L
    f.hist = [s, s]
    assert f.overlap() == 1.0 and f.depth() == p5.D_MAX
    ids = np.tile(np.array([[3, 5]], np.int16), (6, L, 1))
    w = p5.Window(ids, np.ones(6, bool))
    r = p5.R0EwmaSTMoE(L, L * K, cm, 2)
    r.observe(w, 0, 2, 2)
    assert r.hot()[0] == frozenset({3, 5})
    t = p5.TurboSpecD0(L, L * K, cm, 2)
    for _ in range(6):
        t.observe(w, 0, 4, 4)
    assert t.alpha > 0.5 and t.depth() == p5.D_MAX    # identical routes + full acceptance -> deepest
    assert t.hot()[0] == frozenset({3, 5})


def test_perfect_prediction_recall_one():
    ids = np.tile(np.array([[3, 5]], np.int16), (60, L, 1))
    w = p5.Window(ids, np.ones(60, bool))
    r = p5.replay([w], "turbospec_d0", p5.CostModel(), L * K, 2)
    assert r["topk_recall"] > 0.8 and r["topk_f1"] > 0.8   # only the cold first cycle misses


def test_deterministic_replay():
    a = p5.run_all(_windows(seed=7))
    b = p5.run_all(_windows(seed=7))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _write_shard(d: Path, wins):
    rows, ids = [], []
    for sid, w in enumerate(wins):
        for t in range(w.T):
            rows.append((sid, t, t, 1, 1, int(w.acc[t])))
            ids.append(w.ids[t])
    r = np.array(rows, dtype=p5.ROW_DTYPE)
    d.mkdir(parents=True)
    r.tofile(d / "routing_trace.rows.bin")
    np.asarray(ids, "<i2").tofile(d / "routing_trace.ids.i16")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    man = {"schema": p5.SCHEMA_ID, "layers": [{"layer": i, "n_experts": E, "top_k": K} for i in range(L)],
           "ids": {"sha256": sha(d / "routing_trace.ids.i16")}, "rows_sha256": sha(d / "routing_trace.rows.bin")}
    (d / "routing_trace.json").write_text(json.dumps(man))
    return man


def test_main_end_to_end_and_blocked(tmp_path):
    wins = _windows(seed=1, n=2, T=20)
    m = _write_shard(tmp_path / "tr" / "s0", wins)
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps({"model": "fixture", "prose_manifest": m, "code_manifest": m}))
    out = tmp_path / "o.json"
    p5.main(["--manifest", str(mf), "--out", str(out), "--search-root", str(tmp_path / "tr")])
    doc = json.loads(out.read_text())
    assert doc["status"] == "OK" and doc["content_sha256"] == p5.canonical_sha(doc)
    assert doc["domains"]["prose"] == doc["domains"]["code"]
    out2 = tmp_path / "o2.json"
    p5.main(["--manifest", str(mf), "--out", str(out2), "--search-root", str(tmp_path / "tr")])
    assert out.read_text().replace(str(out), "") == out2.read_text().replace(str(out2), "")
    blocked = tmp_path / "b.json"
    p5.main(["--manifest", str(mf), "--out", str(blocked), "--search-root", str(tmp_path / "none")])
    bd = json.loads(blocked.read_text())
    assert bd["status"] == "BLOCKED_TRACE_BINARIES_NOT_RETAINED" and "oracle_renewal_rate" not in bd["domains"]["prose"]
