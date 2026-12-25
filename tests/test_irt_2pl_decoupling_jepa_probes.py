import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import irt_2pl_decoupling_jepa as m  # noqa: E402


def _irt_data(seed=0, n=400, items=30):
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n)
    a = rng.uniform(0.8, 2.0, items)
    b = rng.normal(size=items)
    p = 1 / (1 + np.exp(-a * (theta[:, None] - b)))
    return theta, (rng.random(p.shape) < p).astype(float)


def test_irt_recovery_and_flagging():
    theta, X = _irt_data()
    X[:, 5] = 1 - X[:, 5]
    fit = m.fit_irt_2pl(X)
    assert m.spearman(theta, fit["theta"]) >= 0.95
    assert fit["a"][5] < 0
    assert 5 in fit["non_monotone_items"]


def test_leave_one_benchmark():
    _, X = _irt_data(1)
    labels = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    out = m.leave_one_benchmark_sensitivity(X, labels)
    assert set(out["per_benchmark"]) == {"A", "B", "C"}
    assert out["min_spearman"] > 0.8


def test_decoupling_and_qv():
    refs = [str(i) for i in range(20)]
    fast = refs[:10] + ["x"] * 10
    slow = ["x"] * 3 + refs[3:6] + ["x"] * 4 + refs[10:20]
    r = m.evaluate_decoupling_transitions(fast, slow, refs)
    assert (r["fast_only"], r["slow_only"], r["both"], r["neither"]) == (7, 10, 3, 0)
    assert r["net_gain_slow_over_fast"] == 3
    assert abs(r["mcnemar_p"] - 0.6291) < 1e-3
    v = np.repeat(np.arange(4), 25)
    collapsed = m.compute_a2jepa_continuation_bias(v % 3, v)
    diverse = m.compute_a2jepa_continuation_bias(np.tile(np.arange(5), 20), v)
    assert collapsed["q"] < 1e-9 and collapsed["marginal_var"] > 0 and collapsed["collapsed"]
    assert diverse["q"] > 0.5 and not diverse["collapsed"]


def test_procrustes_prh_prefilter():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    al = m.orthogonal_procrustes_alignment(X, X @ Q)
    assert al["error"] < 1e-6 and np.allclose(al["R"], Q, atol=1e-6)
    scenes = np.repeat(np.arange(5), 20)
    F = rng.normal(size=(100, 8)) * 0.1 + np.eye(5, 8)[scenes] * 3
    rho = m.compute_prh_scene_rho(F, scenes)["rho"]
    assert 0.9 < rho <= 1.0
    labels = rng.random(400) < 0.3
    feats = rng.normal(size=(400, 12)) + labels[:, None] * np.linspace(0.5, 1.5, 12)
    res = m.rank_frozen_visual_prefilter(feats, labels, k=20)
    assert res["roc_auc"] > 0.9 and res["top20_recall"] > 0.2
