import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_dume_colab as R


def make_stats(H=16, E=3, n=500, seed=0):
    rng = np.random.RandomState(seed)
    mu = rng.randn(E, H) * 2
    xs = [mu[k] + rng.randn(n, H) for k in range(E)]
    stats = []
    for x in xs:
        s = R.DomainStats(H)
        s.update(x)
        stats.append(s)
    return stats, xs


def test_ridge_matches_normal_equations():
    stats, xs = make_stats()
    X = np.vstack(xs)
    Y = np.repeat(np.eye(3), 500, axis=0)
    lam_rel = 1e-2
    W, _ = R.fit_router(stats, "none", lam_rel, col_norm=False)
    sxx = X.T @ X
    lam = lam_rel * np.trace(sxx) / X.shape[1]
    ref = np.linalg.solve(sxx + lam * np.eye(16), X.T @ Y)
    assert np.abs(W - ref).max() < 1e-9


def test_ridge_routes_separable_clusters():
    stats, xs = make_stats()
    W, b = R.fit_router(stats, "l2", 1e-3)
    for k, x in enumerate(xs):
        assert (R.route(x, W, b, "l2").argmax(1) == k).mean() > 0.9


def test_bias_variant_runs_and_differs():
    stats, _ = make_stats()
    W0, b0 = R.fit_router(stats, "none", 1e-3, bias=False, col_norm=False)
    W1, b1 = R.fit_router(stats, "none", 1e-3, bias=True, col_norm=False)
    assert W1.shape == W0.shape and np.abs(b1).sum() > 0 and np.abs(b0).sum() == 0


@pytest.mark.parametrize("norm", R.NORMS)
def test_norm_modes_and_rms_identity(norm):
    x = np.random.RandomState(1).randn(7, 16)
    y = R.normalize(x, norm)
    if norm == "l2":
        assert np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-9)
    if norm == "rms":
        assert np.allclose(np.sqrt((y ** 2).mean(1)), 1, atol=1e-9)
    if norm == "none":
        assert y is x
    # rms stats derived from l2 stats equal direct computation
    s = R.DomainStats(16)
    s.update(x)
    xr = R.normalize(x, "rms")
    xx, sx = s.get("rms")
    assert np.allclose(xx, xr.T @ xr, atol=1e-9) and np.allclose(sx, xr.sum(0), atol=1e-9)
    with pytest.raises(ValueError):
        R.normalize(x, "bogus")


def test_top1_vs_softmax_weights():
    stats, xs = make_stats()
    W, b = R.fit_router(stats, "l2", 1e-3)
    t1 = R.route(xs[0], W, b, "l2", "top1")
    sm = R.route(xs[0], W, b, "l2", "softmax")
    assert set(np.unique(t1)) <= {0.0, 1.0} and np.allclose(t1.sum(1), 1)
    assert np.allclose(sm.sum(1), 1) and (sm > 0).all()
    assert (t1.argmax(1) == sm.argmax(1)).all()


def test_add_remove_exact_vs_rebuild():
    stats, xs = make_stats()
    probe = np.vstack(xs)
    for k in range(3):
        r = R.add_remove_audit(stats, k, "l2", 1e-3, probe)["fp64"]
        assert r["max_abs_err_sxx"] < 1e-5 and r["max_abs_err_sxy"] < 1e-5
        assert r["rel_frobenius_err_sxx"] < 1e-5 and r["max_abs_err_W"] < 1e-5
        assert r["routing_argmax_agreement_pct"] == 100.0
    r32 = R.add_remove_audit(stats, 1, "l2", 1e-3, probe)["fp32"]
    assert r32["rel_frobenius_err_sxx"] < 1e-5


def test_order_control():
    stats, _ = make_stats()
    oc = R.order_control(stats)
    assert oc["n_orders"] == 6 and oc["max_rel_frobenius_diff"] < 1e-5


def test_disjoint_guard():
    rep = R.assert_disjoint({"a": ["x", "y"], "b": ["z"]})
    assert sum(rep.values()) == 0
    with pytest.raises(AssertionError):
        R.assert_disjoint({"a": ["x", "y"], "b": ["y"]})
    sp = R.split_texts([f"t{i}" for i in range(100)] + ["t1"], {"train": 40, "calib": 20, "test": 20})
    assert sum(R.assert_disjoint(sp).values()) == 0 and len(sp["calib"]) == 20


def test_feature_shift_invalidation():
    rng = np.random.RandomState(0)
    w = rng.randn(8, 8).astype(np.float32)
    cache = R.StatsCache(R.fingerprint_arrays([("q", w)]), "STATS")
    assert R.cache_get(cache, R.fingerprint_arrays([("q", w.copy())])) == ("STATS", False)
    w2 = w.copy()
    w2[3, 3] = np.nextafter(w2[3, 3], np.float32(9))  # 1-ulp shift
    assert R.cache_get(cache, R.fingerprint_arrays([("q", w2)])) == (None, True)
    assert R.fingerprint_arrays([("a", w)]) != R.fingerprint_arrays([("b", w)])


def test_verdict_go_and_drop():
    base = {"disjoint_overlap_total": 0, "add_remove": {"fp64": {"rel_frobenius_err_sxx": 1e-14}},
            "cache_invalidation": {"detected": True},
            "headline": {"dume_minus_wavg_ci95_low": 0.5, "loss_vs_expert_pp": {"math": 1.0}}}
    assert R.verdict(base)["verdict"] == "GO"
    bad = json.loads(json.dumps(base))
    bad["headline"]["loss_vs_expert_pp"]["math"] = 3.0
    assert R.verdict(bad)["verdict"] == "DROP"
    bad = json.loads(json.dumps(base))
    bad["headline"]["dume_minus_wavg_ci95_low"] = -0.1
    assert R.verdict(bad)["verdict"] == "DROP"
    bad = json.loads(json.dumps(base))
    bad["cache_invalidation"]["detected"] = False
    assert "feature-shift" in R.verdict(bad)["reasons"][0]


def test_cli_dry_run(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert R.main(["--dry-run", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["dry_run"] and rec["disjoint_overlap_total"] == 0
    assert rec["cache_invalidation"]["detected"]
    assert rec["add_remove"]["fp64"]["rel_frobenius_err_sxx"] < 1e-5
    assert len(rec["router_normalization_table"]) == 3 * len(R.LAMBDAS_REL) * 2
    assert "verdict" in capsys.readouterr().out


def test_parser_defaults():
    a = R.build_parser().parse_args([])
    assert a.out.endswith("moe_dume_upcycle_unlearn_1.json") and not a.dry_run
