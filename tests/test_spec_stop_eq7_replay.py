import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import spec_stop_eq7_replay as m  # noqa: E402


def test_ols_cost_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    eu = {w: 8.0 + 3.0 * (w - 1) + 0.5 * (w - 1) ** 2 for w in range(1, 10)}
    widths = np.repeat(np.arange(1, 10), 20)
    y = np.array([40 + 10 * (w - 1) + 0.7 * eu[w] for w in widths]) + rng.normal(0, 0.01, len(widths))
    fit = m.fit_cost_model(widths, y, eu)
    assert abs(fit["a_ms"] - 40) < 0.1 and abs(fit["b_ms_per_K"] - 10) < 0.1
    assert abs(fit["c_ms_per_expert"] - 0.7) < 0.05
    assert fit["r2_medians"] > 0.999 and fit["rmse_medians_ms"] < 0.05


def test_eq7_is_brute_force_argmin():
    rng = np.random.default_rng(1)

    def cost(K):
        return 50 + 11 * K

    for _ in range(300):
        p = rng.uniform(0, 1, m.KMAX).tolist()
        k = m.eq7_k(p, cost)
        vals = [cost(K) / (1 + sum(np.prod(p[: i + 1]) for i in range(K))) for K in range(m.KMAX + 1)]
        assert vals[k] <= min(vals) + 1e-12


def test_eq7_extremes():
    def cost(K):
        return 50 + 10 * K

    assert m.eq7_k([1.0] * 4, cost) == 4
    assert m.eq7_k([0.0] * 4, cost) == 0
    assert m.pmin_k([0.9, 0.6, 0.4, 0.9], 0.5) == 2


def test_bootstrap_ci():
    rng = np.random.default_rng(2)
    base = np.c_[rng.uniform(50, 100, 40), rng.uniform(2000, 4000, 40)]
    same = m.bootstrap_ratio(base, base, 500, rng)
    assert same["ratio"] == 1.0 and same["ci95"] == [1.0, 1.0]
    faster = base * np.array([1.0, 1 / 1.1])
    r = m.bootstrap_ratio(faster, base, 500, rng)
    assert abs(r["ratio"] - 1.1) < 1e-9 and r["ci95"][0] > 1.0


def test_verdict_rules():
    def v(g, lo, hi):
        return {"ratio": 1 + g / 100, "gain_pct": g, "ci95": [lo, hi]}

    keep = {T: {"a": v(4, 1.01, 1.07)} for T in ("0.3", "1.0")}
    assert m.verdict(keep, False) == "KEEP candidate"
    close = {T: {"a": v(5, 1.02, 1.08), "b": v(0.5, 0.99, 1.015)} for T in ("0.3", "1.0")}
    assert m.verdict(close, False) == "CLOSE"
    inc = {"0.3": {"a": v(1.2, 0.99, 1.04)}, "1.0": {"a": v(4, 1.01, 1.07)}}
    assert m.verdict(inc, False) == "INCONCLUSIVE"
    assert m.verdict(keep, True).startswith("FUTILITY")
    assert list(itertools.islice(m.RULES, 1)) == ["eq7"]


def test_missing_inputs_documented(tmp_path):
    out = tmp_path / "r.json"
    m.main(["--cafe1-out", str(tmp_path / "nope1"), "--cafe2-out", str(tmp_path / "nope2"), "--out", str(out)])
    import json

    d = json.loads(out.read_text())
    assert d["verdict"] == "INCONCLUSIVE" and len(d["missing_inputs"]) == 4
