"""Tests for scripts/benchmark/cpu_capacity_curve_fit.py (offline, zero inference)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "cpu_capacity_curve_fit", ROOT / "scripts/benchmark/cpu_capacity_curve_fit.py")
ccf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ccf)


def _synth(a=3.0, b=0.8, c=0.01, e=0.02, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    for n in (1, 2, 4, 8):
        for d in (512, 16384, 32768):
            y = a + b * math.log(n) - c * d / 1000 - e * (n - 1) * d / 1000
            pts.append({"np": n, "depth_tokens": d,
                        "agg_tps": math.exp(y + rng.normal(0, noise)), "source": "synthetic"})
    return pts


def test_ols_exact_recovery():
    x = np.column_stack([np.ones(5), np.arange(5.0)])
    r = ccf.ols(x, 2.0 + 3.0 * np.arange(5.0))
    assert np.allclose(r["coef"], [2.0, 3.0]) and r["r2"] > 0.999999 and r["dof"] == 3


def test_interaction_recovered_and_material():
    f = ccf.fit_role(_synth(noise=0.005))
    assert f["fitted_params"] == ["a", "b", "c", "e"]
    assert abs(f["coefficients"]["e"] - 0.02) < 0.002
    assert f["interaction_term_verdict"] == "MATERIAL"
    assert f["loo_max_abs_err_pct"] is not None and f["r2_log"] > 0.99


def test_no_interaction_not_material():
    f = ccf.fit_role(_synth(e=0.0, noise=0.01, seed=3))
    assert f["interaction_term_verdict"] == "NOT_MATERIAL"


def test_interaction_not_identifiable_without_joint_grid():
    pts = [p for p in _synth() if p["depth_tokens"] == 512]
    f = ccf.fit_role(pts)
    assert "e" in f["not_identifiable_params"] and "c" in f["not_identifiable_params"]
    assert f["interaction_term_verdict"] == "NOT_IDENTIFIABLE"


def test_grid_coverage_lists_missing():
    cov = ccf.grid_coverage([{"np": 1, "depth_tokens": 100}])
    assert cov["measured_cells"] == [{"np": 1, "depth": "short"}]
    assert len(cov["missing_cells"]) == 11


def test_receipt_schema(tmp_path):
    out = tmp_path / "r.json"
    assert ccf.main(["--output", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["schema"] == ccf.SCHEMA and rec["era"].startswith("E22")
    assert {"sources", "roles", "verdict", "decision_grid"} <= set(rec)
    for role in rec["roles"].values():
        assert role["measured_points"] and all(p["source"] for p in role["measured_points"])
        assert {"fit", "missing_cells", "measured_cells"} <= set(role)
        assert len(role["missing_cells"]) + len(role["measured_cells"]) == 12
    for s in rec["sources"]:
        assert s["status"] in {"USED", "MISSING", "EXCLUDED_ERA_FENCE", "INSPECTED_NOT_USED"}
