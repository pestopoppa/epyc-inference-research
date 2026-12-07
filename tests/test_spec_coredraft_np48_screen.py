"""Tests for the SPEC-COREDRAFT-NP48-OFFLINE-SCREEN-1 solver, split and GO/DROP rule."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/benchmark/spec_coredraft_np48_screen.py"
RECEIPT = ROOT / "data/c26-campaign-20261207/SPEC-COREDRAFT-NP48-OFFLINE-SCREEN-1.json"

spec = importlib.util.spec_from_file_location("spec_coredraft_np48_screen", SCRIPT)
screen = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = screen
spec.loader.exec_module(screen)


@pytest.fixture(scope="module")
def receipt():
    return json.loads(RECEIPT.read_text())


def test_d08_counterexample_is_fixed():
    curves, cost, d_max = screen.d08_counterexample()
    assert screen.naive_algorithm1(curves, cost, d_max).ratio == pytest.approx(2.0)
    got = screen.solve(curves, cost, d_max)
    assert got.ratio == pytest.approx(2.9)
    assert sorted(got.depths) == [0, 1]
    assert screen.brute_force(curves, cost, d_max).ratio == pytest.approx(2.9)


@pytest.mark.parametrize("floor", [1e-3, 0.8, 2.0, 50.0])  # never .. always binding
@pytest.mark.parametrize("overhead", [0.0, 1.2])
def test_matches_exhaustive_search(floor, overhead):
    rng = np.random.default_rng(3)
    for _ in range(80):
        n, d_max = int(rng.integers(1, 5)), int(rng.integers(0, 5))
        # Rounding creates ties; the zero slope is the fully degenerate cost.
        curves = [np.cumprod(rng.uniform(0.1, 1, d_max)).round(1).tolist() for _ in range(n)]
        slope = float(rng.choice([0.0, rng.uniform(0, 1.5)]))
        cost = screen.StepCost(float(rng.uniform(-1, 2)), slope, floor, overhead)
        got = screen.solve(curves, cost, d_max)
        assert all(0 <= d <= d_max for d in got.depths)
        assert got.ratio == pytest.approx(screen.allocation_ratio(curves, cost, got.depths))
        assert got.ratio == pytest.approx(screen.brute_force(curves, cost, d_max).ratio, rel=1e-9)


@pytest.mark.parametrize("floor", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_floor(floor):
    with pytest.raises(ValueError, match="t_floor"):
        screen.StepCost(1.0, 1.0, floor)


def test_rejects_increasing_survival():
    with pytest.raises(ValueError, match="nonincreasing"):
        screen.solve([[0.5, 0.6]], screen.StepCost(1.0, 1.0, 0.1), 2)


def test_solver_under_50us_per_step():
    # Best of three runs, so that another process on the shared cores cannot fail the test.
    best = min((screen.benchmark_solver(2000) for _ in range(3)), key=lambda b: b["p95_us"])
    assert best["p50_us"] < 50
    assert best["p95_us"] < 50


def test_latency_and_survival_fits_recover_known_model():
    truth = screen.LatencyModel((5.0, 2.0, 3.0, 1.5, 0.7), 1.0)
    rows = []
    for batch in (1, 2, 5):
        for depth in (0, 1, 3, 6):
            accepted = sum(screen.geometric(0.8, depth))
            row = screen.Row(f"{batch}/{depth}", batch, depth, 0.0, depth, accepted, 1.0)
            rows.append(
                replace(row, tps=1e3 * batch * (1 + accepted) / truth.predict(row))
            )
    model = screen.fit_latency(rows)
    assert model.coef == pytest.approx(truth.coef, rel=1e-6)
    assert 0 < model.t_floor < min(r.step_ms for r in rows)
    assert screen.fit_q(rows) == pytest.approx(0.8)


def test_net_tps_charges_overhead_per_step():
    # 10 tokens per step at 100 tok/s is a 100 ms step; 10 ms of overhead makes it 110 ms.
    assert screen.net_tps(100.0, 10.0, 10_000) == pytest.approx(10 / 0.110)


def test_check_split_rejects_leaks():
    a = screen.Row("a", 4, 2, 0.0, 2, 1, 10.0, ("r1",))
    b = replace(a, label="b")
    c = replace(a, label="c", requests=("r2",))

    def group(train, held):
        return screen.Group("g", "MI210", 2, "", True, [train], {"np4": [held]}, [train])

    screen.check_split(group(a, c))
    with pytest.raises(ValueError, match="requests in both"):
        screen.check_split(group(a, b))
    with pytest.raises(ValueError, match="rows in both"):
        screen.check_split(group(a, a))


@pytest.mark.parametrize(
    ("gain", "solver_ok", "verdict"),
    [
        (5.0, True, "GO"),
        (12.0, True, "GO"),
        (4.999, True, "DROP"),
        (-3.0, True, "DROP"),
        (12.0, False, "DROP"),
        (float("nan"), True, "DROP"),
    ],
)
def test_go_drop_threshold(gain, solver_ok, verdict):
    assert screen.decide(gain, solver_ok) == verdict


def test_receipt_schema_and_verdict(receipt):
    assert receipt["schema"] == screen.SCHEMA
    assert receipt["task"] == screen.TASK
    assert receipt["rule"]["go_threshold_pct"] == 5.0
    assert receipt["solver"]["latency"]["p95_us"] < 50
    assert receipt["solver"]["optimality"]["pass"]
    assert receipt["limitations"]
    assert {s["name"] for s in receipt["sources"]} == set(screen.SOURCES)
    assert all(len(s["sha256"]) == 64 for s in receipt["sources"])

    gating = [c for c in receipt["cells"] if c["gating"]]
    assert {c["np"] for c in gating} == {4, 8}
    assert {c["device"] for c in gating} == {"MI210", "Zen5"}
    for c in gating:
        # The gain must be net of overhead and against the named incumbent.
        reference = c["incumbents"][c["strongest_incumbent"]]["tok_s"]
        assert c["router"]["net_tok_s"] < c["router"]["gross_tok_s"]
        expected = screen.pct(c["router"]["net_tok_s"], reference)
        assert c["net_gain_pct"] == pytest.approx(expected, abs=0.01)
    gain = screen.geomean_gain([c["net_gain_pct"] for c in gating])
    assert receipt["summary"]["net_gain_pct"] == pytest.approx(gain, abs=1e-3)
    assert receipt["verdict"] == screen.decide(gain)


def test_receipt_split_is_disjoint(receipt):
    for fit in receipt["calibration"]:
        assert fit["train_rows"] and fit["holdout_rows"]
        assert not set(fit["train_rows"]) & set(fit["holdout_rows"])
        assert fit["t_floor_ms"] > 0


def test_real_trace_groups_split():
    if not screen.DEFAULT_TRACE_REPO.exists():
        pytest.skip("trace repository not available")
    data, _ = screen.load_sources(screen.DEFAULT_TRACE_REPO)
    groups = screen.build_groups(data)
    for group in groups:
        screen.check_split(group)
        if group.gating:
            assert {r.batch for rows in group.holdout.values() for r in rows} <= {4, 8}
    assert sum(g.request_disjoint for g in groups) == 2
