"""Unit tests for scripts/ds41_verify_p2_census_oracle.py (DS41-VERIFY-1-CENSUS-ORACLE-1, P2)."""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/ds41_verify_p2_census_oracle.py"
_spec = importlib.util.spec_from_file_location("ds41_p2", _P)
p2 = importlib.util.module_from_spec(_spec)
sys.modules["ds41_p2"] = p2
_spec.loader.exec_module(p2)

L, K = 40, 6
CM = p2.CostModel()


def win(T, acc, shared=False, seed=0):
    """T rows x 40 layers x top-6. shared=True -> every row routes the same experts."""
    rng = np.random.default_rng(seed)
    ids = np.empty((T, L, K), dtype=np.int16)
    for t in range(T):
        for li in range(L):
            ids[t, li] = np.arange(K) if shared else (t * K + np.arange(K)) % 384
    if not shared:
        ids = ids[:, rng.permutation(L)]
    return p2.Window(ids, np.asarray(acc, dtype=bool))


def lb_ref(lb=None):
    lb = p2.layer_bytes(L) if lb is None else lb
    return lb, float(K * lb.sum())


# ---------------------------------------------------------------- 40-layer 0-hash census
def test_constants_40_layers_zero_hash():
    assert p2.N_LAYERS == 40 and p2.N_HASH_LAYERS == 0
    assert p2.routed_layers(40) == 40
    with pytest.raises(ValueError):
        p2.routed_layers(40, 41)


def test_census_unique_experts_disjoint_and_shared():
    lb, _ = lb_ref()
    c = p2.census([win(6, [1] * 6)], lb, K)
    assert c["n_layers"] == 40 and c["n_hash_layers"] == 0 and c["n_routed_layers"] == 40
    for d in range(5):
        bd = c["by_depth"][str(d)]
        assert bd["verify_steps"] == 6 - d
        assert bd["unique_experts_per_step"]["mean"] == 40 * K * (d + 1)
        assert bd["dedup_ratio_vs_no_sharing"] == pytest.approx(1.0)
        assert len(bd["layerwise_mean_unique"]) == 40
    cs = p2.census([win(6, [1] * 6, shared=True)], lb, K)
    for d in range(5):
        assert cs["by_depth"][str(d)]["unique_experts_per_step"]["mean"] == 240
        assert cs["by_depth"][str(d)]["dedup_ratio_vs_no_sharing"] == pytest.approx(1 / (d + 1))


def test_census_ignores_padding():
    ids = np.full((2, L, K), -1, dtype=np.int16)
    ids[:, :, 0] = 7
    w = p2.Window(ids, [1, 1])
    assert w.unique_per_layer(0, 1) == [1] * 40


# ---------------------------------------------------------------- byte weighting
def test_expert_bytes_from_gguf():
    assert p2.EXPERT_BYTES == 3 * 2406481920 // 384 == 18_800_640


def test_byte_weighting_nonuniform():
    lb = np.arange(1, L + 1, dtype=float) * 1e6
    w = win(3, [1, 1, 1])
    u = w.unique_per_layer(0, 1)
    assert p2.active_bytes(u, lb) == pytest.approx(2 * K * lb.sum())
    c = p2.census([w], lb, K)
    bd = c["by_depth"]["1"]
    assert bd["active_bytes_per_step_over_ref"] == pytest.approx(2.0)
    share = np.asarray(bd["layerwise_byte_share"])
    assert share.sum() == pytest.approx(1.0, abs=1e-5)
    assert share == pytest.approx(lb / lb.sum(), abs=1e-6)
    lbu, refu = lb_ref()
    assert p2.census([w], lbu, K)["by_depth"]["0"]["active_bytes_per_step"]["mean"] == pytest.approx(refu)


# ---------------------------------------------------------------- retrospective optimal-depth oracle (incl. d=0)
def _brute(w, lb, ref):
    best = 0.0
    for path in itertools.product(range(5), repeat=w.T):
        t = tok = cost = 0
        i = 0
        while t < w.T:
            n, c, t, _ = p2.cycle(w, t, path[i], CM, lb, ref)
            tok, cost, i = tok + n, cost + c, i + 1
        best = max(best, tok / cost)
    return best


@pytest.mark.parametrize("acc", [[1, 0, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 1, 1]])
def test_oracle_matches_bruteforce(acc):
    lb, ref = lb_ref()
    w = win(len(acc), acc, shared=bool(acc[3]))
    o = p2.oracle([w], CM, lb, ref)
    assert o["rate"] == pytest.approx(_brute(w, lb, ref), rel=1e-9)
    for d in range(5):
        tk, c = p2.fixed_rate([w], d, CM, lb, ref)
        assert o["rate"] >= tk / c - 1e-12


def test_oracle_d0_sunk_latency():
    lb, ref = lb_ref()
    w = win(5, [0] * 5)
    o = p2.oracle([w], CM, lb, ref)
    assert o["depth_hist"] == [5, 0, 0, 0, 0]
    assert o["rate"] == pytest.approx(1 / (CM.c_base + CM.c_expert + CM.c_sunk))
    no_sunk = p2.CostModel(c_sunk=0.0)
    assert p2.oracle([w], no_sunk, lb, ref)["rate"] > o["rate"]


# ---------------------------------------------------------------- >5% held-out renewal-rate gate
def test_gate_passes_with_regime_switch():
    acc = [1] * 10 + [0] * 10
    wins = [win(20, acc, shared=True), win(20, acc[::-1], shared=True), win(20, acc, shared=True)]
    lb, ref = lb_ref()
    g = p2.heldout_gate(wins, CM, lb, ref)
    assert g["status"] == "EVALUATED" and len(g["folds"]) == 3
    assert g["pooled_gain_vs_static_best"] > 0.05
    assert g["gate_pass"] is True and g["decision"].startswith("GO")


def test_gate_fails_when_static_is_optimal():
    wins = [win(12, [0] * 12, seed=s) for s in range(3)]
    lb, ref = lb_ref()
    g = p2.heldout_gate(wins, CM, lb, ref)
    assert all(f["static_best_depth_train"] == 0 for f in g["folds"])
    assert g["pooled_gain_vs_static_best"] == pytest.approx(0.0, abs=1e-12)
    assert g["gate_pass"] is False and g["decision"].startswith("NO-GO")


def test_gate_threshold_is_strict():
    lb, ref = lb_ref()
    wins = [win(12, [0] * 12, seed=s) for s in range(2)]
    assert p2.heldout_gate(wins, CM, lb, ref, gate=-1e-9)["gate_pass"] is True
    assert p2.heldout_gate(wins, CM, lb, ref, gate=0.0)["gate_pass"] is False
    assert p2.heldout_gate(wins[:1], CM, lb, ref)["status"].startswith("NOT_EVALUATED")


def test_run_domain_and_main_blocked(tmp_path):
    r = p2.run_domain([win(10, [1, 0] * 5, seed=s) for s in range(2)], K)
    assert set(r["fixed_depth_rates"]) == {"0", "1", "2", "3", "4"}
    assert r["oracle_gain_vs_static_insample"] >= -1e-12
    out = tmp_path / "o.json"
    assert p2.main(["--out", str(out), "--search-root", str(tmp_path / "none")]) == 0
    doc = json.loads(out.read_text())
    assert doc["n_hash_layers"] == 0 and doc["n_routed_layers"] == 40
    assert doc["gate_result"]["gate_pass"] is None
    assert doc["content_sha256"] == p2.canonical_sha(doc)
