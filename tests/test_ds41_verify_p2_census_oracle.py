"""Tests for the DS41 P2 census, DDR5 C(d) fit, alpha-sweep oracle and PII guard."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "p2_oracle", Path(__file__).resolve().parents[1] / "scripts/ds41_verify_p2_census_oracle.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def _wins(n=3, T=12, L=2, K=2, seed=0):
    rng = np.random.default_rng(seed)
    return [m.Window(rng.integers(0, 16, size=(T, L, K)), np.full(T, 255)) for _ in range(n)]


def test_unknown_acceptance_is_not_accepted():
    w = m.Window(np.array([[[1]], [[2]]]), np.array([255, 255]))
    with pytest.raises(ValueError, match="unknown acceptance"):
        m.cycle(w, 0, 1, m.CostModel(), m.layer_bytes(1), 18800640)


def test_invalid_label_rejected():
    with pytest.raises(ValueError):
        m.Window(np.array([[[1]]]), np.array([7]))


def test_occupancy_and_residency():
    w = m.Window(np.array([[[1, 2]], [[1, 3]]]), np.array([0, 1]))
    ledger = m.route_ledger({"sample": [w]})
    depth = ledger["domains"]["sample"]["1"]
    assert depth["layer_mean_union"] == [3.0]
    assert depth["occupancy_histogram"] == {"1": 2, "2": 1}
    assert depth["residency_by_gib"]["4"]["object_hit_rate"] == 1


def test_ddr5_model_matches_ds41_verify3_sublinear_table():
    hw = m.DDR5Model()
    assert hw.expert_us(np.array([1])) == pytest.approx(37.6013, rel=1e-4)
    assert hw.expert_us(np.array([8])) == pytest.approx(56.9929, rel=1e-4)
    assert hw.expert_us(np.array([0, 0])) == 0.0
    assert m.DDR5Model(contention_factor=0.5).expert_us(np.array([1])) == pytest.approx(2 * 37.6013, rel=1e-4)
    assert m.DDR5Model(contention_factor=0.0).bw_eff == pytest.approx(500e3 * 0.05)


def test_load_hw_reads_receipt_and_overrides(tmp_path):
    p = tmp_path / "hw.json"
    p.write_text(json.dumps({"task_id": "X", "trace_provenance": {"trace_source_kind": "calibrated_synthetic_mct1"},
                             "replay": {"expert_bytes": 18800640, "hardware_model": {
                                 "ddr5_bw_gb_s": 400.0, "ddr5_contention_factor": 1.0, "min_ddr5_fraction": 0.05,
                                 "cpu_token_exponent": 0.2},
                                 "sublinear_cpu_scaling": [{"tokens": 1, "cpu_us": 47.0016}]}}))
    hw, prov = m.load_hw(p, {"ddr5_bw_gb_s": None})
    assert hw.ddr5_bw_gb_s == 400.0 and prov["trace_source_kind"] == "calibrated_synthetic_mct1"
    assert prov["sublinear_table_max_rel_err"] < 1e-4 and "not wall-clock" in prov["honesty_note"]
    hw2, prov2 = m.load_hw(p, {"ddr5_bw_gb_s": 250.0})
    assert hw2.ddr5_bw_gb_s == 250.0 and prov2["cli_overrides"] == {"ddr5_bw_gb_s": 250.0}
    assert m.load_hw(None, {})[0] == m.DDR5Model()


def test_load_alpha_and_nospec(tmp_path):
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"conf1": {"status": "OK", "base_rate": 0.75, "n_rounds": 512},
                             "validation": {"n_censored": 0, "depth": 1}}))
    a = m.load_alpha(c)
    assert a["base_rate"] == 0.75 and a["n_rounds"] == 512 and a["n_censored"] == 0
    assert m.load_alpha(tmp_path / "missing.json")["base_rate"] is None
    s = tmp_path / "s.json"
    s.write_text(json.dumps({"sweep": {"d1k": {"nospec": {"mean": 10.0, "cv": 0.01, "cv_ok": True, "draft_n": 0},
                                               "d1": {"mean": 10.0, "draft_n": 0}}}}))
    n = m.load_nospec(s)
    assert n["step_us"] == pytest.approx(1e5) and "caveat" in n


def test_cost_fit_is_exact_at_d0_and_bounded():
    hw = m.DDR5Model()
    tables = m.step_table(_wins(), hw, 3)
    # d=0: every routed slot unique-per-row in a layer => reference equals bytes / BW
    for tb in tables:
        assert np.allclose(tb[:, 0, 0], tb[:, 0, 1] / hw.bw_eff)
    fit = m.fit_cost(tables, hw, 3)
    assert set(fit["fits"]) == {"linear_bytes", "bytes_x_occupancy_power"}
    assert fit["selected"] in fit["fits"]
    sel = fit["fits"][fit["selected"]]
    assert sel["max_abs_rel"] == min(f["max_abs_rel"] for f in fit["fits"].values())
    assert set(sel["per_depth"]) == {"0", "1", "2", "3"}
    assert fit["verified_lt_5pct"] == (sel["max_abs_rel"] < 0.05)
    cd = [fit["C_d_mean_us"][str(d)] for d in range(4)]
    assert all(b > a for a, b in zip(cd, cd[1:]))


def test_time_edges_and_no_spec_has_no_draft_cost():
    tb = m.step_table(_wins(1, T=6), m.DDR5Model(), 2)[0]
    acc = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)
    e = m.time_edges(tb, acc, 100.0, 50.0, 2)
    n, c, nt, d = e[0][0]
    assert (n, nt, d) == (1, 1, 0) and c == pytest.approx(100.0 + tb[0, 0, 0])
    n, c, nt, d = e[0][2]
    assert (n, nt) == (2, 2) and c == pytest.approx(100.0 + tb[0, 2, 0] + 100.0)
    assert len(e[-1]) == 1  # last row cannot speculate past window


def test_draw_labels():
    assert m.draw_labels(5, 1.0, None).tolist() == [1] * 5
    lab = m.draw_labels(20000, 0.75, np.random.default_rng(1))
    assert abs(lab.mean() - 0.75) < 0.02


def test_oracles_dominate_static_and_envelope_coincides():
    wins = _wins(4, T=10)
    tables = [t[:, :3] for t in m.step_table(wins, m.DDR5Model(), 2)]
    sw = m.alpha_sweep(tables, ["a", "a", "b", "b"], 1000.0, 100.0, alphas=(0.5, 1.0), n_seeds=2, d_max=2)
    for v in sw.values():
        r = v["heldout_rate_tok_s"]
        assert r["clairvoyant_oracle"] >= r["routing_oracle"] - 1e-9
        assert r["clairvoyant_oracle"] >= max(r["static_C_d_z"], r["static_global_best_d"], r["true_no_spec_d0"]) - 1e-9
    one = sw["1"]
    assert one["seeds"] == 1 and one["label_kind"] == "deterministic_all_accept_envelope"
    assert one["clairvoyant_oracle_gain_vs_static_z"] == pytest.approx(one["routing_oracle_gain_vs_static_z"])
    v = m.verdict(sw, 0.5)
    assert v["verdict"] in ("GO", "NO-GO") and v["primary_alpha"] == 0.5
    assert (v["verdict"] == "GO") == sw["0.5"]["routing_gate_pass"]


def test_routing_oracle_policy_prefers_depth_when_all_accept():
    tb = m.step_table(_wins(1, T=8), m.DDR5Model(), 3)[0]
    pol, rate = m.routing_oracle_policy(tb, 1.0, 1000.0, 1.0, 3)
    assert pol[0] == 3
    pol0, _ = m.routing_oracle_policy(tb, 0.0, 1000.0, 1.0, 3)
    assert all(p == 0 for p in pol0)


def test_pii_guard():
    with pytest.raises(ValueError):
        m.sanitize(10 ** 11)
    with pytest.raises(ValueError):
        m.sanitize(5.5e12)
    with pytest.raises(ValueError):
        m.guarded_dumps({"x": "id " + "1" * 12})
    assert m.sanitize(0.8787878787878788) == 0.878788
    assert m.sanitize(99999999999) == 99999999999
    txt = m.guarded_dumps({"h": "a" * 10 + "1" * 54, "v": 1 / 3, "big": 4512153600})
    json.loads(txt)
    assert m.guarded_dumps({"sha": "0" * 64})
