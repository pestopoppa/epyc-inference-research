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
    assert json.dumps(p5.strip_timing(a), sort_keys=True) == json.dumps(p5.strip_timing(b), sort_keys=True)


def _write_shard(d: Path, wins, null_acc=False):
    rows, ids = [], []
    for sid, w in enumerate(wins):
        for t in range(w.T):
            rows.append((sid, t, t, 1, 1, p5.ACC_NULL if null_acc else int(w.acc[t])))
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
    assert p5.strip_timing(doc["domains"]["prose"]) == p5.strip_timing(doc["domains"]["code"])
    assert doc["go_nogo_verdict"] in ("GO", "NO_GO") and "measured" in doc["domains"]["prose"]["scenarios"]
    out2 = tmp_path / "o2.json"
    p5.main(["--manifest", str(mf), "--out", str(out2), "--search-root", str(tmp_path / "tr")])
    assert p5.strip_timing(json.loads(out2.read_text())) == p5.strip_timing(doc)
    blocked = tmp_path / "b.json"
    p5.main(["--manifest", str(mf), "--out", str(blocked), "--search-root", str(tmp_path / "none")])
    bd = json.loads(blocked.read_text())
    assert bd["status"] == "BLOCKED_TRACE_BINARIES_NOT_RETAINED" and "oracle_renewal_rate" not in bd["domains"]["prose"]


# ---------------------------------------------------------------------------------------- upgrade (held-out et al.)
def test_null_labels_are_not_treated_as_accepted(tmp_path):
    m = _write_shard(tmp_path / "s", _windows(seed=2, n=2, T=12), null_acc=True)
    wins = p5.load_windows(tmp_path / "s", m)
    assert all(w.acc_null and not w.acc.any() for w in wins)


def test_nospec_has_no_sunk_cost_and_static_d0_equals_nospec():
    wins = _windows(seed=4, n=2, T=20)
    cm, kn = p5.CostModel(), L * K
    ns = p5.replay_fixed(wins, 0, cm, kn)
    exp_cost = sum(1.0 + p5.union_size(w, t, 0) / kn for w in wins for t in range(w.T))
    assert ns["cost"] == pytest.approx(exp_cost) and ns["tokens"] == sum(w.T for w in wins)
    assert ns["depth_histogram"]["0"] == ns["cycles"]


def test_static_specfit_selected_on_train_only():
    lo = [w.relabel(np.zeros(w.T, bool)) for w in _windows(seed=5, n=1, T=30)]
    hi = [w.relabel(np.ones(w.T, bool)) for w in _windows(seed=6, n=1, T=30)]
    d_lo, _ = p5.select_static_depth(lo, p5.CostModel(), L * K)
    d_hi, rates = p5.select_static_depth(hi, p5.CostModel(), L * K)
    assert d_lo == 0 and d_hi == p5.D_MAX and set(rates) == set(range(p5.D_MAX + 1))
    sc = p5.evaluate_scenario([lo, hi], p5.CostModel(), K, 4)
    assert [f["static_d_star"] for f in sc["folds"]] == [p5.D_MAX, 0]   # fold i trains on the OTHER window


def test_make_splits_lowo_and_single_window_fallback():
    g = [[w] for w in _windows(n=3, T=10)]
    kind, sp = p5.make_splits(g)
    assert kind == "leave_one_window_out" and len(sp) == 3
    assert all(len(tr) == 2 and len(te) == 1 and all(te[0] is not x for x in tr) for tr, te in sp)
    kind, sp = p5.make_splits(g[:1])
    assert kind == "first_half_train_second_half_test" and sp[0][0][0].T == 5 and sp[0][1][0].T == 5


REQ = ("renewal_rate", "p95_step_cost", "depth_choice_regret_per_cycle", "controller_overhead_us_per_step",
       "extra_syncs_per_step", "topk_recall", "topk_f1", "renewal_regret")


def test_scenario_report_full_and_held_out_fields():
    sc = p5.evaluate_scenario([[w] for w in _windows(seed=8, n=3, T=24)], p5.CostModel(), K, 4)
    for n in p5.CONTROLLERS:
        c = sc["controllers"][n]
        for part in (c, c["held_out"]):
            assert all(k in part for k in REQ) and "accuracy" not in json.dumps(sorted(part))
            assert part["depth_choice_regret_per_cycle"] >= -1e-9 and part["renewal_regret"] >= -1e-9
            assert part["extra_syncs_total"] == 0 and part["zero_extra_syncs_verified"]
            assert part["controller_overhead_us_per_step"] > 0 and part["p95_step_cost"] >= part["mean_step_cost"] - 1e-9
    for b in ("no_spec", "static_specfit"):
        assert "renewal_rate" in sc["baselines"][b]["held_out"] and "p95_step_cost" in sc["baselines"][b]["held_out"]
    assert sc["held_out_split"] == "leave_one_window_out"
    assert isinstance(sc["adaspec_np_multislot_check"]["np_gt1_changes_policy"], bool)
    assert set(sc["adaspec_np_multislot_check"]["results"]) == {str(v) for v in p5.NP_SWEEP}


def test_depth_choice_regret_telescopes_to_oracle_gap():
    wins = _windows(seed=9, n=2, T=20)
    cm, kn = p5.CostModel(), L * K
    sol = p5.oracle_solve(wins, cm, kn)
    v0 = sum(sol.values[id(w)][0] for w in wins)
    for d in range(1, p5.D_MAX + 1):   # d >= 1: same cost model as the oracle edges
        r = p5.replay_fixed(wins, d, cm, kn, sol)
        assert r["depth_choice_regret_per_cycle"] >= -1e-9
        assert r["depth_choice_regret_total"] == pytest.approx(v0 - (r["tokens"] - sol.rate * r["cost"]), abs=1e-9)
    assert v0 == pytest.approx(0.0, abs=1e-7)   # Dinkelbach fixed point: max sum(tok - lam*cost) == 0


def test_sync_audit_counts_out_of_batch_reads():
    w = _windows(n=1, T=10)[0]
    v = p5.VerifiedView(w, 2, 1)
    v.sets[2], v.sets[3]
    assert v.extra_reads == 0
    v.sets[5]
    _ = v.acc
    assert v.extra_reads == 2


def test_synth_groups_deterministic_and_rate():
    wins = _windows(n=2, T=400)
    a = p5.synth_groups(wins, 0.7, 3)
    b = p5.synth_groups(wins, 0.7, 3)
    assert len(a) == 2 and len(a[0]) == 3 and a[0][0].sets is wins[0].sets
    assert all((x.acc == y.acc).all() for ga, gb in zip(a, b) for x, y in zip(ga, gb))
    assert np.mean([w.acc.mean() for g in a for w in g]) == pytest.approx(0.7, abs=0.05)


def test_find_big_numbers():
    assert p5.find_big_numbers({"a": 10 ** 11, "b": ["1" * 12], "c": 99, "d": "abc", "e": True}) == \
        ["$.a", "$.b[0]"]
    assert p5.find_big_numbers({"x": "12345678901", "y": "1234567890123456789012", "z": 1.5e12}) == []


def test_go_nogo_rule():
    assert p5.go_nogo({"prose": {"status": "OK", "domain_go": True}})[0] == "GO"
    assert p5.go_nogo({"prose": {"status": "OK", "domain_go": False}})[0] == "NO_GO"
    assert p5.go_nogo({"prose": {"status": "BLOCKED_SHA256_MISMATCH"}})[0] == "NO_GO"


def test_main_routing_only_traces(tmp_path):
    wins = _windows(seed=11, n=2, T=16)
    m = _write_shard(tmp_path / "tr" / "s0", wins, null_acc=True)
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps({"model": "fixture", "prose_manifest": m, "code_manifest": m}))
    out = tmp_path / "o.json"
    p5.main(["--manifest", str(mf), "--out", str(out), "--search-root", str(tmp_path / "tr"), "--label-seeds", "2"])
    doc = json.loads(out.read_text())
    assert doc["status"] == "OK_ROUTING_ONLY_SYNTHETIC_ACCEPTANCE" and doc["go_nogo_verdict"] in ("GO", "NO_GO")
    assert "spec_accepted=255" in doc["routing_only_caveat"] and p5.find_big_numbers(doc) == []
    dom = doc["domains"]["prose"]
    tab = dom["acceptance_sensitivity_table"]
    assert [r["alpha"] for r in tab["rows"]] == list(p5.ALPHAS) and "no dspark acceptance labels" in tab["caveat"].lower()
    assert dom["reference_scenario"] == "alpha_0.70" and "measured" not in dom["scenarios"]
    assert set(dom["controllers"]) == set(p5.CONTROLLERS) and all("held_out" in c for c in dom["controllers"].values())
    assert dom["go_gate_scenarios"] == ["alpha_0.70", "alpha_0.85"]
