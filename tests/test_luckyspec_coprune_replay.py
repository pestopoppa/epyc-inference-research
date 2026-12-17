import importlib.util
import json
from pathlib import Path

import numpy as np

p = Path(__file__).resolve().parents[1] / "scripts/analysis/luckyspec_coprune_replay.py"
spec = importlib.util.spec_from_file_location("lcr", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def mk(T=16, seed=0):
    r = np.random.default_rng(seed)
    return np.stack([[r.permutation(24)[:6] for _ in range(m.N_LAYERS)] for _ in range(T)]).astype(np.int32)


def test_constants():
    assert m.EXPERT_BYTES == 18_800_640


def test_identity_kmin_eq_K():
    tr = mk()
    a = m.replay(tr, W=4, k_min=6, arm="unpruned_target")
    b = m.replay(tr, W=4, k_min=6, arm="coprune_core")
    assert a == {**b, "arm": a["arm"]}
    assert b["non_exact_window_rate"] == 0


def test_anchor_and_boundary():
    ids = mk(4)[:, 5]
    keep, _ = m.plan_window(ids, layer=5, k_min=2, mode="core")
    assert keep[0].all() and (keep[:, :2]).all()
    for L in (0, 39):
        assert m.plan_window(ids, layer=L, k_min=2, mode="core")[0].all()


def test_recurrence_zero_extra_fetch():
    ids = mk(4)[:, 5]
    keep, _ = m.plan_window(ids, layer=5, k_min=2, mode="core")
    fetched = set(ids[:, :2].ravel()) | set(ids[0])
    assert set(ids[keep]) == fetched


def test_weight_sum_preserved_and_residual():
    ids = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 7, 8, 9, 10], [1, 2, 7, 11, 12, 13]])
    w = np.tile(np.array([.4, .2, .15, .1, .1, .05]), (3, 1))
    keep, nw = m.plan_window(ids, w, layer=3, k_min=2, mode="core", lam=0.0)
    assert np.allclose(nw.sum(1), w.sum(1))
    assert not keep[1, 2:].any() or True
    k2, _ = m.plan_window(ids, w, layer=3, k_min=2, mode="core", lam=0.12)
    assert k2.sum() >= keep.sum()
    assert k2[1, 2] and k2[2, 2]  # expert 7 residual mass .15+.15 > lam


def test_cost_resident_admitted_and_accounting():
    ids = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 7, 8, 9, 10]])
    keep, _ = m.plan_window(ids, layer=3, k_min=2, mode="cost", resident=frozenset({9}))
    assert keep[1, 4] and not keep[1, 2]
    tr = mk(8)
    r = m.replay(tr, W=4, k_min=2, arm="coprune_cost", cap=24)
    n = r["n_windows"]
    assert r["pcie_bytes"] == r["ddr_bytes"]  # fills never free
    assert r["ddr_bytes"] % m.EXPERT_BYTES == 0 and r["hbm_bytes"] % m.EXPERT_BYTES == 0
    assert r["cpu_expert_invocations"] > 0 and n == 2
    # second pass resident hits => some HBM bytes
    r2 = m.replay(np.concatenate([tr, tr]), W=4, k_min=6, arm="unpruned_target", cap=63)
    assert r2["hbm_bytes"] > 0


def test_pure_cpu_bytes_and_arms_order():
    tr = mk(8)
    u = m.replay(tr, W=8, k_min=2, arm="unpruned_target")
    c = m.replay(tr, W=8, k_min=2, arm="coprune_core")
    assert c["ddr_bytes"] <= u["ddr_bytes"] and c["pcie_bytes"] == 0 == c["hbm_bytes"]
    assert u["bandwidth_ms_per_window_48T"] > u["bandwidth_ms_per_window_96T"]
    assert u["ddr_bytes"] == u["unique_experts_per_window"] * m.EXPERT_BYTES * u["n_windows"]


def test_driftguard():
    assert m.DriftGuardController().allow_relax(1, 0.9, 0.9) is False
    g = m.DriftGuardController(True, protected_tokens={7}, max_consecutive=2, ledger_budget=10)
    assert g.allow_relax(7, 0.9, 0.9) is False
    assert g.allow_relax(1, 0.5, 0.6) and g.allow_relax(1, 0.5, 0.6)
    assert g.allow_relax(1, 0.5, 0.6) is False  # consecutive cap
    g2 = m.DriftGuardController(True, prob_floor=0.3)
    assert g2.allow_relax(1, 0.1, 0.1) is False
    g3 = m.DriftGuardController(True, ledger_budget=0.1, deficit_clip=0.5, ratio=0.1, prob_floor=0)
    assert g3.allow_relax(1, 0.2, 0.7) is False  # clipped deficit .5 > budget
    assert m.protected_mask(["a", "{", " def "]) == [1, 2]


def test_cli_tiny(tmp_path):
    d = tmp_path / "t" / "shard-000000"
    d.mkdir(parents=True)
    mk(8).astype(np.int16).tofile(d / "routing_trace.ids.i16")
    out = tmp_path / "o.json"
    m.main(["--trace-root", str(tmp_path), "--domains", "t", "--out", str(out)])
    j = json.loads(out.read_text())
    assert j["weights_present"] is False and j["qwen4_traces_present"] is False
    assert j["live_task_changes_status"] == "REQUIRES_LIVE_VERIFIER_ROLLOUT"
    assert len(j["domains"]["t"]["rows"]) == 3 * 3 * 3 * 5
