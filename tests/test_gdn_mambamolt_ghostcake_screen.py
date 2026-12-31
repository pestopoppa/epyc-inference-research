import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[1] / "scripts/analysis/gdn_mambamolt_ghostcake_screen.py"
_s = importlib.util.spec_from_file_location("gmg", _p)
g = importlib.util.module_from_spec(_s)
_s.loader.exec_module(g)


def test_sr_unbiased_and_on_grid():
    rng = np.random.default_rng(0)
    x = np.full(20000, 0.30001, np.float32)
    y = g.sr_fp16(x, rng)
    assert abs(y.mean() - 0.30001) < 2e-4
    assert np.array_equal(y, y.astype(np.float16).astype(np.float32))


def test_orthogonality_and_readout_error_bounded():
    for seed in (42, 137, 2026):
        r = g.simulate_head(seed, rank=8)
        assert r["ortho_u"] < 0.1 and r["ortho_v"] < 0.1
        assert r["drift"] < g.DRIFT_THRESHOLD


def test_deterministic():
    assert g.simulate_head(7) == g.simulate_head(7)


def test_rank_warming_rejection():
    assert g.rank_warming_gate(0.011)["decision"] == "REJECT"
    assert g.rank_warming_gate(0.01)["decision"] == "ACCEPT"
    assert g.rank_warming_gate(0.0)["decision"] == "ACCEPT"


def test_transfer_monotonic():
    for link in ("pcie", "dram", "hbm"):
        ts = [g.transfer_time(b, 8, link) for b in (1, 2, 4, 8)]
        assert all(x < y for x, y in zip(ts, ts[1:]))
        rs = [g.transfer_time(1, r, link) for r in (2, 4, 8, 16)]
        assert all(x < y for x, y in zip(rs, rs[1:]))
        ls = [g.transfer_time(1, 8, link, layers=n) for n in (12, 24, 36)]
        assert all(x < y for x, y in zip(ls, ls[1:]))
    assert g.transfer_time(1, 8, "pcie", bidir=True) < g.transfer_time(1, 8, "pcie")
    assert g.transfer_time(1, 8, "hbm") < g.transfer_time(1, 8, "dram") < g.transfer_time(1, 8, "pcie")


def test_cli(tmp_path):
    g.main(["--out", str(tmp_path), "--heads", "5"])
    assert (tmp_path / "receipt.json").exists() and (tmp_path / "feasibility_memo.md").exists()
