import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import aquakv_hybrid_predict_probe as p  # noqa: E402


def _chain(n=600, d=16, noise=0.01, seed=0, indep=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    out = {}
    for i in range(4):
        out[i * 4] = {"k": x.copy(), "v": rng.normal(size=(n, d))}
        x = rng.normal(size=(n, d)) if indep else x @ rng.normal(size=(d, d)) / np.sqrt(d) + noise * rng.normal(size=(n, d))
    return out


def test_split_disjoint_ordered():
    tr, va, ho = p.split_indices(100)
    assert tr.stop == va.start and va.stop == ho.start and ho.stop == 100


def test_linear_chain_go():
    r = p.run_probe(_chain())
    assert r["verdict"] == "GO" and r["summary"]["k"]["min"] > 0.95
    assert len(r["pairs"]) == 3


def test_independent_drop_and_no_leak():
    r = p.run_probe(_chain(indep=True, d=64, n=300))
    assert r["verdict"] == "DROP"
    assert r["summary"]["k"]["mean"] < 0.1


def test_deterministic():
    assert p.run_probe(_chain()) == p.run_probe(_chain())


def test_3d_shapes_and_mismatch():
    x = np.random.default_rng(1).normal(size=(50, 2, 4))
    assert np.isfinite(p.probe_pair(x, x)["heldout_r2"])
    with pytest.raises(ValueError):
        p.probe_pair(x, x[:40])


def test_blocked_receipt(tmp_path):
    out = tmp_path / "r.json"
    p.main(["--receipt", str(out), "--searched", "/a"])
    j = json.loads(out.read_text())
    assert j["status"] == "BLOCKED_MISSING_TENSORS" and j["searched_paths"] == ["/a"]


def test_npz_roundtrip(tmp_path):
    f = tmp_path / "d.npz"
    c = _chain()
    np.savez(f, **{f"{t}_{i}": c[i][t] for i in c for t in "kv"})
    out = tmp_path / "r.json"
    p.main(["--npz", str(f), "--receipt", str(out)])
    assert json.loads(out.read_text())["verdict"] == "GO"
