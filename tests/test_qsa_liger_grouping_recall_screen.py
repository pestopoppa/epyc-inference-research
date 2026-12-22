import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import qsa_liger_grouping_recall_screen as m  # noqa: E402


def _data(T=256, D=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, 4, D)).astype(np.float32), rng.standard_normal((T // 4, D)).astype(np.float32)


def test_full_candidates_recall_one():
    q, k = _data()
    r = m.screen(q, k, 4, C=10**6, top_k=16, B=64, r=4)
    assert r["recall"] == 1.0


def test_causal_never_future():
    q, k = _data()
    sel, _ = m.tiled_select(q, k, 2, C=20, top_k=16, B=64, r=4)
    for t, s in sel.items():
        assert (s <= t // m.RATIO).all()


def test_grouping_and_flops():
    q, _ = _data()
    for g in m.GROUPS:
        gq = m.group_q(q, g)
        assert gq.shape == (q.shape[0], g, q.shape[2])
    assert np.allclose(m.group_q(q, 4), q)
    q, k = _data(T=512)
    a = m.screen(q, k, 1, C=8, top_k=8, B=128, r=2)
    b = m.screen(q, k, 4, C=8, top_k=8, B=128, r=2)
    assert b["flop_coarse"] == 4 * a["flop_coarse"]
    assert a["flop_reduction"] > 1.0 and a["flop_full"] == b["flop_full"]


def test_int8_runs():
    q, k = _data()
    r = m.screen(q, k, 4, C=40, top_k=16, B=64, r=4, int8=True)
    assert 0.0 <= r["recall"] <= 1.0


def test_sampled_tiles_keep_selection_and_coarse_flops():
    q, k = _data(T=256)
    full, full_flops = m.tiled_select(q, k, 2, C=20, top_k=16, B=64, r=4)
    sampled, sampled_flops = m.tiled_select(q, k, 2, C=20, top_k=16, B=64, r=4, positions=[0, 255])
    assert all(np.array_equal(sampled[t], full[t]) for t in sampled)
    assert sampled_flops["coarse"] == full_flops["coarse"]


def test_missing_dump_cli(tmp_path):
    out = tmp_path / "r.json"
    assert m.main(["--dump-dir", str(tmp_path / "nope"), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["verdict"] == "BLOCKED_MISSING_KV_DUMPS"
    assert d["missing_paths"] and "qwen4exp.cpp:1118" in d["unblock"]


def test_allow_missing_1m_cli(tmp_path, monkeypatch):
    dump = tmp_path / "liger"
    dump.mkdir()
    arrays = {f"{prefix}_{layer}": np.zeros((1,)) for layer in m.LAYERS for prefix in ("q", "k")}
    for depth in ("32k", "256k"):
        np.savez(dump / f"{depth}.npz", **arrays)
    (tmp_path / "cap_a_manifest.json").write_text(json.dumps({"bound_1m": "wall-clock bound"}))
    monkeypatch.setattr(m, "screen", lambda q, k, g, C, int8, sample: {
        "int8": int8, "recall": 1.0, "flop_reduction": 3.0})
    out = tmp_path / "out.json"
    m.main(["--dump-dir", str(dump), "--out", str(out)])
    assert json.loads(out.read_text())["verdict"] == "BLOCKED_MISSING_KV_DUMPS"
    m.main(["--dump-dir", str(dump), "--out", str(out), "--allow-missing-1m"])
    rec = json.loads(out.read_text())
    assert rec["verdict"] == "PARTIAL" and rec["measured_verdict"] == "GO"
    assert set(rec["results"]) == {"32k", "256k"} and rec["bound_1m"] == "wall-clock bound"
