import json
import math

import numpy as np
import pytest
import run_kvc_gdn_mi210_replay as m


def write_dump(d, n, fp16, rng, n_layers_ids=None):
    d.mkdir(parents=True, exist_ok=True)
    feats = rng.normal(size=(m.N_GDN, n, m.N_HEADS, 3)).astype(np.float32)
    stored = feats.astype(np.float16 if fp16 else np.float32)
    stored.tofile(d / "gdn_feats.bin")
    (d / "gdn_meta.json").write_text(json.dumps({"n_gdn_layers": m.N_GDN, "gdn_layer_ids": list(range(m.N_GDN)), "n_tok": n,
                                                 "n_heads": m.N_HEADS, "dtype": "float16" if fp16 else "float32"}))
    ea = rng.normal(size=(m.N_FULL, n)).astype(np.float32)
    kn = rng.random((m.N_FULL, n, m.N_KV)).astype(np.float32)
    ea.tofile(d / "ea_per_layer.bin")
    kn.tofile(d / "knorm_per_layer.bin")
    (d / "meta.json").write_text(json.dumps({"n_attn_layers": m.N_FULL, "attn_layer_ids": list(range(m.N_FULL)), "n_tok": n,
                                             "n_kv_head": m.N_KV}))
    return stored, ea, kn


@pytest.mark.parametrize("fp16", [False, True])
def test_loader_dtypes(tmp_path, fp16):
    stored, ea, kn = write_dump(tmp_path, 16, fp16, np.random.default_rng(0))
    feats, ea2, kn2, gm, _ = m.load_dump(tmp_path)
    assert feats.dtype == np.float32 and gm["dtype"] == ("float16" if fp16 else "float32")
    expected = stored.astype(np.float32)[:, :, m.GGUF_TO_HF_HEAD_PERM, :]
    assert np.array_equal(feats, expected) and np.array_equal(ea, ea2) and np.array_equal(kn, kn2)


def test_loader_bad_dtype(tmp_path):
    write_dump(tmp_path, 8, False, np.random.default_rng(0))
    p = tmp_path / "gdn_meta.json"
    meta = json.loads(p.read_text())
    meta["dtype"] = "bfloat16"
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        m.load_dump(tmp_path)


def test_overlap_and_futility():
    a = np.arange(100.0)
    assert m.overlap(a, a, 0.2) == 1.0 and m.overlap(a, a[::-1].copy(), 0.1) == 0.0
    assert m.spearman(a, a) == pytest.approx(1.0) and m.spearman(a, -a) == pytest.approx(-1.0)
    assert m.futility_verdict(0.81).startswith("FUTILITY") and m.futility_verdict(0.8).startswith("PROCEED")
    rng = np.random.default_rng(1)
    ea = rng.normal(size=(2, 200))
    same = m.analyse(np.repeat(ea[:, :, None], 4, axis=2), ea, rng.random((2, 200, 4)), 4, 8)
    assert same["futility_rule"]["verdict"].startswith("FUTILITY")
    diff = m.analyse(rng.random((2, 200, 4)), ea, rng.random((2, 200, 4)), 4, 8)
    assert diff["futility_rule"]["verdict"].startswith("PROCEED")


def test_gate_vs_flat_pooling():
    gs = np.zeros((m.N_FULL, 5, m.N_KV))
    gs[0] = 1.0  # only layer 0 scores
    flat = m.pool_scores(gs, np.ones((m.N_FULL, m.N_KV)), "flat")
    assert flat == pytest.approx(np.full(5, 1 / 16))
    gate = np.full((m.N_FULL, m.N_KV), 1e-12)
    gate[0] = 1.0
    assert m.pool_scores(gs, gate, "gate") == pytest.approx(np.ones(5), abs=1e-9)


def test_topk_kl():
    ref = {1: -0.5, 2: -1.5, 3: -2.0}
    assert m.topk_kl(ref, dict(ref)) == pytest.approx(0.0, abs=1e-12)
    assert m.topk_kl(ref, {1: -2.0, 2: -1.5, 3: -0.5}) > 0
    assert math.isnan(m.topk_kl({1: 0.0}, {2: 0.0}))


def test_payload_validation():
    n = 64
    kp = m.make_keep_positions(np.random.default_rng(0).random(n), 0.5)
    assert len(kp) == 32 and kp == sorted(set(kp)) and set(range(m.N_SINK)) <= set(kp)
    m.validate_payload(m.compact_payload(kp, n, 0.5), n)
    for bad in (kp[::-1], [*kp, n], [p for p in kp if p != 0]):
        with pytest.raises(ValueError):
            m.validate_payload(m.compact_payload(bad, n, 0.5), n)
    with pytest.raises(ValueError):
        m.validate_payload({**m.compact_payload(kp, n, 0.5), "bogus": 1}, n)


def test_summarise_within_three():
    def row(arm, keep, ok, kl=0.1):
        return {"arm": arm, "keep": keep, "strict": ok, "lenient": ok, "kl_mean": kl}
    rows = [row("full", 1.0, True) for _ in range(10)]
    rows += [row("knorm", 0.5, i < 6) for i in range(10)] + [row("random", 0.5, i < 8) for i in range(10)]
    s = m.summarise(rows)
    assert not s["knorm@0.5"]["within_three_of_full"] and s["random@0.5"]["within_three_of_full"]


def test_stage_a_end_to_end(tmp_path):
    meta, params, *_ = m.load_artifacts()
    rng = np.random.default_rng(3)
    for name in m.STAGE_A_DUMPS:
        write_dump(tmp_path / name, 96, True, rng)
        mj = tmp_path / name / "gdn_meta.json"
        g = json.loads(mj.read_text())
        g["gdn_layer_ids"] = meta["linear_layers"]
        mj.write_text(json.dumps(g))
        ej = tmp_path / name / "meta.json"
        e = json.loads(ej.read_text())
        e["attn_layer_ids"] = meta["full_layers"]
        ej.write_text(json.dumps(e))
    res = m.stage_a(tmp_path, meta, params)
    assert set(res["prefixes"]) == set(m.STAGE_A_DUMPS) and res["futility_rule"]["verdict"]


def test_stage_b_fake_server():
    meta, params, gate, _items, _ = m.load_artifacts()
    rng = np.random.default_rng(4)
    n = 80
    feats, ea, kn = m.synth_dump(rng, n)
    item = {"id": "niah-07", "kind": "niah", "expected": "ab", "prefix": "p" * n, "suffix": "q", "n": n}
    rows = m.run_item(m.FakeServer("ab"), item, (feats, ea, kn, None, None), meta, params, gate)
    full = rows[0]
    assert full["arm"] == "full" and full["kl_mean"] == 0.0
    assert all(r["kl_mean"] > 0 for r in rows[1:])
    assert {r["arm"] for r in rows[1:]} == set(m.ARMS)


def test_dry_run(capsys):
    assert m.main(["--dry-run"]) == 0
    assert "DRY-RUN PASS" in capsys.readouterr().out
