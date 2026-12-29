"""Tests for colab_torchspec_v2_df2_replay (staging dir or EIR tests/)."""

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

_here = Path(__file__).resolve()
for cand in (_here.parent, _here.parents[1] / "scripts" / "colab_prep"):
    if (cand / "colab_torchspec_v2_df2_replay.py").exists():
        sys.path.insert(0, str(cand))
        MOD_DIR = cand
        break

import colab_torchspec_v2_df2_replay as m


def test_dry_run_stdlib_only():
    code = (
        "import sys, json; sys.path.insert(0, %r); import colab_torchspec_v2_df2_replay as m;"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules;"
        "assert m.main(['--dry-run'])==0; assert 'torch' not in sys.modules"
    ).replace("%r", repr(str(MOD_DIR))
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    assert out["dry_run"] and out["parity_ok"] and out["parity_detects_boundary_merge"]
    assert out["buggy_ranks"] == [7, 1, 3, 5] and out["fixed_ranks"] == [1, 3, 5, 7]


def test_eligible_adjacent_vs_window():
    lm = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    assert m.eligible_anchor_positions(lm, "adjacent").tolist() == [2, 3]  # isolated tok 6 excluded
    # window: any assistant token in [i+1, i+bs) -> includes boundary position 1 and isolated token's predecessors
    assert m.eligible_anchor_positions(lm, "window", 4).tolist() == [0, 1, 2, 3, 4, 5]
    assert m.eligible_anchor_positions(lm, "window", 2).tolist() == [1, 2, 3, 5]
    assert m.eligible_anchor_positions(np.array([1]), "adjacent").size == 0
    assert m.eligible_anchor_positions(np.array([1]), "window").size == 0
    with pytest.raises(ValueError):
        m.eligible_anchor_positions(lm, "nope")


def test_sample_anchors_wrapped_counterexample():
    el = np.arange(8)
    a, k = m.sample_anchors(el, 4, "random_wrapped_buggy", phase=7)
    assert a.tolist() == [7, 1, 3, 5] and k.all()
    a, k = m.sample_anchors(el, 4, "random_fixed", phase=7)
    assert a.tolist() == [1, 3, 5, 7] and k.all()
    # padded slots + strictly ascending valid slots
    el2 = np.array([3, 5, 9])
    a, k = m.sample_anchors(el2, 6, "random_fixed", seed=1, epoch=2)
    assert k.tolist() == [True] * 3 + [False] * 3 and a[3:].tolist() == [0, 0, 0]
    assert np.all(np.diff(a[k]) > 0)


def test_sample_anchors_dense_strided():
    el = np.arange(100, 164)
    d0, kd = m.sample_anchors(el, 16, "dense", epoch=0)
    d1, _ = m.sample_anchors(el, 16, "dense", epoch=1)
    assert np.all(np.diff(d0) == 1) and not np.array_equal(d0, d1) and kd.all()
    s0, _ = m.sample_anchors(el, 16, "strided", epoch=0)
    s1, _ = m.sample_anchors(el, 16, "strided", epoch=1)
    assert np.all(np.diff(s0) == 4) and np.all(np.diff(s1) == 4) and not np.array_equal(s0, s1)
    assert set(s1) <= set(el)
    assert not m.sample_anchors(np.zeros(0), 4, "dense")[1].any()


def test_trim_anchor_budget():
    a = np.arange(1, 65)
    k = np.zeros(64, bool)
    k[:11] = True
    ta, tk = m.trim_anchor_budget(a, k, 8)
    assert len(ta) == 16 and tk.sum() == 11 and np.array_equal(ta[:11], a[:11])
    ta, tk = m.trim_anchor_budget(a, np.zeros(64, bool), 8)
    assert len(ta) == 8 and not tk.any()
    ta, _ = m.trim_anchor_budget(a, np.ones(64, bool), 8)
    assert len(ta) == 64


def test_template_parity_multiturn_tools_unicode():
    r = m.verify_template_mask_parity(m.parity_probe_conversations(), m.ToyTokenizer(), strict=True)
    assert r["token_mismatches"] == 0 and r["mask_mismatches"] == 0 and r["n_conversations"] == 4
    bad = m.verify_template_mask_parity(m.parity_probe_conversations(), m.ToyTokenizer(merge_boundary=True))
    assert not bad["ok"] and bad["token_mismatches"] > 0
    with pytest.raises(AssertionError):
        m.verify_template_mask_parity(m.parity_probe_conversations(), m.ToyTokenizer(merge_boundary=True), strict=True)
    ids, mask = m.build_ids_and_mask(m.parity_probe_conversations()[3], m.ToyTokenizer())
    assert sum(mask) > 0 and len(ids) == len(mask)


def test_replay_store_roundtrip_and_corruption(tmp_path):
    st = m.ReplayStore(tmp_path)
    arrs = {"hidden": np.random.RandomState(0).randint(-100, 100, (5, 5, 4)).astype(np.int16), "ids": np.arange(5, dtype=np.int32)}
    p = st.write_shard("a", arrs, extra={"n": 5})
    got, extra, meta = st.read_shard("a")
    assert extra == {"n": 5} and meta["zero_resampling"] is True and meta["epoch_schedule"] == m.EPOCH_SCHEDULE_VERSION
    assert all(np.array_equal(got[k], arrs[k]) for k in arrs)
    with pytest.raises(FileExistsError):
        st.write_shard("a", arrs)
    raw = bytearray(p.read_bytes())
    raw[-3] ^= 0xFF
    p.chmod(0o644)
    p.write_bytes(bytes(raw))
    with pytest.raises(m.ReplayCorruptionError):
        st.read_shard("a")
    raw[-3] ^= 0xFF
    raw[20] ^= 0x01  # header corruption
    p.write_bytes(bytes(raw))
    with pytest.raises(m.ReplayCorruptionError):
        st.read_shard("a")


def test_speedups(tmp_path):
    st = m.ReplayStore(tmp_path)
    st.record_capture(10.0, 6.0)
    st.record_epoch(1, 4.0)
    st.record_epoch(2, 2.0)
    s = st.speedups()
    assert s["S"] == 10.0 and s["capture_once_epoch2_speedup"] == 7.0 and s["online_over_replay_epoch2"] == 5.0


def test_compute_mal():
    d = np.array([[1, 2, 3, 4], [1, 9, 3, 4], [7, 2, 3, 4]])
    g = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
    x = g.copy()
    v = np.ones_like(d, bool)
    r = m.compute_mal(d, g, x, v)
    assert r["mal"] == pytest.approx(1 + (4 + 1 + 0) / 3)
    assert r["acc_at"] == pytest.approx([2 / 3, 1 / 3, 1 / 3, 1 / 3])
    v[0, 2:] = False
    assert m.compute_mal(d, g, x, v)["mal"] == pytest.approx(1 + (2 + 1 + 0) / 3)
    # target-agrees-but-data-differs: later tokens not counted
    x2 = x.copy()
    x2[0, 1] = 99
    assert m.compute_mal(d[:1], g[:1], x2[:1], np.ones((1, 4), bool))["mal"] == 3.0


def _synthetic_trainer_factory(torch):
    H, V, B = 16, 40, 4
    rs = np.random.RandomState(0)
    seqs = []
    for _ in range(6):
        L = 30
        lm = np.zeros(L, np.int8)
        lm[6:] = 1
        seqs.append({"input_ids": rs.randint(0, V, L).astype(np.int32), "loss_mask": lm, "hidden": rs.randn(L, 5, H).astype(np.float32), "final": rs.randn(L, H).astype(np.float32)})
    data = m.InMemoryData(seqs)
    embed = torch.from_numpy(rs.randn(V, H).astype(np.float32))
    head = torch.from_numpy(rs.randn(V, H).astype(np.float32))
    cfg = {"lr": 1e-2, "epochs": 4, "batch_size": 2, "seed": 3, "block_size": B, "anchor_cap": 8, "bf16": False}

    def make(init_seed):
        torch.manual_seed(init_seed)
        model = m.make_drafter(torch, H, B, 2, 2, 5, True)
        return m.DrafterTrainer(torch, model, embed, head, data, "strided", cfg, "cpu")

    return make, data, embed, head, cfg


def test_resume_bit_exact_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    make, *_ = _synthetic_trainer_factory(torch)
    r = m.resume_smoke(torch, make, tmp_path, total=20, cut=10, seed=1)
    assert r["max_abs_weight_diff"] <= 1e-5 and r["max_abs_loss_diff"] <= 1e-4
    assert r["loss_trajectory_exact"] and r["sha256_continuous"] == r["sha256_resumed"] and r["pass"]


def test_arms_train_and_eval_cpu():
    torch = pytest.importorskip("torch")
    make, data, embed, head, cfg = _synthetic_trainer_factory(torch)
    m.set_deterministic(torch, 0)
    tr = make(0)
    tr.run(6)
    assert len(tr.losses) == 6 and all(np.isfinite(tr.losses))
    res = m.evaluate_arm(torch, tr.model, embed, head, data, cfg)
    assert 1.0 <= res["mal"] <= cfg["block_size"] + 1 and len(res["acc_at"]) == cfg["block_size"] and np.isfinite(res["ce"])


def test_tar_atomic(tmp_path):
    out = tmp_path / "o.tar.gz"
    m._tar_atomic(out, {m.RESULT_JSON: b"{}"})
    with tarfile.open(out) as tf:
        assert sorted(tf.getnames()) == sorted([m.RESULT_JSON, "SHA256SUMS"])


def test_crc32c_true_castagnoli():
    assert m._crc32c_py(b"123456789") == 0xE3069283  # CRC32C check value
    assert m._pick_checksum()[0] == "crc32c" and m._pick_checksum()[1](b"123456789") == 0xE3069283


def test_dataset_fallback_never_empty():
    def boom(*a, **k):
        raise OSError("offline")

    convs, name = m.load_conversations(boom, 12, 0)
    assert name == "synthetic" and len(convs) == 12
    assert m.synthetic_conversations(5, 1) == m.synthetic_conversations(5, 1)


def test_resume_fail_closed(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    make, *_ = _synthetic_trainer_factory(torch)
    orig = m.DrafterTrainer.load_checkpoint

    def bad(self, path):
        orig(self, path)
        with torch.no_grad():
            next(self.model.parameters()).add_(1e-2)

    monkeypatch.setattr(m.DrafterTrainer, "load_checkpoint", bad)
    with pytest.raises(RuntimeError):
        m.resume_smoke(torch, make, tmp_path, total=20, cut=10, seed=1)
