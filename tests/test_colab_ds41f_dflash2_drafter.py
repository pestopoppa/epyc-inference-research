import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab_prep/ds41f_dflash2"))
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_colab_ds41f_dflash2_drafter as m


def test_budget_fits_gpu1():
    b = m.param_budget(m.Cfg())
    assert b["trainable_params"] == 1336997120
    assert b["q8_0_gib"] <= 2.1  # ~1.978 GiB without output.weight (borrowed from target via ctx_other)
    assert m.Cfg().rms_eps == 1e-6
    assert m.Cfg().rope_base == 1e6


def test_taps_proportional_and_in_range():
    ref = [6, 20, 34, 48, 62]
    assert m.DS41F_TAP_LAYERS == [int(r * 40 / 64 + 0.5) for r in ref]
    assert all(1 <= t <= 40 for t in m.DS41F_TAP_LAYERS)


def test_q8_roundtrip():
    v = [(i - 16) / 7 for i in range(64)]
    back = m.q8_0_dequant_py(m.q8_0_quant_py(v))
    assert max(abs(a - b) for a, b in zip(v, back)) < 0.05


def test_dry_run_pass(tmp_path):
    out = tmp_path / "o"
    assert m.main(["--dry-run", "--out-dir", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["verify"] == "PASS"
    assert m.validate_dump(out / "synthetic_dump", m.tiny_cfg()) == []


def test_dry_run_f16(tmp_path):
    assert m.main(["--dry-run", "--gguf-type", "f16", "--out-dir", str(tmp_path)]) == 0


def test_verifier_catches_defects(tmp_path):
    m.main(["--dry-run", "--out-dir", str(tmp_path)])
    g = next(tmp_path.glob("*.gguf"))
    assert m.verify_ds41f_dflash_gguf(g, m.tiny_cfg()) == []
    bad = m.tiny_cfg()
    bad.tap_layers = [1, 2, 3, 4, 5]
    assert any("target_layers" in e for e in m.verify_ds41f_dflash_gguf(g, bad))
    bad = m.tiny_cfg()
    bad.n_ff = 256
    assert m.verify_ds41f_dflash_gguf(g, bad)
    trunc = tmp_path / "t.gguf"
    trunc.write_bytes(g.read_bytes()[:-100])
    assert any("truncated" in e for e in m.verify_ds41f_dflash_gguf(trunc, m.tiny_cfg()))


def test_frozen_embd_passthrough_byte_exact_and_no_output_weight(tmp_path):
    m.main(["--dry-run", "--out-dir", str(tmp_path)])
    c = m.tiny_cfg()
    g = next(tmp_path.glob("*.gguf"))
    meta, ts, start, _ = m.read_gguf_header(g)
    assert "output.weight" not in ts, "dense LLM_ARCH_DFLASH borrows output.weight from target"
    assert abs(meta["dflash.attention.layer_norm_rms_epsilon"] - c.rms_eps) < 1e-11
    assert abs(meta["dflash.rope.freq_base"] - c.rope_base) < 1.0
    raw = m.st_read(tmp_path / "synthetic_dump/frozen_head_and_embd.safetensors")["token_embd.weight"][2]
    ne, ty, off = ts["token_embd.weight"]
    assert ty == m.T_Q8_0 and ne == [c.n_embd, c.n_vocab]
    assert g.read_bytes()[start + off:start + off + len(raw)] == raw


def test_strict_context_mask_no_anchor_leak():
    # Positions strictly < anchor are visible; anchor itself and beyond must be masked out.
    assert m.context_visible_positions(6, 3) == [True, True, True, False, False, False]
    assert m.context_visible_positions(4, 1) == [True, False, False, False]
    src = Path(m.__file__).read_text()
    assert "m_ctx = cpos[None, :] < anchors[bid][:, None]" in src
    assert "m_ctx = cpos[None, :] <=" not in src


def test_valid_anchor_positions_filters_zero_mask_prompt():
    # T=16, B=4 -> valid anchor range [1, 12); assistant tokens only at indices 10..14 (mask=1).
    # Window [t, t+3) overlaps >=10 iff t+2 >= 10 -> t >= 8, so active anchors are [8, 9, 10, 11].
    msk = [0] * 10 + [1] * 5 + [0]
    assert m.valid_anchor_positions(msk, 4) == [8, 9, 10, 11]
    # All-zero mask falls back cleanly to range(1, T - B) so training never crashes.
    assert m.valid_anchor_positions([0] * 10, 4) == [1, 2, 3, 4, 5]


def test_sha_mismatch_detected(tmp_path):
    c = m.tiny_cfg()
    m.make_synthetic_dump(tmp_path, c)
    with open(tmp_path / "shard_00000.safetensors", "r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x7f")
    assert any("sha256" in e for e in m.validate_dump(tmp_path, c))


def test_remote_pack_atomic(tmp_path, monkeypatch):
    import remote_ds41f_dflash2 as r
    out = tmp_path / "ds41f_dflash2_out"
    out.mkdir()
    (out / "a.txt").write_text("x")
    (out / "b.tmp").write_text("partial")
    tb = tmp_path / "o.tar.gz"
    r.pack(out, tb)
    assert not Path(str(tb) + ".tmp").exists()
    with tarfile.open(tb) as t:
        assert [n for n in t.getnames()] == ["ds41f_dflash2_out/a.txt"]


def test_remote_main_dry_run(tmp_path, monkeypatch):
    import remote_ds41f_dflash2 as r
    monkeypatch.setattr(r, "OUT_DIR", tmp_path / "ds41f_dflash2_out")
    monkeypatch.setattr(r, "TARBALL", tmp_path / "t.tar.gz")
    assert r.main(["--dry-run"]) == 0
    assert (tmp_path / "t.tar.gz").exists()
