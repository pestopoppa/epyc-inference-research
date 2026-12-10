import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "probe", ROOT / "scripts/benchmark/inf50_hidraft_win256_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.mark.parametrize("recent,sink", [(512, False), (256, False), (256, True)])
def test_page_mask_budget_and_selection(recent, sink):
    t0 = 10003  # unaligned on purpose
    scores = np.zeros(t0)
    scores[40 * 64: 41 * 64] = 1.0
    m = probe.page_mask(scores, t0, recent, sink=sink)
    assert m.sum() == 2048
    assert m[40 * 64: 41 * 64].all()
    assert m[-recent:].all()
    if sink:
        assert m[:64].all()


def test_page_mask_short_history_and_random():
    assert probe.page_mask(np.zeros(1000), 1000, 512).all()
    m = probe.page_mask(np.zeros(9000), 9000, 512, rng=np.random.default_rng(0))
    assert m.sum() == 2048


def test_window_and_blocks():
    assert probe.window_mask(5000, 256).sum() == 256
    starts = probe.eval_blocks(32768, 256)
    assert len(starts) == 31
    assert starts[0] == 32768 - 256 + 8 and starts[-1] + 8 == 32768


def test_attention_is_causal_and_metrics_exact():
    rng = np.random.default_rng(1)
    q = rng.standard_normal((3, 8)).astype(np.float32)
    k = rng.standard_normal((20, 8)).astype(np.float32)
    p = probe.attention(q, k, np.array([5, 10, 19]))
    assert p[0, 6:].sum() == 0
    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-6)
    top = np.argsort(-p, 1)[:, :4]
    full = probe.restrict_metrics(p, p > 0, k, p @ k, top)
    np.testing.assert_allclose(full["mass"], 1, rtol=1e-6)
    assert np.all(full["output_rel_l2"] < 1e-5)
    keep = np.zeros_like(p, dtype=bool)
    keep[:, :3] = True
    part = probe.restrict_metrics(p, keep, k, p @ k, top)
    np.testing.assert_allclose(part["mass"], p[:, :3].sum(1), rtol=1e-6)
    np.testing.assert_allclose(part["neg_log_mass"], -np.log(p[:, :3].sum(1)), rtol=1e-5)


def test_gguf_override_is_lossless(tmp_path):
    gguf = pytest.importorskip("gguf")
    src = tmp_path / "a.gguf"
    w = gguf.GGUFWriter(src, "dflash")
    w.add_uint32(probe.SWA_KEY, 2048)
    w.add_array("dflash.attention.sliding_window_pattern", [True, True])
    w.add_tensor("t", np.arange(64, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    before = src.read_bytes()
    res = probe.override_sliding_window(src, tmp_path / "b.gguf", 256)
    assert res["lossless"] and res["old"] == 2048 and res["new"] == 256
    assert res["header_bytes_changed"] == 1
    assert src.read_bytes() == before
    with pytest.raises(ValueError):
        probe.override_sliding_window(src, src)
    with pytest.raises(ValueError):
        probe.override_sliding_window(src, probe.MODELS / "x.gguf")


def test_verdict_gates():
    arms = {"win2048": {"mass": 0.5}, "hidraft_r512": {"mass": 0.6}, "win256": {"mass": 0.3}}
    v = probe.verdicts(arms)
    assert v["hidraft_gpu_resident"]["verdict"] == "GO_LIVE_PROBE"
    assert v["win256"]["verdict"] == "DROP"


def test_receipt_is_compact_and_honest():
    path = ROOT / f"data/dec10-non-inference/{probe.RECEIPT_ID}.json"
    assert path.stat().st_size < 100_000
    r = json.loads(path.read_text())
    assert r["not_measured"]["acceptance_length"] is None
    assert "does not bound HiDraft" in r["freelong_boundary_note"]
    assert r["gpu_used"] is False
    assert all(o["lossless"] for o in r["gguf"]["override_2048_to_256"].values())
    assert r["verdicts"] == probe.verdicts(r["measured"]["arms_mean"])
