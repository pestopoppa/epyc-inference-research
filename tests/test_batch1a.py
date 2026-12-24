import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import run_batch1a_moer_and_reflogits as R

DM = Path("/mnt/raid0/llm/tmp/s4_dm_v2_stage/bundle_root/dataset")


def test_hellinger_math():
    torch = pytest.importorskip("torch")
    g = [torch.randn(5, R.N_EXPERTS) for _ in range(R.N_LAYERS)]
    v = R.hellinger_span_mean(g)
    assert v.shape == (10240,) and v.dtype == np.float32
    ref = np.concatenate([np.sqrt(np.maximum(
        (np.exp(x.numpy() - x.numpy().max(1, keepdims=True)) /
         np.exp(x.numpy() - x.numpy().max(1, keepdims=True)).sum(1, keepdims=True)).mean(0), 1e-12)) for x in g])
    assert np.allclose(v, ref, atol=1e-6)
    for i in range(R.N_LAYERS):  # sum of squares per layer == 1
        assert abs((v[i * 256:(i + 1) * 256] ** 2).sum() - 1) < 1e-4


def test_logits_header():
    toks = list(range(8))
    h = R.logits_header(4, 10, 2, toks)
    assert h[:8] == b"_logits_"
    assert struct.unpack("<iii", h[8:20]) == (4, 10, 2)
    assert struct.unpack("<8i", h[20:]) == tuple(toks)
    assert R.scored_range(512) == (256, 511) and R.nv_for(248320) == 248324 and R.nv_for(5) == 10
    with pytest.raises(R.BatchError):
        R.logits_header(4, 10, 3, toks)


def test_quantize_row_parity():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(11).astype(np.float32) * 5
    row = R.quantize_row(x, 11)
    assert row.shape == (R.nv_for(11),) and row.dtype == np.uint16
    scale, minlp = struct.unpack("<ff", row[:4].tobytes())
    mx = x.max()
    mn = max(x.min(), mx - 16)
    lse = math.log(float(np.exp(x - mx).sum()))
    assert scale == pytest.approx((mx - mn) / 65535, rel=1e-6)
    assert minlp == pytest.approx(mn - mx - lse, rel=1e-5, abs=1e-5)
    q = row[4:4 + 11].astype(float)
    assert q.max() == 65535 and (q[x <= mn] == 0).all()
    dequant = minlp + scale * q  # log-prob reconstruction
    true = x - mx - lse
    assert np.abs(dequant[x > mn] - true[x > mn]).max() < scale
    assert (row[4 + 11:] == 0).all()
    flat = R.quantize_row(np.zeros(6, np.float32), 6)
    assert (flat[4:] == 0).all() and struct.unpack("<f", flat[:2].tobytes())[0] == 0.0


def test_dm_label_parsing(tmp_path):
    p = tmp_path / "d.jsonl"
    rows = [{"edge": "pre_routing", "features": {"request": "a"}, "metadata": {"oracle_role": "frontdoor"}},
            {"edge": "fast_worker_gate", "features": {"request": "a"}, "metadata": {"oracle_role": "frontdoor"}},
            {"edge": "pre_routing", "features": {"request": "a"}, "metadata": {"oracle_role": "frontdoor"}},
            {"edge": "pre_routing", "features": {"request": "b"}, "metadata": {"oracle_role": "architect_general"}}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    out = R.load_dm(p)
    assert [(r["prompt"], r["label"]) for r in out] == [("a", "frontdoor"), ("b", "architect_general")]
    rows[3]["metadata"]["oracle_role"] = "bogus"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(R.BatchError):
        R.load_dm(p)


@pytest.mark.skipif(not DM.exists(), reason="dm bundle absent")
def test_dm_real_files():
    tr, va = R.load_dm(DM / "dm_counterfactual_v2_dropin_train.jsonl"), R.load_dm(DM / "dm_counterfactual_v2_dropin_val.jsonl")
    assert len(tr) > 100 and len(va) > 20 and {r["label"] for r in tr} == set(R.CLASSES)


def _synth(n=300, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    words = [f"w{i}" for i in range(50)]
    prompts = [" ".join(rng.choice(words, 8)) for _ in range(n)]  # text carries no signal
    M = rng.standard_normal((n, 256)).astype(np.float32)
    if signal:
        M[np.arange(n), y] += 6.0
    is_val = np.arange(n) >= int(n * 0.7)
    return prompts, y, is_val, np.ones(n, bool), M


def test_phase3_go_and_controls():
    r = R.eval_dm(*_synth(), n_controls=5)
    assert r["accuracy_lift_pp"] >= 2.0 and r["controls_clean"]
    assert r["shuffled_label_acc_mean"] < r["accuracy"]["stacked"] - 0.02
    assert R.decide(r) == "GO"


def test_phase3_drop_without_signal():
    r = R.eval_dm(*_synth(signal=False), n_controls=5)
    assert R.decide(r) == "DROP"
    assert R.decide({"accuracy_lift_pp": 5.0, "controls_clean": False}) == "DROP"
    assert R.decide({"accuracy_lift_pp": float("nan"), "controls_clean": True}) == "DROP"
    assert R.decide({"accuracy_lift_pp": 1.99, "controls_clean": True}) == "DROP"


def test_abstention_denominator():
    p, y, v, valid, M = _synth()
    valid[:10] = False
    r = R.eval_dm(p, y, v, valid, M, n_controls=2)
    assert r["abstention_denominator"] == {"valid": 290, "total": 300, "invalid": 10}


def test_pregen_and_auroc():
    assert R.auroc(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4])) == 1.0
    assert R.auroc(np.array([0, 1, 0, 1]), np.array([1, 1, 1, 1])) == 0.5
    p, _, _, valid, M = _synth(200)
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    M[:, :8] += 3 * y[:, None]
    r = R.eval_pregen(p, y, rng.random(200), rng.random(200), valid, M, n_controls=3)
    assert r["auroc"]["moer"] > 0.9 and abs(r["shuffled_auroc_mean"] - 0.5) < 0.15


def test_zero_quantized_assert():
    torch = pytest.importorskip("torch")
    m = torch.nn.Linear(2, 2).bfloat16()
    assert R.assert_zero_quantized(m) == 2
    m.weight = torch.nn.Parameter(m.weight.data.to(torch.int8), requires_grad=False)
    with pytest.raises(R.BatchError):
        R.assert_zero_quantized(m)
