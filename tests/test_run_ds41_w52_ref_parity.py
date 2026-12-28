import os

import numpy as np
import pytest
import torch

import run_ds41_w52_ref_parity as parity


def test_sparse_attention_masks_padding_and_includes_sink():
    q = torch.zeros(1, 2, 1, 2)
    kv = torch.tensor([[[2.0, 4.0], [8.0, 10.0]]])
    indices = torch.tensor([[[0, -1], [-1, -1]]])
    out = parity.sparse_attn(q, kv, torch.zeros(1), indices, 1.0)
    torch.testing.assert_close(out, torch.tensor([[[[1.0, 2.0]], [[0.0, 0.0]]]]))


def test_sinkhorn_pre_post_and_combination_normalization():
    mixes = torch.arange(24, dtype=torch.float32).reshape(1, 1, 24) / 8
    scale = torch.tensor([0.3, 0.7, 0.2])
    base = torch.arange(24, dtype=torch.float32).flip(0) / 10
    pre, post, comb = parity.hc_split_sinkhorn(mixes, scale, base)
    torch.testing.assert_close(pre, (mixes[..., :4] * scale[0] + base[:4]).sigmoid() + 1e-6)
    torch.testing.assert_close(post, 2 * (mixes[..., 4:8] * scale[1] + base[4:8]).sigmoid())
    for axis in (-1, -2):
        torch.testing.assert_close(comb.sum(axis), torch.ones_like(pre), atol=3e-6, rtol=0)


def test_fp4_quantization_uses_ties_to_even():
    x = torch.tensor([0.25, 0.75, 1.25, -1.75, 2.5, 3.5, 5.0, -6.0] + [0.0] * 24)
    assert parity.fp4_act_quant(x, 32, True) is x
    torch.testing.assert_close(x[:8], torch.tensor([0, 1, 1, -2, 2, 4, 4, -6.0]))


def test_metrics_preserve_raw_logit_offset_and_measure_top5_overlap():
    ref = np.arange(6.0)
    result = parity.compare(ref, ref + 3)
    assert result["max_abs_err"] == 3
    assert result["kl_ref_to_port_nats"] == pytest.approx(0, abs=1e-14)
    assert result["top1_match_pct"] == result["top5_overlap_pct"] == 100
    swapped = parity.compare(ref, ref[::-1])
    assert swapped["top1_match_pct"] == 0
    assert swapped["top5_overlap_pct"] == 80
    assert swapped["kl_ref_to_port_nats"] > 0


def test_release_provenance_records_quantized_native_formats():
    provenance = parity.release_provenance()
    assert provenance["intake_audit"] == "intake-1508#04"
    assert provenance["release_formats"] == {"dtype": "fp8", "expert_dtype": "fp4", "scale_fmt": "ue8m0"}
    assert provenance["full_scale_bf16_reference_kind"] == "dequantized_from_quant"


def test_fixture_gguf_and_pinned_cpu_logits(tmp_path):
    assert os.environ["HIP_VISIBLE_DEVICES"] == "-1"
    assert os.sched_getaffinity(0) == {38, 39}
    torch.set_num_threads(2)
    official = parity.load_reference()
    args, model = parity.fixture(official)
    assert isinstance(model, official.Transformer)
    exporter = parity.tensor_map(model)
    assert args.compress_ratios == (0, 2, 2, 1)
    assert model.layers[2].attn.compressor is model.layers[2].attn.indexer is None
    assert "blk.2.attn_compressor_kv.weight" not in exporter
    assert "blk.2.indexer.attn_q_b.weight" not in exporter
    assert "per_layer_token_embd.weight" in exporter

    ref = parity.reference_logits(official, model, activation_quant=False)
    np.testing.assert_array_equal(ref, parity.reference_logits(official, model, activation_quant=False))
    quantized = parity.reference_logits(official, model, activation_quant=True)
    assert np.max(np.abs(ref - quantized)) > 1e-2

    hook_called = []
    expert = model.layers[0].ffn.shared_experts
    with expert.w3.register_forward_hook(
        lambda _module, _inputs, up: hook_called.append(bool((up.abs() > args.swiglu_limit).any())),
    ):
        parity.reference_logits(official, model, activation_quant=False)
    assert any(hook_called)

    probe = parity.build_probe(tmp_path)
    for storage, atol in (("f32", 1e-5), ("f16", 2e-3)):
        path = tmp_path / f"synthetic-{storage}.gguf"
        parity.export_gguf(path, args, model, use_f16=storage == "f16")
        actual = parity.probe_logits(probe, path)
        np.testing.assert_allclose(actual, ref, atol=atol, rtol=0)
        assert [parity.top5(row) for row in actual] == [parity.top5(row) for row in ref]
