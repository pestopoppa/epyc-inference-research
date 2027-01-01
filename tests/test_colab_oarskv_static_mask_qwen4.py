"""Numerical, checkpoint, and export coverage for the OARS-KV calibration runner."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.colab_prep import colab_oarskv_static_mask_qwen4 as oars


@pytest.fixture(autouse=True, scope="module")
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("pre_rope", [False, True])
def test_ers_matches_projected_gated_softmax_jacobian(pre_rope):
    rng = torch.Generator().manual_seed(7)
    query = torch.randn(4, 3, 6, generator=rng)
    keys = torch.randn(2, 5, 6, generator=rng)
    delta = torch.randn(keys.shape, generator=rng) / 5
    values = torch.randn(keys.shape, generator=rng)
    projection = torch.randn(7, 24, generator=rng)
    gate = torch.rand(query.shape, generator=rng)
    allowed = torch.tensor([[True, False, True, False, False],
                            [True, True, True, True, False], [True] * 5])
    angles = torch.randn(5, 2, generator=rng).repeat(1, 2)
    rope = (angles.cos(), angles.sin()) if pre_rope else None

    def forward(k):
        if rope is not None:
            k = oars.rotate(k, *rope)
        k = k.repeat_interleave(2, 0)
        logits = (query @ k.transpose(-2, -1)) / 6 ** 0.5
        weighted = logits.masked_fill(~allowed, -torch.inf).softmax(-1) @ values.repeat_interleave(2, 0)
        return torch.nn.functional.linear((weighted * gate).transpose(0, 1).flatten(1), projection)

    measured = oars.ers_scores(query, oars.rotate(keys, *rope) if rope else keys, delta,
                               values, projection, gate=gate, allowed=allowed, rope=rope, chunk=3)
    expected = torch.empty_like(measured)
    for head in range(2):
        for channel in range(6):
            direction = torch.zeros_like(keys)
            direction[head, :, channel] = delta[head, :, channel]
            _, derivative = torch.autograd.functional.jvp(forward, keys, direction)
            expected[head, channel] = derivative.square().sum()
    assert torch.allclose(measured, expected, rtol=2e-5, atol=1e-7)
    assert not oars.ers_scores(query, keys, delta, values, projection * 0, allowed=allowed).any()


def test_query_weighted_allocation_exact_budget_and_layer_local_ranking():
    shape = (2, 8)
    scores = np.stack([np.arange(16).reshape(shape)] * 2)
    stats = {1: (scores * 1000, np.array([1.0, 9.0])),
             4: (scores, np.array([9.0, 1.0]))}
    arms = {(v["domain"], v["method"], v["target_bits"]): v for v in oars.make_variants(stats)}
    for domain, winner in (("pre_rope", 4), ("post_rope", 1)):
        pure = arms[domain, "pure_2bit", 2.0]
        uniform = arms[domain, "uniform", 2.50]
        cross = arms[domain, "cross_layer", 2.50]
        assert list(pure["counts"].values()) == [0, 0]
        assert list(uniform["counts"].values()) == [4, 4]
        assert cross["counts"][winner] == 7
        assert cross["actual_bits"] == uniform["actual_bits"] == 2.5
        assert np.flatnonzero(cross["masks"][winner]).tolist() == list(range(9, 16))
    assert oars.allocate_channels([2, 12, 12], [100.0, 0.0, 0.0], 3.0).tolist() == [2, 6, 5]
    assert oars.allocate_channels([1, 2, 3], [0.0, 0.0, 0.0], 4.0).tolist() == [1, 2, 3]


def test_cache_quantization_domains_precision_and_residual():
    rng = torch.Generator().manual_seed(2)
    raw = torch.randn(1, 2, 193, 6, generator=rng).bfloat16()
    value = torch.randn(raw.shape, generator=rng).bfloat16()
    angles = torch.arange(193)[:, None] * torch.tensor([0.6, 0.13, 0.6, 0.13])
    cos, sin = angles.cos().bfloat16()[None], angles.sin().bfloat16()[None]
    post = oars.rotate(raw, cos[:, None], sin[:, None])
    unprotected = torch.zeros(2, 6, dtype=torch.bool)
    all_protected = ~unprotected

    for domain in oars.DOMAINS:
        low, low_v = oars.quantized_cache(post, value, raw, (cos, sin), domain, unprotected)
        high, high_v = oars.quantized_cache(post, value, raw, (cos, sin), domain, all_protected)
        assert low.dtype == high.dtype == low_v.dtype == torch.bfloat16
        assert torch.equal(low[..., 64:, :], post[..., 64:, :])
        assert torch.equal(low_v[..., 64:, :], value[..., 64:, :])
        assert torch.equal(low_v, high_v)
        assert not torch.equal(low_v[..., :64, :], value[..., :64, :])
        assert oars.output_metrics(post, high)[0] < oars.output_metrics(post, low)[0]

    pre, _ = oars.quantized_cache(post, value, raw, (cos, sin), "pre_rope", unprotected)
    post_quant, _ = oars.quantized_cache(post, value, raw, (cos, sin), "post_rope", unprotected)
    assert not torch.equal(pre, post_quant)
    expected, _ = oars.key_quant(raw[0, :, :64])
    for domain in oars.DOMAINS:
        identity, _ = oars.quantized_cache(
            raw, value, raw, (torch.ones_like(cos), torch.zeros_like(sin)), domain, unprotected
        )
        assert torch.equal(identity[..., :64, :], expected[None].bfloat16())
    assert oars.output_metrics(raw, raw) == pytest.approx((0, 1))


def test_logit_kld_direction_invariance_and_nonnegativity():
    ref = torch.tensor([[3.0, 0.5, -2.0], [1.0, -0.5, 0.0]])
    altered = torch.tensor([[0.5, 3.0, -2.0], [0.0, 1.0, -1.0]])
    expected = torch.nn.functional.kl_div(altered.log_softmax(-1), ref.softmax(-1),
                                         reduction="batchmean")
    assert oars.logit_kld(ref, altered) == pytest.approx(expected.item())
    assert oars.logit_kld(ref, altered) > 0
    assert oars.logit_kld(ref, ref) == 0
    assert oars.logit_kld(ref, ref + 5.0) < 1e-7
    assert oars.logit_kld(ref, altered) != pytest.approx(oars.logit_kld(altered, ref))


def test_hybrid_layer_detection_and_revision_fallback():
    kv = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1)
    types = ["linear_attention", "indexed_attention", "linear_attention", "full_attention",
             "qwen_sparse_attention"]
    layers = [SimpleNamespace(layer_type=kind, linear_attn=object()) if kind == "linear_attention"
              else SimpleNamespace(layer_type=kind, self_attn=kv) for kind in types]
    config = SimpleNamespace(layer_types=types)
    assert oars.detect_layers(layers, config) == ({1: kv, 3: kv, 4: kv}, types)
    layers[0].self_attn = kv
    with pytest.raises(ValueError, match="unsupported decoder layer 0"):
        oars.detect_layers(layers, config)

    calls = []

    def info(model):
        calls.append(model)
        return SimpleNamespace(sha="a" * 40)

    api = SimpleNamespace(model_info=info)
    assert oars.resolve_revision(SimpleNamespace(_commit_hash="b" * 40), api) == "b" * 40
    assert calls == []
    assert oars.resolve_revision(config, api) == "a" * 40
    assert calls == [oars.MODEL_ID]
    with pytest.raises(RuntimeError, match="immutable"):
        oars.resolve_revision(SimpleNamespace(_commit_hash="main"), api)


def test_native_kernel_tap_preserves_index_mask_query_and_options():
    seen = []
    q, k, v = (torch.randn(1, 2, 3, 4) for _ in range(3))
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    angles = torch.zeros(1, 3, 4)
    layer = object()

    def rotary(query, key=None, *, k=None, cos, sin, unsqueeze_dim):
        assert key is None
        return query if k is None else (query + 1, k + 1)

    def sdpa(attn, query, key, value, selected, **options):
        assert attn is layer
        assert selected is mask
        assert torch.equal(query, q + 1)
        assert torch.equal(key, (k + 1) + 1)
        assert torch.equal(value, v - 1)
        assert options == {"scaling": 0.5, "indices": "indexer output"}
        seen.append("original")

    registry = SimpleNamespace(get_interface=lambda *_: sdpa)
    module = SimpleNamespace(apply_rotary_pos_emb=rotary, ALL_ATTENTION_FUNCTIONS=registry)

    def change(attn, query, key, value, selected, pair):
        assert pair[0] is q and pair[1] is k and pair[2] is angles
        assert selected is mask
        seen.append("injected")
        return key + 1, value - 1

    with oars.KernelTap(module, change).installed():
        query, key = module.apply_rotary_pos_emb(q, k, angles, angles)
        module.apply_rotary_pos_emb(q, cos=angles, sin=angles)
        invoke = module.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa")
        invoke(layer, query, key, v, mask, scaling=0.5, indices="indexer output")
    assert seen == ["injected", "original"]
    assert module.apply_rotary_pos_emb is rotary and module.ALL_ATTENTION_FUNCTIONS is registry


def test_real_prompt_families_use_distinct_held_out_context():
    for sample in range(4):
        context, question = oars.prompt_parts(sample, 123, False, 160)
        eval_context, eval_question = oars.prompt_parts(sample, 123, True, 160)
        assert context.splitlines()[1:] != eval_context.splitlines()[1:]
        assert question != eval_question


def test_resume_smoke_20_10_rehydrates_and_rechecks(tmp_path):
    class Backend:
        layers = {3: None, 7: None}

        def __init__(self):
            self.calls = []
            self.corrupt = False

        def calibrate(self, sample, missing, save):
            self.calls.append((sample, missing))
            for idx in missing:
                scale = sample + idx + (1 if self.corrupt else 0)
                save(idx, (np.arange(16).reshape(2, 1, 8) * scale, np.array([idx, sample])))

    backend = Backend()
    signature = {"seed": 12}
    checkpoint = oars.Checkpoints(tmp_path, signature)
    oars.calibrate(backend, checkpoint, 0, 10)
    path = checkpoint.file(10, 3)
    abandoned = path.with_name(path.name + ".abandoned.tmp")
    abandoned.write_bytes(b"partial write")
    oars.calibrate(backend, checkpoint, 10, 11)
    checkpoint.file(10, 7).unlink()
    backend.calls.clear()
    oars.calibrate(backend, oars.Checkpoints(tmp_path, signature), 0, 20)
    assert backend.calls[0] == (10, {7})
    assert abandoned.read_bytes() == b"partial write"
    backend.calls.clear()
    result = oars.resume_smoke(backend, checkpoint, tmp_path, signature)
    assert result == {"pass": True, "samples": 20, "split_at": 10,
                      "statistics_match": True, "masks_match": True}
    assert [row[0] for row in backend.calls] == list(range(10, 20))
    backend.corrupt = True
    assert not oars.resume_smoke(backend, checkpoint, tmp_path, signature)["pass"]
    with pytest.raises(ValueError, match="configuration mismatch"):
        oars.Checkpoints(tmp_path, {"seed": 13})


def test_packed_layout_schema_and_real_byte_strides():
    mask = np.array([[True, False, False, True] + [False] * 28, [False] * 32])
    arm = {"id": "test", "domain": "pre_rope", "masks": {2: mask}, "actual_bits": 2.0625}
    spec = oars.packed_layout(arm, ["linear_attention"] * 2 + ["indexed_attention"], 193)
    assert spec["schema"] == "oarskv-packed-layout-v1"
    assert spec["layer_index_map"] == {"2": 0}
    assert spec["rotate_keys_on_read"] and not spec["online_scoring"]
    layer = spec["layers"][0]
    first, second = layer["key_heads"]
    assert first["protected_channel_indices"] == [0, 3]
    assert first["channel_order"][-2:] == [0, 3]
    assert first["key_4bit_offset_bytes"] == 30 * 8
    assert first["key_metadata_offset_bytes"] == 30 * 8 + 2 * 16
    assert second["group_offset_bytes"] == 400
    assert layer["key_group_stride_bytes"] == 784
    assert layer["value_token_stride_bytes"] == 24
    mem = spec["memory"]
    assert (mem["quantized_tokens"], mem["native_tokens"]) == (64, 129)
    assert mem["packed_bytes"] == 784 * 2 + 24 * 64 + 2 * 128 * 129
    assert mem["fp16_bytes"] == 2 * 128 * 193
    assert mem["q4_0_bytes"] == 4 * 18 * 193
    for fmt in ("fp16", "q4_0"):
        assert mem[f"reduction_vs_{fmt}"] == pytest.approx(1 - mem["packed_bytes"] / mem[f"{fmt}_bytes"])


def test_full_dry_run_cli_artifacts_and_gzip(tmp_path):
    script = Path(oars.__file__).resolve()
    out, checkpoint, tar_path = tmp_path / "out", tmp_path / "drive", tmp_path / "oarskv.tar.gz"
    cli = [sys.executable, str(script), "--dry-run", "--out-dir", str(out), "--out-tar",
           str(tar_path), "--checkpoint-dir", str(checkpoint), "--eval-samples", "4", "--resume-smoke"]
    run = subprocess.run(cli, check=True, capture_output=True, text=True, timeout=60)
    assert "HOLD" in run.stdout
    receipt = json.loads((out / "receipt.json").read_text())
    layout = json.loads((out / "oarskv_packed_layout_spec.json").read_text())
    assert receipt["model_id"] == oars.MODEL_ID
    assert receipt["resolved_commit_sha"] is None
    assert receipt["layer_types_breakdown"] == {"linear_attention": 3, "indexed_attention": 1,
                                                "full_attention": 1}
    assert receipt["resume_smoke"]["pass"] and receipt["resume_smoke"]["split_at"] == 10
    assert receipt["metrics"]["cu_used_reported"] == 0
    assert receipt["winner"] == layout["variant_id"]
    assert len(receipt["comparison_table"]) == 10
    assert len(receipt["pre_vs_post_rope"]) == 5
    assert len(receipt["uniform_vs_cross_layer"]) == 4
    for row in receipt["comparison_table"]:
        assert row["attention_output_mse"] >= 0
        assert -1 <= row["attention_output_cosine"] <= 1
        assert row["next_token_logit_kld"] >= 0
        assert set(row["per_layer"]) == {"1", "4"}
    names = set()
    for line in (out / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
        names.add(name)
    assert names == {receipt["mask_artifact"], "receipt.json", "oarskv_packed_layout_spec.json"}
    assert tar_path.read_bytes()[:2] == b"\x1f\x8b"
    with tarfile.open(tar_path, "r:gz") as archive:
        assert set(archive.getnames()) == names | {"SHA256SUMS"}
        for name in archive.getnames():
            assert archive.extractfile(name).read() == (out / name).read_bytes()
    path = out / receipt["mask_artifact"]
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file
        arrays = load_file(str(path))
    else:
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
    for domain in oars.DOMAINS:
        layer_mask = arrays[f"{domain}.cross_layer.2.50.layer_4.mask"]
        assert layer_mask.shape == (2, 8) and layer_mask.dtype == np.bool_
        assert arrays[f"{domain}.cross_layer.2.50.protected_counts"].sum() == 8
        assert np.isfinite(arrays[f"{domain}.layer_4.ers"]).all()
    assert len(list(checkpoint.glob("sample-*-layer-*.npz"))) == 40
    first = (out / receipt["mask_artifact"]).read_bytes()
    subprocess.run(cli, check=True, capture_output=True, text=True, timeout=60)
    assert first == (out / receipt["mask_artifact"]).read_bytes()


def test_real_cli_demands_drive_checkpoint_and_smoke(tmp_path):
    with pytest.raises(SystemExit) as exc:
        oars.main(["--mode", "real", "--out-dir", str(tmp_path)])
    assert exc.value.code == 2


def test_numpy_export_when_safetensors_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "safetensors.numpy", None)
    stats = {0: (np.ones((2, 1, 8)), np.ones(2))}
    variants = oars.make_variants(stats)
    receipt = {}
    oars.export(tmp_path, None, stats, variants, {}, receipt)
    assert receipt["mask_artifact"] == "oarskv_static_masks.npz"
    with np.load(tmp_path / receipt["mask_artifact"], allow_pickle=False) as arrays:
        assert arrays["post_rope.cross_layer.2.50.layer_0.mask"].sum() == 2
    expected = hashlib.sha256((tmp_path / receipt["mask_artifact"]).read_bytes()).hexdigest()
    assert f"{expected}  {receipt['mask_artifact']}" in (tmp_path / "SHA256SUMS").read_text()
