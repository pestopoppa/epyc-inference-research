import hashlib
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType
from safetensors.torch import save_file

from scripts.colab_prep import colab_frost_calibrate_qwen4_pilot as pilot


def args_for(tmp_path, *extra):
    return pilot.parse_args([
        "--dry-run", "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--out-dir", str(tmp_path / "out"), *extra,
    ])


@pytest.mark.parametrize("field,value", [
    ("schema", "unexpected"),
    ("script_sha256", "0" * 64),
    ("ready_for_s4_colab", False),
    ("measured_dry_run_rss_mib", 16 * 1024),
    ("checkpoint_layout", "incompatible"),
    ("exact_integer_oracle_parity_checks", {"frost_sign_bank": True}),
])
def test_manifest_rejects_bad_schema_checksum_and_fixture_results(tmp_path, field, value):
    original = pilot.p1.DEFAULT_MANIFEST
    assert pilot.load_manifest(original) == hashlib.sha256(original.read_bytes()).hexdigest()
    manifest = json.loads(original.read_text())
    manifest[field] = value
    changed = tmp_path / "manifest.json"
    changed.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unverified S3 P1"):
        pilot.load_manifest(changed)


def test_commit_uses_v5_safe_fallback_and_rejects_drift():
    calls = []

    def info(model, revision):
        calls.append((model, revision))
        return SimpleNamespace(sha=pilot.REVISION)

    api = SimpleNamespace(model_info=info)
    assert pilot.model_commit(SimpleNamespace(_commit_hash=pilot.REVISION), api) == pilot.REVISION
    assert calls == []
    assert pilot.model_commit(SimpleNamespace(), api) == pilot.REVISION
    assert calls == [(pilot.MODEL, pilot.REVISION)]
    with pytest.raises(ValueError, match="expected frozen Qwen4"):
        pilot.model_commit(SimpleNamespace(_commit_hash="other"), api)


@pytest.mark.parametrize("bits", [1, 3, 4])
def test_lsb_fields_and_boundaries(bits):
    fields = (torch.arange(128).reshape(2, 64) % (1 << bits)).long()
    data = pilot.pack_fields(fields, bits)
    assert data.shape == (2, 8 * bits)
    assert torch.equal(pilot.unpack_fields(data, bits), fields)
    integer = sum(int(value) << (j * bits) for j, value in enumerate(fields[0]))
    assert bytes(data[0].tolist()) == integer.to_bytes(8 * bits, "little")


@pytest.mark.parametrize("bits", [3, 4])
def test_non_linear_banks_are_fitted_and_sign_bit_selects_actual_bank(bits):
    example = torch.linspace(-1, 1, 12 * pilot.BLOCK).reshape(12, pilot.BLOCK).tanh()
    books = pilot.fit_books(example, bits)
    assert books.shape == (2, 2, 1 << bits)
    assert books.dtype == torch.int8
    assert not torch.equal(books[0], books[1])
    assert torch.all(books[..., 1:] >= books[..., :-1])

    positive = torch.arange(1 << bits, dtype=torch.int8) + (128 - (1 << bits))
    negative = -positive.flip(0)
    separable = torch.stack([positive.expand(2, -1), negative.expand(2, -1)])
    weights = torch.stack([torch.ones(pilot.BLOCK), -torch.ones(pilot.BLOCK)])
    packed, decoded, bank = pilot.encode_frost(weights, torch.ones_like(weights), separable, bits)
    assert packed.shape == (2, 4 + pilot.BLOCK * bits // 8)
    assert bank.tolist() == [False, True]
    assert (packed[:, 1] >> 7).tolist() == [0, 1]
    pilot.verify_integer_oracle(packed, decoded, separable, bits)
    tampered = packed.clone()
    tampered[1, 1] ^= 128
    with pytest.raises(RuntimeError, match="reconstruction diverged"):
        pilot.verify_integer_oracle(tampered, decoded, separable, bits)


def test_naive4_packed_baseline_and_storage():
    x = torch.linspace(-2, 2, 64).reshape(2, 32)
    packed, decoded = pilot.encode_naive(x)
    torch.testing.assert_close(pilot.decode_naive(packed), decoded, rtol=0, atol=0)
    assert float(pilot.p1.bits_per_weight(packed.numel(), x.numel())) == 4.5
    assert (x - decoded).square().mean() > 0


def test_swiglu_migration_and_hessian_weights():
    inputs = np.array([[[2.0, 1.0], [1.0, 2.0]]])
    downs = np.array([[[2.0, 0.5], [2.0, 4.0]]])
    inp, original, migrated, up, down = pilot.projection_stats(inputs, downs, "cpu")
    torch.testing.assert_close(inp, torch.tensor([[4.0, 2.0]]))
    torch.testing.assert_close(original, torch.tensor([[8.0, 1.0]]))
    torch.testing.assert_close(migrated, torch.tensor([[2.0, 4.0]]))
    torch.testing.assert_close(up, torch.tensor([[0.5, 2.0]]))
    torch.testing.assert_close(up * down, torch.ones_like(up))


def test_routed_capture_matches_moe_inputs_probabilities_and_token_gaps(tmp_path):
    module = pilot.SyntheticExperts().eval()
    x = torch.arange(48, dtype=torch.float32).reshape(3, 16) / 100
    ids = torch.tensor([[1, 0], [0, 1], [1, 0]])
    probabilities = torch.tensor([[0.75, 0.25], [0.625, 0.375], [0.875, 0.125]])
    gaps = torch.tensor([1.0, 2.0, 3.0])
    pilot.capture_hook(module, 3, tmp_path, gaps)(module, (x, ids, probabilities))
    records = [json.loads(row) for row in (tmp_path / "3.in").read_text().splitlines()]
    hidden = [json.loads(row) for row in (tmp_path / "3.down").read_text().splitlines()]
    for row, down in zip(records, hidden, strict=True):
        token = int(row["logit_gap"]) - 1
        expert = row["expert"]
        position = ids[token].tolist().index(expert)
        assert row["probability"] == probabilities[token, position].item()
        assert row["hidden"] == x[token].tolist()
        gate, up = torch.nn.functional.linear(x[token], module.gate_up_proj[expert]).chunk(2)
        torch.testing.assert_close(torch.tensor(down["hidden"]), torch.nn.functional.silu(gate) * up)
    assert len(records) == 6


def test_calibration_positions_are_uniform_and_bounded():
    corpus = [(0, 1, 2), (3, 4), (5, 6, 7, 8, 9)]
    assert list(pilot.sampled_positions(corpus, 4)) == [[1], [0], [1, 3]]
    assert list(pilot.sampled_positions(corpus, 1)) == [[], [], [0]]
    assert list(pilot.sampled_positions(corpus, 20)) == [[0, 1, 2], [0, 1], [0, 1, 2, 3, 4]]


def make_snapshot(tmp_path, shards):
    mapping = {}
    for number, tensors in enumerate(shards):
        filename = f"model-{number:05d}.safetensors"
        save_file(tensors, tmp_path / filename)
        mapping.update({name: filename for name in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return pilot.TensorStore(tmp_path)


def test_disk_ple_gathers_sharded_rows_in_order_with_duplicates(tmp_path):
    table = torch.arange(30, dtype=torch.bfloat16).reshape(10, 3)
    store = make_snapshot(tmp_path, [{"s0": table[:4]}, {"s1": table[4:]}])
    lookup = store.ngram_lookup(["s0", "s1"], (10, 3))
    ids = torch.tensor([[9, 0, 4], [3, 3, 7]])
    torch.testing.assert_close(lookup(ids), table[ids], rtol=0, atol=0)
    with pytest.raises(IndexError, match="outside checkpoint"):
        lookup(torch.tensor([10]))
    with pytest.raises(ValueError, match="incomplete PLE"):
        store.ngram_lookup(["s0"], (10, 3))


@pytest.mark.parametrize("fused", [True, False])
def test_manual_bf16_loader_accepts_fused_and_split_experts(tmp_path, fused):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.experts = pilot.SyntheticExperts()
            self.model.ngram_embedding = torch.nn.Embedding(4, 3)
            self.lm_head = torch.nn.Linear(16, 5, bias=False)

    with torch.device("meta"):
        model = Tiny()
    experts = model.model.experts
    gate_up = torch.randn(experts.gate_up_proj.shape, dtype=torch.bfloat16)
    down = torch.randn(experts.down_proj.shape, dtype=torch.bfloat16)
    head = torch.randn(model.lm_head.weight.shape, dtype=torch.bfloat16)
    table = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    root = "model.language_model."
    prefix = root + "experts."
    checkpoint = {
        root + "ngram_embedding.shard_1.weight": table[:2],
        root + "ngram_embedding.shard_2.weight": table[2:],
        "lm_head.weight": head,
    }
    if fused:
        checkpoint.update({prefix + "gate_up_proj": gate_up, prefix + "down_proj": down})
    else:
        for i in range(len(down)):
            checkpoint.update({
                f"{prefix}{i}.gate_proj.weight": gate_up[i, :16],
                f"{prefix}{i}.up_proj.weight": gate_up[i, 16:],
                f"{prefix}{i}.down_proj.weight": down[i],
            })
    store = make_snapshot(tmp_path, [checkpoint])
    pilot.install_weights(model, store, 2, "cpu")
    torch.testing.assert_close(experts.gate_up_proj, gate_up, rtol=0, atol=0)
    torch.testing.assert_close(experts.down_proj, down, rtol=0, atol=0)
    torch.testing.assert_close(model.lm_head.weight, head, rtol=0, atol=0)
    torch.testing.assert_close(model.model.ngram_embedding(torch.tensor([3, 0])), table[[3, 0]])
    assert model.model.ngram_embedding.weight.is_meta
    assert not experts.gate_up_proj.requires_grad


def test_loader_refuses_fp16_experts(tmp_path):
    store = make_snapshot(tmp_path, [{"weight": torch.zeros((2, 4), dtype=torch.float16)}])
    with pytest.raises(ValueError, match="unsupported safetensors shape or dtype"):
        store.copy("weight", torch.zeros((2, 4), dtype=torch.bfloat16), bf16_only=True)


@pytest.mark.parametrize("mode", ["gptaq", "margin"])
def test_resume_smoke_exact_stats_and_context(mode, tmp_path):
    captures = []
    for layer in range(20):
        rows, ctx = tmp_path / f"{layer}.jsonl", tmp_path / f"{layer}.ctx"
        rows.write_text(json.dumps({
            "expert": 0, "hidden": [layer + 1, 2], "probability": 0.5, "logit_gap": 1.0,
        }) + "\n")
        ctx.write_bytes(bytes([layer]))
        captures.append((rows, ctx))
    receipt = pilot.resume_smoke(captures, tmp_path / "smoke", (1, 2), mode, pilot.p1_guard)
    assert receipt["passed"] and receipt["exact_checksum_parity"]
    assert receipt["interrupted_after"] == 10 and receipt["layers"] == 20
    assert len(set(receipt["stats_sha256"])) == 20


def test_rss_cap_fails_at_boundary_before_any_output(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot.p1, "peak_rss", lambda: pilot.CAP)
    args = args_for(tmp_path)
    with pytest.raises(pilot.p1.MemoryBudgetExceeded):
        pilot.run(args)
    assert not args.out_dir.exists()
    assert not args.checkpoint_dir.exists()


def test_rss_cap_fails_closed_inside_quantization(tmp_path, monkeypatch):
    weight = torch.ones((1, 16, 16), dtype=torch.bfloat16)
    diagonal = torch.ones((1, 16))
    stats = (diagonal,) * 5
    output = tmp_path / "tensor"
    output.write_bytes(b"prior-complete")

    def hit_limit(*_args):
        monkeypatch.setattr(pilot.p1, "peak_rss", lambda: pilot.CAP)

    monkeypatch.setattr(pilot, "verify_integer_oracle", hit_limit)
    with pytest.raises(pilot.p1.MemoryBudgetExceeded):
        pilot.quantize_projection(weight, output, "frost4", "gate", stats, pilot.p1_guard)
    assert output.read_bytes() == b"prior-complete"
    assert list(tmp_path.iterdir()) == [output]


def test_real_requires_corpora_and_refuses_cpu(tmp_path, monkeypatch):
    options = [
        "--mode", "real", "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--out-dir", str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit):
        pilot.parse_args(options)
    args = pilot.parse_args(options + ["--calibration-jsonl", "cal.jsonl", "--heldout-jsonl", "held.jsonl"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="BF16-capable CUDA"):
        pilot.run(args)


def test_dry_run_artifacts_metrics_tar_resume_and_checkpoint_integrity(tmp_path, monkeypatch):
    args = args_for(tmp_path, "--out-tar", str(tmp_path / "bundle.tar.gz"))
    receipt = pilot.run(args)
    assert receipt == json.loads((args.out_dir / "receipt.json").read_text())
    assert receipt["p1_manifest_sha256"] == pilot.p1.digest(args.manifest)
    assert receipt["model_commit_sha"] is None
    assert receipt["peak_rss_lt_16_gib"] and receipt["peak_rss_mib"] < 16 * 1024
    assert receipt["resume_smoke"]["exact_checksum_parity"]
    assert receipt["verdict"] == "HOLD"
    assert receipt["cu_used"] == receipt["gpu_session_seconds"] == 0
    assert receipt["wall_seconds"] > 0 and receipt["heldout_positions"] == 4
    assert len(receipt["per_layer"]) == 20
    metrics = receipt["aggregate"]
    assert metrics["frost3.5"]["effective_bpw"] == pytest.approx((3.25 + 3.25 + 4.25) / 3)
    assert metrics["frost4"]["effective_bpw"] == 4.25
    assert metrics["naive4"]["effective_bpw"] == 4.5
    for row in metrics.values():
        for key in ("reconstruction_mse", "output_weighted_activation_mse", "heldout_routed_output_mse"):
            assert np.isfinite(row[key]) and row[key] > 0
        assert np.isfinite(row["heldout_logit_kld"]) and row["heldout_logit_kld"] >= 0
    metadata = json.loads((args.out_dir / "frost_codebooks_metadata.json").read_text())
    assert metadata["codec"] == pilot.CODEC and len(metadata["layers"]) == 20
    layer = metadata["layers"][0]
    assert np.asarray(layer["swiglu_alpha"]).shape == (2, 16)
    item = layer["profiles"]["frost4"]["gate"]
    assert np.asarray(item["codebooks"]).shape == (2, 2, 16)
    assert sum(item["bank_block_counts"]) == item["weights"] // pilot.BLOCK
    assert any(item["oracle_checked_banks"])
    shard = args.out_dir / "qwen4_frost_experts_shard.gguf"
    reader = GGUFReader(shard)
    assert reader.get_field("GGUF.version").contents() == 3
    assert reader.get_field("frost.codec").contents() == pilot.CODEC
    name = "blk.0.frost4.ffn_gate_exps"
    tensor = next(tensor for tensor in reader.tensors if tensor.name == name)
    assert tensor.tensor_type == GGMLQuantizationType.I8
    assert hashlib.sha256(tensor.data.tobytes()).hexdigest() == item["sha256"]
    assert reader.get_field(f"frost.tensor.{name}.codebooks").types[-1] == GGUFValueType.INT8
    assert reader.get_field("frost.tensor.blk.0.frost4.ffn_down_exps.alias").contents() == "blk.0.frost3.5.ffn_down_exps"
    sums = (args.out_dir / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == 3
    for line in sums:
        digest, filename = line.split()
        assert pilot.p1.digest(args.out_dir / filename) == digest
    with tarfile.open(args.out_tar, "r:gz") as archive:
        assert set(archive.getnames()) == {path.name for path in args.out_dir.iterdir()}
        for name in archive.getnames():
            assert archive.extractfile(name).read() == (args.out_dir / name).read_bytes()

    def unexpected_capture(*_args):
        pytest.fail("completed calibration data was captured again")

    monkeypatch.setattr(pilot, "capture_layers", unexpected_capture)
    first_marker = args.checkpoint_dir / "layer-0000/complete.json"
    mtime = first_marker.stat().st_mtime_ns
    second = pilot.run(args)
    assert second["aggregate"] == metrics
    assert second["per_layer"] == receipt["per_layer"]
    assert first_marker.stat().st_mtime_ns == mtime
    assert pilot.p1.digest(shard) == next(line.split()[0] for line in sums if shard.name in line)
    (first_marker.parent / Path(item["file"])).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint artifact checksum mismatch"):
        pilot.run(args)


def test_layer_interruption_restarts_from_first_unpublished_layer(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    original_fit = pilot.fit_layer
    fitted = []

    def interrupt(model, experts, layer, *rest):
        fitted.append(layer)
        if layer == 10:
            raise RuntimeError("interrupted during layer")
        return original_fit(model, experts, layer, *rest)

    monkeypatch.setattr(pilot, "fit_layer", interrupt)
    with pytest.raises(RuntimeError, match="interrupted during layer"):
        pilot.run(args)
    assert fitted == list(range(11))
    markers = sorted(args.checkpoint_dir.glob("layer-*/complete.json"))
    assert len(markers) == 10
    prior = {marker: (pilot.p1.digest(marker), marker.stat().st_mtime_ns) for marker in markers}
    assert not (args.out_dir / "SHA256SUMS").exists()

    fitted.clear()

    def record(model, experts, layer, *rest):
        fitted.append(layer)
        return original_fit(model, experts, layer, *rest)

    monkeypatch.setattr(pilot, "fit_layer", record)
    receipt = pilot.run(args)
    assert receipt["resume_smoke"]["exact_checksum_parity"]
    assert fitted == list(range(10, 20))
    assert prior == {marker: (pilot.p1.digest(marker), marker.stat().st_mtime_ns) for marker in markers}


@pytest.mark.parametrize("q35,q4,expected", [(1.0, 0.5, "GO"), (2.0, 1.1, "DROP"), (2.0, 0.5, "HOLD")])
def test_real_verdict_uses_joint_heldout_kld(q35, q4, expected):
    scores = {
        profile: {"heldout_logit_kld": score}
        for profile, score in (("naive4", 1.0), ("frost3.5", q35), ("frost4", q4))
    }
    assert pilot.verdict(scores, False) == expected
    assert pilot.verdict(scores, True) == "HOLD"
