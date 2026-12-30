import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "colab_prep"))
import colab_flashlight_qsd_rotation as fl


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_cayley_identity():
    rotation = fl.CayleyRotation(32)
    assert torch.equal(rotation.matrix(), torch.eye(32))
    assert rotation.orthogonality_error() <= 1e-5


@pytest.mark.parametrize("scale", [0.01, 0.1, 0.5])
def test_cayley_random_update(scale):
    rotation = fl.CayleyRotation(32)
    with torch.no_grad():
        rotation.S.copy_(torch.randn(32, 32, generator=torch.Generator().manual_seed(7)) * scale)
    skew = rotation.S - rotation.S.T
    identity = torch.eye(32)
    assert torch.allclose((identity + skew) @ rotation.matrix(), identity - skew, atol=3e-6)
    assert rotation.orthogonality_error() <= 1e-5


def test_five_scale_full_precision_invariance():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 3, 160, generator=g)
    weight = torch.randn(32, 160, generator=g) / 10
    bias = torch.randn(32, generator=g)
    scales = torch.tensor([fl.SCALE_GRID[i] for i in [1, 7, 18, 22, 29]])
    expected = torch.nn.functional.linear(x, weight, bias)
    actual = fl.interface_projection(x, weight, scales, activation_bits=None, bias=bias)
    assert (expected - actual).abs().max() <= 1e-5


@pytest.mark.parametrize("helper,bits", [(fl.w4a4, 4), (fl.w4a8, 8)])
def test_low_bit_linear_ste(helper, bits):
    x = torch.tensor([[0.13, -0.02, 0.9], [0.0, 0.0, 0.0]], requires_grad=True)
    weight = torch.tensor([[0.25, 0.15, -0.11]], requires_grad=True)
    qweight = fl.fake_quant(weight.detach())
    qx = fl.fake_quant(x.detach(), bits, 0.65)
    output = helper(x, weight, clip=0.65)
    torch.testing.assert_close(output, qx @ qweight.T)
    output.sum().backward()
    torch.testing.assert_close(x.grad, qweight.expand_as(x))
    torch.testing.assert_close(weight.grad, qx.sum(0, keepdim=True))
    assert torch.isfinite(output).all()


def test_a4_code_entropy_and_clipping():
    x = torch.tensor([[-2.0, 0.0, 0.0, 2.0]])
    assert fl.a4_statistics(x) == {"entropy_bits": 1.5, "clipped_fraction": 0.0}
    assert fl.a4_statistics(x, 0.55) == {"entropy_bits": 1.5, "clipped_fraction": 0.5}
    assert fl.a4_statistics(torch.zeros(3, 5))["entropy_bits"] == 0


def test_qsd_known_distributions():
    p = torch.tensor([[[1., 0.], [1., 0.], [1., 0.]], [[0., 1.], [0., 1.], [0., 1.]]])
    q = torch.tensor([[[.5, .5], [.75, .25], [.25, .75]], [[0., 1.], [1., 0.], [.5, .5]]])
    expected = -(0.5 + 0.375 + 0.09375 + 1) / 6
    assert fl.qsd_loss(p, q).item() == pytest.approx(expected)


def test_qsd_prefix_gradient_weights():
    first = torch.tensor([[0.5, 0.75, 0.25]], dtype=torch.float64, requires_grad=True)
    q = torch.stack((first, 1 - first), dim=-1)
    p = torch.zeros_like(q)
    p[..., 0] = 1
    fl.qsd_loss(p, q).backward()
    expected = -torch.tensor([[1 + 0.75 + 0.75 * 0.25, 0.5 * (1 + 0.25), 0.5 * 0.75]],
                             dtype=first.dtype) / 3
    torch.testing.assert_close(first.grad, expected)


def test_qsd_sparse_aggregates_verifier_tail():
    q = torch.tensor([[[0.4, 0.3, 0.2, 0.1]]])
    sparse = fl.SparseTarget(torch.tensor([[[1, 0]]]), torch.tensor([[[0.25, 0.5]]]), torch.tensor([[0.25]]))
    assert fl.position_overlap(sparse, q).item() == pytest.approx(0.9)
    assert fl.qsd_loss(sparse, q).item() == pytest.approx(-0.9)


def test_range_calibration_improves_mse_and_excludes_sinks():
    g = torch.Generator().manual_seed(31)
    x = torch.randn(70, 5, 32, generator=g) * torch.tensor([20, 7, 2, 1, 0.25])[None, :, None]
    x = x.flatten(1)
    weight = torch.randn(32, 160, generator=g) / 10
    sinks = torch.cat((torch.full((3, 160), 50000.0), x))
    mask = torch.arange(len(sinks)) < 3
    scales, clip, stats = fl.calibrate_interface(sinks, weight, mask)
    exact = torch.nn.functional.linear(x, weight)
    reconstructed = fl.interface_projection(x, weight, scales, clip)
    assert stats["mse_after"] < stats["mse_before"] * 0.8
    assert stats["mse_after"] == pytest.approx((exact - reconstructed).square().mean().item(), rel=1e-5)
    assert clip in fl.CLIP_GRID and len(stats["clip_grid_mse"]) == 10
    assert all(value == pytest.approx(min(fl.SCALE_GRID, key=lambda s: abs(s - value))) for value in scales)
    assert stats["non_sink_rows"] == len(x)
    assert stats["before"]["clipped_fraction"] == 0.0
    assert 0 <= stats["after"]["entropy_bits"] <= torch.log2(torch.tensor(15.0)).item()


def test_range_calibration_rejects_all_sinks():
    with pytest.raises(ValueError, match="non-sink"):
        fl.calibrate_interface(torch.zeros(1, 10), torch.zeros(2, 10), torch.ones(1, dtype=torch.bool))


def test_acceptance_metrics_condition_on_survival():
    overlap = torch.tensor([[1.0, 0.5, 0.0], [0.5, 1.0, 1.0]])
    metrics = fl.acceptance_metrics(overlap)
    assert metrics["A_k"] == pytest.approx([0.75, 2 / 3, 0.5])
    assert metrics["AL"] == pytest.approx(1.5)
    assert metrics["full_block_accept_rate"] == pytest.approx(0.25)
    assert fl.acceptance_metrics(torch.zeros(2, 3))["A_k"] == [0, 0, 0]


@pytest.mark.parametrize("tune_scales", [False, True])
def test_training_only_updates_calibration_parameters(tune_scales):
    torch.manual_seed(19)
    core, train, _ = fl.synthetic_data()
    frozen = {key: value.clone() for key, value in core.state_dict().items()}
    model = fl.FrozenDraft(core, torch.ones(5), 0.95, tune_scales)
    stats = fl.train_rotation(model, train, 3, 1e-3, time.monotonic() + 10)
    assert stats["steps_completed"] == 3
    assert model.rotation.S.detach().abs().max() > 0
    assert model.rotation.orthogonality_error() <= 1e-5
    assert bool(model.log_scale_delta.detach().count_nonzero()) == tune_scales
    for name, value in core.state_dict().items():
        assert torch.equal(value, frozen[name])
    assert all(not param.requires_grad and param.grad is None for param in core.parameters())


def test_runtime_guard_stops_adam():
    core, train, _ = fl.synthetic_data()
    model = fl.FrozenDraft(core, torch.ones(5), 1.0)
    stats = fl.train_rotation(model, train, 400, 1e-3, time.monotonic() - 1)
    assert stats["runtime_limit_reached"] and stats["steps_completed"] == 0
    assert model.rotation.S.detach().count_nonzero() == 0


def test_dry_run_cli_and_export():
    script = Path(fl.__file__).resolve()
    with tempfile.TemporaryDirectory(dir=script.parent, prefix=".flashlight-test-") as directory:
        root = Path(directory)
        out = root / "export"
        archive = root / "custom.tar.gz"
        start = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-B", str(script), "--dry-run", "--device", "cuda",
             "--df2-trainer-dir", str(root / "absent"), "--out-dir", str(out), "--out-tar", str(archive)],
            check=True, capture_output=True, text=True, timeout=5,
        )
        assert time.monotonic() - start < 5
        receipt = json.loads((out / "eval_receipt.json").read_text())
        assert json.loads(result.stdout.removeprefix("[summary] ")) == receipt
        assert receipt["dry_run"] and receipt["stage2"]["steps_completed"] > 0
        assert receipt["stage2"]["orthogonality_error"] <= 1e-5
        assert set(receipt["arms"]) == set(fl.ARMS)
        for arm in fl.ARMS:
            for size in (8, 16):
                row = receipt["arms"][arm][str(size)]
                ref = receipt["arms"][fl.ARMS[0]][str(size)]
                assert len(row["A_k"]) == size and all(0 <= value <= 1 for value in row["A_k"])
                assert row["delta_A_k"] == pytest.approx([a - b for a, b in zip(ref["A_k"], row["A_k"])])
                assert 0 < row["AL"] <= size
                assert 0 <= row["full_block_accept_rate"] <= 1
                assert row["recovery_pct"] == pytest.approx(100 * row["AL"] / ref["AL"])
        tensors = load_file(out / "flashlight_interface.safetensors")
        assert set(tensors) == {"scales", "clip_ratio", "Q", "S"}
        assert tensors["scales"].shape == (5,) and (tensors["scales"] > 0).all()
        assert tensors["clip_ratio"].item() == pytest.approx(receipt["stage1"]["clip_ratio"])
        q, s = tensors["Q"], tensors["S"]
        identity = torch.eye(32)
        skew = s - s.T
        torch.testing.assert_close(q, torch.linalg.solve(identity + skew, identity - skew))
        assert (q.T @ q - identity).abs().max() <= 1e-5
        checksums = {}
        for line in (out / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
            checksums[name] = digest
        assert set(checksums) == {"flashlight_interface.safetensors", "eval_receipt.json"}
        with tarfile.open(archive, "r:gz") as tar:
            assert set(tar.getnames()) == set(checksums) | {"SHA256SUMS"}
            for name in tar.getnames():
                assert tar.extractfile(name).read() == (out / name).read_bytes()


@pytest.mark.parametrize("capture", [False, True])
def test_local_df2_shard_selection_and_capture(monkeypatch, capture):
    with tempfile.TemporaryDirectory(dir=Path(fl.__file__).parent, prefix=".flashlight-shards-") as directory:
        root = Path(directory)
        local_drafter = root / "RadixArk" / "Qwen4-35B-A3B-Dflash2"
        local_drafter.mkdir(parents=True)
        (local_drafter / "config.json").write_text("{}")
        (local_drafter / "model.safetensors").touch()
        manifest = root / "data_manifest.json"
        if not capture:
            manifest.touch()
        observed = []
        core = fl.TinyDraft()
        core.config = SimpleNamespace(target_layer_ids=list(range(5)), target_hidden_size=32)
        shards = [
            SimpleNamespace(taps=list(range(1, 6)), n_embd=32, records=[{"id": record_id}])
            for record_id in ["train", "held_out"]
        ]

        def read_manifest(path):
            return {"train": ["train"] if path == manifest else [], "val": ["held_out"]}

        def capture_prompts(target, prompts, out, profile, *, device):
            observed.append(("capture", target, prompts, out, profile, device))
            manifest.touch()
            return {}

        def warm_start(source, out, *, block_size):
            observed.append(("warm_start", source, out, block_size))
            return source

        def load(source, target, *, profile_name, block_size, device):
            observed.append(("load", source, target, profile_name, block_size, device))
            return core

        def get_record(_shard, _row):
            return {"loss_start": 3, "tokens": list(range(21)),
                    "feats": torch.randn(21, 160), "final": torch.randn(21, 32)}

        records = SimpleNamespace(shards=shards, train=[(0, 0)], val=[(1, 0)], get=get_record)
        adapter = SimpleNamespace(read_data_manifest=read_manifest, capture_from_prompts=capture_prompts,
                                  load_or_capture_warm_start=warm_start, load_drafter=load,
                                  _Records=lambda *_args: records)
        monkeypatch.setitem(sys.modules, "df2_colab_trainer", adapter)
        args = SimpleNamespace(df2_trainer_dir=None, shards_dir=root, prompts=root / "prompts.jsonl",
                               drafter=None, target_model="target-id", device="cpu",
                               anchors_per_record=2, max_records=2)
        loaded, train, held_out = fl.load_real_data(args)
        assert [event[0] for event in observed] == (["capture"] if capture else []) + ["warm_start", "load"]
        assert observed[-2][1] == str(local_drafter)
        assert loaded is core and len(train) == len(held_out) == 1
        assert train[0].target.shape == (2, 16, 64)
        assert train[0].anchors.tolist() == [2, 4]
        assert train[0].sink_mask.nonzero().flatten().tolist() == [0]
        torch.testing.assert_close(train[0].target.sum(-1), torch.ones(2, 16))
        assert not train[0].target.requires_grad
