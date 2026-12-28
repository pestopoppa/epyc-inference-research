"""Offline acceptance of the LastKV Colab pilot and export contract."""

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_lastkv_cpt_gguf_pilot as pilot


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def model(torch):
    torch.manual_seed(541)
    model = pilot.PilotLM(pilot.ModelConfig()).eval()
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.prev_chunk_alphas.fill_(i - 0.75)
            layer.self_attn.deep_v_scale.fill_(0.4 + i * 0.3)
    return model


def test_recovery_pins_and_skips_legacy_submodules(tmp_path, monkeypatch):
    commands = []
    downloads = []
    clone = pilot.clone_upstream
    src = tmp_path / "LastKV" / "llm" / "src"

    def run(command, *, check):
        assert check
        commands.append(command)
        if "clone" in command:
            module = src / "lastkv" / "llm"
            module.mkdir(parents=True)
            (module / "modeling.py").touch()

    def download(repo, **kwargs):
        downloads.append((repo, kwargs))
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(pilot, "clone_upstream", lambda dst: clone(dst, run=run))
    monkeypatch.setitem(sys.modules, "huggingface_hub", type("Hub", (), {"snapshot_download": download}))
    source, snapshot = pilot.recover_8b(tmp_path / "LastKV", "256k-step-001209")
    assert source == src and snapshot == tmp_path / "snapshot"
    assert commands[0] == ["git", "clone", "--no-recurse-submodules", "--no-checkout",
                           "https://github.com/Zefan-Cai/LastKV.git", str(tmp_path / "LastKV")]
    assert "submodule.recurse=false" in commands[1]
    assert commands[1][-1] == "cbc0bf67448540050bbf48fada0d87b25bc0ad9c"
    assert len(commands) == 2 and pilot.SKIPPED_SUBMODULES == ("lastkv_inference", "llm")
    assert downloads[0][0] == "ZefanCai/LastKV-LLM-8B-Base"
    assert downloads[0][1]["revision"] == "735c923431bfc6da880ea4fddc0049675d020e85"


def test_inventory_rejects_wrong_keys_shapes_and_loader_drift():
    inventory = pilot.lastkv_8b_shapes()
    assert pilot.verify_lastkv_8b_tensor_inventory(inventory) == {
        "tensor_count": 419, "parameter_count": 8_030_269_952,
        "missing_keys": [], "unexpected_keys": [],
    }
    assert inventory["model.layers.0.self_attn.k_proj.weight"] == (1024, 4096)
    assert inventory["model.layers.31.self_attn.prev_chunk_alphas"] == (8,)
    assert inventory["model.layers.31.mlp.down_proj.weight"] == (4096, 14336)
    name = "model.layers.0.self_attn.k_proj.weight"
    with pytest.raises(ValueError, match="bad_shapes=.*k_proj"):
        pilot.verify_lastkv_8b_tensor_inventory({**inventory, name: (4096, 1024)})
    shape = inventory.pop(name)
    with pytest.raises(ValueError, match="count=418"):
        pilot.verify_lastkv_8b_tensor_inventory(inventory)
    with pytest.raises(ValueError, match="unexpected=.*layerz"):
        pilot.verify_lastkv_8b_tensor_inventory({**inventory, name.replace("layers", "layerz"): shape})
    inventory[name] = shape
    with pytest.raises(ValueError, match="missing=.*missing.from.loader"):
        pilot.verify_lastkv_8b_tensor_inventory(inventory, ["missing.from.loader"])
    with pytest.raises(ValueError, match="unexpected=.*extra.from.loader"):
        pilot.verify_lastkv_8b_tensor_inventory(inventory, unexpected_keys=["extra.from.loader"])


def test_snapshot_strict_loader_and_shard_index(tmp_path, monkeypatch):
    shapes = pilot.lastkv_8b_shapes()
    files = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    weight_map = {name: files[i % 4] for i, name in enumerate(shapes)}
    for file in files:
        (tmp_path / file).touch()
    config = {"model_type": "custom_recurrent_marin_akv254_reusekv", "chunk_size": 1024,
              "max_position_embeddings": 8192, "num_hidden_layers": 32, "hidden_size": 4096,
              "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
              "use_qk_norm": True, "deep_kv_rescale": True, "deep_rescale_mode": "v", "v_gap": 95}
    (tmp_path / "config.json").write_text(json.dumps(config))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))

    class Header:
        def __init__(self, path, *, framework, device):
            assert framework == "pt" and device == "cpu"
            self.names = [name for name, file in weight_map.items() if file == path.name]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def keys(self):
            return self.names

        def get_slice(self, name):
            return SimpleNamespace(get_shape=lambda: shapes[name], get_dtype=lambda: "BF16")

    load_info = {"missing_keys": [], "unexpected_keys": []}

    def load(path, **kwargs):
        assert path == tmp_path and kwargs["output_loading_info"] and kwargs["use_safetensors"]
        return SimpleNamespace(state_dict=lambda: {
            name: SimpleNamespace(shape=shape, is_meta=False) for name, shape in shapes.items()
        }), load_info

    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=Header))
    monkeypatch.setitem(sys.modules, "lastkv.llm", SimpleNamespace(
        CustomRecurrentMarinAKV254ReuseKVForCausalLM=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setattr(pilot, "torch", SimpleNamespace(bfloat16="BF16"))
    receipt = pilot.verify_8b_snapshot(tmp_path, tmp_path, "8k-step-059904")
    assert receipt["tensor_count"] == 419 and set(files) <= receipt["sha256"].keys()
    load_info["missing_keys"] = ["bad"]
    with pytest.raises(ValueError, match="missing=.*bad"):
        pilot.verify_8b_snapshot(tmp_path, tmp_path, "8k-step-059904")
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="placement"):
        pilot.verify_8b_snapshot(tmp_path, tmp_path, "8k-step-059904")


def test_mask_is_exclusive_causal_and_exact_at_both_boundaries(torch):
    chunk = 4
    positions = torch.arange(11)
    local, mixed, shared = pilot.attention_sources(positions, positions, chunk)
    assert torch.equal(local.int() + mixed.int() + shared.int(),
                       torch.ones(11, 11, dtype=torch.int).tril())
    expected = [(range(0, 4), (), ()), (range(4, 5), range(4), ()),
                (range(4, 6), range(4), ()), (range(4, 8), range(4), ()),
                (range(8, 9), range(4, 8), range(4)), (range(8, 10), range(4, 8), range(4))]
    for row, regions in zip(pilot.boundary_positions(chunk), expected, strict=True):
        assert [mask[row].nonzero().flatten().tolist() for mask in (local, mixed, shared)] == [
            list(region) for region in regions]


def test_numpy_attention_oracle_matches_torch_with_nontrivial_gate_and_scale(torch):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(814)
    c, length, dim = 4, 10, 4
    q, lk, lv, sk, sv = rng.normal(size=(5, length, dim)).astype(np.float32)
    expected = pilot.numpy_reference_attention(q[8:], (lk, lv), (sk, sv), 0.7, 0.4, 8, c)
    local = tuple(torch.from_numpy(x)[None, None] for x in (lk, lv))
    source = tuple(torch.from_numpy(x)[None, None] for x in (sk, sv))
    history = pilot.GradientHistory(pilot.ModelConfig(chunk=c), pilot.ARMS[1])
    history.global_chunks = [tuple(x[..., i:i + c, :] for x in source) for i in (0, 4)]
    history.local[0] = tuple(x[..., 4:8, :] for x in local)
    actual = history.context(0, torch.from_numpy(q[8:])[None, None],
                             tuple(x[..., 8:, :] for x in local),
                             torch.tensor([0.7]), torch.tensor([0.4]), 8)
    np.testing.assert_allclose(actual[0, 0].numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("arm", pilot.ARMS[1:])
def test_boundary_logits_and_independent_partial_cache_fork(torch, model, arm):
    ids = torch.arange(26)[None]
    error = pilot.verify_boundary_parity(model, ids, arm)
    assert list(error) == pilot.boundary_positions(model.config.chunk)
    assert max(error.values()) <= 1e-4
    with torch.inference_mode():
        runtime = pilot.runtime_for(model, arm, 26)
        runtime.prefill(ids[:, :11], logits_from=0)
        fork = runtime.fork()
        alternate = ids[:, 11:].flip(-1)
        first = runtime.decode(ids[:, 11:12])
        expected = model(ids[:, :12], arm, oracle=True)[:, -1:]
        torch.testing.assert_close(first, expected, atol=1e-4, rtol=0)
        other = fork.prefill(alternate, logits_from=0)
        expected = model(torch.cat((ids[:, :11], alternate), dim=1), arm, oracle=True)[:, 11:]
        torch.testing.assert_close(other, expected, atol=1e-4, rtol=0)
        assert runtime.cache.cursor == 12 and fork.cache.cursor == 26


@pytest.mark.parametrize("arm", pilot.ARMS)
def test_audited_cache_counts_physical_source_and_rings(torch, model, arm):
    length = 200
    ids = torch.zeros((1, length), dtype=torch.long)
    with torch.inference_mode():
        runtime = pilot.runtime_for(model, arm, length)
        runtime.prefill(ids, logits_from=length - 1)
    cfg = model.config
    entries = cfg.layers * length if arm == pilot.ARMS[0] else length + 2 * cfg.chunk * cfg.layers
    assert runtime.cache.audited_bytes() == entries * 2 * cfg.kv_heads * cfg.head_dim * 4
    if arm != pilot.ARMS[0]:
        assert runtime.cache.source[0].data_ptr() != runtime.cache.rings[-1][0].data_ptr()


def test_detachment_only_cuts_shared_source_gradients(torch):
    own = [torch.rand(1, 1, 4, 8, requires_grad=True) for _ in range(2)]
    top = [torch.rand(1, 1, 4, 8, requires_grad=True) for _ in range(2)]
    q = torch.rand(1, 1, 4, 8)
    scale = torch.ones(1, requires_grad=True)
    gate = torch.zeros(1, requires_grad=True)
    local = (torch.zeros_like(q), torch.zeros_like(q))
    outputs = []
    for arm in pilot.ARMS[1:]:
        history = pilot.GradientHistory(pilot.ModelConfig(chunk=4), arm)
        history.current[0], history.current[-1] = tuple(own), tuple(top)
        history.advance()
        output = history.context(0, q, local, gate, scale, 4)
        outputs.append(output)
        top_grad, local_grad, gate_grad, scale_grad = torch.autograd.grad(
            output.sum(), [top[1], own[1], gate, scale], allow_unused=True)
        assert (top_grad is None) == (arm == pilot.ARMS[2])
        assert all(x is not None and x.abs().sum() > 0 for x in (local_grad, gate_grad, scale_grad))
    torch.testing.assert_close(*outputs, atol=0, rtol=0)


def test_step_10_atomic_checkpoint_resume_is_exact(tmp_path, torch):
    result = pilot.verify_checkpoint_resume(tmp_path, torch.device("cpu"))
    assert (result["interrupted_step"], result["final_step"], result["exact"]) == (10, 20, True)
    assert len(result["losses"]) == 20
    checkpoint = tmp_path / "step-10-smoke.pt"
    assert pilot.sha256(checkpoint) == result["checkpoint_sha256"]
    data = torch.load(checkpoint, weights_only=True)
    assert data["step"] == data["data_cursor"] == 10
    assert {"model", "optimizer", "scheduler", "rng"} <= data.keys()
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_atomic_file_preserves_previous_generation_on_failure(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_text("verified")
    with pytest.raises(OSError):
        with pilot.atomic_file(path) as temporary:
            temporary.write_text("partial")
            raise OSError("interrupt")
    assert path.read_text() == "verified"
    assert list(tmp_path.iterdir()) == [path]


def test_budget_uses_tighter_wall_clock_and_cu_caps(monkeypatch):
    assert pilot.remaining_seconds(5) == 4 * 3600
    assert pilot.remaining_seconds(25) == 2 * 3600
    assert pilot.remaining_seconds(25, prior_hours=2, prior_cu=25) == 3600
    assert pilot.remaining_seconds(25, prior_cu=51) == 0
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            pilot.remaining_seconds(rate)
    monkeypatch.setattr(pilot.time, "monotonic", lambda: 10)
    with pytest.raises(pilot.BudgetExpired):
        pilot.guard(10)


def test_supervisor_kills_process_group_and_packs_timeout(tmp_path, monkeypatch):
    killed = []
    calls = []

    class Worker:
        pid = 123

        def wait(self, timeout=None):
            calls.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)

    output = tmp_path / "pilot.tar.gz"
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda *args, **kwargs: Worker())
    monkeypatch.setattr(pilot.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    assert pilot.main(["--work-dir", str(tmp_path), "--output", str(output), "--cu-per-hour", "25"]) == 2
    assert killed == [(123, pilot.signal.SIGKILL)]
    assert 0 < calls[0] < 7200 and calls[1] is None
    with tarfile.open(output) as archive:
        assert json.load(archive.extractfile("receipt.json"))["status"] == "INCONCLUSIVE"


def make_screen_data():
    rows = {}
    for arm in pilot.ARMS:
        rows[arm] = {seed: {"valid": True, "tail_nll": [2.5] * 4,
                            "passkey_8192": [1] * 4, "passkey_32768": [1] * 4,
                            "kv_bytes": 100 if arm == pilot.ARMS[0] else 45,
                            "median_step_s": 1.0 if arm == pilot.ARMS[0] else 1.1}
                     for seed in pilot.SEEDS}
    parity = {arm: {dtype: {"passed": True} for dtype in pilot.TOLERANCES} for arm in pilot.ARMS[1:]}
    return rows, parity


def test_promotion_gates_uncertainty_perplexity_retrieval_and_runtime():
    rows, parity = make_screen_data()
    assert pilot.promotion_screen(rows, parity)[0] == "GO_GGUF_CONTRACT"
    assert pilot.promotion_screen(rows, {})[0] == "INCONCLUSIVE"
    for arm in pilot.ARMS[1:]:
        for row in rows[arm].values():
            row["tail_nll"][0] += 0.03
    assert pilot.promotion_screen(rows, parity)[0] == "INCONCLUSIVE"
    for arm in pilot.ARMS[1:]:
        for row in rows[arm].values():
            row["tail_nll"] = [2.52] * 4
    assert pilot.promotion_screen(rows, parity)[0] == "NO_GO"
    rows, parity = make_screen_data()
    for arm in pilot.ARMS:
        for record in rows[arm].values():
            record["passkey_32768"] = [0] * 4
    assert pilot.promotion_screen(rows, parity)[0] == "INCONCLUSIVE"
    for row in rows[pilot.ARMS[1]].values():
        row["kv_bytes"] = 51
    for row in rows[pilot.ARMS[2]].values():
        row["median_step_s"] = 1.21
    assert pilot.promotion_screen(rows, parity)[0] == "NO_GO"


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_export_contract_and_24_prompt_logit_parity(torch, model, dtype):
    prompts = [torch.randint(model.config.vocab, (1, 19 + i % 4)) for i in range(24)]
    model.to(dtype=getattr(torch, dtype))
    metadata = pilot.gguf_metadata(model.config, pilot.ARMS[1])
    pilot.validate_gguf_metadata(metadata, model.config)
    contract = pilot.gguf_contract(model, pilot.ARMS[1])
    assert contract["metadata_types"]["lastkv.global_kv_sharing"] == "BOOL"
    assert contract["metadata"]["lastkv.qk_norm"] == "post_rope_rms"
    assert contract["tensors"]["model.layers.0.self_attn.deep_v_scale"]["shape"] == [1]
    for wrong in ({"lastkv.shared_layer_idx": 0}, {"lastkv.global_kv_sharing": 1},
                  {"lastkv.local_ring_size": model.config.chunk}, {"lastkv.detachment_mode": "other"}):
        with pytest.raises(ValueError):
            pilot.validate_gguf_metadata(metadata | wrong, model.config)
    report = pilot.verify_gguf_parity(model, prompts)
    assert len(report["prompts"]) == 24 and report["passed"]
    assert report["max_abs_diff"] <= pilot.TOLERANCES[dtype]
    with pytest.raises(ValueError, match="24 held-out"):
        pilot.verify_gguf_parity(model, prompts[:-1])


def test_atomic_archive_includes_receipt_and_verified_hashes(tmp_path):
    import hashlib

    artifact = tmp_path / "contract.json"
    artifact.write_text("{}")
    output = tmp_path / "lastkv_pilot_out.tar.gz"
    pilot.pack_artifacts(output, {"status": "INCONCLUSIVE"}, [("contract.json", artifact)])
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {"receipt.json", "contract.json", "SHA256SUMS"}
        for row in archive.extractfile("SHA256SUMS").read().decode().splitlines():
            digest, name = row.split("  ")
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest
        assert json.load(archive.extractfile("receipt.json"))["status"] == "INCONCLUSIVE"


def test_dry_run_without_torch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "torch", None)
    output = tmp_path / "dry.tar.gz"
    assert pilot.main(["--dry-run", "--output", str(output)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["inventory_schema"]["tensor_count"] == 419
    assert "PyTorch unavailable" in receipt["skipped"]
    assert output.is_file()
