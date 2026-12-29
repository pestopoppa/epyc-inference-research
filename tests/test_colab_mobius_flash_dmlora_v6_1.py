"""CPU verification for the Colab MOBIUS Flash DM-LoRA workflow."""

import ast
import importlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for directory in (HERE, REPO / "scripts" / "colab_prep"):
    if directory.is_dir():
        sys.path.insert(0, str(directory))
trainer = importlib.import_module("colab_mobius_flash_dmlora_v6_1")


def local_assets(directory, marker):
    for root in (HERE, REPO, Path(trainer.__file__).resolve().parent):
        candidate = root / directory
        if (candidate / marker).is_file():
            return candidate
    return None


@pytest.fixture
def data_dir():
    directory = local_assets("data", next(iter(trainer.DATASETS.values()))[0])
    if directory is None:
        pytest.skip("the staged JSONL bundle is unavailable")
    return directory


@pytest.fixture
def network_module(monkeypatch):
    path = local_assets("hf_ref", "mobius_network.py")
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("staged_mobius_network", path / "mobius_network.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    with monkeypatch.context() as reference_import:
        reference_import.setattr(sys, "dont_write_bytecode", True)
        spec.loader.exec_module(module)
    return module


def test_dry_run_without_training_imports(data_dir, tmp_path):
    output = tmp_path / "out.tar.gz"
    script = """
import importlib.abc
import runpy
import sys

class BlockTrainingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'numpy', 'torch', 'accelerate', 'safetensors', 'transformers', 'huggingface_hub', 'tokenizers'
        }:
            raise AssertionError(f'unexpected training import: {fullname}')
        return None

sys.meta_path.insert(0, BlockTrainingImports())
script = sys.argv.pop(1)
runpy.run_path(script, run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable, "-c", script, trainer.__file__, "--dry-run",
            "--data-dir", str(data_dir), "--out-tar", str(output),
        ],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout) == {
        "dry_run": True,
        "rows": {"train": 2937, "val": 437, "hardneg_val": 80},
        "verified_sha256": True,
        "train_eval_identifier_overlap": 0,
        "hardneg_pairs": 40,
        "synthetic_abstention": {"train": 240, "val": 60},
    }
    assert not output.exists()


def test_dataset_hash_and_fail_closed_manifest(data_dir, tmp_path):
    splits = trainer.verify_datasets(data_dir)
    assert {split: len(rows) for split, rows in splits.items()} == {
        "train": 2937, "val": 437, "hardneg_val": 80,
    }
    manifest = data_dir / "SHA256SUMS"
    (tmp_path / manifest.name).write_bytes(manifest.read_bytes())
    for name, _, _ in trainer.DATASETS.values():
        (tmp_path / name).write_bytes((data_dir / name).read_bytes())
    trainer.verify_datasets(tmp_path)
    name, _, original_digest = trainer.DATASETS["hardneg_val"]
    tampered = tmp_path / name
    with tampered.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        trainer.verify_datasets(tmp_path)
    (tmp_path / manifest.name).write_text(
        manifest.read_text().replace(original_digest, trainer.sha256_file(tampered))
    )
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        trainer.verify_datasets(tmp_path)


@pytest.mark.parametrize("split", ["val", "hardneg_val"])
@pytest.mark.parametrize("field", ["group_key", "question_id"])
def test_split_leakage_rejected(split, field):
    splits = {
        name: [{"metadata": {"group_key": f"{name}-group", "question_id": f"{name}-question"}}]
        for name in ("train", "val", "hardneg_val")
    }
    trainer.verify_no_leakage(splits)
    splits[split][0]["metadata"][field] = splits["train"][0]["metadata"][field]
    with pytest.raises(ValueError, match="identifier overlap"):
        trainer.verify_no_leakage(splits)


@pytest.mark.parametrize(
    ("edge", "labels", "heads", "options", "indices"),
    [
        (
            "pre_routing", {"route_tier": "architect_consult", "thinking_tier": "deep"},
            ("route_tier", "thinking_tier"),
            [("simple_worker", "hard_code_math", "architect_consult", "uncertain"), ("none", "concise", "deep")],
            (2, 2),
        ),
        ("fast_worker_gate", {"decision": "yes"}, ("fast_worker_gate",), [("yes", "no")], (0,)),
        ("post_frontdoor", {"decision": "escalate"}, ("post_frontdoor",), [("accept", "escalate")], (1,)),
        (
            "post_specialist", {"decision": "finalize"}, ("post_specialist",),
            [("finalize", "reinvestigate")], (0,),
        ),
    ],
)
def test_prompt_mapping(edge, labels, heads, options, indices):
    row = {
        "edge": edge, "features": {"request": "test", "nil": None, "context": "", "score": 0},
        "labels": labels, "metadata": {"sample_weight": "0.5", "pair_id": "pair"},
    }
    state, questions, actual_heads, actual_indices = trainer.row_prompt(row)
    assert state == '{"context":"","request":"test","score":0}'
    assert actual_heads == heads
    assert actual_indices == indices
    assert [tuple(question["criteria"]) for question in questions] == options
    assert all(question["type"] == "choice" for question in questions)
    seen = []

    def prompt_state(text, *, listed):
        seen.append((text, listed))
        return SimpleNamespace(ids=[1, 2], lead=[3])

    def prompt_questions(listed):
        assert listed == questions
        return [[4, 5 + i] for i in range(len(listed))]

    prompt = SimpleNamespace(state=prompt_state, questions=prompt_questions)
    encoded = trainer.encode_row(prompt, row)
    assert seen == [(state, questions)]
    assert encoded.state == (1, 2)
    assert encoded.questions == tuple(((3, 4, 5 + i), len(names)) for i, names in enumerate(options))
    assert encoded.weight == 0.5
    assert encoded.pair_id == "pair"


def test_exact_gate_instructions_and_descriptions():
    questions = trainer.QUESTIONS
    routing = questions["pre_routing"]
    assert routing["route_tier"]["criteria"]["simple_worker"] == (
        "Direct factual lookup, short QA, translation, summarization, formatting, document extraction, "
        "or straightforward single-step tool/file operations handled fast by frontdoor."
    )
    assert routing["thinking_tier"]["criteria"] == {
        "none": "Direct lookup, formatting, or simple QA; no reasoning needed.",
        "concise": "Moderate reasoning, multiple-choice analysis, or standard coding/debugging.",
        "deep": "Hard multi-step mathematical/scientific derivation, proof, or complex algorithmic design.",
    }
    assert questions["fast_worker_gate"]["decision"] == {
        "type": "choice",
        "instructions": "Should this request be routed to worker_fast?",
        "criteria": {"yes": "Use worker_fast for this request.", "no": "Continue through the standard routing path."},
    }
    assert questions["post_frontdoor"]["decision"] == {
        "type": "choice",
        "instructions": (
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?"
        ),
        "criteria": {
            "accept": "Candidate answer is correct and complete; return it directly.",
            "escalate": "Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
        },
    }
    assert questions["post_specialist"]["decision"] == {
        "type": "choice",
        "instructions": (
            "Given the request and specialist candidate answer, should the answer be "
            "finalized or sent back for reinvestigation?"
        ),
        "criteria": {
            "finalize": "Specialist answer is correct and ready to finalize.",
            "reinvestigate": "Specialist answer has errors or gaps and should be reinvestigated.",
        },
    }


def recurrence_inverse(below, torch):
    eye = torch.eye(below.shape[-1]).expand_as(below)
    rows = []
    for index in range(below.shape[-1]):
        row = eye[..., index, :]
        if index:
            row = row - (below[..., index, :index, None] * torch.stack(rows, dim=-2)).sum(dim=-2)
        rows.append(row)
    return torch.stack(rows, dim=-2)


def test_differentiable_inverse_parity(network_module):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(7)
    below = (torch.randn(2, 3, 64, 64, generator=generator) * 0.08).requires_grad_()
    inverse = trainer.differentiable_inverse(below)
    with torch.no_grad():
        expected = network_module.inverse(below) if network_module else recurrence_inverse(below, torch)
    assert (inverse - expected).abs().max().item() <= 1e-5
    inverse.square().sum().backward()
    assert torch.isfinite(below.grad).all()
    assert torch.count_nonzero(below.grad.tril(-1)) > 0
    assert torch.count_nonzero(below.grad.triu()) == 0


def load_native_adapt(network_module, load_file):
    path = local_assets("hf_ref", "mobius_extensions.py")
    # Execute the staged loader without importing its unrelated media and span dependencies.
    tree = ast.parse((path / "mobius_extensions.py").read_text())
    adapt = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "adapt")
    module = ast.parse("from __future__ import annotations")
    module.body.append(adapt)
    globals_ = {"load_file": load_file, "Linear": network_module.Linear}
    exec(compile(module, str(path / "mobius_extensions.py"), "exec"), globals_)  # noqa: S102
    return globals_["adapt"]


def tiny_mobius(reference, torch):
    config = SimpleNamespace(
        vocab_size=32, hidden_size=8, intermediate_size=12,
        layer_types=("linear_attention", "full_attention"),
        rms_norm_eps=1e-6, head_dim=4, num_attention_heads=2, num_key_value_heads=1,
        linear_num_value_heads=2, linear_num_key_heads=1, linear_key_head_dim=4,
        linear_value_head_dim=4, linear_conv_kernel_dim=4,
        rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 1]},
    )
    core = torch.nn.Module()
    core.network = reference.Network(config, {"blocks": [[0, 1]], "steps": [0.5, 0.5]})
    with torch.no_grad():
        for parameter in core.parameters():
            parameter.uniform_(-0.2, 0.2)
    core.register_buffer("readout", torch.randn(4, 8))
    return core


def test_tiny_mobius_smoke_and_native_round_trip(network_module, tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    if network_module is None:
        pytest.skip("the staged native Network and adapter loader are unavailable")
    torch.manual_seed(11)
    model = tiny_mobius(network_module, torch)
    reloaded = tiny_mobius(network_module, torch)
    reloaded.load_state_dict(model.state_dict())
    example = trainer.Encoded((1, 2, 3, 4), (((5, 6, 7), 3), ((8, 9), 2)), ("a", "b"), (2, 0))
    budget = trainer.Budget(120)
    original = trainer.capture_logits(model, [example], budget)
    assert trainer.patch_inverse(network_module, model.readout.device) <= 1e-5
    factors = trainer.attach_lora(model, network_module.Linear, rank=2, alpha=5, expected_count=15)
    smoke = trainer.gradient_smoke(model, factors, [example] * 4, seed=3, lr=0.01, run_budget=budget)
    assert smoke["deterministic"] and smoke["zero_init_max_abs_logit_diff"] == 0.0
    assert all(torch.count_nonzero(value) == 0 for key, value in factors.items() if key.endswith(".lora_b"))

    optimizer = torch.optim.AdamW(factors.values(), lr=0.05)
    reads = []
    with model.network.register_forward_pre_hook(lambda module, args: reads.append(args[2:])):
        loss = trainer.row_loss(model, example)
    assert len(reads) == 2
    assert reads[0] == (4,)
    assert reads[1][:2] == (0, [3, 2])
    assert all(not tensor.requires_grad for note in reads[1][2].notes.values() for tensor in note)
    assert reads[1][3] == trainer.ADAPTER
    with torch.no_grad():
        half_weight = trainer.row_loss(model, trainer.replace(example, weight=0.5))
    assert torch.equal(half_weight, loss.detach() / 2)
    loss.backward()
    trainer.assert_gradient_isolation(model, factors)
    assert all(value.grad is not None and value.dtype == torch.float32 for value in factors.values())
    optimizer.step()
    assert trainer.capture_logits(model, [example], budget) == original
    with torch.no_grad():
        trained = trainer.decision_logits(model, example, trainer.ADAPTER)
    assert any(not np.array_equal(old, new.numpy()) for old, new in zip(original[0], trained, strict=True))

    output = tmp_path / "bundle.tar.gz"
    trainer.export_bundle(output, factors, {"rank": 2, "alpha": 5}, {"fit_split": "val"}, {"verdict": "DROP"}, budget)
    with tarfile.open(output) as bundle:
        assert set(bundle.getnames()) == {
            "adapter.safetensors", "adapter_config.json", "validation_calibration.json",
            f"{trainer.RECEIPT}.json", "SHA256SUMS",
        }
        bundle.extractall(tmp_path, filter="data")
    for line in (tmp_path / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert trainer.sha256_file(tmp_path / name) == digest
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["sha256"] == trainer.sha256_file(tmp_path / "adapter.safetensors")
    raw = safetensors.load_file(tmp_path / "adapter.safetensors")
    assert set(raw) == set(factors)
    assert "text.layers.0.linear_attn.in_proj_b.lora_b" in raw
    assert all(torch.equal(value, factors[key].detach()) for key, value in raw.items())
    adapt = load_native_adapt(network_module, safetensors.load_file)
    adapt(reloaded.network, trainer.ADAPTER, tmp_path, config, torch.device("cpu"))
    with torch.no_grad():
        restored = trainer.decision_logits(reloaded, example, trainer.ADAPTER)
    assert all(torch.equal(a, b) for a, b in zip(restored, trained, strict=True))
    assert trainer.capture_logits(reloaded, [example], budget) == original


def test_calibration_minimizes_validation_nll():
    logits = np.tile([0.0, 2.0], (4, 1))
    labels = [1, 0, 1, 1]
    val = {"head": [trainer.Prediction(row, label) for row, label in zip(logits, labels, strict=True)]}
    temperature = trainer.fit_validation_temperatures(val)["head"]
    assert temperature == pytest.approx(2 / np.log(3), abs=1e-6)
    assert trainer.nll(logits, labels, temperature) < trainer.nll(logits, labels)
    assert trainer.fit_temperature(logits, [1] * 4) == 0.25
    assert trainer.fit_temperature(logits, [0] * 4) == 4.0


def test_metrics_binary_multiclass_and_ties():
    logits = np.log([[0.8, 0.2], [0.4, 0.6], [0.4, 0.6], [0.1, 0.9]])
    metrics = trainer.head_metrics(logits, np.array([0, 1, 0, 1]))
    assert metrics["accuracy"] == 0.75
    assert metrics["auroc"] == 0.875
    assert metrics["nll"] == pytest.approx(-np.log([0.8, 0.6, 0.4, 0.9]).mean())
    assert metrics["brier"] == pytest.approx(2 * np.mean(np.square([0.2, 0.4, 0.6, 0.1])))
    assert metrics["ece15"] == pytest.approx((0.2 + 0.2 + 0.1) / 4)
    for count in (3, 4):
        assert trainer.head_metrics(np.eye(count), np.arange(count))["auroc"] == 1.0
    assert trainer.binary_auroc(np.array([0, 1]), np.array([False, False])) is None


def test_hardneg_directional_flip():
    rows = [
        trainer.Prediction(np.array(logits), label, pair)
        for logits, label, pair in (
            ([2, 0], 0, "valid"), ([0, 3], 1, "valid"),
            ([2, 0], 0, "miss"), ([1, 0], 1, "miss"),
            ([0, 0], 0, "tie"), ([0, 0], 1, "tie"),
        )
    ]
    metrics = trainer.evaluate_metrics({"post_specialist": rows}, paired=True)
    assert metrics["pair_count"] == 3
    assert metrics["paired_directional_flip_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="one finalize"):
        trainer.evaluate_metrics({"post_specialist": rows[:-1]}, paired=True)


def test_go_requires_every_strict_improvement():
    baseline = {
        "val": {"macro": {"nll": 1.2, "auroc": 0.6}},
        "hardneg_val": {"macro": {"accuracy": 0.5, "auroc": 0.52}, "paired_directional_flip_rate": 0.15},
    }
    adapted = {
        "val": {"macro": {"nll": 0.8, "auroc": 0.7}},
        "hardneg_val": {"macro": {"accuracy": 0.6, "auroc": 0.62}, "paired_directional_flip_rate": 0.25},
    }
    assert trainer.verdict(baseline, adapted, 0.0)[0] == "GO"
    assert trainer.verdict(baseline, adapted, 1e-12)[0] == "DROP"
    for split, fields in (("val", ("nll", "auroc")), ("hardneg_val", ("accuracy", "auroc"))):
        for field in fields:
            before = adapted[split]["macro"][field]
            adapted[split]["macro"][field] = baseline[split]["macro"][field]
            assert trainer.verdict(baseline, adapted, 0.0)[0] == "DROP"
            adapted[split]["macro"][field] = before
    adapted["hardneg_val"]["paired_directional_flip_rate"] = 0.15
    assert trainer.verdict(baseline, adapted, 0.0)[0] == "DROP"


def test_v6_constants():
    assert trainer.RECEIPT == "COLAB-MOBIUS-FLASH-DMLORA-V6-1-1"
    assert trainer.ADAPTER == "dm_lora_v6_1"
    assert trainer.DATASETS["train"][1:] == (
        2937, "c36faa42c90ddc769cc8d5e53c36595f5f3f6781e0515062b0b1b8d21bea6b00")
    assert trainer.DATASETS["val"][1:] == (
        437, "ee9820535f135d078da7b3f2f25584fb650a7f645d4471f5069575fe51677fb1")
    assert trainer.DATASETS["hardneg_val"][1:] == (
        80, "fbba1e69bc262d56264fac8ff1a7a3c2436255af14567baad8254f70cbf7b3a1")


def test_safety_weights_encoded_for_train_only():
    assert trainer.SAFETY_LABEL_WEIGHTS == {
        ("fast_worker_gate", "no"): 1.75, ("post_frontdoor", "escalate"): 1.25,
        ("post_specialist", "reinvestigate"): 1.25,
    }

    class Prompt:
        def state(self, text, listed):
            return SimpleNamespace(lead=(), ids=(1,))

        def questions(self, listed):
            return [(2,) for _ in listed]

    row = {"edge": "post_specialist", "features": {"x": 1}, "labels": {"decision": "reinvestigate"},
           "metadata": {}}
    assert trainer.encode_row(Prompt(), row, weighted=True).label_weights == (1.25,)
    assert trainer.encode_row(Prompt(), row).label_weights == ()
    row["edge"], row["labels"] = "pre_routing", {"route_tier": "uncertain", "thinking_tier": "none"}
    assert trainer.encode_row(Prompt(), row, weighted=True).label_weights == (1.0, 1.0)


def test_synthetic_abstention_generation(data_dir):
    specs = trainer.synthetic_abstention_specs()
    assert specs == trainer.synthetic_abstention_specs()
    assert len(specs["train"]) == 240 and len(specs["val"]) == 60
    assert len(trainer.ABSTENTION_QUESTION["criteria"]) == 5
    assert tuple(trainer.ABSTENTION_QUESTION["criteria"]) == trainer.ABSTENTION_OPTIONS
    for split, unknown in (("train", 120), ("val", 30)):
        labels = [r["label"] for r in specs[split]]
        assert labels.count(4) == unknown
        for index in range(4):
            assert unknown // 4 <= labels.count(index) <= unknown // 4 + 1
    assert not {r["state"] for r in specs["train"]} & {r["state"] for r in specs["val"]}
    trainer.verify_synthetic_disjoint(specs, trainer.verify_datasets(data_dir))
    with pytest.raises(ValueError, match="overlap"):
        trainer.verify_synthetic_disjoint(
            specs, {"x": [{"features": json.loads(specs["val"][0]["state"])}]})


def test_calibration_schema_and_abstention_temperature_separate():
    rows = [trainer.Prediction(np.array([2.0, 0.0, 0.0, 0.0, 0.0]), 0)] * 3 + [
        trainer.Prediction(np.array([2.0, 0.0, 0.0, 0.0, 0.0]), 4)]
    temperature = trainer.fit_temperature(*trainer.prediction_arrays(rows))
    assert 0.25 <= temperature <= 4.0
    heads = ("fast_worker_gate", "post_frontdoor", "post_specialist", "route_tier", "thinking_tier")
    grouped = {head: [trainer.Prediction(np.array([1.0, 0.0]), 0)] * 2 + [
        trainer.Prediction(np.array([0.0, 1.0]), 1)] for head in heads}
    temperatures = trainer.fit_validation_temperatures(grouped)
    assert trainer.SAFETY_LABEL_WEIGHTS.get(("route_tier", "uncertain")) is None
    assert tuple(sorted(temperatures)) == tuple(sorted(heads))
    assert "ure1_abstention" not in temperatures
    assert all(0.25 <= value <= 4.0 for value in temperatures.values())


def test_safety_diagnostics_counts_and_margins():
    safe, unsafe_bad = np.array([3.0, 0.0]), np.array([1.0, 0.0])
    val = {head: [trainer.Prediction(safe, 0), trainer.Prediction(unsafe_bad, 1)]
           for head in trainer.UNSAFE_HEADS}
    hard = {"post_specialist": [trainer.Prediction(unsafe_bad, 1, "a"), trainer.Prediction(safe, 0, "a")]}
    diag = trainer.safety_diagnostics(val, hard)
    assert diag["unsafe_acceptances_val"] == dict.fromkeys(trainer.UNSAFE_HEADS, 1)
    assert diag["hardneg_unsafe_acceptances"] == 1
    margin = diag["recommended_conservative_margins"]["post_frontdoor"]
    assert margin["margin"] == 1.0 and margin["unsafe_after_margin"] == 0


def test_verdict_ceiling_tie():
    def pack(acc, nll, flip=0.25):
        return {"val": {"macro": {"nll": nll, "auroc": 0.7}},
                "hardneg_val": {"macro": {"accuracy": acc, "auroc": 1.0, "nll": nll},
                                "paired_directional_flip_rate": flip}}
    baseline = pack(1.0, 0.5, 0.2)
    baseline["val"]["macro"]["auroc"] = 0.6
    baseline["val"]["macro"]["nll"] = 1.2
    baseline["hardneg_val"]["macro"]["auroc"] = 1.0
    adapted = pack(1.0, 0.3, 0.25)
    adapted["val"]["macro"]["nll"] = 0.8
    assert trainer.verdict(baseline, adapted, 0.0, 0)[0] == "GO"
    assert trainer.verdict(baseline, adapted, 0.0, 1)[0] == "DROP"
    worse = pack(1.0, 0.6, 0.25)
    worse["val"]["macro"]["nll"] = 0.8
    assert trainer.verdict(baseline, worse, 0.0, 0)[0] == "DROP"
    lower = pack(0.9, 0.3, 0.25)
    lower["val"]["macro"]["nll"] = 0.8
    assert trainer.verdict(baseline, lower, 0.0, 0)[0] == "DROP"


def test_fit_abstention_max_p_threshold():
    rng = np.random.default_rng(0)
    confident = np.tile([4.0, 0.0, 0.0, 0.0, 0.0], (30, 1))
    flat = np.tile([0.2, 0.0, 0.1, 0.0, 0.0], (30, 1))
    logits = np.vstack([confident, flat])
    labels = np.array([0] * 30 + [4] * 30)
    tau, accuracy = trainer.fit_abstention_max_p_threshold(logits, labels)
    assert 0.45 <= tau <= 0.95 and accuracy == 1.0
    tau2, _ = trainer.fit_abstention_max_p_threshold(rng.normal(size=(20, 5)), rng.integers(0, 5, 20))
    assert 0.45 <= tau2 <= 0.95


def test_synthetic_multi_domain_disjoint():
    specs = trainer.synthetic_abstention_specs()
    assert set(trainer._TRAIN_DOMAINS).isdisjoint(trainer._VAL_DOMAINS)
    assert len(trainer._DOMAINS) == 6
    for domain in trainer._TRAIN_DOMAINS:
        assert not set(trainer._DOMAINS[domain]["entities"]) & {
            e for d in trainer._VAL_DOMAINS for e in trainer._DOMAINS[d]["entities"]}
    assert len({r["state"] for rows in specs.values() for r in rows}) == 300
