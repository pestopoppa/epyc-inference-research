"""Numerical, checkpoint, and end-to-end coverage for the Premise-Lift pilot."""

import copy
import itertools
import json
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.colab_prep import colab_premiselift_sdpo_qwen3_4b as pilot  # noqa: E402


def test_premise_credit_formula_padding_fallback_and_bound():
    original = np.array([-1., -2., -3., -4.])
    edited = np.array([-1., -8., -3.2, -4.])
    valid = np.array([True, True, True, False])
    salience = np.log1p(np.abs(edited[valid] - original[valid]))
    mixed = .4 + .6 * np.minimum(salience / (salience.mean() + 1e-6), 2.5)
    weights = pilot.premise_weights(original, edited, valid)
    np.testing.assert_allclose(weights[valid], mixed / mixed.mean(), atol=1e-7)
    assert weights[valid].mean() == pytest.approx(1., abs=1e-7)
    assert weights[3] == 0.
    rounded_edit = original + 1e-6
    rounded_edit[3] = np.nan
    np.testing.assert_array_equal(pilot.premise_weights(original, rounded_edit, valid), [1, 1, 1, 0])
    np.testing.assert_array_equal(pilot.premise_weights(original, edited, np.zeros(4, bool)), np.zeros(4))
    np.testing.assert_array_equal(weights[:3], pilot.premise_weights(original[:3], edited[:3]))
    extreme = pilot.premise_weights(np.zeros(600), np.r_[-1e20, np.zeros(599)])
    assert 2.5 < max(extreme) <= 4.75
    with pytest.raises(ValueError, match="align"):
        pilot.premise_weights(original, edited[:-1])
    with pytest.raises(ValueError, match="nonfinite"):
        pilot.premise_weights(original, [0., 0., 0., float("nan")])


def test_sign_symmetry_and_conditional_reward_neutrality():
    weights = [pilot.premise_weights([-1., -2., -3.][i:], [-3., -2., -9.][i:])
               for i in range(3)]
    means = np.zeros(3)
    for assignment in itertools.product((0, 1), repeat=3):
        advantages = pilot.group_advantages(assignment)
        negated = pilot.group_advantages([1 - value for value in assignment])
        for i, weight in enumerate(weights):
            credit = weight * advantages[i]
            means[i] += credit.mean()
            np.testing.assert_array_equal(credit, -weight * negated[i])
            assert credit.mean() == pytest.approx(advantages[i], abs=2e-7)
    np.testing.assert_allclose(means, 0, atol=1e-7)
    assert pilot.group_advantages([0, 0, 0]) == [0, 0, 0]
    assert pilot.group_advantages([1, 1, 1]) == [0, 0, 0]
    ids = [str(i) for i in range(32)]
    rewards = [pilot.null_reward(49, key) for key in ids]
    assert set(rewards) == {0, 1}
    assert rewards == [pilot.null_reward(49, key) for key in ids]


def test_sdpo_and_signed_residual_gradients():
    torch = pytest.importorskip("torch")
    student = torch.tensor([[.8, .2], [.4, .6]]).log().requires_grad_()
    teacher = torch.tensor([[.6, .4], [.4, .6]]).log().requires_grad_()
    ids = torch.tensor([0, 1])
    old = student.detach()[[0, 1], ids]
    weights = torch.tensor([.4, 1.6])
    pure, stats = pilot.credit_objective(student, teacher, ids, old, weights, 0.)
    assert stats[1].item() == pytest.approx(0., abs=1e-10)
    assert stats[3].item() == 0.
    expected = pilot.incumbent.sdpo_jsd(student, teacher).sum()
    assert pure.item() == pytest.approx(expected.item())
    pure_grad, = torch.autograd.grad(pure, student, retain_graph=True)
    gradients = []
    for sign in (-1, 1):
        loss, _ = pilot.credit_objective(student, teacher, ids, old, weights, float(sign))
        gradient, = torch.autograd.grad(loss, student)
        gradients.append(gradient - pure_grad)
    torch.testing.assert_close(gradients[0], -gradients[1])
    assert gradients[0][1].abs().sum() > gradients[0][0].abs().sum()
    pure.backward()
    assert teacher.grad is None


def test_edited_alignment_and_labels():
    tokens = [33, 99, 55]
    for prompt in ([1], [1, 23, 24, 25, 26]):
        logits_positions = list(range(len(prompt) + len(tokens)))
        aligned = logits_positions[pilot.completion_slice(prompt, tokens)]
        assert [position - len(prompt) + 1 for position in aligned] == [0, 1, 2]
        assert pilot.p12.build_labels(prompt, tokens) == [-100] * len(prompt) + tokens


def test_manifest_real_dimensions_p12_and_template_splits():
    args = SimpleNamespace(n_train=120, n_eval=200, dry_run=True, seed=42)
    manifest = pilot.prepare_manifest(args)
    assert len(manifest["train"]) == 120
    assert len(manifest["perturbed"]) == len(manifest["arithmetic"]) == 200
    assert len(manifest["selection"]) == 20
    assert manifest["decontamination"]["passed"]
    assert set(manifest["decontamination"]["splits"]) == {"training", "arithmetic", "perturbed", "selection"}
    for report in manifest["decontamination"]["splits"].values():
        assert report["stages"] == ["source_overlap", "exact_hash", "ngram_overlap", "within_split_dedup"]
        assert report["retained_rows"] + sum(report["drop_counts"].values()) == report["input_rows"]
    sets = []
    for split in ("train", "perturbed", "selection"):
        pairs = manifest[split]
        for pair in pairs:
            variants = pair["variants"]
            assert variants[pilot.ORIGINAL]["gold"] == variants[pilot.MEANING]["gold"]
            assert variants[pilot.ORIGINAL]["gold"] != variants[pilot.CONFLICT]["gold"]
        hashes = {pilot.p12.norm_hash(row["text"]) for row in pilot.flatten_pairs(pairs)}
        assert len(hashes) == 3 * len(pairs)
        sets.append(hashes)
    assert len(set.union(*sets)) == sum(map(len, sets))
    rows = pilot.eval_plan(manifest)
    assert len(rows) == 800
    assert not any(key.startswith("selection") for key in rows)


def test_four_p12_stages_remove_expected_cases():
    held = [{"text": "one two three four five six", "source": "reserved"}]
    rows = [
        {"id": 0, "source": "reserved", "text": "arbitrary"},
        {"id": 1, "text": "ONE two Three four five six!"},
        {"id": 2, "text": "one two three four new text"},
        {"id": 3, "text": "wholly independent clean phrase"},
        {"id": 4, "text": "wholly independent clean phrase"},
    ]
    report = pilot.p12.run_four_stage_decontamination(rows, held, heldout_suites={"reserved"}, k=2)
    assert report.retained == [rows[3]]
    assert list(report.dropped.values()) == [[0], [1], [2], [4]]


def test_namespaced_gsm_loader_and_revision_resolution(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"question": "Count four apples.", "answer": "Reasoning\n#### 4"}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    assert pilot.gsm_rows(1, 42, False)[0]["gold"] == "4"
    assert calls == [(("openai/gsm8k", "main"), {"split": "test"})]

    def model_info(model, revision):
        assert (model, revision) == (pilot.MODEL, "main")
        return SimpleNamespace(sha=pilot.REVISION)

    api = SimpleNamespace(model_info=model_info)
    assert pilot.resolve_revision(SimpleNamespace(), "main", api) == pilot.REVISION
    assert pilot.resolve_revision(SimpleNamespace(_commit_hash=pilot.REVISION), "unused") == pilot.REVISION
    with pytest.raises(ValueError, match="pin"):
        pilot.resolve_revision(SimpleNamespace(_commit_hash="main"), "main", api)


def test_generation_uses_generation_config_and_preserves_eos_boundaries(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(GenerationConfig=SimpleNamespace))
    trainer = pilot.GPUTrainer.__new__(pilot.GPUTrainer)
    trainer.torch = SimpleNamespace(manual_seed=torch.manual_seed, no_grad=torch.no_grad,
                                    tensor=lambda value, device: torch.tensor(value))
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.inner = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[7, 8]))

    def generate(**kwargs):
        assert set(kwargs) == {"input_ids", "attention_mask", "generation_config"}
        assert kwargs["attention_mask"].tolist() == [[0, 1], [1, 1]]
        config = kwargs["generation_config"]
        assert config.num_return_sequences == 1
        assert config.max_new_tokens == 2
        assert config.do_sample and config.use_cache
        assert (config.temperature, config.top_p, config.top_k) == (.7, .95, 0)
        return SimpleNamespace(sequences=torch.tensor([[0, 1, 8, 0], [2, 3, 5, 6]]))

    trainer.model = SimpleNamespace(generate=generate, eval=lambda: None, disable_adapter=nullcontext)
    assert trainer.generate([[1], [2, 3]], 1, 5, 2, frozen=True) == [
        [{"tokens": [8], "truncated": False}], [{"tokens": [5, 6], "truncated": True}]]


def test_smoke_exact_boundary_resume_and_fails_closed(tmp_path):
    def initial():
        return {"step": 0, "weight": 0, "momentum": 0}

    def advance(state):
        state["momentum"] += state["step"]
        state["weight"] += state["momentum"]
        state["step"] += 1

    def save(name, value):
        pilot.save_json(tmp_path / name, value)

    def load(name):
        path = tmp_path / name
        return pilot.read_json(path) if path.is_file() else None

    calls = 0

    def interrupt():
        nonlocal calls
        calls += 1
        if calls == 23:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        pilot.resume_smoke(advance, initial, save, load, interrupt)
    assert load("midpoint")["step"] == 20
    receipt = pilot.resume_smoke(advance, initial, save, load, lambda: None)
    assert receipt["passed"] and receipt["resumed_steps"] == 10
    assert load("continuous") == load("resumed")
    corrupted = load("resumed")
    corrupted["momentum"] += 1
    save("resumed", corrupted)
    with pytest.raises(RuntimeError, match="parity"):
        pilot.resume_smoke(advance, initial, save, load, lambda: None)


def test_guard_scoring_and_per_seed_retention_kld_hold():
    tool = next(row for row in pilot.guard_items() if row["suite"] == "tool_calling")
    response = f"<tool_call>{json.dumps(tool['gold'])}</tool_call>"
    assert pilot.guard_pass(tool, f"<think>thinking</think>\n{response}", False)
    assert not pilot.guard_pass(tool, response, True)
    assert not pilot.guard_pass(tool, response + response, False)
    assert not pilot.guard_pass(tool, response.replace('"limit": 1', '"limit": true'), False)
    assert not pilot.guard_pass(tool, response.replace('"limit": 1', '"limit": 2, "limit": 1'), False)
    base = {str(seed): {"guards": {suite: {"pass": 20, "total": 20} for suite in pilot.p12.GUARD_SUITES},
                        "unchanged_output_kld": dict.fromkeys(pilot.p12.GUARD_SUITES, 0.)}
            for seed in pilot.p12.FIXED_SEEDS}
    scores = {pilot.BASE: {"per_seed_target": {"42": .3, "137": .4}},
              "candidate": {"per_seed_target": {"42": .4, "137": .5}}}
    candidate = copy.deepcopy(base)
    assert pilot.gate_retention(scores, base, candidate)["decision"] == "PROMOTE_STACK"
    candidate["137"]["guards"]["instruction"]["pass"] = 19
    verdict = pilot.gate_retention(scores, base, candidate)
    assert verdict["decision"] == "HOLD_KEEP_BASE"
    assert verdict["A"] == pytest.approx(.1)
    assert verdict["B"] < 0 and verdict["N"] < verdict["A"]
    candidate = copy.deepcopy(base)
    candidate["42"]["unchanged_output_kld"]["tool_calling"] = .11
    assert pilot.gate_retention(scores, base, candidate)["decision"] == "HOLD_KEEP_BASE"


def test_pass_metrics_and_promotion_rules():
    assert pilot.incumbent.pass_at_k(10, 2, 8) == pytest.approx(44 / 45)
    assert pilot.incumbent.pass_at_k(8, 0, 8) == 0.
    assert pilot.incumbent.paired_bootstrap_ci([.5, .5], [.2, .2])["ci_lo"] == pytest.approx(.3)
    retention = {arm: {"decision": "PROMOTE_STACK"} for arm in pilot.ARMS}
    comparisons = {f"{pilot.LIFT}_vs_{arm}": {"pass_at_8": {"ci_lo": -.01},
                                            "conflict_premise_acc": {"ci_lo": .02}}
                   for arm in (pilot.SDPO, pilot.NULL, pilot.CONTROL)}
    assert pilot.recipe_decision(True, retention, comparisons) == "PROMOTE_SDPO_PREMISELIFT"
    comparisons[f"{pilot.LIFT}_vs_{pilot.NULL}"]["conflict_premise_acc"]["ci_lo"] = 0.
    assert pilot.recipe_decision(True, retention, comparisons) == "KEEP_SDPO_LAM1"
    retention[pilot.LIFT]["decision"] = "HOLD_KEEP_BASE"
    assert pilot.recipe_decision(True, retention, comparisons) == "HOLD_KEEP_BASE"
    assert pilot.recipe_decision(False, {}, {}) == "HOLD_KEEP_BASE"


def test_gguf_uniform_spec_validation_and_bf16_conversion(tmp_path):
    torch = pytest.importorskip("torch")
    weights = pilot.dry_weights({"weight": .1}, pilot.LIFT, 42)
    converted = {key: torch.as_tensor(value, dtype=torch.bfloat16) for key, value in weights.items()}
    path = tmp_path / "test.gguf"
    info = pilot.write_gguf(path, converted, 1)
    assert info == {"sha256": pilot.sha256_file(path), "version": 3, "tensors": 14, "dtype": "F32"}
    reader = gguf.GGUFReader(path)
    assert float(reader.fields["adapter.lora.alpha"].parts[-1][0]) == 32.
    assert all(t.data.dtype == np.float32 for t in reader.tensors)
    np.testing.assert_array_equal(next(t.data for t in reader.tensors if "attn_q.weight.lora_a" in t.name),
                                  converted["model.layers.0.self_attn.q_proj.lora_A.weight"].float().numpy())
    key = next(iter(converted))
    converted[key] = converted[key][:8]
    with pytest.raises(ValueError, match="invalid rank"):
        pilot.write_gguf(path, converted, 1)
    assert info["sha256"] == pilot.sha256_file(path)


def test_dry_workflow_all_arms_receipts_and_archive(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "all.tar.gz"
    assert pilot.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(archive),
                       "--eval-draws", "10"]) == 0
    receipt = pilot.read_json(out / "receipt.json")
    assert receipt["status"] == "complete"
    assert not receipt["decision_applicable"]
    assert receipt["completed_arms"] == list(pilot.ARMS)
    assert receipt["compute"]["gpu_seconds"] == 0. and receipt["compute"]["cu"] == "0"
    assert receipt["model_commit_sha"] is None
    assert set(receipt["p12_retention"]) == set(pilot.ARMS)
    assert set(receipt["resume_smoke"]) == set(pilot.ARMS) - {pilot.BASE}
    assert all(row["checkpoint_steps"] == 20 and row["resumed_steps"] == 10
               for row in receipt["resume_smoke"].values())
    assert len(receipt["paired_bootstrap"]) == 3
    assert all(set(pilot.ARM_METRICS) <= set(arm) for arm in receipt["arm_metrics"].values())
    counts = pilot.read_json(out / pilot.COUNTS)
    training = counts["training"][pilot.LIFT]
    assert training[0]["sign_symmetric"]
    assert training[0]["credit"][pilot.MEANING] == 0.
    assert training[0]["credit"][pilot.CONFLICT] > 0.
    assert all(step["tokens"]["within_budget"] for step in training)
    assert len({tuple(step[0]["replay"]) for step in counts["training"].values()}) == 1
    assert sorted(p.name for p in out.glob("*.gguf")) == sorted(f"{arm}.gguf" for arm in pilot.EXPORT_ARMS)
    lines = (out / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        checksum, name = line.split("  ", 1)
        assert pilot.sha256_file(out / name) == checksum
    with tarfile.open(archive, "r:gz") as tar:
        assert set(tar.getnames()) == {line.split("  ", 1)[1] for line in lines} | {"SHA256SUMS"}
    before = counts
    pilot.main(["--dry-run", "--out-dir", str(out), "--eval-draws", "10"])
    assert pilot.read_json(out / pilot.COUNTS) == before


def test_only_arms_merge_replay_mismatch_and_corruption(tmp_path):
    out_a, out_b, merged = (tmp_path / name for name in ("a", "b", "merged"))
    checkpoint = tmp_path / "drive"
    for out, arms in ((out_a, "base,sdpo_lam1"),
                      (out_b, "sdpo_premiselift,random_reward_null,premise_control_meaning_vs_conflict")):
        pilot.main(["--dry-run", "--out-dir", str(out), "--checkpoint-dir", str(checkpoint),
                    "--only-arms", arms])
        assert pilot.read_json(out / "receipt.json")["status"] == "partial"
    paths = [str(out / pilot.COUNTS) for out in (out_a, out_b)]
    pilot.main(["--merge-counts", *paths, "--out-dir", str(merged)])
    receipt = pilot.read_json(merged / "receipt.json")
    assert receipt["status"] == "complete"
    assert len(receipt["compute"]["sessions"]) == 2
    a, b = [pilot.read_json(Path(path)) for path in paths]
    altered = copy.deepcopy(b)
    altered["training"][pilot.LIFT][0]["replay"] = ["different"]
    with pytest.raises(ValueError, match="identical frozen replay"):
        pilot.merge_stores(copy.deepcopy(a), altered)
    altered = copy.deepcopy(b)
    key = next(iter(altered["counts"][pilot.LIFT]))
    altered["counts"][pilot.LIFT][key]["correct"] = 99
    with pytest.raises(ValueError, match="invalid counts"):
        pilot.merge_stores(copy.deepcopy(a), altered)
    (out_b / f"{pilot.LIFT}.gguf").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="corrupt artifact"):
        pilot.main(["--merge-counts", *paths, "--out-dir", str(tmp_path / "corrupt")])


def test_mandatory_live_gate_and_timeout_checkpoint(tmp_path):
    with pytest.raises(SystemExit) as exc:
        pilot.main(["--mode", "real", "--checkpoint-dir", str(tmp_path)])
    assert exc.value.code == 2
    out = tmp_path / "out"
    pilot.main(["--dry-run", "--max-runtime-sec", "0.000001", "--out-dir", str(out)])
    assert pilot.read_json(out / "receipt.json")["status"] == "partial_time_limit"
    pilot.main(["--dry-run", "--out-dir", str(out)])
    assert pilot.read_json(out / "receipt.json")["status"] == "complete"


@pytest.mark.parametrize(("mode", "caps"), [
    (["--dry-run"], (64, 64, 64)),
    (["--mode", "real", "--resume-smoke"], (1536, 1024, 1024)),
])
def test_token_caps_and_eval_backend_cli(tmp_path, monkeypatch, mode, caps):
    seen = []

    def run(args):
        seen.append((args.max_new_tokens, args.guard_max_new_tokens,
                     args.replay_max_new_tokens, args.eval_backend))
        return {"status": "complete", "recipe_decision": "HOLD"}

    monkeypatch.setattr(pilot, "run", run)
    argv = [*mode, "--checkpoint-dir", str(tmp_path)]
    assert pilot.main(argv) == 0
    assert pilot.main([*argv, "--max-new-tokens", "200", "--guard-max-new-tokens", "100",
                       "--replay-max-new-tokens", "80", "--eval-backend", "vllm"]) == 0
    assert seen == [(*caps, "auto"), (200, 100, 80, "vllm")]
    for flag in ("--max-new-tokens", "--guard-max-new-tokens", "--replay-max-new-tokens"):
        with pytest.raises(SystemExit):
            pilot.main([*argv, flag, "0"])
    with pytest.raises(SystemExit):
        pilot.main([*argv, "--eval-backend", "invalid"])


def test_auto_backend_hardware_and_import_fallback(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=lambda device: (8, 0))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    args = SimpleNamespace(dry_run=False, eval_backend="auto")
    assert pilot.select_eval_backend(args) == "vllm"
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert pilot.select_eval_backend(args) == "pytorch"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    cuda.get_device_capability = lambda device: (9, 0)
    assert pilot.select_eval_backend(args) == "vllm"
    cuda.get_device_capability = lambda device: (10, 0)
    assert pilot.select_eval_backend(args) == "pytorch"
    args.eval_backend = "vllm"
    assert pilot.select_eval_backend(args) == "vllm"
    args.dry_run = True
    assert pilot.select_eval_backend(args) == "pytorch"


def test_replay_batches_are_shared_and_capped(tmp_path):
    trainer = pilot.GPUTrainer.__new__(pilot.GPUTrainer)
    trainer.work = tmp_path
    trainer.protocol = {"revision": pilot.REVISION, "group_size": 4, "batch_items": 4,
                        "seed": 42, "max_new_tokens": 1536, "replay_max_new_tokens": 1024}
    trainer.prompt = lambda text: [int(text)]
    trainer.decode = lambda *_: r"\boxed{4}"
    calls = []

    def generate(prompts, draws, seed, max_new, **kwargs):
        assert kwargs == {"frozen": True, "replay": True}
        calls.append((len(prompts), draws, max_new))
        return [[{"tokens": [4], "truncated": False, "logprobs": [-.1], "entropy": [.25]}]
                * draws for _ in prompts]

    trainer.generate = generate
    items = [{"variants": {pilot.ORIGINAL: {"text": str(i), "gold": "4"}}} for i in range(4)]
    steps = [trainer.replay_group(items, step, False) for step in range(16)]
    for _ in pilot.ARMS[2:]:
        assert [trainer.replay_group(items, step, False) for step in range(16)] == steps
    trainer.replay_group(items[:1], -1, True)
    assert calls == [(4, 4, 1024)] * 16 + [(1, 4, 64)]
    assert len({entry["rollout"]["digest"] for step in steps for group in step for entry in group}) == 256
    assert len(list((tmp_path / "replay").glob("*.json"))) == 17


def test_vllm_phases_batch_all_arms_and_resume_exact_kld(tmp_path, monkeypatch):
    args = SimpleNamespace(max_new_tokens=1536, guard_max_new_tokens=1024, eval_draws=8)
    guards = pilot.guard_items()
    manifest = {"train": [], "guards": guards}
    plan = {
        f"{suite}-{i}:{variant}": {"id": f"{suite}-{i}", "suite": suite, "variant": variant,
                                   "text": "Question", "gold": "4"}
        for suite, variants in (("arithmetic", (pilot.ORIGINAL,)), ("perturbed", pilot.VARIANTS))
        for variant in variants for i in range(64)
    }
    protocol = {"revision": pilot.REVISION, "eval_backend": "vllm", "eval_plan": plan,
                "eval_draws": 8, "steps": 1}
    store = pilot.new_store(protocol)
    events, requests, calls = [], [], []
    texts = {1: "Question", 2: "</think>\n\\boxed{4}", 4: "<think>Still reasoning"}
    guard_tokens = {}
    for i, item in enumerate(guards, 10):
        texts[i] = item["text"]
        gold = item["gold"]
        texts[i + 100] = ("</think>" + (gold if isinstance(gold, str)
                                       else f"<tool_call>{json.dumps(gold)}</tool_call>"))
        guard_tokens[i] = i + 100
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
        encode=lambda text, **kwargs: [next((k for k, v in texts.items() if v == text), 1)],
        decode=lambda ids, **kwargs: "".join(texts.get(i, "<eos>") for i in ids),
        eos_token_id=0, pad_token_id=3,
    )

    class LLM:
        def __init__(self, **kwargs):
            events.append("vllm")
            assert kwargs == {"model": pilot.MODEL, "revision": pilot.REVISION, "dtype": "bfloat16",
                              "max_model_len": 3072, "max_num_seqs": 256, "gpu_memory_utilization": .85,
                              "enable_lora": True, "max_lora_rank": 16, "enforce_eager": False}

        def get_tokenizer(self):
            return tokenizer

        def generate(self, inputs, params, *, lora_request, use_tqdm):
            assert not use_tqdm and len(params) == len(inputs)
            assert all(not p.detokenize and p.temperature == .7 and p.top_p == .95 for p in params)
            assert [p.seed for p in params] == list(range(params[0].seed, params[0].seed + len(params)))
            requests.append(lora_request)
            calls.append((len(inputs), params[0].n, params[0].max_tokens, params[0].seed))
            return [SimpleNamespace(outputs=[
                SimpleNamespace(index=j, token_ids=[4] if j == 3 else [guard_tokens.get(ids[0], 2), 0],
                                finish_reason="length" if j == 3 else "stop", stop_reason=None)
                for j in reversed(range(p.n))])
                for row, p in zip(inputs, params, strict=True) for ids in [row["prompt_token_ids"]]]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *args: args))

    def save_adapter(path):
        path.mkdir(parents=True)
        (path / "adapter_config.json").touch()
        (path / "adapter_model.safetensors").touch()

    class Trainer:
        def __init__(self, *_):
            events.append("pytorch")
            self.model = SimpleNamespace(save_pretrained=save_adapter)

        def train(self, arm, items, smoke):
            events.append(arm)
            smoke[arm] = {"passed": True}
            return {"curve": [{"replay": ["shared"]}],
                    "weights": pilot.dry_weights({"weight": .1}, arm, 42)}

        def prompt(self, text, guard):
            assert guard
            return pilot.chat_tokens(tokenizer, text, guard=guard)

        def unchanged_kld(self, prompt, tokens):
            assert tokens == [guard_tokens[prompt[0]], 0]
            return .01

    cuda = SimpleNamespace(empty_cache=lambda: events.append("free"), get_device_capability=lambda _: (8, 0))
    session = SimpleNamespace(torch=SimpleNamespace(cuda=cuda), check=lambda: None,
                              gpu=lambda **kwargs: nullcontext(), save=lambda: None)
    monkeypatch.setattr(pilot, "GPUTrainer", Trainer)
    monkeypatch.setitem(sys.modules, "peft.utils.save_and_load", SimpleNamespace(
        load_peft_weights=lambda path, device: Path(path).name,
        set_peft_model_state_dict=lambda model, weights: events.append(f"kld:{weights}"),
    ))
    measure_kld = pilot.measure_guard_kld

    def timeout(*_):
        raise pilot.incumbent.TimeLimit

    monkeypatch.setattr(pilot, "measure_guard_kld", timeout)
    with pytest.raises(pilot.incumbent.TimeLimit):
        pilot.run_vllm_phases(args, pilot.ARMS, manifest, protocol, 1, tmp_path, store, session)
    assert events == ["pytorch", *pilot.ARMS[1:], "free", "vllm", "free",
                      "pytorch", f"kld:{pilot.SDPO}", "free"]
    assert len(calls) == 35
    assert [call[:3] for call in calls[:7]] == [(64, 4, 1536)] * 2 + [(64, 1, 1536)] * 3 + [(40, 1, 1024)] * 2
    assert len({call[3] for call in calls[2:5]}) == 1
    assert requests == [None] * 7 + [
        (arm, i, str(tmp_path / "adapters" / arm))
        for i, arm in enumerate(pilot.ARMS[1:], 1) for _ in range(7)]
    assert all(row["first"] and row["correct"] == 6 and row["truncated"] == 2
               for key, row in store["counts"][pilot.BASE].items()
               if key.startswith("arithmetic"))
    assert all(pilot.guards_complete(store, arm) == (arm == pilot.BASE) for arm in pilot.ARMS)

    resume = pilot.new_store(protocol)
    pilot.merge_stores(resume, store)
    monkeypatch.setattr(pilot, "measure_guard_kld", measure_kld)
    events.clear()
    pilot.run_vllm_phases(args, pilot.ARMS[1:], manifest, protocol, 1, tmp_path, resume, session)
    assert events == ["pytorch", *(f"kld:{arm}" for arm in pilot.ARMS[1:]), "free"]
    assert len(calls) == 35
    assert all(pilot.arm_complete(resume, arm) for arm in pilot.ARMS)
    assert all(row["guards"]["tool_calling"] == {"pass": 20, "total": 20}
               and row["unchanged_output_kld"]["tool_calling"] == .01
               for row in resume["guards"][pilot.CONTROL].values())
    pilot.copy_files(resume, tmp_path, tmp_path / "out")
    assert (tmp_path / "out" / f"{pilot.CONTROL}.gguf").is_file()
