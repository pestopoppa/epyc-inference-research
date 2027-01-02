import hashlib
import json
import sys
import tarfile
from types import ModuleType, SimpleNamespace

import gguf
import pytest
import torch

from scripts.colab_prep import colab_sdpo_lora_stack_27b as pilot


def args_for(tmp_path, *extra):
    return pilot.parse_args(["--out-dir", str(tmp_path / "out"), "--checkpoint-dir", str(tmp_path / "drive"), *extra])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_locked_recipe_and_geometry(tmp_path):
    args = args_for(tmp_path, "--mode", "real", "--resume-smoke")
    assert not args.dry_run
    assert args.skip_vision and args.resume_smoke
    assert args.eval_backend == "auto"
    assert args.guard_max_new_tokens == 1024
    assert args.kl_anchor_weight == .25
    assert pilot.MODEL == "Qwen/Qwen3.8-27B"
    assert pilot.REVISION == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    assert tuple(i for i, kind in enumerate(pilot.LAYER_TYPES) if kind == "full_attention") == tuple(range(3, 64, 4))
    spec = pilot.p12.build_lora_spec(64)
    assert set(spec["layer_ranks"].values()) == {16}
    assert spec["lora_alpha"] == 32
    assert spec["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    shapes = pilot.projection_shapes()
    assert len(shapes) * 2 == 512
    assert "blk.0.attn_q.weight" not in shapes
    assert shapes["blk.3.attn_q.weight"] == (5120, 12288)
    assert shapes["blk.3.attn_output.weight"] == (6144, 5120)
    assert shapes["blk.63.ffn_down.weight"] == (17408, 5120)


@pytest.mark.parametrize("flags", [
    ["--mode", "real"], ["--no-resume-smoke"], ["--kl-anchor-weight", "0"],
    ["--kl-anchor-weight", "nan"], ["--steps", "0"], ["--mode", "real", "--dry-run"],
])
def test_cli_rejects_unsafe_or_incomplete_recipe(flags):
    with pytest.raises(SystemExit) as exc:
        pilot.parse_args(flags)
    assert exc.value.code == 2


def config_for_test():
    return SimpleNamespace(
        model_type="qwen3_5", architectures=[pilot.ARCHITECTURE],
        text_config=SimpleNamespace(hidden_size=5120, num_hidden_layers=64, layer_types=list(pilot.LAYER_TYPES)))


def test_pinned_revision_fallback_and_architecture_validation():
    seen = []

    def info(model, revision):
        seen.append((model, revision))
        return SimpleNamespace(sha=pilot.REVISION)

    config = config_for_test()
    pilot.validate_config(config, SimpleNamespace(model_info=info))
    assert seen == [(pilot.MODEL, pilot.REVISION)]
    config._commit_hash = "0" * 40
    with pytest.raises(ValueError, match="pinned"):
        pilot.validate_config(config)
    config._commit_hash = pilot.REVISION
    config.text_config.layer_types[0] = "full_attention"
    with pytest.raises(ValueError, match="pinned"):
        pilot.validate_config(config)


def test_model_loader_falls_back_to_bf16_cpu_vision(tmp_path, monkeypatch):
    cfg = config_for_test()
    cfg._commit_hash = pilot.REVISION
    visual = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    model = SimpleNamespace(model=SimpleNamespace(visual=visual), parameters=visual.parameters)
    calls = []

    def causal(model_id, **kwargs):
        calls.append(("causal", model_id, kwargs))
        raise ValueError("multimodal config")

    def multimodal(model_id, **kwargs):
        calls.append(("multimodal", model_id, kwargs))
        return model, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

    transformers = ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *args, **kwargs: cfg)
    transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=causal)
    transformers.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=multimodal)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    assert pilot.load_pinned_model(args_for(tmp_path)) is model
    assert [entry[0] for entry in calls] == ["causal", "multimodal"]
    assert all(model_id == pilot.MODEL and kwargs["revision"] == pilot.REVISION and kwargs["dtype"] == torch.bfloat16
               for _, model_id, kwargs in calls)
    assert calls[-1][2]["device_map"] == {"model.visual": "cpu", "model.language_model": 0, "lm_head": 0}
    assert all(p.device.type == "cpu" for p in visual.parameters())


def test_all_fixtures_are_distinct_execution_verified_and_decontaminated():
    train, replay, guards, receipt, checks = pilot.prepare_data()
    assert len(train) >= 48 and len(pilot.HELDOUT) >= 24
    assert len(checks) == len(train) + len(pilot.HELDOUT)
    assert {bug.name for bug in train}.isdisjoint(bug.name for bug in pilot.HELDOUT)
    assert all(not result["passed"] for result in checks.values())
    assert all(receipt["drop_counts"][stage] == 0 for stage in receipt["stages"])
    assert set(replay) == set(pilot.p12.GUARD_SUITES)
    assert all({row["text"] for row in rows}.isdisjoint(guard["text"] for guard in guards)
               for rows in replay.values())


def test_optional_t4_holdout_removes_rendered_training_duplicate(tmp_path):
    path = tmp_path / "T4.jsonl"
    path.write_text(json.dumps({"suite": "T4:dev", "prompt": pilot.TRAIN[0].prompt}) + "\n")
    train, _, _, receipt, _ = pilot.prepare_data(path, dry=True)
    assert pilot.TRAIN[0] not in train
    assert receipt["drop_counts"]["exact_hash"] == 1
    assert receipt["stages"] == ["source_overlap", "exact_hash", "ngram_overlap", "within_split_dedup"]


def test_four_p12_stages_filter_before_training():
    heldout = " ".join(f"held{i}" for i in range(25))
    unique = " ".join(f"train{i}" for i in range(25))
    rows = [{"id": "source", "text": unique, "source": "T4:dev"},
            {"id": "exact", "text": heldout},
            {"id": "near", "text": heldout + " appended tail"},
            {"id": "kept", "text": unique},
            {"id": "duplicate", "text": unique}]
    dec = pilot.p12.run_four_stage_decontamination(rows, [{"text": heldout, "suite": "T4:dev"}])
    assert dec.receipt["retained_ids"] == ["kept"]
    assert list(dec.drop_counts.values()) == [1, 1, 1, 1]


def test_grades_function_and_exact_diff_by_execution():
    bug = pilot.TRAIN[0]
    assert pilot.verify_answer(bug, "</think>\n" + pilot.fenced(bug.source(True)))["passed"]
    assert pilot.verify_answer(bug, pilot.fenced(bug.patch))["passed"]
    git_patch = "diff --git a/solution.py b/solution.py\nindex abc123..def456 100644\n" + bug.patch
    assert pilot.verify_answer(bug, pilot.fenced(git_patch))["passed"]
    bad = pilot.verify_answer(bug, pilot.fenced(bug.source()))
    assert bad == {"passed": False, "reason": "test_failure", "failed_line": 1}
    assert "page_count(21, 10) == 3" in pilot.teacher_text(bug, bad)
    assert "Verified reference diff" not in bug.prompt
    assert pilot.apply_diff(bug.source(), bug.patch) == bug.source(True)
    with pytest.raises(ValueError, match="does not match"):
        pilot.apply_diff(bug.source(), bug.patch.replace("-    return total", "-    return wrong"))


@pytest.mark.parametrize("answer", [
    "The tests pass.",
    "```python\ndef page_count(total, size):\n    return 3\n```\n```python\npass\n```",
    "<think>\n```python\ndef page_count(total, size):\n    return 3\n```",
    "```diff\n@@ -1,2 +1,2 @@\n-incorrect context\n+made up\n```",
])
def test_rejects_missing_ambiguous_and_malformed_patches(answer):
    assert pilot.verify_answer(pilot.TRAIN[0], answer)["reason"] == "invalid_patch"


def test_execution_timeout_and_restricted_imports(monkeypatch, tmp_path):
    bug = pilot.TRAIN[0]
    target = tmp_path / "outside"
    unsafe = f"def page_count(total, size):\n    import os\n    os.mkdir({str(target)!r})\n    return 3"
    assert pilot.verify_answer(bug, pilot.fenced(unsafe))["reason"] == "invalid_source"
    assert not target.exists()
    assert pilot.execute_tests(bug, "from statistics import sys\ndef page_count(total, size): pass")[
        "reason"] == "invalid_source"
    monkeypatch.setattr(pilot, "TEST_TIMEOUT", .2)
    assert pilot.execute_tests(bug, "def page_count(total, size):\n    while True: pass")["reason"] == "timeout"
    assert not pilot.verify_answer(bug, pilot.fenced(bug.source(True)), truncated=True)["passed"]


def test_chunked_jsd_anchor_value_and_grad_match_dense():
    gen = torch.Generator().manual_seed(7)
    hidden = torch.randn(7, 4, generator=gen, requires_grad=True)
    teacher = torch.randn(7, 4, generator=gen, requires_grad=True)
    head = torch.nn.Linear(4, 13, bias=False).requires_grad_(False)
    jsd = pilot.chunked_loss(head, hidden, teacher, pilot.common.sdpo_jsd, grad=True, chunk_size=3)
    kl = pilot.chunked_loss(head, hidden, teacher, pilot.forward_kl, grad=True, chunk_size=2)
    loss = jsd + .25 * kl
    loss.backward()
    gradient = hidden.grad.clone()
    assert teacher.grad is None
    hidden.grad = None
    reference = head(teacher).detach()
    logits = head(hidden)
    p = reference.softmax(-1)
    q = logits.softmax(-1)
    midpoint = (p + q) / 2
    expected = (.5 * (p * (p.log() - midpoint.log()) + q * (q.log() - midpoint.log())).sum(-1)
                + .25 * (p * (p.log() - q.log())).sum(-1)).mean()
    expected.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(hidden.grad, gradient)
    assert not torch.allclose(pilot.forward_kl(logits, reference), pilot.forward_kl(reference, logits))
    assert pilot.forward_kl(logits, logits).abs().max() < 1e-6


def test_pass_at_one_and_four_use_all_draws():
    a, b = pilot.HELDOUT[:2]
    fixed = {"text": pilot.fenced(a.patch), "truncated": False}
    broken = {"text": pilot.fenced(a.patch), "truncated": True}
    other = {"text": pilot.fenced(b.source()), "truncated": False}
    result = pilot.score_bugfixes([a, b], [[fixed, broken, fixed, fixed], [other] * 4])
    assert result["pass_at_1"] == 3 / 8
    assert result["pass_at_4"] == 1 / 2


def _scores(base=(.4, .6), stack=(.5, .7)):
    return {arm: {seed: {"pass_at_1": pair[0], "pass_at_4": pair[1], "guards": {
        suite: {"pass": 20, "total": 20} for suite in pilot.p12.GUARD_SUITES}}
        for seed in pilot.p12.FIXED_SEEDS} for arm, pair in zip(pilot.ARMS, (base, stack), strict=True)}


@pytest.mark.parametrize(("scores", "kld", "smoke", "expected"), [
    (_scores(), .10, True, "GO"),
    (_scores(), .1000001, True, "HOLD_KEEP_BASE"),
    (_scores(), float("nan"), True, "HOLD_KEEP_BASE"),
    (_scores(), .01, False, "HOLD_KEEP_BASE"),
    (_scores(stack=(.4, .6)), .01, True, "DROP"),
    (_scores(stack=(.5, .5)), .01, True, "DROP"),
    (_scores(stack=(.4, .7)), .01, True, "GO"),
])
def test_verdict_gates(scores, kld, smoke, expected):
    assert pilot.retention_and_verdict(scores, kld, {"passed": smoke})[-1] == expected


def test_per_seed_guard_regression_cannot_be_averaged_away():
    scores = _scores()
    scores[pilot.STACK][137]["guards"]["tool_calling"]["pass"] = 19
    metrics, retention, verdict = pilot.retention_and_verdict(scores, .01, {"passed": True})
    assert metrics[pilot.STACK]["pass_at_4"] == .7
    assert verdict == retention["stacked_decision"] == "HOLD_KEEP_BASE"
    assert retention["guards"]["tool_calling@137"]["delta_rate"] == pytest.approx(-.05)


def test_backend_auto_detects_sm_and_vllm(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pilot.importlib.util, "find_spec", lambda name: object())
    args = args_for(tmp_path, "--mode", "real")
    for capability, expected in (((8, 0), "vllm"), ((9, 0), "vllm"), ((10, 0), "pytorch"),
                                 ((12, 0), "pytorch")):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
        assert pilot.select_eval_backend(args) == expected
    args.eval_backend = "vllm"
    assert pilot.select_eval_backend(args) == "vllm"


def test_evaluate_compares_same_prompts_seeds_and_draw_caps(tmp_path, monkeypatch):
    requests = []
    items = pilot.HELDOUT[:1]
    guard_items = pilot.reference.guard_items()[:2]

    def generate(arm, prompts, draws, seed, max_new):
        requests.append((arm, prompts, draws, seed, max_new))
        return [[{"text": "", "tokens": [seed], "truncated": True}] * draws for _ in prompts]

    args = args_for(tmp_path, "--mode", "real", "--guard-max-new-tokens", "1024", "--max-new-tokens", "512")
    monkeypatch.setattr(pilot, "verify_answer", lambda *args: {"passed": False, "reason": "truncated"})
    scores, frozen = pilot.evaluate(SimpleNamespace(prompt=lambda text: text, generate=generate), args, items,
                                    guard_items)
    assert [(arm, draws, seed, cap) for arm, _, draws, seed, cap in requests] == [
        (arm, draws, seed, cap) for arm in pilot.ARMS for seed in (42, 137)
        for draws, cap in ((4, 512), (1, 1024))]
    assert [call[1:] for call in requests[:4]] == [call[1:] for call in requests[4:]]
    assert frozen == {42: [[42], [42]], 137: [[137], [137]]}
    assert scores[pilot.BASE][42]["guards"]["instruction"] == {"pass": 0, "total": 1}


def test_kl_scores_frozen_base_tokens_per_seed():
    calls = []
    guards = pilot.reference.guard_items()[:2]

    def sequence_loss(prompt, teacher, tokens, objective, grad):
        calls.append((prompt, tokens))
        assert prompt == teacher and objective is pilot.forward_kl and not grad
        return float(tokens[0]) / 1000

    engine = SimpleNamespace(prompt=lambda text: [len(text)], sequence_loss=sequence_loss)
    value, detail = pilot.measure_unchanged_kld(engine, guards, {42: [[11], [22]], 137: [[33], [44]]})
    assert value == pytest.approx(.0275)
    assert detail[137][guards[1]["id"]] == .044
    assert len(calls) == 4


def test_auto_fallback_reloads_adapter_and_forced_vllm_raises(tmp_path, monkeypatch):
    peft = ModuleType("peft.utils.save_and_load")
    peft.load_peft_weights = lambda path, device: "weights"
    restored = []

    def restore(model, weights):
        restored.append((model, weights))
        return SimpleNamespace(unexpected_keys=[], missing_keys=[])

    peft.set_peft_model_state_dict = restore
    monkeypatch.setitem(sys.modules, peft.__name__, peft)
    monkeypatch.setattr(pilot, "TorchPilot", lambda args: SimpleNamespace(model="pytorch"))

    def fail(*args):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(pilot, "run_vllm", fail)
    monkeypatch.setattr(pilot, "evaluate", lambda engine, *args: ("scores", "frozen"))
    monkeypatch.setattr(pilot, "measure_unchanged_kld", lambda engine, guards, tokens: (.02, tokens))
    args = args_for(tmp_path, "--mode", "real")
    assert pilot.real_evaluation(args, None, tmp_path, [], "vllm") == (
        "scores", .02, "frozen", "pytorch", "RuntimeError: out of memory")
    assert restored == [("pytorch", "weights")]
    args.eval_backend = "vllm"
    with pytest.raises(RuntimeError, match="out of memory"):
        pilot.real_evaluation(args, None, tmp_path, [], "vllm")


def test_gguf_rejects_unexpected_or_missing_projection(tmp_path):
    engine = pilot.DryPilot(args_for(tmp_path))
    params = dict(engine.params)
    key = next(iter(params))
    value = params.pop(key)
    with pytest.raises(ValueError, match="incomplete"):
        pilot.write_gguf(tmp_path / "missing.gguf", params, engine.shapes)
    params[key.replace(".mlp.gate_proj.", ".self_attn.q_proj.")] = value
    with pytest.raises(ValueError, match="unsupported projection"):
        pilot.write_gguf(tmp_path / "gdn.gguf", params, engine.shapes)


def test_end_to_end_dry_run_resume_and_bundle(tmp_path):
    archive = tmp_path / "artifacts.tar.gz"
    args = args_for(tmp_path, "--dry-run", "--resume-smoke", "--out-tar", str(archive))
    receipt = pilot.run(args)
    assert receipt["verdict"] == "DRY_RUN" and receipt["fixture_verdict"] == "GO"
    assert receipt["fixtures_verified"] == 6 and receipt["eval_draws"] == 4
    assert receipt["unchanged_output_kld"] <= .10
    assert receipt["resume_smoke"] == {
        "passed": True, "checkpoint_steps": 20, "resumed_steps": 10, "final_step": 30,
        "signature": receipt["resume_smoke"]["signature"], "exact_hash_match": True,
        "max_abs_diff": 0.0, "max_abs_diff_tensor": None}
    checkpoint = torch.load(args.checkpoint_dir / "midpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 20
    assert checkpoint["optimizer"]["state"] and checkpoint["scheduler"]
    assert len(receipt["training_curve"]) == 2
    assert all(row["tokens"]["supervised_tokens"] == 3 for row in receipt["training_curve"])
    adapter = args.out_dir / pilot.GGUF_NAME
    reader = gguf.GGUFReader(adapter)
    assert reader.fields["GGUF.version"].contents() == 3
    assert reader.fields["general.architecture"].contents() == "qwen35"
    assert reader.fields["general.type"].contents() == "adapter"
    assert reader.fields["adapter.type"].contents() == "lora"
    assert reader.fields["adapter.lora.alpha"].contents() == 32.
    assert len(reader.tensors) == 32
    names = {t.name for t in reader.tensors}
    assert "blk.0.attn_q.weight.lora_a" not in names
    assert {"blk.0.ffn_gate.weight.lora_b", "blk.3.attn_output.weight.lora_a"} <= names
    assert all(t.tensor_type == gguf.GGMLQuantizationType.F32 for t in reader.tensors)
    assert receipt["adapter"]["sha256"] == digest(adapter)
    for line in (args.out_dir / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        assert digest(args.out_dir / name) == checksum
    with tarfile.open(archive, "r:gz") as tar:
        assert set(tar.getnames()) == {pilot.GGUF_NAME, "receipt.json", "SHA256SUMS"}
        for name in tar.getnames():
            assert tar.extractfile(name).read() == (args.out_dir / name).read_bytes()
    # Drop only the completed replay branch to force an actual rerun from the atomic midpoint.
    (args.checkpoint_dir / "resumed.pt").unlink()
    second = pilot.run(args)
    assert second == receipt
    args.kl_anchor_weight = .5
    with pytest.raises(ValueError, match="protocol mismatch"):
        pilot.run(args)


def test_pytorch_generation_passes_settings_through_generation_config(monkeypatch, tmp_path):
    from contextlib import nullcontext

    seen = []

    def generate(**kwargs):
        assert set(kwargs) == {"input_ids", "attention_mask", "generation_config"}
        config = kwargs["generation_config"]
        assert config.num_return_sequences == 2 and config.max_new_tokens == 4
        assert config.eos_token_id == [9] and config.pad_token_id == 0
        assert config.do_sample and config.use_cache
        seen.append(kwargs["input_ids"].tolist())
        return torch.tensor([[2, 1, 3, 9, 0, 0], [2, 1, 4, 5, 6, 7]])

    monkeypatch.setattr(pilot, "decode_completion", lambda tokenizer, prompt, tokens, ended, eos: str(tokens))
    engine = pilot.TorchPilot.__new__(pilot.TorchPilot)
    engine.args = args_for(tmp_path)
    engine.torch = SimpleNamespace(no_grad=torch.no_grad, manual_seed=lambda seed: None,
                                   tensor=lambda ids, **kwargs: torch.tensor(ids), ones_like=torch.ones_like)
    engine.model = SimpleNamespace(generate=generate, eval=lambda: None, disable_adapter=nullcontext)
    engine.tokenizer, engine.eos, engine.pad = None, [9], 0
    draws = engine.generate(pilot.BASE, [[2, 1]], 2, 42, 4)
    assert seen == [[[2, 1]]]
    assert draws[0][0]["tokens"] == [3, 9] and not draws[0][0]["truncated"]
    assert draws[0][1]["tokens"] == [4, 5, 6, 7] and draws[0][1]["truncated"]


def test_real_step_mixes_verified_feedback_and_both_replay_suites(tmp_path):
    engine = pilot.TorchPilot.__new__(pilot.TorchPilot)
    engine.args = args_for(tmp_path)
    engine.torch = torch
    param = torch.nn.Parameter(torch.tensor(.1))
    engine.params = {"lora": param}
    engine.new_optimizer()
    texts, objectives = [], []

    def prompt(text):
        texts.append(text)
        return [len(text)]

    def sequence_loss(student, teacher, tokens, objective, grad):
        objectives.append((student, teacher, tokens, objective))
        assert grad
        return param.square()

    def generate(arm, prompts, draws, seed, max_new):
        assert arm == pilot.STACK and prompts == [[len(pilot.TRAIN[0].prompt)]] and draws == 1
        return [[{"tokens": [10, 11]}]]

    engine.prompt, engine.sequence_loss = prompt, sequence_loss
    engine.reply = lambda answer: [5, len(answer)]
    engine.generate = generate
    bug = pilot.TRAIN[0]
    replay = {suite: [row for row in pilot.replay_items() if row["suite"] == suite]
              for suite in pilot.p12.GUARD_SUITES}
    result = engine.advance(0, [bug], replay, {bug.name: {"failed_line": 1}}, smoke=False)
    assert "Verified reference diff" in texts[1] and "Verified reference diff" not in texts[0]
    assert [entry[3] for entry in objectives] == [pilot.common.sdpo_jsd, pilot.forward_kl, pilot.forward_kl]
    assert objectives[0][0] != objectives[0][1] and objectives[0][2] == [10, 11]
    assert all(student == teacher for student, teacher, _, _ in objectives[1:])
    assert result["loss"] == pytest.approx(.0125)
    assert result["tokens"]["supervised_tokens"] == 6 and result["tokens"]["masked_tokens"] == 3


def test_resume_parity_reports_max_abs_diff_and_fails_on_divergence():
    base = {"step": 0, "curve": [], "weights": {"a": torch.zeros(3), "b": torch.ones(2)},
            "optimizer": {}, "scheduler": {}}
    same = pilot.resume_parity(base, base, cuda=False)
    assert same["exact_hash_match"] and same["max_abs_diff"] == 0.0
    near = {**base, "weights": {"a": torch.zeros(3), "b": torch.ones(2) + 1e-6}}
    assert not pilot.resume_parity(base, near, cuda=False)["passed"]
    assert pilot.resume_parity(base, near, cuda=True)["passed"]
    far = {**base, "weights": {"a": torch.zeros(3), "b": torch.ones(2) + 1e-3}}
    bad = pilot.resume_parity(base, far, cuda=True)
    assert not bad["passed"] and bad["max_abs_diff_tensor"] == "b" and bad["max_abs_diff"] > 1e-5
