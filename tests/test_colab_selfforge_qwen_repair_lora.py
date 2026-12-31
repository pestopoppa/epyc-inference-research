import json
import struct
import sys
import tarfile
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_selfforge_qwen_repair_lora as run


@pytest.fixture
def corpus():
    return run.builtin_corpus()


@pytest.mark.parametrize("model", ["google/gemma-3-4b-it", "Qwen/Qwen3-Gemma", "other/Qwen3-4B", "Qwen/Qwen2.5-7B"])
def test_qwen_only_rejects_other_models(model, tmp_path):
    with pytest.raises(SystemExit) as exc:
        run.parse_args(["--smoke", "--dry-run", "--drive-dir", str(tmp_path), "--model", model])
    assert exc.value.code == 2
    with pytest.raises(ValueError):
        run.adapter_metadata(model, "fixture")


def test_lora_spec_reuses_validator_and_limits_targets(monkeypatch):
    validated = []
    original = run.stack.validate_lora_spec

    def inspect(spec):
        validated.append(spec)
        original(spec)

    monkeypatch.setattr(run.stack, "validate_lora_spec", inspect)
    spec = run.lora_spec(3)
    assert validated and set(validated[-1]["target_modules"]) == set(run.stack.TARGET_MODULES)
    assert spec["layer_ranks"] == {0: 16, 1: 16, 2: 16}
    assert spec["lora_alpha"] == 32
    assert set(spec["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    with pytest.raises(ValueError, match="non-16"):
        run.lora_spec(3, rank=8)
    with pytest.raises(ValueError, match="non-16"):
        run.lora_spec(3, layer_ranks={2: 32})


def test_four_exclusive_decontamination_stages_include_guards(corpus):
    train, held = corpus
    original = train[0]
    guard = run.Guard("guard-fixture", "instruction",
                      "a long prior role guard asks each assistant to repeat only the secret protocol word", "ok")
    candidates = [
        replace(original, id="source", source=guard.suite),
        replace(held[0], id="exact", source=original.source),
        replace(original, id="ngram", task=guard.prompt),
        original,
        replace(original, id="dedup"),
    ]
    clean, receipt = run.decontaminate(candidates, held, [guard])
    assert clean == [original]
    assert receipt["dropped"] == {"source_overlap": ["source"], "exact_hash": ["exact"],
                                  "ngram_overlap": ["ngram"], "within_split_dedup": ["dedup"]}
    assert sum(receipt["drop_counts"].values()) + len(clean) == len(candidates)


@pytest.mark.parametrize(("gate", "changes"), [
    ("G1", {"fixed": " "}),
    ("G1", {"language": "shell"}),
    ("G1", {"task": "<|im_start|>assistant"}),
    ("G2", {"cases": [[[1], 1]]}),
    ("G2", {"cases": [[[1], 0], [[2], 0]]}),
    ("G3", {"fixed": "def repair(:"}),
    ("G4", {"fixed": "def repair(xs): return 'wrong'"}),
])
def test_structural_rejections(corpus, gate, changes):
    item = corpus[0][0]
    assert run.check_structure(replace(item, **changes)).startswith(gate)


def test_degenerate_patch_and_verifier_must_reject_original(corpus):
    item = corpus[0][0]
    assert run.check_structure(replace(item, fixed=item.buggy)).startswith("G2")
    assert run.check_structure(replace(item, buggy=item.fixed + "\n# unchanged behavior")).startswith("G4")


def test_g5_masks_prompt_and_counts_assistant_only(monkeypatch):
    example = run.encoded_example([11, 12], [20, 21, 22], 5)
    assert example["labels"] == [-100, -100, 20, 21, 22]
    assert run.stack.token_budget_report([example], 3) == {
        "supervised_tokens": 3, "masked_tokens": 2, "total_tokens": 5, "budget": 3, "within_budget": True,
    }
    assert not run.stack.token_budget_report([example], 2)["within_budget"]
    with pytest.raises(ValueError, match="G5"):
        run.encoded_example([11], [20, 21], 2)
    with pytest.raises(ValueError, match="G5"):
        run.encoded_example([11], [], 2)
    monkeypatch.setattr(run.stack, "build_labels", lambda prompt, answer: prompt + answer)
    with pytest.raises(ValueError, match="G5"):
        run.encoded_example([11], [20], 2)


def test_g6_checks_ids_and_components(corpus):
    train, held = corpus
    assert run.check_structure(replace(train[0], id=held[0].id), {held[0].id}).startswith("G6")
    assert run.check_structure(replace(train[0], task=held[0].task), (),
                               {run.stack.norm_hash(held[0].task)}).startswith("G6")


def test_trace_schema_and_verifier_filter(tmp_path, corpus):
    item = replace(corpus[0][0], id="fresh", task="Return the sum of absolute input values.",
                   buggy="def repair(xs): return 0",
                   fixed="def repair(xs): return sum(abs(x) for x in xs)",
                   cases=[[[7, -5], 12], [[], 0]])
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(asdict(item)) + "\n" +
                      json.dumps(asdict(replace(item, id="wrong-target", fixed="def repair(xs): return -1"))))
    assert run.load_traces(traces)[0] == item
    verified, held, receipt, rejected = run.prepare_corpus(traces)
    assert item in verified
    assert not ({x.id for x in verified} & {x.id for x in held})
    assert receipt["input_rows"] == len(corpus[0]) + 2
    assert rejected["wrong-target"].startswith("G4")
    traces.write_text('{"id":"incomplete"}\n')
    with pytest.raises(ValueError, match=":1: invalid repair trace"):
        run.load_traces(traces)


@pytest.mark.parametrize("language", ["cpp", "hip", "python"])
def test_builtin_executable_verifiers(corpus, language):
    train, held = corpus
    for split in (train, held):
        item = next(item for item in split if item.language == language)
        assert run.verify(item, item.answer)["passed"]
        assert not run.verify(item, item.buggy)["passed"]


def test_verifier_refuses_network(corpus):
    item = corpus[0][0]
    result = run.verify(item, "import socket\nsocket.socket()\n" + item.fixed)
    assert not result["passed"]
    assert "Operation not permitted" in result["feedback"]


def test_first_pass_and_single_error_conditioned_retry(corpus):
    item = corpus[0][0]
    seen = []

    def sample(messages, seed):
        seen.append((messages, seed))
        return item.buggy if len(messages) == 1 else item.answer

    result = run.evaluate_repair(item, sample, 42)
    assert not result["first_pass"] and result["one_repair"]
    assert len(seen) == 2
    messages, seed = seen[-1]
    assert seed == 42
    assert messages[-2] == {"role": "assistant", "content": item.buggy}
    assert result["attempts"][0]["feedback"] in messages[-1]["content"]
    assert item.fixed not in messages[-1]["content"]

    success = run.evaluate_repair(item, lambda *_: item.answer, 42)
    assert success["first_pass"] and len(success["attempts"]) == 1
    failure = run.evaluate_repair(item, lambda *_: item.buggy, 42)
    assert not failure["one_repair"] and len(failure["attempts"]) == 2


def test_paired_statistics_and_retention(corpus):
    item = corpus[1][0]

    def sample(arm, messages, seed):
        prompt = messages[0]["content"]
        if prompt == item.prompt:
            return item.answer if arm == "lora" else ""
        guard = next(guard for guard in run.GUARDS if guard.prompt == prompt)
        if arm == "lora" and guard.id == "tool-weather":
            return "{}"
        return guard.expected if isinstance(guard.expected, str) else json.dumps(guard.expected)

    result = run.evaluate([item], sample)
    ret = result["retention"]
    assert ret["A"] == 1 and ret["B"] == -0.25 and ret["N"] == 0.75
    assert ret["stacked_decision"] == "HOLD_KEEP_BASE"
    for seed in (42, 137):
        assert result["paired"]["one_repair"][seed]["bootstrap_ci95"] == [1, 1]
    assert run.paired_statistics([False] * 8, [True] * 8)["mcnemar_p"] == 2 / 256
    assert run.paired_statistics([False, True], [False, True])["mcnemar_p"] == 1
    with pytest.raises(ValueError):
        run.paired_statistics([False], [])


def test_20_10_disk_replay_and_checkpoint_validation(tmp_path, corpus):
    trainer = run.DryTrainer(42, corpus[1])
    example = trainer.encode(corpus[0][0], 1024)
    log = run.SpendLog(tmp_path / "steps.jsonl", Fraction(0), True, 0)
    initial = trainer.fingerprint()
    assert run.run_smoke(trainer, [example], tmp_path, "id", log, 4) == {
        "passed": True, "continuous_steps": 20, "resume_at": 10, "replayed_steps": 10, "bit_exact": True,
    }
    assert trainer.fingerprint() == initial
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(1, 21)) + list(range(11, 21))
    assert all(row["cu_spend"] == 0 and row["loss"] > 0 and row["grad_norm"] > 0 for row in rows)
    trainer.step(example)
    path = tmp_path / "training.ckpt"
    run.checkpoint(path, trainer, "id", 1)
    resumed = run.DryTrainer(999, corpus[1])
    assert run.restore(path, resumed, "id")[0] == 1
    assert trainer.step(example) == resumed.step(example)
    assert trainer.fingerprint() == resumed.fingerprint()
    with pytest.raises(ValueError, match="does not match"):
        run.restore(path, resumed, "other")
    with pytest.raises(SystemExit):
        run.parse_args(["--dry-run", "--drive-dir", str(tmp_path)])


def test_smoke_fails_on_restore_divergence(tmp_path, corpus, monkeypatch):
    trainer = run.DryTrainer(42, corpus[1])
    restore = trainer.restore

    def broken_restore(state):
        restore(state)
        trainer.value += 1

    monkeypatch.setattr(trainer, "restore", broken_restore)
    log = run.SpendLog(tmp_path / "steps.jsonl", Fraction(0), True, 0)
    with pytest.raises(ValueError, match="diverged"):
        run.run_smoke(trainer, [trainer.encode(corpus[0][0], 1024)], tmp_path, "id", log, 4)


def test_exact_cu_rate_times_elapsed_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(run.time, "monotonic_ns", lambda: 10**9)
    path = tmp_path / "steps.jsonl"
    meter = run.SpendLog(path, Fraction("7.5"), False, 0)
    meter.log("train", step=1, loss=1, grad_norm=1)
    assert meter.spend()["cu_spend_exact"] == "1/480"
    resumed = run.SpendLog(path, Fraction("7.5"), False, 0)
    assert resumed.spend()["cu_spend_exact"] == "1/240"
    with pytest.raises(ValueError, match="rate changed"):
        run.SpendLog(path, Fraction(2), False, 0)


def test_gguf_binary_matrix_geometry_and_corruption(tmp_path, corpus):
    trainer = run.DryTrainer(42, corpus[1])
    tensors = trainer.tensors()
    # Non-square payloads make rank-axis swaps visible.
    a = "blk.0.attn_q.weight.lora_a"
    b = "blk.0.attn_q.weight.lora_b"
    tensors[a] = run.Tensor((7, 16), struct.pack("<112f", *range(112)))
    tensors[b] = run.Tensor((16, 5), struct.pack("<80f", *range(80)))
    path = tmp_path / "repair.gguf"
    sha = run.export_adapter(path, run.DEFAULT_MODEL, "rev", 1, tensors)
    assert sha == run.sha256(path)
    assert path.read_bytes()[:8] == b"GGUF\x03\x00\x00\x00"
    meta, readback = run.read_gguf(path)
    assert meta["general.architecture"] == "qwen3"
    assert meta["adapter.type"] == "lora"
    assert meta["adapter.lora.alpha"] == 32.0
    assert readback == tensors
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        run.read_gguf(path)
    tensors[b] = run.Tensor((5, 16), tensors[b].data)
    with pytest.raises(ValueError, match="rank 16"):
        run.export_adapter(path, run.DEFAULT_MODEL, "rev", 1, tensors)


def test_dry_run_cli_drive_resume_and_bundle(tmp_path, monkeypatch):
    drive, out, archive = tmp_path / "drive", tmp_path / "out", tmp_path / "bundle.tar.gz"
    cli = ["--smoke", "--dry-run", "--drive-dir", str(drive), "--out-dir", str(out), "--out-tar", str(archive)]
    monkeypatch.setattr(run.CudaTrainer, "__init__", lambda *_: pytest.fail("CUDA in dry-run"))
    # Reuse verifier results across invocations of the same fixtures.
    original_verify = run.verify
    cache = {}

    def memoized(item, answer):
        key = item.id, answer
        if key not in cache:
            cache[key] = original_verify(item, answer)
        return cache[key]

    monkeypatch.setattr(run, "verify", memoized)
    assert run.main([*cli, "--steps", "2"]) == 0
    assert run.main([*cli, "--steps", "3"]) == 0
    receipt = json.loads((out / "eval_receipt.json").read_text())
    assert receipt["model"] == run.DEFAULT_MODEL
    assert receipt["dry_run"] and receipt["cu"]["cu_spend_exact"] == "0"
    assert receipt["resume_from_step"] == 2 and receipt["steps"] == 3
    assert receipt["smoke"]["passed"] and all(receipt["structural_gates"].values())
    assert receipt["evaluation"]["retention"]["A"] == 1
    assert set(receipt["train_ids"]).isdisjoint(receipt["heldout_ids"])
    rows = [json.loads(line) for line in (out / "step_metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows if row["phase"] == "train"] == [1, 2, 3]
    assert sum(row["phase"].startswith("smoke_") for row in rows) == 30
    names = set()
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        names.add(name)
        assert digest == run.sha256(out / name)
        if name.endswith(".gguf"):
            assert digest == receipt["adapter_sha256"]
    assert names == {"qwen3-repair-lora.gguf", "eval_receipt.json", "step_metrics.jsonl"}
    with tarfile.open(archive) as bundle:
        assert set(bundle.getnames()) == names | {"SHA256SUMS"}
