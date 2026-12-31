import importlib.util
import io
import json
import struct
import sys
import tarfile
from dataclasses import asdict, replace
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
          / "colab_learner1_memory_writer_lora.py")
spec = importlib.util.spec_from_file_location("learner1", SCRIPT)
learner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = learner
spec.loader.exec_module(learner)


@pytest.mark.parametrize("kind, metric", [
    ("drop", "reference_coverage"),
    ("invent", "factual_support"),
    ("swap_people", "entity_grounding"),
    ("hedge", "specificity"),
])
def test_mutations_lower_the_expected_metric(kind, metric):
    episodes = learner.builtin_episodes()
    assert len(episodes) >= 24
    assert len({episode.source_id for episode in episodes}) == len(episodes)
    for episode in episodes:
        reference = learner.score_writes(episode, episode.reference)
        mutant = learner.score_writes(episode, learner.mutate(episode.reference, kind))
        assert reference["composite_score"] == 1
        assert mutant["composite_score"] < reference["composite_score"]
        assert mutant[metric] < reference[metric]


def test_gate_receipt_and_tamper_detection(tmp_path):
    path = learner.run_mutation_gate(learner.builtin_episodes(), tmp_path)
    originals = path.read_bytes()
    receipt = learner.verify_mutation_receipt(path)
    assert receipt["gate_pass"] is True
    assert receipt["cu_spent"] == 0
    assert set(receipt["classes"]) == set(learner.MUTATIONS)
    for stats in receipt["classes"].values():
        assert stats["mean_delta"] < 0
        assert stats["win_rate"] == 1
        assert stats["p_value"] == 2 ** -receipt["eligible_episodes"]
    assert learner.run_mutation_gate(learner.builtin_episodes(), tmp_path).read_bytes() == originals
    path.write_bytes(originals + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        learner.verify_mutation_receipt(path)
    receipt["classes"]["drop"]["p_value"] = 0.0
    learner.write_json(path, receipt)
    learner.write_sums(tmp_path, [path])
    with pytest.raises(ValueError, match="Invalid mutation statistics"):
        learner.verify_mutation_receipt(path)


@pytest.mark.parametrize("wins, losses, ties, accepted", [
    (19, 0, 1, True), (18, 0, 2, False), (6, 0, 0, False), (7, 0, 0, True),
])
def test_exact_sign_and_win_rate_thresholds(wins, losses, ties, accepted):
    stats = learner.sign_stats(wins, losses, ties, -0.1)
    assert learner.class_pass(stats) is accepted
    assert learner.sign_stats(7, 1, 0, -0.1)["p_value"] == 9 / 256
    assert not learner.class_pass(dict(stats, mean_delta=0.0))


def test_training_refuses_failed_gate_on_both_paths(tmp_path, monkeypatch, capsys):
    mutate = learner.mutate
    monkeypatch.setattr(learner, "mutate",
                        lambda ref, kind: ref if kind == "hedge" else mutate(ref, kind))
    monkeypatch.setattr(learner, "train_cuda", lambda *a: pytest.fail("CUDA reached after failed gate"))
    out = ["--out-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as auto:
        learner.main(out)
    assert auto.value.code == 1
    receipt = tmp_path / "pre_spend" / learner.RECEIPT
    assert learner.verify_sum(receipt)
    assert json.loads(receipt.read_text())["gate_pass"] is False
    with pytest.raises(SystemExit) as supplied:
        learner.main(out + ["--mutation-receipt", str(receipt)])
    assert supplied.value.code == 1
    assert "Pre-spend mutation gate refused training" in capsys.readouterr().err


def test_dry_run_and_gate_only_use_no_training_runtime(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(learner, "train_cuda", lambda *a: pytest.fail("CUDA reached"))
    assert learner.main(["--mutation-gate-only", "--out-dir", str(tmp_path)]) == 0
    assert "0.00 CU" in capsys.readouterr().out
    assert learner.main(["--dry-run", "--mutation-receipt", str(tmp_path / learner.RECEIPT)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["train_episodes"] == 20
    assert result["held_out_episodes"] == 10
    assert result["rank"] == 16
    assert len(result["target_modules"]) == 4


def test_decontamination_counts_are_exclusive():
    held, clean, *_ = learner.builtin_episodes()
    same_source = replace(clean, source_id=held.source_id)
    exact = replace(
        held, source_id="exact",
        turns=tuple(replace(turn, text=turn.text.upper() + "!!") for turn in held.turns),
    )
    approximate = replace(
        held, source_id="near",
        turns=(*held.turns, learner.Write("Jon", "I will text the studio first.")),
        reference=(held.reference[0],),
    )
    duplicates = replace(clean, id="clean-copy", source_id="different-source")
    kept, counts = learner.decontaminate(
        [same_source, exact, approximate, clean, duplicates], [held],
    )
    assert kept == [clean]
    assert counts == {"source": 1, "exact_hash": 1, "five_gram": 1, "internal_dedup": 1}


def test_gate_does_not_count_correlated_sessions_as_independent(tmp_path):
    first = learner.builtin_episodes()[0]
    copies = [replace(first, id=str(index)) for index in range(24)]
    receipt = learner.run_mutation_gate(copies, tmp_path)
    result = json.loads(receipt.read_text())
    assert result["eligible_episodes"] == 1
    assert result["gate_pass"] is False


@pytest.mark.parametrize("archive", [False, True])
def test_native_locomo_json_and_archive(tmp_path, archive):
    rows = [{"sample_id": f"conv-{i}", "conversation": {
        "speaker_a": "A", "speaker_b": "B",
        "session_1_date_time": "1 January",
        "session_1": [{"speaker": "A", "text": "My bike is parked at the library."},
                      {"speaker": "B", "text": "I take the express train on Tuesday."}],
    }} for i in range(8)]
    data = json.dumps(rows).encode()
    if archive:
        path = tmp_path / "data.tar.gz"
        with tarfile.open(path, "w:gz") as stream:
            member = tarfile.TarInfo("nested/locomo10.json")
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    else:
        path = tmp_path / "data.json"
        path.write_bytes(data)
    episodes = learner.load_episodes(path)
    assert episodes[0].id == "conv-0/session_1"
    assert episodes[0].turns == episodes[0].reference
    receipt = learner.run_mutation_gate(episodes, tmp_path)
    assert learner.verify_mutation_receipt(receipt)["eligible_episodes"] == 8


def test_metrics_handle_redundant_unsupported_empty_and_malformed_writes():
    episode = learner.builtin_episodes()[0]
    known, fresh = episode.reference
    episode = replace(episode, memory=(known,))
    invented = learner.Write(known.speaker, "I bought a private submarine.")
    output = json.dumps([asdict(write) for write in (known, fresh, fresh, invented)])
    metrics = learner.evaluate_writes([episode], [output])
    assert metrics["factual_support"] == 0.75
    assert metrics["redundant_write_rate"] == 0.5
    assert metrics["composite_score"] < 1
    assert learner.evaluate_writes([episode], [learner.response(episode)])["composite_score"] == 1
    for invalid in ("[]", "not JSON", '[{"speaker": "Mira", "text": 12}]'):
        score = learner.evaluate_writes([episode], [invalid])
        assert score["factual_support"] == 0
        assert score["composite_score"] == 0
        assert score["valid_format"] == (invalid == "[]")


def test_assistant_only_accounting_and_context_limit():
    class Tokenizer:
        eos_token_id = 9

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return [2, 3]

    ids, labels = learner.encode_example(Tokenizer(), [6, 7], "answer", max_length=5)
    assert ids == [6, 7, 2, 3, 9]
    assert labels == [-100, -100, 2, 3, 9]
    with pytest.raises(ValueError, match="max-length"):
        learner.encode_example(Tokenizer(), [6, 7], "answer", max_length=4)


@pytest.mark.parametrize("drift", [False, True])
def test_20_10_smoke_and_drive_resume(tmp_path, drift):
    drive = tmp_path / "drive" / "checkpoint"
    cursor = []
    calls = []

    def reset():
        cursor.clear()

    def run(steps, path, resume):
        calls.append((steps, resume))
        if resume:
            saved = learner.check_checkpoint(json.loads(path.read_text()), "test-run")
            assert saved["step"] == 10
            cursor[:] = saved["losses"]
            if drift:
                cursor[-1] += 1
        cursor.extend(range(len(cursor), steps))
        result = {"losses": list(cursor), "assistant_tokens": steps * 2}
        if path:
            learner.save_checkpoint(
                path, {**result, "run_id": "test-run", "step": steps},
                lambda state, stream: stream.write(json.dumps(state).encode()),
            )
        return result

    receipt = learner.smoke_gate(run, lambda: tuple(cursor), reset, drive)
    assert receipt == {"gate_pass": not drift, "uninterrupted_steps": 20,
                       "resume_step": 10, "assistant_tokens": 40}
    assert calls == [(20, False), (10, False), (20, True)]
    saved = json.loads(drive.read_text())
    assert saved["step"] == 20
    with pytest.raises(ValueError, match="invalid cursor"):
        learner.check_checkpoint(saved, "different-run")

    def fail(state, stream):
        stream.write(b"partial")
        raise OSError("Drive unavailable")

    with pytest.raises(OSError, match="Drive unavailable"):
        learner.save_checkpoint(drive, {}, fail)
    assert json.loads(drive.read_text()) == saved
    assert list(drive.parent.iterdir()) == [drive]


def test_gguf_v3_peft_layout_and_sha256(tmp_path):
    class Tensor:
        def __init__(self, shape):
            self.shape = shape

        def astype(self, dtype):
            assert dtype == "<f4"
            return self

        def tobytes(self, order):
            assert order == "C"
            count = self.shape[0] * self.shape[1]
            return struct.pack(f"<{count}f", *range(count))

    state = {}
    for projection in learner.PROJECTIONS:
        prefix = f"base_model.model.model.layers.0.self_attn.{projection}"
        state[f"{prefix}.lora_A.weight"] = Tensor((16, 8))
        state[f"{prefix}.lora_B.weight"] = Tensor((4, 16))
    path = tmp_path / "adapter.gguf"
    learner.export_gguf(path, state, layers=1)
    stream = io.BytesIO(path.read_bytes())

    def unpack(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

    def string():
        size, = unpack("Q")
        return stream.read(size).decode()

    assert unpack("4sIQQ") == (b"GGUF", 3, 8, 4)
    metadata = {}
    for _ in range(4):
        key = string()
        kind, = unpack("I")
        metadata[key] = string() if kind == 8 else unpack("f")[0]
    assert metadata == {"general.architecture": "qwen3", "general.type": "adapter",
                        "adapter.type": "lora", "adapter.lora.alpha": 32.0}
    entries = {}
    for _ in range(8):
        name = string()
        ndim, columns, rows, dtype, offset = unpack("IQQIQ")
        assert ndim == 2 and dtype == 0 and offset % 32 == 0
        assert (columns, rows) == ((8, 16) if name.endswith("lora_a") else (16, 4))
        entries[name] = offset
    assert {name.split(".")[2] for name in entries} == set(learner.PROJECTIONS.values())
    start = (stream.tell() + 31) // 32 * 32
    stream.seek(start + entries["blk.0.attn_q.weight.lora_b"])
    assert unpack("4f") == (0.0, 1.0, 2.0, 3.0)
    learner.write_sums(tmp_path, [path])
    assert learner.verify_sum(path)
    path.write_bytes(path.read_bytes() + b"x")
    assert not learner.verify_sum(path)
    state.pop(next(iter(state)))
    with pytest.raises(ValueError, match="Incomplete"):
        learner.export_gguf(path, state, layers=1)


def test_output_archive_contains_verifiable_receipts(tmp_path):
    from argparse import Namespace

    output = tmp_path / "out"
    output.mkdir()
    gate = learner.run_mutation_gate(learner.builtin_episodes(), tmp_path / "pre-spend")
    artifact = output / "learner1_memory_writer.gguf"
    artifact.write_bytes(b"synthetic adapter fixture")
    (output / "smoke_receipt.json").write_text('{"gate_pass":true}')
    args = Namespace(out_dir=output, out_tar=tmp_path / "results.tar.gz")
    receipt = {"mutation_receipt_sha256": learner.sha256(gate), "base": {}, "lora": {}}
    learner.package_results(args, tmp_path / "checkpoint.pt", gate, receipt, artifact)
    with tarfile.open(args.out_tar) as stream:
        assert set(stream.getnames()) == {
            artifact.name, learner.RECEIPT, "eval_receipt.json", "smoke_receipt.json", "SHA256SUMS",
        }
        for member in stream.getmembers():
            assert stream.extractfile(member).read() == (output / member.name).read_bytes()
    assert learner.verify_mutation_receipt(output / learner.RECEIPT)["gate_pass"]
    assert learner.verify_sum(output / "eval_receipt.json")
