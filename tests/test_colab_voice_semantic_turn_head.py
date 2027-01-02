import argparse
import hashlib
import json
import tarfile

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from scripts.colab_prep import colab_voice_semantic_turn_head as voice


def turn(clip, speaker, text, begin, end, meeting="meeting"):
    return voice.Turn(clip, meeting, speaker, text, begin, end)


def test_timed_dialogue_weak_labels_and_causal_prompt():
    rows = [
        turn("a", "s1", "we should try this", 0, 1),
        turn("b", "s1", "um wait a second", 1.2, 1.6),
        turn("c", "s2", "yeah", 1.7, 1.9),
        turn("d", "s1", "we could meet tomorrow", 2, 4),
        turn("e", "s2", "there is another way", 3.5, 4.1),
        turn("f", "s2", "hear me out first", 4.2, 5),
    ]
    examples = {e.turn.clip: e for e in voice.make_examples(rows, {r.text for r in rows})}
    assert [examples[clip].label for clip in "bcde"] == [0, 1, 2, 3]
    assert examples["e"].overlap_ms == 500
    assert "we could meet tomorrow" not in examples["e"].prompt
    assert "hear me out first" not in examples["e"].prompt


def test_partition_owns_normalized_utterances_and_excludes_shared_speakers():
    rows = {}
    for split in voice.SPLITS:
        rows[split] = [
            turn(f"{split}1", f"{split}A", "common utterance here", 0, 1, split),
            turn(f"{split}2", f"{split}B", f"{split} exclusive words", 1, 2, split),
        ]
    rows["train"].append(turn("shared", "testA", "extra words here", 0, 1, "conflict"))
    examples, audit = voice.partition(rows, 100, 8)
    voice.assert_disjoint(examples)
    assert audit["train"]["excluded_meetings"] == 1
    assert sum("common utterance here" in e.prompt for items in examples.values() for e in items) == 1
    with pytest.raises(ValueError, match="leakage"):
        voice.assert_disjoint({"a": examples["test"], "b": examples["test"]})


def test_acoustic_eou_preserves_real_tail_and_timing():
    rate = 16000
    t = np.arange(rate // 2) / rate
    audio = np.r_[0.2 * np.sin(2 * np.pi * 160 * t), np.zeros(rate // 4)]
    e = voice.Example(turn("a", "s", "three spoken words", 0, 0.75), None, 2, 120, 45)
    features = voice.acoustic_features(audio, rate, e)
    assert features == pytest.approx([120, 250 / 300, 4, 0, -18.7506, 250, 45], abs=1e-3)
    with pytest.raises(ValueError, match="Invalid PCM"):
        voice.acoustic_features(np.array([]), rate, e)


def test_exact_calibration_handles_insufficient_samples_and_ties():
    assert voice.clopper_pearson_upper(0, 299) == pytest.approx(0.0099691468)
    assert voice.clopper_pearson_upper(1, 100) == pytest.approx(0.0465598)
    assert voice.clopper_pearson_upper(0, 0) == 1.0
    assert voice.calibrate(np.ones(20), np.zeros(20))["0.01"]["threshold"] is None
    scores = np.full(1000, 0.75)
    policies = voice.calibrate(scores, np.zeros(1000))
    for result in policies.values():
        assert result["threshold"] == 0.75
        assert result["calib_false_interruptions"] == 0
        assert result["cp_upper"] <= result["alpha"]
        assert voice.clopper_pearson_upper(result["rank_exceedance_budget"] + 1, 1000) > result["alpha"]


def test_metrics_ties_and_policy():
    logits = torch.zeros(8, 4)
    metrics = voice.evaluate(logits, torch.arange(8) % 4, {"0.01": {"threshold": 0.25}})
    assert metrics["interruption_auroc"] == 0.5
    assert metrics["confusion_matrix"] == [[2, 0, 0, 0]] * 4
    assert metrics["macro_f1"] == 0.1
    assert metrics["heldout_policies"]["0.01"]["false_interruptions"] == 0


def test_dry_export_and_resume(tmp_path):
    args = argparse.Namespace(
        mode="dry", model_id=voice.MODEL, out_dir=tmp_path / "out",
        checkpoint_dir=tmp_path / "checkpoints", out_tar=tmp_path / "artifacts.tar.gz",
        steps=20, seed=7,
    )
    receipt = voice.run(args)
    assert receipt["resume_smoke_20_10"]["pass"]
    assert receipt["resume_smoke_20_10"]["max_abs_diff"] == 0.0
    args.steps = 30
    resumed = voice.run(args)
    args.checkpoint_dir = tmp_path / "fresh"
    fresh = voice.run(args)
    assert resumed["weights_sha256"] == fresh["weights_sha256"]
    weights = load_file(args.out_dir / voice.WEIGHTS)
    assert all(t.dtype == torch.float32 for t in weights.values())
    assert weights["feat_mean"].shape == weights["feat_std"].shape == (32,)
    with tarfile.open(args.out_tar) as archive:
        assert set(archive.getnames()) == set(voice.ARTIFACTS)
        for line in archive.extractfile("SHA256SUMS").read().decode().splitlines():
            sha, name = line.split()
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == sha
        assert json.load(archive.extractfile("receipt.json"))["train_steps"] == 30


def test_real_corpus_falls_back_to_second_timed_configuration(monkeypatch):
    attempted = []

    def rows(config, split):
        attempted.append((config, split))
        if config == "ihm":
            raise OSError("unavailable")
        return []

    def partition(turns, limit, seed):
        assert turns.keys() == voice.SPLITS.keys()
        return {split: [argparse.Namespace(label=i % 4) for i in range(512)]
                for split in turns}, {"fixture": True}

    monkeypatch.setattr(voice, "ami_rows", rows)
    monkeypatch.setattr(voice, "partition", partition)
    monkeypatch.setattr(voice, "collect_audio", lambda config, split, examples: [[0.0] * 7] * len(examples))
    examples, audio, provenance = voice.load_corpus(6000, 7)
    assert attempted == [("ihm", "train"), ("sdm", "train"), ("sdm", "validation"), ("sdm", "test")]
    assert len(examples["calib"]) == len(audio["calib"]) == 512
    assert provenance["config"] == "sdm"
    assert provenance["revision"] == voice.REVISION
    assert provenance["failed_sources"] == {"ihm": "OSError: unavailable"}
