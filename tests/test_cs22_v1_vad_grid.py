"""Offline regression tests for the CS-22.V1 experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/benchmark/cs22_v1_vad_grid"))

import run_cs22_v1_vad_grid as vad  # noqa: E402


def test_pending_silence_backtracks_and_cancels():
    # A two-frame gap is bridged; a three-frame gap ends at its first frame.
    probs = [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    params = (10, 0.5, 1, 10, 30, 0, 0)
    assert vad.decode_segments(probs, *params) == [(0.01, 0.07)]
    assert vad._segments(probs, *params) == [(0.01, 0.07, 0.10)]


@pytest.mark.parametrize(("ending", "end"), [([0, 0], 0.02), ([1, 1], 0.04)])
def test_eof_backtracks_only_when_pending(ending, end):
    assert vad.decode_segments([1, 1, *ending], 10, .5, 1, 10, 30, 0, 0) == [(0, end)]


def test_causal_smoothing():
    probs = [0, 1, 0, 0]
    assert vad.decode_segments(probs, 10, .5, 2, 10, 10, 0, 0) == [(0.01, 0.03)]
    assert vad.decode_segments(probs, 10, .5, 1, 10, 10, 0, 0) == [(0.01, 0.02)]
    assert vad.decode_segments([.6], 10, .5, 5, 10, 10, 0, 0) == [(0, .01)]


def test_padding_clamps_and_merges_adjacent():
    assert vad.decode_segments([0, 1, 1, 0, 0, 1, 1, 0], 10, .5, 1, 20, 20, 10, 10) == [(0, .08)]
    assert vad.decode_segments([1, 0, 1], 10, .5, 1, 10, 10, 50, 50) == [(0, .03)]


def test_min_speech_uses_unpadded_backtracked_duration():
    assert vad.decode_segments([1, 0, 0, 0, 1, 1, 0, 0], 10, .5, 1, 20, 20, 10, 10) == [(.03, .07)]
    assert vad.decode_segments([], 10, .5) == []


def test_roc_interpolation_with_ties():
    labels = np.array([True, False, True, False])
    scores = np.array([.9, .8, .8, .1])
    points = vad.operating_points(labels, scores)
    assert points["auc"] == pytest.approx(.875)
    assert points["fa_at_miss_05"] == pytest.approx(.45)
    assert points["miss_at_fa_05"] == pytest.approx(.45)
    assert points["eer"] == pytest.approx(.25)
    matched = points["matched"]
    assert matched["lenient_weight"] == pytest.approx(.9)
    assert vad.rates(labels, scores, .8) == {"fa": .5, "miss": 0}
    assert vad.operating_points(labels[:1], scores[:1])["auc"] is None


@pytest.mark.parametrize("db", [20, 10, 5])
def test_snr_mixing_with_headroom(db):
    rng = np.random.default_rng(42)
    signal, noise = rng.normal(size=(2, 1600)).astype(np.float32)
    mixed, clean, bed = vad.mix_snr(signal, noise, db)
    measured = 10 * np.log10(np.mean(clean**2) / np.mean(bed**2))
    assert measured == pytest.approx(db, abs=.2)
    assert np.max(np.abs(mixed)) <= 1
    np.testing.assert_allclose(mixed, clean + bed, atol=1e-7)


@pytest.mark.parametrize(("hop", "expected"), [(160, [1, 4, 8, 11]), (256, [1, 3, 5, 7])])
def test_align_frame_centers(hop, expected):
    np.testing.assert_array_equal(vad.align_frames(np.arange(20), hop, 4), expected)
    np.testing.assert_array_equal(vad.align_frames([.1, .2], hop, 3), [.2, .2, .2])


def test_affinity_guard():
    assert vad.check_affinity({32, 34, 36, 39}, "-1") == [32, 34, 36, 39]
    for cores, hip in [({32, 40}, "-1"), ({28}, "-1"), (set(range(32, 37)), "-1"), ({32}, "0")]:
        with pytest.raises(RuntimeError, match="HIP_VISIBLE_DEVICES"):
            vad.check_affinity(cores, hip)


def test_thermal_guard(tmp_path):
    sensor = tmp_path / "hwmon0"
    sensor.mkdir()
    with pytest.raises(RuntimeError, match="k10temp"):
        vad.check_thermal(tmp_path)
    (sensor / "name").write_text("k10temp\n")
    (sensor / "temp1_input").write_text("75000\n")
    assert vad.check_thermal(tmp_path) == 75
    (sensor / "temp2_input").write_text("75001\n")
    with pytest.raises(RuntimeError, match="exceeds"):
        vad.check_thermal(tmp_path)


def test_receipt_guard():
    data = {"id": "1" * 15, "measure": np.float64(0.123456789)}
    assert json.loads(vad.receipt_json(data)) == {"id": data["id"], "measure": .123457}
    for value in (int("1" * 12), -int("1" * 19)):
        with pytest.raises(ValueError, match="bare"):
            vad.receipt_json({"bad": value})
    with pytest.raises(ValueError):
        vad.receipt_json({"bad": np.nan})


@pytest.fixture
def dry_run_assets(monkeypatch, tmp_path):
    for name in ("MODELS", "LIBS"):
        paths = {key: tmp_path / path.name for key, path in getattr(vad, name).items()}
        monkeypatch.setattr(vad, name, paths)
    for name in ("CLIPS", "ARCHIVE", "HUB", "ASSETS"):
        monkeypatch.setattr(vad, name, tmp_path / getattr(vad, name).name)
    paths = [*vad.MODELS.values(), *vad.LIBS.values(), vad.CLIPS, vad.ARCHIVE]
    for language, shard in (
        ("clean", "02"), ("italian", "02"), ("german", "04"), ("french", "03"),
    ):
        dataset = ("librispeech_asr_test_vad/snapshots/62e2c8e9" if language == "clean"
                   else "multilingual_librispeech_test_vad/snapshots/52223dc0")
        paths.append(vad.HUB / f"datasets--guynich--{dataset}/data/test.{language}-00000-of-000{shard}.parquet")
    for subset in ("HumanAndNonSpeechSounds", "ExteriorAndUrbanNoises"):
        paths.append(vad.HUB / f"datasets--DynamicSuperb--EnvironmentalSoundClassification_ESC50-{subset}"
                     / "snapshots/abc/data/test.parquet")
    for category, count in (("music", 1), ("noise", 30)):
        paths.extend(vad.ASSETS / "musan_stage2" / category / f"{i}.wav" for i in range(count))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")


@pytest.mark.usefixtures("dry_run_assets")
def test_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(vad.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout="libc.so.6 => /cpu/libc.so.6"))
    assert vad.main(["--dry-run"]) == 0
    assert "0 GPU libraries" in capsys.readouterr().out
    vad.MODELS["ten"].unlink()
    with pytest.raises(SystemExit) as error:
        vad.main(["--dry-run"])
    assert error.value.code == 1


@pytest.mark.usefixtures("dry_run_assets")
def test_dry_run_rejects_gpu_linkage(monkeypatch, capsys):
    monkeypatch.setattr(vad.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout="libamdhip64.so => /gpu/libamdhip64.so"))
    with pytest.raises(SystemExit):
        vad.main(["--dry-run"])
    assert "Non-CPU" in capsys.readouterr().err


def test_miss_at_exact_fa_uses_bottom_of_vertical_roc_step():
    labels = np.array([False, True, True, *([False] * 19)])
    scores = np.linspace(.99, .01, len(labels))
    assert vad.operating_points(labels, scores)["miss_at_fa_05"] == 0
