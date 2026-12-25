"""Offline checks for the CS-4 CPU comparator."""

import json
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "benchmark" / "pokka10_cpu_tts_comparator"))
import run_pokka10_cpu_tts_comparator as comparator  # noqa: E402


def test_pcm_conversion_and_sha256():
    pcm = comparator.f32_to_s16le([-2, -1, -0.5, 0, 0.5, 1, 2])
    assert pcm == struct.pack("<7h", -32768, -32768, -16384, 0, 16384, 32767, 32767)
    assert comparator.pcm_sha256(pcm) == (
        "3db35f62d7c40a5a6e0825353af54b1bc79c60e964dae250779f9de6d60cf59b"
    )
    with pytest.raises(ValueError):
        comparator.f32_to_s16le([float("nan")])


def test_wav(tmp_path):
    pcm = comparator.f32_to_s16le([0, 0.5, -0.5])
    path = tmp_path / "test.wav"
    comparator.write_wav(path, pcm)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (
            1,
            2,
            24000,
        )
        assert wav.readframes(wav.getnframes()) == pcm
    with pytest.raises(ValueError):
        comparator.write_wav(path, b"x")


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("HELLO, world!", "hello world", 0),
        ("uno due tre quattro", "uno tre cinque quattro oggi", 0.75),
        ("three", "", 1),
        ("", "word", 1),
        ("a", "a b c", 2),
    ],
)
def test_wer(ref, hyp, expected):
    assert comparator.wer(ref, hyp) == expected


@pytest.mark.parametrize(
    ("lang", "value", "hyp", "strict", "spoken"),
    [
        ("en", "539.3", "It is 539.3 GB/s.", True, True),
        ("en", "539.3", "It is 539 , 3 GB/s.", False, True),
        ("en", "539.3", "Five hundred and thirty nine point three.", False, True),
        ("en", "10303", "Build 10,303.", False, True),
        ("en", "10303", "Build 1 0 3 0 3.", False, True),
        ("it", "50", "La soglia è cinquanta ms.", False, True),
        ("it", "50", "La soglia è 150 ms.", False, False),
        ("it", "16000", "Usa 16.000 Hz.", False, True),
        ("it", "16000", "Usa sedici mila Hz.", False, True),
        ("it", "MI210", "Scheda mi210.", True, True),
        ("it", "MI210", "Scheda M. I. 210.", False, True),
        ("it", "MI210", "Scheda emme i duecentodieci.", False, True),
        ("it", "MI210", "Scheda MI2100.", False, False),
        ("it", "Qwen3-TTS", "Qwen tre TTS.", False, True),
        (
            "en",
            "runtime_flags_drift.py",
            "Use scripts/runtime_flags_drift.py.",
            True,
            True,
        ),
        (
            "en",
            "CompactionQualityMonitor",
            "In Compaction Quality Monitor.",
            False,
            True,
        ),
    ],
)
def test_exact_values(lang, value, hyp, strict, spoken):
    assert comparator.strict_substring_hit(value, hyp) is strict
    assert comparator.spoken_normalized_hit(value, hyp, lang) is spoken


def test_denominators():
    rows = [
        {
            "status": "finished",
            "language": "en",
            "split": "selection",
            "rtf": 0.5,
            "wer": 0.25,
            "strict_substring_hit": False,
            "spoken_normalized_hit": True,
        },
        {"language": "it", "split": "selection", **comparator.failure(TimeoutError())},
        {"language": "en", "split": "confirmation", **comparator.failure(ValueError())},
    ]
    summary = comparator.summarize(rows)
    overall = summary["overall"]
    assert overall["finished"]["denominator"] == 1
    assert overall["finished"]["spoken_normalized_hit"] == {"hits": 1, "rate": 1}
    cap = overall["all_clip_cap"]
    assert cap["denominator"] == 3
    assert cap["strict_substring_hit"]["rate"] == 0
    assert cap["spoken_normalized_hit"]["rate"] == pytest.approx(1 / 3)
    assert cap["mean_rtf"] == pytest.approx(20.5 / 3)
    assert cap["median_rtf"] == 10
    assert summary["by_language"]["it"]["finished"]["denominator"] == 0
    assert summary["by_split"]["confirmation"]["all_clip_cap"]["mean_rtf"] == 10
    assert (
        summary["by_language_and_split"]["it"]["confirmation"]["all_clip_cap"][
            "denominator"
        ]
        == 0
    )


def test_k5_clocks(monkeypatch):
    stamps = iter([1.0, 1.03])
    monkeypatch.setattr(comparator.time, "perf_counter", lambda: next(stamps))
    pcm, stats = comparator.measure(
        lambda: ((b"\x00\x00" * 24, t) for t in (1.01,)), os.getpid()
    )
    row = {**comparator.clock_fields("pokka", 950), **stats}
    assert row["sse_text_ttft_ms"] is None
    assert "CascadeTurnMetrics" in row["sse_text_ttft_note"]
    assert row["first_pcm_ms"] == pytest.approx(10)
    assert row["vocos_lookahead_signal_ms"] == 160
    assert row["model_load_init_ms"] == 950
    assert row["first_chunk_samples"] == 24
    assert row["first_chunk_audio_ms"] == 1
    assert row["rtf"] == pytest.approx(30)
    assert row["pcm_sha256"] == comparator.pcm_sha256(pcm)
    assert comparator.clock_fields("qwen", 100)["codec_frame_signal_ms"] == 80


def test_affinity_guard(monkeypatch):
    comparator.require_affinity({32, 39})
    for mask in (set(), {0, 32}, {28}, {40}, {48}, {95}):
        with pytest.raises(RuntimeError, match="32-39"):
            comparator.require_affinity(mask)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match="HIP_VISIBLE_DEVICES"):
        comparator.pin_live()
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    requests = []
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, cores: requests.append((pid, cores))
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: comparator.CORES)
    comparator.pin_live()
    assert requests == [(0, set(range(32, 40)))]


@pytest.mark.parametrize("value", [75.001, 80, float("nan")])
def test_thermal_guard(value):
    assert comparator.thermal_guard(75.0) == 75.0
    with pytest.raises(RuntimeError, match="thermal limit"):
        comparator.thermal_guard(value)


def test_pii_and_precision():
    value = {"digest": "a1234567890123456789f", "latency": 1.23456789}
    text = comparator.receipt_json(value)
    assert not comparator.PII.findall(text)
    assert json.loads(text)["latency"] == 1.234568
    for digits in (12, 15, 19):
        with pytest.raises(ValueError, match="prohibited"):
            comparator.receipt_json({"value": "a clip (" + "9" * digits + ")."})


def test_cancel_recovery():
    class FakePokka:
        def __init__(self):
            self.closed = 0

        def stream(self, _prompt, **_kwargs):
            try:
                yield [0.1] * 8
                yield [0.2] * 16
            finally:
                self.closed += 1

    tts = FakePokka()
    stats = comparator.cancel_recovery(tts, "en-us-f", bytes(48))
    assert tts.closed == 2
    assert stats == {
        "passed": True,
        "cancelled_samples": 8,
        "normal_samples": 24,
        "recovered_samples": 24,
    }


def test_dry_run_end_to_end(tmp_path):
    script = Path(comparator.__file__).resolve()
    process = subprocess.run(
        [sys.executable, script, "--dry-run"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    plan = json.loads(process.stdout)
    assert not comparator.PII.findall(process.stdout)
    assert plan["item_count"] == 16
    assert {item["language"] for item in plan["items"]} == {"en", "it"}
    assert len(plan["arms"]) == 3
    assert plan["thread_sweep"]["threads"] == [1, 2, 4, 6, 7, 8]
    assert set(plan["linkage"]) == {"pokka_native", "tts_server", "whisper_cli"}
    assert all(record["gpu_library_count"] == 0 for record in plan["linkage"].values())
    assert plan["qwen_commands"]["it"][-2:] == ["--lang", "Italian"]
    assert not list(tmp_path.iterdir())
