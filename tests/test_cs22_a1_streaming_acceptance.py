"""Offline unit tests for the CS-22.A1 harness."""
import hashlib
import io
import json
import tarfile
import wave

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "benchmark" / "cs22_a1_streaming_stt"))
import run_cs22_a1_streaming_acceptance as acceptance  # noqa: E402


def test_native_output_parser_preserves_token_and_text_whitespace():
    output = (
        '  feed[ 1]: input=160 ms buffered=0 ms partial="stale"\n'
        "text: stale\nrun: ok\ntext: Hello world \n"
        "words: 1\n  [   0.00 ->    0.08] Hello\n"
        "tokens: 3\n"
        "  [   0.00 ->    0.08] p=0.950 ▁Hello\n"
        "  [   0.08 ->    0.16] p=1.000  world\n"
        "  [   0.16 ->    0.16] p=0.010 \n"
    )
    decoded = acceptance.parse_output(output)
    assert decoded == acceptance.Decoded("Hello world ", ("▁Hello", " world", ""))
    assert acceptance.compare(decoded, acceptance.Decoded("Hello world", decoded.tokens)) == {
        "tokens_exact_match": True, "text_exact_match": False, "mismatch_count": 0,
    }
    assert acceptance.compare(decoded, acceptance.Decoded("", decoded.tokens[1:]))["mismatch_count"] == 1
    with pytest.raises(ValueError, match="Incomplete token block"):
        acceptance.parse_output(output.rsplit("  [", 1)[0])
    with pytest.raises(ValueError, match="Missing run: ok"):
        acceptance.parse_output("run: invalid argument\ntext: stale\n")
    assert acceptance.parse_output("run: ok\ntext: (empty)\ntokens: 0\n").text == ""
    assert acceptance.parse_output("run: ok\ntext: sample\n", tokens_required=False).text == "sample"


def test_normalized_wer_and_paired_micro_delta():
    assert acceptance.wer_counts("Ｃan’t stop, now!", "can't STOP now. <en-US>") == (0, 3)
    assert acceptance.wer_counts("don't stop now", "do stop much later") == (3, 3)
    assert acceptance.wer_counts("one word", "") == (2, 2)
    rows = [
        {"split": "selection", "reference_words": 2, "f32_errors": 0, "q8_errors": 1,
         "q8_tokens_exact_match": False},
        {"split": "confirmation", "reference_words": 8, "f32_errors": 2, "q8_errors": 1,
         "q8_tokens_exact_match": True},
    ]
    metrics = acceptance.paired_metrics(rows)
    assert metrics["overall"]["f32_wer"] == metrics["overall"]["q8_wer"] == 0.2
    assert metrics["overall"]["q8_minus_f32_wer_pp"] == 0
    assert metrics["overall"]["q8_f32_token_match_rate"] == 0.5
    assert metrics["selection"]["q8_minus_f32_wer_pp"] == 50
    assert metrics["confirmation"]["q8_minus_f32_wer_pp"] == -12.5


def wav_bytes(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(pcm)
    return output.getvalue()


def test_zero_pcm_then_speech_and_eos_wavs(tmp_path):
    source, target = tmp_path / "source.wav", tmp_path / "target.wav"
    pcm = b"\x01\x80\xff\x7f"
    source.write_bytes(wav_bytes(pcm))

    acceptance.build_wav(source, target, silence_s=0.02)
    with wave.open(str(target)) as wav:
        acceptance.check_wav(wav)
        assert wav.getnframes() == 322
        assert wav.readframes(322) == bytes(640) + pcm

    acceptance.build_wav(source, target, duration_s=1)
    with wave.open(str(target)) as wav:
        assert wav.getnframes() == 16000
        assert wav.readframes(16000) == pcm + bytes(31996)

    acceptance.build_wav(source, target, duration_s=1 / 16000)
    with wave.open(str(target)) as wav:
        assert wav.getnframes() == 1
        assert wav.readframes(1) == pcm[:2]


@pytest.mark.parametrize(
    ("model", "trained"),
    [(acceptance.F32, {0, 3, 6, 13}), (acceptance.EN, {0, 1, 6, 13})],
)
def test_native_menu(model, trained):
    for right in (-1, 0, 1, 2, 3, 4, 6, 7, 13, 14):
        allowed = right in trained
        message = ("error: --stream-att-right must be >= 0" if right < 0
                   else "not in model's training menu")
        row = acceptance.validate_menu(model, right, 0 if allowed else 1, "" if allowed else message)
        assert row["passed"]
        assert row["expected_accept"] == allowed
        assert row["spec_discrepancy"] == (model == acceptance.F32 and right == 1)
        assert not acceptance.validate_menu(model, right, 1 if allowed else 0, message)["passed"]
        if not allowed:
            assert not acceptance.validate_menu(model, right, 1, "unrelated error")["passed"]


def test_cpu_affinity_guard():
    acceptance.affinity_guard(set(range(32, 40)))
    for cores in (set(range(28, 32)), {32}, set(range(32, 41))):
        with pytest.raises(ValueError, match="exact CPU affinity"):
            acceptance.affinity_guard(cores)


def test_thermal_guard():
    assert acceptance.thermal_guard([50.0, 75.0]) == 75.0
    for readings in ([], [75.001], [float("nan")]):
        with pytest.raises(ValueError, match="k10temp"):
            acceptance.thermal_guard(readings)


def test_pii_and_precision_guard():
    for value in (int("1" * 12), -int("1" * 12), "ID " + "1" * 19):
        with pytest.raises(ValueError, match="bare 12–19 digit"):
            acceptance.serialize_receipt({"row": [{"value": value}]})
    value = {"sha256": "a1234567890123456789b", "wall_s": 28805.347124542, "short": 12345678901}
    assert json.loads(acceptance.serialize_receipt(value)) == {**value, "wall_s": 28805.347125}


def test_dry_run_uses_manifest_and_cpu_preflight(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "clips.jsonl"
    archive_path = tmp_path / "user.tar"
    rows = []
    data = wav_bytes(b"\x01\x00")
    with tarfile.open(archive_path, "w") as archive:
        for index in reversed(range(1, 22)):
            recording = f"rec-u-{index:04}"
            rows.append({
                "user": {"recording_id": recording}, "clip_id": f"clip-{index}",
                "text": {"user_full": "Test speech."},
                "split": "selection" if index % 2 else "confirmation",
            })
            member = tarfile.TarInfo(f"{recording}.wav")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    manifest.write_text("\n".join(map(json.dumps, [*rows, dict(rows[-1], clip_id="duplicate-take")])))
    for name in ("TRANSCRIBE", "CRISP", "F32", "Q8", "EN", "CRISP_MODEL"):
        asset = tmp_path / name / "build-cpu" / "bin" / name
        asset.parent.mkdir(parents=True)
        asset.touch(mode=0o755)
        monkeypatch.setattr(acceptance, name, asset)
    monkeypatch.setattr(acceptance, "MANIFEST", manifest)
    monkeypatch.setattr(acceptance, "ARCHIVE", archive_path)
    monkeypatch.setattr(acceptance, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(acceptance, "RECEIPT", tmp_path / "receipt.json")

    def preflight_command(args, **kwargs):
        if args[0] == "ldd":
            assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == "-1"
            return "libc.so.6 => /lib/libc.so.6 (0x1234)\n"
        assert args[0] == "git"
        return "db678a03\n" if args[2].endswith("TRANSCRIBE") else "2aa8d766\n"

    def forbid_inference(*args, **kwargs):
        pytest.fail("Dry run attempted inference")

    monkeypatch.setattr(acceptance.subprocess, "check_output", preflight_command)
    monkeypatch.setattr(acceptance, "run_acceptance", forbid_inference)
    assert acceptance.main(["--dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["plan"]["f32_cache_pairs"] == 80
    assert output["recording_ids"] == [f"rec-u-{i:04}" for i in range(1, 21)]
    assert all(value["gpu_hip_library_count"] == 0 for value in output["binaries"].values())
    assert not acceptance.SCRATCH.exists()
    assert not acceptance.RECEIPT.exists()

    clips = acceptance.select_clips(manifest)
    acceptance.extract_clips(clips)
    assert clips[0]["clip_id"] == "clip-1"
    assert clips[0]["wav_sha256"] == hashlib.sha256(data).hexdigest()
    assert len(list(acceptance.SCRATCH.glob("*.wav"))) == 20
