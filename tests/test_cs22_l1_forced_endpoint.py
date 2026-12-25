from pathlib import Path
import sys
import json

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/benchmark/cs22_l1_forced_endpoint"))

import run_cs22_l1_forced_endpoint as endpoint  # noqa: E402


def test_frozen_operating_grid():
    grouped = {}
    for setting in endpoint.settings():
        grouped.setdefault(setting.arm, []).append(setting)
    assert len(grouped) == 5
    assert [s.chunk_label_ms for s in grouped["nemotron_3_5_q8"]] == [80, 320, 560, 1120]
    assert [s.knob for s in grouped["nemotron_en_q8"]] == [0, 1, 6, 13]
    assert [s.algorithmic_delay_ms for s in grouped[endpoint.VOXTRAL]] == [480, 960]


def test_waveform_trim_cut_and_silence():
    samples = np.arange(10, dtype=np.float32)
    result = endpoint.prepare_audio(samples, {"trim": [2, 8], "cut": 3})
    assert result.dtype == np.float32
    assert len(result) == 4800 + 3 + 12800
    np.testing.assert_array_equal(result[4800:4803], samples[2:5])
    assert not result[:4800].any()
    assert not result[4803:].any()


@pytest.mark.parametrize(("probs", "length", "expected"), [
    ([0.2, 0.5, 0.4], 1500, (1024, True)),
    ([0.2, 0.4, 0.6], 1500, (1500, True)),
    ([0.4, 0.4, 0.1], 1500, (1500, False)),
])
def test_last_silero_frame(probs, length, expected):
    assert endpoint.last_speech_eos(probs, length) == expected


def test_normalization_and_edit_distance():
    assert endpoint.normalize("  I'VE…  seen, IT! ") == ["ive", "seen", "it"]
    assert endpoint.edit_distance(["a", "b", "c"], ["x", "b", "c", "d"]) == 2


@pytest.mark.parametrize("status", ["ok", "timeout", "error", "missing_final"])
def test_empty_final_is_full_error_and_timeout_cap(status):
    row = {"clip_id": "clip-a", "text": {"user_spoken": "One, two three."}}
    result = endpoint.score(row, {"status": status, "text": ""})
    assert result["ref_words"] == result["edits"] == 3
    assert result["eos_to_final_ms"] == result["eos_to_final_from_scheduled_ms"] == 15000


def turns(edits):
    return [{"clip_id": str(i), "edits": edit, "ref_words": i + 1,
             "eos_to_final_ms": 10, "eos_to_final_from_scheduled_ms": 20,
             "status": "ok"} for i, edit in enumerate(edits)]


def test_corpus_wer_counts_every_turn():
    rows = turns([1, 0, 3])
    summary = endpoint.summarize(rows, endpoint.paired_samples(rows))
    assert summary["wer"] == 4 / 6
    assert summary["turns"] == 3
    assert summary["eos_to_final_from_scheduled_ms"]["p95"] == 20
    assert len(summary["wer_ci95"]) == 2


def test_paired_selection_uses_smallest_delay_within_noise():
    arms = [s for s in endpoint.settings() if s.arm == "nemotron_3_5_q8"]
    results = {s.key: turns(errors) for s, errors in zip(
        arms, ([1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]),
    )}
    decision = endpoint.choose(arms, results, endpoint.paired_samples(results[arms[0].key]))
    assert decision[arms[0].arm]["selected"] == arms[1].key
    assert not decision[arms[0].arm]["vendor_curve_flag"]


def test_flat_vendor_curve_is_flagged():
    arms = [s for s in endpoint.settings() if s.arm == "nemotron_en_q8"]
    counts = turns([1, 0])
    decision = endpoint.choose(arms, {s.key: counts for s in arms}, endpoint.paired_samples(counts))
    assert decision[arms[0].arm]["vendor_curve_flag"]


def test_receipt_rejects_bare_long_integers():
    for length in range(12, 20):
        with pytest.raises(ValueError, match="PII"):
            endpoint.receipt_json({"value": -(10 ** (length - 1))})
    assert json.loads(endpoint.receipt_json({"sha": "a" * 64})) == {"sha": "a" * 64}


def test_confirmation_reuses_completed_holdout_and_pins_one_ccd(monkeypatch, tmp_path):
    setting = endpoint.settings()[-1]
    calls = []

    def fake_run(selected, rows, eos, out, cores):
        calls.append((selected.key, rows, cores))
        return turns([0, 1])

    monkeypatch.setattr(endpoint, "run_setting", fake_run)
    rows = [{"split": "confirmation"}, {"split": "confirmation"}]
    decisions = {setting.arm: {"vendor_curve_flag": False, "selected": setting.key}}
    metadata = {"protocol": endpoint.PROTOCOL}
    first = endpoint.confirm([setting], rows, {}, tmp_path, metadata, decisions)
    second = endpoint.confirm([setting], rows, {}, tmp_path, metadata, decisions)
    assert first == second
    assert calls == [(setting.key, rows, "48-55")]
    with pytest.raises(RuntimeError, match="pins"):
        endpoint.confirm([setting], rows, {}, tmp_path, {"protocol": "changed"}, decisions)
