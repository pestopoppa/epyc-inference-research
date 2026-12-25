from pathlib import Path
import sys
"""Offline CS-22.T1 regression tests."""

import io
import json
import struct
import tarfile
import wave

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/benchmark/cs22_t1_text_eot"))

import run_cs22_t1_text_eot as runner  # noqa: E402


def clip(label, dialogue="d1", split="selection"):
    return {
        "label": label,
        "dialogue_id": dialogue,
        "split": split,
        "gold": {
            "user_speech_start_s": 0.1,
            "user_speech_end_s": 0.5,
            "eot_gold_s": 0.5 if label == "complete" else None,
        },
    }


def test_silence_state_machine_and_candidate_union():
    probs = [0.5] * 4 + [0.0] * 17 + [0.9] * 3 + [0.0] * 17
    assert runner.DT == 0.032
    assert runner.silence_fires(probs, 0.5, 0.1, 0.3) == [0.448]
    assert runner.silence_fires(probs, 0.5, 0.1, 0.5) == [0.64]
    row = clip("complete")
    assert runner.candidates(row, probs) == [(0.448, [0.3]), (0.64, [0.5])]
    row["gold"]["user_speech_start_s"] = 0.5
    assert runner.candidates(row, probs) == [(0.64, [0.5])]


def test_cs47_scoring_denominators_and_premature_override():
    clips = {
        "a": clip("complete"),
        "b": clip("incomplete"),
        "c": clip("complete"),
        "d": clip("backchannel"),
        "e": clip("wait"),
    }
    items = {
        "a": runner.item(clips["a"], [0.02, 0.75]),
        "b": runner.item(clips["b"], []),
        "c": runner.item(clips["c"], [0.4, 0.8]),
        "d": runner.item(clips["d"], None),
        "e": runner.item(clips["e"], [0.3]),
    }
    assert items["a"]["fires"] == [0.75]
    assert items["e"]["lat"] == pytest.approx(-0.2)
    result = runner.metrics("fixture", clips, [("a", "b")], items)
    assert (result["eot_recall"], result["eot_fpr"], result["int_fpr"]) == (0.5, 0, 0)
    assert result["premature"] == result["n_missing"] == 1
    assert result["lat_p50"] == 0.25
    assert result["pasr_item"] == 0.4
    assert result["pasr_pair"] == 1


def test_transcript_prefix_and_frozen_fade():
    content = io.BytesIO()
    with wave.open(content, "wb") as wav:
        wav.setparams((1, 2, runner.RATE, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<6h", 1, 2, 100, 100, 100, 7))
    storage = io.BytesIO()
    with tarfile.open(fileobj=storage, mode="w") as archive:
        info = tarfile.TarInfo("rec.wav")
        info.size = len(content.getvalue())
        archive.addfile(info, io.BytesIO(content.getvalue()))
    layout = {"user_onset": 1600, "user_len": 3, "total": 1605}
    want = struct.pack("<3h", 100, 50, 0)
    ch = bytes(3200) + want + bytes(4)
    row = {
        "user": {"recording_id": "rec", "trim": [2, 6], "cut": 3, "fade": 3},
        "layout": layout,
        "pcm": {"ch_sha256": [runner.hashlib.sha256(ch).hexdigest()]},
    }
    storage.seek(0)
    with tarfile.open(fileobj=storage) as archive:
        assert runner.segment(archive, row) == want
    assert runner.prefix(want, layout, 0.0) == bytes(9600)
    assert runner.prefix(want, layout, 0.100125) == bytes(9600) + want[:4]
    assert runner.prefix(want, layout, 0.5) == bytes(9600) + want


def test_probability_variants_and_missing_mass():
    distribution = [
        {"tok_str": tok, "prob": value}
        for tok, value in [
            (" Finished", 0.2),
            ("finished", 0.1),
            (" unfinished", 0.1),
            ("Wait", 0.1),
            (" finish", 0.4),
        ]
    ]
    response = {
        "content": " Unfinished",
        "completion_probabilities": [{"probs": distribution}],
        "timings": {"prompt_n": 120, "prompt_ms": 4, "predicted_ms": 1},
    }
    row = runner.parse_completion(response, 8)
    assert row["raw_output"] == " Unfinished"
    assert row["label"] == "unfinished"
    assert row["p_finished"] == pytest.approx(0.6)
    assert row["prompt_tokens"] == 120
    assert not row["malformed"]
    assert runner.parse_completion({"content": "finished"}, 8)["malformed"]
    response["content"] = "<think>"
    assert runner.parse_completion(response, 8)["malformed"]
    assert runner.parse_completion({}, 8)["p_finished"] is None


def candidate(cid, label, probability, malformed=False):
    return {
        "clip": cid,
        "gates": [0.3],
        "label": label,
        "p_finished": probability,
        "malformed": malformed,
        "t_decision_s": 0.62,
        "pause_to_decision_ms": {0.3: 310},
        "prompt_ms": 3,
        "prompt_tokens": 42,
    }


def test_threshold_argmax_wait_and_malformed():
    clips = {
        "a": clip("complete"),
        "b": clip("wait"),
        "c": clip("wait"),
        "d": clip("incomplete"),
    }
    rows = [
        candidate("a", "unfinished", 0.8),
        candidate("b", "wait", 0.1),
        candidate("c", "malformed", 0.9, True),
        candidate("d", "finished", None, True),
    ]
    numeric, items = runner.score("numeric", clips, [], rows, 0.3, 0.8)
    top, _ = runner.score("top", clips, [], rows, 0.3, "argmax")
    assert (numeric["eot_recall"], top["eot_recall"]) == (1, 0)
    assert numeric["eot_fpr"] == 0
    assert numeric["malformed_count"] == 2
    assert numeric["wait_state_accuracy"] == 0.5
    assert numeric["llm_prompt_tokens"] == 42
    assert numeric["pause_to_decision_ms"] == {"p50": 310, "p95": 310}
    assert items["a"]["lat"] == pytest.approx(0.12)


def test_selection_matching_and_dialogue_paired_bootstrap():
    rows = [
        {"eot_recall": 0.8, "eot_fpr": 0.2, "lat_p50": 0.1, "gate_s": 0.3},
        {"eot_recall": 0.8, "eot_fpr": 0.2, "lat_p50": 0.2, "gate_s": 0.5},
    ]
    assert min(rows, key=runner.selection_key) is rows[0]
    assert runner.match_silence({"eot_recall": 0.8, "lat_p50": 0.19}, rows) is rows[1]
    clips = {
        "a": clip("incomplete"),
        "b": clip("incomplete"),
        "c": clip("incomplete", "d2"),
        "d": clip("complete", "d2"),
    }
    arm = {cid: {"status": "ok"} for cid in clips}
    base = {cid: {"status": "false_cut"} for cid in clips}
    assert runner.bootstrap(clips, arm, base, "incomplete", "false_cut", draws=50) == {
        "delta": -1,
        "ci95": [-1, -1],
    }
    assert runner.bootstrap(clips, arm, base, "complete", "hit", draws=50) == {
        "delta": 0,
        "ci95": [0, 0],
    }


def test_receipt_serialization_rounds_and_rejects_nonfinite_numbers():
    result = runner.clean({"x": [0.123456789, float("nan")], "y": (float("inf"), 0.5)})
    assert (
        json.dumps(result, allow_nan=False)
        == '{"x": [0.123457, null], "y": [null, 0.5]}'
    )


def test_llama_server_top_logprobs():
    response = {
        "content": " finished",
        "completion_probabilities": [
            {
                "top_logprobs": [
                    {"token": " finished", "logprob": -1},
                    {"token": "Unfinished", "logprob": -1},
                    {"token": "unrelated", "logprob": 0},
                ],
            }
        ],
    }
    parsed = runner.parse_completion(response, 8)
    assert parsed["p_finished"] == 0.5
    assert not parsed["malformed"]


@pytest.mark.parametrize("false_cut", [False, True])
def test_benchmark_touches_confirmation_once(false_cut):
    clips = {
        "sa": clip("complete"),
        "sb": clip("incomplete"),
        "ca": clip("complete", split="confirmation"),
        "cb": clip("incomplete", split="confirmation"),
    }
    pairs = [("sa", "sb"), ("ca", "cb")]
    silero = {cid: [1] * 16 + [0] * 40 for cid in clips}
    selection = {
        f"silero_silence_T{gate}": {
            "config": f"silero_silence_T{gate}",
            "lat_p50": gate,
            "eot_recall": 1,
            "gate_s": gate,
        }
        for gate in runner.SILENCE_GATES
    }
    calls = []

    def run(subset):
        calls.append(tuple(subset))
        rows = [candidate(next(iter(subset)), "finished", 0.95)]
        if "cb" in subset and false_cut:
            rows.append(candidate("cb", "finished", 0.95))
        return rows

    result = runner.benchmark(
        clips, pairs, silero, {"selection": selection, "confirmation": {}}, run
    )
    assert calls == [("sa", "sb"), ("ca", "cb")]
    assert len(result["selection"]) == 20
    assert len(result["confirmation"]) == 6
    assert result["matched_silence"] == "silero_silence_T0.3"
    assert result["bootstrap"]["eot_fpr"]["ci95"] == [int(false_cut) - 1] * 2
    assert result["decision"] == (
        "REJECTED" if false_cut else "PASS_SYNTHETIC_RANKING_AWAITING_CS4_HUMAN"
    )
