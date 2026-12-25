"""Offline tests for the VoxPopuli fitting-screen runner."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/benchmark/cs8_stt7_fitting_screen"))

import run_cs8_stt7_fitting_screen as screen  # noqa: E402


@pytest.mark.parametrize("model", ["openai/whisper-large-v3", screen.CONTROL])
def test_scorer_verdicts(model, tmp_path):
    edits = [
        {"verdict": {model: "ref"}},
        {"verdict": {model: "consensus"}},
        {"verdict": {model: None}},
        {"verdict": {model: "excluded"}},
        {"verdict": {}},
        {"verdict": {model: ["ref"]}},
        {"verdict": "bad"},
        None,
    ]
    if "/" in model:
        path = tmp_path / "edits_voxpopuli.jsonl"
        path.write_text(
            "".join(json.dumps(edit) + "\n" for edit in edits[:-1]) + "{broken\n",
            encoding="utf-8",
        )
        edits = screen.leaderboard_edits(path)
    items = list(screen.adapt_edits(edits, model))
    assert [(item["eligible"], item["decision"]) for item in items] == [
        (True, "accept_ref"),
        (True, "accept_hyp"),
        (False, "other"),
        (False, "other"),
        (True, "unparseable"),
        (True, "unparseable"),
        (True, "unparseable"),
        (True, "unparseable"),
    ]
    metrics = screen.eir.accept_ref(screen.eir.parse_decisions(map(json.dumps, items)))
    assert metrics["n_eligible"] == 6
    assert metrics["n_accept_ref"] == 1
    assert metrics["n_unparseable"] == 4
    assert metrics["accept_ref"] == 1 / 6
    assert metrics["accept_ref_ci"] == list(screen.eir.wilson_interval(1, 6))


def test_refdis_count_mismatch_fails():
    with pytest.raises(ValueError, match="n_eligible differs"):
        screen.check_parity({"n_ref": 1, "n_eligible": 3}, {"n_ref": 1, "n_eligible": 2}, "arm")


def test_threshold_and_protocol():
    assert screen.eir.label_for(0.10) is None
    assert screen.eir.label_for(0.1001) == "public WER not trustworthy; private set only"
    protocol = screen.protocol()
    assert protocol["gates"] is False
    assert protocol["control_arm"] == "openai-whisper-large-v3"
    assert protocol["languages"] == {
        "en": "measured", "it": "unmeasured", "de": "unmeasured", "fr": "unmeasured",
    }


def test_official_reference_join():
    cleaned = [{"audio_filepath": "clip-b", "text": "correction", "pred_text": "prediction"}]
    assert screen.join_official_reference(cleaned, {"clip-b": "official"}, 1) == [
        {"audio_filepath": "clip-b", "text": "official", "pred_text": "prediction"}
    ]
    with pytest.raises(ValueError, match="join missing 1 audio_filepath"):
        screen.join_official_reference(cleaned, {"clip-a": "official"}, 1)
    with pytest.raises(ValueError, match="lacks a usable audio_filepath"):
        screen.join_official_reference([{"text": "correction", "pred_text": "prediction"}], {}, 1)
    with pytest.raises(ValueError, match="duplicate audio_filepath"):
        screen.join_official_reference(cleaned * 2, {"clip-b": "official"}, 2)


@pytest.mark.parametrize("digits", [12, 19])
@pytest.mark.parametrize("sign", [1, -1])
def test_receipt_pii_guard(digits, sign):
    value = int("1" * 12) if digits == 12 else int("1" * 19)
    with pytest.raises(ValueError, match="bare 12–19 digit integer"):
        screen.guard_receipt(json.dumps({"nested": [sign * value]}))
    screen.guard_receipt(json.dumps({"hash": str(sign * value), "fraction": float("0." + "1" * 16)}))


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CS8_STT7_ROOT", str(tmp_path))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(screen, "max_k10temp", lambda: 75.0)
    monkeypatch.setattr(screen, "SUBSET_SIZE", 1)
    monkeypatch.setattr(screen, "FULL_SIZE", 2)

    def fake_command(argv):
        if argv == ["ldd", sys.executable]:
            return "libc.so.6"
        assert argv[:2] == ["git", "-C"]
        if argv[3:] == ["rev-parse", "HEAD"]:
            return screen.PINS[Path(argv[2]).name]
        assert argv[3:] == ["status", "--porcelain", "--untracked-files=all"]
        return ""

    monkeypatch.setattr(screen, "command_output", fake_command)
    for repo, entry in ((screen.LEADERBOARD, screen.SCORER), (screen.OPTIMIZATION, screen.OPT_CLI)):
        path = tmp_path / repo / entry
        path.parent.mkdir(parents=True)
        path.touch()
    panel = screen.PANELS["indep_4_panel"][0]
    for split, models, count in (
        (screen.CLEANED, (*screen.ARMS, *panel), 1),
        (screen.OFFICIAL, (*screen.FULL_ARMS, *panel), 2),
    ):
        for model in models:
            path = tmp_path / "bucket_preds" / model
            path.mkdir(parents=True, exist_ok=True)
            screen.write_jsonl(
                path / f"MODEL_{model}_DATASET_hf-audio-open-asr-leaderboard_{split}.jsonl",
                ({"audio_filepath": f"clip-{i}", "text": split, "pred_text": "hyp"}
                 for i in range(count)),
            )

    assert screen.main(["--dry-run"]) == 0
    assert "75.0 C" in capsys.readouterr().out
    assert not (tmp_path / screen.RECEIPT).exists()
    assert not (tmp_path / "per_item").exists()

    monkeypatch.setattr(screen, "max_k10temp", lambda: 75.1)
    with pytest.raises(SystemExit) as exc:
        screen.main(["--dry-run"])
    assert exc.value.code == 1
    assert "exceeds 75.0 C" in capsys.readouterr().err
