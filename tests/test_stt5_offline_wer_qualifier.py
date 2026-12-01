"""Unit tests for the STT5 Offline WER Scorer Qualification & Audit harness."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import stt5_offline_wer_qualifier as Q  # noqa: E402


def _digest(label: str) -> str:
    return Q.sha256_text(label)


def test_exact_sdi_alignment_and_wer_cer_math():
    ref = ["the", "quick", "brown", "fox", "jumps"]
    hyp = ["the", "fast", "fox", "leaps", "high"]
    # quick->fast (sub), brown deleted (del), jumps->leaps (sub), high inserted (ins)
    al = Q.levenshtein_align(ref, hyp)
    assert al.substitutions == 2
    assert al.deletions == 1
    assert al.insertions == 1
    assert al.matches == 2
    assert al.errors == 4
    assert Q.edit_distance(ref, hyp) == 4
    assert Q.compute_wer_percent(al.errors, al.n_ref) == pytest.approx(80.0)

    cer = Q.compute_cer("cat", "cart")
    assert cer["char_substitutions"] == 0
    assert cer["char_deletions"] == 0
    assert cer["char_insertions"] == 1
    assert cer["char_errors"] == 1
    assert cer["n_ref_chars"] == 3
    assert cer["cer_percent"] == pytest.approx(100.0 / 3.0)


def test_normalization_contractions_punctuation_numerals_casing_hyphens_whitespace():
    # Contractions preserved; punctuation & hyphens split; NFKC + casefold; whitespace collapsed.
    out = Q.normalize_text(
        "  Don't STOP—it's 21st-century ﬁle   check! [MUSIC]  ",
        "en",
        side=Q.SIDE_HYPOTHESIS,
        normaliser_id=Q.NORMALISER_V1,
    )
    assert out.text == "don't stop it's twenty first century file check"
    assert out.markers_removed_count == 1
    assert out.numerals_converted == 1
    assert out.status == "ok"

    # V1 keeps typographic apostrophe as separator; V2 folds it.
    v1_it = Q.normalize_text("l’uomo", "it", side=Q.SIDE_REFERENCE, normaliser_id=Q.NORMALISER_V1)
    v2_it = Q.normalize_text("l’uomo", "it", side=Q.SIDE_REFERENCE, normaliser_id=Q.NORMALISER_V2)
    assert v1_it.tokens == ("l", "uomo")
    assert v2_it.tokens == ("l'uomo",)

    # German eszett casefolds identically in reference and numeral table.
    de_ref = Q.normalize_text("Straße dreißig", "de", side=Q.SIDE_REFERENCE, normaliser_id=Q.NORMALISER_V2)
    de_hyp = Q.normalize_text("STRASSE 30", "de", side=Q.SIDE_HYPOTHESIS, normaliser_id=Q.NORMALISER_V2)
    assert de_ref.text == de_hyp.text == "strasse dreissig"

    # Unknown markers & complex/uncovered numerals are quarantined, never deleted/guessed.
    unk_m = Q.normalize_text("hello [applause] <unk>", "en", side=Q.SIDE_HYPOTHESIS)
    assert unk_m.status == "unknown_marker"
    assert unk_m.unknown_markers == ("[applause]",)
    assert unk_m.unk_count == 1
    assert "<unk>" not in unk_m.unknown_markers

    unc_num = Q.normalize_text("born 1905 cost $5 and 3.5%", "en", side=Q.SIDE_HYPOTHESIS)
    assert unc_num.status == "numeral_uncovered"
    assert "$5" in unc_num.numeral_uncovered
    assert "3.5" in unc_num.numeral_uncovered
    assert "1905" in unc_num.numeral_uncovered


def test_normalization_invariants_determinism_idempotence_symmetry():
    samples = [
        ("We're testing 1920's state-of-the-art [SILENCE] codec.", "en"),
        ("Non-numeral text with contractions: can't, won't, I'll.", "en"),
        ("l’uomo dell’anno 42", "it"),
        ("Große Straße 100", "de"),
        ("C'est quatre-vingts euros", "fr"),
    ]
    for nid in Q.SUPPORTED_NORMALISERS:
        rep = Q.check_normalizer_invariants(samples, normaliser_id=nid)
        assert rep["passed"] is True
        assert rep["deterministic"] is True
        assert rep["idempotent"] is True
        assert rep["symmetric_outside_step6"] is True


def test_edge_cases_empty_and_identical_and_100pct_insertion():
    # Identical strings
    ident = Q.score_utterance(
        {
            "utterance_id": "ident",
            "pcm_sha256": _digest("ident"),
            "reference_raw": "Alpha beta, gamma!",
            "hypothesis_raw": "alpha beta gamma",
            "language": "en",
        }
    )
    assert ident["class"] == "ok"
    assert ident["errors"] == 0
    assert ident["wer_percent"] == 0.0
    assert ident["cer_percent"] == 0.0

    # Empty hypothesis -> 100% deletion
    empty_hyp = Q.score_utterance(
        {
            "utterance_id": "ehyp",
            "pcm_sha256": _digest("ehyp"),
            "reference_raw": "one two three",
            "hypothesis_raw": "   ",
            "language": "en",
        }
    )
    assert empty_hyp["class"] == "empty"
    assert empty_hyp["deletions"] == 3
    assert empty_hyp["errors"] == 3
    assert empty_hyp["wer_percent"] == 100.0
    assert empty_hyp["cer_percent"] == 100.0

    # Empty reference with non-empty hypothesis -> VOID with insertions counted
    empty_ref = Q.score_utterance(
        {
            "utterance_id": "eref",
            "pcm_sha256": _digest("eref"),
            "reference_raw": "",
            "hypothesis_raw": "hallucinated tokens",
            "language": "en",
        }
    )
    assert empty_ref["class"] == Q.CLASS_VOID
    assert empty_ref["void_reason"] == "empty_reference"
    assert empty_ref["insertions"] == 2
    assert empty_ref["wer_percent"] is None

    # Both empty -> VOID
    both_empty = Q.score_utterance(
        {
            "utterance_id": "both",
            "pcm_sha256": _digest("both"),
            "reference_raw": "[MUSIC]",
            "hypothesis_raw": "",
            "language": "en",
        }
    )
    assert both_empty["class"] == Q.CLASS_VOID
    assert both_empty["void_reason"] == "empty_reference"

    # 100% insertion (2 extra words against 2-word reference)
    ins_100 = Q.score_utterance(
        {
            "utterance_id": "ins100",
            "pcm_sha256": _digest("ins100"),
            "reference_raw": "hello world",
            "hypothesis_raw": "hello foo bar world",
            "language": "en",
        }
    )
    assert ins_100["substitutions"] == 0
    assert ins_100["deletions"] == 0
    assert ins_100["insertions"] == 2
    assert ins_100["wer_percent"] == 100.0


def test_planted_stt5_scorer_bugs_all_caught():
    suite = Q.run_planted_bug_checks()
    assert suite["total"] == 8
    assert suite["passed"] == 8
    assert suite["all_passed"] is True
    for chk in suite["checks"]:
        assert chk["passed"] is True, f"Planted bug check failed: {chk}"


def test_pooled_wer_and_bootstrap_determinism():
    rows = [
        Q.score_utterance(
            {
                "utterance_id": "u1",
                "pcm_sha256": _digest("u1"),
                "reference_raw": "one two three four",
                "hypothesis_raw": "one x three four",
                "language": "en",
            }
        ),
        Q.score_utterance(
            {
                "utterance_id": "u2",
                "pcm_sha256": _digest("u2"),
                "reference_raw": "five six",
                "hypothesis_raw": "five six",
                "language": "en",
            }
        ),
    ]
    agg = Q.pooled_corpus_metrics(rows, resamples=500, seed=42)
    assert agg["errors"] == 1
    assert agg["reference_tokens"] == 6
    assert agg["wer_percent"] == pytest.approx(round(100.0 / 6.0, 6))
    agg2 = Q.pooled_corpus_metrics(rows, resamples=500, seed=42)
    assert agg["ci95"] == agg2["ci95"]


def test_replay_dir_modes_and_absent_reporting(tmp_path: Path):
    # 1. Absent directory
    absent = Q.replay_directory(tmp_path / "does_not_exist")
    assert absent["retained_transcripts_present"] is False
    assert absent["status"] == "ABSENT"

    # 2. Empty directory
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    empty_res = Q.replay_directory(empty_dir)
    assert empty_res["retained_transcripts_present"] is False
    assert empty_res["status"] == "ABSENT"

    # 3. Generic JSONL manifest replay
    gen_dir = tmp_path / "generic_replay"
    gen_dir.mkdir()
    (gen_dir / "sample.jsonl").write_text(
        json.dumps({"utterance_id": "g1", "reference": "hello world", "hypothesis": "hello word"})
        + "\n",
        encoding="utf-8",
    )
    gen_res = Q.replay_directory(gen_dir)
    assert gen_res["retained_transcripts_present"] is True
    assert gen_res["status"] == "PASS"
    assert gen_res["summary"]["errors"] == 1
    assert gen_res["summary"]["reference_tokens"] == 2
    assert "/tmp/" not in json.dumps(gen_res)

    # 4. Score-output directory realignment & mismatch detection
    score_dir = tmp_path / "score_out"
    score_dir.mkdir()
    per_utt = [
        {
            "utterance_id": "s1",
            "language": "en",
            "reference_normalised": "alpha beta",
            "hypothesis_normalised": "alpha gamma",
            "substitutions": 1,
            "deletions": 0,
            "insertions": 0,
            "errors": 1,
            "reference_tokens": 2,
        }
    ]
    (score_dir / "per-utterance-arm-v1.json").write_text(json.dumps(per_utt), encoding="utf-8")
    (score_dir / "validation-score.json").write_text(
        json.dumps({"cells": {"arm|auto|stt_norm/v1|en": {"errors": 1, "reference_tokens": 2, "wer_percent": 50.0}}}),
        encoding="utf-8",
    )
    score_res = Q.replay_directory(score_dir)
    assert score_res["status"] == "PASS"
    assert score_res["alignment_mismatches"] == 0
    assert score_res["filed_cell_mismatches"] == 0

    # 5. Synthetic native ledger replay (preserving unknown + rc=0 empty decode error)
    nat_dir = tmp_path / "native_ledger"
    vr = nat_dir / "validation-results"
    (vr / "chunks").mkdir(parents=True)
    clips = [
        {
            "clip_id": "en_us:clipA.wav",
            "pcm_sha256": _digest("pcmA"),
            "wav_sha256": _digest("wavA"),
            "frames": 16000,
            "language": "en_us",
            "reference_raw": "one two",
        },
        {
            "clip_id": "en_us:clipB.wav",
            "pcm_sha256": _digest("pcmB"),
            "wav_sha256": _digest("wavB"),
            "frames": 16000,
            "language": "en_us",
            "reference_raw": "three four five",
        },
    ]
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"records": clips}), encoding="utf-8")
    for rec in clips:
        key = _digest(rec["clip_id"])
        (vr / "chunks" / f"{key}.chunks.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "id": rec["clip_id"],
                    "original_pcm_sha256": rec["pcm_sha256"],
                    "original_wav_sha256": rec["wav_sha256"],
                    "n_samples": 16000,
                    "chunks": [{"index": 0, "start_sample": 0, "end_sample": 16000}],
                }
            ),
            encoding="utf-8",
        )
    # Unit for c1r0 clipA: rc=0 empty txt (decode_error); clipB: missing result (unknown)
    u_a = _digest("c1r0|auto|en_us:clipA.wav|0")
    u_b = _digest("c1r0|auto|en_us:clipB.wav|0")
    (vr / f"{u_a}.exposure.json").write_text(json.dumps({"binding": {}}), encoding="utf-8")
    (vr / f"{u_b}.exposure.json").write_text(json.dumps({"binding": {}}), encoding="utf-8")
    (vr / f"{u_a}.txt").write_text("", encoding="utf-8")
    (vr / f"{u_a}.stdout").write_text("", encoding="utf-8")
    (vr / f"{u_a}.stderr").write_text("", encoding="utf-8")
    (vr / f"{u_a}.result.json").write_text(
        json.dumps(
            {
                "rc": 0,
                "reaped": True,
                "timedout": False,
                "txt_sha256": Q.sha256_text(""),
                "stdout_sha256": Q.sha256_text(""),
                "stderr_sha256": Q.sha256_text(""),
            }
        ),
        encoding="utf-8",
    )
    # Create empty exposures for remaining unified settings so replay completes cleanly.
    for setting in ("c1r1", "c2r2", "c2r4", "c7r7", "c13r13"):
        for rec in clips:
            uid = _digest(f"{setting}|auto|{rec['clip_id']}|0")
            (vr / f"{uid}.exposure.json").write_text(json.dumps({"binding": {}}), encoding="utf-8")

    nat_res = Q.replay_directory(vr, manifest_path=manifest_p)
    assert nat_res["status"] == "PASS"
    assert nat_res["rc0_empty_decode_failures"] == 1
    assert nat_res["unknown_units_preserved"] == 11
    c1r0_v1 = nat_res["cells"]["c1r0|auto|stt_norm/v1|en"]
    assert c1r0_v1["errors"] == 5
    assert c1r0_v1["reference_tokens"] == 5
    assert c1r0_v1["unknown_utterances"] == 1
    assert c1r0_v1["unknown_reference_tokens"] == 3
    assert c1r0_v1["taxonomy_outcome"] == "FAIL"


def test_json_hygiene_enforcement():
    assert Q.check_json_hygiene({"ok": 1.123456, "list": [1, 2, "clean"]}) == []
    assert "forbidden_tmp_path" in Q.check_json_hygiene({"p": "/tmp/leak.json"})
    assert "forbidden_tmp_path" in Q.check_json_hygiene({"p": "/mnt/raid0/llm/tmp/leak"})
    assert "forbidden_12_to_19_digit_token" in Q.check_json_hygiene({"id": "9" * 12})
    assert "forbidden_belief_tag" in Q.check_json_hygiene({"tag": "[belief: cc]"})
    assert "forbidden_belief_tag" in Q.check_json_hygiene({"tag": "[no-belief: reason]"})
    assert any(v.startswith("float_gt_6_decimals") for v in Q.check_json_hygiene({"x": 0.1234567}))
    assert any(v.startswith("non_finite_float") for v in Q.check_json_hygiene({"x": math.nan}))
    with pytest.raises(Q.QualifierError):
        Q.assert_json_hygiene({"bad": "/tmp/x"})
    assert "/tmp/" not in Q.sanitize_path_label(Path("/mnt/raid0/llm/tmp/foo/bar"))


def test_cli_self_test_and_replay_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out_json = tmp_path / "self_test.json"
    rc = Q.main(["--self-test", "--output", str(out_json)])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["all_passed"] is True
    assert parsed["inference_executed"] is False
    assert Q.check_json_hygiene(parsed) == []
    assert out_json.is_file()

    # Absent replay-dir via CLI
    rc2 = Q.main(["--replay-dir", str(tmp_path / "missing")])
    assert rc2 == 0
    parsed2 = json.loads(capsys.readouterr().out)
    assert parsed2["status"] == "ABSENT"
    assert parsed2["retained_transcripts_present"] is False
