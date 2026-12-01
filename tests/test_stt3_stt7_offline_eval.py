"""Unit tests for offline STT3 acceptance gate & STT7 latency/RTF prediction verifier."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_WORKTREE_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _WORKTREE_ROOT / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import stt3_stt7_offline_eval as EVAL  # noqa: E402
from scripts.speech.stt_bakeoff import scorer  # noqa: E402


def _replace_utt(utts, uid: str, **updates):
    return EVAL._replace_utt(utts, uid, **updates)


def test_stt3_passing_acceptance_and_frozen_whisper_parity():
    fix = EVAL.build_passing_stt3_fixture()
    res = EVAL.evaluate_stt3_gate(**fix)

    assert res["gate"] == "STT3"
    assert res["verdict"] == "PASS"
    assert res["passed"] is True
    assert res["correctness_passed"] is True
    assert res["speed_rank_eligible"] is True
    assert res["speed_passed"] is True
    assert res["parity_passed"] is True
    assert res["failure_reasons"] == []
    assert all(res["gate_checks"].values())

    pin = res["frozen_reference_pin_audit"]
    assert pin["passed"] is True
    assert pin["observed_branch"] == "production-speech-v1"
    assert pin["observed_commit"] == EVAL.FROZEN_WHISPER_COMMIT
    assert pin["observed_ggml_version"] == "0.18.0"

    csum = res["candidate_summary"]
    assert csum["n_utterances"] == 18
    assert csum["pooled_wer_pct"] < 5.0
    assert csum["pooled_cer_pct"] < 3.0
    assert csum["aggregate_rtf"] <= 0.35
    assert csum["rtf_p95"] <= 0.35
    assert csum["latency_p95_ms"] <= 1500.0
    assert csum["silent_tail_drop_count"] == 0
    assert csum["hallucination_loop_count"] == 0
    assert set(csum["per_duration_stratum"]) == {"<5s", "5-10s", "10-20s", ">=20s"}

    for lang in ("en", "it", "de", "fr"):
        lp = res["per_language_parity"][lang]
        assert lp["ci95_contains_zero"] is True
        assert lp["token_identical_fraction"] == pytest.approx(1.0)


def test_stt3_planted_wer_cer_and_paired_ci_failure():
    fix = EVAL.build_passing_stt3_fixture()
    cands = fix["candidate_utterances"]
    for uid in ("en_01", "en_02", "en_03", "en_04", "en_06"):
        cands = _replace_utt(
            cands,
            uid,
            hypothesis_raw="totally wrong words invented here without match",
        )
    res = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res["passed"] is False
    assert res["verdict"] == "FAIL"
    assert res["gate_checks"]["wer_within_threshold"] is False
    assert res["gate_checks"]["cer_within_threshold"] is False
    assert res["gate_checks"]["paired_wer_ci_contains_zero_all_languages"] is False
    assert res["per_language_parity"]["en"]["ci95_contains_zero"] is False


def test_stt3_planted_rtf_and_p95_latency_failure():
    fix = EVAL.build_passing_stt3_fixture()
    cands = _replace_utt(fix["candidate_utterances"], "en_01", wall_time_s=2.4)
    cands = _replace_utt(cands, "en_04", wall_time_s=3.2)
    res = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res["passed"] is False
    assert res["correctness_passed"] is True
    assert res["speed_rank_eligible"] is True
    assert res["speed_passed"] is False
    assert res["gate_checks"]["p95_rtf_within_threshold"] is False
    assert res["gate_checks"]["p95_latency_within_threshold"] is False


def test_stt3_empty_transcript_and_decode_error_refusal_blocks_speed_rank():
    fix = EVAL.build_passing_stt3_fixture()
    cands_empty = _replace_utt(fix["candidate_utterances"], "it_01", hypothesis_raw="   ")
    res_empty = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands_empty,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res_empty["passed"] is False
    assert res_empty["gate_checks"]["empty_transcript_refusal"] is False
    assert res_empty["candidate_summary"]["taxonomy"]["empty"] == 1
    assert res_empty["speed_rank_eligible"] is False

    cands_dec_err = _replace_utt(
        fix["candidate_utterances"], "de_01", decode_status="error", hypothesis_raw=""
    )
    res_dec_err = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands_dec_err,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res_dec_err["passed"] is False
    assert res_dec_err["gate_checks"]["decode_error_refusal"] is False
    assert res_dec_err["candidate_summary"]["taxonomy"]["decode_error"] == 1
    assert res_dec_err["speed_rank_eligible"] is False


@pytest.mark.parametrize(
    "hyp_text",
    [
        " ".join(["thank"] * 7),  # consecutive unigram hallucination
        " ".join(["merci beaucoup"] * 6),  # consecutive bigram hallucination
        "alpha beta gamma " + " ".join(["delta epsilon"] * 5) + " zeta",  # ratio + ngram
    ],
)
def test_stt3_hallucination_loop_refusal(hyp_text: str):
    fix = EVAL.build_passing_stt3_fixture()
    cands = _replace_utt(fix["candidate_utterances"], "fr_02", hypothesis_raw=hyp_text)
    res = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res["passed"] is False
    assert res["gate_checks"]["hallucination_loop_refusal"] is False
    assert res["candidate_summary"]["taxonomy"]["repetition_loop"] >= 1
    assert res["speed_rank_eligible"] is False


def test_stt3_silent_tail_drop_on_pause_clip_refusal():
    fix = EVAL.build_passing_stt3_fixture()
    cands = _replace_utt(
        fix["candidate_utterances"],
        "en_05",
        hypothesis_raw="Wait for the tone then",
    )
    res = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=fix["reference_arm"],
        candidate_utterances=cands,
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res["passed"] is False
    assert res["gate_checks"]["silent_tail_drop_refusal"] is False
    assert res["candidate_summary"]["silent_tail_drop_count"] == 1
    assert res["speed_rank_eligible"] is False


def test_stt3_frozen_whisper_pin_and_cache_refusal():
    fix = EVAL.build_passing_stt3_fixture()
    bad_ref = EVAL.ArmIdentity(
        arm_id="unfrozen_whisper",
        runner_id="whisper.cpp",
        runner_commit="cafe" * 10,
        branch="experimental-dev",
        ggml_version="0.18.0",
    )
    res_pin = EVAL.evaluate_stt3_gate(
        candidate_arm=fix["candidate_arm"],
        reference_arm=bad_ref,
        candidate_utterances=fix["candidate_utterances"],
        reference_utterances=fix["reference_utterances"],
        thresholds=fix["thresholds"],
    )
    assert res_pin["passed"] is False
    assert res_pin["gate_checks"]["frozen_reference_pin_valid"] is False
    assert len(res_pin["frozen_reference_pin_audit"]["reasons"]) == 2

    cached_cand = EVAL.ArmIdentity(
        arm_id="cached_arm",
        runner_id="crispasr",
        runner_commit="abcd" * 10,
        branch="exp",
        ggml_version="0.26.0",
        served_from_cache=True,
    )
    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.evaluate_stt3_gate(
            candidate_arm=cached_cand,
            reference_arm=fix["reference_arm"],
            candidate_utterances=fix["candidate_utterances"],
            reference_utterances=fix["reference_utterances"],
        )


def test_stt7_fitted_and_analytical_prediction_accuracy():
    fix = EVAL.build_passing_stt7_fixture()
    res_fit = EVAL.evaluate_stt7_model(**fix)
    assert res_fit["gate"] == "STT7"
    assert res_fit["verdict"] == "PASS"
    assert res_fit["passed"] is True
    assert all(res_fit["gate_checks"].values())
    assert res_fit["model"]["source"] == "fitted_ols"
    assert res_fit["model"]["intercept_s"] == pytest.approx(0.140, abs=0.01)
    assert res_fit["model"]["slope"] == pytest.approx(0.045, abs=0.002)
    assert res_fit["latency_metrics"]["r2"] > 0.99
    assert res_fit["rtf_metrics"]["r2"] > 0.98
    assert res_fit["ood_summary"]["n_ood"] == 0
    assert res_fit["drift_summary"]["slope_drift_detected"] is False

    res_ana = EVAL.evaluate_stt7_model(
        fix["eval_samples"],
        analytical_intercept_s=0.140,
        analytical_slope=0.045,
        calibration_duration_range_s=(1.5, 26.0),
        thresholds=fix["thresholds"],
    )
    assert res_ana["passed"] is True
    assert res_ana["model"]["source"] == "analytical"
    assert res_ana["latency_metrics"]["mae"] < 0.01


def test_stt7_slope_drift_intercept_shift_and_ood_detection():
    fix = EVAL.build_passing_stt7_fixture()

    # 1. Slope drift: marginal slope doubles from 0.045 -> 0.115
    slope_drift = [
        EVAL.STT7Sample(s.sample_id, s.audio_duration_s, 0.140 + 0.115 * s.audio_duration_s)
        for s in fix["eval_samples"]
    ]
    res_slope = EVAL.evaluate_stt7_model(
        slope_drift,
        calibration_samples=fix["calibration_samples"],
        thresholds=fix["thresholds"],
    )
    assert res_slope["passed"] is False
    assert res_slope["gate_checks"]["slope_drift_within_threshold"] is False
    assert res_slope["drift_summary"]["slope_drift_detected"] is True

    # 2. Intercept shift: fixed overhead jumps from 0.140 -> 0.550 s
    intercept_shift = [
        EVAL.STT7Sample(s.sample_id, s.audio_duration_s, 0.550 + 0.045 * s.audio_duration_s)
        for s in fix["eval_samples"]
    ]
    res_int = EVAL.evaluate_stt7_model(
        intercept_shift,
        calibration_samples=fix["calibration_samples"],
        thresholds=fix["thresholds"],
    )
    assert res_int["passed"] is False
    assert res_int["gate_checks"]["intercept_drift_within_threshold"] is False
    assert res_int["drift_summary"]["intercept_drift_detected"] is True

    # 3. OOD durations: < cal_min and > 30s window boundary
    ood_samples = list(fix["eval_samples"]) + [
        EVAL.STT7Sample("short_ood", audio_duration_s=0.6, wall_time_s=0.22),
        EVAL.STT7Sample("long_ood_36s", audio_duration_s=36.0, wall_time_s=2.45),
    ]
    res_ood = EVAL.evaluate_stt7_model(
        ood_samples,
        calibration_samples=fix["calibration_samples"],
        thresholds=fix["thresholds"],
    )
    assert res_ood["passed"] is False
    assert res_ood["gate_checks"]["ood_fraction_within_threshold"] is False
    assert res_ood["ood_summary"]["n_ood"] == 2
    assert set(res_ood["ood_summary"]["ood_sample_ids"]) == {"short_ood", "long_ood_36s"}
    assert res_ood["in_distribution_latency_metrics"]["mae"] < 0.01


def test_degenerate_and_malformed_inputs_fail_closed():
    fix3 = EVAL.build_passing_stt3_fixture()

    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.evaluate_stt3_gate(
            candidate_arm=fix3["candidate_arm"],
            reference_arm=fix3["reference_arm"],
            candidate_utterances=[],
            reference_utterances=fix3["reference_utterances"],
        )

    # Corpus PCM hash mismatch -> CorpusMismatch (VOID window)
    mismatch_cands = _replace_utt(
        fix3["candidate_utterances"],
        "en_01",
        pcm_sha256="a" * 64,
    )
    with pytest.raises(scorer.CorpusMismatch):
        EVAL.evaluate_stt3_gate(
            candidate_arm=fix3["candidate_arm"],
            reference_arm=fix3["reference_arm"],
            candidate_utterances=mismatch_cands,
            reference_utterances=fix3["reference_utterances"],
        )

    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.parse_stt3_utterance(
            {
                "utterance_id": "u_zero",
                "language": "en",
                "reference_raw": "hello",
                "hypothesis_raw": "hello",
                "audio_duration_s": 0.0,
                "wall_time_s": 0.1,
                "pcm_sha256": "b" * 64,
            }
        )

    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.parse_stt3_utterance(
            {
                "utterance_id": "u_bool",
                "language": "en",
                "reference_raw": "hello",
                "hypothesis_raw": "hello",
                "audio_duration_s": True,
                "wall_time_s": 0.1,
                "pcm_sha256": "b" * 64,
            }
        )

    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.parse_stt7_sample(
            {
                "sample_id": "bad_rtf",
                "audio_duration_s": 4.0,
                "wall_time_s": 1.0,
                "observed_rtf": 0.99,
            }
        )

    with pytest.raises(EVAL.STT3STT7EvalError):
        EVAL.fit_linear_latency_model(
            [
                EVAL.STT7Sample("a", 5.0, 0.35),
                EVAL.STT7Sample("b", 5.0, 0.37),
            ]
        )


def test_json_hygiene_enforcement_and_cli_modes(tmp_path: Path):
    # Construct forbidden patterns dynamically so static precommit hooks stay clean.
    forbidden_tmp = "/" + "tmp" + "/leak.json"
    forbidden_digits = "123456" + "789012"
    forbidden_tag = "[" + "belief" + ": clm_test]"
    dirty = {
        "path": forbidden_tmp,
        "account": forbidden_digits,
        "note": forbidden_tag,
        "fine_float": 0.123456789,
        "nan_val": float("nan"),
    }
    viols = EVAL.check_json_hygiene(dirty)
    assert "forbidden_tmp_path" in viols
    assert "forbidden_vidya_belief_tag" in viols
    assert "contains_12_to_19_digit_token" in viols
    assert any(v.startswith("float_exceeds_6_decimals:") for v in viols)
    assert any(v.startswith("non_finite_float:") for v in viols)

    # CLI --self-test
    out_self = tmp_path / "self_test_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_BENCH_DIR / "stt3_stt7_offline_eval.py"),
            "--self-test",
            "--out",
            str(out_self),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    self_payload = json.loads(out_self.read_text(encoding="utf-8"))
    assert self_payload["self_test_passed"] is True
    assert EVAL.check_json_hygiene(self_payload) == []

    # CLI --replay-json
    fix3 = EVAL.build_passing_stt3_fixture()
    fix7 = EVAL.build_passing_stt7_fixture()
    replay_in = tmp_path / "replay_bundle.json"
    replay_out = tmp_path / "replay_out.json"
    bundle = {
        "stt3": {
            "candidate_arm": fix3["candidate_arm"].to_dict(),
            "reference_arm": fix3["reference_arm"].to_dict(),
            "candidate_utterances": [
                {
                    "utterance_id": u.utterance_id,
                    "language": u.language,
                    "reference_raw": u.reference_raw,
                    "hypothesis_raw": u.hypothesis_raw,
                    "audio_duration_s": u.audio_duration_s,
                    "wall_time_s": u.wall_time_s,
                    "pcm_sha256": u.pcm_sha256,
                    "decode_status": u.decode_status,
                    "is_pause_clip": u.is_pause_clip,
                    "tail_reference_raw": u.tail_reference_raw,
                }
                for u in fix3["candidate_utterances"]
            ],
            "reference_utterances": [
                {
                    "utterance_id": u.utterance_id,
                    "language": u.language,
                    "reference_raw": u.reference_raw,
                    "hypothesis_raw": u.hypothesis_raw,
                    "audio_duration_s": u.audio_duration_s,
                    "wall_time_s": u.wall_time_s,
                    "pcm_sha256": u.pcm_sha256,
                    "decode_status": u.decode_status,
                    "is_pause_clip": u.is_pause_clip,
                    "tail_reference_raw": u.tail_reference_raw,
                }
                for u in fix3["reference_utterances"]
            ],
            "thresholds": fix3["thresholds"].to_dict(),
        },
        "stt7": {
            "calibration_samples": [
                {
                    "sample_id": s.sample_id,
                    "audio_duration_s": s.audio_duration_s,
                    "wall_time_s": s.wall_time_s,
                    "split": s.split,
                }
                for s in fix7["calibration_samples"]
            ],
            "eval_samples": [
                {
                    "sample_id": s.sample_id,
                    "audio_duration_s": s.audio_duration_s,
                    "wall_time_s": s.wall_time_s,
                    "split": s.split,
                }
                for s in fix7["eval_samples"]
            ],
            "thresholds": fix7["thresholds"].to_dict(),
        },
    }
    replay_in.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    proc_r = subprocess.run(
        [
            sys.executable,
            str(_BENCH_DIR / "stt3_stt7_offline_eval.py"),
            "--replay-json",
            str(replay_in),
            "--out",
            str(replay_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_r.returncode == 0, proc_r.stderr
    r_payload = json.loads(replay_out.read_text(encoding="utf-8"))
    assert r_payload["overall_passed"] is True
    assert r_payload["stt3"]["passed"] is True
    assert r_payload["stt7"]["passed"] is True
    assert EVAL.check_json_hygiene(r_payload) == []
