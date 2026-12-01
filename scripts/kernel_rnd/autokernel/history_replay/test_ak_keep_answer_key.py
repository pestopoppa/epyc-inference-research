"""Unit and artifact-integrity tests for AK-KEEP-ANSWER-KEY."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autokernel.history_replay import ak_keep_answer_key as ak


def _synth_keep(
    seq: int,
    recorded_at: str,
    label: str,
    *,
    effect_pct: float = 2.0,
    decisive: bool = False,
    noise_floor_pct: float | None = 4.0,
    drifting: bool = False,
    stop_reason: str | None = None,
    is_runtime: bool = False,
    exp_serving_source: bool = True,
    surface_kind: str = "cpu_serving",
    anchor: list[float] | None = None,
    cand: list[float] | None = None,
    cross_target_passed: bool | None = None,
) -> dict:
    a = anchor if anchor is not None else [100.0] * 5
    c = cand if cand is not None else [100.0 * (1.0 + effect_pct / 100.0)] * 5
    stats = ak._pair_stats(a, c)
    return {
        "seq": seq,
        "attempt_id": f"att-{seq:04d}",
        "recorded_at": recorded_at,
        "store_tag": "ds41-main" if exp_serving_source else "gpu-loop-memory",
        "surface_kind": surface_kind,
        "mechanism_id": f"akm-synth-{seq}",
        "commit": f"{seq:010x}",
        "is_runtime": is_runtime,
        "experimental_serving_source": exp_serving_source,
        "label": label,
        "failure_mode": "failed_serving_gate" if label == "failed" else None,
        "cross_target_passed": cross_target_passed,
        "keep_time": {
            "effect": effect_pct / 100.0,
            "effect_pct": effect_pct,
            "decisive": decisive,
            "noise_floor_pct": noise_floor_pct,
            "effect_to_floor_ratio": (effect_pct / noise_floor_pct) if noise_floor_pct else None,
            "drifting": drifting,
            "pairs": len(a),
            "stop_reason": stop_reason,
            "anchor_samples": a,
            "candidate_samples": c,
            **stats,
        },
    }


def test_current_keep_gate_matches_loop_py_contract():
    # Experimental serving source sub-floor positive is kept under accumulate_valid_positive=True
    assert ak.current_keep_gate(_synth_keep(1, "2026-10-01T00:00:00Z", "failed", effect_pct=0.5, decisive=False))
    # Runtime sub-floor positive is rejected (runtime_pair is not None)
    assert not ak.current_keep_gate(
        _synth_keep(2, "2026-10-01T00:00:00Z", "held", effect_pct=0.5, decisive=False, is_runtime=True, exp_serving_source=False)
    )
    # GPU bench sub-floor positive is rejected
    assert not ak.current_keep_gate(
        _synth_keep(3, "2026-09-01T00:00:00Z", "held", effect_pct=0.5, decisive=False, exp_serving_source=False, surface_kind="gpu_bench")
    )
    # Drifting is rejected even when decisive=True
    assert not ak.current_keep_gate(
        _synth_keep(4, "2026-10-01T00:00:00Z", "failed", effect_pct=5.0, decisive=True, drifting=True)
    )
    # Futility-stopped comparison is rejected on accumulate path
    assert not ak.current_keep_gate(
        _synth_keep(5, "2026-10-01T00:00:00Z", "failed", effect_pct=0.5, decisive=False, stop_reason="futility")
    )
    # Uncalibrated (noise_floor_pct=None) is rejected on accumulate path
    assert not ak.current_keep_gate(
        _synth_keep(6, "2026-10-01T00:00:00Z", "failed", effect_pct=0.5, decisive=False, noise_floor_pct=None)
    )
    # Non-positive effect is rejected
    assert not ak.current_keep_gate(
        _synth_keep(7, "2026-10-01T00:00:00Z", "failed", effect_pct=-0.1, decisive=False)
    )


def test_split_by_date_is_chronological_and_excludes_unverified():
    rows = [
        _synth_keep(1, "2026-09-01T00:00:00Z", "held"),
        _synth_keep(2, "2026-09-05T00:00:00Z", "failed"),
        _synth_keep(3, "2026-09-10T00:00:00Z", "unverified"),
        _synth_keep(4, "2026-10-01T00:00:00Z", "held"),
        _synth_keep(5, "2026-10-02T00:00:00Z", "failed"),
        _synth_keep(6, "2026-10-03T00:00:00Z", "failed"),
    ]
    tuning, test, unverified = ak.split_by_date(rows)
    assert len(tuning) == 2 and len(test) == 3 and len(unverified) == 1
    assert max(r["recorded_at"] for r in tuning) < min(r["recorded_at"] for r in test)
    assert all(r["split"] == "tuning" for r in tuning)
    assert all(r["split"] == "test" for r in test)
    assert unverified[0]["split"] == "excluded_unverified"


def test_score_gate_confusion_and_rates():
    rows = [
        _synth_keep(1, "2026-10-01T00:00:00Z", "held", effect_pct=6.0, decisive=True),
        _synth_keep(2, "2026-10-02T00:00:00Z", "held", effect_pct=1.0, decisive=False),
        _synth_keep(3, "2026-10-03T00:00:00Z", "failed", effect_pct=0.5, decisive=False),
        _synth_keep(4, "2026-10-04T00:00:00Z", "failed", effect_pct=0.8, decisive=False),
    ]
    cur = ak.score_gate(rows, ak.current_keep_gate)
    assert (cur["tp"], cur["fp"], cur["tn"], cur["fn"]) == (2, 2, 0, 0)
    assert cur["false_keep_rate_fdr"] == pytest.approx(0.5)
    assert cur["false_positive_rate_fpr"] == pytest.approx(1.0)
    assert cur["true_keep_recall"] == pytest.approx(1.0)

    strict = ak.score_gate(rows, ak.strict_decisive_gate)
    assert (strict["tp"], strict["fp"], strict["tn"], strict["fn"]) == (1, 0, 2, 1)
    assert strict["false_keep_rate_fdr"] == pytest.approx(0.0)
    assert strict["false_positive_rate_fpr"] == pytest.approx(0.0)
    assert strict["true_keep_recall"] == pytest.approx(0.5)


def test_json_hygiene_rejects_tmp_and_large_raw_ints():
    ak.check_json_hygiene('{"ok": "1791427396378", "count": 70}')
    with pytest.raises(ValueError, match="/tmp/"):
        ak.check_json_hygiene('{"path": "/mnt/raid0/llm/tmp/foo"}')
    with pytest.raises(ValueError, match="10\\^11"):
        ak.check_json_hygiene('{"ts_ms": 1791427396378}')


def test_committed_answer_key_and_receipt_integrity():
    key_path = ak.DEFAULT_ANSWER_KEY_PATH
    report_path = ak.DEFAULT_REPORT_PATH
    receipt_path = ak.DEFAULT_RECEIPT_PATH
    assert key_path.is_file() and report_path.is_file() and receipt_path.is_file()

    key_text = key_path.read_text(encoding="utf-8")
    receipt_text = receipt_path.read_text(encoding="utf-8")
    ak.check_json_hygiene(key_text, "ak_keep_answer_key_v1.json")
    ak.check_json_hygiene(receipt_text, "AK-KEEP-ANSWER-KEY.json")

    key = json.loads(key_text)
    receipt = json.loads(receipt_text)
    assert key["schema"] == ak.SCHEMA
    assert key["verdict"] == "READY"
    assert key["dataset_summary"]["total_db_keeps"] == 70
    assert key["dataset_summary"]["total_failed"] >= ak.MIN_FAILED_KEEPS_FOR_SCORING
    assert len(key["records"]) == 70
    assert all(len(r["keep_time"]["anchor_samples"]) > 0 for r in key["records"])

    tuning = [r for r in key["records"] if r["split"] == "tuning"]
    test = [r for r in key["records"] if r["split"] == "test"]
    assert tuning and test
    assert max(r["recorded_at"] for r in tuning) < min(r["recorded_at"] for r in test)

    # Stored test-half current keep gate score matches fresh recomputation.
    recomputed = ak.score_gate(test, ak.current_keep_gate)
    assert recomputed == key["gate_scorecards"]["current_keep_gate_deployed"]["test"]
    assert receipt["headline_test_half"]["false_keep_rate_fdr"] == recomputed["false_keep_rate_fdr"]
    assert Path(receipt["artifacts"]["answer_key_json"]["path"]) == key_path
    assert "False-Keep Rate" in report_path.read_text(encoding="utf-8")
