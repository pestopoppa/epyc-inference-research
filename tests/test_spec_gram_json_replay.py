"""Unit tests for scripts/benchmark/spec_gram_json_replay.py."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import spec_gram_json_replay as S  # noqa: E402


def _write_tap_fixture(tmp_path: Path) -> tuple[Path, Path]:
    tap = tmp_path / "tap.jsonl"
    sc = tmp_path / "serving_calls.jsonl"

    td_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["answers"],
        "properties": {
            "answers": {
                "type": "object",
                "additionalProperties": False,
                "required": ["q1"],
                "properties": {
                    "q1": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["choice", "probabilities", "confidence"],
                        "properties": {
                            "choice": {"type": "string", "enum": ["yes", "no"]},
                            "probabilities": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["yes", "no"],
                                "properties": {
                                    "yes": {"type": "number"},
                                    "no": {"type": "number"},
                                },
                            },
                            "confidence": {"type": "number"},
                        },
                    }
                },
            }
        },
    }
    td_prompt = (
        "Answer every question in the catalogue below in ONE pass.\n\n"
        "RESPONSE JSON SCHEMA (authoritative):\n"
        + json.dumps(td_schema, sort_keys=True)
    )
    td_reply = json.dumps(
        {
            "answers": {
                "q1": {
                    "choice": "yes",
                    "probabilities": {"yes": 0.9, "no": 0.1},
                    "confidence": 0.9,
                }
            }
        }
    )

    rv_prompt = "Review plan. Reply JSON ONLY:\n..."
    rv_reply = json.dumps({"d": "ok", "s": 0.95, "f": "Looks clean."})

    rep_prompt = (
        "[system]\nConvert the reply given as the user message into exactly one JSON "
        "value matching the given schema.\n\n[user]\n51"
    )
    rep_reply = '{"result": 51}'

    events = [
        {"event": "start", "ts": "2026-10-01T00:00:00Z", "request_id": "td1", "role": "frontdoor", "prompt": td_prompt},
        {"event": "chunk", "request_id": "td1", "text": td_reply},
        {"event": "timings", "request_id": "td1", "tokens": 30},
        {"event": "start", "ts": "2026-10-01T00:01:00Z", "request_id": "rv1", "role": "architect_critic", "prompt": rv_prompt},
        {"event": "chunk", "request_id": "rv1", "text": rv_reply},
        {"event": "timings", "request_id": "rv1", "tokens": 15},
        {"event": "start", "ts": "2026-10-01T00:02:00Z", "request_id": "api-rep1", "role": "frontdoor", "prompt": rep_prompt},
        {"event": "chunk", "request_id": "api-rep1", "text": rep_reply},
        {"event": "timings", "request_id": "api-rep1", "tokens": 5},
        {"event": "start", "ts": "2026-10-01T00:03:00Z", "request_id": "free1", "role": "frontdoor", "prompt": "Plain question"},
        {"event": "chunk", "request_id": "free1", "text": "Plain answer"},
        {"event": "timings", "request_id": "free1", "tokens": 50},
    ]
    tap.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    sc_rows = [
        {
            "record_id": "sc1",
            "role": "frontdoor",
            "caller": {"request_constraints": ["json_schema"]},
            "timings": {"predicted_n": 20},
        },
        {
            "record_id": "sc2",
            "role": "frontdoor",
            "caller": {"request_constraints": []},
            "timings": {"predicted_n": 80},
        },
    ]
    sc.write_text("\n".join(json.dumps(r) for r in sc_rows) + "\n", encoding="utf-8")
    return tap, sc


def test_summarize_run_lengths_quantiles():
    runs = collections.Counter({1: 2, 2: 1, 5: 1})
    summary = S.summarize_run_lengths(runs)
    assert summary["count"] == 4
    assert summary["mean"] == pytest.approx(2.25)
    assert summary["p50"] == pytest.approx(1.5)
    assert summary["max"] == 5
    assert summary["histogram"] == {"1": 2, "2": 1, "5": 1}


def test_sanitize_no_tmp_paths_rejects_tmp():
    with pytest.raises(ValueError, match="/tmp/"):
        S.sanitize_no_tmp_paths({"bad": "/mnt/raid0/llm/tmp/file.jsonl"})
    ok = S.sanitize_no_tmp_paths({"good": "epyc_orchestrator_tap_corpus"})
    assert ok["good"] == "epyc_orchestrator_tap_corpus"


def test_load_tap_samples_and_replay_all_six_classes(tmp_path: Path):
    tap, sc = _write_tap_fixture(tmp_path)
    out = S.run_replay(
        tap_log=tap,
        serving_calls_log=sc,
        tokenizer_json=S.DEFAULT_TOKENIZER,
        site=S.DEFAULT_LLG_SITE,
    )
    assert out["inference_executed"] is False
    assert out["gpu_touched"] is False
    assert set(out["classes"].keys()) == set(S.PRODUCTION_CLASSES)

    # Populated classes
    td = out["classes"]["typed_decisions"]
    assert td["n_samples"] == 1
    assert td["replayed_ok"] == 1
    assert td["serving_token_share"] == pytest.approx(0.30)
    assert 0.0 <= td["forced_token_share"] <= 1.0
    assert 0.0 <= td["single_allowed_token_share"] <= 1.0

    rv = out["classes"]["review_schemas"]
    assert rv["n_samples"] == 1
    assert rv["replayed_ok"] == 1
    assert rv["serving_token_share"] == pytest.approx(0.15)

    rep = out["classes"]["structured_output_repair"]
    assert rep["n_samples"] == 1
    assert rep["replayed_ok"] == 1
    assert rep["serving_token_share"] == pytest.approx(0.05)

    # Zero-hit classes disclose zero serving hits honestly
    for zero_cls in ("repl_routing", "plan_steps", "consultation"):
        row = out["classes"][zero_cls]
        assert row["n_samples"] == 0
        assert row["retained_outputs_present"] is False
        assert row["serving_token_share"] == 0.0
        assert "0 retained" in row["disclosure"]

    # Serving calls audit
    audit = out["inputs"]["serving_calls_audit"]
    assert audit["total_rows"] == 2
    assert audit["json_schema_rows"] == 1
    assert audit["json_schema_serving_token_share"] == pytest.approx(0.20)

    # Structural probes cover all unhit classes
    assert "plan_steps.proactive_plan_steps" in out["schema_structural_probes"]
    assert "consultation.critique_plan" in out["schema_structural_probes"]
    assert "repl_routing.delegate_output_schema_probe" in out["schema_structural_probes"]


def test_real_llguidance_engine_active_and_receipt_has_no_tmp():
    receipt_path = Path(S.DEFAULT_OUT)
    if not (Path(S.DEFAULT_LLG_SITE).exists() and Path(S.DEFAULT_TOKENIZER).exists()):
        pytest.skip("llguidance site or tokenizer not present")
    ctx = S.load_engine(S.DEFAULT_TOKENIZER, S.DEFAULT_LLG_SITE)
    assert ctx.llguidance_available is True
    assert ctx.fallback_used is False

    res = S.replay_one_llg(
        ctx,
        S.REVIEW_PLAN_ABBREV_SCHEMA,
        '{"d":"ok","s":0.9,"f":"clean"}',
        whitespace_flexible=True,
    )
    assert res["ok"] is True
    assert res["tokens"] > 0
    assert res["single_allowed"] >= 1
    if receipt_path.exists():
        assert "/tmp/" not in receipt_path.read_text(encoding="utf-8")
