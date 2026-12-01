"""Tests for CT-14 & CT-15 blank-turn forensics parser, classifier, and receipt."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = RESEARCH_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import ct14_ct15_blank_turn_forensics as mod  # noqa: E402

_LONG_DIGITS_RX = re.compile(r"(?<!\d)\d{12,19}(?!\d)")


def _make_turn(
    request_id: str,
    *,
    role: str = "frontdoor",
    port: int = 8070,
    duration_s: float = 1.0,
    chunk_chars: int = 0,
    response_chars: int = 0,
    tokens: int | None = None,
    has_timings: bool = False,
    has_metadata: bool = False,
    completion_reason: str | None = None,
    client_tool_calls: list[str] | None = None,
) -> mod.TapTurn:
    t0 = 1790000000.0
    return mod.TapTurn(
        request_id=request_id,
        role=role,
        port=port,
        ts_start="2026-10-01T10:00:00+00:00",
        ts_end="2026-10-01T10:00:40+00:00",
        t0=t0,
        t1=t0 + duration_s,
        chunk_chars=chunk_chars,
        response_chars=response_chars,
        tokens=tokens,
        prompt_ms=0.0 if has_timings else None,
        gen_ms=duration_s * 1000.0 if has_timings else None,
        tps=(tokens / duration_s) if (has_timings and tokens) else (0.0 if has_timings else None),
        total_s=duration_s if has_timings else None,
        prompt_tokens=None,
        has_timings=has_timings,
        has_metadata=has_metadata,
        completion_reason=completion_reason,
        client_tool_calls=list(client_tool_calls or []),
        task_id="chat-test",
        parent_request_id="parent-test",
        pid=1234,
        topology_hash="abc123",
        prompt_len=100,
        prompt_preview="prompt",
        request_keys={},
    )


def _walk_floats(obj: Any) -> list[float]:
    floats: list[float] = []
    if isinstance(obj, float):
        floats.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            floats.extend(_walk_floats(v))
    elif isinstance(obj, list):
        for v in obj:
            floats.extend(_walk_floats(v))
    return floats


def test_classify_budget_exhausted_thinking_via_hint_and_tap() -> None:
    turn_via_hint = _make_turn(
        "r-think-1",
        role="coder_escalation",
        port=8083,
        duration_s=39.95,
        tokens=768,
        has_timings=True,
    )
    assert (
        mod.classify_blank_turn(turn_via_hint, completion_reason_hint="length")
        == "budget_exhausted_thinking"
    )

    turn_via_tap = _make_turn(
        "r-think-2",
        role="coder_escalation",
        port=8083,
        duration_s=41.1,
        tokens=768,
        has_timings=True,
        completion_reason="length",
    )
    assert mod.classify_blank_turn(turn_via_tap) == "budget_exhausted_thinking"


def test_classify_tool_call_only() -> None:
    turn = _make_turn(
        "r-tool-1",
        role="frontdoor",
        port=8070,
        duration_s=18.2,
        tokens=110,
        has_timings=True,
        has_metadata=True,
        client_tool_calls=["read", "read"],
    )
    assert mod.classify_blank_turn(turn) == "tool_call_only"


def test_classify_timeout_blank_turns() -> None:
    read_timeout_turn = _make_turn(
        "r-to-180",
        role="frontdoor",
        port=8070,
        duration_s=180.12,
        tokens=0,
        has_timings=True,
        has_metadata=True,
    )
    assert mod.classify_blank_turn(read_timeout_turn, timeout_hint=True) == "timeout_read_or_http"
    assert mod.classify_blank_turn(read_timeout_turn) == "timeout_read_or_http"

    lock_timeout_turn = _make_turn(
        "r-to-60",
        role="frontdoor",
        port=8070,
        duration_s=60.25,
        tokens=None,
        has_timings=False,
        has_metadata=False,
    )
    assert mod.classify_blank_turn(lock_timeout_turn) == "timeout_lock_or_gateway"


def test_classify_non_blank_and_short_empty() -> None:
    non_blank = _make_turn("r-ok", chunk_chars=12, duration_s=40.0)
    assert mod.classify_blank_turn(non_blank) == "non_blank"

    short_empty = _make_turn("r-short", duration_s=1.5, tokens=0, has_timings=True)
    assert mod.classify_blank_turn(short_empty) == "empty_other"


def test_synthetic_end_to_end_forensics(tmp_path: Path) -> None:
    tap_path = tmp_path / "tap.jsonl"
    orch_log = tmp_path / "orchestrator.log"
    s8070_log = tmp_path / "llama-8070.log"
    s8083_log = tmp_path / "llama-8083.log"
    ri18_ans = tmp_path / "answers.jsonl"
    c95_res = tmp_path / "result.json"
    c95_win = tmp_path / "server-8083-window.log"

    tap_events = [
        # 8070: 1 tool-call-only <30s, 1 180s read timeout, 1 60s lock timeout, 1 non-blank
        {
            "event": "start",
            "ts": "2026-09-26T17:49:37+00:00",
            "ts_epoch": 1790444977.0,
            "request_id": "t-tool",
            "role": "frontdoor",
            "port": 8070,
            "prompt": "opencode",
            "prompt_len": 8,
        },
        {
            "event": "metadata",
            "ts": "2026-09-26T17:49:45+00:00",
            "ts_epoch": 1790444985.0,
            "request_id": "t-tool",
            "client_tool_calls": ["read"],
        },
        {
            "event": "end",
            "ts": "2026-09-26T17:49:45+00:00",
            "ts_epoch": 1790444985.0,
            "request_id": "t-tool",
        },
        {
            "event": "start",
            "ts": "2026-10-01T07:05:00+00:00",
            "ts_epoch": 1790838300.0,
            "request_id": "t-180",
            "role": "frontdoor",
            "port": 8070,
            "prompt": "math problem",
            "prompt_len": 12,
        },
        {
            "event": "metadata",
            "ts": "2026-10-01T07:05:00+00:00",
            "ts_epoch": 1790838300.1,
            "request_id": "t-180",
            "request_keys": {"x_session_id": "ri18-s1"},
        },
        {
            "event": "timings",
            "ts": "2026-10-01T07:08:00+00:00",
            "ts_epoch": 1790838480.1,
            "request_id": "t-180",
            "tokens": 0,
            "prompt_ms": 0.0,
            "gen_ms": 0.0,
            "tps": 0.0,
            "total_s": 0.0,
        },
        {
            "event": "end",
            "ts": "2026-10-01T07:08:00+00:00",
            "ts_epoch": 1790838480.1,
            "request_id": "t-180",
        },
        {
            "event": "start",
            "ts": "2026-09-24T13:41:11+00:00",
            "ts_epoch": 1790257271.0,
            "request_id": "t-60",
            "role": "frontdoor",
            "port": 8070,
            "prompt": "Simple questions",
            "prompt_len": 16,
        },
        {
            "event": "end",
            "ts": "2026-09-24T13:42:11+00:00",
            "ts_epoch": 1790257331.2,
            "request_id": "t-60",
        },
        # 8083 coder_escalation: 1 thinking-exhausted burst turn
        {
            "event": "start",
            "ts": "2026-10-01T17:41:28+00:00",
            "ts_epoch": 1790876488.0,
            "request_id": "c95:1",
            "parent_request_id": "c95",
            "task_id": "chat-abc",
            "role": "coder_escalation",
            "port": 8083,
            "prompt": "kernel opt",
            "prompt_len": 100,
        },
        {
            "event": "timings",
            "ts": "2026-10-01T17:42:08+00:00",
            "ts_epoch": 1790876528.0,
            "request_id": "c95:1",
            "tokens": 768,
            "prompt_ms": 0.0,
            "gen_ms": 39950.0,
            "tps": 19.224,
            "total_s": 39.95,
        },
        {
            "event": "end",
            "ts": "2026-10-01T17:42:08+00:00",
            "ts_epoch": 1790876528.0,
            "request_id": "c95:1",
        },
    ]
    tap_path.write_text("\n".join(json.dumps(e) for e in tap_events) + "\n", encoding="utf-8")
    orch_log.write_text(
        "\n".join(
            [
                "llama POST /v1/chat/completions start role=frontdoor prompt_chars=12 max_tokens=16384 timeout=180",
                "RuntimeError: Inference failed: chat_completions failed: timed out",
                "WARNING:src.backends.llama_server:Empty chat_completions stream after 40.0s for coder_escalation (completion_reason=length)",
                "WARNING:src.api.health_tracker:Circuit opened for http://localhost:8083 (3 consecutive failures)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    s8070_log.write_text(
        "0.00.002 I srv load_model: loading model '/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf'\n",
        encoding="utf-8",
    )
    s8083_log.write_text(
        "0.00.038 I srv load_model: loading model '/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf'\n",
        encoding="utf-8",
    )
    ri18_ans.write_text(
        json.dumps({"session_id": "ri18-s1", "http_status": 502, "suite": "gpqa", "stratum": "S1"})
        + "\n",
        encoding="utf-8",
    )
    c95_res.write_text(
        json.dumps({"context": "C2", "arm": "orv", "rep": 1, "status": "no_answer", "native": {"role_history": ["architect_critic", "coder_escalation"]}}),
        encoding="utf-8",
    )
    c95_win.write_text(
        "325.26 I slot print_timing: id 0 | task 125 | prompt eval time = 20655.96 ms / 16930 tokens (1.22 ms/tok, 819.62 t/s)\n"
        "325.26 I slot print_timing: id 0 | task 125 | eval time = 19200.63 ms / 768 tokens (25.00 ms/tok, 40.00 t/s)\n"
        "325.26 I slot print_timing: id 0 | task 125 | total time = 39856.59 ms / 17698 tokens\n",
        encoding="utf-8",
    )

    receipt = mod.build_forensics_receipt(
        tap_path=tap_path,
        orch_log=orch_log,
        server_8070_log=s8070_log,
        server_8083_log=s8083_log,
        launches_path=tmp_path / "missing_launches.jsonl",
        serving_calls_path=tmp_path / "missing_serving.jsonl",
        ri18_answers_path=ri18_ans,
        ri18_manifest_path=tmp_path / "missing_manifest.json",
        c95_tap_path=tmp_path / "missing_c95_tap.jsonl",
        c95_result_path=c95_res,
        c95_server_window_path=c95_win,
        tap_backup_log_path=tmp_path / "missing_backup.log",
    )

    assert receipt["ct14"]["blank_lt_30s"]["classifications"] == {"tool_call_only": 1}
    assert receipt["ct14"]["blank_ge_30s"]["count"] == 2
    assert receipt["ct14"]["blank_ge_30s"]["classifications"] == {
        "timeout_read_or_http": 1,
        "timeout_lock_or_gateway": 1,
    }
    assert receipt["ct14"]["ri18_corroboration"]["exact_session_set_match"] is True
    assert receipt["ct15"]["burst_turns"][0]["classification"] == "budget_exhausted_thinking"
    assert receipt["ct15"]["burst_turns"][0]["server_eval_tokens"] == 768
    assert mod.check_hygiene(receipt) == []


def test_durable_receipt_schema_and_hygiene() -> None:
    receipt_path = mod.DEFAULT_OUTPUT_PATH
    if not receipt_path.is_file():
        pytest.skip(f"Durable receipt not yet generated at {receipt_path}")
    raw = receipt_path.read_text(encoding="utf-8")
    data = json.loads(raw)

    assert data["receipt_schema"] == "epyc.ct14_ct15_blank_turn_forensics.v1"
    assert data["gpu_touches"] == 0
    assert data["live_inference_executed"] is False
    assert mod.check_hygiene(data) == []
    assert "/tmp/" not in raw
    assert _LONG_DIGITS_RX.findall(raw) == []

    for f in _walk_floats(data):
        assert round(f, 6) == f

    assert data["ct14"]["with_end_turns"] == 1117
    assert data["ct14"]["blank_ge_30s"]["count"] == 73
    assert data["ct14"]["ri18_corroboration"]["exact_session_set_match"] is True
    assert data["ct15"]["with_end_turns"] == 36
    assert data["ct15"]["blank_ge_30s_count"] == 3
    assert len(data["ct15"]["burst_turns"]) == 3
    assert all(t["classification"] == "budget_exhausted_thinking" for t in data["ct15"]["burst_turns"])
