"""Unit and loopback-HTTP tests for the TB-SEM-1 thinking-budget semantics probe."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import tb_sem1_thinking_budget_probe as probe  # noqa: E402

_LONG_DIGIT_TOKEN_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)
_STANDALONE_TMP_RE = re.compile(r"(?<![A-Za-z0-9_])/tmp/")


def _make_chat_response(
    *,
    content: str = "410",
    reasoning_content: str | None = "",
    include_reasoning_key: bool = True,
    finish_reason: str = "stop",
    prompt_tokens: int = 24,
    completion_tokens: int = 16,
    reasoning_tokens: int | None = None,
    model: str = probe.DEFAULT_MODEL_ID,
    include_timings: bool = True,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if include_reasoning_key:
        message["reasoning_content"] = reasoning_content
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    resp: dict[str, Any] = {
        "id": "chatcmpl-tb-sem1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
    if include_timings:
        resp["timings"] = {
            "prompt_n": prompt_tokens,
            "predicted_n": completion_tokens,
            "prompt_ms": 12.5,
            "predicted_ms": 48.25,
        }
    return resp


def _arm_entry(spec: probe.ArmSpec, response: dict[str, Any], prompt: str = probe.DEFAULT_PROMPT) -> dict[str, Any]:
    return {
        "arm_id": spec.arm_id,
        "request_payload": probe.build_arm_payload(spec, prompt=prompt),
        "response": response,
    }


def _assert_json_hygiene(raw_text: str) -> Any:
    parsed = json.loads(raw_text)
    assert not _STANDALONE_TMP_RE.search(raw_text), f"Found /tmp/ in JSON: {raw_text}"
    assert not _LONG_DIGIT_TOKEN_RE.search(raw_text), f"Found 12-19 digit token in JSON: {raw_text}"
    assert not _BELIEF_TAG_RE.search(raw_text), f"Found belief tag in JSON: {raw_text}"

    def _walk_floats(obj: Any) -> None:
        if isinstance(obj, float):
            text = f"{obj:.10f}".rstrip("0").rstrip(".")
            if "." in text:
                assert len(text.split(".")[1]) <= 6, f"Float exceeds 6 decimals: {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_floats(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_floats(v)

    _walk_floats(parsed)
    return parsed


def test_thinking_budget_fields_contract() -> None:
    assert probe.thinking_budget_fields(0) == {}
    assert probe.thinking_budget_fields(8) == {
        "thinking_budget_tokens": 8,
        "reasoning_budget_message": probe.THINK_BUDGET_MESSAGE,
    }
    assert probe.thinking_budget_fields(8, message=None) == {"thinking_budget_tokens": 8}
    with pytest.raises(ValueError):
        probe.thinking_budget_fields(-1)
    with pytest.raises(ValueError):
        probe.thinking_budget_fields(True)


def test_build_arm_payload_protocol_fields() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS
    p1 = probe.build_arm_payload(arm1)
    p2 = probe.build_arm_payload(arm2)
    p3 = probe.build_arm_payload(arm3)

    for p in (p1, p2, p3):
        assert p["messages"] == [{"role": "user", "content": probe.DEFAULT_PROMPT}]
        assert p["temperature"] == 0.0
        assert p["seed"] == 42
        assert p["max_tokens"] == 128
        assert p["stream"] is False

    assert p1["chat_template_kwargs"] == {"enable_thinking": True}
    assert "thinking_budget_tokens" not in p1
    assert "reasoning_budget_message" not in p1

    assert p2["chat_template_kwargs"] == {"enable_thinking": True}
    assert p2["thinking_budget_tokens"] == 8
    assert p2["reasoning_budget_message"] == probe.THINK_BUDGET_MESSAGE

    assert p3["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in p3
    assert "reasoning_budget_message" not in p3


def test_verdict_retire_step3_native_reasoning_content() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS
    records = [
        _arm_entry(
            arm1,
            _make_chat_response(
                reasoning_content="17 * 23 = 391. Adding 19 gives 410.",
                content="410",
                completion_tokens=28,
                reasoning_tokens=20,
            ),
        ),
        _arm_entry(
            arm2,
            _make_chat_response(
                reasoning_content=f"17*23=391.{probe.THINK_BUDGET_MESSAGE}",
                content="410",
                completion_tokens=14,
                reasoning_tokens=8,
            ),
        ),
        _arm_entry(
            arm3,
            _make_chat_response(
                include_reasoning_key=False,
                content="410",
                completion_tokens=3,
                reasoning_tokens=0,
            ),
        ),
    ]
    report = probe.evaluate_tb_sem1_responses(records)
    assert report["verdict"] == probe.VERDICT_RETIRE_STEP3
    assert report["stop_reason"] == "STOP_ON_ANSWER_3_CLEAN_RESPONSES"
    assert report["arms_completed"] == 3
    assert report["arms"][1]["analysis"]["budget_message_detected"] is True
    assert report["arms"][2]["native_fields"]["reasoning_content_present"] is False


def test_verdict_retire_step3_inline_think_fallback_estimated() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS
    records = [
        _arm_entry(
            arm1,
            _make_chat_response(
                reasoning_content="",
                content="<think>17 * 23 = 391, plus 19 = 410.</think>\n410",
                completion_tokens=24,
            ),
        ),
        _arm_entry(
            arm2,
            _make_chat_response(
                reasoning_content="",
                content="<think>17*23=391</think>\n410",
                completion_tokens=12,
            ),
        ),
        _arm_entry(
            arm3,
            _make_chat_response(
                reasoning_content="",
                content="410",
                completion_tokens=2,
            ),
        ),
    ]
    report = probe.evaluate_tb_sem1_responses(records)
    assert report["verdict"] == probe.VERDICT_RETIRE_STEP3
    assert report["arms"][0]["analysis"]["reasoning_source"] == "content_think_tag"
    assert report["arms"][1]["analysis"]["effective_reasoning_tokens"] <= 8


def test_verdict_needs_step3_fix_when_arm3_leaks_reasoning() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS
    for leak_resp in (
        _make_chat_response(
            reasoning_content="Let me think anyway...",
            content="410",
            completion_tokens=14,
        ),
        _make_chat_response(
            reasoning_content="",
            content="<think>\n\n</think>\n410",
            completion_tokens=6,
        ),
    ):
        records = [
            _arm_entry(arm1, _make_chat_response(reasoning_content="17*23=391 + 19 = 410", content="410")),
            _arm_entry(arm2, _make_chat_response(reasoning_content="17*23=391", content="410", reasoning_tokens=6)),
            _arm_entry(arm3, leak_resp),
        ]
        report = probe.evaluate_tb_sem1_responses(records)
        assert report["verdict"] == probe.VERDICT_NEEDS_FIX
        assert "arm3_leaked_reasoning_with_enable_thinking_false" in report["decision_reasons"]


def test_verdict_needs_step3_fix_when_arm2_ignores_budget_8() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS
    records = [
        _arm_entry(arm1, _make_chat_response(reasoning_content="17*23=391 + 19 = 410", content="410")),
        _arm_entry(
            arm2,
            _make_chat_response(
                reasoning_content="Let us carefully work through every digit of 17 * 23 and then add 19 slowly. " * 4,
                content="410",
                completion_tokens=96,
                reasoning_tokens=72,
            ),
        ),
        _arm_entry(arm3, _make_chat_response(reasoning_content="", content="410")),
    ]
    report = probe.evaluate_tb_sem1_responses(records)
    assert report["verdict"] == probe.VERDICT_NEEDS_FIX
    assert any(r.startswith("arm2_ignored_thinking_budget_8:") for r in report["decision_reasons"])


def test_verdict_inconclusive_on_missing_fields_custody_and_no_baseline() -> None:
    arm1, arm2, arm3 = probe.ARM_SPECS

    # Missing timings field -> INCONCLUSIVE_CUSTODY_OR_TRANSPORT
    missing_timings = [
        _arm_entry(arm1, _make_chat_response(reasoning_content="thinking", content="410")),
        _arm_entry(arm2, _make_chat_response(reasoning_content="short", content="410", include_timings=False)),
        _arm_entry(arm3, _make_chat_response(reasoning_content="", content="410")),
    ]
    rep_missing = probe.evaluate_tb_sem1_responses(missing_timings)
    assert rep_missing["verdict"] == probe.VERDICT_INCONCLUSIVE
    assert "thinking_enabled_budget_8:missing:timings" in rep_missing["transport_or_field_issues"]

    # Cross-arm model mismatch -> INCONCLUSIVE_CUSTODY_OR_TRANSPORT
    model_mismatch = [
        _arm_entry(arm1, _make_chat_response(reasoning_content="thinking", content="410", model="model-A")),
        _arm_entry(arm2, _make_chat_response(reasoning_content="short", content="410", model="model-B")),
        _arm_entry(arm3, _make_chat_response(reasoning_content="", content="410", model="model-A")),
    ]
    rep_mismatch = probe.evaluate_tb_sem1_responses(model_mismatch)
    assert rep_mismatch["verdict"] == probe.VERDICT_INCONCLUSIVE
    assert "cross_arm_response_model_mismatch" in rep_mismatch["custody_issues"]

    # Non-thinking arm1 baseline -> INCONCLUSIVE_CUSTODY_OR_TRANSPORT
    no_baseline = [
        _arm_entry(arm1, _make_chat_response(reasoning_content="", content="410")),
        _arm_entry(arm2, _make_chat_response(reasoning_content="", content="410")),
        _arm_entry(arm3, _make_chat_response(reasoning_content="", content="410")),
    ]
    rep_nobase = probe.evaluate_tb_sem1_responses(no_baseline)
    assert rep_nobase["verdict"] == probe.VERDICT_INCONCLUSIVE
    assert "arm1_baseline_produced_no_reasoning" in rep_nobase["decision_reasons"]


def test_local_custody_mismatch_triggers_inconclusive(tmp_path: Path) -> None:
    dummy_bin = tmp_path / "llama-server"
    dummy_bin.write_bytes(b"fake-llama-server-binary")
    custody = probe.collect_local_custody(
        binary_path=str(dummy_bin),
        expected_binary_sha256="0" * 64,
        probe_binary_ver=False,
    )
    assert custody["custody_errors"]
    report = probe.run_live_probe("http://127.0.0.1:9", custody=custody)
    assert report["verdict"] == probe.VERDICT_INCONCLUSIVE
    assert report["stop_reason"] == "FUTILITY_LOCAL_CUSTODY_FAILURE"
    assert report["arms_completed"] == 0


class _MockServerState:
    def __init__(self, *, fail_arm2_status: int | None = None, leak_arm3: bool = False) -> None:
        self.fail_arm2_status = fail_arm2_status
        self.leak_arm3 = leak_arm3
        self.chat_requests: list[dict[str, Any]] = []
        self.get_paths: list[str] = []


def _start_mock_server(state: _MockServerState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            state.get_paths.append(self.path)
            if self.path == "/props":
                body = json.dumps(
                    {
                        "build_info": "b10303-ffc1bac82",
                        "chat_template": "{% if enable_thinking %}<think>{% endif %}",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                body = json.dumps(
                    {"object": "list", "data": [{"id": probe.DEFAULT_MODEL_ID}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req_json = json.loads(raw.decode("utf-8"))
            state.chat_requests.append(req_json)

            enable_thinking = req_json.get("chat_template_kwargs", {}).get("enable_thinking")
            budget = req_json.get("thinking_budget_tokens")

            if enable_thinking is True and budget == 8:
                if state.fail_arm2_status is not None:
                    err_body = json.dumps({"error": "simulated server failure"}).encode("utf-8")
                    self.send_response(state.fail_arm2_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return
                resp = _make_chat_response(
                    reasoning_content=f"17*23=391{probe.THINK_BUDGET_MESSAGE}",
                    content="410",
                    completion_tokens=12,
                    reasoning_tokens=8,
                )
            elif enable_thinking is True and budget is None:
                resp = _make_chat_response(
                    reasoning_content="First compute 17 * 23 = 391. Then add 19 to get 410.",
                    content="410",
                    completion_tokens=26,
                    reasoning_tokens=19,
                )
            elif enable_thinking is False and budget is None:
                resp = _make_chat_response(
                    reasoning_content="" if not state.leak_arm3 else "Sneaky thinking leak",
                    content="<think>leak</think>\n410" if state.leak_arm3 else "410",
                    completion_tokens=10 if state.leak_arm3 else 3,
                    reasoning_tokens=6 if state.leak_arm3 else 0,
                )
            else:
                self.send_response(400)
                self.end_headers()
                return

            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def test_loopback_http_end_to_end_3_arm_retire() -> None:
    state = _MockServerState()
    server, base_url = _start_mock_server(state)
    try:
        custody = probe.collect_local_custody(
            expected_model=probe.DEFAULT_MODEL_ID,
            expected_commit=probe.DEFAULT_COMMIT,
            expected_build=probe.DEFAULT_BUILD,
            probe_binary_ver=False,
        )
        report = probe.run_live_probe(base_url, custody=custody)
    finally:
        server.shutdown()
        server.server_close()

    assert state.get_paths == ["/props", "/v1/models"]
    assert len(state.chat_requests) == 3
    assert "thinking_budget_tokens" not in state.chat_requests[0]
    assert state.chat_requests[1]["thinking_budget_tokens"] == 8
    assert state.chat_requests[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in state.chat_requests[2]

    assert report["verdict"] == probe.VERDICT_RETIRE_STEP3
    assert report["stop_reason"] == "STOP_ON_ANSWER_3_CLEAN_RESPONSES"
    assert report["arms_completed"] == 3
    assert report["custody"]["runtime"]["server_build_info"] == "b10303-ffc1bac82"
    assert len(report["custody"]["runtime"]["server_template_sha256"]) == 64
    assert len(report["arms"][0]["request_sha256"]) == 64
    assert len(report["arms"][0]["response_sha256"]) == 64


def test_loopback_http_stop_on_futility_halts_before_arm3() -> None:
    state = _MockServerState(fail_arm2_status=503)
    server, base_url = _start_mock_server(state)
    try:
        report = probe.run_live_probe(base_url)
    finally:
        server.shutdown()
        server.server_close()

    assert len(state.chat_requests) == 2
    assert report["verdict"] == probe.VERDICT_INCONCLUSIVE
    assert report["stop_reason"] == "FUTILITY_ON_ARM_thinking_enabled_budget_8"
    assert report["arms_completed"] == 2
    assert "thinking_enabled_budget_8:HTTP_503" in report["transport_or_field_issues"]


def test_cli_dry_run_and_replay_and_live_json_hygiene(capsys: Any, tmp_path: Path) -> None:
    rc = probe.main(["--dry-run"])
    assert rc == 0
    dry_stdout = capsys.readouterr().out
    dry_parsed = _assert_json_hygiene(dry_stdout)
    assert dry_parsed["mode"] == "dry_run"
    assert dry_parsed["verdict"] == "DRY_RUN_NOT_EXECUTED"
    assert len(dry_parsed["arms"]) == 3

    # Replay mode -> NEEDS_STEP3_SUPPRESS_FIX via CLI
    arm1, arm2, arm3 = probe.ARM_SPECS
    replay_doc = {
        "arms": [
            _arm_entry(arm1, _make_chat_response(reasoning_content="thinking", content="410")),
            _arm_entry(arm2, _make_chat_response(reasoning_content="short", content="410", reasoning_tokens=8)),
            _arm_entry(arm3, _make_chat_response(reasoning_content="leaked", content="410")),
        ]
    }
    replay_file = tmp_path / "replay.json"
    replay_file.write_text(json.dumps(replay_doc), encoding="utf-8")
    rc_replay = probe.main(["--replay-json", str(replay_file)])
    assert rc_replay == 0
    replay_stdout = capsys.readouterr().out
    replay_parsed = _assert_json_hygiene(replay_stdout)
    assert replay_parsed["verdict"] == probe.VERDICT_NEEDS_FIX

    # Replay mode with --fail-on-inconclusive on missing field
    bad_doc = {
        "arms": [
            _arm_entry(arm1, _make_chat_response(reasoning_content="thinking", content="410", include_timings=False)),
            _arm_entry(arm2, _make_chat_response(reasoning_content="short", content="410")),
            _arm_entry(arm3, _make_chat_response(reasoning_content="", content="410")),
        ]
    }
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(bad_doc), encoding="utf-8")
    rc_bad = probe.main(["--replay-json", str(bad_file), "--fail-on-inconclusive"])
    assert rc_bad == 2
    bad_stdout = capsys.readouterr().out
    bad_parsed = _assert_json_hygiene(bad_stdout)
    assert bad_parsed["verdict"] == probe.VERDICT_INCONCLUSIVE

    # Subprocess CLI --dry-run check
    proc = subprocess.run(
        [sys.executable, str(WORKTREE_ROOT / "scripts/benchmark/tb_sem1_thinking_budget_probe.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    sub_parsed = _assert_json_hygiene(proc.stdout)
    assert sub_parsed["probe_id"] == "TB-SEM-1"

    # Loopback live-endpoint CLI check -> NEEDS_STEP3_SUPPRESS_FIX
    state = _MockServerState(leak_arm3=True)
    server, base_url = _start_mock_server(state)
    try:
        rc_live = probe.main(["--live-endpoint", base_url])
    finally:
        server.shutdown()
        server.server_close()
    assert rc_live == 0
    live_stdout = capsys.readouterr().out
    live_parsed = _assert_json_hygiene(live_stdout)
    assert live_parsed["mode"] == "live_endpoint"
    assert live_parsed["verdict"] == probe.VERDICT_NEEDS_FIX
