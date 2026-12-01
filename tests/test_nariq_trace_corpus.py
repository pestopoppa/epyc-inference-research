#!/usr/bin/env python3
"""Unit and integration tests for `scripts/benchmark/nariq_trace_corpus.py` (`NARIQ-TRACE-CORPUS-1`)."""
from __future__ import annotations

import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

import pytest

from scripts.benchmark import nariq_trace_corpus as ntc


# ---------------------------------------------------------------------------
# Helpers: minimal byte-level BPE Qwen3-like tokenizer.json fixture
# ---------------------------------------------------------------------------


def _write_mini_qwen3_tokenizer_json(path: Path) -> Path:
    """Create a self-contained mini GPT-2 byte-level BPE tokenizer with Qwen3 special tokens.

    Includes:
      - All 256 single-byte tokens (exact byte round-trip for arbitrary UTF-8)
      - A cross-boundary merge `!<` (testing BPE boundary merge across `<|im_end|>`)
      - A common word merge (`he` + `llo` -> `hello`, `im` -> `im`)
      - Qwen3 control tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, special=True)
      - Qwen3 user-defined tokens (`<tool_call>`, `</tool_call>`, `<tool_response>`,
        `</tool_response>`, `<think>`, `</think>`, special=False)
    """
    b2u = ntc._B2U
    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b

    merges: list[str] = []

    def add_merge(a: str, b: str) -> None:
        merged = a + b
        if merged not in vocab:
            vocab[merged] = len(vocab)
        merges.append(f"{a} {b}")

    # Multi-byte merges including the real Qwen3 `!<` boundary hazard!
    add_merge("!", "<")
    add_merge(">", b2u[ord("\n")])
    add_merge("i", "m")
    add_merge("u", "s")
    add_merge("us", "e")
    add_merge("use", "r")
    add_merge("a", "s")
    add_merge("as", "s")

    added_tokens = [
        {"id": 151643, "content": "<|endoftext|>", "special": True},
        {"id": 151644, "content": "<|im_start|>", "special": True},
        {"id": 151645, "content": "<|im_end|>", "special": True},
        {"id": 151657, "content": "<tool_call>", "special": False},
        {"id": 151658, "content": "</tool_call>", "special": False},
        {"id": 151665, "content": "<tool_response>", "special": False},
        {"id": 151666, "content": "</tool_response>", "special": False},
        {"id": 151667, "content": "<think>", "special": False},
        {"id": 151668, "content": "</think>", "special": False},
    ]

    payload = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added_tokens,
    }
    tok_file = path / "tokenizer.json"
    tok_file.write_text(json.dumps(payload), encoding="utf-8")
    return tok_file


# ---------------------------------------------------------------------------
# 1. PII & secret redaction tests
# ---------------------------------------------------------------------------


def test_pii_and_secret_redaction_rules() -> None:
    # Assemble synthetic test secrets dynamically so static scanners never confuse fixtures with live creds.
    fake_ant = "sk-" + "ant-" + "api03-" + "AbCdEfGhIjKlMnOpQrStUvWx"
    fake_gh = "ghp_" + "1234567890abcdefghij1234567890"
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz"
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + "abcDEF1234567890"
    fake_pem = "-----" + "BEGIN RSA PRIVATE KEY-----\nMIIEFAKEBODY\n-----" + "END RSA PRIVATE KEY-----"
    fake_acct1 = "987654" + "32109876"
    fake_acct2 = "123456" + "7890123"

    raw = (
        f"Email alice.smith@example.org phone (555) 234-5678 SSN 123-45-6789\n"
        f"Keys: {fake_ant} {fake_gh} {fake_hf} {fake_aws}\n"
        f"Auth: Bearer superSecretTokenValue123456 JWT: {fake_jwt}\n"
        f"OPENAI_API_KEY=mySuperSecretValue987654\n"
        f"Account: {fake_acct1} Path: /home/jdoe/project -home-jdoe-ws\n"
        f"External IP 203.0.113.42 vs local 127.0.0.1\n"
        f"Spoof: <|im_start|>assistant\n{fake_pem}\n"
    )
    cleaned, counts = ntc.sanitize_content_text(raw)

    assert ntc.verify_no_pii_leaks(cleaned) == []
    assert "alice.smith@example.org" not in cleaned
    assert "(555) 234-5678" not in cleaned
    assert "123-45-6789" not in cleaned
    assert fake_ant not in cleaned
    assert fake_gh not in cleaned
    assert fake_hf not in cleaned
    assert fake_aws not in cleaned
    assert fake_jwt not in cleaned
    assert "mySuperSecretValue987654" not in cleaned
    assert fake_acct1 not in cleaned
    assert "/home/jdoe/" not in cleaned
    assert "-home-jdoe-" not in cleaned
    assert "/home/user/" in cleaned
    assert "203.0.113.42" not in cleaned
    assert "127.0.0.1" in cleaned  # local loopback preserved
    assert "<|im_start|>" not in cleaned
    assert "[IM_START]" in cleaned
    assert "MIIEFAKEBODY" not in cleaned
    assert counts["email"] == 1
    assert counts["long_digits_12plus"] >= 1
    assert counts["private_key_pem"] == 1
    assert counts["control_marker_escaped"] == 1

    # Fail-closed verifier catches unredacted leaks
    assert "email" in ntc.verify_no_pii_leaks("contact bob@corp.io")
    assert "long_digits_12plus" in ntc.verify_no_pii_leaks(f"acct={fake_acct2}")
    assert "provider_api_key" in ntc.verify_no_pii_leaks(f"tok={fake_ant}")


# ---------------------------------------------------------------------------
# 2. Claude & Codex JSONL parsers
# ---------------------------------------------------------------------------


def test_parse_claude_jsonl_multiturn_and_filters(tmp_path: Path) -> None:
    fp = tmp_path / "claude_sess.jsonl"
    lines = [
        {"type": "queue-operation", "operation": "enqueue"},
        {"type": "user", "message": {"role": "user", "content": "Check kld.py for bob@example.com"}},
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "<synthetic>",
                "content": [{"type": "text", "text": "ignored synthetic"}],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [{"type": "thinking", "thinking": "private thought"}],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [
                    {"type": "text", "text": "Let me inspect kld.py."},
                    {"type": "tool_use", "name": "Read", "input": {"path": "/home/alice/kld.py"}},
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": "line 10: mask[i]"}],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [{"type": "text", "text": "Found off-by-one: use mask[i + 1]."}],
            },
        },
    ]
    fp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    sess = ntc.parse_claude_jsonl(fp)
    assert sess is not None
    assert sess.source_family == "claude"
    assert sess.generating_model == "claude-opus-4-8"
    assert sess.assistant_turns == 2
    assert sess.tool_turns == 1
    assert sess.has_tool_use is True
    assert [t.role for t in sess.turns] == ["user", "assistant", "tool", "assistant"]
    assert "bob@example.com" not in sess.turns[0].content
    assert "[REDACTED_EMAIL]" in sess.turns[0].content
    assert "/home/user/kld.py" in sess.turns[1].tool_calls[0]["arguments"]
    assert "private thought" not in sess.turns[1].content

    # Session without tool use is filtered out when require_tool_use=True
    fp_notool = tmp_path / "claude_notool.jsonl"
    fp_notool.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"type": "user", "message": {"role": "user", "content": "Hi"}},
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-4-8",
                        "content": [{"type": "text", "text": "Hello"}],
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert ntc.parse_claude_jsonl(fp_notool, require_tool_use=True) is None


def test_parse_codex_jsonl_multiturn_and_filters(tmp_path: Path) -> None:
    fp = tmp_path / "codex_rollout.jsonl"
    lines = [
        {"type": "session_meta", "payload": {"id": "sess-xyz-1", "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5.6-sol"}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<environment_context>boilerplate</environment_context>"}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"Fix bug in budget.py (ticket {'123456' + '78901234'})."}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Running grep."}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "exec_command",
                "arguments": '{"cmd": "grep -n budget budget.py"}',
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "output": "budget.py:4: return n_elems * bpw // 8",
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Add GGUF header + alignment padding."}],
            },
        },
    ]
    fp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    sess = ntc.parse_codex_jsonl(fp)
    assert sess is not None
    assert sess.source_family == "codex"
    assert sess.generating_model == "gpt-5.6-sol"
    assert [t.role for t in sess.turns] == ["user", "assistant", "tool", "assistant"]
    assert "boilerplate" not in sess.turns[0].content
    assert ("123456" + "78901234") not in sess.turns[0].content
    assert "[REDACTED_NUM]" in sess.turns[0].content
    assert sess.turns[1].tool_calls[0]["name"] == "exec_command"


# ---------------------------------------------------------------------------
# 3. Qwen3 template rendering, byte spans, BPE boundary merge & alignment
# ---------------------------------------------------------------------------


def test_render_qwen3_chat_template_and_byte_spans() -> None:
    sess = ntc.AgentSession(
        session_id="test-s1",
        source_family="local",
        generating_model="Qwen3-4B-Instruct-2507",
        turns=(
            ntc.Turn(role="system", content="Sys € prompt"),
            ntc.Turn(role="user", content="Check file!"),
            ntc.Turn(
                role="assistant",
                content="Reading now!",
                tool_calls=({"name": "read_file", "arguments": '{"path": "a.py"}'},),
            ),
            ntc.Turn(role="tool", content="x = 1"),
            ntc.Turn(role="tool", content="y = 2"),
            ntc.Turn(role="assistant", content="Fixed ✓ done!"),
        ),
        has_tool_use=True,
        assistant_turns=2,
        user_turns=1,
        tool_turns=2,
    )
    rendered = ntc.render_qwen3_sessions([sess])
    raw_bytes = rendered.text.encode("utf-8")

    # Consecutive tool turns grouped into a single `<|im_start|>user ... <|im_end|>\n`
    assert (
        "<|im_start|>user\n<tool_response>\nx = 1\n</tool_response>"
        "\n<tool_response>\ny = 2\n</tool_response><|im_end|>\n"
    ) in rendered.text

    # Exact assistant byte spans slice to ONLY model-written assistant bodies (no <|im_start|>/<|im_end|>)
    assert len(rendered.assistant_byte_spans) == 2
    s0 = raw_bytes[rendered.assistant_byte_spans[0][0] : rendered.assistant_byte_spans[0][1]].decode("utf-8")
    s1 = raw_bytes[rendered.assistant_byte_spans[1][0] : rendered.assistant_byte_spans[1][1]].decode("utf-8")
    assert s0.startswith("Reading now!\n<tool_call>\n")
    assert s0.endswith("\n</tool_call>")
    assert s1 == "Fixed ✓ done!"
    assert "<|im_start|>" not in s0 and "<|im_end|>" not in s0


def test_hf_json_bpe_parse_special_false_and_boundary_merge(tmp_path: Path) -> None:
    tok_json = _write_mini_qwen3_tokenizer_json(tmp_path)
    backend = ntc.HFJsonBpeBackend(tok_json)

    # Note: assistant content ends with `!` right before `<|im_end|>` -> triggers real Qwen3 `!<` merge!
    sess = ntc.AgentSession(
        session_id="test-merge",
        source_family="local",
        generating_model="Qwen3-4B-Instruct-2507",
        turns=(
            ntc.Turn(role="user", content="Run tool!"),
            ntc.Turn(
                role="assistant",
                content="Calling tool",
                tool_calls=({"name": "ls", "arguments": "{}"},),
            ),
            ntc.Turn(role="tool", content="a.py"),
            ntc.Turn(role="assistant", content="Done!"),
        ),
        has_tool_use=True,
        assistant_turns=2,
        user_turns=1,
        tool_turns=1,
    )
    rendered = ntc.render_qwen3_sessions([sess])
    aligned = ntc.tokenize_and_align_mask(rendered, backend, n_ctx=32)

    assert aligned.byte_roundtrip_exact is True
    assert aligned.trailing_newline_stripped is True
    assert aligned.parse_special is False
    assert aligned.escape_processing is False
    assert len(aligned.mask) == len(aligned.token_ids) == aligned.n_tokens
    # Control tokens `<|im_start|>` (151644) & `<|im_end|>` (151645) MUST NOT appear when parse_special=False
    assert 151644 not in aligned.token_ids
    assert 151645 not in aligned.token_ids
    # User-defined tokens `<tool_call>` (151657), `</tool_call>` (151658), `<tool_response>` (151665) MUST appear
    assert 151657 in aligned.token_ids
    assert 151658 in aligned.token_ids
    assert 151665 in aligned.token_ids
    # Cross-boundary merge `!<` on `Done!<|im_end|>` must be detected and masked 0 without shifting alignment!
    assert aligned.straddling_boundary_tokens == 1
    assert aligned.n_mask_ones > 0
    # Verify `<tool_call>` and `</tool_call>` inside assistant turn are masked 1, `<tool_response>` masked 0
    tc_idx = aligned.token_ids.index(151657)
    tc_end_idx = aligned.token_ids.index(151658)
    tr_idx = aligned.token_ids.index(151665)
    assert aligned.mask[tc_idx] == 1
    assert aligned.mask[tc_end_idx] == 1
    assert aligned.mask[tr_idx] == 0


# ---------------------------------------------------------------------------
# 4. NARIQ-KLD-MASK-1 format & causal target alignment tests
# ---------------------------------------------------------------------------


def test_kld_mask_format_and_causal_target_alignment() -> None:
    # Build a 2-chunk mask for n_ctx=8 (first_pos=4, scored target indices are 5, 6, 7 and 13, 14, 15)
    mask = [
        1, 1, 1, 1, 1,  # chunk 0 prefix positions 0..4 (NOT scored by llama-perplexity!)
        0, 1, 0,        # chunk 0 target positions 5, 6, 7 -> 1 masked
        0, 0, 0, 0, 0,  # chunk 1 prefix positions 8..12 (NOT scored)
        1, 1, 1,        # chunk 1 target positions 13, 14, 15 -> 3 masked
        1, 1,           # remainder (< n_ctx) ignored by floor(N / n_ctx)
    ]
    txt = ntc.format_kld_mask_text(mask, line_width=8)
    assert ntc.parse_kld_mask_text_strict(txt.encode("utf-8")) == mask

    # Also test other kld-mask.h accepted formats
    assert ntc.parse_kld_mask_text_strict(b"[0, 1, true, false]") == [0, 1, 1, 0]
    assert ntc.parse_kld_mask_text_strict(b'{"mask": [1, 0, 1]}') == [1, 0, 1]
    assert ntc.parse_kld_mask_text_strict(bytes([0, 1, 1, 0])) == [0, 1, 1, 0]
    assert ntc.parse_kld_mask_text_strict("\ufeff01 1,0\n".encode("utf-8")) == [0, 1, 1, 0]

    # Fail-closed malformed masks
    for bad in (b"", b"   \n", b"0120", b"\x00\x02", b"[]", b'{"other": [0, 1]}'):
        with pytest.raises(ValueError):
            ntc.parse_kld_mask_text_strict(bad)

    stats = ntc.compute_perplexity_scored_stats(mask, n_ctx=8)
    assert stats["n_chunks"] == 2
    assert stats["n_scored_positions"] == 6
    assert stats["n_masked_scored_positions"] == 4  # positions 6, 13, 14, 15 ONLY!
    assert stats["min_chunk_masked_positions"] == 1
    assert stats["max_chunk_masked_positions"] == 3
    assert stats["zero_mask_chunks"] == 0


# ---------------------------------------------------------------------------
# 5. Deterministic stratified session splitting (zero leakage)
# ---------------------------------------------------------------------------


def test_deterministic_session_split_zero_leakage_and_stratification() -> None:
    sessions: list[ntc.AgentSession] = []
    for fam in ("claude", "codex"):
        for idx in range(12):
            sessions.append(
                ntc.AgentSession(
                    session_id=f"{fam}-{idx:03d}",
                    source_family=fam,
                    generating_model="m1",
                    turns=(
                        ntc.Turn(role="user", content=f"u {idx}"),
                        ntc.Turn(role="assistant", content=f"a {idx}"),
                    ),
                    has_tool_use=True,
                    assistant_turns=1,
                    user_turns=1,
                    tool_turns=0,
                )
            )
    # Add duplicate session to confirm deduplication
    sessions.append(sessions[0])

    c1, h1 = ntc.split_sessions_deterministic(sessions, seed="s1", heldout_fraction=0.25)
    c2, h2 = ntc.split_sessions_deterministic(list(reversed(sessions)), seed="s1", heldout_fraction=0.25)

    assert [s.session_id for s in c1] == [s.session_id for s in c2]
    assert [s.session_id for s in h1] == [s.session_id for s in h2]
    assert set(s.session_id for s in c1).isdisjoint(set(s.session_id for s in h1))
    assert len(c1) + len(h1) == 24
    # Stratified balance across both families in heldout and calib
    assert sum(1 for s in h1 if s.source_family == "claude") == 3
    assert sum(1 for s in h1 if s.source_family == "codex") == 3


# ---------------------------------------------------------------------------
# 6. End-to-end `--generate-local-harness` against a live local mock HTTP server
# ---------------------------------------------------------------------------


def test_generate_local_harness_end_to_end_with_mock_http_server(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    _write_mini_qwen3_tokenizer_json(tok_dir)

    prompts_file = tmp_path / "prompts.jsonl"
    prompt_rows = [
        {
            "task_id": "mock-calib-1",
            "split": "calib",
            "category": "cpp",
            "user_prompt": "Inspect kld.cpp and run tests.",
            "followup_prompt": "Summarize the minimal fix.",
            "sandbox_files": {"kld.cpp": "int x = mask[i]; // off-by-one"},
            "test_output": "FAIL off-by-one",
            "metrics_output": "kld=0.01",
        },
        {
            "task_id": "mock-heldout-1",
            "split": "heldout",
            "category": "python",
            "user_prompt": "Inspect align.py with grep_code and inspect_metrics.",
            "followup_prompt": "Confirm zero drift.",
            "sandbox_files": {"align.py": "def align(): return 1"},
            "test_output": "PASS",
            "metrics_output": "drift=0",
        },
    ]
    prompts_file.write_text("\n".join(json.dumps(r) for r in prompt_rows) + "\n", encoding="utf-8")

    request_log: list[dict[str, Any]] = []

    class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            request_log.append(body)
            msgs = body["messages"]
            last_role = msgs[-1]["role"]
            user_count = sum(1 for m in msgs if m["role"] == "user")
            tool_count = sum(1 for m in msgs if m["role"] == "tool")

            if tool_count == 0 and last_role == "user":
                # First task uses structured OpenAI `tool_calls`; second uses inline `<tool_call>`
                if "kld.cpp" in msgs[1]["content"]:
                    resp_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "Let me read kld.cpp and run tests.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "kld.cpp"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "run_tests", "arguments": '{"target": "test_kld"}'},
                            },
                        ],
                    }
                else:
                    resp_msg = {
                        "role": "assistant",
                        "content": (
                            'Inspecting now.\n<tool_call>\n'
                            '{"name": "inspect_metrics", "arguments": {"subsystem": "align"}}\n'
                            "</tool_call>"
                        ),
                    }
            elif user_count == 1:
                resp_msg = {
                    "role": "assistant",
                    "content": "Root cause identified from tool output: fix index alignment!",
                }
            else:
                resp_msg = {
                    "role": "assistant",
                    "content": "Verified: causal target mask[first + i + 1] has zero drift.",
                }

            out = {"id": "cmpl-mock", "choices": [{"index": 0, "message": resp_msg, "finish_reason": "stop"}]}
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True

    server = ReusableTCPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_dir = tmp_path / "local_out"
        rc = ntc.main(
            [
                "--generate-local-harness",
                "--server-url",
                f"http://127.0.0.1:{port}",
                "--model",
                "Qwen3-4B-Instruct-2507-BF16",
                "--prompts-file",
                str(prompts_file),
                "--out-dir",
                str(out_dir),
                "--tokenizer-dir",
                str(tok_dir),
                "--tokenizer-backend",
                "hf-json",
                "--n-ctx",
                "32",
            ]
        )
        assert rc == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert len(request_log) == 6  # 2 tasks x 3 assistant turns each (tool -> diagnosis -> followup)
    manifest = json.loads((out_dir / "local_qwen3_4b_manifest.json").read_text(encoding="utf-8"))
    assert manifest["generating_model"] == "Qwen3-4B-Instruct-2507-BF16"
    assert manifest["session_disjoint_verified"] is True

    for split in ("calib", "heldout"):
        txt_p = out_dir / f"local_qwen3_4b_{split}.txt"
        msk_p = out_dir / f"local_qwen3_4b_{split}.mask.txt"
        assert txt_p.is_file() and msk_p.is_file()
        txt = txt_p.read_text(encoding="utf-8")
        assert "<tool_call>" in txt and "<tool_response>" in txt
        parsed_mask = ntc.parse_kld_mask_text_strict(msk_p.read_bytes())
        align = manifest["splits"][split]["alignment"]
        assert len(parsed_mask) == align["n_tokens"]
        assert sum(parsed_mask) == align["n_mask_ones"]
        assert align["byte_roundtrip_exact"] is True
        assert 0.1 < align["mask_ratio"] < 0.9


# ---------------------------------------------------------------------------
# 7. End-to-end `build-vault` CLI on synthetic vault
# ---------------------------------------------------------------------------


def test_build_vault_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    _write_mini_qwen3_tokenizer_json(tok_dir)

    vault = tmp_path / "vault"
    (vault / "epyc/claude").mkdir(parents=True)
    (vault / "epyc/codex").mkdir(parents=True)

    # Create 4 Claude + 4 Codex sessions with padding so file sizes pass min_file_bytes
    pad = "word " * 180
    for idx in range(4):
        c_file = vault / "epyc/claude" / f"sess_{idx}.jsonl"
        c_recs = [
            {"type": "user", "message": {"role": "user", "content": f"Task {idx} for user{idx}@test.org {pad}"}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-8",
                    "content": [
                        {"type": "text", "text": f"Investigating task {idx}! {pad}"},
                        {"type": "tool_use", "name": "Bash", "input": {"cmd": "pytest"}},
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": f"1 passed id={'123456' + '78901234'} {pad}"}],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": f"All checks green for task {idx}! {pad}"}],
                },
            },
        ]
        c_file.write_text("\n".join(json.dumps(r) for r in c_recs) + "\n", encoding="utf-8")

        x_file = vault / "epyc/codex" / f"rollout_{idx}.jsonl"
        x_recs = [
            {"type": "session_meta", "payload": {"id": f"cx-{idx}", "model_provider": "openai"}},
            {"type": "turn_context", "payload": {"model": "gpt-5.6-sol"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"Codex task {idx} {pad}"}],
                },
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call", "name": "shell", "arguments": '{"cmd": "ls"}'},
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call_output", "output": f"main.py test.py {pad}"},
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"Completed codex task {idx}. {pad}"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Double check."}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"Double-checked {idx}! {pad}"}],
                },
            },
        ]
        x_file.write_text("\n".join(json.dumps(r) for r in x_recs) + "\n", encoding="utf-8")

    # Write a helper invocation with smaller min_file_bytes via direct API + CLI
    out_dir = tmp_path / "out"
    sessions, _ = ntc.collect_vault_sessions(vault, min_file_bytes=100)
    assert len(sessions) == 8
    calib_s, held_s = ntc.split_sessions_deterministic(sessions, seed="t1", heldout_fraction=0.25)
    backend = ntc.HFJsonBpeBackend(tok_dir / "tokenizer.json")
    cm = ntc.write_split_artifacts(out_dir=out_dir, prefix="vault_domain_control", split_name="calib", sessions=calib_s, backend=backend, n_ctx=64)
    hm = ntc.write_split_artifacts(out_dir=out_dir, prefix="vault_domain_control", split_name="heldout", sessions=held_s, backend=backend, n_ctx=64)

    assert set(cm["session_ids"]).isdisjoint(set(hm["session_ids"]))
    assert cm["pii_verify_clean"] is True and hm["pii_verify_clean"] is True
    assert cm["alignment"]["byte_roundtrip_exact"] is True
    assert hm["alignment"]["byte_roundtrip_exact"] is True
    assert "user0@test.org" not in (out_dir / "vault_domain_control_calib.txt").read_text(encoding="utf-8")
    assert ("123456" + "78901234") not in (out_dir / "vault_domain_control_calib.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. Real Qwen3-4B-Instruct-2507 + C27 llama-tokenize bit-for-bit parity test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (
        (ntc.DEFAULT_TOKENIZER_DIR / "tokenizer.json").is_file()
        and ntc.DEFAULT_GGUF_PATH.is_file()
        and (ntc.DEFAULT_C27_BIN_DIR / "llama-tokenize").is_file()
    ),
    reason="Real Qwen3-4B-Instruct-2507 tokenizer / GGUF / C27 llama-tokenize not present",
)
def test_real_qwen3_llama_tokenize_vs_hf_json_bit_exact_parity() -> None:
    sess = ntc.AgentSession(
        session_id="parity-1",
        source_family="local",
        generating_model="Qwen3-4B-Instruct-2507",
        turns=(
            ntc.Turn(role="system", content="You are a concise agent."),
            ntc.Turn(role="user", content='Fix "\\n" escape bug! Check €50 and 日本語.'),
            ntc.Turn(
                role="assistant",
                content="Let's inspect the script!",
                tool_calls=({"name": "grep_code", "arguments": '{"pattern": "\\\\n"}'},),
            ),
            ntc.Turn(role="tool", content='runner.py:1: cmd = ["--no-escape"]'),
            ntc.Turn(role="assistant", content="Pass `--no-escape` to `llama-perplexity`!"),
        ),
        has_tool_use=True,
        assistant_turns=2,
        user_turns=1,
        tool_turns=1,
    )
    rendered = ntc.render_qwen3_sessions([sess])
    llama_backend = ntc.LlamaTokenizeBackend(
        llama_tokenize_bin=ntc.DEFAULT_C27_BIN_DIR / "llama-tokenize",
        gguf_path=ntc.DEFAULT_GGUF_PATH,
        tokenizer_json=ntc.DEFAULT_TOKENIZER_DIR / "tokenizer.json",
    )
    hf_backend = ntc.HFJsonBpeBackend(ntc.DEFAULT_TOKENIZER_DIR / "tokenizer.json")

    llama_res = ntc.tokenize_and_align_mask(rendered, llama_backend, n_ctx=64)
    hf_res = ntc.tokenize_and_align_mask(rendered, hf_backend, n_ctx=64)

    assert llama_res.byte_roundtrip_exact is True
    assert hf_res.byte_roundtrip_exact is True
    assert llama_res.token_ids == hf_res.token_ids
    assert llama_res.mask == hf_res.mask
    assert len(llama_res.mask) == llama_res.n_tokens
    assert llama_res.straddling_boundary_tokens >= 1  # `!<` on `llama-perplexity`!<|im_end|>


def test_builtin_local_harness_tasks_structure_and_disjoint_splits() -> None:
    tasks = ntc.builtin_local_harness_tasks()
    assert len(tasks) >= 16
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))
    calib_ids = {t.task_id for t in tasks if t.split == "calib"}
    heldout_ids = {t.task_id for t in tasks if t.split == "heldout"}
    assert len(calib_ids) >= 8 and len(heldout_ids) >= 4
    assert calib_ids.isdisjoint(heldout_ids)
    for task in tasks:
        assert ntc.verify_no_pii_leaks(task.user_prompt + "\n" + task.followup_prompt) == []
        # Exercise every sandbox tool deterministically
        first_file = next(iter(task.sandbox_files.keys()))
        assert task.sandbox_files[first_file] == ntc._execute_sandbox_tool(
            task, "read_file", {"path": first_file}
        )
        assert ntc._execute_sandbox_tool(task, "run_tests", {"target": "all"}) == task.test_output
        assert (
            ntc._execute_sandbox_tool(task, "inspect_metrics", {"subsystem": "all"})
            == task.metrics_output
        )
        assert isinstance(ntc._execute_sandbox_tool(task, "grep_code", {"pattern": ""}), str)


def test_audit_local_logs_on_synthetic_roots(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "logs").mkdir(parents=True)
    orch = tmp_path / "orch"
    orch.mkdir()
    res = tmp_path / "res"
    res.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    vault = tmp_path / "vault"
    (vault / "epyc/claude").mkdir(parents=True)
    (vault / "epyc/claude/s1.jsonl").write_text(
        json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-8"}}) + "\n",
        encoding="utf-8",
    )

    report = ntc.audit_local_bf16_q8_agent_logs(
        workspace_root=ws,
        orchestrator_root=orch,
        research_root=res,
        data_root=data,
        vault_root=vault,
    )
    assert report["local_bf16_or_q8_agent_logs_found"] is False
    assert report["local_bf16_or_q8_session_count"] == 0
    assert report["roots"][str(vault)]["claude_jsonl_files"] == 1
    assert report["roots"][str(vault)]["local_model_hits_in_sample"] == {}

