"""Offline prompt-rendering parity and double-BOS verification for DeepSeek-V4.1-Flash (DS41-W-51 / DS41-T3a).

Zero GPU, zero live inference, zero servers launched. Exercises:
  1. Both normative ``encoding/encoding.py`` copies (Sept release & 1017 update) across all
     5 checked-in goldens and previously uncovered rendering/parsing branches.
  2. GGUF header metadata (``add_bos_token``, ``token_type``, ``chat_template``) without loading
     model weights.
  3. C27-r3 (``dc7f6eb49``) ``llama-tokenize`` (``vocab_only=true``) double-BOS behavior and
     ``common/chat.cpp`` V4->V4.1 DSML tag-prefix gap.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DS41_DIR = Path("/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash")
ENCODING_SEPT_PATH = DS41_DIR / "encoding" / "encoding.py"
ENCODING_1017_PATH = (
    REPO_ROOT
    / "artifacts"
    / "f8-evidence-20261021"
    / "ds41"
    / "ds41-t33c-1017"
    / "enc1017"
    / "encoding.py"
)
TOKENIZER_CONFIG_PATH = DS41_DIR / "tokenizer_config.json"
ENCODING_FIXTURES_DIR = DS41_DIR / "encoding" / "tests"
EPYC_JINJA_PATH = Path("/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v1.jinja")

TRUNK_GGUF_SHARD0 = Path(
    "/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf"
)
DSPARK_OFFICIAL_GGUF = Path(
    "/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf"
)
DSPARK_UNSLOTH_GGUF = Path(
    "/mnt/raid0/llm/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/"
    "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
)

C27_R3_BIN_DIR = Path("/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3/bin")
C27_R3_TOKENIZE_BIN = C27_R3_BIN_DIR / "llama-tokenize"
LLAMA_EXP_REPO = Path("/mnt/raid0/llm/llama.cpp-experimental")
C27_R3_COMMIT = "dc7f6eb49"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


enc_sept = _load_module("ds41_encoding_sept", ENCODING_SEPT_PATH)
enc_1017 = _load_module("ds41_encoding_1017", ENCODING_1017_PATH)


def _read_gguf_kv(path: Path, keep_keys: set[str]) -> dict[str, Any]:
    """Read selected GGUF header KV metadata without touching tensor weights."""

    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_scalar(f, vt: int) -> Any:
        if vt == 0:
            return struct.unpack("<B", f.read(1))[0]
        if vt == 1:
            return struct.unpack("<b", f.read(1))[0]
        if vt == 2:
            return struct.unpack("<H", f.read(2))[0]
        if vt == 3:
            return struct.unpack("<h", f.read(2))[0]
        if vt == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vt == 5:
            return struct.unpack("<i", f.read(4))[0]
        if vt == 6:
            return struct.unpack("<f", f.read(4))[0]
        if vt == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if vt == 8:
            return read_str(f)
        if vt == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if vt == 11:
            return struct.unpack("<q", f.read(8))[0]
        if vt == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unsupported GGUF scalar type: {vt}")

    out: dict[str, Any] = {}
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            key = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if key in keep_keys:
                    out[key] = [read_scalar(f, et) for _ in range(cnt)]
                elif et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                else:
                    f.seek(scalar_sizes[et] * cnt, 1)
            else:
                val = read_scalar(f, vt)
                if key in keep_keys:
                    out[key] = val
    return out


def _run_c27r3_tokenize(model_path: Path, prompt: str, extra_args: list[str] | None = None) -> tuple[list[int], str]:
    """Run C27-r3 llama-tokenize (vocab_only=true, single core) and return (ids, combined_output)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LD_LIBRARY_PATH": str(C27_R3_BIN_DIR),
    }
    cmd = [
        "taskset",
        "-c",
        "1",
        str(C27_R3_TOKENIZE_BIN),
        "-m",
        str(model_path),
        "-p",
        prompt,
        "--ids",
        "--show-count",
        *(extra_args or []),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30, check=True)
    combined = proc.stdout + "\n" + proc.stderr
    token_line = next(line for line in proc.stdout.splitlines() if line.startswith("[") and line.endswith("]"))
    return json.loads(token_line), combined


def _sample_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    }


# ============================================================
# 1. Normative spec & 5 checked-in goldens
# ============================================================


def test_tokenizer_config_has_no_chat_template_and_add_bos_false() -> None:
    cfg = json.loads(TOKENIZER_CONFIG_PATH.read_text())
    assert "chat_template" not in cfg
    assert cfg["add_bos_token"] is False
    assert cfg["add_eos_token"] is False
    assert cfg["bos_token"]["content"] == "<｜begin▁of▁sentence｜>"
    assert cfg["eos_token"]["content"] == "<｜end▁of▁sentence｜>"


@pytest.mark.parametrize("case_id", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_five_goldens_match_byte_exact_and_eos_pattern(enc: ModuleType, case_id: int) -> None:
    case = enc.load_cases(str(ENCODING_FIXTURES_DIR / f"test_input_{case_id}.json"))[0]
    prompt, _ = enc.encode_case(case, thinking_mode="chat")
    expected = (ENCODING_FIXTURES_DIR / f"test_output_{case_id}.txt").read_text()
    assert prompt == expected
    if case_id <= 4:
        assert prompt.endswith("<｜end▁of▁sentence｜>")
    else:
        assert not prompt.endswith("<｜end▁of▁sentence｜>")
        assert prompt.endswith("<｜Assistant｜><think>")


# ============================================================
# 2. Uncovered encoding.py rendering & parsing paths
# ============================================================


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_system_plus_user_open_generation_both_modes(enc: ModuleType) -> None:
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Ping"},
    ]
    chat_prompt = enc.encode_messages(msgs, thinking_mode="chat")
    assert chat_prompt == (
        "<｜begin▁of▁sentence｜><｜System｜>Be concise.<｜User｜>Ping<｜Assistant｜></think>"
    )
    think_prompt = enc.encode_messages(msgs, thinking_mode="thinking", reasoning_effort="low")
    assert think_prompt == (
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "
        "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        "Be concise.<｜User｜>Ping<｜Assistant｜><think>"
    )


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_user_only_prompt_omits_system_token_in_chat_and_injects_effort_in_thinking(
    enc: ModuleType,
) -> None:
    msgs = [{"role": "user", "content": "Hello"}]
    chat_prompt = enc.encode_messages(msgs, thinking_mode="chat")
    assert chat_prompt == "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>"
    assert "<｜System｜>" not in chat_prompt

    think_prompt = enc.encode_messages(msgs, thinking_mode="thinking")
    assert think_prompt == (
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "
        "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        "<｜User｜>Hello<｜Assistant｜><think>"
    )


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_mid_conversation_system_and_response_format(enc: ModuleType) -> None:
    msgs = [
        {
            "role": "system",
            "content": "Base",
            "response_format": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        },
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "Pivot now"},
    ]
    prompt = enc.encode_messages(msgs, thinking_mode="thinking", reasoning_effort=42)
    assert "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" in prompt
    assert prompt.endswith("<｜System｜>Pivot now<｜Assistant｜><think>")


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_drop_thinking_vs_tools_retention_and_context_delta(enc: ModuleType) -> None:
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "reasoning_content": "secret1", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    dropped = enc.encode_messages(history, thinking_mode="thinking", drop_thinking=True)
    assert "secret1" not in dropped
    assert "<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>" in dropped

    retained = enc.encode_messages(history, thinking_mode="thinking", drop_thinking=False)
    assert "secret1</think>a1<｜end▁of▁sentence｜>" in retained

    # Tools present forces effective_drop_thinking=False even when drop_thinking=True
    with_tools = [
        {"role": "system", "content": "sys", "tools": [_sample_tool()]},
        *history,
    ]
    tools_prompt = enc.encode_messages(with_tools, thinking_mode="thinking", drop_thinking=True)
    assert "secret1</think>a1<｜end▁of▁sentence｜>" in tools_prompt

    # Incremental context rendering omits leading BOS and renders only delta messages
    delta = enc.encode_messages(
        [{"role": "user", "content": "q2"}],
        thinking_mode="chat",
        context=history[:2],
    )
    assert not delta.startswith("<｜begin▁of▁sentence｜>")
    assert delta == "<｜User｜>q2<｜Assistant｜></think>"


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_no_bos_and_wo_eos_and_task_tokens(enc: ModuleType) -> None:
    no_bos = enc.encode_messages(
        [{"role": "user", "content": "hi"}],
        thinking_mode="chat",
        add_default_bos_token=False,
    )
    assert no_bos == "<｜User｜>hi<｜Assistant｜></think>"

    wo_eos = enc.encode_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "partial", "wo_eos": True},
        ],
        thinking_mode="chat",
    )
    assert wo_eos == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>partial"

    for task in ("query", "authority", "domain", "title", "read_url"):
        p = enc.encode_messages(
            [{"role": "user", "content": "text", "task": task}],
            thinking_mode="chat",
        )
        assert p.endswith(f"text<｜{task}｜>")
        assert "<｜Assistant｜>" not in p

    p_action = enc.encode_messages(
        [{"role": "user", "content": "text", "task": "action"}],
        thinking_mode="thinking",
    )
    assert p_action.endswith("text<｜Assistant｜><think><｜action｜>")


@pytest.mark.parametrize("enc", [enc_sept, enc_1017], ids=["sept", "1017"])
def test_dsml_spaced_tags_double_encoded_args_sorting_and_roundtrip(enc: ModuleType) -> None:
    # Double-encoded JSON string arguments and unsorted tool results by call ID
    msgs = [
        {"role": "system", "content": "sys", "tools": [_sample_tool()]},
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": json.dumps('{"query":"abc","limit":3}'),
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": {"query": "xyz", "limit": 1},
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "res2"},
        {"role": "tool", "tool_call_id": "call_1", "content": "res1"},
    ]
    prompt = enc.encode_messages(msgs, thinking_mode="thinking")
    assert "<｜DSML｜ calls>\n" in prompt
    assert '<｜DSML｜ invoke name="lookup">\n' in prompt
    assert '<｜DSML｜ parameter name="query" string="true">abc</｜DSML｜ parameter>' in prompt
    assert '<｜DSML｜ parameter name="limit" string="false">3</｜DSML｜ parameter>' in prompt
    assert "<｜DSML｜tool_calls>" not in prompt
    assert "<｜User｜><tool_result>res1</tool_result>\n\n<tool_result>res2</tool_result>" in prompt

    completion = (
        "plan</think>"
        "\n\n<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="lookup">\n'
        '<｜DSML｜ parameter name="query" string="true">abc</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="limit" string="false">3</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls><｜end▁of▁sentence｜>"
    )
    parsed = enc.parse_message_from_completion_text(completion, thinking_mode="thinking")
    assert parsed["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"query": "abc", "limit": 3}

    unspaced = completion.replace("｜DSML｜ calls", "｜DSML｜tool_calls")
    with pytest.raises(AssertionError):
        enc.parse_message_from_completion_text(unspaced, thinking_mode="thinking")


def test_1017_vs_sept_encoding_delta_tool_result_only_user_turn() -> None:
    """Verify the documented 1017 fix: tool-result-only user turns do not advance last_user_idx."""
    msgs = [
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "reasoning_content": "kept_in_1017",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"query":"a"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
    ]
    out_sept = enc_sept.encode_messages(msgs, thinking_mode="thinking", drop_thinking=True)
    out_1017 = enc_1017.encode_messages(msgs, thinking_mode="thinking", drop_thinking=True)
    # In Sept, merged tool_result user turn became last_user_idx so assistant reasoning was dropped;
    # in 1017, tool-result-only user turn is skipped so assistant stays > last_user_idx (kept).
    assert "kept_in_1017" not in out_sept
    assert "kept_in_1017</think>" in out_1017


# ============================================================
# 3. GGUF metadata, C27-r3 double-BOS & common/chat.cpp audit
# ============================================================


def test_ds41_gguf_headers_bos_and_special_token_types() -> None:
    keys = {
        "general.architecture",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.token_type",
        "tokenizer.chat_template",
    }
    trunk = _read_gguf_kv(TRUNK_GGUF_SHARD0, keys)
    assert trunk["general.architecture"] == "deepseek41"
    assert trunk["tokenizer.ggml.add_bos_token"] is True  # diverges from tokenizer_config.json (false)
    assert trunk["tokenizer.ggml.add_eos_token"] is False
    assert trunk["tokenizer.ggml.bos_token_id"] == 0
    assert trunk["tokenizer.ggml.eos_token_id"] == 1
    assert "tokenizer.chat_template" not in trunk
    # Antirez converter marked added_tokens (special=False in tokenizer.json) as NORMAL (1)
    for tid in (128799, 128803, 128804, 128821, 128822, 128825, 128828, 128829):
        assert trunk["tokenizer.ggml.token_type"][tid] == 1

    dspark_off = _read_gguf_kv(DSPARK_OFFICIAL_GGUF, keys)
    assert dspark_off["general.architecture"] == "deepseek41-dspark"
    assert dspark_off["tokenizer.ggml.add_bos_token"] is True
    assert "tokenizer.chat_template" not in dspark_off

    dspark_uns = _read_gguf_kv(DSPARK_UNSLOTH_GGUF, keys)
    assert dspark_uns["general.architecture"] == "dflash"
    assert dspark_uns["tokenizer.ggml.add_bos_token"] is False
    assert "tokenizer.chat_template" in dspark_uns
    assert dspark_uns["tokenizer.ggml.token_type"][128803] == 3  # CONTROL


def test_c27_r3_llama_tokenize_double_bos_and_mitigations() -> None:
    """Empirical C27-r3 (dc7f6eb49) single-core llama-tokenize verification on MXFP4 trunk."""
    prompt_with_bos = enc_1017.encode_messages(
        [{"role": "user", "content": "Hello"}],
        thinking_mode="chat",
        add_default_bos_token=True,
    )
    prompt_no_bos = enc_1017.encode_messages(
        [{"role": "user", "content": "Hello"}],
        thinking_mode="chat",
        add_default_bos_token=False,
    )
    assert prompt_with_bos.startswith("<｜begin▁of▁sentence｜>")
    assert not prompt_no_bos.startswith("<｜begin▁of▁sentence｜>")

    # 1) Default feeding of encoding.py (with BOS) into C27-r3 llama-tokenize -> DOUBLE BOS [0, 0, ...]
    ids_double, log_double = _run_c27r3_tokenize(TRUNK_GGUF_SHARD0, prompt_with_bos)
    assert ids_double[:2] == [0, 0]
    assert "check_double_bos_eos" in log_double

    # 2) Passing --no-bos prevents double BOS -> single [0, ...]
    ids_nobos_flag, log_nobos_flag = _run_c27r3_tokenize(
        TRUNK_GGUF_SHARD0, prompt_with_bos, extra_args=["--no-bos"]
    )
    assert ids_nobos_flag[0] == 0 and ids_nobos_flag[1] != 0
    assert len(ids_nobos_flag) == len(ids_double) - 1
    assert "check_double_bos_eos" not in log_nobos_flag

    # 3) Suppressing BOS in encoding.py (add_default_bos_token=False) lets llama-tokenize prepend 1 BOS
    ids_enc_nobos, log_enc_nobos = _run_c27r3_tokenize(TRUNK_GGUF_SHARD0, prompt_no_bos)
    assert ids_enc_nobos == ids_nobos_flag
    assert "check_double_bos_eos" not in log_enc_nobos

    # 4) C27-r3 llama-tokenize ignores --override-kv (tokenize.cpp never passes kv_overrides) -> still [0, 0]
    ids_ov, _ = _run_c27r3_tokenize(
        TRUNK_GGUF_SHARD0,
        prompt_with_bos,
        extra_args=["--override-kv", "tokenizer.ggml.add_bos_token=bool:false"],
    )
    assert ids_ov == ids_double


def test_c27_r3_chat_cpp_lacks_v41_spaced_dsml_and_strips_jinja_bos() -> None:
    chat_cpp = subprocess.run(
        ["git", "-C", str(LLAMA_EXP_REPO), "show", f"{C27_R3_COMMIT}:common/chat.cpp"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    ).stdout

    # C27-r3 deepseek_v3_2 parser hardcodes unspaced V3.2/V4 DSML tags and requires "function_calls"
    assert 'const std::string FC_START     = "<" + DSML + "function_calls>";' in chat_cpp
    assert 'const std::string INVOKE_START = "<" + DSML + "invoke";' in chat_cpp
    assert 'const std::string PARAM_START  = "<" + DSML + "parameter";' in chat_cpp
    assert 'src.find("function_calls") != std::string::npos' in chat_cpp
    assert 'DSML + " calls"' not in chat_cpp
    assert 'DSML + " invoke"' not in chat_cpp

    # C27-r3 Jinja apply strips leading template BOS when inputs.add_bos is true (prevents --jinja double-BOS)
    assert "if (inputs.add_bos && string_starts_with(result, tmpl.bos_token()))" in chat_cpp

    # EPYC V4.1 Jinja template uses spaced DSML tags and therefore neither triggers nor parses via v3_2
    jinja_src = EPYC_JINJA_PATH.read_text()
    assert "<｜DSML｜ calls>" in jinja_src
    assert "<｜DSML｜ invoke" in jinja_src
    assert "<｜DSML｜ parameter" in jinja_src
    assert "function_calls" not in jinja_src
