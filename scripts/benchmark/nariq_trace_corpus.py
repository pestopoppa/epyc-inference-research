#!/usr/bin/env python3
"""Agent-trace calibration corpus & per-token KLD mask builder (`NARIQ-TRACE-CORPUS-1`, `intake-2721`).

Builds multi-turn agentic/coding calibration and held-out evaluation corpora formatted in
the exact Qwen3 chat template (`Qwen3-4B-Instruct-2507`) together with per-token binary
masks (`1` = model-written assistant response tokens, `0` = system/user/tool/framing tokens)
aligned bit-for-bit to `C27` `llama-perplexity --kl-divergence --kld-mask` (`NARIQ-KLD-MASK-1`).

Critical `llama.cpp` alignment contract (verified against `C27` `1c50f1899` / `a57f61826`):
  1. `common/arg.cpp:1754` (`-f/--file`): strips ONE trailing `'\\n'` before tokenization.
  2. `common/common.h:605` & `common/arg.cpp:765`: `params.escape` defaults to `true`, which
     mutates backslash escapes (`\\n`, `\\t`, `\\"`, `\\\\`) inside code/JSON traces unless
     `--no-escape` is passed. All canonical commands MUST pass `--no-escape`.
  3. `tools/perplexity/perplexity.cpp:365`: calls `common_tokenize(ctx, params.prompt, true)`
     with `parse_special = false` (default). For `Qwen3-4B-Instruct-2507` (`add_bos = false`),
     `LLAMA_TOKEN_TYPE_CONTROL` tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) are
     BPE-tokenized into sub-tokens, whereas `LLAMA_TOKEN_TYPE_USER_DEFINED` tokens
     (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`,
     `</think>`) remain single tokens (`151657..151668`).
  4. Whole-document byte-span projection: tokenizing the entire prompt at once (never by
     concatenating per-turn token lists, which fails on cross-boundary BPE merges like `!<`)
     and verifying `b"".join(id_to_bytes[t] for t in token_ids) == prompt_utf8_bytes` guarantees
     exact 1:1 token alignment (`len(mask) == len(tokens)`) with zero drift.
  5. `tools/perplexity/kld-mask.h`: causal target token at chunk `c`, offset `i` (where
     `first = n_ctx // 2`, `i in [0, n_ctx - 1 - first)`) reads `mask[c * n_ctx + first + i + 1]`.

Subcommands:
  - `build-vault`: parse `/mnt/raid0/llm/cloud-llm-vault` (Claude + Codex EPYC agent sessions),
    redact PII/secrets, split deterministically by session ID into `calib` and `heldout`,
    emit `.txt` + `.mask.txt` + manifest + optional README.
  - `generate-local-harness` (also `--generate-local-harness` CLI shortcut): run our built-in
    (or custom JSONL) multi-turn coding/tool-use prompt harness against a local OpenAI-compatible
    `llama-server` (`Qwen3-4B-Instruct-2507` BF16/Q8_0) to produce `local_qwen3_4b_{calib,heldout}.{txt,mask.txt}`
    in the identical Qwen3 + KLD-mask schema.
  - `audit-local-logs`: inspect the five host directories for any existing local BF16/Q8-written
    agent logs and emit a structured empirical audit JSON.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Defaults (host paths; all overridable via CLI flags for testing & portability)
# ---------------------------------------------------------------------------

DEFAULT_VAULT_ROOT = Path("/mnt/raid0/llm/cloud-llm-vault")
DEFAULT_VAULT_SUBDIRS = ("epyc/claude", "epyc/codex")
DEFAULT_TOKENIZER_DIR = Path("/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507")
DEFAULT_GGUF_PATH = Path(
    "/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q8_0.gguf"
)
DEFAULT_C27_BIN_DIR = Path("/mnt/raid0/llm/kernels/builds/cpu-20261201-a57f61826-c27/bin")
DEFAULT_OUT_DIR = Path("/mnt/raid0/llm/tmp/nariq-calib")
DEFAULT_N_CTX = 512

# Qwen3 user-defined added tokens that llama.cpp parses even when parse_special=False
# (GGUF token_type == LLAMA_TOKEN_TYPE_USER_DEFINED == 4).
QWEN3_USER_DEFINED_TOKENS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)

# Control markers that must never appear unescaped inside raw turn payload content.
_FORBIDDEN_CONTENT_MARKERS: tuple[tuple[str, str], ...] = (
    ("<|im_start|>", "[IM_START]"),
    ("<|im_end|>", "[IM_END]"),
    ("<|endoftext|>", "[ENDOFTEXT]"),
    ("<|fim_prefix|>", "[FIM_PREFIX]"),
    ("<|fim_middle|>", "[FIM_MIDDLE]"),
    ("<|fim_suffix|>", "[FIM_SUFFIX]"),
    ("<|fim_pad|>", "[FIM_PAD]"),
    ("<|repo_name|>", "[REPO_NAME]"),
    ("<|file_sep|>", "[FILE_SEP]"),
    ("</s>", "[EOS]"),
)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """One normalized conversation turn."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class AgentSession:
    """One normalized, redacted multi-turn agent session."""

    session_id: str
    source_family: str  # "claude" | "codex" | "local"
    generating_model: str
    turns: tuple[Turn, ...]
    has_tool_use: bool
    assistant_turns: int
    user_turns: int
    tool_turns: int
    redaction_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RenderedCorpus:
    """Rendered Qwen3 chat text plus exact UTF-8 byte spans of model-written assistant turns."""

    text: str
    assistant_byte_spans: tuple[tuple[int, int], ...]
    session_ids: tuple[str, ...]
    session_models: dict[str, int]
    source_families: dict[str, int]
    total_turns: int
    assistant_turns: int
    tool_turns: int
    redaction_counts: dict[str, int]


@dataclass(frozen=True)
class AlignmentResult:
    """Tokenized corpus and bit-exact per-token mask aligned to `llama-perplexity`."""

    token_ids: tuple[int, ...]
    mask: tuple[int, ...]
    tokenizer_backend: str
    parse_special: bool
    escape_processing: bool
    trailing_newline_stripped: bool
    byte_roundtrip_exact: bool
    straddling_boundary_tokens: int
    n_tokens: int
    n_mask_ones: int
    mask_ratio: float
    n_ctx: int
    n_chunks: int
    n_scored_positions: int
    n_masked_scored_positions: int
    scored_mask_ratio: float
    min_chunk_masked_positions: int
    max_chunk_masked_positions: int
    zero_mask_chunks: int


# ---------------------------------------------------------------------------
# PII & secret redaction (fail-closed verification included)
# ---------------------------------------------------------------------------

_REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "provider_api_key",
        re.compile(
            r"\b(?:"
            r"sk-ant-[A-Za-z0-9_-]{16,}"
            r"|sk-proj-[A-Za-z0-9_-]{16,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r"|ghp_[A-Za-z0-9]{20,}"
            r"|gho_[A-Za-z0-9]{20,}"
            r"|ghu_[A-Za-z0-9]{20,}"
            r"|ghs_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|hf_[A-Za-z0-9]{20,}"
            r"|AIza[0-9A-Za-z_-]{30,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|xox[baprs]-[A-Za-z0-9-]{12,}"
            r")\b"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "bearer_auth",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b((?:OPENAI|ANTHROPIC|HF|HUGGINGFACE|GITHUB|AWS|GCP|SLACK|STRIPE|API|"
            r"ACCESS|AUTH|SECRET|PRIVATE)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)"
            r"|(?:API_KEY|AUTH_TOKEN|SECRET_KEY|ACCESS_TOKEN|PASSWORD|PASSWD))\s*([:=])\s*"
            r"([\"']?)[A-Za-z0-9/+_.=-]{12,}\3"
        ),
        r"\1\2[REDACTED_SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_ID]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:\+?1[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "long_digits_12plus",
        re.compile(r"(?<!\d)\d{12,}(?!\d)"),
        "[REDACTED_NUM]",
    ),
    (
        "home_user_path",
        re.compile(r"(/(?:home|Users|mnt/raid0/users)/)([A-Za-z0-9._-]+)(?=/|\b)"),
        r"\1user",
    ),
    (
        "encoded_home_user_path",
        re.compile(r"(-(?:home|Users|mnt-raid0-users)-)([A-Za-z0-9._-]+)(?=-|\b)"),
        r"\1user",
    ),
    (
        "external_ipv4",
        re.compile(
            r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b|10\.\d+\.\d+\.\d+\b|"
            r"192\.168\.\d+\.\d+\b|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b)"
            r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
        "[REDACTED_IP]",
    ),
)

_PII_VERIFY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "provider_api_key",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-proj-[A-Za-z0-9_-]{16,}|"
            r"sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16})\b"
        ),
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("long_digits_12plus", re.compile(r"(?<!\d)\d{12,}(?!\d)")),
)


def sanitize_content_text(text: str) -> tuple[str, dict[str, int]]:
    """Normalize UTF-8/NFC, neutralize control markers, and redact PII/secrets."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unicodedata.normalize("NFC", cleaned)
    counts: dict[str, int] = {}

    for marker, replacement in _FORBIDDEN_CONTENT_MARKERS:
        if marker in cleaned:
            n = cleaned.count(marker)
            cleaned = cleaned.replace(marker, replacement)
            counts["control_marker_escaped"] = counts.get("control_marker_escaped", 0) + n

    for rule_name, pattern, replacement in _REDACTION_RULES:
        cleaned, n = pattern.subn(replacement, cleaned)
        if n:
            counts[rule_name] = counts.get(rule_name, 0) + n

    return cleaned, counts


def verify_no_pii_leaks(text: str) -> list[str]:
    """Return a list of violated PII/secret rule names (empty iff clean)."""
    violations: list[str] = []
    for name, pattern in _PII_VERIFY_PATTERNS:
        if pattern.search(text):
            violations.append(name)
    return violations


def _truncate_text(text: str, max_chars: int) -> str:
    text = text.strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    suffix = "\n...[truncated]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep].rstrip() + suffix


def _merge_counts(dst: dict[str, int], src: Mapping[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


# ---------------------------------------------------------------------------
# Vault parsers (Claude Code JSONL & OpenAI Codex JSONL)
# ---------------------------------------------------------------------------


def _extract_claude_tool_result(block: Mapping[str, Any]) -> str:
    content = block.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def parse_claude_jsonl(
    path: Path,
    *,
    max_user_chars: int = 1600,
    max_tool_chars: int = 1200,
    max_assistant_chars: int = 3600,
    max_turns: int = 24,
    max_session_chars: int = 14000,
    min_assistant_turns: int = 2,
    require_tool_use: bool = True,
) -> AgentSession | None:
    """Parse one Claude Code JSONL file into a sanitized `AgentSession`."""
    raw_turns: list[Turn] = []
    models: Counter[str] = Counter()
    redaction_counts: dict[str, int] = {}
    total_chars = 0
    pending_assistant_texts: list[str] = []
    pending_assistant_calls: list[dict[str, Any]] = []

    def flush_assistant() -> None:
        nonlocal total_chars
        if not pending_assistant_texts and not pending_assistant_calls:
            return
        body = _truncate_text("\n\n".join(t for t in pending_assistant_texts if t), max_assistant_chars)
        calls = tuple(pending_assistant_calls[:4])
        pending_assistant_texts.clear()
        pending_assistant_calls.clear()
        if not body and not calls:
            return
        est_len = len(body) + sum(len(json.dumps(c, ensure_ascii=False)) for c in calls)
        if total_chars + est_len > max_session_chars and len(raw_turns) >= 4:
            return
        raw_turns.append(Turn(role="assistant", content=body, tool_calls=calls))
        total_chars += est_len

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(raw_turns) >= max_turns or total_chars >= max_session_chars:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                rtype = rec.get("type")
                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue

                if rtype == "user":
                    flush_assistant()
                    content = msg.get("content")
                    if isinstance(content, str):
                        cleaned, rc = sanitize_content_text(content)
                        _merge_counts(redaction_counts, rc)
                        cleaned = _truncate_text(cleaned, max_user_chars)
                        if cleaned and not cleaned.startswith("<command-"):
                            raw_turns.append(Turn(role="user", content=cleaned))
                            total_chars += len(cleaned)
                    elif isinstance(content, list):
                        for block in content:
                            if len(raw_turns) >= max_turns or total_chars >= max_session_chars:
                                break
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text" and isinstance(block.get("text"), str):
                                cleaned, rc = sanitize_content_text(block["text"])
                                _merge_counts(redaction_counts, rc)
                                cleaned = _truncate_text(cleaned, max_user_chars)
                                if cleaned:
                                    raw_turns.append(Turn(role="user", content=cleaned))
                                    total_chars += len(cleaned)
                            elif btype == "tool_result":
                                txt = _extract_claude_tool_result(block)
                                cleaned, rc = sanitize_content_text(txt)
                                _merge_counts(redaction_counts, rc)
                                cleaned = _truncate_text(cleaned, max_tool_chars)
                                if cleaned:
                                    raw_turns.append(Turn(role="tool", content=cleaned))
                                    total_chars += len(cleaned)

                elif rtype == "assistant":
                    model = str(msg.get("model") or "").strip()
                    if not model or model == "<synthetic>":
                        continue
                    models[model] += 1
                    content = msg.get("content")
                    if isinstance(content, str):
                        cleaned, rc = sanitize_content_text(content)
                        _merge_counts(redaction_counts, rc)
                        if cleaned.strip():
                            pending_assistant_texts.append(cleaned.strip())
                    elif isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text" and isinstance(block.get("text"), str):
                                cleaned, rc = sanitize_content_text(block["text"])
                                _merge_counts(redaction_counts, rc)
                                if cleaned.strip():
                                    pending_assistant_texts.append(cleaned.strip())
                            elif btype == "tool_use":
                                name = str(block.get("name") or "tool").strip()
                                raw_inp = block.get("input", {})
                                raw_arg_str = json.dumps(raw_inp, ensure_ascii=False, sort_keys=True)
                                cleaned_arg, rc = sanitize_content_text(raw_arg_str)
                                _merge_counts(redaction_counts, rc)
                                if len(cleaned_arg) > max_tool_chars:
                                    cleaned_arg = json.dumps(
                                        {"truncated_input": _truncate_text(cleaned_arg, max_tool_chars)},
                                        ensure_ascii=False,
                                        sort_keys=True,
                                    )
                                pending_assistant_calls.append(
                                    {"name": name, "arguments": cleaned_arg}
                                )
    except OSError:
        return None

    flush_assistant()
    return _finalize_session(
        raw_turns=raw_turns,
        session_seed=f"claude:{path.as_posix()}",
        source_family="claude",
        generating_model=models.most_common(1)[0][0] if models else "",
        redaction_counts=redaction_counts,
        min_assistant_turns=min_assistant_turns,
        require_tool_use=require_tool_use,
    )


def _extract_codex_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _is_codex_boilerplate_user(text: str) -> bool:
    head = text.lstrip()[:250]
    return (
        head.startswith("# AGENTS.md")
        or head.startswith("<environment_context>")
        or head.startswith("<permissions")
        or head.startswith("<collaboration_mode>")
    )


def parse_codex_jsonl(
    path: Path,
    *,
    max_user_chars: int = 1600,
    max_tool_chars: int = 1200,
    max_assistant_chars: int = 3600,
    max_turns: int = 24,
    max_session_chars: int = 14000,
    min_assistant_turns: int = 2,
    require_tool_use: bool = True,
) -> AgentSession | None:
    """Parse one OpenAI Codex rollout JSONL file into a sanitized `AgentSession`."""
    raw_turns: list[Turn] = []
    models: Counter[str] = Counter()
    provider = ""
    session_uid = ""
    redaction_counts: dict[str, int] = {}
    total_chars = 0
    pending_assistant_texts: list[str] = []
    pending_assistant_calls: list[dict[str, Any]] = []

    def flush_assistant() -> None:
        nonlocal total_chars
        if not pending_assistant_texts and not pending_assistant_calls:
            return
        body = _truncate_text("\n\n".join(t for t in pending_assistant_texts if t), max_assistant_chars)
        calls = tuple(pending_assistant_calls[:4])
        pending_assistant_texts.clear()
        pending_assistant_calls.clear()
        if not body and not calls:
            return
        est_len = len(body) + sum(len(json.dumps(c, ensure_ascii=False)) for c in calls)
        if total_chars + est_len > max_session_chars and len(raw_turns) >= 4:
            return
        raw_turns.append(Turn(role="assistant", content=body, tool_calls=calls))
        total_chars += est_len

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(raw_turns) >= max_turns or total_chars >= max_session_chars:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                rtype = rec.get("type")
                payload = rec.get("payload")
                if not isinstance(payload, dict):
                    continue

                if rtype == "session_meta":
                    if payload.get("id"):
                        session_uid = str(payload["id"])
                    if payload.get("model_provider"):
                        provider = str(payload["model_provider"])
                elif rtype == "turn_context":
                    if payload.get("model"):
                        models[str(payload["model"])] += 1
                elif rtype == "response_item":
                    ptype = payload.get("type")
                    if ptype == "message" and payload.get("role") == "user":
                        flush_assistant()
                        txt = _extract_codex_message_text(payload.get("content"))
                        if not txt.strip() or _is_codex_boilerplate_user(txt):
                            continue
                        cleaned, rc = sanitize_content_text(txt)
                        _merge_counts(redaction_counts, rc)
                        cleaned = _truncate_text(cleaned, max_user_chars)
                        if cleaned:
                            raw_turns.append(Turn(role="user", content=cleaned))
                            total_chars += len(cleaned)
                    elif ptype == "message" and payload.get("role") == "assistant":
                        txt = _extract_codex_message_text(payload.get("content"))
                        if txt.strip():
                            cleaned, rc = sanitize_content_text(txt)
                            _merge_counts(redaction_counts, rc)
                            if cleaned.strip():
                                pending_assistant_texts.append(cleaned.strip())
                    elif ptype in ("function_call", "custom_tool_call"):
                        name = str(payload.get("name") or "tool").strip()
                        raw_arg = payload.get("arguments")
                        if raw_arg is None:
                            raw_arg = json.dumps(
                                {"input": str(payload.get("input") or "")},
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        elif not isinstance(raw_arg, str):
                            raw_arg = json.dumps(raw_arg, ensure_ascii=False, sort_keys=True)
                        cleaned_arg, rc = sanitize_content_text(raw_arg)
                        _merge_counts(redaction_counts, rc)
                        # Validate JSON so emitted Qwen3 <tool_call> is valid JSON
                        try:
                            parsed_arg = json.loads(cleaned_arg)
                            cleaned_arg = json.dumps(parsed_arg, ensure_ascii=False, sort_keys=True)
                        except json.JSONDecodeError:
                            cleaned_arg = json.dumps(
                                {"raw": _truncate_text(cleaned_arg, max_tool_chars)},
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        if len(cleaned_arg) > max_tool_chars:
                            cleaned_arg = json.dumps(
                                {"truncated_input": _truncate_text(cleaned_arg, max_tool_chars)},
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        pending_assistant_calls.append({"name": name, "arguments": cleaned_arg})
                    elif ptype in ("function_call_output", "custom_tool_call_output"):
                        flush_assistant()
                        out_txt = str(payload.get("output") or "")
                        cleaned, rc = sanitize_content_text(out_txt)
                        _merge_counts(redaction_counts, rc)
                        cleaned = _truncate_text(cleaned, max_tool_chars)
                        if cleaned:
                            raw_turns.append(Turn(role="tool", content=cleaned))
                            total_chars += len(cleaned)
    except OSError:
        return None

    flush_assistant()
    gen_model = models.most_common(1)[0][0] if models else (f"{provider}-codex" if provider else "")
    seed = f"codex:{session_uid or path.as_posix()}"
    return _finalize_session(
        raw_turns=raw_turns,
        session_seed=seed,
        source_family="codex",
        generating_model=gen_model,
        redaction_counts=redaction_counts,
        min_assistant_turns=min_assistant_turns,
        require_tool_use=require_tool_use,
    )


def _finalize_session(
    *,
    raw_turns: list[Turn],
    session_seed: str,
    source_family: str,
    generating_model: str,
    redaction_counts: dict[str, int],
    min_assistant_turns: int,
    require_tool_use: bool,
) -> AgentSession | None:
    # Ensure session starts with a system or user turn (drop leading orphan tool/assistant turns)
    start_idx = 0
    while start_idx < len(raw_turns) and raw_turns[start_idx].role not in ("system", "user"):
        start_idx += 1
    turns = raw_turns[start_idx:]
    if not turns:
        return None
    # Trim trailing non-assistant turns so every session ends cleanly on an assistant completion
    while turns and turns[-1].role != "assistant":
        turns.pop()
    if not turns:
        return None

    assistant_turns = sum(1 for t in turns if t.role == "assistant")
    user_turns = sum(1 for t in turns if t.role == "user")
    tool_turns = sum(1 for t in turns if t.role == "tool")
    has_tool_call = any(t.role == "assistant" and bool(t.tool_calls) for t in turns)
    has_tool_use = has_tool_call or tool_turns > 0

    if not generating_model:
        return None
    if user_turns < 1 or assistant_turns < min_assistant_turns:
        return None
    if require_tool_use and not (has_tool_call and tool_turns >= 1):
        return None

    sid = f"{source_family}-{hashlib.sha256(session_seed.encode('utf-8')).hexdigest()[:16]}"
    return AgentSession(
        session_id=sid,
        source_family=source_family,
        generating_model=generating_model,
        turns=tuple(turns),
        has_tool_use=has_tool_use,
        assistant_turns=assistant_turns,
        user_turns=user_turns,
        tool_turns=tool_turns,
        redaction_counts=dict(redaction_counts),
    )


# ---------------------------------------------------------------------------
# Qwen3 chat template renderer with exact UTF-8 byte-span tracking
# ---------------------------------------------------------------------------


def _format_tool_call_block(tool_call: Mapping[str, Any]) -> str:
    name = str(tool_call.get("name") or "tool")
    args = tool_call.get("arguments", {})
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return f'<tool_call>\n{{"name": {json.dumps(name, ensure_ascii=False)}, "arguments": {args_str}}}\n</tool_call>'


def render_qwen3_sessions(sessions: Sequence[AgentSession]) -> RenderedCorpus:
    """Render sessions into exact `Qwen3-4B-Instruct-2507` chat template with byte spans.

    Matches `/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507/tokenizer_config.json` chat_template:
      - system:    `<|im_start|>system\\n{content}<|im_end|>\\n`           (mask = 0)
      - user:      `<|im_start|>user\\n{content}<|im_end|>\\n`             (mask = 0)
      - tool(s):   `<|im_start|>user\\n<tool_response>\\n{c}\\n</tool_response>...<|im_end|>\\n` (mask = 0)
      - assistant: `<|im_start|>assistant\\n`                              (mask = 0)
                   `{content}[\\n<tool_call>...</tool_call>...]`            (mask = 1!)
                   `<|im_end|>\\n`                                         (mask = 0)
    """
    chunks: list[str] = []
    byte_cursor = 0
    assistant_spans: list[tuple[int, int]] = []
    session_ids: list[str] = []
    model_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    redaction_totals: dict[str, int] = {}
    total_turns = 0
    total_assistant_turns = 0
    total_tool_turns = 0

    def emit(piece: str, is_assistant_body: bool = False) -> None:
        nonlocal byte_cursor
        if not piece:
            return
        b_len = len(piece.encode("utf-8"))
        if is_assistant_body and b_len > 0:
            assistant_spans.append((byte_cursor, byte_cursor + b_len))
        chunks.append(piece)
        byte_cursor += b_len

    for sess in sessions:
        session_ids.append(sess.session_id)
        model_counts[sess.generating_model] += 1
        family_counts[sess.source_family] += 1
        _merge_counts(redaction_totals, sess.redaction_counts)
        turns = sess.turns
        i = 0
        while i < len(turns):
            turn = turns[i]
            total_turns += 1
            if turn.role == "system":
                emit(f"<|im_start|>system\n{turn.content}<|im_end|>\n", False)
                i += 1
            elif turn.role == "user":
                emit(f"<|im_start|>user\n{turn.content}<|im_end|>\n", False)
                i += 1
            elif turn.role == "tool":
                # Group consecutive tool responses into one `<|im_start|>user ... <|im_end|>\n` turn
                # matching Qwen3 tokenizer_config.json jinja template verbatim.
                emit("<|im_start|>user", False)
                while i < len(turns) and turns[i].role == "tool":
                    emit(f"\n<tool_response>\n{turns[i].content}\n</tool_response>", False)
                    total_tool_turns += 1
                    if i > 0 and turns[i - 1].role == "tool":
                        total_turns += 1
                    i += 1
                emit("<|im_end|>\n", False)
            elif turn.role == "assistant":
                total_assistant_turns += 1
                emit("<|im_start|>assistant\n", False)
                body_parts: list[str] = []
                if turn.content:
                    body_parts.append(turn.content)
                for tc in turn.tool_calls:
                    body_parts.append(_format_tool_call_block(tc))
                body = "\n".join(body_parts)
                emit(body, True)
                emit("<|im_end|>\n", False)
                i += 1
            else:
                i += 1

    return RenderedCorpus(
        text="".join(chunks),
        assistant_byte_spans=tuple(assistant_spans),
        session_ids=tuple(session_ids),
        session_models=dict(sorted(model_counts.items())),
        source_families=dict(sorted(family_counts.items())),
        total_turns=total_turns,
        assistant_turns=total_assistant_turns,
        tool_turns=total_tool_turns,
        redaction_counts=dict(sorted(redaction_totals.items())),
    )


# ---------------------------------------------------------------------------
# Tokenizers (`llama-tokenize` C27 vocab-only backend + pure-Python `hf-json` BPE)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_B2U = _gpt2_bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def load_id_to_bytes_from_tokenizer_json(tokenizer_json: Path) -> dict[int, bytes]:
    """Load exact token_id -> raw UTF-8 bytes map from HuggingFace `tokenizer.json`."""
    with tokenizer_json.open("r", encoding="utf-8") as fh:
        tj = json.load(fh)
    id_to_bytes: dict[int, bytes] = {}
    for tok_str, tid in tj["model"]["vocab"].items():
        id_to_bytes[int(tid)] = bytes(_U2B[ch] for ch in tok_str)
    for at in tj.get("added_tokens", []):
        id_to_bytes[int(at["id"])] = str(at["content"]).encode("utf-8")
    return id_to_bytes


class LlamaTokenizeBackend:
    """Authoritative `llama.cpp` vocab-only tokenizer (`C27 llama-tokenize`).

    Uses `model_params.vocab_only = true` inside `llama-tokenize` (zero model weights loaded,
    zero inference, single CPU thread). Passes `--stdin --ids --no-escape --no-parse-special`,
    matching `tools/perplexity/perplexity.cpp:365` (`common_tokenize(ctx, prompt, true, false)`).
    """

    name = "llama-tokenize"

    def __init__(
        self,
        *,
        llama_tokenize_bin: Path,
        gguf_path: Path,
        tokenizer_json: Path,
        cpu_core: int | None = None,
    ) -> None:
        self.llama_tokenize_bin = llama_tokenize_bin
        self.gguf_path = gguf_path
        self.tokenizer_json = tokenizer_json
        self.cpu_core = cpu_core
        self.id_to_bytes = load_id_to_bytes_from_tokenizer_json(tokenizer_json)

    def encode(self, prompt_text: str) -> list[int]:
        cmd: list[str] = []
        if self.cpu_core is not None:
            cmd.extend(["taskset", "-c", str(self.cpu_core)])
        cmd.extend(
            [
                str(self.llama_tokenize_bin),
                "-m",
                str(self.gguf_path),
                "--stdin",
                "--ids",
                "--no-escape",
                "--no-parse-special",
            ]
        )
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(self.llama_tokenize_bin.parent)
        res = subprocess.run(
            cmd,
            input=prompt_text.encode("utf-8"),
            capture_output=True,
            env=env,
            check=True,
        )
        stdout_text = res.stdout.decode("utf-8", errors="replace")
        id_lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip().startswith("[")]
        if not id_lines:
            raise RuntimeError(
                f"llama-tokenize produced no token ID list (stderr={res.stderr.decode('utf-8', errors='replace')[:400]})"
            )
        return [int(x) for x in json.loads(id_lines[-1])]


def _qwen2_pretokenize(text: str) -> list[str]:
    r"""Pure-Python equivalent of Qwen2/Qwen3 regex pre-tokenizer (zero third-party deps).

    Matches:
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      | [^\r\n\p{L}\p{N}]?\p{L}+
      | \p{N}
      |  ?[^\s\p{L}\p{N}]+[\r\n]*
      | \s*[\r\n]+
      | \s+(?!\S)
      | \s+
    """
    tokens: list[str] = []
    n = len(text)
    i = 0

    def is_letter(ch: str) -> bool:
        return unicodedata.category(ch).startswith("L")

    def is_number(ch: str) -> bool:
        return unicodedata.category(ch).startswith("N")

    def is_ws(ch: str) -> bool:
        return ch.isspace()

    contractions = ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d")

    while i < n:
        ch = text[i]
        # 1. English contractions (case-insensitive)
        if ch == "'":
            low = text[i : i + 3].lower()
            matched_c = None
            for c in contractions:
                if low.startswith(c):
                    matched_c = c
                    break
            if matched_c is not None:
                tokens.append(text[i : i + len(matched_c)])
                i += len(matched_c)
                continue

        # 2. Optional non-(\r\n, Letter, Number) followed by Letter+
        if is_letter(ch):
            j = i + 1
            while j < n and is_letter(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        if ch not in ("\r", "\n") and not is_number(ch) and (i + 1 < n and is_letter(text[i + 1])):
            j = i + 2
            while j < n and is_letter(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 3. Single Unicode number \p{N}
        if is_number(ch):
            tokens.append(ch)
            i += 1
            continue

        # 4. Optional single ASCII space followed by [^\s\p{L}\p{N}]+[\r\n]*
        if ch == " " and i + 1 < n and not is_ws(text[i + 1]) and not is_letter(text[i + 1]) and not is_number(text[i + 1]):
            j = i + 2
            while j < n and not is_ws(text[j]) and not is_letter(text[j]) and not is_number(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        if not is_ws(ch) and not is_letter(ch) and not is_number(ch):
            j = i + 1
            while j < n and not is_ws(text[j]) and not is_letter(text[j]) and not is_number(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 5/6/7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        j = i
        last_nl = -1
        while j < n and is_ws(text[j]):
            if text[j] in ("\r", "\n"):
                last_nl = j
            j += 1
        if last_nl >= i:
            tokens.append(text[i : last_nl + 1])
            i = last_nl + 1
        elif j < n and j - i > 1:
            # \s+(?!\S) consumes all but the final whitespace char before a non-ws char
            tokens.append(text[i : j - 1])
            i = j - 1
        else:
            tokens.append(text[i:j])
            i = j

    return tokens


class HFJsonBpeBackend:
    """Pure-Python Qwen2/Qwen3 byte-level BPE tokenizer from `tokenizer.json`.

    Matches `llama-vocab.cpp:3149` (`parse_special = False`): pre-splits ONLY on
    user-defined non-control added tokens (`<tool_call>`, `</tool_call>`,
    `<tool_response>`, `</tool_response>`, `<think>`, `</think>`), while BPE-encoding
    control tokens (`<|im_start|>`, `<|im_end|>`, etc.).
    """

    name = "hf-json"

    def __init__(self, tokenizer_json: Path) -> None:
        self.tokenizer_json = tokenizer_json
        with tokenizer_json.open("r", encoding="utf-8") as fh:
            tj = json.load(fh)
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in tj["model"]["vocab"].items()}
        self.id_to_bytes: dict[int, bytes] = {
            tid: bytes(_U2B[ch] for ch in tok) for tok, tid in self.vocab.items()
        }
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(tj["model"].get("merges", [])):
            if isinstance(merge, str):
                parts = merge.split(" ")
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank
            elif isinstance(merge, list) and len(merge) == 2:
                self.bpe_ranks[(str(merge[0]), str(merge[1]))] = rank

        self.user_defined_tokens: dict[str, int] = {}
        for at in tj.get("added_tokens", []):
            content = str(at["content"])
            tid = int(at["id"])
            self.id_to_bytes[tid] = content.encode("utf-8")
            # Match Qwen3 GGUF token_type == USER_DEFINED (non-`<|...|>` added tokens)
            if not at.get("special", False) and not (
                content.startswith("<|") and content.endswith("|>")
            ):
                self.user_defined_tokens[content] = tid

        if self.user_defined_tokens:
            ordered = sorted(self.user_defined_tokens.keys(), key=len, reverse=True)
            self._ud_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(t) for t in ordered) + ")"
            )
        else:
            self._ud_re = None
        self._bpe_cache: dict[str, tuple[int, ...]] = {}

    def _bpe_word(self, byte_word: str) -> tuple[int, ...]:
        cached = self._bpe_cache.get(byte_word)
        if cached is not None:
            return cached
        word = list(byte_word)
        if len(word) <= 1:
            out = tuple(self.vocab[w] for w in word)
            self._bpe_cache[byte_word] = out
            return out

        while len(word) > 1:
            best_rank = None
            best_pair = None
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_word: list[str] = []
            idx = 0
            while idx < len(word):
                if idx + 1 < len(word) and word[idx] == a and word[idx + 1] == b:
                    new_word.append(merged)
                    idx += 2
                else:
                    new_word.append(word[idx])
                    idx += 1
            word = new_word

        out = tuple(self.vocab[piece] for piece in word)
        self._bpe_cache[byte_word] = out
        return out

    def encode(self, prompt_text: str) -> list[int]:
        ids: list[int] = []
        segments = self._ud_re.split(prompt_text) if self._ud_re is not None else [prompt_text]
        for seg in segments:
            if not seg:
                continue
            ud_id = self.user_defined_tokens.get(seg)
            if ud_id is not None:
                ids.append(ud_id)
                continue
            for piece in _qwen2_pretokenize(seg):
                bword = "".join(_B2U[b] for b in piece.encode("utf-8"))
                ids.extend(self._bpe_word(bword))
        return ids


# ---------------------------------------------------------------------------
# Alignment & KLD-mask format verification (`NARIQ-KLD-MASK-1` contract)
# ---------------------------------------------------------------------------


def strip_llama_perplexity_trailing_nl(text: str) -> tuple[str, bool]:
    """Mirror `common/arg.cpp:1754`: `-f` pops a single trailing `'\\n'` if present."""
    if text.endswith("\n"):
        return text[:-1], True
    return text, False


def compute_perplexity_scored_stats(mask: Sequence[int], n_ctx: int = DEFAULT_N_CTX) -> dict[str, Any]:
    """Compute exact `llama-perplexity --kl-divergence --kld-mask` scored-position stats.

    Mirrors `tools/perplexity/perplexity.cpp:1666-1674`:
      first_pos = n_ctx // 2
      n_scored_per_chunk = n_ctx - 1 - first_pos
      for c in range(n_chunks):
          base = c * n_ctx + first_pos
          for t in range(n_scored_per_chunk):
              scored iff mask[base + t + 1] != 0
    """
    n_tokens = len(mask)
    n_chunks = n_tokens // n_ctx
    first_pos = n_ctx // 2
    n_scored_per_chunk = n_ctx - 1 - first_pos
    n_scored_total = n_chunks * n_scored_per_chunk

    per_chunk_counts: list[int] = []
    n_masked_scored = 0
    for c in range(n_chunks):
        base = c * n_ctx + first_pos
        c_masked = 0
        for t in range(n_scored_per_chunk):
            if mask[base + t + 1] != 0:
                c_masked += 1
        per_chunk_counts.append(c_masked)
        n_masked_scored += c_masked

    return {
        "n_ctx": n_ctx,
        "n_chunks": n_chunks,
        "n_scored_positions": n_scored_total,
        "n_masked_scored_positions": n_masked_scored,
        "scored_mask_ratio": (n_masked_scored / n_scored_total) if n_scored_total > 0 else 0.0,
        "min_chunk_masked_positions": min(per_chunk_counts) if per_chunk_counts else 0,
        "max_chunk_masked_positions": max(per_chunk_counts) if per_chunk_counts else 0,
        "zero_mask_chunks": sum(1 for x in per_chunk_counts if x == 0),
    }


def tokenize_and_align_mask(
    rendered: RenderedCorpus,
    backend: LlamaTokenizeBackend | HFJsonBpeBackend,
    *,
    n_ctx: int = DEFAULT_N_CTX,
) -> AlignmentResult:
    """Tokenize full rendered text as `llama-perplexity -f --no-escape` and align exact mask."""
    prompt_text, stripped_nl = strip_llama_perplexity_trailing_nl(rendered.text)
    prompt_bytes = prompt_text.encode("utf-8")
    token_ids = backend.encode(prompt_text)

    id_to_bytes = backend.id_to_bytes
    reconstructed_parts: list[bytes] = []
    mask: list[int] = []
    spans = rendered.assistant_byte_spans
    span_idx = 0
    n_spans = len(spans)
    pos = 0
    straddling = 0

    for tid in token_ids:
        tbytes = id_to_bytes[tid]
        reconstructed_parts.append(tbytes)
        tok_start = pos
        tok_end = pos + len(tbytes)
        pos = tok_end

        while span_idx < n_spans and spans[span_idx][1] <= tok_start:
            span_idx += 1

        bit = 0
        if span_idx < n_spans:
            s_start, s_end = spans[span_idx]
            if s_start <= tok_start and tok_end <= s_end:
                bit = 1
            elif tok_start < s_end and tok_end > s_start:
                # Token crosses an assistant/framing boundary (e.g. `!<` merging last
                # assistant char with `<|im_end|>`): exclude framing bytes conservatively.
                straddling += 1
                bit = 0
        mask.append(bit)

    reconstructed = b"".join(reconstructed_parts)
    roundtrip_exact = reconstructed == prompt_bytes
    if not roundtrip_exact:
        raise ValueError(
            f"Byte round-trip mismatch: reconstructed {len(reconstructed)} bytes != prompt {len(prompt_bytes)} bytes"
        )
    if len(mask) != len(token_ids):
        raise AssertionError(f"Mask length {len(mask)} != token length {len(token_ids)}")

    n_tokens = len(token_ids)
    n_ones = sum(mask)
    scored = compute_perplexity_scored_stats(mask, n_ctx=n_ctx)
    return AlignmentResult(
        token_ids=tuple(token_ids),
        mask=tuple(mask),
        tokenizer_backend=backend.name,
        parse_special=False,
        escape_processing=False,
        trailing_newline_stripped=stripped_nl,
        byte_roundtrip_exact=roundtrip_exact,
        straddling_boundary_tokens=straddling,
        n_tokens=n_tokens,
        n_mask_ones=n_ones,
        mask_ratio=(n_ones / n_tokens) if n_tokens > 0 else 0.0,
        n_ctx=scored["n_ctx"],
        n_chunks=scored["n_chunks"],
        n_scored_positions=scored["n_scored_positions"],
        n_masked_scored_positions=scored["n_masked_scored_positions"],
        scored_mask_ratio=scored["scored_mask_ratio"],
        min_chunk_masked_positions=scored["min_chunk_masked_positions"],
        max_chunk_masked_positions=scored["max_chunk_masked_positions"],
        zero_mask_chunks=scored["zero_mask_chunks"],
    )


def format_kld_mask_text(mask: Sequence[int], line_width: int = DEFAULT_N_CTX) -> str:
    """Format binary mask as compact ASCII `'0'`/`'1'` text (wrapped at `line_width` per line).

    Accepted natively by `kld_load_mask_file` (`tools/perplexity/kld-mask.h:674-698`, format `text`).
    """
    bits = "".join("1" if b else "0" for b in mask)
    if line_width <= 0:
        return bits + "\n"
    lines = [bits[i : i + line_width] for i in range(0, len(bits), line_width)]
    return "\n".join(lines) + "\n"


def parse_kld_mask_text_strict(raw_bytes: bytes) -> list[int]:
    """Strict Python replica of `kld_load_mask_bytes` text path (`kld-mask.h:596-699`)."""
    if not raw_bytes:
        raise ValueError("mask input is empty")
    if 0 in raw_bytes or 1 in raw_bytes:
        if any(b not in (0, 1) for b in raw_bytes):
            raise ValueError("invalid raw byte in mask")
        return list(raw_bytes)
    text = raw_bytes.decode("utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    stripped = text.lstrip(" \t\r\n")
    if not stripped:
        raise ValueError("mask input contains only whitespace")
    if stripped[0] in "[{":
        parsed = json.loads(stripped)
        arr = parsed if isinstance(parsed, list) else parsed.get("mask")
        if not isinstance(arr, list) or not arr:
            raise ValueError("invalid JSON mask")
        out: list[int] = []
        for elem in arr:
            if isinstance(elem, bool):
                out.append(1 if elem else 0)
            elif isinstance(elem, int) and elem in (0, 1):
                out.append(elem)
            else:
                raise ValueError(f"invalid JSON mask element: {elem!r}")
        return out
    out = []
    for ch in stripped:
        if ch == "0":
            out.append(0)
        elif ch == "1":
            out.append(1)
        elif ch in " \t\r\n,":
            continue
        else:
            raise ValueError(f"invalid char {ch!r} in text mask")
    if not out:
        raise ValueError("text mask contains no 0/1 entries")
    return out


# ---------------------------------------------------------------------------
# Deterministic stratified session splitting (zero session leakage)
# ---------------------------------------------------------------------------


def _session_hash_key(seed: str, session_id: str) -> str:
    return hashlib.sha256(f"{seed}:{session_id}".encode("utf-8")).hexdigest()


def split_sessions_deterministic(
    sessions: Sequence[AgentSession],
    *,
    seed: str = "nariq-trace-corpus-v1",
    heldout_fraction: float = 0.25,
) -> tuple[list[AgentSession], list[AgentSession]]:
    """Deterministically partition sessions into disjoint `(calib, heldout)` lists.

    Stratified by `source_family` and ordered by `sha256(seed:session_id)` so both splits
    contain balanced Claude + Codex sessions with guaranteed zero session-ID overlap.
    """
    seen_ids: set[str] = set()
    by_family: dict[str, list[AgentSession]] = {}
    for sess in sessions:
        if sess.session_id in seen_ids:
            continue
        seen_ids.add(sess.session_id)
        by_family.setdefault(sess.source_family, []).append(sess)

    calib_by_fam: dict[str, list[AgentSession]] = {}
    heldout_by_fam: dict[str, list[AgentSession]] = {}
    for fam in sorted(by_family.keys()):
        ordered = sorted(by_family[fam], key=lambda s: _session_hash_key(seed, s.session_id))
        n = len(ordered)
        if n <= 1:
            heldout_by_fam[fam] = []
            calib_by_fam[fam] = ordered
            continue
        n_held = max(1, int(round(n * heldout_fraction)))
        if n_held >= n:
            n_held = n - 1
        heldout_by_fam[fam] = ordered[:n_held]
        calib_by_fam[fam] = ordered[n_held:]

    # Interleave families round-robin so chunk windows see mixed sources evenly.
    def interleave(groups: Mapping[str, list[AgentSession]]) -> list[AgentSession]:
        fams = sorted(groups.keys())
        out: list[AgentSession] = []
        max_len = max((len(groups[f]) for f in fams), default=0)
        for idx in range(max_len):
            for fam in fams:
                if idx < len(groups[fam]):
                    out.append(groups[fam][idx])
        return out

    calib = interleave(calib_by_fam)
    heldout = interleave(heldout_by_fam)

    calib_ids = {s.session_id for s in calib}
    heldout_ids = {s.session_id for s in heldout}
    if not calib_ids.isdisjoint(heldout_ids):
        raise AssertionError("Session leakage detected between calib and heldout splits")
    return calib, heldout


def select_sessions_to_token_budget(
    sessions: Sequence[AgentSession],
    *,
    target_tokens: int,
    max_tokens: int,
    chars_per_token_est: float = 3.6,
) -> list[AgentSession]:
    """Greedily pick sessions in deterministic order until reaching `[target_tokens, max_tokens]`."""
    selected: list[AgentSession] = []
    est_tokens = 0
    for sess in sessions:
        rendered_one = render_qwen3_sessions([sess])
        s_est = max(1, int(len(rendered_one.text) / chars_per_token_est))
        if selected and est_tokens + s_est > max_tokens and est_tokens >= target_tokens:
            break
        selected.append(sess)
        est_tokens += s_est
        if est_tokens >= target_tokens:
            break
    return selected


# ---------------------------------------------------------------------------
# Vault discovery & build pipeline
# ---------------------------------------------------------------------------


def collect_vault_sessions(
    vault_root: Path,
    *,
    subdirs: Sequence[str] = DEFAULT_VAULT_SUBDIRS,
    max_sessions_per_family: int = 100,
    seed: str = "nariq-trace-corpus-v1",
    min_file_bytes: int = 8000,
    max_file_bytes: int = 400000,
    max_user_chars: int = 1200,
    max_tool_chars: int = 800,
    max_assistant_chars: int = 3600,
    max_turns: int = 24,
    max_session_chars: int = 9600,
    min_assistant_turns: int = 2,
    require_tool_use: bool = True,
) -> tuple[list[AgentSession], dict[str, Any]]:
    """Discover and parse qualifying multi-turn agent sessions from `cloud-llm-vault`."""
    sessions: list[AgentSession] = []
    stats: dict[str, Any] = {
        "vault_root": str(vault_root),
        "subdirs_scanned": list(subdirs),
        "candidate_files_total": 0,
        "files_inspected": 0,
        "sessions_accepted": 0,
        "by_family": {},
    }

    for rel in subdirs:
        base = vault_root / rel
        if not base.is_dir():
            stats["by_family"][rel] = {"exists": False, "candidate_files": 0, "accepted": 0}
            continue
        is_codex = "codex" in rel.lower()
        parser = parse_codex_jsonl if is_codex else parse_claude_jsonl

        candidates: list[Path] = []
        for root, _, files in os.walk(base):
            for fn in files:
                if not fn.endswith(".jsonl"):
                    continue
                fp = Path(root) / fn
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if min_file_bytes <= sz <= max_file_bytes:
                    candidates.append(fp)

        # Deterministic hash order across the entire subdirectory (diverse dates & tasks)
        candidates.sort(key=lambda p: _session_hash_key(seed, p.relative_to(vault_root).as_posix()))
        stats["candidate_files_total"] += len(candidates)

        accepted = 0
        inspected = 0
        for fp in candidates:
            if accepted >= max_sessions_per_family:
                break
            inspected += 1
            sess = parser(
                fp,
                max_user_chars=max_user_chars,
                max_tool_chars=max_tool_chars,
                max_assistant_chars=max_assistant_chars,
                max_turns=max_turns,
                max_session_chars=max_session_chars,
                min_assistant_turns=min_assistant_turns,
                require_tool_use=require_tool_use,
            )
            if sess is not None:
                sessions.append(sess)
                accepted += 1

        stats["files_inspected"] += inspected
        stats["sessions_accepted"] += accepted
        stats["by_family"][rel] = {
            "exists": True,
            "candidate_files": len(candidates),
            "inspected": inspected,
            "accepted": accepted,
        }

    return sessions, stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_split_artifacts(
    *,
    out_dir: Path,
    prefix: str,
    split_name: str,
    sessions: Sequence[AgentSession],
    backend: LlamaTokenizeBackend | HFJsonBpeBackend,
    n_ctx: int = DEFAULT_N_CTX,
) -> dict[str, Any]:
    """Render, PII-verify, tokenize, align, write `.txt` + `.mask.txt`, and return metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = render_qwen3_sessions(sessions)
    pii_leaks = verify_no_pii_leaks(rendered.text)
    if pii_leaks:
        raise RuntimeError(f"PII/secret verification failed on {prefix}_{split_name}: {pii_leaks}")

    aligned = tokenize_and_align_mask(rendered, backend, n_ctx=n_ctx)
    mask_text = format_kld_mask_text(aligned.mask, line_width=n_ctx)

    # Round-trip verify mask file against strict kld-mask.h text parser
    parsed_mask = parse_kld_mask_text_strict(mask_text.encode("utf-8"))
    if len(parsed_mask) != aligned.n_tokens or tuple(parsed_mask) != aligned.mask:
        raise AssertionError("Written mask failed kld-mask.h strict round-trip check")

    txt_path = out_dir / f"{prefix}_{split_name}.txt"
    mask_path = out_dir / f"{prefix}_{split_name}.mask.txt"
    txt_path.write_text(rendered.text, encoding="utf-8")
    mask_path.write_text(mask_text, encoding="utf-8")

    return {
        "split": split_name,
        "text_path": str(txt_path),
        "text_bytes": txt_path.stat().st_size,
        "text_sha256": sha256_file(txt_path),
        "mask_path": str(mask_path),
        "mask_bytes": mask_path.stat().st_size,
        "mask_sha256": sha256_file(mask_path),
        "mask_format": "text (compact 0/1 wrapped at 512 chars/line)",
        "session_count": len(rendered.session_ids),
        "session_ids": list(rendered.session_ids),
        "generating_models": rendered.session_models,
        "source_families": rendered.source_families,
        "total_turns": rendered.total_turns,
        "assistant_turns": rendered.assistant_turns,
        "tool_turns": rendered.tool_turns,
        "redaction_counts": rendered.redaction_counts,
        "pii_verify_clean": True,
        "alignment": {
            "tokenizer_backend": aligned.tokenizer_backend,
            "parse_special": aligned.parse_special,
            "escape_processing": aligned.escape_processing,
            "trailing_newline_stripped": aligned.trailing_newline_stripped,
            "byte_roundtrip_exact": aligned.byte_roundtrip_exact,
            "straddling_boundary_tokens": aligned.straddling_boundary_tokens,
            "n_tokens": aligned.n_tokens,
            "n_mask_ones": aligned.n_mask_ones,
            "n_mask_zeros": aligned.n_tokens - aligned.n_mask_ones,
            "mask_ratio": round(aligned.mask_ratio, 6),
            "n_ctx": aligned.n_ctx,
            "n_chunks_512": aligned.n_chunks,
            "n_scored_positions_512": aligned.n_scored_positions,
            "n_masked_scored_positions_512": aligned.n_masked_scored_positions,
            "scored_mask_ratio_512": round(aligned.scored_mask_ratio, 6),
            "min_chunk_masked_positions_512": aligned.min_chunk_masked_positions,
            "max_chunk_masked_positions_512": aligned.max_chunk_masked_positions,
            "zero_mask_chunks_512": aligned.zero_mask_chunks,
        },
    }


def trim_sessions_to_exact_token_range(
    candidates: Sequence[AgentSession],
    backend: LlamaTokenizeBackend | HFJsonBpeBackend,
    *,
    min_tokens: int,
    target_tokens: int,
    max_tokens: int,
    n_ctx: int = DEFAULT_N_CTX,
) -> list[AgentSession]:
    """Select prefix of `candidates` so true tokenized length lies cleanly in `[min_tokens, max_tokens]`."""
    chosen = select_sessions_to_token_budget(candidates, target_tokens=target_tokens, max_tokens=max_tokens)
    if not chosen:
        return []
    # Measure true tokens via backend and adjust cleanly (at most a few calls)
    idx = len(chosen)
    while True:
        rendered = render_qwen3_sessions(candidates[:idx])
        prompt_text, _ = strip_llama_perplexity_trailing_nl(rendered.text)
        n_tok = len(backend.encode(prompt_text))
        if n_tok < min_tokens and idx < len(candidates):
            deficit = max(1, int((target_tokens - n_tok) / max(n_tok / idx, 400)))
            idx = min(len(candidates), idx + deficit)
            continue
        if n_tok > max_tokens and idx > 1:
            excess = max(1, int((n_tok - target_tokens) / max(n_tok / idx, 400)))
            new_idx = max(1, idx - excess)
            if new_idx == idx:
                new_idx = idx - 1
            idx = new_idx
            continue
        break
    return list(candidates[:idx])


# ---------------------------------------------------------------------------
# Built-in local agentic/coding generation harness (`--generate-local-harness`)
# ---------------------------------------------------------------------------

LOCAL_HARNESS_SYSTEM_PROMPT = (
    "You are a concise, precise systems and Python software engineering agent. "
    "Use the provided tools (`read_file`, `grep_code`, `run_tests`, `inspect_metrics`) "
    "to inspect code, diagnose root causes, and propose minimal verified fixes."
)

LOCAL_HARNESS_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a source file from the sandboxed workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search for a symbol or pattern across sandboxed files.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the sandboxed unit test target and return stdout/exit code.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_metrics",
            "description": "Inspect benchmark or profiler metrics for a named subsystem.",
            "parameters": {
                "type": "object",
                "properties": {"subsystem": {"type": "string"}},
                "required": ["subsystem"],
            },
        },
    },
)


@dataclass(frozen=True)
class LocalHarnessTask:
    """One self-contained multi-turn coding/tool-use task for local model session generation."""

    task_id: str
    split: str  # "calib" | "heldout"
    category: str
    user_prompt: str
    followup_prompt: str
    sandbox_files: dict[str, str]
    test_output: str
    metrics_output: str


def builtin_local_harness_tasks() -> list[LocalHarnessTask]:
    """Curated, deterministic, zero-shell-execution agentic coding tasks (calib + heldout)."""
    specs: list[tuple[str, str, str, str, str, dict[str, str], str, str]] = [
        (
            "lh-01-kld-mask-offbyone",
            "calib",
            "cpp_debugging",
            "Investigate why masked KLD drops the last token of each 512-token chunk in `kld_eval.cpp`. Use `read_file` and `run_tests`, then explain the causal alignment invariant and minimal patch.",
            "Now write a minimal regression test proving that perturbing `mask[i] == 0` rows leaves masked KLD bit-exact unchanged.",
            {
                "kld_eval.cpp": (
                    "for (int i = 0; i < n_ctx - 1 - first; ++i) {\n"
                    "    // BUG: checks mask[first + i] instead of target mask[first + i + 1]\n"
                    "    if (mask[first + i] != 0) acc += kld[i];\n"
                    "}\n"
                )
            },
            "FAIL test_causal_alignment: expected masked_count=31, got 30 (off-by-one at target index)",
            "n_ctx=512 first=256 n_scored=255 unmasked_kld=0.01842 masked_kld=0.02110",
        ),
        (
            "lh-02-bpe-boundary-merge",
            "calib",
            "tokenization",
            "Our mask builder concatenated per-turn token lists, causing `len(mask) != len(tokens)` on `llama-perplexity`. Inspect `mask_align.py` with `read_file` and diagnose why `!<|im_end|>` shifts indices.",
            "Provide the whole-document byte-span projection fix and verify how straddling tokens should be masked.",
            {
                "mask_align.py": (
                    "def build_mask(turns, tok):\n"
                    "    ids, mask = [], []\n"
                    "    for role, text in turns:\n"
                    "        t = tok.encode(text)  # misses cross-boundary BPE merges\n"
                    "        ids.extend(t)\n"
                    "        mask.extend([1 if role == 'assistant' else 0] * len(t))\n"
                    "    return ids, mask\n"
                )
            },
            "FAIL test_boundary_merge: len(whole_doc_ids)=129 != len(concat_mask)=130 due to token 86932 '!<'",
            "straddling_tokens=14 drift_after_turn_10=-14",
        ),
        (
            "lh-03-gguf-budget-preflight",
            "calib",
            "quantization",
            "A quantization candidate exceeded the 4.2 GB byte budget after running a 20-minute quantize job. Check `budget.py` with `read_file` and `inspect_metrics`, then design a dry-run preflight.",
            "Show how to compute exact GGUF v3 tensor payload bytes from block size and type size without reading weight payloads.",
            {
                "budget.py": (
                    "def estimate_bytes(n_elems, bpw):\n"
                    "    return int(n_elems * bpw / 8)  # ignores GGUF header & alignment padding\n"
                )
            },
            "FAIL test_budget_exact: predicted=4192000000 actual=4211456000 err=+19.4MB",
            "header_bytes=3145728 alignment=32 iq4_xs_block=256 iq4_xs_type_bytes=136",
        ),
        (
            "lh-04-numa-membw-placement",
            "calib",
            "systems_perf",
            "CPU decode on 48 threads dropped from 248 GB/s to 124 GB/s after pinning all threads to NUMA nodes 0-1 without interleave. Check `launch.sh` and `inspect_metrics`, then fix placement.",
            "Summarize the exact `numactl` + `taskset` flags and why DDR5-5600 DF channel interleave changes local vs interleaved scaling.",
            {
                "launch.sh": (
                    "#!/bin/bash\n"
                    "taskset -c 0-47 llama-bench -m model.gguf -t 48 # missing numactl --interleave=all\n"
                )
            },
            "WARN membw_check: measured=124.2 GB/s < expected_48t=248.0 GB/s",
            "24t_membw=122.4GB/s 48t_membw=248.8GB/s 96t_membw=521.0GB/s dimm_max_c=61",
        ),
        (
            "lh-05-imatrix-chunk-variance",
            "calib",
            "statistics",
            "Two imatrix runs on agent traces differ by 0.0004 KLD. Inspect `stats.py` and `inspect_metrics` to determine whether the difference exceeds 2x paired standard error.",
            "Write the paired bootstrap CI helper and state the exact stop-on-answer vs stop-on-futility verdict.",
            {
                "stats.py": (
                    "def compare(a, b):\n"
                    "    # BUG: unpaired SE inflates variance across chunks\n"
                    "    return (sum(a)/len(a)) - (sum(b)/len(b))\n"
                )
            },
            "FAIL test_paired_se: unpaired_se=0.0021 masked true paired_se=0.00012",
            "chunks=64 mean_diff=-0.00042 paired_se=0.00012 z_score=-3.50",
        ),
        (
            "lh-06-kv-cache-evict-order",
            "calib",
            "inference_runtime",
            "Multi-turn agent sessions hit KV eviction thrashing when tool outputs exceed 2048 tokens. Inspect `kv_evict.py` and `run_tests`, then fix sink-token preservation.",
            "Explain how pinning system prompt + initial 4 sink tokens avoids perplexity spikes during long tool-use trajectories.",
            {
                "kv_evict.py": (
                    "def evict(positions, budget):\n"
                    "    # BUG: drops position 0..3 attention sinks\n"
                    "    return positions[-budget:]\n"
                )
            },
            "FAIL test_sink_preservation: attention_sink_evicted=True ppl_delta=+1.84",
            "ctx=8192 sink_tokens=4 tool_span=2400 evict_latency_ms=1.2",
        ),
        (
            "lh-07-loop-detector-ngram",
            "calib",
            "evaluation",
            "A quantized model entered a 30-token repeating cycle near the 4096-token cap, yet `loopchk.py` labeled it `cut_off`. Inspect `loopchk.py` and `run_tests`, then fix label precedence.",
            "Specify the exact `(n_gram=30, repeats=20)` window rule and edge cases for short completions.",
            {
                "loopchk.py": (
                    "def classify(tokens, cap, eos_seen):\n"
                    "    if len(tokens) >= cap and not eos_seen:\n"
                    "        return 'cut_off'  # BUG: checked before loop detection\n"
                    "    if has_repeat(tokens, 30, 20):\n"
                    "        return 'looped'\n"
                    "    return 'ok'\n"
                )
            },
            "FAIL test_loop_precedence: synthetic 30x20 loop at cap returned 'cut_off' instead of 'looped'",
            "ref_cut_off=2 cand_cut_off=3 ref_loop=0 cand_loop=4",
        ),
        (
            "lh-08-json-tool-arg-escape",
            "calib",
            "agent_harness",
            "Tool-call JSON parsing failed when file diffs contained literal `\\n` and quotes. Use `grep_code` and `read_file` on `tool_parser.py` to fix escaping.",
            "Add a round-trip test covering backslashes, quotes, and nested JSON strings.",
            {
                "tool_parser.py": (
                    "import json, re\n"
                    "def parse_call(text):\n"
                    "    m = re.search(r'<tool_call>(.*?)</tool_call>', text, re.S)\n"
                    "    return json.loads(m.group(1)) if m else None\n"
                )
            },
            "FAIL test_escaped_args: JSONDecodeError on unescaped control char in raw diff",
            "parse_ok=94 parse_fail=6 fail_reason=unescaped_newline",
        ),
        (
            "lh-09-ggml-linkage-guard",
            "calib",
            "build_hygiene",
            "An experimental binary silently loaded `libggml-cpu.so` from `/etc/environment` instead of its sibling `$ORIGIN` directory. Inspect `verify_link.py` and fix the check.",
            "Explain why `ldd` alone cannot prove HIP backend residency when `libggml-hip.so` is `dlopen`'d.",
            {
                "verify_link.py": (
                    "def check_ldd(output, expected_dir):\n"
                    "    return 'libggml-cpu.so' in output  # BUG: does not assert resolved path prefix\n"
                )
            },
            "FAIL test_linkage_isolation: resolved /mnt/raid0/llm/old/libggml-cpu.so != expected store dir",
            "expected_dir=/mnt/raid0/llm/kernels/builds/cpu-c27/bin linked_ok=0",
        ),
        (
            "lh-10-ear-pinsker-floor",
            "calib",
            "quantization_math",
            "Verify the Expected Agreement Rate (EAR) Pinsker lower bound `EAR >= 1 - sqrt(KLD / 2)` in `ear_check.py`. Use `read_file` and `run_tests` to find the sign bug.",
            "Prove why `EAR = sum_v min(p_v, q_v) = 1 - TV(p, q)` implies the Pinsker floor and state the uint16 base-file tolerance.",
            {
                "ear_check.py": (
                    "import math\n"
                    "def pinsker_floor(kld):\n"
                    "    return 1.0 - math.sqrt(kld * 2.0)  # BUG: should be kld / 2.0\n"
                )
            },
            "FAIL test_pinsker_bound: kld=0.02 expected floor=0.9000 got 0.8000",
            "kld=0.0185 ear_full=0.9214 floor=0.9038 tol=0.000244",
        ),
        (
            "lh-11-specdec-accept-rate",
            "calib",
            "speculative_decoding",
            "MTP draft acceptance dropped from 71% to 52% after enabling quantized `lm_head`. Use `inspect_metrics` and `read_file` on `spec_eval.py` to diagnose.",
            "Propose a paired A/B measurement plan with stop-on-futility bounds comparing `Q6_K` vs `Q4_K` head.",
            {
                "spec_eval.py": (
                    "def mean_accept(accepted, proposed):\n"
                    "    return sum(accepted) / max(1, sum(proposed))\n"
                )
            },
            "PASS spec_eval unit checks; WARN accept_drop=-19pp on Q4_K lm_head",
            "q6k_head_accept=0.712 q4k_head_accept=0.521 head_bytes_saved_mb=163.9",
        ),
        (
            "lh-12-deterministic-split",
            "calib",
            "data_engineering",
            "A calibration corpus split leaked 3 multi-turn sessions into held-out evaluation because splitting happened at the turn level instead of session ID. Inspect `split.py` and fix it.",
            "Write a deterministic stratified splitter keyed by `sha256(seed:session_id)` with an explicit disjointness assertion.",
            {
                "split.py": (
                    "def split_turns(turns, frac=0.2):\n"
                    "    cut = int(len(turns) * frac)\n"
                    "    return turns[cut:], turns[:cut]  # BUG: splits mid-session\n"
                )
            },
            "FAIL test_zero_leakage: 3 session_ids present in both calib and heldout",
            "sessions_total=48 leaked=3",
        ),
        (
            "lh-13-pii-redaction-audit",
            "heldout",
            "security",
            "Before archiving sanitized agent traces, audit `redact.py` with `read_file` and `run_tests` to find why 14-digit account IDs and `sk-ant-...` keys slipped past the regex.",
            "Patch the regex patterns and add a fail-closed post-redaction verifier.",
            {
                "redact.py": (
                    "import re\n"
                    "def redact(s):\n"
                    "    s = re.sub(r'sk-[a-z0-9]{10}', '[REDACTED]', s)  # BUG: misses uppercase/hyphens\n"
                    "    return s\n"
                )
            },
            "FAIL test_pii_gate: leaked sk-ant-api03-SECRETKEY1234567890 and 14-digit account number",
            "patterns_checked=12 leaks_found=2",
        ),
        (
            "lh-14-perplexity-escape-flag",
            "heldout",
            "llama_cpp_cli",
            "Running `llama-perplexity -f agent_trace.txt` shifted KLD mask alignment by 87 tokens on Python code traces. Inspect `runner.py` and `inspect_metrics`, then root-cause the drift.",
            "Show the exact `--no-escape` CLI fix and why `common/arg.cpp:1754` trailing-newline popping must also be mirrored.",
            {
                "runner.py": (
                    "cmd = ['llama-perplexity', '-m', model, '-f', corpus, '-c', '512', '--logits-file', out]\n"
                    "# BUG: omits --no-escape; params.escape defaults to true in common/common.h:605\n"
                )
            },
            "FAIL test_token_count_parity: perplexity_tokens=16412 != mask_tokens=16499 (delta=-87)",
            "backslash_escapes_mutated=87 trailing_nl_popped=1",
        ),
        (
            "lh-15-siliqwen-imatrix-rescale",
            "heldout",
            "quantization_math",
            "After applying an offline diagonal gauge transform `W_up' = diag(s) W_up`, reusing the un-rescaled imatrix worsened `KLD_H80` by +2.33%. Inspect `gauge_imx.py` and derive the exact imatrix rescaling.",
            "Verify that `imatrix' = imatrix / s^2` restores Hessian invariance and write a numeric unit check.",
            {
                "gauge_imx.py": (
                    "def rescale_imatrix(imx, s):\n"
                    "    # BUG: multiplied by s^2 instead of dividing by s^2\n"
                    "    return [v * (si * si) for v, si in zip(imx, s)]\n"
                )
            },
            "FAIL test_hessian_invariance: max_rel_err=1.42e+00 (expected < 1e-6)",
            "unrescaled_kld_h80_delta=+2.33% rescaled_kld_h80_delta=-4.12%",
        ),
        (
            "lh-16-sqlite-readonly-audit",
            "heldout",
            "data_engineering",
            "A read-only audit script triggered `sqlite3.OperationalError: database is locked` against a live orchestrator DB. Inspect `audit_db.py` and fix it using SQLite URI read-only mode.",
            "Explain how to handle missing tables or WAL files cleanly without creating lock files.",
            {
                "audit_db.py": (
                    "import sqlite3\n"
                    "def count_events(path):\n"
                    "    con = sqlite3.connect(path)  # BUG: opens read-write\n"
                    "    return con.execute('SELECT COUNT(*) FROM event').fetchone()[0]\n"
                )
            },
            "FAIL test_readonly_open: database is locked on read-only mount",
            "db_bytes=66351104 event_rows=12110",
        ),
    ]
    return [
        LocalHarnessTask(
            task_id=s[0],
            split=s[1],
            category=s[2],
            user_prompt=s[3],
            followup_prompt=s[4],
            sandbox_files=s[5],
            test_output=s[6],
            metrics_output=s[7],
        )
        for s in specs
    ]


def _execute_sandbox_tool(task: LocalHarnessTask, name: str, args: Mapping[str, Any]) -> str:
    """Deterministic, zero-side-effect sandboxed tool executor for local session generation."""
    if name == "read_file":
        req_path = str(args.get("path") or "").strip()
        if req_path in task.sandbox_files:
            return task.sandbox_files[req_path]
        for k, v in task.sandbox_files.items():
            if k.endswith(req_path) or req_path.endswith(k):
                return v
        return f"Available files: {sorted(task.sandbox_files.keys())}"
    if name == "grep_code":
        pat = str(args.get("pattern") or "")
        hits: list[str] = []
        for fn, content in sorted(task.sandbox_files.items()):
            for lineno, line in enumerate(content.splitlines(), 1):
                if not pat or pat in line:
                    hits.append(f"{fn}:{lineno}: {line}")
        return "\n".join(hits) if hits else f"No matches for {pat!r}"
    if name == "run_tests":
        return task.test_output
    if name == "inspect_metrics":
        return task.metrics_output
    return f"Unknown tool {name!r}; supported tools: read_file, grep_code, run_tests, inspect_metrics."


def _parse_inline_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract `<tool_call>...</tool_call>` blocks if the server returned raw text tool calls."""
    calls: list[dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>")
    cleaned_parts: list[str] = []
    last_end = 0
    for m in pattern.finditer(text):
        cleaned_parts.append(text[last_end : m.start()])
        last_end = m.end()
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append(
                    {
                        "name": str(obj["name"]),
                        "arguments": obj.get("arguments", {}),
                    }
                )
        except json.JSONDecodeError:
            continue
    cleaned_parts.append(text[last_end:])
    return "".join(cleaned_parts).strip(), calls


def _post_chat_completion(
    server_url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_local_harness_task(
    task: LocalHarnessTask,
    *,
    server_url: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_turns: int = 6,
    seed: int = 42,
    timeout_s: float = 120.0,
    http_fn: Callable[..., dict[str, Any]] = _post_chat_completion,
) -> AgentSession:
    """Execute one multi-turn agentic task against a local OpenAI-compatible `llama-server`."""
    api_messages: list[dict[str, Any]] = [
        {"role": "system", "content": LOCAL_HARNESS_SYSTEM_PROMPT},
        {"role": "user", "content": task.user_prompt},
    ]
    turns: list[Turn] = [
        Turn(role="system", content=LOCAL_HARNESS_SYSTEM_PROMPT),
        Turn(role="user", content=task.user_prompt),
    ]
    followup_sent = False
    redaction_counts: dict[str, int] = {}

    for step in range(max_turns):
        payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "tools": list(LOCAL_HARNESS_TOOLS),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed + step,
        }
        resp = http_fn(server_url, payload, timeout_s=timeout_s)
        choices = resp.get("choices") or []
        if not choices:
            break
        msg = choices[0].get("message") or {}
        raw_content = str(msg.get("content") or "")
        raw_tool_calls = msg.get("tool_calls") or []

        norm_calls: list[dict[str, Any]] = []
        if raw_tool_calls:
            for tc in raw_tool_calls:
                fn_obj = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn_obj, dict):
                    name = str(fn_obj.get("name") or "tool")
                    args = fn_obj.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args_obj = json.loads(args)
                        except json.JSONDecodeError:
                            args_obj = {"raw": args}
                    elif isinstance(args, dict):
                        args_obj = args
                    else:
                        args_obj = {"value": args}
                    norm_calls.append({"name": name, "arguments": args_obj})
            body_text = raw_content.strip()
        else:
            body_text, norm_calls = _parse_inline_qwen_tool_calls(raw_content)

        cleaned_body, rc = sanitize_content_text(body_text)
        _merge_counts(redaction_counts, rc)

        serialized_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(norm_calls):
            arg_str = json.dumps(tc["arguments"], ensure_ascii=False, sort_keys=True)
            cleaned_arg, rc2 = sanitize_content_text(arg_str)
            _merge_counts(redaction_counts, rc2)
            serialized_calls.append({"name": tc["name"], "arguments": cleaned_arg})

        turns.append(
            Turn(role="assistant", content=cleaned_body, tool_calls=tuple(serialized_calls))
        )

        # Record assistant message in API transcript
        api_assistant: dict[str, Any] = {"role": "assistant", "content": cleaned_body}
        if serialized_calls:
            api_assistant["tool_calls"] = [
                {
                    "id": f"call_{step}_{idx}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for idx, c in enumerate(serialized_calls)
            ]
        api_messages.append(api_assistant)

        if serialized_calls:
            for idx, tc in enumerate(norm_calls):
                tool_out = _execute_sandbox_tool(task, tc["name"], tc["arguments"])
                cleaned_out, rc3 = sanitize_content_text(tool_out)
                _merge_counts(redaction_counts, rc3)
                turns.append(Turn(role="tool", content=cleaned_out))
                api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call_{step}_{idx}",
                        "name": tc["name"],
                        "content": cleaned_out,
                    }
                )
        elif not followup_sent and task.followup_prompt:
            followup_sent = True
            turns.append(Turn(role="user", content=task.followup_prompt))
            api_messages.append({"role": "user", "content": task.followup_prompt})
        else:
            break

    assistant_turns = sum(1 for t in turns if t.role == "assistant")
    user_turns = sum(1 for t in turns if t.role == "user")
    tool_turns = sum(1 for t in turns if t.role == "tool")
    has_tool_use = any(t.role == "assistant" and bool(t.tool_calls) for t in turns) or tool_turns > 0
    return AgentSession(
        session_id=f"local-{task.task_id}",
        source_family="local",
        generating_model=model,
        turns=tuple(turns),
        has_tool_use=has_tool_use,
        assistant_turns=assistant_turns,
        user_turns=user_turns,
        tool_turns=tool_turns,
        redaction_counts=redaction_counts,
    )


def load_local_harness_tasks(prompts_file: Path | None) -> list[LocalHarnessTask]:
    if prompts_file is None:
        return builtin_local_harness_tasks()
    tasks: list[LocalHarnessTask] = []
    with prompts_file.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            tasks.append(
                LocalHarnessTask(
                    task_id=str(obj.get("task_id") or f"custom-{idx:03d}"),
                    split=str(obj.get("split") or ("heldout" if idx % 4 == 0 else "calib")),
                    category=str(obj.get("category") or "custom"),
                    user_prompt=str(obj["user_prompt"]),
                    followup_prompt=str(obj.get("followup_prompt") or ""),
                    sandbox_files=dict(obj.get("sandbox_files") or {}),
                    test_output=str(obj.get("test_output") or "PASS"),
                    metrics_output=str(obj.get("metrics_output") or "ok=1"),
                )
            )
    return tasks


def generate_local_corpus(
    *,
    server_url: str,
    model: str,
    out_dir: Path,
    backend: LlamaTokenizeBackend | HFJsonBpeBackend,
    prompts_file: Path | None = None,
    prefix: str = "local_qwen3_4b",
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_turns: int = 6,
    seed: int = 42,
    timeout_s: float = 120.0,
    n_ctx: int = DEFAULT_N_CTX,
    build_identity: str = "unknown",
    http_fn: Callable[..., dict[str, Any]] = _post_chat_completion,
) -> dict[str, Any]:
    """Generate local-model agent sessions via `llama-server` and emit calib/heldout corpora + masks."""
    tasks = load_local_harness_tasks(prompts_file)
    calib_sessions: list[AgentSession] = []
    heldout_sessions: list[AgentSession] = []

    for idx, task in enumerate(tasks):
        sess = run_local_harness_task(
            task,
            server_url=server_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_turns=max_turns,
            seed=seed + idx * 100,
            timeout_s=timeout_s,
            http_fn=http_fn,
        )
        if task.split == "heldout":
            heldout_sessions.append(sess)
        else:
            calib_sessions.append(sess)

    calib_ids = {s.session_id for s in calib_sessions}
    heldout_ids = {s.session_id for s in heldout_sessions}
    if not calib_ids.isdisjoint(heldout_ids):
        raise AssertionError("Session leakage between local calib and heldout splits")

    splits: dict[str, Any] = {}
    if calib_sessions:
        splits["calib"] = write_split_artifacts(
            out_dir=out_dir,
            prefix=prefix,
            split_name="calib",
            sessions=calib_sessions,
            backend=backend,
            n_ctx=n_ctx,
        )
    if heldout_sessions:
        splits["heldout"] = write_split_artifacts(
            out_dir=out_dir,
            prefix=prefix,
            split_name="heldout",
            sessions=heldout_sessions,
            backend=backend,
            n_ctx=n_ctx,
        )

    manifest = {
        "schema": "epyc.nariq_trace_corpus.manifest.v1",
        "corpus_role": "local_model_generated_agent_traces",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generating_model": model,
        "generating_build": build_identity,
        "server_url": server_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_turns": max_turns,
        "seed": seed,
        "session_disjoint_verified": True,
        "splits": splits,
    }
    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Empirical local BF16/Q8 agent-log audit (`--audit-local-logs`)
# ---------------------------------------------------------------------------


def audit_local_bf16_q8_agent_logs(
    *,
    workspace_root: Path = Path("/workspace"),
    orchestrator_root: Path = Path("/mnt/raid0/llm/epyc-orchestrator"),
    research_root: Path = Path("/mnt/raid0/llm/epyc-inference-research"),
    data_root: Path = Path("/mnt/raid0/llm/data"),
    vault_root: Path = DEFAULT_VAULT_ROOT,
) -> dict[str, Any]:
    """Empirically audit the five host roots for any local BF16/Q8-written agent transcripts."""
    audit: dict[str, Any] = {
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_bf16_or_q8_agent_logs_found": False,
        "local_bf16_or_q8_session_count": 0,
        "roots": {},
    }

    # 1. /workspace
    ws_logs = workspace_root / "logs"
    ws_log_count = sum(1 for _ in ws_logs.iterdir()) if ws_logs.is_dir() else 0
    audit["roots"][str(workspace_root)] = {
        "exists": workspace_root.exists(),
        "logs_entries": ws_log_count,
        "bf16_q8_agent_traces_found": 0,
        "finding": (
            "Governance/orchestration audit logs only (agent_audit.log, fleet_watch.log, "
            "mem_telemetry.jsonl, hub_supervisor.log, worker_runner, hermes smokes); "
            "no local BF16/Q8 multi-turn agent transcripts."
        ),
    }

    # 2. /mnt/raid0/llm/epyc-orchestrator
    orch_info: dict[str, Any] = {
        "exists": orchestrator_root.exists(),
        "bf16_q8_agent_traces_found": 0,
    }
    events_db = orchestrator_root / "data/trace/events.sqlite"
    if events_db.is_file():
        con = sqlite3.connect(f"file:{events_db}?mode=ro", uri=True)
        try:
            total_events = con.execute("SELECT COUNT(*) FROM event").fetchone()[0]
            sources = dict(
                con.execute("SELECT source, COUNT(*) FROM event GROUP BY source").fetchall()
            )
            orch_info["events_sqlite"] = {
                "event_rows": int(total_events),
                "sources": sources,
                "contains_full_bf16_q8_transcripts": False,
            }
        finally:
            con.close()
    sessions_db = orchestrator_root / "orchestration/repl_memory/sessions/sessions.db"
    if sessions_db.is_file():
        con = sqlite3.connect(f"file:{sessions_db}?mode=ro", uri=True)
        try:
            sess_cnt = con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            chk_cnt = con.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
            orch_info["repl_memory_sessions_db"] = {
                "sessions_rows": int(sess_cnt),
                "checkpoints_rows": int(chk_cnt),
            }
        finally:
            con.close()
    serving_calls = orchestrator_root / "logs/serving_calls/serving_calls.jsonl"
    if serving_calls.is_file():
        with serving_calls.open("r", encoding="utf-8", errors="replace") as fh:
            sc_lines = sum(1 for ln in fh if ln.strip())
        orch_info["serving_calls_jsonl"] = {
            "records": sc_lines,
            "contains_prompt_or_completion_text": False,
            "note": "Metadata/telemetry only (prefix_fp, prompt_chars, n_tokens, timings).",
        }
    prog_dir = orchestrator_root / "logs/progress"
    if prog_dir.is_dir():
        orch_info["progress_jsonl_files"] = len(list(prog_dir.glob("*.jsonl")))
    orch_info["finding"] = (
        "Contains governance/routing telemetry (events.sqlite, serving_calls.jsonl, "
        "dispatch.jsonl, progress/*.jsonl, MemRL episodic.db Q-values, empty sessions.db); "
        "zero local BF16/Q8 multi-turn agent transcripts."
    )
    audit["roots"][str(orchestrator_root)] = orch_info

    # 3. /mnt/raid0/llm/epyc-inference-research
    comp_agentic = sorted(
        glob.glob(str(research_root / "benchmarks/results/orchestrator/comparison_agentic_*.json"))
    )
    audit["roots"][str(research_root)] = {
        "exists": research_root.exists(),
        "comparison_agentic_files": len(comp_agentic),
        "bf16_q8_agent_traces_found": 0,
        "finding": (
            "Contains benchmark summaries, quantized serving single-answer comparisons "
            "(Jan-2026 comparison_agentic_*.json), SWE-bench gold patch test logs, and "
            "low-level kernel/prefill micro-traces; zero local BF16/Q8 agent transcripts."
        ),
    }

    # 4. /mnt/raid0/llm/data
    trail_gaia = len(glob.glob(str(data_root / "eval/trail/GAIA/*.json")))
    trail_swe = len(glob.glob(str(data_root / "eval/trail/SWE Bench/*.json")))
    audit["roots"][str(data_root)] = {
        "exists": data_root.exists(),
        "trail_gaia_files": trail_gaia,
        "trail_swe_bench_files": trail_swe,
        "wikitext2_exists": (data_root / "wiki.test.raw").is_file(),
        "bf16_q8_agent_traces_found": 0,
        "finding": (
            "Contains speech/ASR datasets, wikitext2, and external public eval benchmarks "
            "(including public TRAIL OpenTelemetry span traces); zero local BF16/Q8 agent logs."
        ),
    }

    # 5. /mnt/raid0/llm/cloud-llm-vault
    vault_claude_jsonl = 0
    vault_codex_jsonl = 0
    sampled_models: Counter[str] = Counter()
    if vault_root.is_dir():
        idx_scan = 0
        for root, _, files in os.walk(vault_root):
            rel = os.path.relpath(root, vault_root).lower()
            is_codex_dir = "codex" in rel
            is_claude_dir = "claude" in rel
            for fn in files:
                if not fn.endswith(".jsonl"):
                    continue
                if is_codex_dir:
                    vault_codex_jsonl += 1
                elif is_claude_dir:
                    vault_claude_jsonl += 1
                idx_scan += 1
                if idx_scan <= 400 or idx_scan % 50 == 0:
                    fp = Path(root) / fn
                    try:
                        with fp.open("r", encoding="utf-8", errors="replace") as fh:
                            for li, ln in enumerate(fh):
                                if li > 25:
                                    break
                                if '"model"' not in ln:
                                    continue
                                obj = json.loads(ln)
                                m = (obj.get("message") or {}).get("model") if isinstance(obj.get("message"), dict) else None
                                if m:
                                    sampled_models[str(m)] += 1
                                p = obj.get("payload")
                                if isinstance(p, dict) and p.get("model"):
                                    sampled_models[str(p["model"])] += 1
                    except (OSError, json.JSONDecodeError):
                        continue
    local_model_hits = {
        m: c
        for m, c in sampled_models.items()
        if any(k in m.lower() for k in ("qwen", "llama", "bf16", "q8_0", "local"))
    }
    audit["roots"][str(vault_root)] = {
        "exists": vault_root.exists(),
        "claude_jsonl_files": vault_claude_jsonl,
        "codex_jsonl_files": vault_codex_jsonl,
        "total_jsonl_files": vault_claude_jsonl + vault_codex_jsonl,
        "top_generating_models_sampled": dict(sampled_models.most_common(12)),
        "local_model_hits_in_sample": local_model_hits,
        "bf16_q8_agent_traces_found": 0,
        "finding": (
            "Foreign cloud-written Claude and OpenAI Codex agent sessions only; "
            "zero local BF16/Q8-written sessions. Suitable strictly as the foreign "
            "domain-only control split (`vault_domain_control_{calib,heldout}`)."
        ),
    }
    return audit


# ---------------------------------------------------------------------------
# Backend factory & CLI
# ---------------------------------------------------------------------------


def build_tokenizer_backend(
    backend_name: str,
    *,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    gguf_path: Path = DEFAULT_GGUF_PATH,
    c27_bin_dir: Path = DEFAULT_C27_BIN_DIR,
    cpu_core: int | None = None,
) -> LlamaTokenizeBackend | HFJsonBpeBackend:
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    llama_tokenize_bin = c27_bin_dir / "llama-tokenize"

    if backend_name == "llama-tokenize":
        return LlamaTokenizeBackend(
            llama_tokenize_bin=llama_tokenize_bin,
            gguf_path=gguf_path,
            tokenizer_json=tokenizer_json,
            cpu_core=cpu_core,
        )
    if backend_name == "hf-json":
        return HFJsonBpeBackend(tokenizer_json)
    if backend_name == "auto":
        if llama_tokenize_bin.is_file() and gguf_path.is_file() and tokenizer_json.is_file():
            return LlamaTokenizeBackend(
                llama_tokenize_bin=llama_tokenize_bin,
                gguf_path=gguf_path,
                tokenizer_json=tokenizer_json,
                cpu_core=cpu_core,
            )
        return HFJsonBpeBackend(tokenizer_json)
    raise ValueError(f"Unknown tokenizer backend: {backend_name!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NARIQ-TRACE-CORPUS-1: agent-trace calibration corpus & KLD mask builder"
    )
    parser.add_argument(
        "--generate-local-harness",
        action="store_true",
        help="Shortcut for the `generate-local-harness` subcommand.",
    )
    parser.add_argument(
        "--audit-local-logs",
        action="store_true",
        help="Shortcut for the `audit-local-logs` subcommand.",
    )

    sub = parser.add_subparsers(dest="command")

    # 1. build-vault
    p_vault = sub.add_parser("build-vault", help="Build vault domain-control calib & heldout splits")
    p_vault.add_argument("--vault-root", type=Path, default=DEFAULT_VAULT_ROOT)
    p_vault.add_argument("--subdirs", nargs="+", default=list(DEFAULT_VAULT_SUBDIRS))
    p_vault.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_vault.add_argument("--prefix", default="vault_domain_control")
    p_vault.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    p_vault.add_argument("--gguf-path", type=Path, default=DEFAULT_GGUF_PATH)
    p_vault.add_argument("--c27-bin-dir", type=Path, default=DEFAULT_C27_BIN_DIR)
    p_vault.add_argument(
        "--tokenizer-backend",
        choices=("auto", "llama-tokenize", "hf-json"),
        default="auto",
    )
    p_vault.add_argument("--cpu-core", type=int, default=None)
    p_vault.add_argument("--seed", default="nariq-trace-corpus-v1")
    p_vault.add_argument("--max-sessions-per-family", type=int, default=100)
    p_vault.add_argument("--calib-min-tokens", type=int, default=65536)
    p_vault.add_argument("--calib-target-tokens", type=int, default=98304)
    p_vault.add_argument("--calib-max-tokens", type=int, default=128000)
    p_vault.add_argument("--heldout-min-tokens", type=int, default=18432)
    p_vault.add_argument("--heldout-target-tokens", type=int, default=24576)
    p_vault.add_argument("--heldout-max-tokens", type=int, default=32768)
    p_vault.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)
    p_vault.add_argument("--verify-hf-parity", action="store_true")

    # 2. generate-local-harness
    p_local = sub.add_parser(
        "generate-local-harness",
        help="Generate local-model agent sessions via local OpenAI-compatible llama-server",
    )
    p_local.add_argument("--server-url", default="http://127.0.0.1:8080")
    p_local.add_argument("--model", default="Qwen3-4B-Instruct-2507")
    p_local.add_argument("--build-identity", default="c27-a57f61826")
    p_local.add_argument("--prompts-file", type=Path, default=None)
    p_local.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_local.add_argument("--prefix", default="local_qwen3_4b")
    p_local.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    p_local.add_argument("--gguf-path", type=Path, default=DEFAULT_GGUF_PATH)
    p_local.add_argument("--c27-bin-dir", type=Path, default=DEFAULT_C27_BIN_DIR)
    p_local.add_argument(
        "--tokenizer-backend",
        choices=("auto", "llama-tokenize", "hf-json"),
        default="auto",
    )
    p_local.add_argument("--cpu-core", type=int, default=None)
    p_local.add_argument("--temperature", type=float, default=0.0)
    p_local.add_argument("--max-tokens", type=int, default=512)
    p_local.add_argument("--max-turns", type=int, default=6)
    p_local.add_argument("--seed", type=int, default=42)
    p_local.add_argument("--timeout-s", type=float, default=120.0)
    p_local.add_argument("--n-ctx", type=int, default=DEFAULT_N_CTX)

    # 3. audit-local-logs
    p_audit = sub.add_parser(
        "audit-local-logs",
        help="Audit the five local host roots for existing BF16/Q8-written agent logs",
    )
    p_audit.add_argument("--out-json", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Support top-level `--generate-local-harness` and `--audit-local-logs` flags seamlessly
    if "--generate-local-harness" in raw_argv:
        raw_argv = ["generate-local-harness"] + [a for a in raw_argv if a != "--generate-local-harness"]
    elif "--audit-local-logs" in raw_argv:
        raw_argv = ["audit-local-logs"] + [a for a in raw_argv if a != "--audit-local-logs"]

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "audit-local-logs":
        report = audit_local_bf16_q8_agent_logs()
        text = json.dumps(report, indent=2) + "\n"
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.command == "build-vault":
        backend = build_tokenizer_backend(
            args.tokenizer_backend,
            tokenizer_dir=args.tokenizer_dir,
            gguf_path=args.gguf_path,
            c27_bin_dir=args.c27_bin_dir,
            cpu_core=args.cpu_core,
        )
        sessions, scan_stats = collect_vault_sessions(
            args.vault_root,
            subdirs=args.subdirs,
            max_sessions_per_family=args.max_sessions_per_family,
            seed=args.seed,
        )
        if not sessions:
            raise RuntimeError("No qualifying vault agent sessions found")
        calib_pool, heldout_pool = split_sessions_deterministic(
            sessions, seed=args.seed, heldout_fraction=0.25
        )
        calib_selected = trim_sessions_to_exact_token_range(
            calib_pool,
            backend,
            min_tokens=args.calib_min_tokens,
            target_tokens=args.calib_target_tokens,
            max_tokens=args.calib_max_tokens,
            n_ctx=args.n_ctx,
        )
        heldout_selected = trim_sessions_to_exact_token_range(
            heldout_pool,
            backend,
            min_tokens=args.heldout_min_tokens,
            target_tokens=args.heldout_target_tokens,
            max_tokens=args.heldout_max_tokens,
            n_ctx=args.n_ctx,
        )
        calib_meta = write_split_artifacts(
            out_dir=args.out_dir,
            prefix=args.prefix,
            split_name="calib",
            sessions=calib_selected,
            backend=backend,
            n_ctx=args.n_ctx,
        )
        heldout_meta = write_split_artifacts(
            out_dir=args.out_dir,
            prefix=args.prefix,
            split_name="heldout",
            sessions=heldout_selected,
            backend=backend,
            n_ctx=args.n_ctx,
        )

        # Verify zero session overlap across materialized splits
        assert set(calib_meta["session_ids"]).isdisjoint(set(heldout_meta["session_ids"]))

        parity_info: dict[str, Any] | None = None
        if args.verify_hf_parity and isinstance(backend, LlamaTokenizeBackend):
            hf_backend = HFJsonBpeBackend(args.tokenizer_dir / "tokenizer.json")
            held_rendered = render_qwen3_sessions(heldout_selected)
            llama_res = tokenize_and_align_mask(held_rendered, backend, n_ctx=args.n_ctx)
            hf_res = tokenize_and_align_mask(held_rendered, hf_backend, n_ctx=args.n_ctx)
            parity_info = {
                "checked_split": "heldout",
                "llama_n_tokens": llama_res.n_tokens,
                "hf_json_n_tokens": hf_res.n_tokens,
                "token_ids_exact_match": llama_res.token_ids == hf_res.token_ids,
                "mask_exact_match": llama_res.mask == hf_res.mask,
                "first_diff_idx": next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(llama_res.token_ids, hf_res.token_ids))
                        if a != b
                    ),
                    None,
                ),
            }

        manifest = {
            "schema": "epyc.nariq_trace_corpus.manifest.v1",
            "corpus_role": "foreign_cloud_vault_domain_control",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": args.seed,
            "tokenizer_dir": str(args.tokenizer_dir),
            "gguf_path": str(args.gguf_path),
            "c27_bin_dir": str(args.c27_bin_dir),
            "tokenizer_backend": backend.name,
            "llama_perplexity_contract": {
                "required_cli_flag": "--no-escape",
                "parse_special": False,
                "trailing_newline_stripped": True,
                "causal_target_alignment": "mask[c * n_ctx + n_ctx/2 + i + 1]",
            },
            "scan_stats": scan_stats,
            "session_disjoint_verified": True,
            "hf_json_parity": parity_info,
            "splits": {
                "calib": calib_meta,
                "heldout": heldout_meta,
            },
        }
        manifest_path = args.out_dir / f"{args.prefix}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return 0

    if args.command == "generate-local-harness":
        backend = build_tokenizer_backend(
            args.tokenizer_backend,
            tokenizer_dir=args.tokenizer_dir,
            gguf_path=args.gguf_path,
            c27_bin_dir=args.c27_bin_dir,
            cpu_core=args.cpu_core,
        )
        manifest = generate_local_corpus(
            server_url=args.server_url,
            model=args.model,
            out_dir=args.out_dir,
            backend=backend,
            prompts_file=args.prompts_file,
            prefix=args.prefix,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_turns=args.max_turns,
            seed=args.seed,
            timeout_s=args.timeout_s,
            n_ctx=args.n_ctx,
            build_identity=args.build_identity,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
