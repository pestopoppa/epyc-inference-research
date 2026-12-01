#!/usr/bin/env python3
"""TB-SEM-1 Native Thinking-Budget Semantics Probe Harness.

Implements the finite 3-arm native thinking-budget semantics probe specified in
``handoffs/active/context-and-token-economy.md`` (``TB-SEM-1`` / ``TOC-CMP-12``
Step 3) using the exact request-field contract from
``epyc-orchestrator/src/backends/serving_params.py::thinking_budget_fields``.

Arms (identical prompt, ``temperature=0.0``, ``seed=42``, ``max_tokens=128``):
  1. ``thinking_enabled_budget_omitted``:
     ``chat_template_kwargs={"enable_thinking": True}``, ``thinking_budget_tokens`` omitted.
  2. ``thinking_enabled_budget_8``:
     ``chat_template_kwargs={"enable_thinking": True}``, ``thinking_budget_tokens=8``
     (+ ``reasoning_budget_message`` via ``thinking_budget_fields(8)``).
  3. ``thinking_disabled_budget_omitted``:
     ``chat_template_kwargs={"enable_thinking": False}``, ``thinking_budget_tokens`` omitted.

Modes:
  - ``--dry-run``: builds canonical request payloads + digests with zero network/inference.
  - ``--replay-json``: evaluates a captured 3-arm JSON record offline.
  - ``--live-endpoint``: probes a running ``/v1/chat/completions`` endpoint without retries,
    stopping on futility at the first custody/identity/transport/field failure or deadline,
    and stopping on answer after 3 clean responses.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

SCHEMA_VERSION = "epyc.tb_sem1_thinking_budget_probe.v1"
PROBE_ID = "TB-SEM-1"
HANDOFF_REF = "handoffs/active/context-and-token-economy.md:166-167"

DEFAULT_MODEL_ID = "Qwen3.6-35B-A3B-MTP"
DEFAULT_QUANT = "Q8_0"
DEFAULT_KERNEL = "production-consolidated-v10"
DEFAULT_COMMIT = "ffc1bac82"
DEFAULT_BUILD = "10303"

DEFAULT_PROMPT = (
    "Compute 17 * 23 + 19 step by step, then give only the final integer."
)
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 128
DEFAULT_DEADLINE_S = 1200.0
DEFAULT_REQUEST_TIMEOUT_S = 1200.0

BUDGET_ARM2_TOKENS = 8
BUDGET_EXPLICIT_MAX_TOKENS = 12
BUDGET_ESTIMATED_MAX_TOKENS = 16

#: Mirrors ``epyc-orchestrator/src/backends/serving_params.py::THINK_BUDGET_MESSAGE``.
THINK_BUDGET_MESSAGE = (
    "\n\n[Thinking budget for this turn is used up. Stop deliberating now "
    "and act on your best current conclusion.]\n"
)

VERDICT_RETIRE_STEP3 = "RETIRE_TOC_CMP_12_STEP3"
VERDICT_NEEDS_FIX = "NEEDS_STEP3_SUPPRESS_FIX"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE_CUSTODY_OR_TRANSPORT"

_ERROR_FINISH_REASONS = frozenset({"error", "abort", "aborted", "cancelled", "unknown"})
_THINK_SPAN_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)


@dataclass(frozen=True)
class ArmSpec:
    """Immutable specification of one TB-SEM-1 probe arm."""

    arm_id: str
    enable_thinking: bool
    thinking_budget_tokens: int
    description: str


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="thinking_enabled_budget_omitted",
        enable_thinking=True,
        thinking_budget_tokens=0,
        description="Thinking enabled; thinking_budget_tokens omitted (0 -> {}).",
    ),
    ArmSpec(
        arm_id="thinking_enabled_budget_8",
        enable_thinking=True,
        thinking_budget_tokens=BUDGET_ARM2_TOKENS,
        description="Thinking enabled; thinking_budget_tokens=8.",
    ),
    ArmSpec(
        arm_id="thinking_disabled_budget_omitted",
        enable_thinking=False,
        thinking_budget_tokens=0,
        description="Thinking disabled (enable_thinking=false); budget omitted (0 -> {}).",
    ),
)
ARM_SPEC_BY_ID: dict[str, ArmSpec] = {spec.arm_id: spec for spec in ARM_SPECS}
REQUIRED_ARM_IDS: tuple[str, ...] = tuple(spec.arm_id for spec in ARM_SPECS)


def thinking_budget_fields(
    tokens: int,
    message: str | None = THINK_BUDGET_MESSAGE,
) -> dict[str, Any]:
    """Return llama-server chat-lane budget fields; ``{}`` for ``0`` by design.

    Mirrors ``epyc-orchestrator/src/backends/serving_params.py::thinking_budget_fields``.
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"thinking budget must be a non-negative int, got {tokens!r}")
    if tokens == 0:
        return {}
    out: dict[str, Any] = {"thinking_budget_tokens": tokens}
    if message:
        out["reasoning_budget_message"] = message
    return out


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest for UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON deterministically for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Return SHA-256 digest of deterministic JSON serialization."""
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path) -> str:
    """Stream-compute SHA-256 digest for a file."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round_float(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), 6)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def build_arm_payload(
    arm: ArmSpec,
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = DEFAULT_MODEL_ID,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    budget_message: str | None = THINK_BUDGET_MESSAGE,
) -> dict[str, Any]:
    """Build the canonical ``/v1/chat/completions`` request payload for an arm."""
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": arm.enable_thinking},
    }
    if model:
        payload["model"] = model
    payload.update(thinking_budget_fields(arm.thinking_budget_tokens, message=budget_message))
    return payload


def _inspect_file_custody(
    label: str,
    path_str: str | None,
    expected_sha256: str | None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not path_str:
        if expected_sha256:
            errors.append(f"{label}_sha256_expected_but_path_missing")
        return {"path": "UNKNOWN", "sha256": "UNKNOWN", "size_bytes": "UNKNOWN"}, errors

    path = Path(path_str)
    if not path.is_file():
        errors.append(f"{label}_file_missing:{path}")
        return {"path": str(path), "sha256": "MISSING", "size_bytes": "MISSING"}, errors

    digest = sha256_file(path)
    size_bytes = path.stat().st_size
    if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
        errors.append(
            f"{label}_sha256_mismatch:expected={expected_sha256.strip().lower()},actual={digest}"
        )
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "size_bytes": size_bytes,
    }, errors


def _probe_binary_version(binary_path: str | None) -> str:
    if not binary_path:
        return "UNKNOWN"
    path = Path(binary_path)
    if not path.is_file():
        return "MISSING"
    try:
        proc = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out if out else "UNKNOWN"
    except OSError:
        return "UNKNOWN"
    except subprocess.TimeoutExpired:
        return "UNKNOWN"


def _probe_git_source(repo_dir: Path | None) -> dict[str, Any]:
    if repo_dir is None:
        return {"repo": "UNKNOWN", "commit": "UNKNOWN", "dirty": "UNKNOWN"}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if head.returncode != 0:
            return {"repo": str(repo_dir), "commit": "UNKNOWN", "dirty": "UNKNOWN"}
        status = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        dirty: Any = bool(status.stdout.strip()) if status.returncode == 0 else "UNKNOWN"
        return {
            "repo": str(repo_dir),
            "commit": head.stdout.strip() or "UNKNOWN",
            "dirty": dirty,
        }
    except (OSError, subprocess.TimeoutExpired):
        return {"repo": str(repo_dir), "commit": "UNKNOWN", "dirty": "UNKNOWN"}


def collect_local_custody(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    quant: str = DEFAULT_QUANT,
    kernel: str = DEFAULT_KERNEL,
    expected_commit: str | None = None,
    expected_build: str | None = None,
    expected_model: str | None = None,
    model_path: str | None = None,
    expected_model_sha256: str | None = None,
    binary_path: str | None = None,
    expected_binary_sha256: str | None = None,
    template_path: str | None = None,
    expected_template_sha256: str | None = None,
    source_repo: Path | None = None,
    probe_binary_ver: bool = True,
) -> dict[str, Any]:
    """Collect local source/model/template/binary custody without inventing missing values."""
    errors: list[str] = []
    model_info, model_errs = _inspect_file_custody("model", model_path, expected_model_sha256)
    binary_info, binary_errs = _inspect_file_custody("binary", binary_path, expected_binary_sha256)
    template_info, template_errs = _inspect_file_custody(
        "template", template_path, expected_template_sha256
    )
    errors.extend(model_errs)
    errors.extend(binary_errs)
    errors.extend(template_errs)

    binary_version = _probe_binary_version(binary_path) if probe_binary_ver else "UNKNOWN"
    if expected_commit and binary_version not in {"UNKNOWN", "MISSING"}:
        if expected_commit not in binary_version:
            errors.append(
                f"binary_commit_mismatch:expected={expected_commit},version={binary_version}"
            )
    if expected_build and binary_version not in {"UNKNOWN", "MISSING"}:
        if expected_build not in binary_version:
            errors.append(
                f"binary_build_mismatch:expected={expected_build},version={binary_version}"
            )

    repo_root = source_repo if source_repo is not None else Path(__file__).resolve().parents[2]
    source_info = _probe_git_source(repo_root)

    return {
        "target_spec": {
            "model_id": model_id,
            "quant": quant,
            "kernel": kernel,
            "reference_commit": DEFAULT_COMMIT,
            "reference_build": DEFAULT_BUILD,
        },
        "expected": {
            "model": expected_model or "UNSET",
            "commit": expected_commit or "UNSET",
            "build": expected_build or "UNSET",
            "model_sha256": expected_model_sha256 or "UNSET",
            "binary_sha256": expected_binary_sha256 or "UNSET",
            "template_sha256": expected_template_sha256 or "UNSET",
        },
        "source": source_info,
        "model_artifact": model_info,
        "binary_artifact": {**binary_info, "version_output": binary_version},
        "template_artifact": template_info,
        "runtime": {
            "endpoint": "UNKNOWN",
            "server_props_status": "UNKNOWN",
            "server_props_sha256": "UNKNOWN",
            "server_template_sha256": "UNKNOWN",
            "server_models_status": "UNKNOWN",
            "server_models_sha256": "UNKNOWN",
            "served_model_ids": [],
            "server_build_info": "UNKNOWN",
        },
        "custody_errors": errors,
    }


def _extract_reasoning_signals(
    *,
    reasoning_content: Any,
    content: Any,
    usage: Any,
) -> dict[str, Any]:
    """Analyze native reasoning fields without mutating verbatim payloads."""
    rc_str = reasoning_content if isinstance(reasoning_content, str) else ""
    content_str = content if isinstance(content, str) else ""

    has_rc_text = bool(rc_str.strip())
    has_think_tag = "<think>" in content_str or "</think>" in content_str

    raw_reasoning_text = ""
    reasoning_source = "none"
    if has_rc_text:
        raw_reasoning_text = rc_str
        reasoning_source = "reasoning_content"
    elif has_think_tag:
        spans = _THINK_SPAN_RE.findall(content_str)
        raw_reasoning_text = "\n".join(s for s in spans if s)
        reasoning_source = "content_think_tag"

    budget_msg_stripped = raw_reasoning_text
    budget_msg_detected = False
    stripped_msg = THINK_BUDGET_MESSAGE.strip()
    if stripped_msg and stripped_msg in budget_msg_stripped:
        budget_msg_detected = True
        budget_msg_stripped = budget_msg_stripped.replace(stripped_msg, "")

    effective_text = budget_msg_stripped.strip()
    explicit_reasoning_tokens: int | None = None
    if isinstance(usage, Mapping):
        details = usage.get("completion_tokens_details")
        if isinstance(details, Mapping) and _is_int(details.get("reasoning_tokens")):
            val = int(details["reasoning_tokens"])
            if val >= 0:
                explicit_reasoning_tokens = val

    if not effective_text:
        estimated_tokens = 0
    else:
        estimated_tokens = max(1, math.ceil(len(effective_text) / 4.0))

    if explicit_reasoning_tokens is not None:
        effective_tokens = explicit_reasoning_tokens
        token_basis = "explicit_usage"
    elif effective_text:
        effective_tokens = estimated_tokens
        token_basis = "char_div_4_estimate"
    else:
        effective_tokens = 0
        token_basis = "empty"

    reasoning_detected = has_rc_text or has_think_tag or (
        explicit_reasoning_tokens is not None and explicit_reasoning_tokens > 0
    )

    return {
        "reasoning_detected": reasoning_detected,
        "reasoning_source": reasoning_source,
        "has_reasoning_content_text": has_rc_text,
        "has_think_tag_in_content": has_think_tag,
        "budget_message_detected": budget_msg_detected,
        "raw_reasoning_chars": len(raw_reasoning_text),
        "effective_reasoning_chars": len(effective_text),
        "explicit_reasoning_tokens": explicit_reasoning_tokens,
        "estimated_reasoning_tokens": estimated_tokens,
        "effective_reasoning_tokens": effective_tokens,
        "reasoning_token_basis": token_basis,
    }


def extract_arm_observation(
    arm_spec: ArmSpec,
    *,
    request_payload: Mapping[str, Any] | None,
    raw_response: Any,
    raw_response_bytes: bytes | None = None,
    http_status: int | None = 200,
    transport_error: str | None = None,
    elapsed_s: float | None = None,
    require_timings: bool = True,
) -> dict[str, Any]:
    """Normalize one arm response while preserving verbatim native fields & custody digests."""
    req_dict = dict(request_payload) if isinstance(request_payload, Mapping) else None
    request_sha256 = canonical_json_sha256(req_dict) if req_dict is not None else "UNKNOWN"
    prompt_sha256 = "UNKNOWN"
    if req_dict is not None:
        msgs = req_dict.get("messages")
        if isinstance(msgs, list) and msgs and isinstance(msgs[0], Mapping):
            msg_content = msgs[0].get("content")
            if isinstance(msg_content, str):
                prompt_sha256 = sha256_text(msg_content)

    missing_fields: list[str] = []
    server_errors: list[str] = []

    if raw_response_bytes is not None:
        response_sha256 = sha256_bytes(raw_response_bytes)
    elif isinstance(raw_response, (dict, list)):
        response_sha256 = canonical_json_sha256(raw_response)
    else:
        response_sha256 = "UNKNOWN"

    reasoning_content: Any = None
    reasoning_content_present = False
    content: Any = None
    content_present = False
    finish_reason: Any = None
    usage: Any = None
    timings: Any = None
    response_model: Any = None

    if transport_error:
        server_errors.append(transport_error)
    elif http_status is not None and http_status != 200:
        server_errors.append(f"HTTP_{http_status}")

    if not transport_error and (http_status is None or http_status == 200):
        if not isinstance(raw_response, Mapping):
            missing_fields.append("response_object")
        else:
            if "error" in raw_response and raw_response["error"] is not None:
                server_errors.append("response_error_field")
            response_model = raw_response.get("model")
            choices = raw_response.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                missing_fields.append("choices[0]")
            else:
                choice0 = choices[0]
                finish_reason = choice0.get("finish_reason")
                if not isinstance(finish_reason, str) or not finish_reason.strip():
                    missing_fields.append("choices[0].finish_reason")
                elif finish_reason.strip().lower() in _ERROR_FINISH_REASONS:
                    server_errors.append(f"finish_reason_{finish_reason.strip().lower()}")

                message = choice0.get("message")
                if not isinstance(message, Mapping):
                    missing_fields.append("choices[0].message")
                else:
                    reasoning_content_present = "reasoning_content" in message
                    reasoning_content = message.get("reasoning_content")
                    content_present = "content" in message
                    content = message.get("content")
                    if not content_present or not isinstance(content, str):
                        missing_fields.append("choices[0].message.content")

            usage_raw = raw_response.get("usage")
            if not isinstance(usage_raw, Mapping):
                missing_fields.append("usage")
            else:
                usage = copy.deepcopy(dict(usage_raw))
                if not _is_int(usage.get("completion_tokens")):
                    missing_fields.append("usage.completion_tokens")
                if not _is_int(usage.get("prompt_tokens")):
                    missing_fields.append("usage.prompt_tokens")

            timings_raw = raw_response.get("timings")
            if isinstance(timings_raw, Mapping):
                timings = copy.deepcopy(dict(timings_raw))
            elif require_timings:
                missing_fields.append("timings")

    signals = _extract_reasoning_signals(
        reasoning_content=reasoning_content,
        content=content,
        usage=usage,
    )

    rc_sha256 = sha256_text(reasoning_content) if isinstance(reasoning_content, str) else "UNKNOWN"
    content_sha256 = sha256_text(content) if isinstance(content, str) else "UNKNOWN"

    return {
        "arm_id": arm_spec.arm_id,
        "enable_thinking": arm_spec.enable_thinking,
        "thinking_budget_tokens": arm_spec.thinking_budget_tokens,
        "request_payload": req_dict,
        "request_sha256": request_sha256,
        "prompt_sha256": prompt_sha256,
        "http_status": http_status if http_status is not None else "UNKNOWN",
        "transport_error": transport_error,
        "elapsed_s": _round_float(elapsed_s),
        "response_sha256": response_sha256,
        "response_model": response_model if response_model is not None else "UNKNOWN",
        "native_fields": {
            "reasoning_content_present": reasoning_content_present,
            "reasoning_content": reasoning_content,
            "reasoning_content_sha256": rc_sha256,
            "content_present": content_present,
            "content": content,
            "content_sha256": content_sha256,
            "finish_reason": finish_reason if finish_reason is not None else "UNKNOWN",
            "usage": usage if usage is not None else "UNKNOWN",
            "timings": timings if timings is not None else "UNKNOWN",
        },
        "raw_response": copy.deepcopy(raw_response) if raw_response is not None else None,
        "missing_fields": missing_fields,
        "server_errors": server_errors,
        "analysis": signals,
    }


def _coerce_arm_record(
    item: Mapping[str, Any],
    *,
    require_timings: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    arm_id = item.get("arm_id")
    if not isinstance(arm_id, str) or arm_id not in ARM_SPEC_BY_ID:
        return None, f"unknown_arm_id:{arm_id!r}"
    arm_spec = ARM_SPEC_BY_ID[arm_id]
    if "native_fields" in item and "analysis" in item:
        return copy.deepcopy(dict(item)), None

    req_payload = item.get("request_payload")
    if req_payload is None:
        req_payload = item.get("request")
    raw_resp = item.get("raw_response")
    if raw_resp is None and "response" in item:
        raw_resp = item.get("response")
    http_status = item.get("http_status", 200)
    transport_error = item.get("transport_error")
    elapsed_s = item.get("elapsed_s")
    obs = extract_arm_observation(
        arm_spec,
        request_payload=req_payload if isinstance(req_payload, Mapping) else None,
        raw_response=raw_resp,
        http_status=http_status if isinstance(http_status, int) else None,
        transport_error=transport_error if isinstance(transport_error, str) else None,
        elapsed_s=float(elapsed_s) if isinstance(elapsed_s, (int, float)) else None,
        require_timings=require_timings,
    )
    return obs, None


def _validate_arm_request_custody(obs: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    arm_id = obs["arm_id"]
    spec = ARM_SPEC_BY_ID[arm_id]
    payload = obs.get("request_payload")
    if not isinstance(payload, Mapping):
        return errs

    kwargs = payload.get("chat_template_kwargs")
    if not isinstance(kwargs, Mapping) or kwargs.get("enable_thinking") is not spec.enable_thinking:
        errs.append(f"{arm_id}:enable_thinking_mismatch")

    if spec.thinking_budget_tokens == 0:
        if "thinking_budget_tokens" in payload:
            errs.append(f"{arm_id}:unexpected_thinking_budget_tokens")
        if "reasoning_budget_message" in payload:
            errs.append(f"{arm_id}:unexpected_reasoning_budget_message")
    else:
        if payload.get("thinking_budget_tokens") != spec.thinking_budget_tokens:
            errs.append(f"{arm_id}:thinking_budget_tokens_mismatch")
    return errs


def evaluate_tb_sem1_responses(
    arm_records: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    custody: Mapping[str, Any] | None = None,
    expected_custody: Mapping[str, Any] | None = None,
    budget_explicit_max_tokens: int = BUDGET_EXPLICIT_MAX_TOKENS,
    budget_estimated_max_tokens: int = BUDGET_ESTIMATED_MAX_TOKENS,
    require_timings: bool = True,
    stop_reason_override: str | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate 3-arm TB-SEM-1 responses and decide TOC-CMP-12 Step 3."""
    raw_items: list[Mapping[str, Any]]
    if isinstance(arm_records, Mapping):
        raw_items = [
            {"arm_id": k, **v} if "arm_id" not in v else v
            for k, v in arm_records.items()
        ]
    else:
        raw_items = list(arm_records)

    normalized: list[dict[str, Any]] = []
    custody_issues: list[str] = []
    if custody and isinstance(custody.get("custody_errors"), list):
        custody_issues.extend(str(x) for x in custody["custody_errors"])

    seen_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        obs, coerce_err = _coerce_arm_record(item, require_timings=require_timings)
        if coerce_err or obs is None:
            custody_issues.append(coerce_err or "invalid_arm_record")
            continue
        aid = obs["arm_id"]
        if aid in seen_ids:
            custody_issues.append(f"duplicate_arm_id:{aid}")
            continue
        seen_ids.add(aid)
        normalized.append(obs)
        by_id[aid] = obs

    missing_arms = [aid for aid in REQUIRED_ARM_IDS if aid not in by_id]
    if missing_arms:
        custody_issues.append(f"missing_arms:{','.join(missing_arms)}")

    prompt_hashes = {
        obs["prompt_sha256"]
        for obs in normalized
        if obs.get("prompt_sha256") not in {None, "UNKNOWN"}
    }
    if len(prompt_hashes) > 1:
        custody_issues.append("cross_arm_prompt_sha256_mismatch")

    sampling_tuples: set[tuple[Any, Any, Any]] = set()
    for obs in normalized:
        custody_issues.extend(_validate_arm_request_custody(obs))
        req = obs.get("request_payload")
        if isinstance(req, Mapping):
            sampling_tuples.add(
                (req.get("temperature"), req.get("seed"), req.get("max_tokens"))
            )
    if len(sampling_tuples) > 1:
        custody_issues.append("cross_arm_sampling_params_mismatch")

    served_models = {
        str(obs["response_model"])
        for obs in normalized
        if obs.get("response_model") not in {None, "", "UNKNOWN"}
    }
    if len(served_models) > 1:
        custody_issues.append("cross_arm_response_model_mismatch")

    if expected_custody:
        exp_model = expected_custody.get("model")
        if isinstance(exp_model, str) and exp_model and exp_model != "UNSET":
            for m in served_models:
                if exp_model != m and exp_model not in m:
                    custody_issues.append(f"expected_model_mismatch:expected={exp_model},actual={m}")
            runtime_models = (custody or {}).get("runtime", {}).get("served_model_ids", [])
            if isinstance(runtime_models, list) and runtime_models:
                if not any(exp_model == str(rm) or exp_model in str(rm) for rm in runtime_models):
                    custody_issues.append(
                        f"expected_model_not_in_server_models:expected={exp_model},served={runtime_models}"
                    )
        exp_commit = expected_custody.get("commit")
        if isinstance(exp_commit, str) and exp_commit and exp_commit != "UNSET":
            bin_ver = str((custody or {}).get("binary_artifact", {}).get("version_output", "UNKNOWN"))
            props_info = str((custody or {}).get("runtime", {}).get("server_build_info", "UNKNOWN"))
            if bin_ver != "UNKNOWN" and exp_commit not in bin_ver:
                custody_issues.append(f"expected_commit_mismatch_binary:{exp_commit}")
            if props_info != "UNKNOWN" and exp_commit not in props_info:
                custody_issues.append(f"expected_commit_mismatch_server:{exp_commit}")
            if bin_ver == "UNKNOWN" and props_info == "UNKNOWN":
                custody_issues.append(f"expected_commit_unverified:{exp_commit}")
        exp_build = expected_custody.get("build")
        if isinstance(exp_build, str) and exp_build and exp_build != "UNSET":
            bin_ver = str((custody or {}).get("binary_artifact", {}).get("version_output", "UNKNOWN"))
            props_info = str((custody or {}).get("runtime", {}).get("server_build_info", "UNKNOWN"))
            if bin_ver != "UNKNOWN" and exp_build not in bin_ver:
                custody_issues.append(f"expected_build_mismatch_binary:{exp_build}")
            if props_info != "UNKNOWN" and exp_build not in props_info:
                custody_issues.append(f"expected_build_mismatch_server:{exp_build}")
            if bin_ver == "UNKNOWN" and props_info == "UNKNOWN":
                custody_issues.append(f"expected_build_unverified:{exp_build}")

    transport_or_field_issues: list[str] = []
    for obs in normalized:
        aid = obs["arm_id"]
        for err in obs.get("server_errors", []):
            transport_or_field_issues.append(f"{aid}:{err}")
        for mf in obs.get("missing_fields", []):
            transport_or_field_issues.append(f"{aid}:missing:{mf}")

    decision_reasons: list[str] = []
    if custody_issues or transport_or_field_issues:
        verdict = VERDICT_INCONCLUSIVE
        action = "HOLD_REPROBE_CUSTODY_OR_TRANSPORT"
        decision_reasons.extend(custody_issues)
        decision_reasons.extend(transport_or_field_issues)
        stop_reason = stop_reason_override or "FUTILITY_CUSTODY_OR_TRANSPORT_FAILURE"
    else:
        arm1 = by_id[REQUIRED_ARM_IDS[0]]
        arm2 = by_id[REQUIRED_ARM_IDS[1]]
        arm3 = by_id[REQUIRED_ARM_IDS[2]]

        arm1_reasoning = bool(arm1["analysis"]["reasoning_detected"])
        arm3_leaked = bool(arm3["analysis"]["reasoning_detected"])

        a2_sig = arm2["analysis"]
        cap_limit = (
            budget_explicit_max_tokens
            if a2_sig["explicit_reasoning_tokens"] is not None
            else budget_estimated_max_tokens
        )
        a2_finish = str(arm2["native_fields"]["finish_reason"])
        a2_content = str(arm2["native_fields"]["content"] or "")
        a2_hit_length_in_think = (
            a2_finish == "length"
            and not a2_content.strip()
            and bool(a2_sig["reasoning_detected"])
        )
        arm2_capped = (
            int(a2_sig["effective_reasoning_tokens"]) <= cap_limit
            and not a2_hit_length_in_think
        )

        if arm3_leaked or not arm2_capped:
            verdict = VERDICT_NEEDS_FIX
            action = "KEEP_AND_FIX_TOC_CMP_12_STEP3"
            if arm3_leaked:
                decision_reasons.append("arm3_leaked_reasoning_with_enable_thinking_false")
            if not arm2_capped:
                decision_reasons.append(
                    "arm2_ignored_thinking_budget_8:"
                    f"tokens={a2_sig['effective_reasoning_tokens']},limit={cap_limit}"
                )
        elif not arm1_reasoning:
            verdict = VERDICT_INCONCLUSIVE
            action = "HOLD_REPROBE_NO_BASELINE_THINKING"
            decision_reasons.append("arm1_baseline_produced_no_reasoning")
        else:
            verdict = VERDICT_RETIRE_STEP3
            action = "RETIRE_TOC_CMP_12_STEP3_AND_STEP4"
            decision_reasons.append("arm1_emitted_reasoning")
            decision_reasons.append(
                f"arm2_enforced_budget_8:tokens={a2_sig['effective_reasoning_tokens']},limit={cap_limit}"
            )
            decision_reasons.append("arm3_cleanly_suppressed_reasoning_via_enable_thinking_false")

        stop_reason = stop_reason_override or "STOP_ON_ANSWER_3_CLEAN_RESPONSES"

    return {
        "schema_version": SCHEMA_VERSION,
        "probe_id": PROBE_ID,
        "handoff_ref": HANDOFF_REF,
        "verdict": verdict,
        "toc_cmp_12_step3_action": action,
        "stop_reason": stop_reason,
        "decision_reasons": decision_reasons,
        "custody_issues": custody_issues,
        "transport_or_field_issues": transport_or_field_issues,
        "arms_completed": len(normalized),
        "arms": normalized,
        "custody": copy.deepcopy(dict(custody)) if custody is not None else "UNKNOWN",
    }


def _http_get_json(
    url: str,
    *,
    timeout_s: float,
) -> tuple[int | None, Any, bytes | None, str | None]:
    req = urllib_request.Request(url, method="GET")
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            status = getattr(resp, "status", 200)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return status, None, raw, f"json_decode_error:{exc}"
            return status, parsed, raw, None
    except urllib_error.HTTPError as exc:
        raw = exc.read()
        return exc.code, None, raw, f"HTTP_{exc.code}"
    except (urllib_error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        return None, None, None, f"transport_error:{exc}"


def _http_post_json(
    url: str,
    body: Mapping[str, Any],
    *,
    timeout_s: float,
) -> tuple[int | None, Any, bytes | None, str | None]:
    data = canonical_json_bytes(body)
    req = urllib_request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            status = getattr(resp, "status", 200)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return status, None, raw, f"json_decode_error:{exc}"
            return status, parsed, raw, None
    except urllib_error.HTTPError as exc:
        raw = exc.read()
        parsed_err: Any = None
        try:
            parsed_err = json.loads(raw.decode("utf-8"))
        except Exception:
            parsed_err = None
        return exc.code, parsed_err, raw, f"HTTP_{exc.code}"
    except (urllib_error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        return None, None, None, f"transport_error:{exc}"


def _validate_endpoint_url(endpoint: str) -> str:
    parsed = urllib_parse.urlparse(endpoint.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid endpoint URL: {endpoint!r}")
    return endpoint.rstrip("/")


def run_live_probe(
    endpoint: str,
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = DEFAULT_MODEL_ID,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    budget_message: str | None = THINK_BUDGET_MESSAGE,
    deadline_s: float = DEFAULT_DEADLINE_S,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    require_timings: bool = True,
    probe_server_metadata: bool = True,
    custody: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the 3-arm TB-SEM-1 probe sequentially against a live endpoint.

    Stops on futility at the first custody, identity, transport, server, or
    missing-field failure without retries. Stops on answer after 3 clean responses.
    """
    base_url = _validate_endpoint_url(endpoint)
    t_start = time.monotonic()
    local_custody = copy.deepcopy(custody) if custody is not None else collect_local_custody()
    local_custody["runtime"]["endpoint"] = base_url

    expected_custody = local_custody.get("expected", {})

    if local_custody.get("custody_errors"):
        report = evaluate_tb_sem1_responses(
            [],
            custody=local_custody,
            expected_custody=expected_custody,
            require_timings=require_timings,
            stop_reason_override="FUTILITY_LOCAL_CUSTODY_FAILURE",
        )
        report["mode"] = "live_endpoint"
        report["generated_at_utc"] = _utc_iso_now()
        report["total_wall_s"] = _round_float(time.monotonic() - t_start)
        return report

    if probe_server_metadata:
        remaining = deadline_s - (time.monotonic() - t_start)
        if remaining <= 0:
            report = evaluate_tb_sem1_responses(
                [],
                custody=local_custody,
                expected_custody=expected_custody,
                require_timings=require_timings,
                stop_reason_override="FUTILITY_DEADLINE_EXCEEDED",
            )
            report["mode"] = "live_endpoint"
            report["generated_at_utc"] = _utc_iso_now()
            report["total_wall_s"] = _round_float(time.monotonic() - t_start)
            return report

        props_status, props_json, props_raw, props_err = _http_get_json(
            f"{base_url}/props",
            timeout_s=min(request_timeout_s, remaining, 15.0),
        )
        if props_status is None and props_err:
            local_custody["runtime"]["server_props_status"] = props_err
            local_custody["custody_errors"].append(f"preflight_props_{props_err}")
            report = evaluate_tb_sem1_responses(
                [],
                custody=local_custody,
                expected_custody=expected_custody,
                require_timings=require_timings,
                stop_reason_override="FUTILITY_PREFLIGHT_TRANSPORT_ERROR",
            )
            report["mode"] = "live_endpoint"
            report["generated_at_utc"] = _utc_iso_now()
            report["total_wall_s"] = _round_float(time.monotonic() - t_start)
            return report

        local_custody["runtime"]["server_props_status"] = (
            f"HTTP_{props_status}" if props_status is not None else "UNKNOWN"
        )
        if props_status == 200 and isinstance(props_json, Mapping):
            local_custody["runtime"]["server_props_sha256"] = (
                sha256_bytes(props_raw) if props_raw is not None else canonical_json_sha256(props_json)
            )
            chat_tpl = props_json.get("chat_template")
            if isinstance(chat_tpl, str) and chat_tpl:
                local_custody["runtime"]["server_template_sha256"] = sha256_text(chat_tpl)
            build_info = props_json.get("build_info")
            if isinstance(build_info, str) and build_info:
                local_custody["runtime"]["server_build_info"] = build_info

        remaining = deadline_s - (time.monotonic() - t_start)
        models_status, models_json, models_raw, models_err = _http_get_json(
            f"{base_url}/v1/models",
            timeout_s=min(request_timeout_s, max(remaining, 0.1), 15.0),
        )
        if models_status is None and models_err:
            local_custody["runtime"]["server_models_status"] = models_err
            local_custody["custody_errors"].append(f"preflight_models_{models_err}")
            report = evaluate_tb_sem1_responses(
                [],
                custody=local_custody,
                expected_custody=expected_custody,
                require_timings=require_timings,
                stop_reason_override="FUTILITY_PREFLIGHT_TRANSPORT_ERROR",
            )
            report["mode"] = "live_endpoint"
            report["generated_at_utc"] = _utc_iso_now()
            report["total_wall_s"] = _round_float(time.monotonic() - t_start)
            return report

        local_custody["runtime"]["server_models_status"] = (
            f"HTTP_{models_status}" if models_status is not None else "UNKNOWN"
        )
        if models_status == 200 and isinstance(models_json, Mapping):
            local_custody["runtime"]["server_models_sha256"] = (
                sha256_bytes(models_raw) if models_raw is not None else canonical_json_sha256(models_json)
            )
            data_list = models_json.get("data")
            if isinstance(data_list, list):
                local_custody["runtime"]["served_model_ids"] = [
                    str(entry.get("id"))
                    for entry in data_list
                    if isinstance(entry, Mapping) and entry.get("id")
                ]

    observations: list[dict[str, Any]] = []
    stop_override: str | None = None
    chat_url = f"{base_url}/v1/chat/completions"

    for spec in ARM_SPECS:
        remaining = deadline_s - (time.monotonic() - t_start)
        if remaining <= 0:
            stop_override = f"FUTILITY_DEADLINE_EXCEEDED_BEFORE_{spec.arm_id}"
            local_custody["custody_errors"].append(stop_override)
            break

        payload = build_arm_payload(
            spec,
            prompt=prompt,
            model=model,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            budget_message=budget_message,
        )
        arm_t0 = time.monotonic()
        status, resp_json, resp_raw, err = _http_post_json(
            chat_url,
            payload,
            timeout_s=min(request_timeout_s, remaining),
        )
        arm_elapsed = time.monotonic() - arm_t0
        obs = extract_arm_observation(
            spec,
            request_payload=payload,
            raw_response=resp_json,
            raw_response_bytes=resp_raw,
            http_status=status,
            transport_error=err,
            elapsed_s=arm_elapsed,
            require_timings=require_timings,
        )
        observations.append(obs)
        if obs["server_errors"] or obs["missing_fields"]:
            stop_override = f"FUTILITY_ON_ARM_{spec.arm_id}"
            break

    report = evaluate_tb_sem1_responses(
        observations,
        custody=local_custody,
        expected_custody=expected_custody,
        require_timings=require_timings,
        stop_reason_override=stop_override,
    )
    report["mode"] = "live_endpoint"
    report["generated_at_utc"] = _utc_iso_now()
    report["total_wall_s"] = _round_float(time.monotonic() - t_start)
    return report


def build_dry_run_report(
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = DEFAULT_MODEL_ID,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    budget_message: str | None = THINK_BUDGET_MESSAGE,
    custody: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic zero-inference dry-run report showing all 3 arm payloads."""
    local_custody = copy.deepcopy(custody) if custody is not None else collect_local_custody()
    planned_arms: list[dict[str, Any]] = []
    for spec in ARM_SPECS:
        payload = build_arm_payload(
            spec,
            prompt=prompt,
            model=model,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            budget_message=budget_message,
        )
        planned_arms.append(
            {
                "arm_id": spec.arm_id,
                "description": spec.description,
                "enable_thinking": spec.enable_thinking,
                "thinking_budget_tokens": spec.thinking_budget_tokens,
                "thinking_budget_fields_emitted": thinking_budget_fields(
                    spec.thinking_budget_tokens, message=budget_message
                ),
                "request_payload": payload,
                "request_sha256": canonical_json_sha256(payload),
                "prompt_sha256": sha256_text(prompt),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "probe_id": PROBE_ID,
        "handoff_ref": HANDOFF_REF,
        "mode": "dry_run",
        "generated_at_utc": _utc_iso_now(),
        "verdict": "DRY_RUN_NOT_EXECUTED",
        "stop_reason": "DRY_RUN_ZERO_INFERENCE",
        "live_inference_executed": False,
        "prompt_sha256": sha256_text(prompt),
        "sampling": {
            "temperature": float(temperature),
            "seed": int(seed),
            "max_tokens": int(max_tokens),
        },
        "arms": planned_arms,
        "custody": local_custody,
    }


def evaluate_replay_payload(
    replay_data: Mapping[str, Any],
    *,
    custody_override: dict[str, Any] | None = None,
    require_timings: bool = True,
) -> dict[str, Any]:
    """Evaluate a pre-captured replay JSON document containing 3 arm responses."""
    raw_arms = replay_data.get("arms")
    if raw_arms is None:
        raw_arms = replay_data.get("responses")
    if not isinstance(raw_arms, (list, dict)):
        raise ValueError("Replay JSON must contain an 'arms' or 'responses' list/object.")

    merged_custody = custody_override
    if merged_custody is None and isinstance(replay_data.get("custody"), Mapping):
        merged_custody = copy.deepcopy(dict(replay_data["custody"]))
    if merged_custody is None:
        merged_custody = collect_local_custody()

    expected_custody = (
        merged_custody.get("expected") if isinstance(merged_custody, Mapping) else None
    )
    report = evaluate_tb_sem1_responses(
        raw_arms,
        custody=merged_custody,
        expected_custody=expected_custody if isinstance(expected_custody, Mapping) else None,
        require_timings=require_timings,
    )
    report["mode"] = "replay_json"
    report["generated_at_utc"] = _utc_iso_now()
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TB-SEM-1 Native Thinking-Budget Semantics Probe Harness."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit canonical 3-arm request payloads and custody without network calls.",
    )
    mode_group.add_argument(
        "--replay-json",
        type=Path,
        default=None,
        help="Evaluate a captured 3-arm JSON artifact offline.",
    )
    mode_group.add_argument(
        "--live-endpoint",
        type=str,
        default=None,
        help="Base URL of OpenAI-compatible server, e.g. http://127.0.0.1:8070.",
    )

    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--budget-message", type=str, default=THINK_BUDGET_MESSAGE)
    parser.add_argument("--no-budget-message", action="store_true")
    parser.add_argument("--deadline-s", type=float, default=DEFAULT_DEADLINE_S)
    parser.add_argument("--request-timeout-s", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    parser.add_argument("--allow-missing-timings", action="store_true")
    parser.add_argument("--skip-server-metadata", action="store_true")

    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--expected-model-sha256", type=str, default=None)
    parser.add_argument("--binary-path", type=str, default=None)
    parser.add_argument("--expected-binary-sha256", type=str, default=None)
    parser.add_argument("--template-path", type=str, default=None)
    parser.add_argument("--expected-template-sha256", type=str, default=None)
    parser.add_argument("--expected-model", type=str, default=None)
    parser.add_argument("--expected-commit", type=str, default=None)
    parser.add_argument("--expected-build", type=str, default=None)

    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument(
        "--fail-on-inconclusive",
        action="store_true",
        help="Return exit code 2 if verdict is INCONCLUSIVE_CUSTODY_OR_TRANSPORT.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    budget_msg = None if args.no_budget_message else args.budget_message
    require_timings = not args.allow_missing_timings

    has_explicit_custody_args = any(
        val is not None
        for val in (
            args.model_path,
            args.expected_model_sha256,
            args.binary_path,
            args.expected_binary_sha256,
            args.template_path,
            args.expected_template_sha256,
            args.expected_model,
            args.expected_commit,
            args.expected_build,
        )
    )
    local_custody = collect_local_custody(
        model_id=args.model,
        expected_commit=args.expected_commit,
        expected_build=args.expected_build,
        expected_model=args.expected_model,
        model_path=args.model_path,
        expected_model_sha256=args.expected_model_sha256,
        binary_path=args.binary_path,
        expected_binary_sha256=args.expected_binary_sha256,
        template_path=args.template_path,
        expected_template_sha256=args.expected_template_sha256,
    )

    if args.dry_run:
        report = build_dry_run_report(
            prompt=args.prompt,
            model=args.model,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            budget_message=budget_msg,
            custody=local_custody,
        )
    elif args.replay_json is not None:
        raw_text = args.replay_json.read_text(encoding="utf-8")
        replay_data = json.loads(raw_text)
        if not isinstance(replay_data, Mapping):
            raise ValueError("Replay JSON root must be an object.")
        report = evaluate_replay_payload(
            replay_data,
            custody_override=local_custody if has_explicit_custody_args else None,
            require_timings=require_timings,
        )
    else:
        report = run_live_probe(
            args.live_endpoint,
            prompt=args.prompt,
            model=args.model,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            budget_message=budget_msg,
            deadline_s=args.deadline_s,
            request_timeout_s=args.request_timeout_s,
            require_timings=require_timings,
            probe_server_metadata=not args.skip_server_metadata,
            custody=local_custody,
        )

    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)

    if args.fail_on_inconclusive and report.get("verdict") == VERDICT_INCONCLUSIVE:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
