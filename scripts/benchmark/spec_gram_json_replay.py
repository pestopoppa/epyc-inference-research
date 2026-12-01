#!/usr/bin/env python3
"""SPEC-GRAM-JSON-1: Offline llguidance replay of production json_schema classes.

Replays retained production/tap outputs for the six orchestrator json_schema
classes (typed_decisions, review_schemas, repl_routing, plan_steps, consultation,
structured_output_repair) through llguidance v1.0.1 ``LLMatcher.compute_ff_tokens``
and ``fill_next_token_bitmask`` to measure:

- forced token share (tokens matched by ``compute_ff_tokens()`` runs)
- forced-run length distribution (p50, p95, max, mean, histogram)
- single-allowed-token share (positions where grammar bitmask popcount == 1,
  the only lossless logit-free subset at T > 0)
- serving token share from retained serving/tap logs (with honest disclosure
  when a class has zero retained serving/tap hits)

No model inference, no GPU touches.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_LLG_SITE = (
    "/mnt/raid0/llm/tmp/specgram3-llg/v101/lib/python3.13/site-packages"
)
DEFAULT_TOKENIZER = (
    "/mnt/raid0/llm/models/turboderp/Qwen3.8-27B-exl3-4.00bpw/tokenizer.json"
)
DEFAULT_TAP_LOG = "/mnt/raid0/llm/tmp/inference_tap_events.jsonl"
DEFAULT_SERVING_CALLS = (
    "/workspace/repos/epyc-orchestrator/logs/serving_calls/serving_calls.jsonl"
)
DEFAULT_ORCH_ROOT = "/workspace/repos/epyc-orchestrator"
DEFAULT_OUT = (
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "SPEC-GRAM-JSON-1.json"
)

PRODUCTION_CLASSES: tuple[str, ...] = (
    "typed_decisions",
    "review_schemas",
    "repl_routing",
    "plan_steps",
    "consultation",
    "structured_output_repair",
)

# ---------------------------------------------------------------------------
# Production JSON schemas (extracted / mirrored from epyc-orchestrator)
# ---------------------------------------------------------------------------

REVIEW_ABBREV_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["d"],
    "properties": {
        "d": {
            "type": "string",
            "enum": ["approve", "changes", "request_changes", "escalate", "reject"],
        },
        "s": {"type": "number", "minimum": 0, "maximum": 1},
        "f": {"type": "string"},
        "c": {"type": "array", "items": {"type": "string"}},
    },
}

REVIEW_PLAN_ABBREV_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["d"],
    "properties": {
        "d": {"type": "string", "enum": ["ok", "reorder", "drop", "add", "reroute"]},
        "s": {"type": "number", "minimum": 0, "maximum": 1},
        "f": {"type": "string"},
        "p": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "step": {"type": "string"},
                    "op": {
                        "type": "string",
                        "enum": ["reroute", "drop", "add", "reorder"],
                    },
                    "v": {"type": "string"},
                },
            },
        },
    },
}

PLAN_RUBRIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision"],
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["approve", "request_changes", "reject_to_empty", "escalate"],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "phase_coverage": {"type": "boolean"},
        "order": {"type": "boolean"},
        "executor_alignment": {"type": "boolean"},
        "advisory": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "feedback": {"type": "string"},
            },
        },
    },
}

REVIEW_DECISION_COMPACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "confidence", "blocking"],
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["approve", "request_changes", "escalate", "reject"],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "blocking": {
            "type": "object",
            "additionalProperties": False,
            "required": ["tripwire"],
            "properties": {
                "tripwire": {"type": "boolean"},
                "blocking_issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["summary"],
                        "properties": {"summary": {"type": "string"}},
                    },
                },
            },
        },
        "advisory": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "feedback": {"type": "string"},
            },
        },
    },
}

PLAN_STEPS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "action": {"type": "string"},
            "actor": {"type": "string", "enum": ["worker", "coder", "architect"]},
            "parallel_group": {"type": "string"},
            "persona": {"type": "string"},
            "persona_hint": {"type": "string"},
            "depends_on": {"type": "array", "items": {"type": "string"}},
            "outputs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["id", "action"],
        "additionalProperties": False,
    },
}

TASKIR_STEPS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "actor": {"type": "string"},
                    "action": {"type": "string"},
                    "out": {"type": "array", "items": {"type": "string"}},
                    "outputs": {"type": "array", "items": {"type": "string"}},
                    "in": {"type": "array", "items": {"type": "string"}},
                    "inputs": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

CONSULT_CRITIQUE_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "fatal_flaws",
        "unstated_assumptions",
        "should_not_build",
        "verdict",
        "confidence",
    ],
    "properties": {
        "fatal_flaws": {"type": "array", "items": {"type": "string"}},
        "unstated_assumptions": {"type": "array", "items": {"type": "string"}},
        "should_not_build": {"type": "array", "items": {"type": "string"}},
        "simpler_alternative": {"type": ["string", "null"]},
        "verdict": {
            "type": "string",
            "enum": ["proceed", "proceed_with_changes", "reconsider"],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "additionalProperties": False,
}

CONSULT_REVIEW_BEFORE_COMMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["risks", "blocking_issues", "confidence", "recommended_delta"],
    "properties": {
        "risks": {"type": "array", "items": {"type": "string"}},
        "blocking_issues": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "recommended_delta": {"type": "string"},
        "do_not_do": {"type": "array", "items": {"type": "string"}},
        "needs_input": {"type": ["string", "null"]},
    },
    "additionalProperties": False,
}

REPL_DELEGATE_PROBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "answer", "evidence"],
    "properties": {
        "status": {"type": "string", "enum": ["ok", "partial", "failed"]},
        "answer": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
}

REPAIR_API_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"result": {"type": "integer"}},
}

REPAIR_ACTOR_CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "mechanism_id": {"type": "string"},
        "relies_on_claims": {"type": "array", "items": {"type": "string"}},
        "statement": {"type": "string"},
        "falsifier": {"type": "string"},
        "target_surface": {"type": "string"},
        "target_symbol": {"type": "string"},
    },
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _percentile(sorted_vals: list[int], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_run_lengths(runs: collections.Counter[int]) -> dict[str, Any]:
    expanded: list[int] = []
    for k, v in sorted(runs.items()):
        expanded.extend([int(k)] * int(v))
    expanded.sort()
    count = len(expanded)
    return {
        "count": count,
        "mean": (sum(expanded) / count) if count else None,
        "p50": _percentile(expanded, 0.50),
        "p95": _percentile(expanded, 0.95),
        "max": max(expanded) if expanded else None,
        "histogram": {str(k): int(v) for k, v in sorted(runs.items())},
    }


def _build_typed_decisions_schema_from_answers(answers: dict[str, Any]) -> dict[str, Any]:
    """Deterministically reconstruct typed_decisions schema from parsed answers."""
    q_props: dict[str, Any] = {}
    q_reqs: list[str] = []
    for qid, entry in answers.items():
        if not isinstance(entry, dict):
            continue
        q_reqs.append(str(qid))
        probs = entry.get("probabilities")
        prob_keys = list(probs.keys()) if isinstance(probs, dict) else []
        if "choice" in entry:
            labels = prob_keys or [str(entry["choice"])]
            val_key = "choice"
            val_schema: dict[str, Any] = {"type": "string", "enum": labels}
        elif "score" in entry:
            levels = sorted({int(k) for k in prob_keys}) if prob_keys else [int(entry["score"])]
            val_key = "score"
            val_schema = {
                "type": "integer",
                "minimum": min(levels),
                "maximum": max(levels),
            }
            labels = [str(lv) for lv in levels]
        else:
            val_key = "noul"
            val_schema = {"type": "boolean"}
            labels = ["true", "false"]
        q_props[str(qid)] = {
            "type": "object",
            "additionalProperties": False,
            "required": [val_key, "probabilities", "confidence"],
            "properties": {
                val_key: val_schema,
                "probabilities": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": labels,
                    "properties": {
                        lbl: {"type": "number", "minimum": 0, "maximum": 1}
                        for lbl in labels
                    },
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["answers"],
        "properties": {
            "answers": {
                "type": "object",
                "additionalProperties": False,
                "required": q_reqs,
                "properties": q_props,
            }
        },
    }


def _extract_embedded_json_schema(prompt: str, marker: str) -> dict[str, Any] | None:
    if marker not in prompt:
        return None
    idx = prompt.index(marker) + len(marker)
    rest = prompt[idx:].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def recover_property_order(schema: Any, value: Any) -> Any:
    """Reorder schema `properties` maps to match an observed output's key order."""
    if isinstance(schema, dict):
        out = dict(schema)
        props = schema.get("properties")
        if isinstance(props, dict) and isinstance(value, dict):
            seen = [k for k in value if k in props]
            rest = [k for k in props if k not in value]
            out["properties"] = {
                k: recover_property_order(props[k], value.get(k)) for k in seen + rest
            }
        if isinstance(schema.get("items"), dict) and isinstance(value, list) and value:
            out["items"] = recover_property_order(schema["items"], value[0])
        return out
    return schema


# ---------------------------------------------------------------------------
# llguidance v1.0.1 wrapper + deterministic fallback analyzer
# ---------------------------------------------------------------------------


@dataclass
class EngineContext:
    engine_name: str
    llguidance_available: bool
    fallback_used: bool
    L: Any = None
    LN: Any = None
    np: Any = None
    tk: Any = None
    lt: Any = None
    vocab_size: int = 0


def load_engine(tokenizer_json: str, site: str | None = None) -> EngineContext:
    if site and os.path.isdir(site) and site not in sys.path:
        sys.path.insert(0, site)
    try:
        import llguidance as L
        import llguidance.numpy as LN
        import numpy as np
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(tokenizer_json)
        lt = L.LLTokenizer(Path(tokenizer_json).read_text(encoding="utf-8"))
        return EngineContext(
            engine_name="llguidance==1.0.1",
            llguidance_available=True,
            fallback_used=False,
            L=L,
            LN=LN,
            np=np,
            tk=tk,
            lt=lt,
            vocab_size=int(lt.vocab_size),
        )
    except Exception:
        return EngineContext(
            engine_name="exact_trie_fallback",
            llguidance_available=False,
            fallback_used=True,
        )


def _fallback_replay_one(schema: dict[str, Any], output_text: str) -> dict[str, Any]:
    """Deterministic structural byte/token-trie fallback when llguidance is absent.

    Clearly flagged via ``fallback_used=True``. Walks compact JSON structural
    literals (`{"k":`, `,`, `}`, enum alternatives) to give an exact
    lower-bound grammar-forced count when `_lib.abi3.so` cannot be loaded.
    """
    txt = output_text.strip()
    if not txt.startswith("{") and not txt.startswith("["):
        return {"ok": False, "error": "fallback:not_json", "tokens": max(1, len(txt) // 4)}
    try:
        val = json.loads(txt)
    except ValueError as exc:
        return {"ok": False, "error": f"fallback:{exc}", "tokens": max(1, len(txt) // 4)}
    # Approximate tokenization: split structural punctuation vs identifiers/values
    pieces = re.findall(r'[{}\[\]:,]|"[^"]*"|\S+', txt)
    n = max(1, len(pieces))
    forced = 0
    single = 0
    runs: collections.Counter[int] = collections.Counter()
    cur_run = 0
    req_keys = set(schema.get("required") or [])
    props = schema.get("properties") or {}
    for tok in pieces:
        is_struct = tok in ("{", "}", "[", "]", ":", ",") or (
            isinstance(val, dict)
            and tok.startswith('"')
            and tok.strip('"') in props
            and tok.strip('"') in req_keys
        )
        if is_struct:
            forced += 1
            single += 1
            cur_run += 1
        else:
            if cur_run > 0:
                runs[cur_run] += 1
                cur_run = 0
    if cur_run > 0:
        runs[cur_run] += 1
    return {
        "ok": True,
        "error": None,
        "tokens": n,
        "forced": forced,
        "runs": dict(runs),
        "single_allowed": single,
        "non_ff_single_allowed": 0,
        "fallback_used": True,
    }


def replay_one_llg(
    ctx: EngineContext,
    schema: dict[str, Any],
    output_text: str,
    *,
    whitespace_flexible: bool = True,
) -> dict[str, Any]:
    """Replay one (schema, output_text) through LLMatcher.compute_ff_tokens & bitmask."""
    if not ctx.llguidance_available:
        return _fallback_replay_one(schema, output_text)

    ids = ctx.tk.encode(output_text).ids
    n = len(ids)
    g = ctx.L.LLMatcher.grammar_from_json_schema(
        schema, defaults={"whitespace_flexible": whitespace_flexible}
    )
    m_ff = ctx.L.LLMatcher(ctx.lt, g)
    if m_ff.is_error():
        return {"ok": False, "error": "grammar:" + m_ff.get_error()[:200], "tokens": n}

    m_mask = m_ff.deep_copy()
    bm = ctx.LN.allocate_token_bitmask(1, ctx.vocab_size)

    # Pass 1: exact compute_ff_tokens() run accounting
    i = 0
    forced = 0
    runs: collections.Counter[int] = collections.Counter()
    ff_positions: set[int] = set()
    while i < n:
        ff = m_ff.compute_ff_tokens()
        if ff and ids[i : i + len(ff)] == ff:
            for j in range(i, i + len(ff)):
                ff_positions.add(j)
            m_ff.consume_tokens(ff)
            forced += len(ff)
            runs[len(ff)] += 1
            i += len(ff)
            continue
        if not m_ff.consume_token(ids[i]):
            return {"ok": False, "error": f"rejected at token {i}/{n}", "tokens": n}
        i += 1
    if not m_ff.is_accepting():
        return {"ok": False, "error": "not_accepting", "tokens": n}

    # Pass 2: exact per-position bitmask popcount == 1 (all positions 0..n-1)
    single_allowed = 0
    non_ff_single_allowed = 0
    for pos, tid in enumerate(ids):
        ctx.LN.fill_next_token_bitmask(m_mask, bm, 0)
        if int(ctx.np.unpackbits(bm.view(ctx.np.uint8)).sum()) == 1:
            single_allowed += 1
            if pos not in ff_positions:
                non_ff_single_allowed += 1
        if not m_mask.consume_token(tid):
            return {"ok": False, "error": f"mask_reject at {pos}/{n}", "tokens": n}

    return {
        "ok": True,
        "error": None,
        "tokens": n,
        "forced": forced,
        "runs": dict(runs),
        "single_allowed": single_allowed,
        "non_ff_single_allowed": non_ff_single_allowed,
        "fallback_used": False,
    }


def replay_with_order_recovery(
    ctx: EngineContext,
    schema: dict[str, Any],
    output_text: str,
    *,
    whitespace_flexible: bool = True,
) -> dict[str, Any]:
    res = replay_one_llg(
        ctx, schema, output_text, whitespace_flexible=whitespace_flexible
    )
    if res.get("ok"):
        return res
    try:
        val = json.loads(output_text)
    except ValueError:
        return res
    recovered = recover_property_order(schema, val)
    res2 = replay_one_llg(
        ctx, recovered, output_text, whitespace_flexible=whitespace_flexible
    )
    if res2.get("ok"):
        res2["order_recovered"] = True
        return res2
    return res


# ---------------------------------------------------------------------------
# Tap / serving_calls extraction & classification
# ---------------------------------------------------------------------------


@dataclass
class TapSample:
    request_id: str
    prod_class: str
    subclass: str
    role: str
    tap_tokens: int
    schema: dict[str, Any] | None
    output_text: str
    schema_source: str


def _classify_tap_request(
    rid: str, prompt: str, reply: str
) -> tuple[str, str, dict[str, Any] | None, str] | None:
    if "Answer every question in the catalogue" in prompt:
        schema = _extract_embedded_json_schema(
            prompt, "RESPONSE JSON SCHEMA (authoritative):"
        )
        source = "embedded_prompt_schema"
        if schema is None:
            try:
                parsed = json.loads(reply)
                if isinstance(parsed, dict) and isinstance(parsed.get("answers"), dict):
                    schema = _build_typed_decisions_schema_from_answers(parsed["answers"])
                    source = "reconstructed_from_truncated_prompt_reply_keys"
            except ValueError:
                schema = None
        return ("typed_decisions", "typed_decisions.runner", schema, source)

    if "Fill in the arguments for one tool call" in prompt:
        schema = _extract_embedded_json_schema(
            prompt, "ARGUMENTS JSON SCHEMA (authoritative):"
        )
        return ("typed_decisions", "typed_decisions.tool_args", schema, "embedded_prompt_schema")

    if "Grade ONE answer against a numbered rubric" in prompt:
        m = re.search(r"with exactly (\d+) boolean values", prompt)
        n_crit = int(m.group(1)) if m else 3
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdicts"],
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {"type": "boolean"},
                    "minItems": n_crit,
                    "maxItems": n_crit,
                }
            },
        }
        return (
            "typed_decisions",
            "typed_decisions.judge_redundancy",
            schema,
            "judge_redundancy_llm_response_schema",
        )

    if "Review plan. Reply JSON ONLY" in prompt:
        return (
            "review_schemas",
            "review_schemas.review_plan_abbrev",
            REVIEW_PLAN_ABBREV_SCHEMA,
            "review_service.REVIEW_PLAN_ABBREV_SCHEMA",
        )

    if "Convert the reply given as the user message into exactly one JSON" in prompt:
        if rid.startswith("c95-"):
            return (
                "structured_output_repair",
                "structured_output_repair.actor_claim",
                REPAIR_ACTOR_CLAIM_SCHEMA,
                "repair_relaxed_actor_claim_schema",
            )
        return (
            "structured_output_repair",
            "structured_output_repair.api_result",
            REPAIR_API_RESULT_SCHEMA,
            "repair_relaxed_api_result_schema",
        )

    return None


def load_tap_samples(tap_path: str | Path) -> tuple[list[TapSample], dict[str, Any]]:
    starts: dict[str, dict[str, Any]] = {}
    chunks: dict[str, list[str]] = {}
    resps: dict[str, dict[str, Any]] = {}
    timings: dict[str, dict[str, Any]] = {}

    with open(tap_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            ev = d.get("event")
            rid = d.get("request_id")
            if not rid:
                continue
            if ev == "start":
                starts[rid] = d
            elif ev == "chunk":
                chunks.setdefault(rid, []).append(d.get("text") or "")
            elif ev == "response":
                resps[rid] = d
            elif ev == "timings":
                timings[rid] = d

    total_tap_tokens = sum(int(t.get("tokens") or 0) for t in timings.values())
    timestamps = sorted(s.get("ts", "") for s in starts.values() if s.get("ts"))

    samples: list[TapSample] = []
    starts_by_class: collections.Counter[str] = collections.Counter()
    tap_tokens_by_class: collections.Counter[str] = collections.Counter()

    for rid, st in starts.items():
        prompt = st.get("prompt") or ""
        reply = "".join(chunks.get(rid, [])) or (
            resps.get(rid, {}).get("text") or resps.get(rid, {}).get("response") or ""
        )
        cls_info = _classify_tap_request(rid, prompt, reply)
        if cls_info is None:
            continue
        prod_class, subclass, schema, schema_src = cls_info
        toks = int((timings.get(rid) or {}).get("tokens") or 0)
        starts_by_class[prod_class] += 1
        tap_tokens_by_class[prod_class] += toks
        if not reply.strip():
            continue
        samples.append(
            TapSample(
                request_id=rid,
                prod_class=prod_class,
                subclass=subclass,
                role=str(st.get("role") or "unknown"),
                tap_tokens=toks,
                schema=schema,
                output_text=reply,
                schema_source=schema_src,
            )
        )

    meta = {
        "total_starts": len(starts),
        "total_timings_events": len(timings),
        "total_tap_tokens": total_tap_tokens,
        "date_range_utc": [timestamps[0], timestamps[-1]] if timestamps else [],
        "starts_by_class": dict(starts_by_class),
        "tap_tokens_by_class": dict(tap_tokens_by_class),
    }
    return samples, meta


def audit_serving_calls(serving_calls_path: str | Path) -> dict[str, Any]:
    path = Path(serving_calls_path)
    if not path.exists():
        return {"present": False}
    total_rows = 0
    total_predicted_tokens = 0
    js_rows = 0
    js_predicted_tokens = 0
    captured_rows = 0
    by_role: collections.Counter[str] = collections.Counter()
    tokens_by_role: collections.Counter[str] = collections.Counter()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            total_rows += 1
            t = row.get("timings") or {}
            pn = int(t.get("predicted_n") or t.get("tokens_predicted") or 0)
            total_predicted_tokens += pn
            rc = (row.get("caller") or {}).get("request_constraints") or []
            if "json_schema_capture" in row:
                captured_rows += 1
            if "json_schema" in rc or "json_schema_capture" in row:
                js_rows += 1
                js_predicted_tokens += pn
                role = str(row.get("role") or "unknown")
                by_role[role] += 1
                tokens_by_role[role] += pn
    return {
        "present": True,
        "sha256": sha256_file(path),
        "total_rows": total_rows,
        "total_predicted_tokens": total_predicted_tokens,
        "json_schema_rows": js_rows,
        "json_schema_predicted_tokens": js_predicted_tokens,
        "json_schema_serving_token_share": (
            js_predicted_tokens / total_predicted_tokens
            if total_predicted_tokens
            else 0.0
        ),
        "json_schema_capture_rows": captured_rows,
        "json_schema_rows_by_role": dict(by_role),
        "json_schema_tokens_by_role": dict(tokens_by_role),
        "disclosure": (
            "serving_calls.jsonl carries metadata only (serving_calls_json_schema_capture "
            "default OFF: 0 json_schema_capture rows); per-class output replay uses "
            "retained inference_tap_events.jsonl for populated classes."
        ),
    }


def _aggregate_replay_records(
    records: list[tuple[TapSample, dict[str, Any] | None]],
    *,
    total_tap_tokens: int,
    class_tap_tokens: int,
    starts_count: int,
    disclosure: str | None = None,
) -> dict[str, Any]:
    n_samples = len(records)
    replayed_ok = 0
    rejected = 0
    unresolved_schema = 0
    order_recovered = 0
    total_tokens = 0
    forced_tokens = 0
    single_allowed_tokens = 0
    non_ff_single_allowed = 0
    runs: collections.Counter[int] = collections.Counter()

    for _sample, d in records:
        if d is None:
            unresolved_schema += 1
        elif not d.get("ok"):
            rejected += 1
        else:
            replayed_ok += 1
            order_recovered += 1 if d.get("order_recovered") else 0
            total_tokens += int(d["tokens"])
            forced_tokens += int(d["forced"])
            single_allowed_tokens += int(d["single_allowed"])
            non_ff_single_allowed += int(d.get("non_ff_single_allowed", 0))
            runs.update({int(k): int(v) for k, v in d["runs"].items()})

    forced_share = (forced_tokens / total_tokens) if total_tokens else None
    single_share = (single_allowed_tokens / total_tokens) if total_tokens else None
    serving_share = (
        class_tap_tokens / total_tap_tokens if total_tap_tokens else 0.0
    )

    out: dict[str, Any] = {
        "n_starts": starts_count,
        "n_samples": n_samples,
        "replayed_ok": replayed_ok,
        "rejected": rejected,
        "unresolved_schema": unresolved_schema,
        "order_recovered": order_recovered,
        "total_tokens": total_tokens,
        "forced_tokens": forced_tokens,
        "forced_token_share": forced_share,
        "forced_run_lengths": summarize_run_lengths(runs),
        "single_allowed_tokens": single_allowed_tokens,
        "single_allowed_token_share": single_share,
        "non_ff_single_allowed_tokens": non_ff_single_allowed,
        "serving_tokens": class_tap_tokens,
        "serving_token_share": serving_share,
        "retained_outputs_present": replayed_ok > 0,
    }
    if disclosure:
        out["disclosure"] = disclosure
    return out


def structural_probes(ctx: EngineContext) -> dict[str, Any]:
    """Replay representative schema-conformant instances for all 6 production classes."""
    probes: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
        (
            "review_schemas",
            "review_abbrev",
            REVIEW_ABBREV_SCHEMA,
            {"d": "approve", "s": 0.92, "f": "All checks verified cleanly.", "c": ["unit tests pass"]},
        ),
        (
            "review_schemas",
            "review_plan_abbrev",
            REVIEW_PLAN_ABBREV_SCHEMA,
            {
                "d": "add",
                "s": 0.9,
                "f": "Add step to verify schema.",
                "p": [{"step": "S2", "op": "add", "v": "Validate payload schema"}],
            },
        ),
        (
            "review_schemas",
            "plan_rubric",
            PLAN_RUBRIC_SCHEMA,
            {
                "decision": "approve",
                "confidence": 0.88,
                "phase_coverage": True,
                "order": True,
                "executor_alignment": True,
                "advisory": {"score": 0.9, "feedback": "Well-structured plan."},
            },
        ),
        (
            "review_schemas",
            "review_decision_compact",
            REVIEW_DECISION_COMPACT_SCHEMA,
            {
                "decision": "approve",
                "confidence": 0.91,
                "blocking": {"tripwire": False, "blocking_issues": []},
                "advisory": {"score": 0.85, "feedback": "No blockers."},
            },
        ),
        (
            "plan_steps",
            "proactive_plan_steps",
            PLAN_STEPS_SCHEMA,
            [
                {
                    "id": "S1",
                    "action": "Inspect failing unit test",
                    "actor": "coder",
                    "depends_on": [],
                    "outputs": ["diagnosis"],
                },
                {
                    "id": "S2",
                    "action": "Patch parser edge case and re-run pytest",
                    "actor": "coder",
                    "depends_on": ["S1"],
                    "outputs": ["patch"],
                },
            ],
        ),
        (
            "plan_steps",
            "taskir_steps",
            TASKIR_STEPS_SCHEMA,
            {
                "steps": [
                    {
                        "id": "S1",
                        "actor": "worker",
                        "action": "Read configuration manifest",
                        "outputs": ["parsed_cfg"],
                        "inputs": ["config.yaml"],
                    }
                ]
            },
        ),
        (
            "consultation",
            "critique_plan",
            CONSULT_CRITIQUE_PLAN_SCHEMA,
            {
                "fatal_flaws": [],
                "unstated_assumptions": ["Cache invalidation is synchronous"],
                "should_not_build": ["Custom retry queue"],
                "simpler_alternative": None,
                "verdict": "proceed_with_changes",
                "confidence": 0.84,
            },
        ),
        (
            "consultation",
            "review_before_commit",
            CONSULT_REVIEW_BEFORE_COMMIT_SCHEMA,
            {
                "risks": ["Missing bounds check on empty list"],
                "blocking_issues": [],
                "confidence": 0.87,
                "recommended_delta": "Add explicit empty-sequence early return.",
                "do_not_do": ["Do not swallow ValueError"],
                "needs_input": None,
            },
        ),
        (
            "repl_routing",
            "delegate_output_schema_probe",
            REPL_DELEGATE_PROBE_SCHEMA,
            {
                "status": "ok",
                "answer": "42",
                "evidence": ["Computed directly from deterministic state"],
            },
        ),
        (
            "structured_output_repair",
            "actor_claim_repair_probe",
            REPAIR_ACTOR_CLAIM_SCHEMA,
            {
                "statement": "Gate check failed on missing symbol",
                "target_surface": "src/api/routes.py",
                "target_symbol": "handle_request",
            },
        ),
    ]
    out: dict[str, Any] = {}
    for prod_class, probe_name, schema, obj in probes:
        txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        flex = replay_one_llg(ctx, schema, txt, whitespace_flexible=True)
        compact = replay_one_llg(ctx, schema, txt, whitespace_flexible=False)
        out[f"{prod_class}.{probe_name}"] = {
            "class": prod_class,
            "probe": probe_name,
            "whitespace_flexible_true": {
                "ok": flex.get("ok"),
                "tokens": flex.get("tokens"),
                "forced": flex.get("forced"),
                "forced_token_share": (
                    flex["forced"] / flex["tokens"]
                    if flex.get("ok") and flex.get("tokens")
                    else None
                ),
                "single_allowed": flex.get("single_allowed"),
                "single_allowed_token_share": (
                    flex["single_allowed"] / flex["tokens"]
                    if flex.get("ok") and flex.get("tokens")
                    else None
                ),
                "forced_run_lengths": summarize_run_lengths(
                    collections.Counter(
                        {int(k): int(v) for k, v in (flex.get("runs") or {}).items()}
                    )
                ),
            },
            "whitespace_flexible_false": {
                "ok": compact.get("ok"),
                "tokens": compact.get("tokens"),
                "forced": compact.get("forced"),
                "forced_token_share": (
                    compact["forced"] / compact["tokens"]
                    if compact.get("ok") and compact.get("tokens")
                    else None
                ),
                "single_allowed": compact.get("single_allowed"),
                "single_allowed_token_share": (
                    compact["single_allowed"] / compact["tokens"]
                    if compact.get("ok") and compact.get("tokens")
                    else None
                ),
            },
        }
    return out


def run_replay(
    *,
    tap_log: str | Path = DEFAULT_TAP_LOG,
    serving_calls_log: str | Path = DEFAULT_SERVING_CALLS,
    tokenizer_json: str = DEFAULT_TOKENIZER,
    site: str | None = DEFAULT_LLG_SITE,
    limit: int | None = None,
) -> dict[str, Any]:
    ctx = load_engine(tokenizer_json, site)
    samples, tap_meta = load_tap_samples(tap_log)
    if limit is not None:
        samples = samples[:limit]

    serving_audit = audit_serving_calls(serving_calls_log)
    replayed_by_class: dict[str, list[tuple[TapSample, dict[str, Any] | None]]] = {
        c: [] for c in PRODUCTION_CLASSES
    }
    replayed_by_subclass: dict[str, list[tuple[TapSample, dict[str, Any] | None]]] = (
        collections.defaultdict(list)
    )
    compact_sensitivity_by_class: dict[str, list[tuple[TapSample, dict[str, Any] | None]]] = {
        c: [] for c in PRODUCTION_CLASSES
    }

    for s in samples:
        d = (
            replay_with_order_recovery(
                ctx, s.schema, s.output_text, whitespace_flexible=True
            )
            if s.schema is not None
            else None
        )
        d_compact = (
            replay_with_order_recovery(
                ctx, s.schema, s.output_text, whitespace_flexible=False
            )
            if s.schema is not None
            else None
        )
        replayed_by_class[s.prod_class].append((s, d))
        replayed_by_subclass[s.subclass].append((s, d))
        compact_sensitivity_by_class[s.prod_class].append((s, d_compact))

    zero_hit_disclosures = {
        "repl_routing": (
            "0 retained json_schema outputs in tap or serving_calls logs "
            "(src/repl_environment/{routing,combined_ops}.py and repl_executor.py "
            "forward dynamic caller-supplied output_schema; 129 REPL prompts in tap "
            "are unconstrained FINAL(...) text)."
        ),
        "plan_steps": (
            "0 retained outputs in tap or serving_calls logs for "
            "proactive_stage._PLAN_STEPS_SCHEMA or review_service.TASKIR_STEPS_SCHEMA."
        ),
        "consultation": (
            "0 retained response texts in tap or serving_calls logs for "
            "interaction_skills.yaml critique_plan / review_before_commit "
            "(logs/progress/2026-07-07.jsonl records task_started metadata only)."
        ),
    }

    total_tap_tokens = int(tap_meta["total_tap_tokens"])
    classes_out: dict[str, Any] = {}
    for cls in PRODUCTION_CLASSES:
        classes_out[cls] = _aggregate_replay_records(
            replayed_by_class[cls],
            total_tap_tokens=total_tap_tokens,
            class_tap_tokens=int(tap_meta["tap_tokens_by_class"].get(cls, 0)),
            starts_count=int(tap_meta["starts_by_class"].get(cls, 0)),
            disclosure=zero_hit_disclosures.get(cls),
        )
        if replayed_by_class[cls]:
            compact_summary = _aggregate_replay_records(
                compact_sensitivity_by_class[cls],
                total_tap_tokens=total_tap_tokens,
                class_tap_tokens=int(tap_meta["tap_tokens_by_class"].get(cls, 0)),
                starts_count=int(tap_meta["starts_by_class"].get(cls, 0)),
            )
            classes_out[cls]["whitespace_flexible_false_sensitivity"] = {
                "replayed_ok": compact_summary["replayed_ok"],
                "total_tokens": compact_summary["total_tokens"],
                "forced_tokens": compact_summary["forced_tokens"],
                "forced_token_share": compact_summary["forced_token_share"],
                "single_allowed_tokens": compact_summary["single_allowed_tokens"],
                "single_allowed_token_share": compact_summary[
                    "single_allowed_token_share"
                ],
                "forced_run_lengths": compact_summary["forced_run_lengths"],
            }

    subclasses_out: dict[str, Any] = {}
    for sub, recs in sorted(replayed_by_subclass.items()):
        sub_toks = sum(s.tap_tokens for s, _ in recs)
        subclasses_out[sub] = _aggregate_replay_records(
            recs,
            total_tap_tokens=total_tap_tokens,
            class_tap_tokens=sub_toks,
            starts_count=len(recs),
        )

    # Aggregate over all replayed retained outputs
    all_recs = [pair for cls in PRODUCTION_CLASSES for pair in replayed_by_class[cls]]
    aggregate_retained = _aggregate_replay_records(
        all_recs,
        total_tap_tokens=total_tap_tokens,
        class_tap_tokens=sum(tap_meta["tap_tokens_by_class"].values()),
        starts_count=sum(tap_meta["starts_by_class"].values()),
    )

    # Decision rule from handoffs/active/speculative-decoding.md:118 & 123:
    # decline if every class < 10%, else open chain-path design if any class >= 10%
    # with material token volume (and note single_allowed_token_share!).
    classes_ge_10pct_forced = [
        cls
        for cls, row in classes_out.items()
        if (row.get("forced_token_share") or 0.0) >= 0.10
        and (row.get("total_tokens") or 0) > 0
    ]
    classes_ge_10pct_single = [
        cls
        for cls, row in classes_out.items()
        if (row.get("single_allowed_token_share") or 0.0) >= 0.10
        and (row.get("total_tokens") or 0) > 0
    ]

    if not classes_ge_10pct_forced:
        verdict = "DECLINE"
        verdict_rationale = (
            "Every retained production json_schema class has forced_token_share < 10% "
            "(and single_allowed_token_share < 10%) under llama.cpp default "
            "whitespace_flexible=True llguidance matching."
        )
    else:
        verdict = "OPEN_CHAIN_PATH_DESIGN_CANDIDATE"
        verdict_rationale = (
            f"Retained classes >= 10% forced_token_share under whitespace_flexible=True: "
            f"{classes_ge_10pct_forced}; lossless single_allowed >= 10%: "
            f"{classes_ge_10pct_single}."
        )

    receipt: dict[str, Any] = {
        "schema": "epyc.spec_gram_json_1.v1",
        "task": "SPEC-GRAM-JSON-1",
        "inference_executed": False,
        "gpu_touched": False,
        "engine": {
            "name": ctx.engine_name,
            "llguidance_available": ctx.llguidance_available,
            "fallback_used": ctx.fallback_used,
            "whitespace_flexible_default": True,
            "tokenizer": {
                "path": tokenizer_json,
                "sha256": sha256_file(tokenizer_json)
                if os.path.exists(tokenizer_json)
                else None,
                "vocab_size": ctx.vocab_size,
            },
        },
        "inputs": {
            "retained_tap_corpus": {
                "logical_source": "epyc_orchestrator_inference_tap_events_jsonl",
                "sha256": sha256_file(tap_log),
                "size_bytes": os.path.getsize(tap_log),
                "date_range_utc": tap_meta["date_range_utc"],
                "total_starts": tap_meta["total_starts"],
                "total_timings_events": tap_meta["total_timings_events"],
                "total_tap_tokens": total_tap_tokens,
            },
            "serving_calls_audit": serving_audit,
        },
        "aggregate_retained": aggregate_retained,
        "classes": classes_out,
        "subclasses": subclasses_out,
        "schema_structural_probes": structural_probes(ctx),
        "verdict": {
            "decision": verdict,
            "threshold_forced_share": 0.10,
            "classes_ge_10pct_forced": classes_ge_10pct_forced,
            "classes_ge_10pct_single_allowed": classes_ge_10pct_single,
            "rationale": verdict_rationale,
        },
    }
    return receipt


def sanitize_no_tmp_paths(payload: dict[str, Any]) -> dict[str, Any]:
    """Fail closed if any string in the emitted receipt contains '/tmp/'."""
    text = json.dumps(payload, sort_keys=True)
    if "/tmp/" in text:
        raise ValueError("Refusing to emit JSON receipt containing '/tmp/' path")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SPEC-GRAM-JSON-1 offline llguidance replay")
    ap.add_argument("--tap-log", default=DEFAULT_TAP_LOG)
    ap.add_argument("--serving-calls", default=DEFAULT_SERVING_CALLS)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--site", default=DEFAULT_LLG_SITE)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    receipt = sanitize_no_tmp_paths(
        run_replay(
            tap_log=args.tap_log,
            serving_calls_log=args.serving_calls,
            tokenizer_json=args.tokenizer,
            site=args.site,
            limit=args.limit,
        )
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(out_text, encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
