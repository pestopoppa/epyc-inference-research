#!/usr/bin/env python3
"""Wave BU typed-decision remainder & source hygiene audit (read-only).

Inspects one epyc-orchestrator commit exclusively through ``git show`` /
``git ls-tree`` (never touches the working tree) and emits a JSON receipt plus
an implementation-ready Markdown checklist covering:

1. the 4 remaining unconverted LLM call sites (5 anchors),
2. the 2 schema-retry loops (+ empirical parse-event rates, optional),
3. ``_should_escalate`` / ``_should_retry`` shadow-KnowLine feasibility,
4. a benchmark/suite-name hygiene scan over ``src/`` and ``orchestration/prompts/``.

PII rule: no 12-19 consecutive digit run is ever emitted; floats <= 6 decimals.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "wave-bu-td-hygiene-audit/v1"
DEFAULT_PARSE_EVENTS = "/mnt/raid0/llm/tmp/autopilot-e23-runtime/logs/parse_events/parse_events.jsonl"
SCAN_ROOTS = ("src/", "orchestration/prompts/")
SCAN_SUFFIXES = (".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".j2", ".jinja", ".prompt")

BENCHMARK_TERMS = (
    "gpqa", "aime", "humaneval", "mbpp", "livecodebench", "lcb", "mmlu", "gsm8k", "math500",
    "phybench", "simpleqa", "omniscience", "usaco", "ifeval", "arc_challenge", "hellaswag",
    "boolq", "bigbench", "bbh", "swe_bench", "swebench", "bfcl", "tau_bench", "gaia",
)
# Left boundary: no preceding alnum (kills "claimed", "OpenAIMessage", "disclaimer").
# Right boundary: no following letter (allows "mmlu_pro", "gsm8k_00042", "gaia2").
BENCH_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(sorted(BENCHMARK_TERMS, key=len, reverse=True)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)
PII_DIGIT_RE = re.compile(r"\d{12,19}")

LEGIT = "LEGITIMATE_GUARD_OR_ALIAS_OR_EVAL"
LEAK = "REAL_BENCHMARK_LEAK_REMOVE_IN_WAVE_BU"

# Paths whose whole purpose is contamination guarding, eval harnessing, or suite
# bookkeeping (offline autopilot/eval, never on the request hot path).
LEGIT_PATH_PREFIXES = (
    "src/autopilot_core/",      # mutation guards, known-null corpus, tier specs, LCB statistics
    "src/security/",            # gaia egress guard
    "src/trace/",               # eval trace loaders/calibration
    "src/harness_loop/",        # pilot eval strata
    "src/registry/",            # vendor-claim descriptors (outside quality_score)
    "src/analysis/",
    "src/benchmark", "src/eval", "src/evaluation",
)
# Production hot-path or prompt-template locations: any literal match is a leak.
LEAK_PATH_PREFIXES = (
    "orchestration/prompts/",
    "src/prompt_builders/",
    "src/classifiers/",
    "src/api/routes/",
    "src/graph/",
    "src/routing/",
    "src/repl_environment/",
    "src/escalation", "src/roles", "src/proactive",
)
ALIAS_TABLE_RE = re.compile(r"""^\s*["'][\w\- ]+["']\s*:\s*["'(]""")
GUARD_WORDS_RE = re.compile(
    r"contaminat|overfit|leak|egress|guard|forbid|prohibit|must not|never|exclude|known[_ ]null|suite_?alias",
    re.IGNORECASE,
)
ALIAS_NAME_RE = re.compile(r"_?(SUITE|ALIAS|CANONICAL)\w*\s*[:=]", re.IGNORECASE)


# --------------------------------------------------------------------------- git


class GitRev:
    def __init__(self, repo: str, rev: str) -> None:
        self.repo, self.rev = repo, rev

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", self.repo, *args], check=True, capture_output=True, text=True
        ).stdout

    def show(self, path: str) -> str:
        return self._git("show", f"{self.rev}:{path}")

    def ls_files(self, prefix: str) -> list[str]:
        out = self._git("ls-tree", "-r", "--name-only", self.rev, "--", prefix)
        return [p for p in out.splitlines() if p]


# ------------------------------------------------------------------ helpers


def scrub(obj: Any) -> Any:
    """Round floats to 6 decimals and mask any 12-19 digit run (PII rule)."""
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, str):
        return PII_DIGIT_RE.sub(lambda m: m.group(0)[:4] + "<digits>", obj)
    if isinstance(obj, dict):
        return {scrub(k): scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def find_line(lines: list[str], pattern: str, near: int, window: int = 120) -> int | None:
    """1-based line number of the regex match closest to ``near``."""
    rx = re.compile(pattern)
    hits = [i + 1 for i, ln in enumerate(lines) if rx.search(ln)]
    hits = [h for h in hits if abs(h - near) <= window] or hits
    return min(hits, key=lambda h: abs(h - near)) if hits else None


def enclosing_def(lines: list[str], lineno: int) -> dict[str, Any]:
    """Innermost def enclosing ``lineno`` and its end line (indent-based)."""
    target_indent = len(lines[lineno - 1]) - len(lines[lineno - 1].lstrip())
    for i in range(lineno - 1, -1, -1):
        m = re.match(r"^(\s*)(?:async\s+)?def\s+(\w+)", lines[i])
        if m and len(m.group(1)) < target_indent:
            indent = len(m.group(1))
            end = len(lines)
            for j in range(i + 1, len(lines)):
                s = lines[j]
                if s.strip() and (len(s) - len(s.lstrip())) <= indent and not s.lstrip().startswith((")", "#")):
                    end = j
                    break
            return {"function": m.group(2), "start_line": i + 1, "end_line": end}
    return {"function": "<module>", "start_line": 1, "end_line": len(lines)}


def snippet(lines: list[str], a: int, b: int) -> list[str]:
    return [f"{n}: {lines[n - 1].rstrip()[:160]}" for n in range(max(1, a), min(len(lines), b) + 1)]


# ------------------------------------------------------- 1. LLM call sites


def classify_call_site(text: str) -> dict[str, Any]:
    """Heuristic classifier of an LLM call-site snippet -> cardinality + disposition."""
    t = text
    has_schema = bool(re.search(r"json_schema\s*=|response_format|grammar\s*=", t))
    if has_schema:
        return {"output_cardinality": "structured-JSON", "disposition": "ALREADY_TYPED"}
    if re.search(r"\b(yes|no)\b.*\?|\bapprove\b|return\s+(True|False)", t, re.I) and "summary" not in t.lower():
        return {"output_cardinality": "binary", "disposition": "CONVERT_TYPED_DECISION"}
    if re.search(r"json\.loads|```\(\?:json\)|\(\?:json\)", t):
        return {"output_cardinality": "structured-JSON", "disposition": "CONVERT_JSON_SCHEMA"}
    if re.search(r"parse_reply|SUMMARY|COMMAND|marker", t):
        return {"output_cardinality": "structured-protocol (marker lines)", "disposition": "CONVERT_NATIVE_GBNF"}
    if re.search(r"(choice|mode|label)\s+in\s+\(", t):
        return {"output_cardinality": "choice", "disposition": "CONVERT_TYPED_DECISION"}
    return {"output_cardinality": "free-text", "disposition": "KEEP_FREEFORM_WITH_REASON"}


CALL_SITES: list[dict[str, Any]] = [
    {
        "id": "teachers_distill",
        "path": "orchestration/repl_memory/distillation/teachers.py",
        "near": 179,
        "anchor": r"client\.post\(",
        "prompt_mechanics": "Caller-built single user message posted raw to /v1/chat/completions "
        "(temperature=0.3, enable_thinking=False).",
        "parse_mechanics": "Strips <think> blocks and a ```json fence via regex, returns str; callers json.loads it.",
        "fallback": "None at site: raise_for_status() propagates HTTP errors; malformed JSON surfaces in caller.",
        "latency_token_budget": "max_tokens=4096 default; offline distillation batch (not request hot path).",
        "disposition": "CONVERT_JSON_SCHEMA",
        "recipe": [
            "Add `schema: dict | None = None` param to distill(); when set, send "
            "`response_format={'type':'json_schema','json_schema':{'name':'distill','schema':schema,'strict':True}}`.",
            "Keep regex fence-strip only as legacy path when schema is None; drop it once callers pass schemas.",
            "Validate with jsonschema in-site and emit a parse_event (site='distillation.teacher', status parsed/failed).",
            "Test: fake httpx transport asserting response_format present + invalid JSON -> status=failed event.",
        ],
    },
    {
        "id": "openai_compat_direct_stream",
        "path": "src/api/routes/openai_compat.py",
        "near": 2696,
        "anchor": r"text = primitives\.llm_call\(",
        "prompt_mechanics": "_direct_call_prompt(combined_context, role, registry) -> chat-templated user turn; "
        "disable_repl streaming branch.",
        "parse_mechanics": "None: streamed text passthrough to the OpenAI-compatible client (reasoning split via "
        "_last_call_reasoning).",
        "fallback": "Exceptions from stream_call re-raised; client sees SSE error frame.",
        "latency_token_budget": "n_tokens=request.max_tokens (client-controlled); TTFT-critical streaming hot path.",
        "disposition": "KEEP_FREEFORM_WITH_REASON",
        "keep_reason": "User-facing OpenAI-compat passthrough: output contract is the client's free text. Typing "
        "only applies when the client sends response_format/json_schema, which must be forwarded verbatim.",
        "recipe": [
            "No conversion. Wave BU action: forward request.response_format -> llm_call(json_schema=...) when "
            "present (pass-through, no orchestrator-invented schema).",
            "Add `# TD-EXEMPT: openai-compat freeform passthrough` marker so the TD lint stops flagging the site.",
        ],
    },
    {
        "id": "openai_compat_direct_nonstream",
        "path": "src/api/routes/openai_compat.py",
        "near": 3089,
        "anchor": r"_llm_call_with_reasoning,",
        "prompt_mechanics": "Same _direct_call_prompt; non-streaming disable_repl branch via asyncio.to_thread.",
        "parse_mechanics": "_raise_admission_denied_text, inband_error_text -> _V1InbandBackendError, "
        "_split_leading_reasoning; text otherwise passthrough.",
        "fallback": "In-band backend errors raised as _V1InbandBackendError; reasoning falls back to last-call reasoning.",
        "latency_token_budget": "n_tokens=request.max_tokens; single blocking call on request path.",
        "disposition": "KEEP_FREEFORM_WITH_REASON",
        "keep_reason": "Same passthrough contract as the streaming twin; free-text is the API product.",
        "recipe": [
            "No conversion. Mirror the response_format forward from the streaming branch (one shared helper).",
            "Add the same TD-EXEMPT marker; test both branches forward json_schema identically.",
        ],
    },
    {
        "id": "scout_stage_turn",
        "path": "src/api/routes/chat_pipeline/scout_stage.py",
        "near": 709,
        "anchor": r"reply = transport\.complete\(",
        "prompt_mechanics": "_SYSTEM prompt (root, ncmd, nread, ngrep, turns, words) + neutralised seed evidence; "
        "multi-turn command loop.",
        "parse_mechanics": "parse_reply(reply.text) -> (summary | None, commands) from marker lines (SUMMARY / commands).",
        "fallback": "Final turn without SUMMARY keeps stripped free text and sets error='final reply had no SUMMARY "
        "marker'; no-command turns get a nudge.",
        "latency_token_budget": "max_tokens=summary_tokens+256 per turn; max_turns=8; PER_CALL_TIMEOUT_S=180 "
        "capped by overall deadline.",
        "disposition": "CONVERT_NATIVE_GBNF",
        "recipe": [
            "Define GBNF: reply := (cmd-line){0,COMMANDS_PER_REPLY} | 'SUMMARY:' free-text; cmd-line := "
            "('read'|'grep'|'ls') ' ' arg '\\n'.",
            "Pass grammar via transport.complete(..., grammar=SCOUT_GBNF) behind features().scout_gbnf (default off).",
            "Keep parse_reply unchanged (grammar guarantees it parses); keep final-turn free-text fallback for "
            "grammar-less backends.",
            "Test: fake transport emitting grammar-valid replies; assert no 'no SUMMARY marker' errors.",
        ],
    },
    {
        "id": "edit_stage_llm_call",
        "path": "src/api/routes/chat_pipeline/edit_stage.py",
        "near": 63,
        "anchor": r"def _edit_llm_call\(",
        "prompt_mechanics": "edit_prompt from the edit-transaction engine; chat-templated orchestrator-side unless "
        "role is a /v1/chat/completions role; routed through execute_direct_fn.",
        "parse_mechanics": "Returns resp.answer; the edit transaction parses unified diff / edit blocks downstream.",
        "fallback": "Empty string on missing answer; downstream transaction rejects unparsable edits (412 pre-gates "
        "upstream).",
        "latency_token_budget": "Inherits request max_tokens via request.model_copy; one direct call per edit attempt.",
        "disposition": "CONVERT_JSON_SCHEMA",
        "recipe": [
            "Introduce EDIT_OPS_SCHEMA {edits:[{path,old,new}], rationale} and set request json_schema via "
            "model_copy(update={'json_schema': EDIT_OPS_SCHEMA}) behind features().edit_stage_json_schema.",
            "Map schema output -> existing edit-transaction ops; keep diff-text parser as fallback when flag off.",
            "Test: schema-valid fake answer applies; invalid answer -> transaction rejects with typed reason.",
        ],
    },
]


def audit_call_sites(g: GitRev) -> list[dict[str, Any]]:
    out = []
    cache: dict[str, list[str]] = {}
    for site in CALL_SITES:
        lines = cache.setdefault(site["path"], g.show(site["path"]).splitlines())
        ln = find_line(lines, site["anchor"], site["near"]) or site["near"]
        enc = enclosing_def(lines, ln)
        window = "\n".join(lines[max(0, ln - 5): ln + 20])
        auto = classify_call_site(window)
        rec = {k: v for k, v in site.items() if k not in ("near", "anchor")}
        rec.update(
            {
                "requested_line": site["near"],
                "verified_line": ln,
                "enclosing": enc,
                "snippet": snippet(lines, ln - 3, ln + 8),
                "auto_classifier": auto,
            }
        )
        rec["output_cardinality"] = {
            "teachers_distill": "structured-JSON (fence-stripped string)",
            "openai_compat_direct_stream": "free-text",
            "openai_compat_direct_nonstream": "free-text",
            "scout_stage_turn": "structured-protocol (marker lines) / free-text summary",
            "edit_stage_llm_call": "structured edit ops (currently free-text diff)",
        }[site["id"]]
        out.append(rec)
    return out


# --------------------------------------------------- 2. schema-retry loops


def parse_schema_retry(source: str) -> dict[str, Any]:
    """Extract retry-loop mechanics from a module's source text."""
    lines = source.splitlines()
    res: dict[str, Any] = {}
    m = re.search(r"^_MAX_SCHEMA_RETRIES\s*=\s*(\d+)", source, re.M)
    res["max_schema_retries_const"] = int(m.group(1)) if m else None
    loops = [i + 1 for i, ln in enumerate(lines) if re.search(r"while\s+not\s+ok\s+and\s+attempts\s*<=\s*retry_budget", ln)]
    res["retry_loop_lines"] = loops
    m = re.search(r"retry_budget\s*=\s*(.+)", source)
    res["retry_budget_expr"] = m.group(1).strip() if m else None
    defaults = re.findall(r"max_retries:\s*int\s*=\s*(\d+)", source)
    res["max_retries_param_defaults"] = sorted({int(d) for d in defaults})
    calls = re.findall(r"self\.llm_primitives\.(llm_call|llm_batch)\(", source)
    res["retry_call_kinds"] = sorted(set(calls))
    res["retry_passes_json_schema"] = bool(re.search(r"json_schema\s*=\s*schema", source))
    res["pre_retry_repair"] = "repair.status in (\"parsed\", \"repaired\")" in source or bool(
        re.search(r"repair\.status", source)
    )
    res["validator"] = "_validate_final_answer" if "_validate_final_answer" in source else None
    if res["max_schema_retries_const"] is not None and res["max_retries_param_defaults"]:
        d = res["max_retries_param_defaults"][0]
        res["effective_default_budget"] = max(0, min(d, res["max_schema_retries_const"]))
        res["max_total_llm_calls_default"] = 1 + res["effective_default_budget"]
    return res


RETRY_SITES = [
    {
        "id": "routing_repl_delegate",
        "path": "src/repl_environment/routing.py",
        "near": 780,
        "telemetry_site": "repl_delegate",
        "trigger": "schema is not None and _validate_final_answer(result, schema) fails after optional "
        "parse-repair (require_evidence=True).",
        "fallback": "Loop exits with ok=False; raw result returned; delegation_record schema_valid=False, "
        "schema_attempts, schema_retry_count recorded.",
    },
    {
        "id": "combined_ops_batch",
        "path": "src/repl_environment/combined_ops.py",
        "near": 445,
        "telemetry_site": "batch_llm_query",
        "trigger": "Per-prompt schema validation failure in batched llm_query after parse-repair.",
        "fallback": "Entry recorded with valid=False, response=raw, error=err; validation_failures += 1.",
    },
]


def summarize_parse_events(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return {"available": False, "path": path}
    by_site: dict[str, Counter] = {}
    kinds: Counter = Counter()
    n = 0
    for raw in p.read_text().splitlines():
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            continue
        n += 1
        kinds[d.get("kind")] += 1
        by_site.setdefault(str(d.get("site")), Counter())[str(d.get("status"))] += 1
    sites = {}
    for s, c in sorted(by_site.items()):
        tot = sum(c.values())
        sites[s] = {
            "total": tot,
            "status_counts": dict(sorted(c.items())),
            "repaired_rate": c.get("repaired", 0) / tot,
            "failed_rate": c.get("failed", 0) / tot,
        }
    return {"available": True, "path": path, "events": n, "kinds": dict(kinds), "sites": sites}


def audit_retry_sites(g: GitRev, pe: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for site in RETRY_SITES:
        src = g.show(site["path"])
        lines = src.splitlines()
        parsed = parse_schema_retry(src)
        ln = find_line(lines, r"while\s+not\s+ok\s+and\s+attempts", site["near"]) or site["near"]
        enc = enclosing_def(lines, ln)
        obs = pe.get("sites", {}).get(site["telemetry_site"]) if pe.get("available") else None
        rec = dict(site)
        rec.pop("near")
        rec.update(
            {
                "loop_line": ln,
                "enclosing": enc,
                "snippet": snippet(lines, ln, ln + 15),
                "mechanics": parsed,
                "empirical": obs
                or {
                    "total": 0,
                    "note": "no parse_events rows for this site in the e23 runtime log; loop emits only "
                    "delegation_record/_exploration_log counters, not parse_events",
                },
                "wave_bu_action": "Emit parse_event(site=%r, status, repair_calls, retry_count) on loop exit so "
                "schema-retry rates become observable; keep budget=min(max_retries,2)." % site["telemetry_site"],
            }
        )
        out.append(rec)
    return out


# ------------------------------------------- 3. decision_gates heuristics


def extract_conditions(func_src: str) -> list[str]:
    conds = []
    for ln in func_src.splitlines():
        s = ln.strip()
        if s.startswith(("if ", "return ")) and not s.startswith("return False") and not s.startswith("return True"):
            conds.append(s[:200])
    return conds


def audit_gates(g: GitRev) -> list[dict[str, Any]]:
    path = "src/graph/decision_gates.py"
    lines = g.show(path).splitlines()
    res = []
    specs = {
        "_should_escalate": {
            "near": 118,
            "inputs": ["error_category", "next_tier", "state.total_repl_failures (regen cap)",
                       "state.harness_repl_failures", "state.harness_tool_failures", "state.turns",
                       "state.escalation_count", "state.consecutive_failures", "state.last_error",
                       "state.role_history", "cfg.max_retries", "cfg.max_escalations",
                       "cfg.no_escalate_categories", "features().harness_failure_ratio_guard"],
            "failure_modes": [
                "SCHEMA branch relies on substring match of last_error ('enum' matches unrelated text; "
                "parser vs capability split is lexical).",
                "Escalation purely count-based (consecutive_failures >= max_retries) ignores answer quality/progress.",
                "Mutates state.artifacts['harness_suspect'] inside a predicate (side effect).",
                "Cycle detection only over role_history[-6:] pattern.",
            ],
            "question_schema": {
                "name": "should_escalate_v1",
                "type": "object",
                "properties": {"decision": {"enum": ["ESCALATE", "RETRY_SAME", "FAIL"]},
                               "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                "required": ["decision", "confidence"],
            },
        },
        "_should_retry": {
            "near": 208,
            "inputs": ["error_category", "state.consecutive_failures", "state.total_repl_failures (regen cap)",
                       "cfg.max_retries"],
            "failure_modes": [
                "TIMEOUT never retried even when transient (hard-coded fail-fast).",
                "Pure counter; no signal on whether the next attempt differs from the last.",
            ],
            "question_schema": {
                "name": "should_retry_v1",
                "type": "object",
                "properties": {"decision": {"enum": ["RETRY", "NO_RETRY"]},
                               "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                "required": ["decision", "confidence"],
            },
        },
    }
    shared_state = ["error_category", "next_tier", "turns", "consecutive_failures", "escalation_count",
                    "total_repl_failures", "harness_failure_ratio", "last_error[:512] (scrubbed)",
                    "role_history[-6:]", "current_role", "heuristic_decision"]
    for name, sp in specs.items():
        ln = find_line(lines, rf"^def {name}\(", sp["near"]) or sp["near"]
        enc = enclosing_def(lines, ln + 1)
        body = "\n".join(lines[enc["start_line"] - 1: enc["end_line"]])
        res.append(
            {
                "function": name,
                "path": path,
                "line": ln,
                "end_line": enc["end_line"],
                "conditions": extract_conditions(body),
                "inputs_at_call_time": sp["inputs"],
                "call_site": "decision chain via hooks dict: h.get(%r, %s)" % (name, name),
                "failure_modes": sp["failure_modes"],
                "shadow_knowline": {
                    "endpoint": "KnowLine :8198",
                    "feasible": True,
                    "zero_hot_path_latency": "Yes if fire-and-forget: submit to a bounded background executor "
                    "after the heuristic returns; heuristic result is always authoritative; never await.",
                    "state_dict": shared_state,
                    "question_schema": sp["question_schema"],
                    "guardrails": [
                        "features().knowline_shadow_gates (default OFF) + env kill-switch",
                        "bounded queue (drop-on-full, counter), per-call timeout <= 2s, circuit breaker on :8198 errors",
                        "pure predicate preserved: shadow call built from a frozen state snapshot, no state mutation",
                        "log agreement record {heuristic, knowline, confidence} to parse_events-style JSONL",
                        "promotion gate: >= 500 shadow pairs and disagreement audit before any authoritative use",
                    ],
                },
            }
        )
    return res


# ------------------------------------------------------- 4. hygiene scan


def line_kinds(source: str) -> dict[int, str]:
    """Map line -> 'comment' | 'docstring' | 'string' via tokenize (code lines absent)."""
    kinds: dict[int, str] = {}
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return kinds
    prev = tokenize.NEWLINE
    for t in toks:
        if t.type == tokenize.COMMENT:
            kinds.setdefault(t.start[0], "comment")
        elif t.type == tokenize.STRING:
            kind = "docstring" if prev in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.NL) else "string"
            for ln in range(t.start[0], t.end[0] + 1):
                kinds[ln] = kind
        if t.type not in (tokenize.COMMENT, tokenize.NL):
            prev = t.type
    return kinds


def classify_match(path: str, line: str, kind: str | None) -> tuple[str, str]:
    """Return (classification, reason) for one benchmark-name hit.

    ``kind`` is the tokenize kind of the line: 'comment', 'docstring', 'string' or None (code).
    """
    s = line.strip()
    in_docstring = kind in ("comment", "docstring")
    if path.startswith("orchestration/prompts/"):
        return LEAK, "benchmark name inside a production prompt template"
    if path.startswith("src/prompt_builders/") and kind == "string":
        return LEAK, "benchmark name inside a prompt-builder string constant"
    if any(path.startswith(p) for p in LEGIT_PATH_PREFIXES):
        return LEGIT, "eval/guard/suite-bookkeeping module (off request hot path)"
    if in_docstring or (kind is None and s.startswith("#") and path.endswith(".py")):
        return LEGIT, "comment/docstring (non-executable)"
    if GUARD_WORDS_RE.search(s):
        return LEGIT, "contamination/egress guard expression"
    if ALIAS_TABLE_RE.match(s) or ALIAS_NAME_RE.search(s):
        return LEGIT, "suite-alias normalization table entry"
    if path.endswith(".py") and any(path.startswith(p) for p in LEAK_PATH_PREFIXES):
        return LEAK, "benchmark name in production routing/heuristic literal"
    if not path.endswith(".py"):
        return LEAK, "benchmark name in non-code production asset"
    return LEGIT, "non-routing module literal"


PATCH_ACTIONS = {
    "src/classifiers/xmas_routing.py": "Delete suite tokens from _DOMAIN_KEYWORDS (keep generic 'olympiad', "
    "'multiple choice', 'mcq'); re-run xmas routing parity tests.",
    "src/api/routes/chat_delegation.py": "Remove 'usaco' from _is_coding_task / _delegation_compute_task signals; "
    "rely on generic 'sample input'/'input format'/'stdin' cues.",
    "src/api/routes/chat_delegation_config.py": "Remove 'usaco' from coding-signal tuple.",
    "src/api/routes/chat_delegation_decision.py": "Remove 'USACO' from _code_signals_in_q tuples; keep "
    "INPUT/OUTPUT FORMAT cues.",
    "src/prompt_builders/constants.py": "Rename example header to 'Competitive Programming (stdin/stdout)'; drop "
    "suite name.",
    "orchestration/prompts/planning_agent.md": "Replace '(MMLU, GSM8K, MATH, HumanEval)' with 'standard "
    "published quality metrics'.",
}


def scan_hygiene(files: dict[str, str]) -> dict[str, Any]:
    matches = []
    for path in sorted(files):
        lines = files[path].splitlines()
        kinds = line_kinds(files[path]) if path.endswith(".py") else {}
        for i, ln in enumerate(lines):
            terms = sorted({m.group(1).lower() for m in BENCH_RE.finditer(ln)})
            if not terms:
                continue
            cls, why = classify_match(path, ln, kinds.get(i + 1))
            rec = {"file": path, "line": i + 1, "terms": terms, "snippet": ln.strip()[:180],
                   "classification": cls, "reason": why}
            if cls == LEAK:
                rec["wave_bu_patch"] = PATCH_ACTIONS.get(path, "Replace suite literal with generic task-shape cue.")
            matches.append(rec)
    by_cls = Counter(m["classification"] for m in matches)
    leak_files = sorted({m["file"] for m in matches if m["classification"] == LEAK})
    return {
        "files_scanned": len(files),
        "terms": list(BENCHMARK_TERMS),
        "match_count": len(matches),
        "by_classification": {LEGIT: by_cls.get(LEGIT, 0), LEAK: by_cls.get(LEAK, 0)},
        "leak_files": leak_files,
        "explicit_checks": {
            "tier_specs.py": [m for m in matches if m["file"].endswith("tier_specs.py")],
            "xmas_routing.py:54": [m for m in matches if m["file"].endswith("xmas_routing.py")],
        },
        "matches": matches,
    }


def collect_scan_files(g: GitRev) -> dict[str, str]:
    files = {}
    for root in SCAN_ROOTS:
        for p in g.ls_files(root):
            if p.endswith(SCAN_SUFFIXES):
                try:
                    files[p] = g.show(p)
                except (subprocess.CalledProcessError, UnicodeDecodeError):
                    continue
    return files


# ------------------------------------------------------------- render


def render_md(r: dict[str, Any]) -> str:
    o = [f"# Wave BU — Typed-Decision Remainder & Source Hygiene Audit (`{r['git_rev']}`)", "",
         "Read-only audit via `git show`/`git ls-tree`. Regenerate with "
         "`scripts/analysis/wave_bu_hygiene_and_td_audit.py`.", "",
         "## 1. Unconverted LLM call sites", "",
         "| Site | file:line | function | cardinality | disposition |", "|---|---|---|---|---|"]
    for c in r["llm_call_sites"]:
        o.append(f"| {c['id']} | `{c['path']}:{c['verified_line']}` | `{c['enclosing']['function']}` "
                 f"(L{c['enclosing']['start_line']}-{c['enclosing']['end_line']}) | {c['output_cardinality']} "
                 f"| **{c['disposition']}** |")
    o.append("")
    for c in r["llm_call_sites"]:
        o.append(f"### {c['id']} — {c['disposition']}")
        o.append(f"- Prompt: {c['prompt_mechanics']}")
        o.append(f"- Parse: {c['parse_mechanics']}")
        o.append(f"- Fallback: {c['fallback']}")
        o.append(f"- Budget: {c['latency_token_budget']}")
        if c.get("keep_reason"):
            o.append(f"- Keep reason: {c['keep_reason']}")
        o += [f"- [ ] {s}" for s in c["recipe"]]
        o.append("")
    o += ["## 2. Schema-retry loops", ""]
    for s in r["schema_retry_sites"]:
        m = s["mechanics"]
        o.append(f"### {s['id']} — `{s['path']}:{s['loop_line']}` (`{s['enclosing']['function']}`)")
        o.append(f"- Trigger: {s['trigger']}")
        o.append(f"- Budget: `retry_budget = {m['retry_budget_expr']}` (_MAX_SCHEMA_RETRIES="
                 f"{m['max_schema_retries_const']}, default max_retries={m['max_retries_param_defaults']}, "
                 f"default total calls={m.get('max_total_llm_calls_default')})")
        o.append(f"- Fallback: {s['fallback']}")
        e = s["empirical"]
        o.append(f"- Empirical: total={e.get('total')} {e.get('note', '')}".rstrip())
        o.append(f"- [ ] {s['wave_bu_action']}")
        o.append("")
    pe = r["parse_events"]
    if pe.get("available"):
        o += [f"Parse-events log: {pe['events']} events.", "", "| site | total | repaired | failed |",
              "|---|---|---|---|"]
        for site, v in pe["sites"].items():
            o.append(f"| {site} | {v['total']} | {v['repaired_rate']:.3f} | {v['failed_rate']:.3f} |")
        o.append("")
    o += ["## 3. decision_gates shadow-KnowLine feasibility", ""]
    for gte in r["decision_gates"]:
        k = gte["shadow_knowline"]
        o.append(f"### `{gte['function']}` — `{gte['path']}:{gte['line']}-{gte['end_line']}`")
        o += [f"- cond: `{c}`" for c in gte["conditions"]]
        o.append(f"- Failure modes: {'; '.join(gte['failure_modes'])}")
        o.append(f"- Feasible: {k['feasible']} — {k['zero_hot_path_latency']}")
        o.append(f"- State dict: {', '.join(k['state_dict'])}")
        o.append(f"- Question schema: `{json.dumps(k['question_schema'], sort_keys=True)}`")
        o += [f"- [ ] {gr}" for gr in k["guardrails"]]
        o.append("")
    h = r["hygiene_scan"]
    o += ["## 4. Source hygiene scan", "",
          f"Files scanned: {h['files_scanned']}; matches: {h['match_count']}; "
          f"legit: {h['by_classification'][LEGIT]}; leaks: {h['by_classification'][LEAK]}.", "",
          "### Leaks to remove in Wave BU", "", "| file:line | terms | snippet | patch |", "|---|---|---|---|"]
    for m in h["matches"]:
        if m["classification"] == LEAK:
            snip = m["snippet"].replace("|", "\\|")[:90]
            o.append(f"| `{m['file']}:{m['line']}` | {', '.join(m['terms'])} | `{snip}` | {m['wave_bu_patch']} |")
    o += ["", "### Legitimate matches", ""]
    for m in h["matches"]:
        if m["classification"] == LEGIT:
            o.append(f"- `{m['file']}:{m['line']}` ({', '.join(m['terms'])}) — {m['reason']}")
    o.append("")
    return "\n".join(o)


def build_report(g: GitRev, parse_events_path: str) -> dict[str, Any]:
    pe = summarize_parse_events(parse_events_path)
    return {
        "schema": SCHEMA_VERSION,
        "git_rev": g.rev,
        "read_only": True,
        "llm_call_sites": audit_call_sites(g),
        "schema_retry_sites": audit_retry_sites(g, pe),
        "parse_events": pe,
        "decision_gates": audit_gates(g),
        "hygiene_scan": scan_hygiene(collect_scan_files(g)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--git-repo", required=True)
    ap.add_argument("--git-rev", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-md", required=True)
    ap.add_argument("--parse-events", default=DEFAULT_PARSE_EVENTS)
    a = ap.parse_args(argv)
    report = scrub(build_report(GitRev(a.git_repo, a.git_rev), a.parse_events))
    js = json.dumps(report, indent=2, sort_keys=True) + "\n"
    md = scrub(render_md(report))
    for blob in (js, md):
        assert not PII_DIGIT_RE.search(blob), "PII digit run leaked"
    Path(a.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output_json).write_text(js)
    Path(a.output_md).write_text(md)
    h = report["hygiene_scan"]
    print(f"call_sites={len(report['llm_call_sites'])} retry_sites={len(report['schema_retry_sites'])} "
          f"gates={len(report['decision_gates'])} matches={h['match_count']} leaks={h['by_classification'][LEAK]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
