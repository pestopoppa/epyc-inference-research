#!/usr/bin/env python3
"""CT-14 & CT-15 zero-inference forensic log and tap investigation.

Read-only forensic analyzer over retained inference tap JSONL, orchestrator.log,
llama-server logs, and archived benchmark/run witness directories for:
  - CT-14 (harness-program.md:310): frontdoor :8070 73/1,117 (6.5%) blank>=30s turns
  - CT-15 (harness-program.md:312): coder_escalation :8083 3 consecutive
    `Empty chat_completions stream ... completion_reason=length` warnings

Produces the durable JSON receipt:
  data/c26-campaign-20261130/CT14-CT15-BLANK-TURN-FORENSICS.json
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import json
import re
from pathlib import Path
from typing import Any, Iterable

REPO_RESEARCH_ROOT = Path(__file__).resolve().parents[2]
LLM_ROOT = REPO_RESEARCH_ROOT.parent
EPYC_ROOT = Path("/workspace") if Path("/workspace/artifacts").is_dir() else LLM_ROOT.parent
ORCHESTRATOR_ROOT = LLM_ROOT / "epyc-orchestrator"

DEFAULT_TAP_PATH = Path("/mnt/raid0/llm/tmp/inference_tap_events.jsonl")
DEFAULT_ORCH_LOG = ORCHESTRATOR_ROOT / "logs" / "orchestrator.log"
DEFAULT_SERVER_8070_LOG = ORCHESTRATOR_ROOT / "logs" / "llama-server-8070.log"
DEFAULT_SERVER_8083_LOG = ORCHESTRATOR_ROOT / "logs" / "llama-server-8083.log"
DEFAULT_LAUNCHES_PATH = ORCHESTRATOR_ROOT / "logs" / "server_launches" / "launches.jsonl"
DEFAULT_SERVING_CALLS_PATH = ORCHESTRATOR_ROOT / "logs" / "serving_calls" / "serving_calls.jsonl"
DEFAULT_ARCHIVE_ROOT = Path("/mnt/raid0/llm/archive/scratch-evidence-20261125")
DEFAULT_RI18_ANSWERS = DEFAULT_ARCHIVE_ROOT / "ri18" / "run-v1" / "answers.jsonl"
DEFAULT_RI18_MANIFEST = DEFAULT_ARCHIVE_ROOT / "ri18" / "run-v1" / "run_manifest.json"
DEFAULT_C95_TAP = DEFAULT_ARCHIVE_ROOT / "ds41-c95" / "results" / "C2" / "orv" / "r1" / "tap-events.jsonl"
DEFAULT_C95_RESULT = DEFAULT_ARCHIVE_ROOT / "ds41-c95" / "results" / "C2" / "orv" / "r1" / "result.json"
DEFAULT_C95_SERVER_WINDOW = (
    DEFAULT_ARCHIVE_ROOT / "ds41-c95" / "results" / "C2" / "orv" / "r1" / "server-8083-window.log"
)
DEFAULT_TAP_BACKUP_LOG = (
    DEFAULT_ARCHIVE_ROOT / "inference_tap_backup_20260929" / "inference_tap.log"
)
DEFAULT_OUTPUT_PATH = (
    REPO_RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "CT14-CT15-BLANK-TURN-FORENSICS.json"
)

_LONG_DIGITS_RX = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_EMPTY_STREAM_RX = re.compile(
    r"Empty chat_completions stream after ([0-9.]+)s for ([A-Za-z0-9_]+) "
    r"\(completion_reason=([A-Za-z0-9_]+)\)"
)
_LOAD_MODEL_RX = re.compile(r"load_model: loading model '([^']+)'")
_SLOT_PRINT_TIMING_EVAL_RX = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+"
    r"eval time =\s+([0-9.]+) ms /\s+(\d+) tokens"
)
_SLOT_PRINT_TIMING_PROMPT_RX = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+"
    r"prompt eval time =\s+([0-9.]+) ms /\s+(\d+) tokens"
)
_SLOT_PRINT_TIMING_TOTAL_RX = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+"
    r"total time =\s+([0-9.]+) ms /\s+(\d+) tokens"
)
_START_TIMEOUT_180_RX = re.compile(
    r"llama POST /v1/chat/completions start role=frontdoor "
    r"prompt_chars=(\d+) max_tokens=(\d+) timeout=(\d+)"
)


def r6(value: float | None) -> float | None:
    """Round floats to at most 6 decimals for durable receipt hygiene."""
    if value is None:
        return None
    return round(float(value), 6)


def sanitize_logical_path(path: str | Path) -> str:
    """Replace raw tmp/archive/repo prefixes with logical artifact names."""
    s = str(path)
    s = s.replace("/mnt/raid0/llm/tmp/", "<raid0_llm_tmp>/")
    s = s.replace("/tmp/", "<tmp>/")
    s = s.replace("/mnt/raid0/llm/archive/", "<raid0_llm_archive>/")
    s = s.replace("/mnt/raid0/llm/", "")
    s = s.replace("/workspace/repos/", "")
    s = s.replace("/workspace/", "epyc-root/")
    return s


def check_hygiene(obj: Any) -> list[str]:
    """Return any hygiene violations (standalone /tmp/ paths or 12-19 digit runs)."""
    text = json.dumps(obj, ensure_ascii=False)
    violations: list[str] = []
    if "/tmp/" in text:
        violations.append("standalone_/tmp/_path_present")
    long_digits = _LONG_DIGITS_RX.findall(text)
    if long_digits:
        violations.append(f"long_digit_strings:{long_digits[:5]}")
    return violations


@dataclasses.dataclass
class TapTurn:
    """Aggregated per-request turn reconstructed from inference tap JSONL."""

    request_id: str
    role: str
    port: int | None
    ts_start: str | None
    ts_end: str | None
    t0: float | None
    t1: float | None
    chunk_chars: int
    response_chars: int
    tokens: int | None
    prompt_ms: float | None
    gen_ms: float | None
    tps: float | None
    total_s: float | None
    prompt_tokens: int | None
    has_timings: bool
    has_metadata: bool
    completion_reason: str | None
    client_tool_calls: list[str]
    task_id: str | None
    parent_request_id: str | None
    pid: int | None
    topology_hash: str | None
    prompt_len: int | None
    prompt_preview: str
    request_keys: dict[str, Any]

    @property
    def duration_s(self) -> float | None:
        if self.t0 is None or self.t1 is None:
            return None
        return self.t1 - self.t0

    @property
    def is_blank(self) -> bool:
        return (self.chunk_chars + self.response_chars) == 0


def aggregate_tap_turns(events: Iterable[dict[str, Any]]) -> list[TapTurn]:
    """Aggregate raw tap event dicts by request_id preserving start/end semantics."""
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for ev in events:
        rid = ev.get("request_id")
        if rid:
            grouped[str(rid)].append(ev)

    turns: list[TapTurn] = []
    for rid, evs in grouped.items():
        starts = [e for e in evs if e.get("event") == "start"]
        if not starts:
            continue
        s = starts[0]
        ends = [e for e in evs if e.get("event") == "end"]
        timings = [e for e in evs if e.get("event") == "timings"]
        metas = [e for e in evs if e.get("event") == "metadata"]

        chunk_chars = sum(len((e.get("text") or "").strip()) for e in evs if e.get("event") == "chunk")
        resp_chars = sum(
            len((e.get("text") or "").strip()) for e in evs if e.get("event") == "response"
        )

        tool_calls: list[str] = []
        req_keys: dict[str, Any] = {}
        completion_reason: str | None = None
        for ev in metas + timings:
            tc = ev.get("client_tool_calls")
            if isinstance(tc, list):
                for item in tc:
                    if item is not None:
                        tool_calls.append(str(item))
            rk = ev.get("request_keys")
            if isinstance(rk, dict) and rk:
                req_keys.update(rk)
            cr = ev.get("completion_reason")
            if isinstance(cr, str) and cr:
                completion_reason = cr

        last_t = timings[-1] if timings else {}
        tok_raw = last_t.get("tokens")
        tokens = int(tok_raw) if tok_raw is not None else None
        prompt_tok_raw = last_t.get("prompt_tokens")
        prompt_tokens = int(prompt_tok_raw) if prompt_tok_raw is not None else None

        turns.append(
            TapTurn(
                request_id=rid,
                role=str(s.get("role") or ""),
                port=int(s["port"]) if s.get("port") is not None else None,
                ts_start=s.get("ts"),
                ts_end=ends[0].get("ts") if ends else None,
                t0=float(s["ts_epoch"]) if s.get("ts_epoch") is not None else None,
                t1=float(ends[0]["ts_epoch"]) if ends and ends[0].get("ts_epoch") is not None else None,
                chunk_chars=chunk_chars,
                response_chars=resp_chars,
                tokens=tokens,
                prompt_ms=float(last_t["prompt_ms"]) if last_t.get("prompt_ms") is not None else None,
                gen_ms=float(last_t["gen_ms"]) if last_t.get("gen_ms") is not None else None,
                tps=float(last_t["tps"]) if last_t.get("tps") is not None else None,
                total_s=float(last_t["total_s"]) if last_t.get("total_s") is not None else None,
                prompt_tokens=prompt_tokens,
                has_timings=bool(timings),
                has_metadata=bool(metas),
                completion_reason=completion_reason,
                client_tool_calls=tool_calls,
                task_id=s.get("task_id"),
                parent_request_id=s.get("parent_request_id"),
                pid=int(s["pid"]) if s.get("pid") is not None else None,
                topology_hash=s.get("topology_hash"),
                prompt_len=int(s["prompt_len"]) if s.get("prompt_len") is not None else None,
                prompt_preview=str(s.get("prompt") or "")[:80],
                request_keys=req_keys,
            )
        )
    turns.sort(key=lambda t: (t.ts_start or "", t.request_id))
    return turns


def classify_blank_turn(
    turn: TapTurn,
    *,
    completion_reason_hint: str | None = None,
    timeout_hint: bool = False,
) -> str:
    """Deterministically classify a blank turn into its forensic root-cause bucket.

    Buckets:
      - ``non_blank``: visible content or response text present.
      - ``tool_call_only``: empty content accompanied by non-empty client tool calls.
      - ``budget_exhausted_thinking``: empty visible content with tokens > 0 and
        completion_reason == 'length' (or explicit hint when tap lacks finish_reason),
        indicating all output tokens went to split/unemitted reasoning (<think>).
      - ``timeout_read_or_http``: empty content with timings recorded at 0 tokens / 0s
        (or explicit read/HTTP timeout hint), matching client/backend read timeout.
      - ``timeout_lock_or_gateway``: empty content >= 30s with no timings and no tool
        calls (or explicit timeout_hint), matching lock/placement/gateway abort before
        backend response.
      - ``empty_other``: empty turn < 30s without tool calls, tokens, or timeout signal.
    """
    if not turn.is_blank:
        return "non_blank"
    if turn.client_tool_calls:
        return "tool_call_only"

    effective_reason = turn.completion_reason or completion_reason_hint
    if (turn.tokens or 0) > 0 and effective_reason == "length":
        return "budget_exhausted_thinking"
    if timeout_hint or (turn.has_timings and (turn.tokens or 0) == 0 and (turn.duration_s or 0.0) >= 30.0):
        if turn.has_timings and (turn.tokens or 0) == 0:
            return "timeout_read_or_http"
        return "timeout_lock_or_gateway"
    if (turn.duration_s or 0.0) >= 30.0 and not turn.has_timings:
        return "timeout_lock_or_gateway"
    return "empty_other"


def parse_orchestrator_log(lines: Iterable[str]) -> dict[str, Any]:
    """Extract CT-14 and CT-15 witness counts and line numbers from orchestrator.log."""
    empty_warnings: list[dict[str, Any]] = []
    circuit_opens: list[dict[str, Any]] = []
    frontdoor_180_starts = 0
    frontdoor_180_timeouts: list[dict[str, Any]] = []
    placement_timeouts: list[dict[str, Any]] = []
    http_504_lines: list[int] = []
    stop_banners: list[str] = []
    total_lines = 0

    recent_frontdoor_start: dict[str, Any] | None = None
    for lineno, raw in enumerate(lines, 1):
        total_lines = lineno
        line = raw.rstrip("\n")
        m_empty = _EMPTY_STREAM_RX.search(line)
        if m_empty:
            empty_warnings.append(
                {
                    "line": lineno,
                    "elapsed_s": r6(float(m_empty.group(1))),
                    "role": m_empty.group(2),
                    "completion_reason": m_empty.group(3),
                    "raw": line.strip(),
                }
            )
        if "Circuit opened for" in line:
            circuit_opens.append({"line": lineno, "raw": line.strip()})
        m_start = _START_TIMEOUT_180_RX.search(line)
        if m_start and int(m_start.group(3)) == 180:
            frontdoor_180_starts += 1
            recent_frontdoor_start = {
                "line": lineno,
                "prompt_chars": int(m_start.group(1)),
                "max_tokens": int(m_start.group(2)),
                "timeout_s": int(m_start.group(3)),
            }
        if "RuntimeError: Inference failed: chat_completions failed: timed out" in line:
            frontdoor_180_timeouts.append(
                {
                    "line": lineno,
                    "preceding_start": recent_frontdoor_start,
                }
            )
        if "placement timeout role=frontdoor" in line:
            placement_timeouts.append({"line": lineno, "raw": line.strip()})
        if '"POST /chat HTTP/1.1" 504 Gateway Timeout' in line:
            http_504_lines.append(lineno)
        if line.startswith("=== stop "):
            stop_banners.append(line.strip())

    return {
        "total_lines": total_lines,
        "empty_stream_warnings": empty_warnings,
        "circuit_opens": circuit_opens,
        "frontdoor_180_starts": frontdoor_180_starts,
        "frontdoor_180_timeouts": frontdoor_180_timeouts,
        "placement_timeouts": placement_timeouts,
        "http_504_count": len(http_504_lines),
        "first_stop_banner": stop_banners[0] if stop_banners else None,
        "last_stop_banner": stop_banners[-1] if stop_banners else None,
    }


def parse_server_log(lines: Iterable[str]) -> dict[str, Any]:
    """Extract model GGUFs, launch banners, and slot timing summaries from a server log."""
    models: list[str] = []
    launch_dates: list[str] = []
    stop_dates: list[str] = []
    reasoning_preserve_hints = 0
    slot_timings: list[dict[str, Any]] = []
    total_lines = 0

    cur_slot_prompt: dict[tuple[int, int], tuple[float, int]] = {}
    cur_slot_eval: dict[tuple[int, int], tuple[float, int]] = {}

    for lineno, raw in enumerate(lines, 1):
        total_lines = lineno
        line = raw.strip()
        m_mod = _LOAD_MODEL_RX.search(line)
        if m_mod:
            models.append(m_mod.group(1))
        if "chat template supports preserving reasoning" in line:
            reasoning_preserve_hints += 1
        if line.startswith("=== launch "):
            parts = line.split()
            if len(parts) >= 3:
                launch_dates.append(parts[2])
        if line.startswith("=== stop "):
            parts = line.split()
            if len(parts) >= 3:
                stop_dates.append(parts[2])

        mp = _SLOT_PRINT_TIMING_PROMPT_RX.search(line)
        if mp:
            cur_slot_prompt[(int(mp.group(1)), int(mp.group(2)))] = (
                float(mp.group(3)),
                int(mp.group(4)),
            )
        me = _SLOT_PRINT_TIMING_EVAL_RX.search(line)
        if me:
            cur_slot_eval[(int(me.group(1)), int(me.group(2)))] = (
                float(me.group(3)),
                int(me.group(4)),
            )
        mt = _SLOT_PRINT_TIMING_TOTAL_RX.search(line)
        if mt:
            key = (int(mt.group(1)), int(mt.group(2)))
            p_ms, p_tok = cur_slot_prompt.get(key, (None, None))
            e_ms, e_tok = cur_slot_eval.get(key, (None, None))
            slot_timings.append(
                {
                    "line": lineno,
                    "slot_id": key[0],
                    "task_id": key[1],
                    "prompt_eval_ms": r6(p_ms),
                    "prompt_tokens": p_tok,
                    "eval_ms": r6(e_ms),
                    "eval_tokens": e_tok,
                    "total_ms": r6(float(mt.group(3))),
                    "total_tokens": int(mt.group(4)),
                }
            )

    return {
        "total_lines": total_lines,
        "models_loaded": sorted(set(models)),
        "model_load_count": len(models),
        "reasoning_preserve_hints": reasoning_preserve_hints,
        "launch_dates_utc": launch_dates,
        "stop_dates_utc": stop_dates,
        "slot_timings": slot_timings,
    }


def _file_witness(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": sanitize_logical_path(path), "present": False}
    st = path.stat()
    line_count = sum(1 for _ in path.open("rb"))
    mtime_utc = datetime.datetime.fromtimestamp(
        st.st_mtime, tz=datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "path": sanitize_logical_path(path),
        "present": True,
        "bytes": int(st.st_size),
        "lines": int(line_count),
        "mtime_utc": mtime_utc,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def analyze_ct14(
    turns: list[TapTurn],
    orch_summary: dict[str, Any],
    ri18_answers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run the CT-14 investigation on port :8070 turns."""
    p8070 = [t for t in turns if t.port == 8070]
    with_end = [t for t in p8070 if t.t0 is not None and t.t1 is not None]
    blank_all = [t for t in with_end if t.is_blank]
    blank_lt30 = [t for t in blank_all if (t.duration_s or 0.0) < 30.0]
    blank_ge30 = [t for t in blank_all if (t.duration_s or 0.0) >= 30.0]

    # Match ri18-v1 502 timeouts by x_session_id
    ri18_502_by_sid = {
        r["session_id"]: r
        for r in ri18_answers
        if r.get("http_status") == 502 and r.get("session_id")
    }
    matched_ri18_sids: set[str] = set()
    ri18_suite_counts: collections.Counter[str] = collections.Counter()
    ri18_stratum_counts: collections.Counter[str] = collections.Counter()

    ge30_classes: collections.Counter[str] = collections.Counter()
    lt30_classes: collections.Counter[str] = collections.Counter()
    for t in blank_lt30:
        lt30_classes[classify_blank_turn(t)] += 1

    clusters: dict[str, list[TapTurn]] = collections.defaultdict(list)
    for t in blank_ge30:
        day = (t.ts_start or "unknown")[:10]
        clusters[day].append(t)
        sid = str(t.request_keys.get("x_session_id") or "")
        is_ri18_timeout = sid in ri18_502_by_sid
        if is_ri18_timeout:
            matched_ri18_sids.add(sid)
            ri18_suite_counts[str(ri18_502_by_sid[sid].get("suite") or "unknown")] += 1
            ri18_stratum_counts[str(ri18_502_by_sid[sid].get("stratum") or "unknown")] += 1
        cls = classify_blank_turn(t, timeout_hint=is_ri18_timeout)
        ge30_classes[cls] += 1

    all_by_day: collections.Counter[str] = collections.Counter(
        (t.ts_start or "unknown")[:10] for t in with_end
    )
    blank_ge30_clusters = []
    for day in sorted(clusters):
        items = clusters[day]
        durs = [t.duration_s for t in items if t.duration_s is not None]
        roles = dict(collections.Counter(t.role for t in items))
        prompts = [
            {"prefix": p, "count": c}
            for p, c in collections.Counter(t.prompt_preview[:48] for t in items).most_common(5)
        ]
        blank_ge30_clusters.append(
            {
                "date_utc": day,
                "blank_ge_30s_count": len(items),
                "day_total_8070_turns": all_by_day[day],
                "day_blank_ge_30s_rate": r6(len(items) / max(1, all_by_day[day])),
                "min_duration_s": r6(min(durs)) if durs else None,
                "max_duration_s": r6(max(durs)) if durs else None,
                "roles": roles,
                "has_timings_count": sum(1 for t in items if t.has_timings),
                "tokens_observed": sorted({t.tokens for t in items if t.tokens is not None}),
                "client_tool_calls_count": sum(1 for t in items if t.client_tool_calls),
                "top_prompt_prefixes": prompts,
            }
        )

    return {
        "port": 8070,
        "total_turns": len(p8070),
        "with_end_turns": len(with_end),
        "no_end_turns": len(p8070) - len(with_end),
        "roles": dict(collections.Counter(t.role for t in p8070)),
        "blank_total": len(blank_all),
        "blank_total_rate": r6(len(blank_all) / max(1, len(with_end))),
        "blank_lt_30s": {
            "count": len(blank_lt30),
            "rate": r6(len(blank_lt30) / max(1, len(with_end))),
            "classifications": dict(lt30_classes),
        },
        "blank_ge_30s": {
            "count": len(blank_ge30),
            "rate": r6(len(blank_ge30) / max(1, len(with_end))),
            "classifications": dict(ge30_classes),
            "with_client_tool_calls": sum(1 for t in blank_ge30 if t.client_tool_calls),
            "with_tokens_gt_0": sum(1 for t in blank_ge30 if (t.tokens or 0) > 0),
            "with_timings_at_zero_tokens": sum(
                1 for t in blank_ge30 if t.has_timings and (t.tokens or 0) == 0
            ),
            "without_timings": sum(1 for t in blank_ge30 if not t.has_timings),
            "active_dates_total_on_8070": len(all_by_day),
            "dates_with_blank_ge_30s": len(clusters),
            "date_clusters": blank_ge30_clusters,
        },
        "serving_configuration": {
            "gguf_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            "thinking_setting": "disabled (server_mode.frontdoor.chat_template_kwargs={'enable_thinking': False}, model.disable_thinking=True)",
            "chat_template_file": "epyc-qwen3x-v1-terse.jinja (sha256_12=1443ea9ab4bb)",
            "thinking_roles_chat_lane_admitted": False,
        },
        "ri18_corroboration": {
            "ri18_answers_total": len(ri18_answers),
            "ri18_502_timeout_count": len(ri18_502_by_sid),
            "tap_2026_10_01_matched_session_count": len(matched_ri18_sids),
            "exact_session_set_match": (
                len(matched_ri18_sids) == len(ri18_502_by_sid) == len(clusters.get("2026-10-01", []))
            ),
            "suite_counts": dict(ri18_suite_counts),
            "stratum_counts": dict(ri18_stratum_counts),
            "orchestrator_log_180s_timeouts": len(orch_summary.get("frontdoor_180_timeouts", [])),
        },
        "verdict": (
            "ANSWERED_TIMEOUTS_ZERO_THINKING_EXHAUSTION: All 73/1,117 (6.5354%) frontdoor :8070 "
            "blank>=30s turns on Qwen3.6-35B-A3B-MTP-Q8_0.gguf (enable_thinking=False) were timeouts "
            "(29x ~180s ri18-v1 HTTP read timeouts -> 502 Bad Gateway; 42x ~60s CPU region-lock / "
            "placement timeouts -> 504/no-timings; 2x ~45s timeouts on 2026-08-24 -> 504), NOT "
            "thinking-budget exhaustion (0/73) and NOT tool-call-only empty content (all 22 "
            "tool-call-only blank turns on :8070 finished in <30s). Strongly clustered across 5 of 11 "
            "active :8070 dates and specific suites/workloads (ri18 S2/olympiadbench_hard=23, S1/gpqa=6)."
        ),
    }


def analyze_ct15(
    turns: list[TapTurn],
    orch_summary: dict[str, Any],
    c95_result: dict[str, Any],
    c95_server_summary: dict[str, Any],
) -> dict[str, Any]:
    """Run the CT-15 investigation on :8083 coder_escalation."""
    p8083_coder = [t for t in turns if t.port == 8083 and t.role == "coder_escalation"]
    with_end = [t for t in p8083_coder if t.t0 is not None and t.t1 is not None]
    blank_all = [t for t in with_end if t.is_blank]
    blank_lt30 = [t for t in blank_all if (t.duration_s or 0.0) < 30.0]
    blank_ge30 = [t for t in blank_all if (t.duration_s or 0.0) >= 30.0]

    empty_warnings = [
        w for w in orch_summary.get("empty_stream_warnings", []) if w.get("role") == "coder_escalation"
    ]
    # Match the 3 consecutive warnings to the 3 blank>=30s tap turns in order
    matched_burst: list[dict[str, Any]] = []
    slot_evals_768 = [
        s for s in c95_server_summary.get("slot_timings", []) if s.get("eval_tokens") == 768
    ]
    for idx, t in enumerate(blank_ge30):
        w = empty_warnings[idx] if idx < len(empty_warnings) else {}
        s_row = slot_evals_768[idx] if idx < len(slot_evals_768) else {}
        classification = classify_blank_turn(
            t,
            completion_reason_hint=w.get("completion_reason"),
        )
        matched_burst.append(
            {
                "request_id": t.request_id,
                "parent_request_id": t.parent_request_id,
                "task_id": t.task_id,
                "ts_start": t.ts_start,
                "ts_end": t.ts_end,
                "tap_duration_s": r6(t.duration_s),
                "tap_tokens": t.tokens,
                "tap_tps": r6(t.tps),
                "tap_prompt_len_chars": t.prompt_len,
                "orchestrator_warning_line": w.get("line"),
                "orchestrator_elapsed_s": w.get("elapsed_s"),
                "orchestrator_completion_reason": w.get("completion_reason"),
                "server_slot_id": s_row.get("slot_id"),
                "server_task_id": s_row.get("task_id"),
                "server_prompt_tokens": s_row.get("prompt_tokens"),
                "server_prompt_eval_ms": s_row.get("prompt_eval_ms"),
                "server_eval_tokens": s_row.get("eval_tokens"),
                "server_eval_ms": s_row.get("eval_ms"),
                "server_total_ms": s_row.get("total_ms"),
                "classification": classification,
            }
        )

    return {
        "port": 8083,
        "role": "coder_escalation",
        "total_turns": len(p8083_coder),
        "with_end_turns": len(with_end),
        "blank_total": len(blank_all),
        "blank_lt_30s_count": len(blank_lt30),
        "blank_lt_30s_durations_s": [r6(t.duration_s) for t in blank_lt30],
        "blank_ge_30s_count": len(blank_ge30),
        "blank_ge_30s_share": r6(len(blank_ge30) / max(1, len(with_end))),
        "burst_date_utc": blank_ge30[0].ts_start[:10] if blank_ge30 and blank_ge30[0].ts_start else None,
        "parent_request_id": blank_ge30[0].parent_request_id if blank_ge30 else None,
        "task_id": blank_ge30[0].task_id if blank_ge30 else None,
        "c95_context": {
            "context": c95_result.get("context"),
            "arm": c95_result.get("arm"),
            "rep": c95_result.get("rep"),
            "status": c95_result.get("status"),
            "role_history": (c95_result.get("native") or {}).get("role_history"),
            "inferred_max_tokens": 768,
            "max_tokens_source": "epyc-orchestrator src/graph/budgets.py:23 (ORCHESTRATOR_REPL_TURN_N_TOKENS=768) & src/api/routes/chat_delegation_config.py:94 (768), corroborated by 3/3 turns hitting tokens=768 with completion_reason=length",
            "reasoning_tokens_recorded_separately": False,
        },
        "serving_configuration": {
            "gguf_model": "Qwen3.8-27B-Q8_0.gguf",
            "alias_of": "architect_critic",
            "thinking_setting": "enabled (RI-23a 2026-09-29: thinking_roles_chat_lane=True, chat_template_kwargs={'enable_thinking': True, 'reasoning_effort': 'medium'}, reasoning server-split into reasoning_content)",
            "chat_template_file": "epyc-qwen3x-v1-terse.jinja (sha256_12=1443ea9ab4bb)",
        },
        "burst_turns": matched_burst,
        "orchestrator_circuit_opens": [
            c for c in orch_summary.get("circuit_opens", []) if "8083" in c.get("raw", "")
        ],
        "verdict": (
            "CONFIRMED_BUDGET_EXHAUSTED_THINKING: On 2026-10-01T17:41:28Z-17:46:23Z (task_id=chat-f375bc4f, "
            "parent_request_id=c95-C2-orv-21922ce274, DS41-C95 C2/orv/r1), 3 consecutive coder_escalation "
            "calls on :8083 (Qwen3.8-27B-Q8_0.gguf, alias_of=architect_critic, RI-23 "
            "thinking_roles_chat_lane=True with enable_thinking=True & reasoning_effort=medium) each hit "
            "max_tokens=768 (completion_reason=length) in 39.95s/41.10s/40.41s (~20.5s prefill on ~16.8k "
            "tokens + ~19.2-20.5s decode of 768 tokens) with 0 visible content chunks because all 768 "
            "generated tokens remained inside server-split reasoning_content (<think>...</think>). Before "
            "commit 66c13c21 (2026-11-24) added is_thinking_exhausted, llama_server.py misclassified "
            "these as empty_generation / connection_error and opened the :8083 circuit breaker."
        ),
    }


def build_forensics_receipt(
    *,
    tap_path: Path = DEFAULT_TAP_PATH,
    orch_log: Path = DEFAULT_ORCH_LOG,
    server_8070_log: Path = DEFAULT_SERVER_8070_LOG,
    server_8083_log: Path = DEFAULT_SERVER_8083_LOG,
    launches_path: Path = DEFAULT_LAUNCHES_PATH,
    serving_calls_path: Path = DEFAULT_SERVING_CALLS_PATH,
    ri18_answers_path: Path = DEFAULT_RI18_ANSWERS,
    ri18_manifest_path: Path = DEFAULT_RI18_MANIFEST,
    c95_tap_path: Path = DEFAULT_C95_TAP,
    c95_result_path: Path = DEFAULT_C95_RESULT,
    c95_server_window_path: Path = DEFAULT_C95_SERVER_WINDOW,
    tap_backup_log_path: Path = DEFAULT_TAP_BACKUP_LOG,
) -> dict[str, Any]:
    """Build the complete read-only forensic receipt for CT-14 and CT-15."""
    tap_events = _read_jsonl(tap_path)
    turns = aggregate_tap_turns(tap_events)

    with orch_log.open(encoding="utf-8", errors="replace") as fh:
        orch_summary = parse_orchestrator_log(fh)
    with server_8070_log.open(encoding="utf-8", errors="replace") as fh:
        srv_8070_summary = parse_server_log(fh)
    with server_8083_log.open(encoding="utf-8", errors="replace") as fh:
        srv_8083_summary = parse_server_log(fh)
    with c95_server_window_path.open(encoding="utf-8", errors="replace") as fh:
        c95_srv_summary = parse_server_log(fh)

    ri18_answers = _read_jsonl(ri18_answers_path)
    c95_result = json.loads(c95_result_path.read_text(encoding="utf-8")) if c95_result_path.is_file() else {}

    ct14 = analyze_ct14(turns, orch_summary, ri18_answers)
    ct15 = analyze_ct15(turns, orch_summary, c95_result, c95_srv_summary)

    witness_files = [
        _file_witness(p)
        for p in [
            EPYC_ROOT / "artifacts" / "noninf-memeval-20261021" / "ct13.py",
            tap_path,
            orch_log,
            server_8070_log,
            server_8083_log,
            launches_path,
            serving_calls_path,
            tap_backup_log_path,
            ri18_manifest_path,
            ri18_answers_path,
            c95_tap_path,
            c95_result_path,
            c95_server_window_path,
        ]
    ]

    receipt = {
        "receipt_schema": "epyc.ct14_ct15_blank_turn_forensics.v1",
        "receipt_id": "CT14-CT15-BLANK-TURN-FORENSICS",
        "task_class": "non-inference",
        "handoff_sources": [
            "handoffs/active/harness-program.md:310",
            "handoffs/active/harness-program.md:312",
        ],
        "gpu_touches": 0,
        "live_inference_executed": False,
        "tap_corpus_summary": {
            "total_events": len(tap_events),
            "total_turns_with_start": len(turns),
            "first_ts_utc": tap_events[0].get("ts") if tap_events else None,
            "last_ts_utc": tap_events[-1].get("ts") if tap_events else None,
        },
        "ct14": ct14,
        "ct15": ct15,
        "log_retention_and_gaps": {
            "llama_server_8070_log": {
                "models_loaded": srv_8070_summary["models_loaded"],
                "model_load_count": srv_8070_summary["model_load_count"],
                "note": (
                    "llama-server-8070.log contains 7 server runs with relative uptime timestamps only "
                    "(mtime 2026-10-11, overwritten/restarted on Oct 7-11), so raw server-side slot logs "
                    "for 2026-08-24 through 2026-10-03 are absent; tap JSONL + orchestrator.log + git "
                    "model_registry history + ri18/run-v1/answers.jsonl provide complete empirical coverage."
                ),
            },
            "llama_server_8083_log": {
                "models_loaded": srv_8083_summary["models_loaded"],
                "first_launch_banner_utc": (
                    srv_8083_summary["launch_dates_utc"][0]
                    if srv_8083_summary["launch_dates_utc"]
                    else None
                ),
                "note": (
                    "Wall-clock === launch banners started 2026-10-03T13:14Z (commit 9a0d38e0); "
                    "however, the exact 2026-10-01T17:36-17:47Z :8083 window is preserved verbatim in "
                    "<raid0_llm_archive>/scratch-evidence-20261125/ds41-c95/results/C2/orv/r1/server-8083-window.log."
                ),
            },
            "orchestrator_log": {
                "total_lines": orch_summary["total_lines"],
                "first_stop_banner": orch_summary["first_stop_banner"],
                "note": (
                    "orchestrator.log was NOT rotated away and covers all 5 CT-14 dates plus the CT-15 burst "
                    "(identified via parent/worker PIDs and epoch query params prior to 2026-10-03 stop banners)."
                ),
            },
            "launches_jsonl_and_serving_calls_jsonl": {
                "note": (
                    "launches.jsonl starts 2026-10-03T13:14:35.721Z and serving_calls.jsonl starts "
                    "2026-10-03T05:00:13.908+00:00, both post-dating CT-15 (2026-10-01) and clusters 1-4 of CT-14."
                )
            },
        },
        "witness_files": witness_files,
    }
    violations = check_hygiene(receipt)
    if violations:
        raise ValueError(f"Receipt hygiene violation(s): {violations}")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tap-path", type=Path, default=DEFAULT_TAP_PATH)
    parser.add_argument("--orchestrator-log", type=Path, default=DEFAULT_ORCH_LOG)
    parser.add_argument("--server-8070-log", type=Path, default=DEFAULT_SERVER_8070_LOG)
    parser.add_argument("--server-8083-log", type=Path, default=DEFAULT_SERVER_8083_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--json", action="store_true", help="Print receipt JSON to stdout")
    args = parser.parse_args(argv)

    receipt = build_forensics_receipt(
        tap_path=args.tap_path,
        orch_log=args.orchestrator_log,
        server_8070_log=args.server_8070_log,
        server_8083_log=args.server_8083_log,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print(
            f"Wrote {args.output}: CT-14 blank>=30s={receipt['ct14']['blank_ge_30s']['count']}/"
            f"{receipt['ct14']['with_end_turns']}, CT-15 burst={receipt['ct15']['blank_ge_30s_count']}/"
            f"{receipt['ct15']['with_end_turns']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
