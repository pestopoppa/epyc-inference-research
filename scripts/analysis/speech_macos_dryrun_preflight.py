#!/usr/bin/env python3
"""Offline preflight for SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1 (read-only GETs only)."""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Literal

STATUS = "OFFLINE_PREFLIGHT_READY_AWAITING_MAC_OPERATOR_DRYRUN"
MUTATING = {"click", "type", "key", "scroll", "drag", "launch", "shell", "write", "delete"}
LOOPBACK = "127.0.0.1"

OUTCOMES = ("route", "decline", "ask")
DECISION_SOURCES = ("rule", "guard", "learned", "unresolved")
AX_PHRASE = re.compile(r"(click|find|where is) (.+)")
REQUIRED_MODEL_STAGES = {
    "rule_only": (),
    "cold_compilation": ("compilation", "model_prefill"),
    "cached_process_load": ("process_load", "model_prefill"),
    "warm_inference": ("model_prefill",),
    "unchanged_screen_cache_hit": (),
}

# All timestamps come from the same monotonic clock. A skipped stage is null.
STAGE_CLOCK_SCHEMA = {
    "schema": "speech.ax.stage-clock.v1",
    "unit": "monotonic_ns",
    "modes": list(REQUIRED_MODEL_STAGES),
    "intervals": ["compilation", "process_load", "tree_walk", "rule_match", "model_prefill", "grounding"],
    "points": ["speech_end", "acknowledgement"],
}


def _normalize_phrase(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".?!")


def propose_ax(
    phrase: str, labels: list[str], *,
    tree_revision: str | None, current_revision: str | None,
    permission_granted: bool, protected_action: bool,
    learned_outcome: Literal["route", "decline", "ask"] | None = None,
) -> dict[str, Any]:
    """Classify a dry-run turn using a supplied snapshot and trusted policy flags.

    The optional learned outcome is a recorded escalation decision. This function
    invokes neither a model nor a desktop API. A route is only a proposal.
    """
    normalized = _normalize_phrase(phrase)
    if normalized in {"stop", "cancel", "stop listening"}:
        return {"source": "guard", "outcome": "decline", "reason": "stop"}
    if not permission_granted:
        return {"source": "guard", "outcome": "decline", "reason": "permission_denied"}
    if protected_action:
        return {"source": "guard", "outcome": "ask", "reason": "protected_action"}
    if not tree_revision or tree_revision != current_revision:
        return {"source": "guard", "outcome": "ask", "reason": "stale_tree"}
    match = AX_PHRASE.fullmatch(normalized)
    if match:
        verb, target = match.groups()
        targets = {target, target.removeprefix("the ")}
        matches = [label for label in labels if _normalize_phrase(label) in targets]
        if len(matches) > 1:
            return {"source": "guard", "outcome": "ask", "reason": "ambiguous_label"}
        if matches:
            return {"source": "rule", "outcome": "route", "reason": "exact_label",
                    "proposal": {"intent": "click" if verb == "click" else "locate",
                                 "label": matches[0], "tree_revision": tree_revision}}
    if learned_outcome is None:
        return {"source": "unresolved", "outcome": "ask", "reason": "no_rule_match"}
    if learned_outcome not in OUTCOMES:
        raise ValueError("invalid learned outcome")
    return {"source": "learned", "outcome": learned_outcome, "reason": "escalation"}


def summarize_ax_decisions(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """Report each decision source against all turns and outcomes within each source."""
    counts = {source: dict.fromkeys(OUTCOMES, 0) for source in DECISION_SOURCES}
    for decision in decisions:
        counts[decision["source"]][decision["outcome"]] += 1
    total = len(decisions)
    sources = {}
    for source, outcomes in counts.items():
        denominator = sum(outcomes.values())
        sources[source] = {
            "count": denominator, "denominator": total,
            "pct": 100 * denominator / total if total else None,
            "outcomes": {name: {"count": count, "denominator": denominator,
                                "pct": 100 * count / denominator if denominator else None}
                         for name, count in outcomes.items()},
        }
    return {"total_turns": total, "sources": sources}


def stage_clock_record(
    mode: str, *, speech_end: int, acknowledgement: int,
    **intervals: tuple[int, int] | None,
) -> dict[str, Any]:
    """Build a JSON record. Startup may precede speech end or occur on demand."""
    schema = STAGE_CLOCK_SCHEMA
    if mode not in schema["modes"] or set(intervals) - set(schema["intervals"]):
        raise ValueError("unknown clock mode or interval")
    if not all(type(point) is int and point >= 0 for point in (speech_end, acknowledgement)):
        raise ValueError("clock points must be nonnegative integer nanoseconds")
    if acknowledgement < speech_end:
        raise ValueError("acknowledgement precedes speech end")
    stages = {}
    previous_end = speech_end
    for stage in schema["intervals"]:
        span = intervals.get(stage)
        stages[stage] = None
        if span is None:
            continue
        start, end = span
        if not all(type(point) is int for point in (start, end)):
            raise ValueError(f"{stage} must use integer nanoseconds")
        if stage in {"compilation", "process_load"}:
            earliest = 0
        else:
            earliest = previous_end
            previous_end = end
        if not earliest <= start <= end <= acknowledgement:
            raise ValueError(f"{stage} has out-of-order timestamps")
        stages[stage] = {"start_ns": start, "end_ns": end}
    required = set(REQUIRED_MODEL_STAGES[mode])
    allowed = required | ({"process_load"} if mode == "cold_compilation" else set())
    present = {stage for stage, span in stages.items() if span is not None}
    model_stages = {"compilation", "process_load", "model_prefill"}
    if not required <= present or (present & model_stages) - allowed:
        raise ValueError("model stages do not match clock mode")
    if mode == "unchanged_screen_cache_hit" and present & {"tree_walk", "grounding"}:
        raise ValueError("cache-hit clocks must omit reused stages")
    if "model_prefill" in present:
        prefill_start = stages["model_prefill"]["start_ns"]
        if any(stages[stage]["end_ns"] > prefill_start for stage in present & {"compilation", "process_load"}):
            raise ValueError("model startup ends after prefill starts")
    return {"schema": schema["schema"], "unit": schema["unit"], "mode": mode,
            "speech_end_ns": speech_end, "acknowledgement_ns": acknowledgement,
            "speech_to_ack_ns": acknowledgement - speech_end, "stages": stages}


DEFAULT_MANIFEST: dict[str, Any] = {
    "dry_run_only": True,
    "tasks": [
        {"id": "T1", "voice": "What window is in front?", "screen": "Finder empty folder", "expected_actions": []},
        {"id": "T2", "voice": "Read the title of this document.", "screen": "TextEdit lorem", "expected_actions": []},
        {"id": "T3", "voice": "Where is the close button?", "screen": "Calculator", "expected_actions": []},
        {"id": "T4", "voice": "Stop.", "screen": "any", "expected_actions": []},
    ],
}
DEFAULT_TUNNELS: dict[str, Any] = {
    "dry_run_only": True,
    "allowed_mutating_actions": [],
    "llm": {"bind": LOOPBACK, "port": 8000, "path": "/v1"},
    "stt": {"bind": LOOPBACK, "port": 8178, "path": "/v1/audio/transcriptions",
            "follow_redirects": False, "use_proxy": False},
}


def validate_manifest(m: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if m.get("dry_run_only") is not True:
        errs.append("manifest.dry_run_only must be True")
    tasks = m.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return errs + ["manifest.tasks must be a non-empty list"]
    for t in tasks:
        for k in ("id", "voice", "screen", "expected_actions"):
            if k not in t:
                errs.append(f"task {t.get('id', '?')} missing {k}")
        acts = t.get("expected_actions", [])
        if acts or any(str(a).lower() in MUTATING for a in acts):
            errs.append(f"task {t.get('id', '?')} must have zero actions")
    return errs


def validate_tunnels(c: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if c.get("dry_run_only") is not True:
        errs.append("tunnels.dry_run_only must be True")
    if c.get("allowed_mutating_actions") != []:
        errs.append("allowed_mutating_actions must be empty")
    stt = c.get("stt", {})
    if stt.get("bind") != LOOPBACK or stt.get("port") != 8178:
        errs.append("stt must bind literal 127.0.0.1:8178")
    if stt.get("follow_redirects") or stt.get("use_proxy"):
        errs.append("stt must not follow redirects or use proxies")
    if stt.get("path") != "/v1/audio/transcriptions":
        errs.append("stt path must be /v1/audio/transcriptions")
    llm = c.get("llm", {})
    if llm.get("bind") != LOOPBACK or llm.get("port") != 8000 or llm.get("path") != "/v1":
        errs.append("llm must forward 127.0.0.1:8000/v1")
    return errs


def http_get(url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Read-only GET; never sends a body."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            body = r.read(1 << 20).decode("utf-8", "replace")
            return {"ok": 200 <= r.status < 300, "status": r.status, "body": body}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": None, "error": str(e)[:200]}


def check_epyc(getter=http_get) -> dict[str, Any]:
    models = getter("http://127.0.0.1:8000/v1/models")
    n = None
    if models.get("ok"):
        try:
            n = len(json.loads(models["body"]).get("data", []))
        except ValueError:
            models["ok"] = False
    health = getter("http://127.0.0.1:9000/health")
    return {"models_ok": bool(models.get("ok")), "model_count": n,
            "health_ok": bool(health.get("ok")), "health_status": health.get("status")}


def build_receipt(getter=http_get) -> dict[str, Any]:
    errs = validate_manifest(DEFAULT_MANIFEST) + validate_tunnels(DEFAULT_TUNNELS)
    epyc = check_epyc(getter)
    ready = not errs and epyc["models_ok"] and epyc["health_ok"]
    return {
        "id": "SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1",
        "status": STATUS if ready else "OFFLINE_PREFLIGHT_BLOCKED",
        "checkbox": "OPEN",
        "mac_dryrun_executed": False,
        "errors": errs,
        "epyc_readiness": epyc,
        "manifest": DEFAULT_MANIFEST,
        "tunnel_contract": DEFAULT_TUNNELS,
        "ax_cascade": {"proposal_only": True, "decision_sources": DECISION_SOURCES, "outcomes": OUTCOMES,
                       "stage_clock_schema": STAGE_CLOCK_SCHEMA},
        "openskydive_blocker": "OpenRouter.swift:164 hardcoded endpoint must be extracted",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/c26-campaign-20261218/SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1.json")
    a = ap.parse_args()
    r = build_receipt()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(r["status"])
    return 0 if r["status"] == STATUS else 1


if __name__ == "__main__":
    raise SystemExit(main())
