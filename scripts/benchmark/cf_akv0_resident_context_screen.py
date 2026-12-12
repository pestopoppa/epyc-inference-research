#!/usr/bin/env python3
"""CF-AKV-0 replay: compact fail-closed verdict over the analysis screen.

Wraps scripts/analysis/cf_akv0_resident_context_screen.py (zero inference, zero GPU,
read-only). Orchestrator-native and auxiliary Claude Code cohorts stay separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import cf_akv0_resident_context_screen as base  # noqa: E402

STALE_GATE = 0.40
CTX_GATE = 0.20
MIN_LOOPS = 20


def _coverage(cohort: dict) -> dict:
    ll = cohort.get("long_loops") or {}
    stale = (ll.get("stale_tool_result_share") or {}).get("observed_blocks") or {}
    dec = ll.get("decode_steps_above_threshold") or {}
    return {
        "long_loops": ll.get("episode_count", 0),
        "total_turns": ll.get("total_turns", 0),
        "old_tool_share_median": stale.get("median"),
        "gt48k_step_share": dec.get("decode_steps_ge_threshold_share"),
    }


def verdict(orch: dict, orch_has_attribution: bool) -> str:
    """Fail closed: ESCALATE only with attributed orchestrator traces passing both gates."""
    n = orch.get("long_loops") or 0
    if not orch_has_attribution or n < MIN_LOOPS:
        return "BLOCKED_INSUFFICIENT_ORCHESTRATOR_TRACES"
    s, c = orch.get("old_tool_share_median"), orch.get("gt48k_step_share")
    if s is None or c is None:
        return "BLOCKED_INSUFFICIENT_ORCHESTRATOR_TRACES"
    return "ESCALATE_KV_DROP_PROBE" if s >= STALE_GATE and c >= CTX_GATE else "DROP_NO_ESCALATION"


def build_receipt(report: dict) -> dict:
    coh = report["cohorts"]
    orch = _coverage(coh["orchestrator_native"])
    inv = report.get("orchestrator_inventory", {})
    attributed = [k for k, v in inv.items() if isinstance(v, dict)
                  and v.get("has_per_turn_tool_result_attribution")]
    cc = (coh["auxiliary_agent_transcripts"].get("by_source_kind") or {}).get("claude_code", {})
    return {
        "task_id": "CF-AKV-0-REPLAY-20261212",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_inference": True, "gpu_touches": 0,
        "gates": {"old_tool_share_median_min": STALE_GATE, "gt48k_step_share_min": CTX_GATE,
                  "min_long_loops": MIN_LOOPS, "long_loop": ">=8 turns & final prompt >16K tok"},
        "orchestrator_native": {**orch, "sources_with_per_turn_tool_attribution": attributed},
        "auxiliary_claude_code": _coverage(cc),
        "verdict": verdict(orch, bool(attributed)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orchestrator-root", type=Path, default=Path("/mnt/raid0/llm/epyc-orchestrator"))
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(argv)
    report = base.run_screen(orch_root=a.orchestrator_root, research_root=Path(__file__).resolve().parents[2],
                             workspace_root=Path("/nonexistent"), codex_glob=None)
    rec = build_receipt(report)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
