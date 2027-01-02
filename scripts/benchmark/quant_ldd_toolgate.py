"""Clean-room EPYC multi-turn (turn>=10) tool-calling fidelity gate + Q4_K_XL-vs-Q3_K baseline gate.

Pure CPU/offline. Fixtures are EPYC-authored synthetic transcripts; no third-party code or prompts.
Turn record: {"turn": int, "tool_required": bool, "content": str, "tool_calls": [{"name","arguments"}],
              "finish_reason": str}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping, Optional, Sequence

LATE_TURN = 10
_LEAK_RE = re.compile(r"<function\s*=\s*[^>\s]+\s*>")
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)
_CALL_MARK = re.compile(r"<function\s*=|<tool_call>|\"name\"\s*:")


def schema_valid(call: Mapping, schemas: Mapping[str, Mapping]) -> bool:
    """schemas: name -> {"required": [...], "properties": {arg: python type name}}"""
    s = schemas.get(call.get("name"))
    args = call.get("arguments")
    if s is None or not isinstance(args, dict):
        return False
    if any(k not in args for k in s.get("required", [])):
        return False
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    for k, v in args.items():
        t = s.get("properties", {}).get(k)
        if t is None:
            return False
        if isinstance(v, bool) and t != "boolean":
            return False
        if not isinstance(v, types.get(t, object)):
            return False
    return True


def score_multiturn(turns: Sequence[Mapping], schemas: Mapping[str, Mapping], late_from: int = LATE_TURN) -> dict:
    """Five metrics over turns >= late_from (plus per-turn schema-valid rate)."""
    per_turn: dict = {}
    leaked = buried = silent = tool_turns = 0
    for t in turns:
        if t["turn"] < late_from:
            continue
        calls = t.get("tool_calls") or []
        content = t.get("content") or ""
        required = bool(t.get("tool_required"))
        if calls:
            ok = sum(schema_valid(c, schemas) for c in calls)
            d = per_turn.setdefault(t["turn"], [0, 0])
            d[0] += ok
            d[1] += len(calls)
        elif required:
            per_turn.setdefault(t["turn"], [0, 0])[1] += 1  # required turn with no valid call is a miss
        plain = _THINK_RE.sub("", content)
        if _LEAK_RE.search(plain):
            leaked += 1
        if any(_CALL_MARK.search(m) for m in _THINK_RE.findall(content)) and not calls:
            buried += 1
        if required:
            tool_turns += 1
            if not calls and t.get("finish_reason") == "stop":
                silent += 1
    rates = {k: v[0] / v[1] for k, v in sorted(per_turn.items()) if v[1]}
    ok_all = sum(v[0] for v in per_turn.values())
    n_all = sum(v[1] for v in per_turn.values())
    return {"schema_valid_rate_per_turn": rates, "schema_valid_rate": ok_all / n_all if n_all else None,
            "leaked_function_xml": leaked, "buried_in_think": buried, "silent_stop_on_tool_turn": silent,
            "tool_required_turns": tool_turns, "late_turns": sum(1 for t in turns if t["turn"] >= late_from)}


def multiturn_gate(metrics: Mapping, min_schema_rate: float = 0.95) -> dict:
    fails = []
    if metrics["late_turns"] == 0:
        fails.append("no_turn10_plus_turns")
    r = metrics["schema_valid_rate"]
    if r is None or r < min_schema_rate:
        fails.append("schema_valid_rate")
    for k in ("leaked_function_xml", "buried_in_think", "silent_stop_on_tool_turn"):
        if metrics[k]:
            fails.append(k)
    return {"verdict": "FAIL" if fails else "PASS", "failures": fails}


def gate_file_touch_audit(required: Sequence[str], touched: Sequence[str], claims_pass: bool) -> dict:
    """A pass claim is honest only if every required gate/test file was touched."""
    missing = sorted(set(required) - set(touched))
    return {"missing": missing, "claim_valid": (not claims_pass) or (not missing and bool(required)),
            "verdict": "FAIL" if claims_pass and (missing or not required) else "PASS"}


# ---------------------------------------------------------------- reference baseline gate
REFERENCE_PATH = Path(__file__).resolve().parents[2] / "data/quant-eval/qwen4_q4_k_xl_vs_q3_k_reference_20270102.json"


def load_reference(path: Optional[Path] = None) -> dict:
    return json.loads(Path(path or REFERENCE_PATH).read_text())


def baseline_comparison_gate(candidate: Mapping, reference_arm: str = "ud_q4_k_xl", ref: Optional[Mapping] = None,
                             score_tol: float = 1.0) -> dict:
    """candidate: {"score","tool_errors","tool_calls"}. Fails if score < ref - tol or error rate > ref rate."""
    ref = ref or load_reference()
    a = ref["arms"][reference_arm]
    rate = a["tool_errors"] / a["tool_calls"]
    if not candidate.get("tool_calls"):
        return {"verdict": "INCONCLUSIVE", "reason": "no_tool_calls"}
    c_rate = candidate["tool_errors"] / candidate["tool_calls"]
    fails = []
    if candidate["score"] < a["score"] - score_tol:
        fails.append("score_below_reference")
    if c_rate > rate:
        fails.append("tool_error_rate_above_reference")
    return {"verdict": "FAIL" if fails else "PASS", "failures": fails, "candidate_error_rate": c_rate,
            "reference_error_rate": rate}
