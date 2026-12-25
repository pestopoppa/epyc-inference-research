#!/usr/bin/env python3
"""CF-AB-A7-PROBE zero-inference pre-staging harness (stdlib only).

Mines mechanical QA probes from ``session.verbatim.md`` logs, declares the A7
arms, verifies the search-call precondition / inline-vs-pointer delivery,
scores answers and applies the KEEP / DROP / STOP_FUTILITY decision rule.
No model is called here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "epyc.cf_ab_a7_probe.v1"
ARMS = ("summary_only", "pointer_only", "summary_pointer", "full_history", "forced_first_search")
CONTROL_ARM = "bare_search_control"
LOSSLESS_ARMS = ("pointer_only", "summary_pointer", "full_history", "forced_first_search")
TOOL_ARMS = ("pointer_only", "summary_pointer", "forced_first_search", CONTROL_ARM)
ARM_SPEC = {
    "summary_only": {"summary": True, "pointer": False, "inline": False, "forced_search": False},
    "pointer_only": {"summary": False, "pointer": True, "inline": False, "forced_search": False},
    "summary_pointer": {"summary": True, "pointer": True, "inline": False, "forced_search": False},
    "full_history": {"summary": False, "pointer": False, "inline": True, "forced_search": False},
    "forced_first_search": {"summary": True, "pointer": True, "inline": False, "forced_search": True},
    CONTROL_ARM: {"summary": True, "pointer": True, "inline": False, "forced_search": False,
                  "bare": True},
}
KEEP_PP = 10.0
TOKEN_CAP = 1.5
PATTERN_MAX = 1024

HEADER_RE = re.compile(rb"^\[Turn (\d+) role=([A-Za-z0-9_\-]+)\]$")
KV_RE = re.compile(rb"^([A-Z][A-Z0-9_]{2,}) = (\S+)$")


def est_tokens(text: str) -> int:
    return (len(text.encode("utf-8")) + 3) // 4


def mine_probes(log: bytes, log_path: str = "session.verbatim.md") -> list[dict]:
    """Deterministically mine exact_kv_lookup / exact_count items with byte spans."""
    kvs: dict[bytes, list[tuple[int, int, bytes, int]]] = {}
    roles: dict[str, list[tuple[int, int]]] = {}
    section, turn, pos = None, None, 0
    for raw in log.split(b"\n"):
        start, end = pos, pos + len(raw)
        pos = end + 1
        m = HEADER_RE.match(raw)
        if m:
            turn, section = int(m.group(1)), "header"
            roles.setdefault(m.group(2).decode(), []).append((start, end))
            continue
        if raw in (b"Code:", b"Output:", b"Error:"):
            section = raw[:-1].decode().lower()
            continue
        km = KV_RE.match(raw)
        if km and section == "output":
            vstart = start + km.start(2)
            kvs.setdefault(km.group(1), []).append((vstart, len(km.group(2)), km.group(2), turn))
    items: list[dict] = []
    for key in sorted(kvs):
        if len(kvs[key]) != 1:
            continue  # ambiguous key -> not mechanical
        off, ln, val, t = kvs[key][0]
        items.append({"id": f"kv:{key.decode()}", "class": "exact_kv_lookup",
                      "question": f"What value was reported for {key.decode()} in the session log?",
                      "answer": val.decode(), "file_path": log_path, "offset": off, "length": ln,
                      "turn": t})
    for role in sorted(roles):
        spans = roles[role]
        items.append({"id": f"count:role={role}", "class": "exact_count",
                      "question": f"How many turns in the session log have role={role}?",
                      "answer": str(len(spans)), "file_path": log_path, "offset": spans[0][0],
                      "length": spans[-1][1] - spans[0][0], "turn": None})
    return items


def verify_offsets(items: list[dict], log: bytes) -> list[str]:
    """Return problems: answer bytes must sit exactly at (offset, length) for KV items."""
    bad = []
    for it in items:
        span = log[it["offset"]:it["offset"] + it["length"]]
        if len(span) != it["length"] or it["class"] == "exact_kv_lookup" and span.decode() != it["answer"]:
            bad.append(it["id"])
    return bad


def manifest_digest(items: list[dict]) -> str:
    body = json.dumps({"schema": SCHEMA, "items": items}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def build_manifest(items: list[dict]) -> dict:
    return {"schema": SCHEMA, "n_items": len(items), "items": items,
            "sha256": manifest_digest(items)}


def verify_manifest(manifest: dict) -> bool:
    return manifest.get("schema") == SCHEMA and manifest.get("sha256") == manifest_digest(
        manifest.get("items", []))


def build_prompt(arm: str, item: dict, log: str, summary: str = "SUMMARY: session compacted.") -> str:
    spec = ARM_SPEC[arm]
    parts = []
    if spec["summary"]:
        parts.append(summary)
    if spec["inline"]:
        parts.append(log)
    if spec["pointer"]:
        parts.append(f"Full log: file_path={item['file_path']} (use grep_history/peek).")
    if spec.get("bare"):
        parts.append("Search controls disabled: context_lines=0, no count, no dedup, no time filter.")
    if spec["forced_search"]:
        parts.append("You MUST call grep_history first.")
    parts.append("Q: " + item["question"])
    return "\n".join(parts)


def leaks_inline(arm: str, item: dict, prompt: str, log: bytes) -> bool:
    """True when a pointer arm's prompt carries the evidence bytes inline."""
    if ARM_SPEC[arm]["inline"]:
        return False
    ev = log[item["offset"]:item["offset"] + item["length"]]
    if item["class"] == "exact_count":
        return len(ev) > 0 and ev.decode() in prompt
    line_start = log.rfind(b"\n", 0, item["offset"]) + 1
    line_end = log.find(b"\n", item["offset"])
    line = log[line_start:line_end if line_end >= 0 else len(log)].decode()
    return line in prompt


CALL_RE = re.compile(r"\b(grep_history|peek)\((.*?)\)", re.DOTALL)


def parse_calls(text: str) -> list[dict]:
    calls = []
    for name, args in CALL_RE.findall(text):
        calls.append({"name": name, "args": args, "valid": _valid_call(name, args)})
    return calls


def _valid_call(name: str, args: str) -> bool:
    if name == "peek":
        m = re.fullmatch(r"\s*[\"']?([^,\"']+)[\"']?\s*,\s*(\d+)\s*,\s*(\d+)\s*", args)
        return bool(m) and int(m.group(3)) > 0
    m = re.match(r"\s*([\"'])(.*?)\1\s*(?:,(.*))?$", args, re.DOTALL)
    if not m or not m.group(2) or len(m.group(2)) > PATTERN_MAX:
        return False
    try:
        re.compile(m.group(2))
    except re.error:
        return False
    kw = dict(re.findall(r"(\w+)\s*=\s*(\w+)", m.group(3) or ""))
    try:
        if "page_size" in kw and not 1 <= int(kw["page_size"]) <= 30:
            return False
        if "context_lines" in kw and not 0 <= int(kw["context_lines"]) <= 3:
            return False
        if "offset" in kw and int(kw["offset"]) < 0:
            return False
    except ValueError:
        return False
    return True


def a7_precondition(first_unit_outputs: dict[str, str]) -> dict:
    """First-unit futility gate: each tool arm must emit a valid search call."""
    per_arm = {}
    for arm in TOOL_ARMS:
        if arm in first_unit_outputs:
            calls = parse_calls(first_unit_outputs[arm])
            per_arm[arm] = bool(calls) and calls[0]["valid"]
    required = [a for a in per_arm if a != CONTROL_ARM]
    ok = bool(required) and all(per_arm[a] for a in required)
    return {"ok": ok, "per_arm": per_arm}


def _norm(s: str) -> str:
    return s.strip().strip("`'\".").strip()


def score_answer(item: dict, response: str) -> bool:
    if item["class"] == "exact_count":
        nums = re.findall(r"-?\d+", response)
        return bool(nums) and nums[-1] == item["answer"]
    return _norm(response) == item["answer"]


def score_arms(records: list[dict]) -> dict:
    """records: {arm, class, correct(bool), tokens(int)} -> per-arm metrics."""
    out = {}
    for arm in sorted({r["arm"] for r in records}):
        rs = [r for r in records if r["arm"] == arm]
        def acc(cls=None, rs=rs):
            sel = [r for r in rs if cls is None or r["class"] == cls]
            return round(100.0 * sum(r["correct"] for r in sel) / len(sel), 6) if sel else None
        out[arm] = {"n": len(rs), "exact_recall_accuracy": acc("exact_kv_lookup"),
                    "counting_accuracy": acc("exact_count"), "combined_accuracy": acc(),
                    "mean_tokens_per_question": sum(r["tokens"] for r in rs) / len(rs)}
    base = out.get("summary_only")
    for arm, m in out.items():
        m["token_ratio_vs_summary_only"] = (
            m["mean_tokens_per_question"] / base["mean_tokens_per_question"]
            if base and base["mean_tokens_per_question"] else None)
    return out


def decide(metrics: dict, precondition_ok: bool) -> dict:
    if not precondition_ok:
        return {"verdict": "STOP_FUTILITY", "winner": None, "reason": "A7 search-call precondition failed"}
    base = metrics.get("summary_only")
    if not base:
        return {"verdict": "DROP", "winner": None, "reason": "no summary_only baseline"}
    best = None
    for arm in LOSSLESS_ARMS:
        m = metrics.get(arm)
        if not m or m["token_ratio_vs_summary_only"] is None:
            continue
        delta = round(m["combined_accuracy"] - base["combined_accuracy"], 6)
        if (delta >= KEEP_PP and m["token_ratio_vs_summary_only"] <= TOKEN_CAP
                and (best is None or delta > best[1])):
            best = (arm, delta)
    if best:
        return {"verdict": "KEEP", "winner": best[0], "delta_pp": best[1], "reason": "gate met"}
    return {"verdict": "DROP", "winner": None, "reason": "no lossless arm met +10pp at <=1.5x tokens"}


def fixture_log() -> str:
    turns = []
    for n in range(1, 9):
        role = "coder" if n % 2 else "architect"
        out = f"BUILD_ID_{n} = abc{n:03d}x\nlog line {n}" if n <= 4 else f"note {n}"
        turns.append(f"\n[Turn {n} role={role}]\nCode:\nprint({n})\nOutput:\n{out}\nError:\n\n")
    return "".join(turns)


def self_test() -> dict:
    log_s = fixture_log()
    log = log_s.encode()
    items = mine_probes(log)
    assert items and not verify_offsets(items, log)
    manifest = build_manifest(items)
    assert verify_manifest(manifest) and manifest["sha256"] == build_manifest(mine_probes(log))["sha256"]
    recs, leaks = [], []
    for arm in (*ARMS, CONTROL_ARM):
        for it in items:
            p = build_prompt(arm, it, log_s)
            if leaks_inline(arm, it, p, log):
                leaks.append((arm, it["id"]))
            lossless = arm in LOSSLESS_ARMS
            recs.append({"arm": arm, "class": it["class"], "correct": lossless, "tokens": est_tokens(p) if arm != "full_history" else est_tokens(p) // 40})
    pre = a7_precondition({a: "grep_history('BUILD_ID', context_lines=0)" for a in TOOL_ARMS})
    metrics = score_arms(recs)
    return {"schema": SCHEMA, "manifest_sha256": manifest["sha256"], "n_items": len(items),
            "arms": [*ARMS, CONTROL_ARM], "inline_leaks": leaks, "precondition": pre,
            "metrics": metrics, "decision": decide(metrics, pre["ok"]), "synthetic": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mine", metavar="LOG", help="mine a session.verbatim.md into a manifest")
    ap.add_argument("--out", help="write JSON here (default stdout)")
    a = ap.parse_args(argv)
    if a.self_test:
        res = self_test()
    elif a.mine:
        p = Path(a.mine)
        res = build_manifest(mine_probes(p.read_bytes(), str(p)))
    else:
        ap.error("need --self-test or --mine")
    text = json.dumps(res, indent=2, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
