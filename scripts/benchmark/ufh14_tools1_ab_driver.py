#!/usr/bin/env python3
"""UFH14-TOOLS-1 A/B driver: allowlist population + paired baseline-vs-capped evaluation.

Modes:
  --dry-run            offline fixture verification (no network), exit 0.
  (default) aggregate  populate allowlist YAML from logs/tool_surface traces (offline).
  --ab                 paired A/B against a live endpoint; requires WINDOW_CONFIRMED=1.
Never writes into the orchestrator repo; allowlist is emitted to --allowlist-out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

MIN_TURNS = 200
MIN_SHARE = 0.02


def load_traces(root: Path) -> list[dict]:
    rows: list[dict] = []
    if not root.exists():
        return rows
    for f in sorted(root.rglob("*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("role"):
                rows.append(r)
    return rows


def aggregate(rows: list[dict], min_turns: int = MIN_TURNS, min_share: float = MIN_SHARE) -> dict:
    turns: Counter = Counter()
    tools: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        role = r["role"]
        turns[role] += 1
        for t in set(r.get("tools_called") or []):
            tools[role][t] += 1
    roles = {}
    for role, n in sorted(turns.items()):
        called = sum(1 for _ in tools[role].elements())
        ok = n >= min_turns
        keep = sorted(t for t, c in tools[role].items() if c / n >= min_share)
        roles[role] = {
            "turns": n,
            "turns_with_tool_call_rate": round(called / n, 4) if n else 0.0,
            "sufficient": ok,
            "allowlist": keep if ok else None,
            "usage": dict(sorted(tools[role].items())),
        }
    return {"min_turns": min_turns, "roles": roles}


def render_yaml(agg: dict) -> str:
    out = ["version: 1", "roles:"]
    emitted = False
    for role, d in agg["roles"].items():
        if not d["sufficient"]:
            continue
        emitted = True
        out.append(f"  {role}:")
        out += [f"    - {t}" for t in d["allowlist"]] or ["    []"]
    if not emitted:
        out[-1] = "roles: {}"
    return "\n".join(out) + "\n"


def paired_stats(pairs: list[dict]) -> dict:
    n = len(pairs)
    if not n:
        return {"n": 0}
    def mean(k, arm):
        return sum(p[arm][k] for p in pairs) / n
    return {
        "n": n,
        "prompt_tokens_base": mean("prompt_tokens", "base"),
        "prompt_tokens_cap": mean("prompt_tokens", "cap"),
        "prompt_token_delta": mean("prompt_tokens", "cap") - mean("prompt_tokens", "base"),
        "accuracy_base": mean("correct", "base"),
        "accuracy_cap": mean("correct", "cap"),
        "tool_success_base": mean("tool_ok", "base"),
        "tool_success_cap": mean("tool_ok", "cap"),
    }


def _post(endpoint: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(endpoint, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.load(r)


def run_arm(endpoint: str, task: dict, tools: list[dict]) -> dict:
    resp = _post(endpoint, {"messages": task["messages"], "tools": tools, "max_tokens": 512})
    msg = resp["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    expected = task.get("expected_tool")
    return {
        "prompt_tokens": resp.get("usage", {}).get("prompt_tokens", 0),
        "correct": int(any(c["function"]["name"] == expected for c in calls))
        if expected else int(not calls),
        "tool_ok": int(all(c.get("function", {}).get("name") for c in calls)),
    }


def run_ab(endpoint: str, tasks: list[dict], all_tools: list[dict], allow: dict) -> dict:
    pairs = []
    for t in tasks:
        keep = set(allow.get(t.get("role", ""), []) or [x["function"]["name"] for x in all_tools])
        capped = [x for x in all_tools if x["function"]["name"] in keep]
        pairs.append({"task": t.get("id"), "base": run_arm(endpoint, t, all_tools),
                      "cap": run_arm(endpoint, t, capped)})
    return {"pairs": pairs, "stats": paired_stats(pairs)}


def _fixture(root: Path, n: int = 210) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "t.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"role": "frontdoor",
                                "tools_called": ["read_file"] if i % 10 == 0 else []}) + "\n")
        for i in range(5):
            f.write(json.dumps({"role": "toolrunner", "tools_called": ["bash"]}) + "\n")


def dry_run() -> dict:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "tool_surface"
        _fixture(root)
        agg = aggregate(load_traces(root))
        y = render_yaml(agg)
    fd = agg["roles"]["frontdoor"]
    assert fd["sufficient"] and fd["allowlist"] == ["read_file"], fd
    assert not agg["roles"]["toolrunner"]["sufficient"]
    assert "frontdoor:" in y and "toolrunner" not in y
    ps = paired_stats([{"base": {"prompt_tokens": 100, "correct": 1, "tool_ok": 1},
                        "cap": {"prompt_tokens": 60, "correct": 1, "tool_ok": 1}}])
    assert ps["prompt_token_delta"] == -40
    return {"dry_run": "PASS", "frontdoor_turns": fd["turns"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--traces", default="/workspace/repos/epyc-orchestrator/logs/tool_surface")
    ap.add_argument("--allowlist-out",
                    default="data/c26-campaign-20261130/UFH14-TOOLS-1-allowlist.proposed.yaml")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8070/v1/chat/completions")
    ap.add_argument("--tasks", help="JSON file: [{id, role, messages, expected_tool}]")
    ap.add_argument("--tools", help="JSON file: OpenAI tools list")
    ap.add_argument("--report-out", default="data/c26-campaign-20261130/UFH14-TOOLS-1-AB-RESULT.json")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(json.dumps(dry_run()))
        return 0
    agg = aggregate(load_traces(Path(a.traces)))
    Path(a.allowlist_out).write_text(render_yaml(agg))
    print(json.dumps({k: {"turns": v["turns"], "sufficient": v["sufficient"]}
                      for k, v in agg["roles"].items()}))
    if not a.ab:
        return 0
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        print("REFUSED: live A/B requires WINDOW_CONFIRMED=1", file=sys.stderr)
        return 2
    if not (a.tasks and a.tools):
        print("--tasks and --tools required for --ab", file=sys.stderr)
        return 2
    allow = {r: d["allowlist"] for r, d in agg["roles"].items() if d["sufficient"]}
    res = run_ab(a.endpoint, json.loads(Path(a.tasks).read_text()),
                 json.loads(Path(a.tools).read_text()), allow)
    Path(a.report_out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["stats"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
