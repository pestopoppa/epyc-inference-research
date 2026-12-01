#!/usr/bin/env python3
"""CM-2: offline schema-index benchmark for progressive tool discovery + live A/B harness guard.

Compares prompt tokens of the full catalog (list_tools with schemas) against
search_tools(names) + describe_tool(on demand). Tokens approximated as chars/4.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

OUT_DEFAULT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/CM-2-PREP.json"
VERBS = ["read", "write", "search", "list", "fetch", "delete", "summarize", "classify", "query", "render"]
NOUNS = ["file", "web", "repo", "ticket", "memory", "image", "table", "metric", "log", "schema",
         "email", "calendar", "build", "test", "document"]


def toks(s: str) -> int:
    return max(1, math.ceil(len(s) / 4))


def synthetic_catalog(n: int = 60) -> list[dict]:
    tools = []
    for i in range(n):
        v, nn = VERBS[i % len(VERBS)], NOUNS[(i * 7 + i // len(VERBS)) % len(NOUNS)]
        tools.append({"name": f"{v}_{nn}_{i}", "description": f"{v.capitalize()} a {nn} item and return the result for tool {i}.",
                      "parameters": {"type": "object", "required": ["target"], "properties": {
                          "target": {"type": "string", "description": f"The {nn} identifier to {v}."},
                          "limit": {"type": "integer", "description": "Maximum number of results."},
                          "options": {"type": "object", "description": "Extra optional flags."}}}})
    return tools


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def search_names(tools: list[dict], query: str, k: int = 8) -> list[str]:
    q = _words(query)
    scored = [(len(q & _words(t["name"] + " " + t["description"])), t["name"]) for t in tools]
    return [n for s, n in sorted(scored, key=lambda x: (-x[0], x[1]))[:k] if s > 0]


def benchmark(tools: list[dict], queries: list[tuple[str, str]], k: int = 8, describe_n: int = 1) -> dict:
    full = toks(json.dumps(tools))
    rows, hit = [], 0
    for q, expected in queries:
        names = search_names(tools, q, k)
        ok = expected in names
        hit += ok
        by = {t["name"]: t for t in tools}
        cost = toks(q) + toks(json.dumps(names)) + sum(toks(json.dumps(by[expected])) for _ in range(describe_n) if ok)
        rows.append({"query": q, "expected": expected, "found": ok, "progressive_tokens": cost})
    avg = sum(r["progressive_tokens"] for r in rows) / len(rows)
    return {"n_tools": len(tools), "full_catalog_tokens": full, "avg_progressive_tokens": round(avg, 1),
            "token_savings_pct": round(100 * (1 - avg / full), 2), "recall_at_k": hit / len(rows), "k": k, "rows": rows}


def default_queries(tools: list[dict]) -> list[tuple[str, str]]:
    out = []
    for t in tools[::6]:
        out.append((t["description"].split(" and ")[0], t["name"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-tools", type=int, default=60)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args(argv)
    tools = synthetic_catalog(args.n_tools)
    res = benchmark(tools, default_queries(tools))
    report = {"id": "CM-2-PREP", "dry_run": args.dry_run, "flag": "ORCHESTRATOR_REPL_TOOL_SEARCH",
              "offline": res, "live_rows": ["codemode-cm-27b-gpu-20261119", "codemode-cm-35b-gpu-20261119"],
              "live_blocked_on": "S4", "live_executed": False}
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"dry-run OK: savings {res['token_savings_pct']}% recall@{res['k']} {res['recall_at_k']:.2f} -> {args.out}")
        return 0
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        raise SystemExit("REFUSED: live A/B requires WINDOW_CONFIRMED=1")
    print("live guard passed; A/B must run via the orchestrator codemode_ab harness", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
