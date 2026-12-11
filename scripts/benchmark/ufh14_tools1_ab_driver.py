#!/usr/bin/env python3
"""UFH14-TOOLS-1 A/B driver: allowlist population + paired baseline-vs-capped evaluation.

Modes:
  --dry-run            offline fixture verification (no network), exit 0.
  (default) aggregate  populate allowlist YAML from logs/tool_surface traces (offline).
  --ab                 paired A/B against a live endpoint; requires WINDOW_CONFIRMED=1.
GO/DROP is power-gated: --aa-runs takes >= 2 identical-arm A/A files
({"arm": "base", "results": {task_id: pass_bool}}) over the same task ids as --tasks.
Without enough power for --mde the verdict is INSUFFICIENT_POWER (exit 3).
Never writes into the orchestrator repo; allowlist is emitted to --allowlist-out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import urllib.request
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

MIN_TURNS = 200
MIN_SHARE = 0.02
ALPHA = 0.05
TARGET_POWER = 0.80
N_ROUND = 10  # required n is the exact minimum rounded UP to this (conservative)
MAX_N = 20000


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


def aa_discordance(runs: list[dict]) -> dict:
    """Empirical d: mean over run pairs of the share of tasks whose pass/fail differs."""
    if len(runs) < 2:
        raise ValueError(f"A/A calibration needs >= 2 identical-arm runs, got {len(runs)}")
    arms = {r.get("arm") for r in runs}
    if len(arms) != 1 or None in arms:
        raise ValueError(f"A/A runs must all carry the same 'arm' label, got {sorted(map(str, arms))}")
    results = [{str(k): v for k, v in r["results"].items()} for r in runs]
    ids = set(results[0])
    if not ids or any(set(r) != ids for r in results[1:]):
        raise ValueError("A/A runs must cover the same non-empty set of task ids")
    if any(v not in (0, 1) for r in results for v in r.values()):
        raise ValueError("A/A results must be pass/fail (0/1 or bool)")
    diffs = [sum(a[t] != b[t] for t in ids) / len(ids) for a, b in combinations(results, 2)]
    return {"d": sum(diffs) / len(diffs), "runs": len(runs), "tasks": len(ids),
            "flipped_any": sum(len({r[t] for r in results}) > 1 for t in ids),
            "task_ids": sorted(ids)}


@lru_cache(maxsize=None)
def _crit(m: int, alpha: float = ALPHA) -> int:
    """Largest k with two-sided exact binomial p = 2*P(X<=k | m, 0.5) <= alpha, else -1."""
    limit = Fraction(str(alpha)) * 2**m / 2
    total, k = 0, -1
    for i in range(m + 1):
        total += math.comb(m, i)
        if total > limit:
            break
        k = i
    return k


def _pmf(i: int, n: int, p: float) -> float:
    if p >= 1:
        return float(i == n)
    return math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                    + i * math.log(p) + (n - i) * math.log1p(-p))


@lru_cache(maxsize=None)
def _reject_prob(m: int, q: float, alpha: float) -> float:
    k = _crit(m, alpha)
    if k < 0:
        return 0.0
    return sum(_pmf(i, m, q) for i in range(m + 1) if i <= k or i >= m - k)


def mcnemar_power(n: int, d: float, mde: float, alpha: float = ALPHA) -> float:
    """Unconditional power of the two-sided exact McNemar test.

    Discordant count m ~ Bin(n, d); each discordant pair favours one arm with prob
    (d + mde) / 2d. A net accuracy gap of mde forces discordance >= mde, so d is
    floored at mde.
    """
    if not (0 <= d <= 1 and 0 < mde <= 1):
        raise ValueError(f"need 0 <= d <= 1 and 0 < mde <= 1, got d={d}, mde={mde}")
    d = max(d, mde)
    q = min(1.0, (d + mde) / (2 * d))
    mean, half = n * d, 10 * math.sqrt(n * d * (1 - d)) + 10
    lo, hi = max(0, int(mean - half)), min(n, math.ceil(mean + half))
    return sum(_pmf(m, n, d) * _reject_prob(m, q, alpha) for m in range(lo, hi + 1))


@lru_cache(maxsize=None)
def exact_n_min(d: float, mde: float, alpha: float = ALPHA,
                power: float = TARGET_POWER) -> int | None:
    """Smallest n reaching the target power; None if it exceeds MAX_N."""
    hi = 1
    while mcnemar_power(hi, d, mde, alpha) < power:
        if hi >= MAX_N:
            return None
        hi = min(hi * 2, MAX_N)
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mcnemar_power(mid, d, mde, alpha) >= power:
            hi = mid
        else:
            lo = mid
    while hi > 1 and mcnemar_power(hi - 1, d, mde, alpha) >= power:
        hi -= 1  # exact power is sawtoothed
    return hi


def required_n(d: float, mde: float) -> int | None:
    n = exact_n_min(d, mde)
    return None if n is None else math.ceil(n / N_ROUND) * N_ROUND


def gate_verdict(pairs: list[dict], aa_runs: list[dict], mde: float) -> dict:
    """GO/DROP only when adequately powered; otherwise INSUFFICIENT_POWER.

    DROP if the capped arm is significantly worse (exact McNemar), loses >= mde
    accuracy, or saves no prompt tokens; else GO.
    """
    ids = [str(p.get("task")) for p in pairs]
    out = {"verdict": "INSUFFICIENT_POWER", "status": "UNDERPOWERED", "n": len(set(ids)),
           "d": None, "mde": mde, "n_min": None, "n_min_exact": None}
    try:
        cal = aa_discordance(aa_runs)
        if len(ids) != len(set(ids)) or set(ids) != set(cal["task_ids"]):
            raise ValueError("A/B task ids must be unique and match the A/A task ids")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return {**out, "reason": f"A/A calibration missing or invalid: {e}"}
    out.update(d=cal["d"], aa_runs=cal["runs"], n_min=required_n(cal["d"], mde),
               n_min_exact=exact_n_min(cal["d"], mde))
    if out["n_min"] is None or out["n"] < out["n_min"]:
        return {**out, "reason": f"n={out['n']} < required n_min={out['n_min']}"}
    lost = sum(p["base"]["correct"] and not p["cap"]["correct"] for p in pairs)
    won = sum(p["cap"]["correct"] and not p["base"]["correct"] for p in pairs)
    m = lost + won
    significant = m > 0 and min(lost, won) <= _crit(m)
    stats = paired_stats(pairs)
    drop = ((significant and lost > won) or (lost - won) / len(pairs) >= mde - 1e-12
            or stats["prompt_token_delta"] >= 0)
    return {**out, "status": "POWERED", "verdict": "DROP" if drop else "GO",
            "lost": lost, "won": won}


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
    ap.add_argument("--aa-runs", nargs="+", default=[], help="identical-arm A/A result files")
    ap.add_argument("--mde", type=float, default=0.05, help="target accuracy MDE (fraction)")
    a = ap.parse_args(argv)
    if not 0 < a.mde <= 1:
        ap.error("--mde must be in (0, 1]")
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
    paths = {Path(f).resolve() for f in a.aa_runs}
    if len(paths) != len(a.aa_runs):
        ap.error("--aa-runs lists the same file twice")
    aa_runs = [json.loads(Path(f).read_text()) for f in a.aa_runs]
    res = run_ab(a.endpoint, json.loads(Path(a.tasks).read_text()),
                 json.loads(Path(a.tools).read_text()), allow)
    res["gate"] = gate_verdict(res["pairs"], aa_runs, a.mde)
    Path(a.report_out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["stats"]))
    print(json.dumps(res["gate"]))
    return 0 if res["gate"]["status"] == "POWERED" else 3


if __name__ == "__main__":
    sys.exit(main())
