"""CLI: gold-check a T4 JSONL offline, or evaluate a live endpoint."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .oracles import evaluate_task, validate_gold_3x
from .schema import (VALID_SPLITS, compute_manifest, filter_by_split, load_jsonl,
                     summarize_results, validate_task)


def render_task_prompt(task: dict) -> str:
    """Render self-contained prompt + frozen context for live endpoint evaluation."""
    prompt = task["prompt"]
    ctx = task.get("context") or {}
    if not ctx:
        return prompt
    parts = [prompt, "\n--- CONTEXT ---"]
    for k, v in ctx.items():
        if isinstance(v, str):
            if v not in prompt:
                parts.append(f"\n[{k}]\n{v}")
        else:
            parts.append(f"\n[{k}]\n{json.dumps(v, indent=2, sort_keys=True)}")
    return "\n".join(parts)


def query_endpoint(endpoint: str, prompt: str, timeout: float = 600.0) -> str:
    body = json.dumps({"prompt": prompt, "message": prompt, "real_mode": True}).encode()
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        obj = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(obj, dict):
        for k in ("content", "answer", "response", "text", "output"):
            if isinstance(obj.get(k), str):
                return obj[k]
    return raw


def run(dataset: Path, *, gold_check: bool, endpoint: str | None, limit: int | None,
        split: str = "all", concurrency: int = 1) -> dict:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    all_tasks = load_jsonl(dataset)
    tasks = filter_by_split(all_tasks, split)
    if limit:
        tasks = tasks[:limit]
    def evaluate(t: dict) -> dict:
        errs = validate_task(t)
        row = {"task_id": t.get("task_id"), "archetype": t.get("archetype"), "schema_errors": errs}
        if gold_check:
            g = validate_gold_3x(t) if not errs else {"valid": False, "passes": 0, "runs": 3, "details": {}}
            row.update(valid=g["valid"], passes=g["passes"], runs=g["runs"], details=g["details"])
        else:
            try:
                ans = query_endpoint(endpoint, render_task_prompt(t))
                r = evaluate_task(t, ans)
            except Exception as e:  # noqa: BLE001
                r = {"passed": False, "score": 0.0, "reason": f"endpoint error: {e}", "details": {}}
            row.update(passed=r["passed"], score=r["score"], reason=r["reason"])
        return row

    if not gold_check and concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            rows = list(executor.map(evaluate, tasks))
    else:
        rows = [evaluate(t) for t in tasks]
    key = "valid" if gold_check else "passed"
    n_ok = sum(1 for r in rows if r.get(key))
    return {
        "mode": "gold_check" if gold_check else "live",
        "split": split,
        **summarize_results(rows, all_tasks),
        "endpoint": endpoint,
        "n_tasks": len(rows),
        "n_ok": n_ok,
        "all_ok": n_ok == len(rows),
        "manifest": compute_manifest(tasks, dataset),
        "results": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gold-check", action="store_true")
    mode.add_argument("--endpoint")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", choices=VALID_SPLITS, default="all")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    receipt = run(a.dataset, gold_check=a.gold_check, endpoint=a.endpoint, limit=a.limit,
                  split=a.split, concurrency=a.concurrency)
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if a.out:
        a.out.write_text(text + "\n")
    print(f"{receipt['mode']}: {receipt['n_ok']}/{receipt['n_tasks']} ok")
    return 0 if receipt["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
