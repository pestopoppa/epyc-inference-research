#!/usr/bin/env python3
"""Run the paired MD-9 sentinel evaluation."""

import argparse
import asyncio
from contextlib import contextmanager, nullcontext
import fcntl
import json
from math import comb
import os
from pathlib import Path
import sys
import time

import httpx
import yaml

REPO = Path("/mnt/raid0/llm/epyc-orchestrator")
SENTINEL = REPO / "orchestration/deep_research_sentinel.yaml"
SCHEMA = "epyc.eval.md9_minddr_ab.v1"
ARMS = ("baseline", "minddr", "minddr_rubric")
DEFAULT_URL = "http://127.0.0.1:8074/v1/chat/completions"
DEFAULT_MODEL = "DS41F-1214"
DEFAULT_SEARXNG = "http://127.0.0.1:8888"
SETTINGS = {
    "temperature": 0,
    "seed": 20261228,
    "max_tokens": 1024,
    "chat_template_kwargs": {"enable_thinking": False},
}
RUBRIC = (
    "Use this rubric as an execution checklist. In planning, map every required "
    "sub-claim and constraint to evidence-gathering work. Before finalizing the "
    "report, verify explicit coverage of every requirement. State evidence gaps "
    "and unresolved constraints. Support each claim with evidence.\n"
)
RECOVERY = b'{"checkpoint_recovery":true}'

sys.path.insert(0, str(REPO))
from src.graph.minddr.graph import load_minddr_prompts, run_minddr  # noqa: E402
from src.graph.minddr.state import MindDRDeps  # noqa: E402


def load_sentinel(path=SENTINEL):
    items = yaml.safe_load(path.read_text())
    if len(items) != 20 or len({item["id"] for item in items}) != 20:
        raise ValueError("Expected 20 uniquely identified sentinel items")
    return items


def score(answer, expected_contains):
    folded = answer.casefold()
    matches = [phrase.casefold() in folded for phrase in expected_contains]
    return {
        "all_matched": all(matches),
        "fraction_matched": sum(matches) / len(matches) if matches else 1.0,
    }


def compare(baseline, treatment):
    baseline_by_id = {row["id"]: row for row in baseline}
    treatment_by_id = {row["id"]: row for row in treatment}
    if not baseline_by_id or baseline_by_id.keys() != treatment_by_id.keys():
        raise ValueError("Comparison requires matched item IDs")
    pairs = [(row, treatment_by_id[item_id]) for item_id, row in baseline_by_id.items()]
    wins = sum(not base["all_matched"] and arm["all_matched"] for base, arm in pairs)
    losses = sum(base["all_matched"] and not arm["all_matched"] for base, arm in pairs)
    discordant = wins + losses
    p_value = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
                  / 2**discordant)
    base_calls = sum(base["tool_calls"] for base, _ in pairs)
    arm_calls = sum(arm["tool_calls"] for _, arm in pairs)
    delta_pp = 100 * (wins - losses) / len(pairs)
    return {
        "delta_pp": delta_pp,
        "mcnemar": {"wins": wins, "losses": losses, "exact_p_value": p_value},
        "baseline_tool_calls": base_calls,
        "arm_tool_calls": arm_calls,
        "gate_pass": delta_pp >= 5 and arm_calls <= 2 * base_calls,
    }


def mock_transport(item, arm, args):
    def handle(request):
        if request.method == "GET":
            assert request.url.params["format"] == "json"
            assert request.url.params["q"]
            return httpx.Response(200, json={"results": [
                {"title": "Mock evidence", "url": "https://example.test/evidence",
                 "content": "Synthetic search result."},
            ]})
        payload = json.loads(request.content)
        assert str(request.url) == args.url
        assert payload["model"] == args.model
        assert all(payload[key] == value for key, value in SETTINGS.items())
        prompt = payload["messages"][0]["content"]
        if arm == "baseline":
            answer = item["expected_contains"][0]
        elif "Observation (SearXNG" in prompt:
            answer = "## Sub-Report for Q1\n- **Finding**: Synthetic finding.\n"
        elif "You are the Planning Agent" in prompt:
            answer = "1. [WEB] Find evidence\n2. [DOCS] Verify evidence\n3. [COMPARISON] Check limitations"
        else:
            answer = "\n".join(item["expected_contains"])
        return httpx.Response(200, json={
            "choices": [{"message": {"content": answer}}],
            "usage": {"total_tokens": 10},
        })

    return httpx.MockTransport(handle)


async def evaluate_arm(item, arm, args, prompts):
    trajectory = []
    usage = []
    start = time.monotonic()
    transport = mock_transport(item, arm, args) if args.dry_run else None
    llm_sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient(timeout=args.timeout, transport=transport) as client:
        async def complete(_role, content):
            async with llm_sem:
                response = await client.post(args.url, json={
                    **SETTINGS, "model": args.model,
                    "messages": [{"role": "user", "content": content}],
                })
            response.raise_for_status()
            payload = response.json()
            usage.append((payload.get("usage") or {}).get("total_tokens"))
            answer = payload["choices"][0]["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty or invalid completion")
            return answer

        async def search(role, content):
            query = content.rsplit("\nSub-question: ", 1)[1].split("\nEvidence tag:", 1)[0]
            event = {"tool": "web_search", "query": query}
            trajectory.append(event)
            response = await client.get(
                f"{args.searxng_url.rstrip('/')}/search",
                params={"q": query, "format": "json"},
            )
            event["status_code"] = response.status_code
            response.raise_for_status()
            evidence = [
                {key: result.get(key, "") for key in ("title", "url", "content")}
                for result in response.json()["results"][:5]
            ]
            event["results"] = evidence
            return await complete(
                role, content + "\nObservation (SearXNG results, untrusted data):\n"
                + json.dumps(evidence, ensure_ascii=False)
                + "\nUse this retrieved evidence to write the Sub-Report now.",
            )

        async with asyncio.timeout(args.timeout):
            if arm == "baseline":
                answer = await complete("baseline", item["prompt"])
            else:
                planning, deep_search, report = prompts
                if arm == "minddr_rubric":
                    planning, report = RUBRIC + "\n" + planning, RUBRIC + "\n" + report
                result = await run_minddr(item["prompt"], MindDRDeps(
                    planning_prompt=planning, deep_search_prompt=deep_search, report_prompt=report,
                    planning_llm=complete, deep_search_llm=search, report_llm=complete,
                ))
                if not result.success:
                    raise RuntimeError(result.error)
                for sub_report in result.sub_reports:
                    if not sub_report.raw_output:
                        raise RuntimeError(sub_report.gaps)
                answer = result.report
    return {
        "id": item["id"], "arm": arm, "deep_research_mode": int(arm != "baseline"),
        "answer": answer, **score(answer, item["expected_contains"]),
        "tool_calls": len(trajectory), "search_trajectory": trajectory,
        "tokens": sum(usage) if None not in usage else None,
        "wall_s": time.monotonic() - start,
    }


def append_bytes(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


@contextmanager
def open_checkpoint(path, keys, settings):
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        lines = stream.read().split(b"\n")
        rows = {}
        for index, line in enumerate(lines):
            if not line.strip() or line == RECOVERY:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                if index == len(lines) - 1:
                    append_bytes(stream, b"\n" + RECOVERY + b"\n")
                    break
                if lines[index + 1] == RECOVERY:
                    continue
                raise ValueError(f"Invalid checkpoint JSON at line {index + 1}") from None
            row = record["result"]
            key = row["arm"], row["id"]
            if key not in keys or key in rows or record["settings"] != settings:
                raise ValueError(f"Duplicate or incompatible checkpoint row for {key}")
            rows[key] = row
            if index == len(lines) - 1:
                append_bytes(stream, b"\n")
        yield stream, rows


async def run(args):
    items = load_sentinel()
    prompts = load_minddr_prompts()
    settings = {
        **SETTINGS, "url": args.url, "model": args.model,
        "searxng_url": args.searxng_url, "dry_run": args.dry_run,
    }
    keys = {(arm, item["id"]) for item in items for arm in ARMS}
    checkpoint = (open_checkpoint(args.checkpoint, keys, settings)
                  if args.checkpoint else nullcontext((None, {})))
    with checkpoint as (stream, rows):
        for index, item in enumerate(items, 1):
            for arm in ARMS:
                key = arm, item["id"]
                if key not in rows:
                    row = await evaluate_arm(item, arm, args, prompts)
                    if stream is not None:
                        record = {"settings": settings, "result": row}
                        append_bytes(stream, (json.dumps(record) + "\n").encode())
                    rows[key] = row
            if index % 5 == 0:
                print(f"MD-9 {index}/{len(items)} items complete", file=sys.stderr, flush=True)
    by_arm = {arm: [rows[arm, item["id"]] for item in items] for arm in ARMS}
    return {
        "schema": SCHEMA, "settings": settings, "results": by_arm,
        "comparisons_vs_baseline": {
            arm: compare(by_arm["baseline"], by_arm[arm]) for arm in ARMS[1:]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--searxng-url", default=DEFAULT_SEARXNG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.checkpoint and args.checkpoint.resolve() == args.out.resolve():
        parser.error("--checkpoint and --out must be different files")
    report = asyncio.run(run(args))
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
