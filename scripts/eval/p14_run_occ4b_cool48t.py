#!/usr/bin/env python3
"""Run the OCC-4B Part A trace-navigation screen on the Cool-48T lane."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from eval_occ4b_qwen4_dsh_local import (  # noqa: E402
    _ID_RE,
    build_suite,
    common_success,
    guard_model_id,
    paired_stats,
    promote_occ,
    token_efficiency,
    validate_tool_call,
)

SERVER = Path(
    "/mnt/raid0/llm/kernels/builds/cpu-20261229-05e7969ab-v14.2.2/bin/llama-server"
)
MAX_TEMP = 75.0
MAX_TURNS = 6
PARAMETERS = {
    "temperature": 0,
    "seed": 42,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": False},
}
TOOL_PARAMETERS = {
    "ms.search": {"query": {"type": "string", "minLength": 1}, "top_k": {"type": "integer"}},
    "ms.expand": {"doc_id": {"type": "string", "minLength": 1}},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": TOOL_PARAMETERS[name],
                "required": [next(iter(TOOL_PARAMETERS[name]))],
                "additionalProperties": False,
            },
        },
    }
    for name, description in (
        ("ms.search", "Find the entry trace among three hits for the query."),
        ("ms.expand", "Read a trace document to find its next hop or terminal fact."),
    )
]


def execute_tool(case, name, args):
    chain = case["gold_path"]
    if name == "ms.search":
        case_id = case["id"]
        hits = [{"doc_id": chain[0], "snippet": f"entry trace for {case_id}"}]
        hits.extend(
            {"doc_id": f"distractor-{case_id}-{suffix}", "snippet": "unrelated log"}
            for suffix in ("a", "b")
        )
        return {"hits": sorted(hits, key=lambda hit: hashlib.sha256(
            hit["doc_id"].encode()
        ).digest())}

    doc_id = args["doc_id"]
    if doc_id not in chain:
        return {"doc_id": doc_id, "error": "not_found"}
    index = chain.index(doc_id)
    content = (
        f"next_hop: {chain[index + 1]}" if index + 1 < len(chain)
        else f"TERMINAL_FACT: {case['answer']}"
    )
    return {"doc_id": doc_id, "content": content}


def inspect_call(raw, seen_ids):
    strict, reason = validate_tool_call(raw, seen_ids=seen_ids)
    call = raw if isinstance(raw, dict) else {}
    raw_id = call.get("id")
    fn = call.get("function")
    fn = fn if isinstance(fn, dict) else {}
    name, args = fn.get("name"), fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    properties = TOOL_PARAMETERS.get(name, {}) if isinstance(name, str) else {}
    required = next(iter(properties), "")
    schema_valid = (
        bool(properties)
        and isinstance(args, dict)
        and isinstance(args.get(required), str)
        and bool(args[required])
        and not (set(args) - properties.keys())
        and ("top_k" not in args or type(args["top_k"]) is int)
    )
    return {
        "id": raw_id,
        "id_matches_re": isinstance(raw_id, str) and bool(_ID_RE.match(raw_id)),
        "name": name,
        "strict_conformance_ok": strict,
        "strict_reason": reason,
        "schema_valid_ok": schema_valid,
    }, args


def request_json(url, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run_case(url, model, case):
    messages = [
        {"role": "system", "content": (
            "Search for the requested trace, then expand the entry and follow each next_hop. "
            "Return the exact value of TERMINAL_FACT as your final answer."
        )},
        {"role": "user", "content": case["query"]},
    ]
    seen_ids, replay_ids = set(), set()
    calls = []
    tokens = prompt_tokens = 0
    decode_ms = 0.0
    has_decode_timing = True
    final_text = ""
    start = time.perf_counter()
    for _ in range(MAX_TURNS):
        response = request_json(
            f"{url}/v1/chat/completions",
            {"model": model, "messages": messages, "tools": TOOLS, **PARAMETERS},
        )
        usage = response["usage"]
        completion_tokens = usage["completion_tokens"]
        tokens += completion_tokens
        prompt_tokens += usage["prompt_tokens"]
        if completion_tokens:
            predicted_ms = (response.get("timings") or {}).get("predicted_ms")
            if predicted_ms is None or predicted_ms <= 0:
                has_decode_timing = False
            else:
                decode_ms += predicted_ms
        message = response["choices"][0]["message"]
        pending = message.get("tool_calls") or []
        if not pending:
            final_text = message.get("content") or ""
            break

        assistant_calls, tool_messages = [], []
        for raw in pending:
            audit, args = inspect_call(raw, seen_ids)
            calls.append(audit)
            name, replay_id = audit["name"], audit["id"]
            if not isinstance(replay_id, str) or not replay_id or replay_id in replay_ids:
                replay_id = f"call_replay{len(calls):06d}"
                while replay_id in replay_ids:
                    replay_id += "x"
            replay_ids.add(replay_id)
            if audit["schema_valid_ok"]:
                result = execute_tool(case, name, args)
            else:
                result = {"error": "invalid_tool_call"}
            assistant_calls.append({
                "id": replay_id,
                "type": "function",
                "function": {
                    "name": name if isinstance(name, str) and name else "invalid_tool",
                    "arguments": json.dumps(args),
                },
            })
            tool_messages.append({
                "role": "tool", "tool_call_id": replay_id, "content": json.dumps(result)
            })
        messages.append({
            "role": "assistant", "content": message.get("content"), "tool_calls": assistant_calls
        })
        messages.extend(tool_messages)
    return {
        "id": case["id"],
        "ok": case["answer"] in final_text,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "wall_s": time.perf_counter() - start,
        "decode_tps": 1000 * tokens / decode_ms if has_decode_timing and decode_ms else None,
        "tool_calls": calls,
        "strict_conformance_ok": all(call["strict_conformance_ok"] for call in calls),
        "schema_valid_ok": all(call["schema_valid_ok"] for call in calls),
    }


def k10temp():
    readings = [
        int(sensor.read_text()) / 1000
        for hwmon in Path("/sys/class/hwmon").glob("hwmon*")
        if (hwmon / "name").read_text().strip() == "k10temp"
        for sensor in hwmon.glob("temp*_input")
    ]
    if not readings:
        raise RuntimeError("No k10temp sensor readings available")
    return max(readings)


def wait_for_health(url, proc=None, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {proc.returncode}")
        try:
            if request_json(f"{url}/health", timeout=2).get("status") == "ok":
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}/health")


@contextmanager
def endpoint(name, model_path, port, url):
    if url:
        yield url.rstrip("/")
        return
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            "numactl", "--cpunodebind=2,3", "--interleave=2,3",
            "taskset", "-c", "48-95", str(SERVER), "-m", model_path,
            "--alias", name, "--host", "127.0.0.1", "--port", str(port),
            "-t", "48", "-c", "8192", "--flash-attn", "on", "--no-mmap", "--jinja",
            "--reasoning-budget", "0",
        ],
        env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
        stdout=sys.stderr,
    )
    try:
        wait_for_health(url, proc)
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def arm_metrics(cases):
    attempts = cases["dev"] + cases["heldout"]
    rates = [row["decode_tps"] for row in attempts if row["decode_tps"] is not None]
    return {
        "heldout_ok": [row["ok"] for row in cases["heldout"]],
        "conformance": sum(row["strict_conformance_ok"] for row in attempts) / len(attempts),
        "search_calls": sum(
            call["name"] == "ms.search" and call["schema_valid_ok"]
            for row in attempts for call in row["tool_calls"]
        ),
        "toks": sum(rates) / len(rates) if len(rates) == len(attempts) else None,
    }


def read_arms(parser, args):
    try:
        if args.arms_json:
            if args.arm or args.model_path:
                raise ValueError("--arms-json cannot be combined with --arm or --model-path")
            source = args.arms_json.lstrip()
            data = json.loads(source if source.startswith(("{", "[")) else Path(source).read_text())
            if isinstance(data, dict):
                pairs = list(data.items())
            elif isinstance(data, list):
                pairs = [(row["name"], row["model_path"]) for row in data]
            else:
                raise ValueError("--arms-json requires an object or array")
        elif len(args.arm) == 1 and args.model_path:
            pairs = [(args.arm[0], args.model_path)]
        elif args.arm and not args.model_path:
            pairs = [tuple(arm.split("=", 1)) for arm in args.arm]
        else:
            raise ValueError("specify --arm NAME --model-path PATH, --arm NAME=PATH, or --arms-json")
        arms = {}
        for name, path in pairs:
            if not isinstance(name, str) or not isinstance(path, str) or not name or not path:
                raise ValueError("each arm needs a nonempty name and model path")
            if name in arms:
                raise ValueError(f"duplicate arm {name!r}")
            guard_model_id(name)
            arms[name] = guard_model_id(path)
        if not arms:
            raise ValueError("no arms supplied")
        return arms
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", default=[], metavar="NAME[=PATH]")
    parser.add_argument("--model-path")
    parser.add_argument("--arms-json", help="JSON file or inline JSON mapping names to model paths")
    parser.add_argument("--port", type=int, default=18401)
    parser.add_argument("--url", help="Existing server base URL, with arm name used as model ID")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    arms = read_arms(parser, args)
    suite = build_suite()
    results = {}
    thermal_ok = True
    for name, path in arms.items():
        before = k10temp()
        if before > MAX_TEMP:
            results[name] = {"model_path": path, "k10temp_before_c": before, "thermal_ok": False}
            thermal_ok = False
            break
        with endpoint(name, path, args.port, args.url) as url:
            cases = {
                split: [run_case(url, name, case) for case in rows]
                for split, rows in suite.items()
            }
        after = k10temp()
        thermal_ok = after <= MAX_TEMP
        results[name] = {
            "model_path": path,
            "k10temp_before_c": before,
            "k10temp_after_c": after,
            "thermal_ok": thermal_ok,
            "cases": cases,
            "metrics": arm_metrics(cases),
            "token_efficiency": {split: token_efficiency(rows) for split, rows in cases.items()},
        }
        if not thermal_ok:
            break

    completed = {name: row for name, row in results.items() if "cases" in row}
    reference = next(
        (name for name in completed if name.lower() == "occ-4b-q8_0"
         or Path(arms[name]).name.lower() == "occ-4b-q8_0.gguf"),
        next(iter(completed), None),
    )
    comparisons = []
    for a, b in itertools.combinations(completed, 2):
        splits = {}
        for split, a_rows in completed[a]["cases"].items():
            b_rows = completed[b]["cases"][split]
            splits[split] = {
                "paired": paired_stats([row["ok"] for row in a_rows], [row["ok"] for row in b_rows]),
                "common_success": common_success(a_rows, b_rows),
            }
        comparisons.append({"a": a, "b": b, "splits": splits})
    promotions = {}
    if reference is not None and thermal_ok:
        ref = completed[reference]["metrics"]
        for name, row in completed.items():
            if name != reference:
                cand = row["metrics"]
                timing_available = ref["toks"] is not None and cand["toks"] is not None
                gate = promote_occ(
                    {**ref, "toks": ref["toks"] if timing_available else 0},
                    {**cand, "toks": cand["toks"] if timing_available else 0},
                    ref["search_calls"],
                    cand["search_calls"],
                )
                if not timing_available:
                    gate["verdict"] = "HOLD"
                    gate["reasons"].append("decode_timing_unavailable")
                promotions[name] = gate

    receipt = {
        "task": "EVAL-OCC4B-AND-QWEN4-DSH-GGUF-LOCAL-1",
        "part": "A",
        "parameters": {**PARAMETERS, "max_turns": MAX_TURNS},
        "thermal_limit_c": MAX_TEMP,
        "thermal_ok": thermal_ok,
        "reference_arm": reference,
        "arms": results,
        "comparisons": comparisons,
        "promote_occ": promotions,
    }
    args.out.write_text(json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n")
    return 0 if thermal_ok else 1


if __name__ == "__main__":
    sys.exit(main())
