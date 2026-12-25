#!/usr/bin/env python3
"""Run the Phase 2 paired planning probe against prestarted llama-server endpoints.

Pass --planning-dir pointing to scripts/experiments/planning_depth and --models
pointing to a JSON object keyed by the two exact model aliases in MODELS. Each value
contains endpoint (literal loopback HTTP /v1), hf_repo (org/name), hf_sha (full
40-hex revision), and quant. Start each server with its corresponding alias.
The manifest records operator-supplied weight pins; /v1/models checks the alias.
On a single GPU, use --arm for the first model, swap servers, then use --arm
for the second model with the same --models and --out to finalize the report.
--out is a run directory. Episodes execute serially in the declared model order.
"""
import argparse
import json
import random
import re
from pathlib import Path
from uuid import uuid4

from run_m12b_beam_colab import (
    checkpoint,
    digest,
    file_sha,
    import_from,
    publish,
    require_model,
)

MODELS = {"Qwen4-35B-A3B-Q4_K_M": "Q4_K_M", "Qwen3.8-27B-Q8_0": "Q8_0"}


def tool(name, fields, description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in fields},
                       "required": fields, "additionalProperties": False},
    }}


class OrderChain:
    """Each release reveals the ID of the next linked order, with fresh case state."""

    def __init__(self, orders):
        self.tools = [
            tool("inspect_order", ["order_id"], "Look up the release code for an order."),
            tool("release_order", ["order_id", "release_code"],
                 "Release an inspected order and reveal the next linked order if any."),
        ]
        self.orders = orders
        self.position = 0
        self.inspected = False

    def execute(self, calls):
        call, = calls
        name = call["function"]["name"]
        args = json.loads(call["function"]["arguments"])
        outcome = "rejected"
        result = {"error": "Order is unavailable or the release prerequisites were not met."}
        if self.position < len(self.orders):
            order_id, code = self.orders[self.position]
            if args["order_id"] == order_id:
                if name == "inspect_order":
                    self.inspected = True
                    outcome, result = "inspected", {"release_code": code}
                elif self.inspected and args["release_code"] == code:
                    self.position += 1
                    self.inspected = False
                    next_id = (self.orders[self.position][0]
                               if self.position < len(self.orders) else None)
                    outcome, result = "released", {"released": order_id, "next_order": next_id}
        return [{"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}], [
            {"tool": name, "call_id": call["id"], "outcome": outcome},
        ]

    def score(self, answer):
        return {"pass": self.position == len(self.orders), "released": self.position,
                "required": len(self.orders), "final_answer": answer}


def build_cases(repeats):
    cases = []
    for depth in (1, 2, 3, 4):
        for index in range(repeats):
            seed = 42000 + depth * 100 + index
            rng = random.Random(seed)
            orders = [(f"order-{i}-{rng.randrange(10**8):08d}", f"{rng.randrange(10**8):08d}")
                      for i in range(depth)]
            cases.append({"id": f"d{depth}-{index}", "depth": depth, "seed": seed,
                          "orders": [list(order) for order in orders]})
    return cases


def validate_models(models):
    if set(models) != set(MODELS):
        raise ValueError(f"--models must name exactly {list(MODELS)}")
    for model, quant in MODELS.items():
        pin = models[model]
        if (pin["quant"] != quant or not re.fullmatch(r"[\w.-]+/[\w.-]+", pin["hf_repo"])
                or not re.fullmatch(r"[0-9a-f]{40}", pin["hf_sha"])):
            raise ValueError(f"{model}: expected HF repo, full revision SHA and quant {quant}")


def run(args):
    models = json.loads(args.models.read_text())
    validate_models(models)
    if not 1 <= args.repeats <= 20 or not 1 <= args.timeout <= 3600:
        raise ValueError("use 1–20 repeats and an episode timeout of 1–3600 seconds")
    episode = import_from(args.planning_dir, "episode")
    native = import_from(args.planning_dir, "native")
    for pin in models.values():
        native.NativeCompletion(pin["endpoint"], None)  # Validate loopback before any request.
    cases = build_cases(args.repeats)
    manifest = {
        "schema": "wave4b.phase2.v1", "model_order": list(MODELS), "models": models,
        "source_sha256": {name: file_sha(args.planning_dir / name)
                          for name in ("episode.py", "native.py")},
        "runner_sha256": file_sha(Path(__file__)), "case_sha256": digest(cases),
        "depth_unit": "linked orders, two tool calls per order",
        "max_turns": 14, "max_tokens": 512, "timeout_s": args.timeout,
    }
    with checkpoint(args.out / "depth.jsonl", manifest) as (done, save):
        selected = args.arm
        if selected == next(reversed(MODELS)) and any(
            f"{next(iter(MODELS))}/{case['id']}" not in done for case in cases
        ):
            raise ValueError("complete the first model before starting the second")
        for model in MODELS:
            if selected and model != selected:
                continue
            pin = models[model]
            if any(f"{model}/{case['id']}" not in done for case in cases):
                require_model(pin["endpoint"], model)
            for case in cases:
                key = f"{model}/{case['id']}"
                if key in done:
                    continue
                environment = OrderChain(case["orders"])
                order = case["orders"][0][0]
                prompt = [{"role": "user", "content": (
                    f"Release {order} and every linked order. Inspect each order for its "
                    "release code. Use one tool per turn and follow the observed next_order "
                    "until it is null. Then report completion."
                )}]
                path = args.out / f"native-{model}-{case['id']}-{uuid4().hex}.jsonl"
                with native.DurableJournal(path, {"run": digest(manifest), "model": model,
                                                  "pin": pin, "case": case}) as journal:
                    transport = native.NativeCompletion(pin["endpoint"], journal)

                    def complete(request, timeout, transport=transport, model=model):
                        response = transport(request, timeout)
                        if not isinstance(response, dict) or response.get("model") != model:
                            raise ValueError(f"server response did not identify {model}")
                        return response

                    result = episode.run_episode(
                        complete, environment, prompt, journal, model=model, seed=case["seed"],
                        max_turns=manifest["max_turns"], max_tokens=manifest["max_tokens"],
                        timeout_s=args.timeout,
                    )
                    journal({"event": "episode_result", "result": result})
                save(key, {**result, "depth": case["depth"], "journal": path.name})
        if len(done) != len(MODELS) * len(cases):
            return {"manifest": manifest, "episodes_completed": len(done)}
        summary = {}
        for model in MODELS:
            cells = {}
            for depth in (1, 2, 3, 4):
                rows = [done[f"{model}/{case['id']}"] for case in cases if case["depth"] == depth]
                graded = [row for row in rows if row["status"] == "GRADED"]
                passed = sum(row["score"]["pass"] for row in graded)
                cells[str(depth)] = {"episodes": len(rows), "graded": len(graded),
                                     "unknown": len(rows) - len(graded), "passed": passed,
                                     "pass_rate": passed / len(rows),
                                     "graded_pass_rate": passed / len(graded) if graded else None}
            summary[model] = cells
        report = {"manifest": manifest, "cases": cases, "by_depth": summary, "episodes": done}
        publish(args.out / "PHASE2-DEPTH-PROBE.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--planning-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=MODELS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
