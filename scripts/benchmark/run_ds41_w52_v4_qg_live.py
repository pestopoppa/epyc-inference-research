#!/usr/bin/env python3
"""Run V4 20-prompt quality-gate logprobs capture against an already-running :8074 server."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/mnt/raid0/llm/epyc-inference-research/scripts/benchmark")
import v4_quality_gate_runner as qgr  # noqa: E402

DEFAULT_YAML = Path("/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/v1/deepseek-v4-quality-gate.yaml")
DEFAULT_MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
DEFAULT_BIN = "/mnt/raid0/llm/kernels/builds/cpu-20261228-3c53936fc-v14.1/bin/llama-server"


def post_native_completion(port: int, prompt: str, n_tokens: int, seed: int = 1) -> dict:
    body = json.dumps({
        "prompt": prompt,
        "n_predict": n_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": seed,
        "n_probs": 5,
        "post_sampling_probs": False,
        "return_tokens": True,
        "stream": False,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def extract_native_logprobs(data: dict, n_tokens: int) -> dict:
    probs = (data.get("completion_probabilities") or [])[:n_tokens]
    token_ids = [int(p["id"]) for p in probs]
    tokens_text = [str(p.get("token", "")) for p in probs]
    logprobs = [float(p["logprob"]) for p in probs]
    stop_type = data.get("stop_type") or ("length" if data.get("stopped_limit") else "stop")
    return {
        "token_ids": token_ids,
        "tokens_text": tokens_text,
        "logprobs": logprobs,
        "token_count": len(logprobs),
        "finish_reason": str(stop_type),
        "raw_text": str(data.get("content", "")),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8074)
    p.add_argument("--n-tokens", type=int, default=64)
    p.add_argument("--prompts-yaml", type=Path, default=DEFAULT_YAML)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--binary", default=DEFAULT_BIN)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)

    prompts = qgr.parse_yaml_prompts(args.prompts_yaml)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    results = {
        "model_path": args.model,
        "binary": args.binary,
        "port": args.port,
        "n_tokens_requested": args.n_tokens,
        "n_prompts": len(prompts),
        "seed": 1,
        "temperature": 0,
        "top_k": 1,
        "prompts": [],
    }
    for i, obj in enumerate(prompts, 1):
        pid = obj["id"]
        text = obj["text"].rstrip()
        resp = post_native_completion(args.port, text, args.n_tokens, seed=1)
        lp = extract_native_logprobs(resp, args.n_tokens)
        results["prompts"].append({
            "id": pid,
            "category": obj["category"],
            "prompt": text,
            **lp,
        })
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if i % 5 == 0 or i == len(prompts):
            print(f"QG {i}/{len(prompts)} elapsed_s={time.monotonic() - t0:.1f}", file=sys.stderr, flush=True)
    print(f"DONE {len(prompts)} prompts in {time.monotonic() - t0:.1f}s -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
