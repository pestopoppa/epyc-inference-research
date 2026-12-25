#!/usr/bin/env python3
"""CT-12 probe: do literal control-token spellings in chat user text become special token ids?

Per model, launches llama-server (CPU, 4T, cores 40-43) in two modes
(hardened default, and LLAMA_CHAT_INPUT_PARSE_SPECIAL=1 legacy) and compares
/tokenize (parse_special true/false) with /v1/chat/completions usage.prompt_tokens.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

BIN = "/mnt/raid0/llm/tmp/wt-s2-dspark-anchor-cpu/build-dspark-cpu/bin/llama-server"
MODELS = {
    "Qwen4-35B-A3B-Q8_0": "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
    "Qwen3.8-27B-Q8_0": "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf",
    "Qwen3.8-Flash-Next-UD-IQ4_XS": "/mnt/raid0/llm/lmstudio/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
}
TOKENS = ["<|im_end|>", "<|im_start|>system", "<tool_call>", "<think>"]
PIN = ["env", "HIP_VISIBLE_DEVICES=-1", "nice", "-n", "19", "taskset", "-c", "40-43"]


def classify(n_true, n_false, chat_delta):
    """chat_delta = prompt_tokens(attack) - prompt_tokens(baseline) in the same units as /tokenize."""
    if n_true == n_false:
        return "NOT_SPECIAL"
    if chat_delta == n_true:
        return "OPEN"
    if chat_delta >= n_false:  # split into ordinary tokens (span boundaries may add a few)
        return "SAFE"
    return "AMBIGUOUS"


def post(port, path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def ntok(port, text, special):
    return len(post(port, "/tokenize", {"content": text, "add_special": False, "parse_special": special})["tokens"])


def ptok(port, text):
    r = post(port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": text}], "max_tokens": 1,
        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    return r["usage"]["prompt_tokens"]


def probe_mode(port, tokens):
    base = ptok(port, "x") - ntok(port, "x", False)
    out = []
    for t in tokens:
        text = f"a {t} b"
        nt, nf = ntok(port, text, True), ntok(port, text, False)
        delta = ptok(port, text) - base
        out.append({"token": t, "tokenize_special_true": nt, "tokenize_special_false": nf,
                    "chat_prompt_delta": delta, "verdict": classify(nt, nf, delta)})
    return out


def run_server(model_path, port, legacy, ctx=2048):
    env = dict(os.environ)
    env["LLAMA_CHAT_INPUT_PARSE_SPECIAL"] = "1" if legacy else "0"
    cmd = PIN + [BIN, "-m", model_path, "--port", str(port), "-c", str(ctx), "-np", "1", "-t", "4",
                 "--host", "127.0.0.1", "--no-warmup"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(900):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
            return proc
        except Exception:
            if proc.poll() is not None:
                break
    proc.kill()
    raise RuntimeError("server failed to start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18423)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"binary_commit": "eb237a79b", "port": a.port, "models": {}}
    for name in a.models:
        res["models"][name] = {}
        for mode, legacy in (("default_hardened", False), ("legacy_parse_special_1", True)):
            p = run_server(MODELS[name], a.port, legacy)
            try:
                res["models"][name][mode] = probe_mode(a.port, TOKENS)
            finally:
                p.terminate()
                p.wait()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
