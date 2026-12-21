#!/usr/bin/env python3
"""Isolated MI210 KV depth curve; --dry-run never touches the GPU."""

import argparse
import concurrent.futures
import json
import math
import os
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEPTHS = (8192, 32768, 65536, 131072)
TYPES = ("f16", "q8_0")
SLOTS = 4
LIMIT_MIB = 64 * 1024
IDLE_MIB = 512


def build_command(binary, model, kv_k, kv_v, depth, port):
    if kv_k not in TYPES or kv_v != kv_k:
        raise ValueError("only matching f16/f16 or q8_0/q8_0 KV is supported")
    if depth not in DEPTHS or not 1 <= port <= 65535:
        raise ValueError("invalid depth or port")
    return [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "999", "-fa", "on", "-ctk", kv_k, "-ctv", kv_v,
            "-np", str(SLOTS), "-c", str(depth * SLOTS)]


def decision(results):
    """Require complete, fault-free long-depth pairs with measured four-slot fit."""
    for depth in (65536, 131072):
        pair = [r for r in results if r.get("depth") == depth]
        if len(pair) != 2 or {r.get("kv_type") for r in pair} != set(TYPES):
            return "NO_KEEP"
        for r in pair:
            rate = r.get("decode_tps")
            vram = r.get("vram_peak_mib")
            if (r.get("status") != "ok" or r.get("slots_completed") != SLOTS
                    or r.get("kv_cells_per_slot") != depth
                    or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0
                    or not isinstance(vram, (int, float)) or not math.isfinite(vram)
                    or not 0 <= vram <= LIMIT_MIB):
                return "NO_KEEP"
        f16 = next(r for r in pair if r["kv_type"] == "f16")
        q8 = next(r for r in pair if r["kv_type"] == "q8_0")
        if f16["decode_tps"] / q8["decode_tps"] < 1.1:
            return "NO_KEEP"
    return "KEEP"


def classify(text, timed_out=False):
    text = text.lower()
    if any(s in text for s in ("memory fault", "gpu fault", "page fault", "illegal memory access", "hsa_status_error_memory")):
        return "gpu_fault"
    if any(s in text for s in ("out of memory", "out-of-memory", "hiperroroutofmemory", "failed to allocate")):
        return "oom"
    return "timeout" if timed_out else "failure"


def vram_mib(device):
    output = subprocess.run(["rocm-smi", "-d", str(device), "--showmeminfo", "vram", "--json"],
                            capture_output=True, text=True, check=True, timeout=15)
    data = json.loads(output.stdout)
    card = data[f"card{device}"]
    value = int(card["VRAM Total Used Memory (B)"])
    if value < 0:
        raise ValueError("invalid VRAM reading")
    return value / (1024 * 1024)


def request(port, endpoint, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def run_cell(args, kv, depth):
    cmd = build_command(args.binary, args.model, kv, kv, depth, args.port)
    result = {"kv_type": kv, "depth": depth, "status": "failure", "command": cmd}
    proc = None
    timed_out = False
    log = ""
    with tempfile.TemporaryFile(mode="w+") as output:
        try:
            baseline = vram_mib(args.device)
            result["vram_idle_mib"] = baseline
            if baseline >= IDLE_MIB:
                result["status"] = "vram_busy"
                return result
            env = dict(os.environ, HIP_VISIBLE_DEVICES=str(args.device))
            proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
            deadline = time.monotonic() + args.timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError("server exited before ready")
                if time.monotonic() >= deadline:
                    raise TimeoutError("server startup timed out")
                try:
                    request(args.port, "/health", timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.5)
            tokens = request(args.port, "/tokenize", {"content": " test", "add_special": False})["tokens"]
            if len(tokens) != 1:
                raise ValueError("prompt seed must tokenize to exactly one token")
            # Leave room for generated tokens within each slot's context.
            prompt = tokens * (depth - args.n_predict)
            def completion():
                return request(args.port, "/completion", {"prompt": prompt, "n_predict": args.n_predict,
                               "temperature": 0, "ignore_eos": True, "cache_prompt": False},
                               timeout=args.timeout)
            with concurrent.futures.ThreadPoolExecutor(max_workers=SLOTS) as pool:
                futures = [pool.submit(completion) for _ in range(SLOTS)]
                responses = [f.result() for f in futures]
            timings = [r["timings"] for r in responses]
            if any(r.get("truncated") or t["predicted_n"] != args.n_predict
                   or t["prompt_n"] != len(prompt) for r, t in zip(responses, timings)):
                raise ValueError("incomplete or truncated completion")
            result.update(status="ok", slots_completed=len(responses), kv_cells_per_slot=depth,
                          prefill_tps=sum(t["prompt_per_second"] for t in timings),
                          decode_tps=sum(t["predicted_per_second"] for t in timings),
                          vram_peak_mib=vram_mib(args.device))
            result["vram_delta_mib"] = result["vram_peak_mib"] - baseline
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            timed_out = True
            result["error"] = str(exc)
        except Exception as exc:
            result["error"] = str(exc)
        finally:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    result["pid_dead"] = True
                else:
                    result["pid_dead"] = False
                    result["status"] = "cleanup_failed"
            output.seek(0)
            log = output.read()
            category = classify(log + " " + result.get("error", ""), timed_out)
            if result["status"] == "failure" or category in ("gpu_fault", "oom"):
                result["status"] = category
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--port", type=int, default=18070)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--n-predict", type=int, default=32)
    parser.add_argument("--kv-k", choices=TYPES)
    parser.add_argument("--kv-v", choices=TYPES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.device < 0 or not math.isfinite(args.timeout) or args.timeout <= 0 or not 1 <= args.n_predict < min(DEPTHS):
        parser.error("invalid device, timeout, or prediction length")
    if (args.kv_k is None) != (args.kv_v is None) or (args.kv_k and args.kv_k != args.kv_v):
        parser.error("KV types must be matching pairs")
    cells = [(kv, d) for kv in ([args.kv_k] if args.kv_k else TYPES) for d in DEPTHS]
    try:
        commands = [build_command(args.binary, args.model, kv, kv, d, args.port) for kv, d in cells]
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({"dry_run": True, "commands": commands}, indent=2))
        return 0
    results = []
    for kv, depth in cells:
        result = run_cell(args, kv, depth)
        results.append(result)
        if result.get("pid_dead") is False or result["status"] == "vram_busy":
            break
    print(json.dumps({"cells": results, "decision": decision(results)}, indent=2))
    return 0 if all(r["status"] == "ok" for r in results) and len(results) == len(cells) else 1


if __name__ == "__main__":
    raise SystemExit(main())
