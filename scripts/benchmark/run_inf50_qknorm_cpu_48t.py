#!/usr/bin/env python3
"""Verify offline Q/K RMSNorm and live CPU-only Cool-48T greedy parity."""

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from inf50_qknorm_batch_invariance import (
    BATCHES,
    COOL_CPUS,
    SERVER,
    SHAPES,
    TOKENS,
    GreedyFixture,
    activations,
    assert_batch_invariance,
    assert_greedy_parity,
    greedy_tokens,
    parse_cpus,
    reduction_canary,
)

TASK = "INF50-QKNORM-BATCH-INVAR-PARITY-1"
RECEIPT_DIR = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens")
RECEIPT = RECEIPT_DIR / f"{TASK}-GEMMA-3-1B-CPU-48T.json"
QWEN_RECEIPT = RECEIPT_DIR / f"{TASK}-CPU-48T.json"
MODEL = "/mnt/raid0/llm/models/gemma-3-1b-it-Q8_0.gguf"
HOST, PORT = "127.0.0.1", 18419
LIVE_BATCHES = (1, 2, 4, 8)
MAX_TEMP_C = 75.0
PROMPTS = [
    f"Write a detailed field guide for expedition {i} on a remote island. Field guide:"
    for i in range(1, 9)
]
SAMPLING = {
    "n_predict": TOKENS,
    "temperature": 0.0,
    "top_k": 1,
    "seed": 42,
    "ignore_eos": True,
    "return_tokens": True,
    "cache_prompt": False,
    "stream": False,
}


def check_temperature(receipt):
    readings = {
        str(sensor): int(sensor.read_text()) / 1000
        for hwmon in sorted(Path("/sys/class/hwmon").glob("hwmon*"))
        if (hwmon / "name").read_text().strip() == "k10temp"
        for sensor in sorted(hwmon.glob("temp*_input"))
    }
    if not readings:
        raise RuntimeError("REFUSED: no k10temp readings")
    receipt["k10temp_c"].append(readings)
    hottest = max(readings.values())
    if hottest > MAX_TEMP_C:
        raise RuntimeError(f"REFUSED: k10temp {hottest:.6f} C exceeds {MAX_TEMP_C:.6f} C")


def verify_offline(result):
    seeds = (50, 2718)
    for seed in seeds:
        for shape in SHAPES:
            for plane in ("Q", "K"):
                assert_batch_invariance(*activations(shape, plane, seed))
        fixture = GreedyFixture.from_seed(seed)
        assert_greedy_parity(fixture)
        baseline = greedy_tokens(fixture, 1)
        if len(baseline) != TOKENS or greedy_tokens(fixture, 2) != baseline:
            raise AssertionError(f"Offline B=2 greedy mismatch for seed {seed}")
    result["positive"] = {
        "status": "PASS", "batches": BATCHES, "widths": sorted(s.width for s in SHAPES),
        "planes": ["Q", "K"], "orders": ["natural", "shuffled"], "seeds": seeds,
        "max_ulp": 0, "max_abs": 0.0, "greedy_tokens": TOKENS, "greedy_divergence": 0,
    }

    rows, weights = reduction_canary()
    assert_batch_invariance(rows, weights)
    failures = []
    for _ in range(3):
        try:
            assert_batch_invariance(rows, weights, perturb_reduction_order=True)
        except AssertionError as exc:
            if not re.match(r"^B=2, .*\bULP=1, max_abs=[1-9]", str(exc)):
                raise
            failures.append(str(exc))
        else:
            raise AssertionError("Planted reduction-order mismatch unexpectedly passed")
    if len(set(failures)) != 1:
        raise AssertionError("Planted reduction-order mismatch was nondeterministic")
    result["negative"] = {
        "status": "PASS", "expected": "FAIL", "observed": "FAIL", "ulp": 1,
        "repetitions": len(failures), "diagnostic": failures[0],
    }


def request(path, payload=None, *, timeout):
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        method = "GET" if payload is None else "POST"
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}: {data[:512]!r}")
        return json.loads(data)
    finally:
        connection.close()


def wait_for_server(server, receipt):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup ({server.returncode})")
        try:
            health = request("/health", timeout=2)
        except (OSError, http.client.HTTPException, RuntimeError):
            time.sleep(1)
            continue
        if health.get("status") == "ok":
            check_temperature(receipt)
            if server.poll() is not None or os.sched_getaffinity(server.pid) != COOL_CPUS:
                raise RuntimeError("REFUSED: live server must be pinned to CPUs 48–95")
            return
        time.sleep(1)
    raise RuntimeError("llama-server readiness timed out")


def complete_batch(batch):
    # The native prompt-array endpoint queues all sibling slots together.
    payload = {**SAMPLING, "prompt": PROMPTS[:batch] if batch > 1 else PROMPTS[0]}
    response = request("/completion", payload, timeout=1800)
    if batch == 1 and isinstance(response, dict):
        response = [response]
    if not isinstance(response, list) or len(response) != batch:
        raise RuntimeError(f"B={batch}: expected {batch} completion results")

    slots = set()
    trajectories = {}
    for item in response:
        index, slot, tokens = item["index"], item["id_slot"], item["tokens"]
        if type(index) is not int or not 0 <= index < batch or index in trajectories:
            raise RuntimeError(f"B={batch}: invalid completion index {index!r}")
        if type(slot) is not int or not 0 <= slot < 8 or slot in slots:
            raise RuntimeError(f"B={batch}: expected distinct active slots, got {slot!r}")
        if (not isinstance(tokens, list) or len(tokens) != TOKENS
                or any(type(token) is not int or token < 0 for token in tokens)):
            raise RuntimeError(f"B={batch}, index={index}: expected {TOKENS} token IDs")
        if item["tokens_predicted"] != TOKENS or item["truncated"]:
            raise RuntimeError(f"B={batch}, index={index}: incomplete completion")
        slots.add(slot)
        trajectories[index] = tokens
    return trajectories[0], sorted(slots)


def verify_live(receipt):
    with socket.socket() as sock:
        sock.bind((HOST, PORT))
    env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    env.update(receipt["server_env"])
    check_temperature(receipt)
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(
            receipt["server_argv"], env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(server, receipt)
            baseline = None
            live_runs = [("1", 1), ("1_repeat", 1)]
            live_runs.extend((str(batch), batch) for batch in LIVE_BATCHES[1:])
            for run_id, batch in live_runs:
                check_temperature(receipt)
                tokens, slots = complete_batch(batch)
                check_temperature(receipt)
                if baseline is None:
                    baseline = tokens
                mismatches = [
                    pos for pos, (expected, observed) in
                    enumerate(zip(baseline, tokens, strict=True), 1) if expected != observed
                ]
                receipt["live"][run_id] = {
                    "slots": slots, "token_ids": tokens, "divergence": len(mismatches),
                    "compared_tokens": TOKENS, "mismatch_positions": mismatches,
                }
                if run_id == "1_repeat":
                    receipt["live"][run_id]["aa_repeat_divergence"] = len(mismatches)
        except Exception:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
            receipt["server_log_tail"] = log.read().decode(errors="replace")
            raise
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return all(run["divergence"] == 0 for run in receipt["live"].values())


def write_receipt(receipt):
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(receipt, indent=2, allow_nan=False)
    # Format numeric object members without touching integer counts or strings.
    data = re.sub(
        r'(": )(-?\d+(?:\.\d+(?:[eE][+-]?\d+)?|[eE][+-]?\d+))(?=,?$)',
        lambda match: f"{match[1]}{float(match[2]):.6f}", data, flags=re.MULTILINE,
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=RECEIPT.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(data + "\n")
            out.close()
            temporary.replace(RECEIPT)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--cpus", default="48-95")
    args = parser.parse_args()
    try:
        cpus = parse_cpus(args.cpus)
    except ValueError as exc:
        parser.error(str(exc))
    if args.threads != 48 or cpus != COOL_CPUS:
        parser.error("REFUSED: live server requires 48 threads on CPUs 48–95")

    receipt = {
        "task": TASK, "status": "FAIL", "max_k10temp_c": MAX_TEMP_C,
        "k10temp_c": [], "offline": {}, "live": {},
        "sampling": SAMPLING, "prompts": PROMPTS,
        "prior_qwen4_35b_a3b": {
            "architecture": "Hybrid GDN + MoE",
            "receipt": str(QWEN_RECEIPT),
            "compared_tokens": 128,
            "divergence_from_b1": {"1_repeat": 0, "2": 113, "4": 119, "8": 120},
        },
        "server_env": {
            "HIP_VISIBLE_DEVICES": "-1",
            "GGML_IQK": "0",
            "GGML_ROWEXACT_N": "512",
            "GGML_CPU_SIBLING_GEMV": "0",
        },
        "server_argv": [
            "numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95",
            SERVER, "--host", HOST, "--port", str(PORT), "-t", "48", "-tb", "48",
            "-np", "8", "-c", "8192", "--reasoning", "off", "--cont-batching",
            "--no-repack", "-fa", "off", "--no-kv-unified",
            "--spec-type", "none", "--device", "none", "--n-gpu-layers", "0", "-m", MODEL,
        ],
    }
    try:
        check_temperature(receipt)
        verify_offline(receipt["offline"])
        if verify_live(receipt):
            receipt["status"] = "PASS"
        else:
            receipt["error"] = "Live token IDs diverged from B=1"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - record failed runs
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    write_receipt(receipt)
    print(f"{receipt['status']} {RECEIPT}")
    return int(receipt["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
