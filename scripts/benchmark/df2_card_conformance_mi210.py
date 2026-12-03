#!/usr/bin/env python3
"""Run the frozen DF2 card workload on an exclusively claimed MI210."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
INPUT = Path("/mnt/raid0/llm/tmp/ak-df2-card-conformance-gpu-20261124/inputs/prompts.json")
INPUT_SHA = "4d547e77c57e1ee5b85db3756d76afdfac9b4f8d2d80247b01ab452961c787db"
OUTPUT = ROOT / "data/c26-campaign-20261130/DF2-CARD-CONFORMANCE-1.json"
BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin"
MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DRAFTS = {"Q8": "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf",
          "BF16": "/mnt/raid0/llm/models/dflash/df2-11-20261101/Qwen3.8-27B-DFlash2-BF16.gguf"}
CARD = {"gsm8k": 5.46, "math500": 5.28, "humaneval": 4.39, "mbpp": 4.79, "mt-bench": 4.10}
ARMS = {"R0": False, "R1": True, "B1": True}
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(data):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, OUTPUT)


def summarize(data):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for bench, card in CARD.items():
            rows = [r for r in data["requests"] if r["arm"] == arm and r["bench"] == bench]
            pn = sum(r["predicted_n"] for r in rows)
            acc = sum(r["draft_n_accepted"] for r in rows)
            dn = sum(r["draft_n"] for r in rows)
            metric = pn / (pn - acc) if pn > acc else None
            speeds = [r["tok_s"] for r in rows if isinstance(r["tok_s"], (int, float))]
            result[arm][bench] = {"n": len(rows), "predicted_n": pn, "draft_n_accepted": acc,
                                  "draft_n": dn, "acceptance_length": metric,
                                  "ratio_card": metric / card if metric else None,
                                  "tok_s_mean": sum(speeds) / len(speeds) if speeds else None}
        values = [result[arm][b]["acceptance_length"] for b in CARD]
        mean = sum(values) / len(values) if all(v is not None for v in values) else None
        result[arm]["mean"] = mean
        result[arm]["ratio_card_mean"] = mean / 4.80 if mean is not None else None
    r0, r1, b1 = (result[a]["mean"] for a in ARMS)
    factors = {"reasoning": r1 - r0 if r1 is not None and r0 is not None else None,
               "drafter_precision": b1 - r1 if b1 is not None and r1 is not None else None}
    if any(result[a][b]["n"] < 5 for a in ARMS for b in CARD):
        verdict = "INCONCLUSIVE"
    elif abs(r1 / 4.8 - 1) <= 0.05:
        verdict = "MATCHES_CARD" if r0 >= 0.95 * 4.8 else "WORKLOAD_EXPLAINS"
    else:
        verdict = "ABOVE_CARD" if r1 > 1.05 * 4.8 else "BELOW_CARD"
    data.update(summary=result, factors=factors, verdict=verdict, updated_utc=utc())


def receipt():
    out = {"utc": utc()}
    for name, args in (("clocks", ["--showclocks"]), ("power", ["--showpower"]),
                       ("vram", ["--showmeminfo", "vram"]), ("use", ["--showuse"]),
                       ("pids", ["--showpids"])):
        try:
            p = subprocess.run(["rocm-smi", *args, "--json"], capture_output=True, text=True, timeout=30, check=False)
            out[name] = {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[name] = {"error": str(exc)}
    return out


def http(port, path, payload=None, timeout=10):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def server_command(args, draft, port):
    return [str(Path(args.bin_dir) / "llama-server"), "-m", MODEL, "-md", DRAFTS[draft],
            "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngl", "99", "-ngld", "99",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192", "-np", "1",
            "-b", "512", "-ub", "512", "-t", "8", "--no-mmap", "--jinja", "--device", "ROCm0",
            "--device-draft", "ROCm0", "--host", "127.0.0.1", "--port", str(port)]


def run(args, prompts, data):
    deadline = time.monotonic() + args.budget_s
    phases = [("Q8", ("R0", "R1")), ("BF16", ("B1",))]
    for phase, arms in phases:
        phase_deadline = min(deadline, time.monotonic() + args.budget_s * (4200 if phase == "Q8" else 2400) / 6600)
        done = {(r["arm"], r["bench"], r["k"]) for r in data["requests"]}
        r1 = {(r["bench"], r["k"]) for r in data["requests"] if r["arm"] == "R1"}
        todo = [(a, b, k) for k in range(args.n_per_bench) for b in CARD for a in arms
                if (a, b, k) not in done and (a != "B1" or (b, k) in r1)]
        if not todo:
            continue
        if time.monotonic() >= deadline:
            data["reason"] = "budget exhausted"
            break
        data["receipts"].append({"phase": phase, "when": "before", "rocm_smi": receipt()})
        save(data)
        proc = subprocess.Popen(server_command(args, phase, args.port), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, env={**os.environ, **ENV,
                                "LD_LIBRARY_PATH": f"{args.bin_dir}:/opt/rocm/lib"}, start_new_session=True)
        try:
            start = time.monotonic()
            while True:
                if proc.poll() is not None or time.monotonic() - start > 900 or time.monotonic() >= deadline:
                    raise RuntimeError("server failed to become healthy within budget")
                try:
                    if http(args.port, "/health").get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            data["receipts"].append({"phase": phase, "when": "loaded", "rocm_smi": receipt()})
            save(data)
            for arm, bench, k in todo:
                remaining = phase_deadline - time.monotonic()
                if remaining <= 0:
                    data["reason"] = "budget exhausted"
                    break
                payload = {"messages": [{"role": "user", "content": prompts[bench][k]["user"]}],
                           "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                           "seed": 20261124 + k, "cache_prompt": False,
                           "chat_template_kwargs": {"enable_thinking": ARMS[arm]}}
                response = http(args.port, "/v1/chat/completions", payload, timeout=max(1, remaining))
                t = response.get("timings", {})
                pn, dn, acc = (t.get(x) for x in ("predicted_n", "draft_n", "draft_n_accepted"))
                if not all(isinstance(x, int) for x in (pn, dn, acc)) or not (pn > acc >= 0 and dn > 0):
                    raise RuntimeError(f"invalid or missing draft counters: {t}")
                data["requests"].append({"arm": arm, "bench": bench, "k": k,
                                         "idx": prompts[bench][k]["idx"], "predicted_n": pn,
                                         "draft_n": dn, "draft_n_accepted": acc,
                                         "acceptance_length": pn / (pn - acc),
                                         "tok_s": t.get("predicted_per_second")})
                summarize(data)
                save(data)
        finally:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            data["receipts"].append({"phase": phase, "when": "after", "rocm_smi": receipt()})
            save(data)
    summarize(data)
    data["complete"] = True
    save(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", default=BIN)
    parser.add_argument("--n-per-bench", type=int, default=40, choices=range(1, 41), metavar="1..40")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--budget-s", type=int, default=7800)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.budget_s < 1:
        parser.error("--max-tokens and --budget-s must be positive")
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
        raise RuntimeError("frozen prompt manifest checksum mismatch")
    prompts = json.loads(raw)["benches"]
    if any(len(prompts[b]) < args.n_per_bench for b in CARD):
        raise RuntimeError("frozen prompt manifest is incomplete")
    if args.dry_run:
        print(json.dumps({"prompt_sha256": INPUT_SHA, "counts": {b: len(prompts[b]) for b in CARD},
                          "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
                          "env": ENV, "Q8_server": server_command(args, "Q8", "<port>"),
                          "BF16_server": server_command(args, "BF16", "<port>"),
                          "n_per_bench": args.n_per_bench, "max_tokens": args.max_tokens,
                          "budget_s": args.budget_s, "output": str(OUTPUT)}, indent=2))
        return 0
    if os.environ.get("DF2_CARD_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise RuntimeError(f"cannot parse lock port: {p.stdout}")
        cmd = [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
               "env", "DF2_CARD_LOCKED=1", *(f"{k}={v}" for k, v in ENV.items()),
               sys.executable, str(Path(__file__).resolve()), "--port", ports[-1], *sys.argv[1:]]
        return subprocess.call(cmd)
    if args.port is None:
        raise RuntimeError("locked invocation requires port")
    binary = Path(args.bin_dir) / "llama-server"
    config = {"bin_dir": str(Path(args.bin_dir).resolve()), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "prompt_sha256": INPUT_SHA, "n_per_bench": args.n_per_bench, "max_tokens": args.max_tokens,
              "model": MODEL, "drafts": DRAFTS, "environment": ENV}
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text())
        if data.get("config") != config:
            raise RuntimeError("checkpoint configuration differs; preserve or move existing result before a new run")
    else:
        data = {"config": config, "card": CARD, "card_mean": 4.80, "requests": [], "receipts": [],
                "complete": False, "verdict": "INCONCLUSIVE", "created_utc": utc()}
    data["complete"] = False
    data.pop("reason", None)
    save(data)
    try:
        run(args, prompts, data)
    except (Exception, KeyboardInterrupt) as exc:
        summarize(data)
        data.update(complete=False, verdict="INCONCLUSIVE", reason=f"{type(exc).__name__}: {exc}")
        save(data)
        print(data["reason"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
