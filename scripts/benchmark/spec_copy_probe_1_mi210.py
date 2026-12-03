#!/usr/bin/env python3
"""SPEC-COPY-PROBE-1: ngram-mod copy proposals chained before DFlash2 on the served 27B MI210 argv.

Arms OFF / OFF2 (A/A control) / ON (ngram-mod,draft-dflash), rotated per block, official sampler.
Prompt corpus = frozen ak-spec-copy-ngrammod-gpu-20261124 manifest (unique ids, code/math long-gen
suites) topped up deterministically from question_pool.jsonl with copy-heavy suites
(debugbench / agentic / coder: source in prompt is re-emitted in the answer).
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
CORPUS = Path("/mnt/raid0/llm/tmp/ak-spec-copy-ngrammod-gpu-20261124-r3/inputs/prompts.json")
CORPUS_SHA = "438288dccabd75b7b347b323b7455e0e2f3557b2baf704d23d3d5d4f36de6e44"
POOL = ROOT / "benchmarks/prompts/question_pool.jsonl"
TOPUP_SUITES = ("debugbench", "agentic", "coder")
OUTPUT = ROOT / "data/c26-campaign-20261130/SPEC-COPY-PROBE-1-MI210.json"
BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin"
MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
BASE = ["-ngl", "99", "-ngld", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "4",
        "-c", "32768", "--kv-unified", "--no-mmap", "--jinja", "--device", "ROCm0", "--device-draft", "ROCm0"]
ARMS = {
    "OFF": ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7"],
    "OFF2": ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7"],
    "ON": ["--spec-type", "ngram-mod,draft-dflash", "--spec-ngram-mod-n-match", "5",
           "--spec-ngram-mod-n-min", "3", "--spec-ngram-mod-n-max", "7", "--spec-draft-n-max", "7"],
}
ROTATIONS = [("OFF", "ON", "OFF2"), ("ON", "OFF2", "OFF"), ("OFF2", "OFF", "ON")]
SAMPLER = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
N_BOOT = 2000
FUTILITY_BLOCK = 3


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(data):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, OUTPUT)


def load_prompts(n):
    raw = CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA:
        raise RuntimeError("frozen SPEC-COPY corpus checksum mismatch")
    out, seen = [], set()
    for p in json.loads(raw)["prompts"]:
        if p["id"] not in seen:
            seen.add(p["id"])
            out.append({"id": p["id"], "suite": p["suite"], "prompt": p["prompt"], "src": "frozen"})
    cands = []
    with POOL.open() as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("suite") in TOPUP_SUITES and r["id"] not in seen and not r.get("context") \
                    and not r.get("image_path") and 200 <= len(r.get("prompt", "")) <= 6000:
                cands.append(r)
    cands.sort(key=lambda r: hashlib.sha256(f"spec-copy-probe-1:{r['id']}".encode()).hexdigest())
    by_suite = {s: [r for r in cands if r["suite"] == s] for s in TOPUP_SUITES}
    i = 0
    while len(out) < n and any(by_suite.values()):
        s = TOPUP_SUITES[i % len(TOPUP_SUITES)]
        i += 1
        if by_suite[s]:
            r = by_suite[s].pop(0)
            out.append({"id": r["id"], "suite": r["suite"], "prompt": r["prompt"], "src": "pool"})
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} prompts available, need {n}")
    out = out[:n]
    random.Random(20261203).shuffle(out)
    return out


def receipt():
    out = {"utc": utc()}
    for name, a in (("clocks", ["--showclocks"]), ("power", ["--showpower"]),
                    ("vram", ["--showmeminfo", "vram"]), ("use", ["--showuse"]), ("pids", ["--showpids"])):
        try:
            p = subprocess.run(["rocm-smi", *a, "--json"], capture_output=True, text=True, timeout=30, check=False)
            out[name] = {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[name] = {"error": str(exc)}
    return out


def http(port, path, payload=None, timeout=10):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def server_command(bin_dir, arm, port):
    return [str(Path(bin_dir) / "llama-server"), "-m", MODEL, "-md", DRAFT, *ARMS[arm], *BASE,
            "--host", "127.0.0.1", "--port", str(port)]


def check_binary(bin_dir):
    """Verify ngram-mod chaining is supported without touching the GPU (strings scan of binary + libs)."""
    need = ["ngram-mod", "draft-dflash", "spec-ngram-mod-n-match", "spec-ngram-mod-n-min", "spec-ngram-mod-n-max"]
    found = {k: False for k in need}
    files = [Path(bin_dir) / "llama-server", *sorted(Path(bin_dir).glob("lib*.so*"))]
    for f in files:
        if not f.is_file():
            continue
        blob = f.read_bytes()
        for k in need:
            found[k] = found[k] or k.encode() in blob
    help_ok = None
    if all(found.values()):
        return {"strings": found, "help_ok": None, "ok": True}
    try:  # --help parses args only; hide GPUs so no device is initialised
        p = subprocess.run([str(Path(bin_dir) / "llama-server"), "--help"], capture_output=True, text=True,
                           timeout=60, check=False, env={**os.environ, "HIP_VISIBLE_DEVICES": "-1",
                           "ROCR_VISIBLE_DEVICES": "-1", "LD_LIBRARY_PATH": f"{bin_dir}:/opt/rocm/lib"})
        txt = p.stdout + p.stderr
        help_ok = all(k in txt for k in need)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"strings": found, "help_ok": help_ok, "ok": all(found.values()) or bool(help_ok)}


def boot_ci(blocks, fn, seed):
    rng = random.Random(seed)
    vals = []
    for _ in range(N_BOOT):
        sample = [blocks[rng.randrange(len(blocks))] for _ in blocks]
        v = fn(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def ratio(blocks, num, den):
    """Ratio of mean tok/s, aggregated over the given blocks (each block: {arm: [rows]})."""
    a = [r["tok_s"] for b in blocks for r in b.get(num, [])]
    c = [r["tok_s"] for b in blocks for r in b.get(den, [])]
    return statistics.fmean(a) / statistics.fmean(c) if a and c and statistics.fmean(c) > 0 else None


def arm_stats(rows):
    if not rows:
        return None
    dn = sum(r["draft_n"] for r in rows)
    acc = sum(r["draft_n_accepted"] for r in rows)
    return {"n": len(rows), "tok_s_mean": statistics.fmean(r["tok_s"] for r in rows),
            "predicted_n_mean": statistics.fmean(r["predicted_n"] for r in rows),
            "draft_n": dn, "draft_n_accepted": acc, "acceptance_rate": acc / dn if dn else None,
            "tokens_per_target_step": (sum(r["predicted_n"] for r in rows)
                                       / max(1, sum(r["predicted_n"] - r["draft_n_accepted"] for r in rows)))}


def summarize(data, final):
    blocks = {}
    for r in data["requests"]:
        blocks.setdefault(r["block"], {}).setdefault(r["arm"], []).append(r)
    full = [blocks[k] for k in sorted(blocks) if all(len(blocks[k].get(a, [])) == data["config"]["prompts_per_block"]
                                                       for a in ARMS)]
    per_arm = {a: arm_stats([r for b in full for r in b.get(a, [])]) for a in ARMS}
    s = {"complete_blocks": len(full), "arms": per_arm}
    if not full:
        data["summary"] = s
        return
    s["ratio_on_off"] = ratio(full, "ON", "OFF")
    s["ratio_on_off2"] = ratio(full, "ON", "OFF2")
    s["ratio_on_offpool"] = ratio([{"ON": b["ON"], "P": b["OFF"] + b["OFF2"]} for b in full], "ON", "P")
    s["ci_on_off"] = boot_ci(full, lambda x: ratio(x, "ON", "OFF"), 1)
    s["ci_on_off2"] = boot_ci(full, lambda x: ratio(x, "ON", "OFF2"), 2)
    # A/A distribution band: OFF2 vs OFF tok/s and output length jitter
    aa = ratio(full, "OFF2", "OFF")
    aa_ci = boot_ci(full, lambda x: ratio(x, "OFF2", "OFF"), 3)
    len_off, len_off2 = per_arm["OFF"]["predicted_n_mean"], per_arm["OFF2"]["predicted_n_mean"]
    band = max(abs(1 - v) for v in (aa, *aa_ci) if v is not None) if aa is not None else None
    dist_ok = (aa_ci[0] is not None and aa_ci[0] <= 1.0 <= aa_ci[1]
               and abs(len_off2 / len_off - 1) <= 0.05)
    s["aa"] = {"tok_s_ratio_off2_off": aa, "ci": aa_ci, "band": band,
               "len_ratio_off2_off": len_off2 / len_off, "dist_ok": dist_ok}
    # copy-proposal effect: extra accepted draft tokens / tokens-per-step, ON vs pooled OFF
    off_pool = arm_stats([r for b in full for a in ("OFF", "OFF2") for r in b[a]])
    on = per_arm["ON"]
    s["copy_effect"] = {"accept_rate_delta": (on["acceptance_rate"] or 0) - (off_pool["acceptance_rate"] or 0),
                        "tokens_per_step_ratio": on["tokens_per_target_step"] / off_pool["tokens_per_target_step"],
                        "draft_n_accepted_ratio": on["draft_n_accepted"] / max(1, off_pool["draft_n_accepted"] / 2)}
    lo, hi = s["ci_on_off"]
    lo2, _ = s["ci_on_off2"]
    collapsed = s["copy_effect"]["draft_n_accepted_ratio"] < 0.5
    verdict = "INCONCLUSIVE"
    if final:
        if lo is not None and lo > 1 and lo2 is not None and lo2 > 1 and dist_ok and s["ratio_on_off"] > 1 + (band or 0):
            verdict = "KEEP"
        elif hi is not None and hi < 1:
            verdict = "LOSS"
        else:
            verdict = "NO_WIN"
    elif len(full) >= FUTILITY_BLOCK:
        if collapsed:
            verdict = "FUTILITY_ACCEPT_COLLAPSE"
        elif hi is not None and hi < 1 and s["ratio_on_off"] < 0.99:
            verdict = "FUTILITY_LOSS"
        elif (hi is not None and hi <= 1.005) or s["ratio_on_off"] < 0.99:
            verdict = "FUTILITY_NO_WIN"
    s["accept_collapsed"] = collapsed
    data["summary"] = s
    data["verdict"] = verdict
    data["updated_utc"] = utc()


def start_server(args, arm):
    proc = subprocess.Popen(server_command(args.bin_dir, arm, args.port), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, **ENV, "LD_LIBRARY_PATH": f"{args.bin_dir}:/opt/rocm/lib"})
    t0 = time.monotonic()
    while True:
        if proc.poll() is not None or time.monotonic() - t0 > 900:
            stop_server(proc)
            raise RuntimeError(f"server for {arm} failed to become healthy")
        try:
            if http(args.port, "/health").get("status") == "ok":
                return proc
        except (OSError, ValueError):
            pass
        time.sleep(2)


def stop_server(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run(args, prompts, data):
    ppb = args.prompts_per_block
    for blk in range(args.n_blocks):
        block_prompts = prompts[blk * ppb:(blk + 1) * ppb]
        for arm in ROTATIONS[blk % len(ROTATIONS)]:
            done = {r["k"] for r in data["requests"] if r["block"] == blk and r["arm"] == arm}
            todo = [k for k in range(ppb) if k not in done]
            if not todo:
                continue
            data["receipts"].append({"block": blk, "arm": arm, "when": "before", "rocm_smi": receipt()})
            proc = start_server(args, arm)
            try:
                data["receipts"].append({"block": blk, "arm": arm, "when": "loaded", "rocm_smi": receipt()})
                save(data)
                for k in todo:
                    p = block_prompts[k]
                    payload = {"messages": [{"role": "user", "content": p["prompt"]}],
                               "max_tokens": args.max_tokens, **SAMPLER,
                               "seed": 20261203 + 1000 * blk + k, "cache_prompt": False}
                    t = http(args.port, "/v1/chat/completions", payload, timeout=1800).get("timings", {})
                    pn, dn, acc = (t.get(x) for x in ("predicted_n", "draft_n", "draft_n_accepted"))
                    if not all(isinstance(x, int) for x in (pn, dn, acc)) or pn <= 0:
                        raise RuntimeError(f"missing counters: {t}")
                    data["requests"].append({"block": blk, "arm": arm, "k": k, "id": p["id"], "suite": p["suite"],
                                             "predicted_n": pn, "draft_n": dn, "draft_n_accepted": acc,
                                             "tok_s": t.get("predicted_per_second")})
                    save(data)
            finally:
                stop_server(proc)
                data["receipts"].append({"block": blk, "arm": arm, "when": "after", "rocm_smi": receipt()})
                save(data)
        summarize(data, final=False)
        save(data)
        if blk + 1 == FUTILITY_BLOCK and data["verdict"].startswith("FUTILITY"):
            data["stopped_early"] = f"interim look after block {FUTILITY_BLOCK}"
            data["complete"] = True
            save(data)
            return
    summarize(data, final=True)
    data["complete"] = True
    save(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin-dir", default=BIN)
    ap.add_argument("--n-blocks", type=int, default=6)
    ap.add_argument("--prompts-per-block", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if min(args.n_blocks, args.prompts_per_block, args.max_tokens) < 1:
        ap.error("counts must be positive")
    prompts = load_prompts(args.n_blocks * args.prompts_per_block)
    psha = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
    if args.dry_run:
        chk = check_binary(args.bin_dir)
        print(json.dumps({"binary_check": chk, "prompts": len(prompts), "prompt_set_sha256": psha,
                          "by_src": {s: sum(p["src"] == s for p in prompts) for s in ("frozen", "pool")},
                          "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
                          "env": ENV, "servers": {a: server_command(args.bin_dir, a, "<port>") for a in ARMS},
                          "rotations": ROTATIONS, "output": str(OUTPUT)}, indent=2))
        return 0 if chk["ok"] else 2
    if os.environ.get("SPEC_COPY_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise RuntimeError(f"cannot parse lock port: {p.stdout}")
        return subprocess.call([LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
                                "env", "SPEC_COPY_LOCKED=1", *(f"{k}={v}" for k, v in ENV.items()),
                                sys.executable, str(Path(__file__).resolve()), "--port", ports[-1], *sys.argv[1:]])
    if args.port is None:
        raise RuntimeError("locked invocation requires --port")
    binary = Path(args.bin_dir) / "llama-server"
    config = {"bin_dir": str(Path(args.bin_dir).resolve()), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "corpus_sha256": CORPUS_SHA, "prompt_set_sha256": psha, "n_blocks": args.n_blocks,
              "prompts_per_block": args.prompts_per_block, "max_tokens": args.max_tokens, "sampler": SAMPLER,
              "model": MODEL, "draft": DRAFT, "env": ENV, "base_argv": BASE, "arms": ARMS,
              "row": "ak-spec-copy-ngrammod-gpu-20261124"}
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text())
        if data.get("config") != config:
            raise RuntimeError("checkpoint config differs; move existing result before a new run")
        if data.get("complete"):
            print(f"already complete: {data.get('verdict')}")
            return 0
    else:
        data = {"task": "SPEC-COPY-PROBE-1", "config": config, "requests": [], "receipts": [],
                "complete": False, "verdict": "INCONCLUSIVE", "created_utc": utc()}
    data.pop("reason", None)
    save(data)
    try:
        run(args, prompts, data)
    except (Exception, KeyboardInterrupt) as exc:
        summarize(data, final=False)
        data.update(complete=False, reason=f"{type(exc).__name__}: {exc}")
        save(data)
        print(data["reason"], file=sys.stderr)
        return 1
    print(json.dumps({"verdict": data["verdict"], "summary": data.get("summary", {}).get("ratio_on_off")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
