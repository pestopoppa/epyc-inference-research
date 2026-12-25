#!/usr/bin/env python3
"""ABBA runner: A=GGML_CUDA_NO_PINNED=1, B=variable UNSET (presence-only check; =0 would still disable).
Dry-run by default; --execute launches llama-server. Bounded ~6 min total."""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

SDMA_BYTES = 4 * 1024 * 1024
BIN = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/llama-server"
MODEL = ("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
         "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf")
TEMP_LIMIT_C = 80.0
WORKLOADS = [("pp512", 512, 1), ("pp4096", 4096, 1), ("tg128", 16, 128)]
V14_LIB = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin:/opt/rocm/lib"
ARMS = {
    "A": {"GGML_CUDA_NO_PINNED": "1", "GGML_CUDA_REGISTER_HOST": None},
    "B": {"GGML_CUDA_NO_PINNED": None, "GGML_CUDA_REGISTER_HOST": None},
}


def ds41f_ot_args(gpu_layers: int = 12):
    """Pin blk.0..gpu_layers-1 routed experts across 2x MI210 (split evenly) and offload rest + Engram to CPU."""
    half = gpu_layers // 2
    args = ["-ot", r"per_layer_token_embd\.weight=CPU"]
    if half > 0:
        args += ["-ot", rf"blk\.({'|'.join(str(i) for i in range(0, half))})\.ffn_.*_exps\.weight=ROCm0"]
    if gpu_layers > half:
        args += ["-ot", rf"blk\.({'|'.join(str(i) for i in range(half, gpu_layers))})\.ffn_.*_exps\.weight=ROCm1"]
    rest = "|".join(str(i) for i in range(gpu_layers, 40))
    if rest:
        args += ["-ot", rf"blk\.({rest})\.ffn_.*_exps\.weight=CPU"]
    return args


def abba_order():
    return ["A", "B", "B", "A"]


def classify_sdma(nbytes):
    return "sdma" if nbytes >= SDMA_BYTES else "cu_blit"


def parse_numastat(text):
    """Parse `numastat -p PID` -> {'per_node_MiB':{0:..}, 'total_MiB':x} from the Total row."""
    nodes, total = None, None
    for line in text.splitlines():
        if re.match(r"^\s*Node\s+\d", line):
            nodes = [int(x) for x in re.findall(r"Node\s+(\d+)", line)]
        elif line.startswith("Total") and nodes:
            v = [float(x) for x in line.split()[1:]]
            total = v[-1]
            return {"per_node_MiB": dict(zip(nodes, v[:len(nodes)])), "total_MiB": total}
    return {"per_node_MiB": {}, "total_MiB": 0.0}


def locality(ns, nodes=(2, 3)):
    tot = sum(ns["per_node_MiB"].values())
    on = sum(ns["per_node_MiB"].get(n, 0.0) for n in nodes)
    return on / tot if tot else 0.0


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def greedy_parity(runs):
    """runs: [{'arm','workload','sha256'}]. Parity if per workload all hashes equal."""
    by = {}
    for r in runs:
        by.setdefault(r["workload"], set()).add(r["sha256"])
    return {w: len(h) == 1 for w, h in by.items()}


def max_cpu_temp():
    best = 0.0
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(d + "/name").read().strip() != "k10temp":
                continue
            for f in glob.glob(d + "/temp*_input"):
                best = max(best, int(open(f).read()) / 1000.0)
        except OSError:
            pass
    return best


def validate_receipt(r):
    errs = []
    for k in ("task", "order", "runs", "parity", "max_cpu_temp_c", "wall_s"):
        if k not in r:
            errs.append("missing " + k)
    if r.get("order") != abba_order():
        errs.append("order not ABBA")
    if r.get("max_cpu_temp_c", 0) >= TEMP_LIMIT_C:
        errs.append("temp guard exceeded")
    for run in r.get("runs", []):
        for k in ("arm", "workload", "wall_s", "sha256", "numastat"):
            if k not in run:
                errs.append("run missing " + k)
    return errs


def run_slot(arm, slot, port, gpu_layers=12, wait=420):
    import urllib.request
    env = dict(
        os.environ,
        HIP_VISIBLE_DEVICES="0,1",
        LD_LIBRARY_PATH=f"{V14_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_IQK="1",
        GGML_IQK_MXFP4="1",
        GGML_IQK_MXFP4_NY1_ROWS="1",
        LLAMA_DSV41_ZERO_CONCAT="1",
    )
    for k in ("GGML_CUDA_NO_PINNED", "GGML_CUDA_REGISTER_HOST"):
        env.pop(k, None)
    for k, v in ARMS[arm].items():
        if v is not None:
            env[k] = v
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        BIN, "-m", MODEL,
        "-sm", "layer", "-ts", "0.5,0.5", "-ngl", "99",
        *ds41f_ot_args(gpu_layers),
        "-t", "48", "-tb", "48",
        "-c", "16384", "-np", "1", "-b", "2048", "-ub", "512",
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified", "--no-jinja", "--chat-template", "chatml",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    log_p = f"/mnt/raid0/llm/tmp/s1_ds41f_pinned/srv_slot{slot}_{arm}.log"
    t_load0 = time.time()
    lf = open(log_p, "wb")
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    slot_runs = []
    try:
        ready = False
        for _ in range(wait):
            if p.poll() is not None:
                raise RuntimeError(f"slot {slot} arm {arm} exited early rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise TimeoutError(f"slot {slot} arm {arm} health timeout")
        load_s = round(time.time() - t_load0, 2)
        # Warmup
        wb = json.dumps({"prompt": "Hello world.", "n_predict": 4, "temperature": 0, "seed": 1, "cache_prompt": False}).encode()
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", wb, {"Content-Type": "application/json"}), timeout=120).read()
        for name, ptoks, ntok in WORKLOADS:
            if max_cpu_temp() >= TEMP_LIMIT_C:
                print(f"[GUARD] temp={max_cpu_temp()}C >= {TEMP_LIMIT_C}C, aborting", flush=True)
                break
            prompt = ("The sparse mixture of experts architecture routes tokens across specialized subnetworks. " * max(1, ptoks // 14))
            body = json.dumps({"prompt": prompt, "n_predict": ntok, "temperature": 0, "seed": 42, "cache_prompt": False}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
            t0 = time.perf_counter()
            out = json.loads(urllib.request.urlopen(req, timeout=300).read())
            req_wall = round(time.perf_counter() - t0, 3)
            tm = out.get("timings", {})
            ns = parse_numastat(subprocess.run(["numastat", "-p", str(p.pid)], capture_output=True, text=True).stdout)
            row = {
                "slot": slot, "arm": arm, "workload": name, "load_s": load_s,
                "wall_s": req_wall,
                "prompt_n": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
                "prompt_tps": round(tm.get("prompt_per_second", 0.0), 2),
                "pred_n": tm.get("predicted_n"), "pred_ms": round(tm.get("predicted_ms", 0.0), 1),
                "pred_tps": round(tm.get("predicted_per_second", 0.0), 2),
                "sha256": sha(out.get("content", "")), "numastat": ns,
                "locality_2_3": round(locality(ns), 4), "temp_c": round(max_cpu_temp(), 2),
            }
            print(f"[PINNED slot={slot} arm={arm} {name:6s}] pp={row['prompt_tps']:7.2f} tg={row['pred_tps']:6.2f} loc23={row['locality_2_3']:.3f} temp={row['temp_c']}C sha={row['sha256'][:10]}", flush=True)
            slot_runs.append(row)
        return slot_runs
    finally:
        p.terminate()
        try:
            p.wait(20)
        except Exception:
            p.kill()
            p.wait()
        lf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--gpu-layers", type=int, default=12)
    ap.add_argument("--out", default="/mnt/raid0/llm/tmp/s1_ds41f_pinned/KERNEL-DS41F-PINNED-EXPERT-AB-1.json")
    a = ap.parse_args()
    order = abba_order()
    if not a.execute:
        print(json.dumps({"dry_run": True, "order": order, "gpu_layers": a.gpu_layers, "workloads": [w[0] for w in WORKLOADS]}))
        return 0
    t0, runs, tmax = time.time(), [], 0.0
    for slot, arm in enumerate(order):
        if max_cpu_temp() >= TEMP_LIMIT_C:
            print("guard stop", flush=True)
            break
        sruns = run_slot(arm, slot, 18335 + slot, gpu_layers=a.gpu_layers)
        for r in sruns:
            tmax = max(tmax, r["temp_c"])
            runs.append(r)
    rec = {"task": "KERNEL-DS41F-PINNED-EXPERT-AB-1", "order": order, "gpu_layers": a.gpu_layers,
           "runs": runs, "parity": greedy_parity(runs), "max_cpu_temp_c": tmax, "wall_s": round(time.time() - t0, 2)}
    rec["errors"] = validate_receipt(rec)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"WROTE {a.out} parity={rec['parity']} max_temp={tmax}C errors={rec['errors']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
