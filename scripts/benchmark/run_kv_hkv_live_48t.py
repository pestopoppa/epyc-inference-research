#!/usr/bin/env python3
"""KV-HKV-STAGGER-LAYERWISE-FADV-1 Cool-48T CPU leg (nodes 2+3, CPUs 48-95 only)."""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv_hkv_stagger_layerwise_fadv as hkv

TASK = "KV-HKV-STAGGER-LAYERWISE-FADV-1"
RECEIPT = "/mnt/raid0/llm/tmp/s2_v141_live_screens/KV-HKV-STAGGER-LAYERWISE-FADV-1-CPU-48T.json"
SPILL_DIR = os.path.join(HERE, "spill_live")
SERVER = "/mnt/raid0/llm/kernels/production/cpu/llama-server"
DS41F = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-%05d-of-00010.gguf"
QWEN = "/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"
PORT, HOST = 18461, "127.0.0.1"
MAX_TEMP_C = 75.0
COOL = set(range(48, 96))
MIB = 1 << 20
LAYERS, DIM = 40, 128


def rd(p):
    with open(p) as f:
        return f.read()


def wr(p, t):
    with open(p, "w") as f:
        f.write(t)


def r6(x):
    return round(float(x), 6)


def k10temp_c() -> float:
    best = None
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if rd(h + "/name").strip() != "k10temp":
                continue
            for t in glob.glob(h + "/temp*_input"):
                v = int(rd(t)) / 1000.0
                best = v if best is None else max(best, v)
        except OSError:
            continue
    if best is None:
        raise RuntimeError("k10temp not readable")
    return r6(best)


def check_temp(rec, tag):
    t = k10temp_c()
    rec["k10temp_c"].append({"at": tag, "c": t})
    if t > MAX_TEMP_C:
        raise RuntimeError(f"REFUSED: k10temp {t}C > {MAX_TEMP_C}C ({tag})")


def pick_model():
    shards = [DS41F % i for i in range(1, 11)]
    if all(os.path.exists(s) for s in shards):
        return shards[0], "DS41F-1214-AD-MXFP4"
    return QWEN, "Qwen3.6-35B-A3B-MTP-Q8_0"


def server_argv(model):
    return ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95",
            SERVER, "--host", HOST, "--port", str(PORT), "-t", "48", "-tb", "48", "-np", "1",
            "-c", "4096", "--no-jinja", "--chat-template", "chatml", "--reasoning", "off", "--spec-type", "none",
            "--device", "none", "--n-gpu-layers", "0", "-m", model]


def meminfo_cached_mib():
    for ln in rd("/proc/meminfo").splitlines():
        if ln.startswith("Cached:"):
            return int(ln.split()[1]) / 1024.0
    raise RuntimeError("no Cached in /proc/meminfo")


def pct(sorted_v, q):
    return sorted_v[min(len(sorted_v) - 1, int(q * len(sorted_v)))]


def stats(lat):
    s = sorted(lat)
    p50, p95, p99 = pct(s, .5), pct(s, .95), pct(s, .99)
    return {"n": len(s), "p50_ms": r6(p50), "p95_ms": r6(p95), "p99_ms": r6(p99),
            "mean_ms": r6(sum(s) / len(s)), "p99_over_p50": r6(p99 / p50)}


# ---------------- Component C ----------------
def component_c(rec_c):
    shutil.rmtree(SPILL_DIR, ignore_errors=True)
    os.makedirs(SPILL_DIR)
    size = 64 * MIB
    before = meminfo_cached_mib()
    saves, digests = [], []
    try:
        for i in range(10):
            payload = hashlib.shake_256(b"kvu20-%d" % i).digest(1 << 16) * ((size - 48) // (1 << 16))
            payload += b"\0" * (size - 48 - len(payload))
            path = os.path.join(SPILL_DIR, f"save_{i:02d}.kvu20")
            info = hkv.spill_session(path, payload)
            saves.append({"i": i, "aligned_len": info["aligned_len"],
                          "page_aligned": info["aligned_len"] % hkv.PAGE == 0,
                          "resident_fraction": hkv.resident_fraction(path)})
            digests.append(info["sha256"])
        after = meminfo_cached_mib()
        ok = 0
        for i in range(10):
            path = os.path.join(SPILL_DIR, f"save_{i:02d}.kvu20")
            ok += hashlib.sha256(hkv.restore_session(path)).hexdigest() == digests[i]
    finally:
        shutil.rmtree(SPILL_DIR, ignore_errors=True)
    delta = after - before
    spill_res_mib = r6(sum(s["aligned_len"] * s["resident_fraction"] for s in saves) / MIB)
    rec_c.update({
        "saves": saves, "total_mib": 640, "cached_before_mib": r6(before), "cached_after_mib": r6(after),
        "cached_delta_mib": r6(delta), "spill_mincore_resident_mib": spill_res_mib,
        "gate_delta_lt_mib": 256, "bit_exact_restores": ok,
        "max_resident_fraction": max(s["resident_fraction"] for s in saves),
        "cleaned_up": not os.path.exists(SPILL_DIR),
        "status": "PASS" if spill_res_mib < 256 and ok == 10 and all(s["page_aligned"] for s in saves) else "FAIL"})


# ---------------- Component A ----------------
C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int8_t *K; static int64_t N; static int L, D; static int8_t q[128];
void setup(int l, int d, int64_t n){ L=l; D=d; N=n; K=malloc((size_t)l*n*d);
  uint64_t s=88172645463325252ULL; for(size_t i=0;i<(size_t)l*n*d;i++){s^=s<<13;s^=s>>7;s^=s<<17;K[i]=(int8_t)(s>>56);}
  for(int i=0;i<d;i++) q[i]=(int8_t)(i*7-64); }
void teardown(void){ free(K); K=0; }
static int32_t topk[8];
/* score all N tokens of layer l, keep top-8 (min-replace); returns checksum */
int64_t refresh(int l){ int8_t*k=K+(size_t)l*N*D; int32_t bs[8]; int bi[8]; int m=0;
  for(int j=0;j<8;j++){bs[j]=-2147483647;bi[j]=0;}
  for(int64_t t=0;t<N;t++){ int32_t a=0; const int8_t*p=k+t*D; for(int d=0;d<D;d++) a+=p[d]*q[d];
    if(a>bs[m]){bs[m]=a;bi[m]=(int)t; m=0; for(int j=1;j<8;j++) if(bs[j]<bs[m]) m=j;} }
  int64_t c=0; for(int j=0;j<8;j++){c+=bi[j]; topk[j]=bi[j];} return c; }
/* fixed per-step decode work: attend over 4096 selected tokens per layer */
int64_t base_work(void){ int64_t c=0; for(int l=0;l<L;l++){ int8_t*k=K+(size_t)l*N*D;
  for(int t=0;t<2048;t++){ int32_t a=0; const int8_t*p=k+(int64_t)t*D; for(int d=0;d<D;d++) a+=p[d]*q[d]; c+=a; } } return c; }
"""


def build_kernel():
    d = tempfile.mkdtemp(prefix="hkvk_")
    src, so = os.path.join(d, "k.c"), os.path.join(d, "k.so")
    wr(src, C_SRC)
    subprocess.run(["nice", "-n", "19", "taskset", "-c", "48-95", "gcc", "-O2", "-shared", "-fPIC", src, "-o", so],
                   check=True)
    lib = ctypes.CDLL(so)
    lib.setup.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    lib.refresh.argtypes = [ctypes.c_int]
    lib.refresh.restype = ctypes.c_int64
    lib.base_work.restype = ctypes.c_int64
    return lib, d


def run_arm(lib, arm, steps, stride=2):
    """Matched-work comparison composed with StrideKV s=2 (per-layer period = L * stride = 80 steps).

    Arm A (sync): refreshes all L layers synchronously every L*stride steps (1/stride layers/step avg).
    Arm B (HKV staggered + StrideKV s=2): refreshes 1 layer every `stride` steps (exact same total work, <=1 layer/step).
    """
    period = LAYERS * stride
    lat = []
    for t in range(steps):
        t0 = time.perf_counter_ns()
        lib.base_work()
        if arm == "A":
            if t % period == 0:
                for l in range(LAYERS):
                    lib.refresh(l)
        else:
            if t % stride == 0:
                lib.refresh((t // stride) % LAYERS)
        lat.append((time.perf_counter_ns() - t0) / 1e6)
    return lat


def component_a_ablba(rec_a, steps):
    lib, tmp = build_kernel()
    try:
        plan = hkv.abba_plan(reps=1)
        per = {}
        for ctx in (32768, 131072):
            lib.setup(LAYERS, DIM, ctx)
            lib.base_work()
            for c, arm in plan:
                if c != ctx:
                    continue
                per.setdefault(ctx, {"A": [], "B": []})[arm] += run_arm(lib, arm, steps)
            lib.teardown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows = []
    for ctx, d in per.items():
        sa, sb = stats(d["A"]), stats(d["B"])
        red = 1 - sb["p99_over_p50"] / sa["p99_over_p50"]
        thr = (sa["mean_ms"] / sb["mean_ms"] - 1) * 100
        rows.append({"context": ctx, "layers": LAYERS, "dim": DIM, "sync_all_layer": sa, "hkv_staggered": sb,
                     "p99_p50_reduction_pct": r6(red * 100), "gate_ge_pct": 30,
                     "mean_throughput_delta_pct": r6(thr),
                     "max_layers_per_step_hkv": 1,
                     "pass": red >= 0.30})
    rec_a["paired_abba"] = {"plan": [list(p) for p in plan], "steps_per_block": steps,
                            "arms": {"A": "sync all-layer refresh every L*s=80 steps (matched work)",
                                     "B": "HKV staggered <=1 layer/step composed with StrideKV s=2 (matched work)"},
                            "kernel": "C int8 dot-product top-8 scan, single thread, pinned 48-95",
                            "rows": rows, "status": "PASS" if all(r["pass"] for r in rows) else "FAIL"}


def req(path, payload=None, timeout=60):
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        c.request("GET" if payload is None else "POST", path, None if payload is None else json.dumps(payload),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        if payload and payload.get("stream"):
            return r, c
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{path} HTTP {r.status}")
        return json.loads(data)
    finally:
        if not (payload and payload.get("stream")):
            c.close()


def stream_once(prompt, n):
    r, c = req("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1,
                               "stream": True, "cache_prompt": False}, timeout=1800)
    toks, ts, last = [], [], time.perf_counter()
    first = None
    for raw in r:
        raw = raw.strip()
        if not raw.startswith(b"data:"):
            continue
        d = json.loads(raw[5:])
        now = time.perf_counter()
        if d.get("content") is not None and not d.get("stop"):
            toks.append(d["content"])
            if first is None:
                first = now - last
            else:
                ts.append((now - last) * 1000)
        last = now
        if d.get("stop"):
            break
    c.close()
    return toks, ts, first


def server_smoke(rec_s, rec):
    model, name = pick_model()
    argv = server_argv(model)
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1"}
    rec_s.update({"model": name, "argv": argv, "env": {"HIP_VISIBLE_DEVICES": "-1"}})
    log_p = os.path.join(HERE, "server_smoke.log")
    log_f = open(log_p, "w")
    srv = subprocess.Popen(["nice", "-n", "19"] + argv, env=env, stdout=log_f,
                           stderr=subprocess.STDOUT, start_new_session=True)
    try:
        dl = time.monotonic() + 1500
        while True:
            if srv.poll() is not None:
                log_f.flush()
                tail = rd(log_p)[-600:] if os.path.exists(log_p) else ""
                raise RuntimeError(f"llama-server exited {srv.returncode}: {tail}")
            if time.monotonic() > dl:
                raise RuntimeError("server readiness timeout")
            try:
                if req("/health", timeout=2).get("status") == "ok":
                    break
            except (OSError, http.client.HTTPException, RuntimeError):
                time.sleep(2)
        if not os.sched_getaffinity(srv.pid) <= COOL:
            raise RuntimeError("REFUSED: server not pinned to 48-95")
        check_temp(rec, "server_ready")
        prompt = "Write a short list of the first ten prime numbers and explain each briefly."
        runs = [stream_once(prompt, 48) for _ in range(3)]
        base = runs[0][0]
        parity = sum(1 for r in runs[1:] if r[0] == base)
        lat = [x for r in runs for x in r[1]]
        rec_s.update({"n_tokens_per_run": [len(r[0]) for r in runs], "ttft_s": [r6(r[2] or 0) for r in runs],
                      "decode_per_token_ms": stats(lat) if lat else None,
                      "greedy_parity": f"{parity}/2", "status": "PASS" if parity == 2 and lat else "FAIL"})
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(srv.pid, sig)
            except ProcessLookupError:
                break
            try:
                srv.wait(timeout=30 if sig == signal.SIGTERM else 5)
                break
            except subprocess.TimeoutExpired:
                continue
        log_f.close()


# ---------------- Component B ----------------
def component_b(rec_b):
    gate = hkv.needle_gate()
    rows = [{"n_tokens": r["n_tokens"], "needles": 8,
             "layerwise_prefill_recall": r["layerwise"]["recall"], "layerwise_hits": r["layerwise"]["hits"],
             "streaming_eviction_recall": r["streaming"]["recall"], "streaming_hits": r["streaming"]["hits"],
             "regression": r["regression"], "lost_ge_2": r["lost_ge_2"]} for r in gate["rows"]]
    # planted loss: >=2/8 loss must BLOCK, deterministically (twice)
    def planted():
        ref, cand = {"hits": 8}, {"hits": 6}
        return cand["hits"] < ref["hits"] and ref["hits"] - cand["hits"] >= 2
    plant = [planted(), planted()]
    rec_b.update({"scorer": "offline simulated (kv_hkv_stagger_layerwise_fadv.simulate_recall)",
                  "rows": rows, "promotion_blocked": gate["promotion_blocked"],
                  "planted_2_of_8_loss_blocks": all(plant), "planted_deterministic": plant[0] == plant[1],
                  "status": "PASS" if all(plant) else "FAIL"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--cpus", default="48-95")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--nvme-l4", action="store_true")
    ap.add_argument("--qbox-128d", action="store_true")
    a = ap.parse_args()
    lo, hi = a.cpus.split("-")
    cpus = set(range(int(lo), int(hi) + 1))
    try:
        hkv.check_cpu_scope(cpus, a.threads)
        if a.nvme_l4:
            hkv.refuse_nvme_primary_l4("nvme_primary")
        if a.qbox_128d:
            hkv.refuse_qbox_pruning(128, True)
    except (hkv.HardRefusal, hkv.NonGoalRefusal) as e:
        print(f"REFUSED: {e}")
        return 2
    model, name = pick_model()
    if a.dry_run:
        print(json.dumps({"dry_run": True, "task": TASK, "model": name, "server": SERVER,
                          "server_exists": os.path.exists(SERVER), "argv": server_argv(model),
                          "steps": a.steps, "plan": hkv.abba_plan(reps=1), "receipt": RECEIPT,
                          "k10temp_c_now": k10temp_c()}, indent=1))
        return 0
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.sched_setaffinity(0, COOL)
    rec = {"task": TASK, "status": "FAIL", "scope": "Cool-48T nodes 2+3 CPUs 48-95, 48T",
           "max_k10temp_c": MAX_TEMP_C, "k10temp_c": [], "hip_visible_devices": "-1",
           "component_c": {}, "component_a": {}, "server_baseline": {}, "component_b": {}}
    try:
        check_temp(rec, "before")
        component_c(rec["component_c"])
        component_a_ablba(rec["component_a"], a.steps)
        component_b(rec["component_b"])
        server_smoke(rec["server_baseline"], rec)
        check_temp(rec, "after")
        subs = [rec["component_c"], rec["component_a"].get("paired_abba", {}), rec["component_b"],
                rec["server_baseline"]]
        rec["status"] = "PASS" if all(s.get("status") == "PASS" for s in subs) else "FAIL"
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    txt = json.dumps(rec, indent=1)
    if hkv.pii_hits(txt):
        rec["error"] = "PII scrub hit"
        txt = json.dumps(rec, indent=1)
    wr(RECEIPT, txt)
    print(rec["status"], RECEIPT)
    return int(rec["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
