#!/usr/bin/env python3
"""KERNEL-MMID-ADAPTIVE-WAVES-LDS-1: test-backend-ops exactness + paired MI210 ABBA + rocprofv3."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path("/mnt/raid0/llm/tmp/s1_builds/mmid_adaptive_hip/bin")
OUT_DIR = Path("/mnt/raid0/llm/tmp/s1_mmid_adaptive")
QWEN4_Q8 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
QWEN4_Q4 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
QWEN4_DF = "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
HIP_DEV = 0
PORT = 18315


def make_env(adaptive: int) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:/opt/rocm/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["HIP_VISIBLE_DEVICES"] = str(HIP_DEV)
    env["GGML_HIP_MMID_ADAPTIVE"] = str(adaptive)
    return env


def run_tbo() -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(BIN_DIR / "test-backend-ops"), "test", "-b", "ROCm0", "-o", "MUL_MAT_ID"],
        env=make_env(1), capture_output=True, text=True, timeout=600,
    )
    wall = round(time.perf_counter() - t0, 2)
    out = p.stdout + "\n" + p.stderr
    (OUT_DIR / "tbo_mul_mat_id.log").write_text(out)
    m = re.search(r"(\d+)/(\d+)\s+tests passed", out)
    passed = int(m.group(1)) if m else 0
    total = int(m.group(2)) if m else 0
    print(f"[TBO MUL_MAT_ID adaptive=1] rc={p.returncode} {passed}/{total} wall={wall}s", flush=True)
    return {"rc": p.returncode, "passed": passed, "total": total, "wall_s": wall}


def run_bench_slot(model: str, adaptive: int) -> dict:
    # Sweep decode (tg128) + small-batch verify shapes (pp8, pp16, pp32, pp64 -> distinct experts <=19 vs >19!)
    cmd = [
        str(BIN_DIR / "llama-bench"),
        "-m", model, "-ngl", "99", "-fa", "1", "-r", "3",
        "-p", "8,16,32,64,512", "-n", "128", "-o", "jsonl",
    ]
    p = subprocess.run(cmd, env=make_env(adaptive), capture_output=True, text=True, timeout=600, check=True)
    rows = {}
    for line in p.stdout.splitlines():
        if not line.strip().startswith("{"):
            continue
        d = json.loads(line)
        key = f"pp{d['n_prompt']}" if d["n_prompt"] else f"tg{d['n_gen']}"
        rows[key] = {"avg_ts": round(d["avg_ts"], 2), "stddev_ts": round(d["stddev_ts"], 2)}
    return rows


def run_batched_slot(model: str, adaptive: int, n_parallel: int) -> dict:
    cmd = [
        str(BIN_DIR / "llama-batched-bench"),
        "-m", model, "-ngl", "99", "-fa", "on", "-c", "8192",
        "-npp", "128", "-ntg", "64", "-npl", str(n_parallel),
    ]
    p = subprocess.run(cmd, env=make_env(adaptive), capture_output=True, text=True, timeout=300, check=True)
    out = p.stdout + "\n" + p.stderr
    # Parse table row: |  PP |  TG |  B |  N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |
    pp_ts = tg_ts = None
    for line in out.splitlines():
        if re.match(rf"\|\s*128\s*\|\s*64\s*\|\s*{n_parallel}\s*\|", line):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 8:
                pp_ts = float(cols[5])
                tg_ts = float(cols[7])
    return {"np": n_parallel, "pp_ts": pp_ts, "tg_ts": tg_ts}


def run_dflash_verify_slot(adaptive: int) -> dict:
    cmd = [
        str(BIN_DIR / "llama-server"),
        "-m", QWEN4_Q8, "-md", QWEN4_DF,
        "--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
        "-ngl", "99", "-ngld", "99", "-c", "8192", "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified",
        "--reasoning", "off", "-t", "4", "-tb", "4",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    lf = (OUT_DIR / f"srv_df_a{adaptive}.log").open("wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=make_env(adaptive))
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"srv exited rc={proc.returncode}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.4)
        prompts = [
            "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq.",
            "Write a JSON schema for a distributed task queue with priorities, retries, and dead-letter topics.",
            "Explain how CDNA2 wave64 scheduling and LDS bank conflicts interact in sparse MoE GEMV kernels.",
        ]
        # Warmup
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 8, "temperature": 0.0, "seed": 42, "cache_prompt": False}).encode(),
            {"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=120).read()
        tps_list, texts = [], []
        tot_dn = tot_da = 0
        for pr in prompts:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json.dumps({"messages": [{"role": "user", "content": pr}], "max_tokens": 192, "temperature": 0.0, "seed": 42, "cache_prompt": False}).encode(),
                {"Content-Type": "application/json"},
            )
            body = json.loads(urllib.request.urlopen(req, timeout=180).read())
            t = body.get("timings", {})
            tps_list.append(round(t.get("predicted_per_second", 0.0), 2))
            tot_dn += t.get("draft_n", 0)
            tot_da += t.get("draft_n_accepted", 0)
            texts.append(body["choices"][0]["message"].get("content", ""))
        import hashlib
        return {
            "adaptive": adaptive,
            "mean_tps": round(sum(tps_list) / len(tps_list), 2),
            "per_prompt_tps": tps_list,
            "draft_n": tot_dn,
            "draft_acc": tot_da,
            "accept_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
            "greedy_sha12": hashlib.sha256("||".join(texts).encode()).hexdigest()[:12],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        lf.close()


def run_rocprof_trace(adaptive: int) -> dict:
    pdir = OUT_DIR / f"prof_a{adaptive}"
    pdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rocprofv3", "--kernel-trace", "--stats", "-d", str(pdir), "-o", f"mmid_a{adaptive}", "--",
        str(BIN_DIR / "llama-bench"), "-m", QWEN4_Q4, "-ngl", "99", "-fa", "1", "-r", "1", "-p", "16", "-n", "32",
    ]
    subprocess.run(cmd, env=make_env(adaptive), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    stats = sorted(pdir.glob("*kernel_stats*.csv"))
    top = []
    if stats:
        import csv
        with stats[0].open() as f:
            for r in list(csv.DictReader(f))[:12]:
                top.append({
                    "name": r.get("Name", "")[:70],
                    "calls": int(r.get("Calls", 0)),
                    "total_ns": int(float(r.get("TotalDurationNs", 0))),
                    "pct": float(r.get("Percentage", 0)),
                })
    return {"stats_file": str(stats[0]) if stats else None, "top_kernels": top}


def main():
    tbo = run_tbo()
    assert tbo["rc"] == 0, f"TBO MUL_MAT_ID failed: {tbo}"

    # Paired ABBA on Qwen4-35B-A3B Q4_K_M & Q8_0 (0=baseline, 1=adaptive)
    abba_q4, abba_q8, abba_batched, abba_df = [], [], [], []
    for slot, ad in enumerate([0, 1, 1, 0]):
        r4 = run_bench_slot(QWEN4_Q4, ad)
        abba_q4.append({"slot": slot, "adaptive": ad, "bench": r4})
        print(f"[Q4 slot={slot} ad={ad}] { {k: v['avg_ts'] for k, v in r4.items()} }", flush=True)
    for slot, ad in enumerate([0, 1, 1, 0]):
        r8 = run_bench_slot(QWEN4_Q8, ad)
        abba_q8.append({"slot": slot, "adaptive": ad, "bench": r8})
        print(f"[Q8 slot={slot} ad={ad}] { {k: v['avg_ts'] for k, v in r8.items()} }", flush=True)
    for slot, ad in enumerate([0, 1, 1, 0]):
        b4 = run_batched_slot(QWEN4_Q4, ad, 4)
        b8 = run_batched_slot(QWEN4_Q4, ad, 8)
        abba_batched.append({"slot": slot, "adaptive": ad, "np4": b4, "np8": b8})
        print(f"[BATCHED Q4 slot={slot} ad={ad}] np4_tg={b4['tg_ts']} np8_tg={b8['tg_ts']}", flush=True)
    for slot, ad in enumerate([0, 1, 1, 0]):
        df = run_dflash_verify_slot(ad)
        abba_df.append({"slot": slot, **df})
        print(f"[DFLASH Q8 slot={slot} ad={ad}] mean_tps={df['mean_tps']} acc={df['accept_rate']} sha={df['greedy_sha12']}", flush=True)

    prof0 = run_rocprof_trace(0)
    prof1 = run_rocprof_trace(1)

    def summarize(recs, key_fn):
        a0 = [key_fn(r) for r in recs if r["adaptive"] == 0]
        a1 = [key_fn(r) for r in recs if r["adaptive"] == 1]
        m0 = sum(a0) / len(a0)
        m1 = sum(a1) / len(a1)
        return {"off_mean": round(m0, 2), "on_mean": round(m1, 2), "delta_pct": round((m1 - m0) / m0 * 100.0, 2) if m0 else 0.0}

    summary = {
        "q4_tg128": summarize(abba_q4, lambda r: r["bench"]["tg128"]["avg_ts"]),
        "q4_pp8": summarize(abba_q4, lambda r: r["bench"]["pp8"]["avg_ts"]),
        "q4_pp16": summarize(abba_q4, lambda r: r["bench"]["pp16"]["avg_ts"]),
        "q4_pp32": summarize(abba_q4, lambda r: r["bench"]["pp32"]["avg_ts"]),
        "q4_pp64": summarize(abba_q4, lambda r: r["bench"]["pp64"]["avg_ts"]),
        "q8_tg128": summarize(abba_q8, lambda r: r["bench"]["tg128"]["avg_ts"]),
        "q8_pp16": summarize(abba_q8, lambda r: r["bench"]["pp16"]["avg_ts"]),
        "q4_batched_np4_tg": summarize(abba_batched, lambda r: r["np4"]["tg_ts"] or 0.0),
        "q4_batched_np8_tg": summarize(abba_batched, lambda r: r["np8"]["tg_ts"] or 0.0),
        "q8_dflash2_verify_tps": summarize(abba_df, lambda r: r["mean_tps"]),
        "dflash2_greedy_parity": len({r["greedy_sha12"] for r in abba_df}) == 1,
    }
    rec = {
        "schema": "epyc.kernel.mmid_adaptive_waves_lds.mi210.v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary_dir": str(BIN_DIR),
        "base_commit": "3be46ad2a",
        "tbo_mul_mat_id": tbo,
        "summary": summary,
        "abba_q4": abba_q4,
        "abba_q8": abba_q8,
        "abba_batched": abba_batched,
        "abba_dflash2": abba_df,
        "rocprofv3_off": prof0,
        "rocprofv3_on": prof1,
    }
    out_p = OUT_DIR / "KERNEL-MMID-ADAPTIVE-WAVES-LDS-1-MI210.json"
    out_p.write_text(json.dumps(rec, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2))
    print("WROTE", out_p)


if __name__ == "__main__":
    main()
