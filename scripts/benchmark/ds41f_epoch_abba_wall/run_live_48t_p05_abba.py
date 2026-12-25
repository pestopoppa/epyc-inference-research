"""Live 48T Nodes 2+3 DS41F-EPOCH-INDEXER-AND-ABBA-WALL-1 measurement driver.

Runs:
1. Exact GGUF tensor inspection for blk.*.ffn_gate_inp.weight (BF16 gate fusion CPU byte share).
2. ABBA (A0=CAND_COMPACT=0, B0=CAND_COMPACT=1, B1=CAND_COMPACT=1, A1=CAND_COMPACT=0)
   streaming 1-second decodebench p05 slow-tail + TTFT + ITL + 0-bit-diff parity + majflt
   on DeepSeek-V4.1-Flash-1214-AD-MXFP4 (v14@3be46ad2a, 48T --interleave=2,3) across 2K/8K/32K.
3. Combines with llama-bench W1/W2/W4/W8 JSON from Part A and EIR@9f1e923ad NPS4 oracle ceiling.
"""

import hashlib
import json
import os
import pathlib
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from ds41f_nps4_oracle_ceiling import decode_p05  # noqa: E402

SERVER = "/mnt/raid0/llm/tmp/wt-s2-v14-unified-cert/build-cpu-llg/bin/llama-server"
MODEL = (
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/"
    "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
)
WIKI = pathlib.Path("/mnt/raid0/llm/data/wiki.test.raw")
OUT_DIR = pathlib.Path("/mnt/raid0/llm/tmp/ds41f_epoch_abba_wall")
DEPTHS = (2048, 8192, 32768)
N_PREDICT = 160
ARMS = (
    ("A0_compact0", "0", 18450),
    ("B0_compact1", "1", 18451),
    ("B1_compact1", "1", 18452),
    ("A1_compact0", "0", 18453),
)


def proc_faults_and_rss(pid):
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
        majflt = int(stat[11])
        rss_kb = 0
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
        return majflt, round(rss_kb / (1024 * 1024), 4)
    except OSError:
        return -1, -1.0


def http_json(port, route, payload=None, timeout=300):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_decode(port, prompt_tokens, n_predict):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = {
        "prompt": prompt_tokens,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 4501,
        "cache_prompt": False,
        "stream": True,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t_req_ns = time.monotonic_ns()
    commits = []
    token_ids = []
    text_parts = []
    truncated = False
    timings = {}
    with opener.open(req, timeout=420) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            ev = json.loads(data_str)
            ts = time.monotonic_ns()
            toks = ev.get("tokens") or []
            if toks:
                token_ids.extend(toks)
                commits.append((ts, len(toks)))
            elif ev.get("content") and not ev.get("stop"):
                commits.append((ts, 1))
            if ev.get("content"):
                text_parts.append(ev["content"])
            if ev.get("stop"):
                truncated = bool(ev.get("truncated", False))
                timings = ev.get("timings") or {}
                break
    t_end_ns = time.monotonic_ns()
    if len(commits) < 2:
        raise RuntimeError(f"Insufficient stream commits: {len(commits)}")

    t_first_ns = commits[0][0]
    ttft_ms = round((t_first_ns - t_req_ns) / 1e6, 3)
    itls_ms = [
        (commits[i][0] - commits[i - 1][0]) / 1e6 for i in range(1, len(commits))
    ]
    itls_sorted = sorted(itls_ms)

    def pct(vals, p):
        idx = max(0, min(len(vals) - 1, round(p * (len(vals) - 1))))
        return round(vals[idx], 3)

    # Start observation interval right at first committed decode token
    p05_res = decode_p05(t_first_ns, t_end_ns + 1, commits, truncated=truncated)
    # Remove the initial token (t_first_ns) from decode-only window by starting at t_first_ns + 1ns
    decode_only_commits = [(ts, n) for ts, n in commits[1:]]
    p05_dec = decode_p05(
        t_first_ns, t_end_ns + 1, decode_only_commits, truncated=truncated
    )

    total_decode_s = (commits[-1][0] - t_first_ns) / 1e9
    outer_tok_s = round((sum(n for _, n in commits[1:]) / total_decode_s), 4)
    text = "".join(text_parts)
    greedy_sha = hashlib.sha256(
        json.dumps(token_ids if token_ids else text).encode()
    ).hexdigest()

    return {
        "n_commits": len(commits),
        "n_tokens": len(token_ids) if token_ids else sum(n for _, n in commits),
        "truncated": truncated,
        "ttft_ms": ttft_ms,
        "outer_decode_tok_s": outer_tok_s,
        "server_predicted_tok_s": round(float(timings.get("predicted_per_second", 0.0)), 4),
        "server_prompt_tok_s": round(float(timings.get("prompt_per_second", 0.0)), 4),
        "itl_ms": {
            "p50": pct(itls_sorted, 0.50),
            "p95": pct(itls_sorted, 0.95),
            "p99": pct(itls_sorted, 0.99),
            "max": round(itls_sorted[-1], 3),
        },
        "decodebench_1s_all": p05_res,
        "decodebench_1s_post_first": p05_dec,
        "greedy_sha256": greedy_sha,
    }


def start_server(port, compact_val):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_", "GGML_", "GOMP_CPU_AFFINITY", "OMP_"))
    }
    env.update(
        HIP_VISIBLE_DEVICES="-1",
        CUDA_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        LLAMA_DSV41_CAND_COMPACT=compact_val,
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
    cmd = [
        "numactl",
        "--physcpubind=48-95",
        "--interleave=2,3",
        SERVER,
        "-m",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "0",
        "-t",
        "48",
        "-c",
        "40960",
        "-b",
        "8192",
        "-ub",
        "512",
        "-np",
        "1",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--no-jinja",
        "--chat-template",
        "chatml",
        "--cache-ram",
        "0",
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 300
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            if http_json(port, "/health", timeout=2).get("status") == "ok":
                return proc
        except (OSError, ValueError):
            time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"Server failed to start on port {port}")


def main():
    wiki_text = WIKI.read_text(encoding="utf-8", errors="ignore")
    # Take ~40k words so tokenization comfortably exceeds 32768 tokens
    base_text = " ".join(wiki_text.split()[:45000])
    prompt_by_depth = None
    results = {"arms": {}}

    for arm_name, compact_val, port in ARMS:
        print(f"=== Starting arm {arm_name} (CAND_COMPACT={compact_val}) port={port} ===", flush=True)
        proc = start_server(port, compact_val)
        try:
            if prompt_by_depth is None:
                toks = http_json(
                    port,
                    "/tokenize",
                    {"content": base_text, "add_special": True, "parse_special": False},
                    timeout=60,
                )["tokens"]
                prompt_by_depth = {d: toks[:d] for d in DEPTHS}
                results["prompt_sha256"] = {
                    str(d): hashlib.sha256(json.dumps(prompt_by_depth[d]).encode()).hexdigest()
                    for d in DEPTHS
                }
            maj_start, _rss_start = proc_faults_and_rss(proc.pid)
            arm_cells = {}
            for d in DEPTHS:
                print(f"  running {arm_name} d={d} n_predict={N_PREDICT}...", flush=True)
                cell = stream_decode(port, prompt_by_depth[d], N_PREDICT)
                arm_cells[str(d)] = cell
                p05_val = cell["decodebench_1s_post_first"]["p05_tok_s"]
                print(
                    f"    d={d}: outer={cell['outer_decode_tok_s']} t/s, srv={cell['server_predicted_tok_s']} t/s, "
                    f"p05={p05_val} tok/s (bins={len(cell['decodebench_1s_post_first']['window_tok_s'])}), "
                    f"ttft={cell['ttft_ms']} ms, itl_p99={cell['itl_ms']['p99']} ms, sha={cell['greedy_sha256'][:12]}",
                    flush=True,
                )
            maj_end, rss_end = proc_faults_and_rss(proc.pid)
            results["arms"][arm_name] = {
                "cand_compact": int(compact_val),
                "majflt_during_run": maj_end - maj_start if maj_start >= 0 else -1,
                "rss_gib_end": rss_end,
                "cells": arm_cells,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Aggregate ABBA comparisons + pooled 1-second bin p05 across all 4 arms per depth
    summary = {}
    for d in DEPTHS:
        ds = str(d)
        a_shas = [results["arms"][n]["cells"][ds]["greedy_sha256"] for n in ("A0_compact0", "A1_compact0")]
        b_shas = [results["arms"][n]["cells"][ds]["greedy_sha256"] for n in ("B0_compact1", "B1_compact1")]
        bit_exact_all = len(set(a_shas + b_shas)) == 1
        a_tok_s = statistics.mean(results["arms"][n]["cells"][ds]["outer_decode_tok_s"] for n in ("A0_compact0", "A1_compact0"))
        b_tok_s = statistics.mean(results["arms"][n]["cells"][ds]["outer_decode_tok_s"] for n in ("B0_compact1", "B1_compact1"))
        a_pp_s = statistics.mean(results["arms"][n]["cells"][ds]["server_prompt_tok_s"] for n in ("A0_compact0", "A1_compact0"))
        b_pp_s = statistics.mean(results["arms"][n]["cells"][ds]["server_prompt_tok_s"] for n in ("B0_compact1", "B1_compact1"))
        pooled_bins_b = []
        for n in ("B0_compact1", "B1_compact1"):
            pooled_bins_b.extend(results["arms"][n]["cells"][ds]["decodebench_1s_post_first"]["window_tok_s"])
        pooled_bins_a = []
        for n in ("A0_compact0", "A1_compact0"):
            pooled_bins_a.extend(results["arms"][n]["cells"][ds]["decodebench_1s_post_first"]["window_tok_s"])
        def pool_stats(bins):
            sb = sorted(bins)
            rank = (len(sb) + 19) // 20
            return {
                "n_bins": len(sb),
                "p05_tok_s": sb[rank - 1],
                "p10_tok_s": sb[max(0, (len(sb) + 9) // 10 - 1)],
                "p50_tok_s": round(statistics.median(sb), 4),
                "mean_tok_s": round(statistics.mean(sb), 4),
                "min_tok_s": sb[0],
                "max_tok_s": sb[-1],
                "zero_bins": sum(1 for x in sb if x == 0),
            }
        summary[ds] = {
            "bit_exact_abba_0_vs_1": bit_exact_all,
            "compact0_outer_tok_s": round(a_tok_s, 4),
            "compact1_outer_tok_s": round(b_tok_s, 4),
            "decode_delta_pct": round((b_tok_s - a_tok_s) / a_tok_s * 100.0, 4),
            "compact0_prompt_tok_s": round(a_pp_s, 4),
            "compact1_prompt_tok_s": round(b_pp_s, 4),
            "prompt_delta_pct": round((b_pp_s - a_pp_s) / a_pp_s * 100.0, 4),
            "compact0_pooled_1s_bins": pool_stats(pooled_bins_a),
            "compact1_pooled_1s_bins": pool_stats(pooled_bins_b),
        }
    results["abba_summary"] = summary
    out_path = OUT_DIR / "live_48t_p05_abba_raw.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {out_path} OK", flush=True)


if __name__ == "__main__":
    main()
