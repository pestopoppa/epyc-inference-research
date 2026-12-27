#!/usr/bin/env python3
"""Cool-48T live unequal-threadpool (-t 48 -tb 4) regression for V141-TPOOL-NSEQ-GUARD (ca9eedcf9 vs v14@3be46ad2a)."""
from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CAND_DIR = Path("/mnt/raid0/llm/tmp/build-v141-tpool-nseq-guard/bin")
CAND_SERVER = CAND_DIR / "llama-server"
UNIT_TEST = CAND_DIR / "test-batch-alloc"
INCUMBENT_SERVER = Path("/mnt/raid0/llm/kernels/production/cpu/llama-server")
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
OUT_JSON = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens/V141-TPOOL-NSEQ-GUARD-48T-RECEIPT.json")
PORT = 18415


def read_k10temp_c() -> float | None:
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name_p = h / "name"
        if name_p.is_file() and name_p.read_text().strip() == "k10temp":
            t_p = h / "temp1_input"
            if t_p.is_file():
                return round(int(t_p.read_text().strip()) / 1000.0, 2)
    return None


def http_json(path: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(proc: subprocess.Popen, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            if http_json("/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server health timeout")


def run_arm(server_bin: Path, label: str, t_dec: int, tb_batch: int) -> dict:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(server_bin),
        "-m", str(MODEL),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", str(t_dec), "-tb", str(tb_batch),
        "--poll", "0",
        "-np", "4", "-c", "8192",
        "-b", "512", "-ub", "512",
        "--reasoning", "off",
        "--no-kv-unified",
    ]
    log_f = (OUT_JSON.parent / f"tpool_{label}_t{t_dec}_tb{tb_batch}.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(proc)
        prompts = [
            f"Question {i}: Explain in clear technical detail how NUMA interleaving impacts memory-bound inference:"
            for i in range(4)
        ]

        def req_one(p: str, n_pred: int = 48) -> dict:
            t0 = time.perf_counter()
            r = http_json(
                "/completion",
                {
                    "prompt": p,
                    "n_predict": n_pred,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": False,
                },
            )
            wall = time.perf_counter() - t0
            tm = r.get("timings", {})
            return {
                "content": r.get("content", ""),
                "predicted_n": int(tm.get("predicted_n", 0)),
                "predicted_per_second": round(float(tm.get("predicted_per_second", 0.0)), 6),
                "prompt_per_second": round(float(tm.get("prompt_per_second", 0.0)), 6),
                "wall_s": round(wall, 6),
            }

        # Warmup 1 short req
        _ = req_one(prompts[0], n_pred=8)

        # Single-sequence control
        single = req_one(prompts[0], n_pred=48)

        # Multi-sequence control (4 concurrent decode streams)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(req_one, p, 48) for p in prompts]
            multi_res = [f.result() for f in futs]
        multi_wall = time.perf_counter() - t0
        total_toks = sum(r["predicted_n"] for r in multi_res)
        agg_tps = total_toks / max(multi_wall, 1e-6)
        mean_slot_tps = sum(r["predicted_per_second"] for r in multi_res) / len(multi_res)

        return {
            "t": t_dec,
            "tb": tb_batch,
            "single": single,
            "multi_4seq": {
                "total_predicted_n": total_toks,
                "wall_s": round(multi_wall, 6),
                "aggregate_decode_ts": round(agg_tps, 6),
                "mean_slot_decode_ts": round(mean_slot_tps, 6),
                "per_slot_decode_ts": [r["predicted_per_second"] for r in multi_res],
                "contents": [r["content"] for r in multi_res],
            },
        }
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main() -> int:
    t_pre = read_k10temp_c()
    if t_pre is not None and t_pre > 75.0:
        print(f"THERMAL REFUSAL: k10temp={t_pre} C > 75.0 C", file=sys.stderr)
        return 2
    t0 = time.monotonic()

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "-1"
    ut = subprocess.run(
        ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95", str(UNIT_TEST)],
        env=env, capture_output=True, text=True, check=True,
    )
    ut_tail = "\n".join(ut.stdout.strip().splitlines()[-6:])

    # Unequal threadpools: -t 48 -tb 4 (exposes bug on incumbent; fixed on candidate!)
    inc_unequal = run_arm(INCUMBENT_SERVER, "incumbent_v14", t_dec=48, tb_batch=4)
    cand_unequal = run_arm(CAND_SERVER, "cand_ca9eedcf9", t_dec=48, tb_batch=4)
    # Equal threadpool reference control: -t 48 -tb 48 on candidate
    cand_equal = run_arm(CAND_SERVER, "cand_ca9eedcf9_eq", t_dec=48, tb_batch=48)

    t_post = read_k10temp_c()
    wall_s = round(time.monotonic() - t0, 6)

    single_parity = cand_unequal["single"]["content"] == cand_equal["single"]["content"]
    multi_parity = cand_unequal["multi_4seq"]["contents"] == cand_equal["multi_4seq"]["contents"]
    inc_agg = inc_unequal["multi_4seq"]["aggregate_decode_ts"]
    cand_agg = cand_unequal["multi_4seq"]["aggregate_decode_ts"]
    eq_agg = cand_equal["multi_4seq"]["aggregate_decode_ts"]
    inc_slot = inc_unequal["multi_4seq"]["mean_slot_decode_ts"]
    cand_slot = cand_unequal["multi_4seq"]["mean_slot_decode_ts"]
    eq_slot = cand_equal["multi_4seq"]["mean_slot_decode_ts"]
    multi_speedup_x = round(cand_agg / max(inc_agg, 1e-9), 6)
    slot_speedup_x = round(cand_slot / max(inc_slot, 1e-9), 6)
    recovery_ratio = round(cand_slot / max(eq_slot, 1e-9), 6)
    single_delta_pct = round(
        (cand_unequal["single"]["predicted_per_second"] - cand_equal["single"]["predicted_per_second"])
        / max(cand_equal["single"]["predicted_per_second"], 1e-9) * 100.0,
        6,
    )

    passed = single_parity and multi_parity and (slot_speedup_x > 1.8) and (recovery_ratio > 0.90)
    out = {
        "box": "V141-TPOOL-NSEQ-GUARD",
        "branch": "fork/experimental/v14.1-tpool-nseq-guard-20261227@ca9eedcf9",
        "base": "v14@3be46ad2a",
        "model": MODEL.name,
        "pin": "Cool-48T Nodes 2+3 (numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95, HIP_VISIBLE_DEVICES=-1)",
        "thermal_k10temp_c": {"pre": t_pre, "post": t_post},
        "wall_s": wall_s,
        "unit_test_tail": ut_tail,
        "incumbent_t48_tb4": inc_unequal,
        "candidate_t48_tb4": cand_unequal,
        "candidate_t48_tb48_control": cand_equal,
        "summary": {
            "single_greedy_exact_match": single_parity,
            "multi_4seq_greedy_exact_match": multi_parity,
            "single_decode_delta_pct": single_delta_pct,
            "incumbent_multi_4seq_agg_ts": inc_agg,
            "candidate_multi_4seq_agg_ts": cand_agg,
            "candidate_equal_t48_tb48_agg_ts": eq_agg,
            "multi_4seq_speedup_x": multi_speedup_x,
            "recovery_vs_t48_tb48_ratio": recovery_ratio,
        },
        "verdict": "GO" if passed else "HOLD",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": out["verdict"],
        "wall_s": wall_s,
        "k10temp_c": out["thermal_k10temp_c"],
        **out["summary"],
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
