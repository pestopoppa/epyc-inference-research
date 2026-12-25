#!/usr/bin/env python3
"""DS41F-CORESIDENT-50G-HYBRID-48T-1: Co-resident 50 GiB (2x MI210) + 48T (Nodes 2+3) benchmark.

Resident GPU stack kept LIVE in VRAM throughout all DS41F arms:
  GPU 0 (HIP:0, cores 0-1):
    - Qwen4-35B-A3B-Q8_0 (-ot per_layer_token_embd=CPU) + Qwen4-35B-A3B-DFlash2-BF16 (:18310)
    - LFM2.5-1.2B-Instruct-Q8_0 (:18311)
  GPU 1 (HIP:1, cores 2-3):
    - Qwen3.8-27B-Q8_0 + Qwen3.8-27B-DFlash2-Q8_0 (:18320)

DS41F-1214 AD-MXFP4 (:18330) runs across BOTH MI210s (~50 GiB total HBM: all 40 non-expert
layers + N0+N1 early routed-expert layers pinned via -ot to ROCm0/ROCm1, remaining MoE layers +
125.9 GiB Engram on Nodes 2+3 48T numactl --cpunodebind=2,3 --interleave=2,3, thermal guard <80C).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

V14_BIN = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/llama-server")
V14_LIB = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin:/opt/rocm/lib"
OUT_DIR = Path("/mnt/raid0/llm/tmp/s1_ds41f_coresident")
STATE_FILE = OUT_DIR / "resident_state.json"

QWEN4_MODEL = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
QWEN4_DRAFT = "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
LFM_MODEL = "/mnt/raid0/llm/models/LFM2.5-1.2B-Instruct-Q8_0.gguf"
Q27_MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
Q27_DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
DS41F_MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"
DSPARK_MODEL = "/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf"

PORTS = {"qwen4": 18310, "lfm": 18311, "q27": 18320, "ds41f": 18330}
TOTAL_VRAM_GIB = 63.984  # 68,702,699,520 B per MI210
LAYER_EXP_GIB = 6.724


def read_vram_gib() -> dict[str, float]:
    """Return used and free VRAM (GiB) keyed by hip0 (rocm-smi card1) and hip1 (rocm-smi card0)."""
    out = subprocess.check_output(
        ["rocm-smi", "--showmeminfo", "vram", "--json"], text=True, timeout=15
    )
    data = json.loads(out)
    res = {}
    for hip, card in ((0, "card1"), (1, "card0")):
        tot = int(data[card]["VRAM Total Memory (B)"]) / (1024**3)
        used = int(data[card]["VRAM Total Used Memory (B)"]) / (1024**3)
        res[f"hip{hip}_used_gib"] = round(used, 3)
        res[f"hip{hip}_free_gib"] = round(tot - used, 3)
        res[f"hip{hip}_total_gib"] = round(tot, 3)
    res["total_used_gib"] = round(res["hip0_used_gib"] + res["hip1_used_gib"], 3)
    return res


def read_max_cpu_temp_c() -> float:
    mx = 0.0
    for p in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            if Path(p).read_text().strip() != "k10temp":
                continue
            d = Path(p).parent
            for tp in d.glob("temp*_input"):
                v = int(tp.read_text().strip()) / 1000.0
                if v > mx:
                    mx = v
        except Exception:
            pass
    return round(mx, 2)


def http_get(url: str, timeout: float = 5.0) -> int:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status


def http_post_json(url: str, payload: dict, timeout: float = 600.0) -> tuple[dict, float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def wait_health(port: int, proc: subprocess.Popen | None = None, timeout_s: int = 360) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server on port {port} exited early rc={proc.returncode}")
        try:
            if http_get(f"http://127.0.0.1:{port}/health", timeout=2.0) == 200:
                return round(time.perf_counter() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Health timeout on port {port}")


def kill_ports(ports: list[int]):
    me = {os.getpid(), os.getppid()}
    port_strs = {str(p) for p in ports}
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) in me:
            continue
        try:
            if (p / "comm").read_text().strip() != "llama-server":
                continue
            cmd = (p / "cmdline").read_bytes().decode(errors="ignore")
            if any(f"--port\x00{ps}" in cmd or f"-p\x00{ps}" in cmd for ps in port_strs):
                pids.append(int(p.name))
        except Exception:
            pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    if pids:
        time.sleep(2.0)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass


def probe_resident(name: str, port: int, n_predict: int = 64) -> dict:
    prompt = "Explain whyNUMA-interleaved memory bandwidth matters for sparse Mixture-of-Experts inference in 3 crisp bullet points."
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }
    # 1 warmup + 2 timed
    http_post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=180.0)
    runs = []
    for _ in range(2):
        body, wall = http_post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=180.0)
        t = body.get("timings", {})
        runs.append({
            "wall_s": round(wall, 3),
            "pred_n": t.get("predicted_n"),
            "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
            "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
            "draft_n": t.get("draft_n", 0),
            "draft_acc": t.get("draft_n_accepted", 0),
        })
    mean_tps = round(sum(r["pred_tps"] for r in runs) / len(runs), 2)
    return {"name": name, "port": port, "mean_pred_tps": mean_tps, "runs": runs}


def start_resident_stack() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kill_ports([PORTS["qwen4"], PORTS["lfm"], PORTS["q27"], PORTS["ds41f"]])
    time.sleep(1.0)
    vram_empty = read_vram_gib()
    print(f"[RESIDENT] Empty VRAM: {vram_empty}", flush=True)

    base_env = os.environ.copy()
    base_env["LD_LIBRARY_PATH"] = f"{V14_LIB}:{base_env.get('LD_LIBRARY_PATH', '')}"

    specs = [
        (
            "qwen4",
            0,
            "0-1",
            PORTS["qwen4"],
            [
                str(V14_BIN),
                "-m", QWEN4_MODEL,
                "-md", QWEN4_DRAFT,
                "--spec-type", "draft-dflash",
                "--spec-draft-n-max", "7",
                "-ngl", "99", "-ngld", "99",
                "-ot", r"per_layer_token_embd\.weight=CPU",
                "-c", "32768", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "-fa", "on", "--kv-unified", "--reasoning", "off",
                "-t", "2", "-tb", "2",
                "--host", "127.0.0.1", "--port", str(PORTS["qwen4"]),
            ],
        ),
        (
            "lfm",
            0,
            "0-1",
            PORTS["lfm"],
            [
                str(V14_BIN),
                "-m", LFM_MODEL,
                "-ngl", "99",
                "-c", "16384", "-np", "1", "-fa", "on",
                "-t", "2", "-tb", "2",
                "--host", "127.0.0.1", "--port", str(PORTS["lfm"]),
            ],
        ),
        (
            "q27",
            1,
            "2-3",
            PORTS["q27"],
            [
                str(V14_BIN),
                "-m", Q27_MODEL,
                "-md", Q27_DRAFT,
                "--spec-type", "draft-dflash",
                "--spec-draft-n-max", "7",
                "-ngl", "99", "-ngld", "99",
                "-c", "32768", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "-fa", "on", "--kv-unified", "--reasoning", "off",
                "-t", "2", "-tb", "2",
                "--host", "127.0.0.1", "--port", str(PORTS["q27"]),
            ],
        ),
    ]

    pids = {}
    load_times = {}
    for name, hip, cores, port, argv in specs:
        env = base_env.copy()
        env["HIP_VISIBLE_DEVICES"] = str(hip)
        log_p = OUT_DIR / f"resident_{name}.log"
        cmd = ["taskset", "-c", cores] + argv
        lf = log_p.open("wb")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        pids[name] = proc.pid
        load_s = wait_health(port, proc=proc, timeout_s=240)
        load_times[name] = load_s
        print(f"[RESIDENT] {name:6s} ready on HIP:{hip} :{port} pid={proc.pid} load={load_s}s vram={read_vram_gib()}", flush=True)

    vram_loaded = read_vram_gib()
    baselines = {
        name: probe_resident(name, PORTS[name]) for name in ("qwen4", "lfm", "q27")
    }
    print(f"[RESIDENT] Baselines: { {k: v['mean_pred_tps'] for k, v in baselines.items()} }", flush=True)
    state = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pids": pids,
        "load_times_s": load_times,
        "vram_empty": vram_empty,
        "vram_resident_loaded": vram_loaded,
        "resident_baselines": baselines,
    }
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")
    return state


def make_prompt_tokens(approx_tokens: int, seed_tag: str = "A") -> str:
    # Deterministic non-repetitive prose paragraphs (~48 tokens per block) in DS41F chat format
    unit = (
        f"[Block {seed_tag}] In modern heterogeneous inference clusters combining AMD Instinct MI210 "
        "HBM2e accelerators with dual-socket AMD EPYC Zen-5 processors, balancing sparse Mixture-of-Experts "
        "routed tensor placement against NUMA-interleaved DDR5 memory bandwidth governs both prefill latency "
        "and steady-state decode throughput across concurrent serving slots. "
    )
    n_blocks = max(1, approx_tokens // 48)
    body = "\n".join(f"Section {i:04d}: {unit}" for i in range(n_blocks))
    return (
        "<｜User｜>" + body
        + "\n\nWrite a detailed technical analysis of the memory-bandwidth and PCIe bottlenecks above, "
        "covering HBM2e vs DDR5 scaling, NUMA interleaving, and speculative drafting.\n<｜Assistant｜>"
    )


def build_ds41f_ot_args(n0: int, n1: int) -> list[str]:
    """Pin blk.0..n0-1 routed exps on ROCm0, blk.n0..n0+n1-1 on ROCm1, rest + Engram on CPU (single comma -ot!)."""
    ot = [r"per_layer_token_embd\.weight=CPU"]
    if n0 > 0:
        g0 = "|".join(str(i) for i in range(0, n0))
        ot.append(rf"blk\.({g0})\.ffn_.*_exps\.weight=ROCm0")
    if n1 > 0:
        g1 = "|".join(str(i) for i in range(n0, n0 + n1))
        ot.append(rf"blk\.({g1})\.ffn_.*_exps\.weight=ROCm1")
    rest = "|".join(str(i) for i in range(n0 + n1, 40))
    if rest:
        ot.append(rf"blk\.({rest})\.ffn_.*_exps\.weight=CPU")
    return ["-ot", ",".join(ot)]


class ThermalMonitor:
    def __init__(self, limit_c: float = 80.0):
        self.limit_c = limit_c
        self.max_temp_c = 0.0
        self.peak_vram = None
        self.tripped = False
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=3.0)

    def _run(self):
        while not self._stop.is_set():
            t = read_max_cpu_temp_c()
            if t > self.max_temp_c:
                self.max_temp_c = t
            if t >= self.limit_c:
                self.tripped = True
            try:
                v = read_vram_gib()
                if self.peak_vram is None or v["total_used_gib"] > self.peak_vram["total_used_gib"]:
                    self.peak_vram = v
            except Exception:
                pass
            self._stop.wait(2.0)


def run_single_completion(port: int, prompt: str, n_predict: int, slot_id: int = 0) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "ignore_eos": True,
        "temperature": 0.0,
        "seed": 42 + slot_id,
        "cache_prompt": False,
    }
    body, wall = http_post_json(f"http://127.0.0.1:{port}/completion", payload, timeout=600.0)
    t = body.get("timings", {})
    return {
        "wall_s": round(wall, 3),
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
        "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
        "pred_n": t.get("predicted_n"),
        "pred_ms": round(t.get("predicted_ms", 0.0), 1),
        "pred_tps": round(t.get("predicted_per_second", 0.0), 2),
        "draft_n": t.get("draft_n", 0),
        "draft_acc": t.get("draft_n_accepted", 0),
        "text_head": (body.get("content") or "")[:120],
    }


def run_np_batch(port: int, np_count: int, approx_prompt_toks: int, n_predict: int = 128) -> dict:
    prompts = [make_prompt_tokens(approx_prompt_toks, seed_tag=f"S{i}") for i in range(np_count)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=np_count) as ex:
        futs = [ex.submit(run_single_completion, port, prompts[i], n_predict, i) for i in range(np_count)]
        rows = [f.result() for f in futs]
    wall = round(time.perf_counter() - t0, 3)
    tot_pred = sum(r["pred_n"] or 0 for r in rows)
    tot_prompt = sum(r["prompt_n"] or 0 for r in rows)
    sum_pred_tps = round(sum(r["pred_tps"] for r in rows), 2)
    wall_pred_tps = round(tot_pred / wall, 2) if wall > 0 else 0.0
    tot_draft_n = sum(r["draft_n"] or 0 for r in rows)
    tot_draft_acc = sum(r["draft_acc"] or 0 for r in rows)
    return {
        "np": np_count,
        "approx_prompt_toks": approx_prompt_toks,
        "n_predict": n_predict,
        "batch_wall_s": wall,
        "total_prompt_n": tot_prompt,
        "total_pred_n": tot_pred,
        "mean_prompt_tps": round(sum(r["prompt_tps"] for r in rows) / len(rows), 2),
        "sum_pred_tps": sum_pred_tps,
        "wall_agg_pred_tps": wall_pred_tps,
        "per_slot_pred_tps": round(sum_pred_tps / np_count, 2),
        "draft_n": tot_draft_n,
        "draft_acc": tot_draft_acc,
        "draft_accept_rate": round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else None,
        "rows": rows,
    }


def launch_ds41f(
    arm_name: str,
    n0: int,
    n1: int,
    ctx: int,
    np_slots: int,
    batch_b: int,
    ubatch_ub: int,
    ced_tail: int | None = None,
    use_dspark: bool = False,
) -> tuple[subprocess.Popen, float]:
    kill_ports([PORTS["ds41f"]])
    time.sleep(1.0)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{V14_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    env["GGML_IQK"] = "1"
    env["GGML_IQK_MXFP4"] = "1"
    env["GGML_IQK_MXFP4_NY1_ROWS"] = "1"
    env["GGML_IQK_MXFP4_FUSE_UPGATE"] = "1"
    env["LLAMA_DSV41_ZERO_CONCAT"] = "1"
    if ced_tail is not None:
        env["LLAMA_DSV41_CED_TAIL"] = str(ced_tail)
    else:
        env.pop("LLAMA_DSV41_CED_TAIL", None)

    cmd = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3",
        "taskset", "-c", "48-95",
        str(V14_BIN),
        "-m", DS41F_MODEL,
        "-sm", "layer",
        "-ts", "0.45,0.55",
        "-ngl", "99",
        *build_ds41f_ot_args(n0, n1),
        "-c", str(ctx),
        "-np", str(np_slots),
        "-b", str(batch_b),
        "-ub", str(ubatch_ub),
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "on", "--kv-unified", "--no-jinja", "--chat-template", "chatml",
        "-t", "48", "-tb", "48",
        "--host", "127.0.0.1", "--port", str(PORTS["ds41f"]),
    ]
    if use_dspark:
        cmd += [
            "-md", DSPARK_MODEL,
            "--spec-type", "draft-dspark",
            "--spec-draft-n-max", "4",
            "-ngld", "99",
            "-otd", ".*=ROCm1",
        ]

    log_p = OUT_DIR / f"ds41f_{arm_name}.log"
    lf = log_p.open("wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    load_s = wait_health(PORTS["ds41f"], proc=proc, timeout_s=480)
    return proc, load_s


def choose_layers(vram_res: dict, reserve_gib: float = 4.2, dspark_on_gpu1: bool = False) -> tuple[int, int]:
    """Choose (n0 on ROCm0, n1 on ROCm1) routed-expert layers within free VRAM minus overhead & reserve."""
    # Non-expert + KV/compute overhead per GPU: ~5.8 GiB on hip0, ~6.2 GiB on hip1 (+9.8 GiB if DSpark on hip1)
    avail0 = max(0.0, vram_res["hip0_free_gib"] - 5.8 - reserve_gib)
    avail1 = max(0.0, vram_res["hip1_free_gib"] - (16.0 if dspark_on_gpu1 else 6.2) - reserve_gib)
    n0 = int(avail0 // LAYER_EXP_GIB)
    n1 = int(avail1 // LAYER_EXP_GIB)
    # Keep total pinned DS41F footprint right around ~50 GiB (max 6 layers raw / 4 layers + 9.3 GiB DSpark)
    max_tot = 4 if dspark_on_gpu1 else 6
    while n0 + n1 > max_tot:
        if n1 >= n0:
            n1 -= 1
        else:
            n0 -= 1
    return n0, n1


def run_ds41f_arms():
    state = json.loads(STATE_FILE.read_text())
    # Verify all 3 resident servers are still healthy
    for name in ("qwen4", "lfm", "q27"):
        assert http_get(f"http://127.0.0.1:{PORTS[name]}/health") == 200, f"Resident {name} not healthy!"
    vram_res = read_vram_gib()
    print(f"[DS41F] Pre-load resident VRAM verified: {vram_res} cpu_temp={read_max_cpu_temp_c()}C", flush=True)

    n0_raw, n1_raw = choose_layers(vram_res, reserve_gib=4.0, dspark_on_gpu1=False)
    n0_dsp, n1_dsp = choose_layers(vram_res, reserve_gib=4.0, dspark_on_gpu1=True)
    print(f"[DS41F] Planned GPU MoE layers: raw/ced=({n0_raw} on ROCm0 + {n1_raw} on ROCm1 = {n0_raw+n1_raw}/40), dspark=({n0_dsp}+{n1_dsp} + DSpark 9.32 GiB on ROCm1)", flush=True)

    results = {
        "schema": "epyc.ds41f.coresident_50g_hybrid_48t.v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary": str(V14_BIN) + " (v14@3be46ad2a)",
        "hardware": "2x MI210 gfx90a (co-resident ~50 GiB) + 48T EPYC Nodes 2+3 (48-95, --interleave=2,3)",
        "resident_state": state,
        "vram_before_ds41f": vram_res,
        "arms": {},
    }

    # --- ARM 1: RAW (AD-MXFP4 co-resident ~50 GiB + 48T) ---
    tm = ThermalMonitor(limit_c=80.0)
    tm.start()
    proc, load_s = launch_ds41f("raw", n0_raw, n1_raw, ctx=32768, np_slots=4, batch_b=2048, ubatch_ub=512)
    try:
        vram_raw = read_vram_gib()
        ds_delta_gib = round(vram_raw["total_used_gib"] - vram_res["total_used_gib"], 2)
        print(f"[ARM1 raw] Ready load={load_s}s vram={vram_raw} ds41f_delta={ds_delta_gib}GiB", flush=True)
        # Warmup tiny completion
        run_single_completion(PORTS["ds41f"], "Hello, respond with OK.", 8)
        np1_512 = run_np_batch(PORTS["ds41f"], 1, 512, 128)
        print(f"[ARM1 raw] np=1 d512: pp={np1_512['mean_prompt_tps']} t/s, tg={np1_512['sum_pred_tps']} t/s", flush=True)
        np1_4096 = run_np_batch(PORTS["ds41f"], 1, 4096, 128)
        print(f"[ARM1 raw] np=1 d4096: pp={np1_4096['mean_prompt_tps']} t/s, tg={np1_4096['sum_pred_tps']} t/s", flush=True)
        np4_512 = run_np_batch(PORTS["ds41f"], 4, 512, 128)
        print(f"[ARM1 raw] np=4 d512: pp={np4_512['mean_prompt_tps']} t/s, sum_tg={np4_512['sum_pred_tps']} t/s (wall_agg={np4_512['wall_agg_pred_tps']} t/s)", flush=True)

        # Co-residency live probe on ALL 3 resident GPU servers while DS41F remains loaded in VRAM!
        coresident_probes = {name: probe_resident(name, PORTS[name]) for name in ("qwen4", "lfm", "q27")}
        print(f"[ARM1 raw] Co-resident live probes: { {k: v['mean_pred_tps'] for k, v in coresident_probes.items()} }", flush=True)

        results["arms"]["raw"] = {
            "gpu_moe_layers": {"rocm0": n0_raw, "rocm1": n1_raw, "total": n0_raw + n1_raw},
            "load_s": load_s,
            "vram_loaded": vram_raw,
            "ds41f_vram_delta_gib": ds_delta_gib,
            "peak_vram": tm.peak_vram,
            "max_cpu_temp_c": tm.max_temp_c,
            "thermal_tripped": tm.tripped,
            "np1_d512": np1_512,
            "np1_d4096": np1_4096,
            "np4_d512": np4_512,
            "coresident_live_probes": coresident_probes,
        }
    finally:
        tm.stop()
        proc.terminate()
        proc.wait(timeout=30)

    # --- ARM 2: CED (LLAMA_DSV41_CED_TAIL=2688 -b 36864 -ub 512) ---
    tm = ThermalMonitor(limit_c=80.0)
    tm.start()
    proc, load_s = launch_ds41f("ced", n0_raw, n1_raw, ctx=40960, np_slots=1, batch_b=36864, ubatch_ub=512, ced_tail=2688)
    try:
        vram_ced = read_vram_gib()
        print(f"[ARM2 ced] Ready load={load_s}s vram={vram_ced}", flush=True)
        run_single_completion(PORTS["ds41f"], "Hello, respond with OK.", 8)
        ced_4096 = run_np_batch(PORTS["ds41f"], 1, 4096, 128)
        print(f"[ARM2 ced] np=1 d4096: pp={ced_4096['mean_prompt_tps']} t/s, tg={ced_4096['sum_pred_tps']} t/s", flush=True)
        ced_8192 = run_np_batch(PORTS["ds41f"], 1, 8192, 128)
        print(f"[ARM2 ced] np=1 d8192: pp={ced_8192['mean_prompt_tps']} t/s, tg={ced_8192['sum_pred_tps']} t/s", flush=True)
        ced_16384 = run_np_batch(PORTS["ds41f"], 1, 16384, 64)
        print(f"[ARM2 ced] np=1 d16384: pp={ced_16384['mean_prompt_tps']} t/s, tg={ced_16384['sum_pred_tps']} t/s", flush=True)
        results["arms"]["ced_tail2688"] = {
            "gpu_moe_layers": {"rocm0": n0_raw, "rocm1": n1_raw, "total": n0_raw + n1_raw},
            "ced_tail": 2688, "batch_b": 36864, "ubatch_ub": 512,
            "load_s": load_s,
            "vram_loaded": vram_ced,
            "ds41f_vram_delta_gib": round(vram_ced["total_used_gib"] - vram_res["total_used_gib"], 2),
            "peak_vram": tm.peak_vram,
            "max_cpu_temp_c": tm.max_temp_c,
            "thermal_tripped": tm.tripped,
            "np1_d4096": ced_4096,
            "np1_d8192": ced_8192,
            "np1_d16384": ced_16384,
        }
    finally:
        tm.stop()
        proc.terminate()
        proc.wait(timeout=30)

    # --- ARM 3: DSPARK (DeepSeek-V4.1-Flash-1017-DSpark.gguf, -ngld 99, -np 1) ---
    tm = ThermalMonitor(limit_c=80.0)
    tm.start()
    try:
        proc, load_s = launch_ds41f(
            "dspark", n0_dsp, n1_dsp, ctx=32768, np_slots=1, batch_b=2048, ubatch_ub=512,
            ced_tail=2688, use_dspark=True,
        )
        try:
            vram_dsp = read_vram_gib()
            print(f"[ARM3 dspark] Ready load={load_s}s vram={vram_dsp}", flush=True)
            run_single_completion(PORTS["ds41f"], "<｜User｜>Hello, respond with OK.\n<｜Assistant｜>", 8)
            dsp_np1_512 = run_np_batch(PORTS["ds41f"], 1, 512, 128)
            print(f"[ARM3 dspark] np=1 d512: pp={dsp_np1_512['mean_prompt_tps']} tg={dsp_np1_512['sum_pred_tps']} acc={dsp_np1_512['draft_accept_rate']}", flush=True)
            dsp_np1_4096 = run_np_batch(PORTS["ds41f"], 1, 4096, 128)
            print(f"[ARM3 dspark] np=1 d4096: pp={dsp_np1_4096['mean_prompt_tps']} tg={dsp_np1_4096['sum_pred_tps']} acc={dsp_np1_4096['draft_accept_rate']}", flush=True)
            results["arms"]["dspark_ced"] = {
                "status": "PASS",
                "gpu_moe_layers": {"rocm0": n0_dsp, "rocm1": n1_dsp, "total": n0_dsp + n1_dsp},
                "dspark_model": DSPARK_MODEL,
                "load_s": load_s,
                "vram_loaded": vram_dsp,
                "ds41f_plus_dspark_vram_delta_gib": round(vram_dsp["total_used_gib"] - vram_res["total_used_gib"], 2),
                "peak_vram": tm.peak_vram,
                "max_cpu_temp_c": tm.max_temp_c,
                "thermal_tripped": tm.tripped,
                "np1_d512": dsp_np1_512,
                "np1_d4096": dsp_np1_4096,
                "np4_note": "draft-dspark requires --parallel 1 on v14@3be46ad2a (llama.cpp issue #26741).",
            }
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    except Exception as e:
        print(f"[ARM3 dspark] FAILED: {e}", flush=True)
        results["arms"]["dspark_ced"] = {"status": "ERROR", "error": str(e)}
    finally:
        tm.stop()

    out_p = OUT_DIR / "DS41F-CORESIDENT-50G-HYBRID-48T-1.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["resident-only", "ds41f-arms", "cleanup"], required=True)
    args = ap.parse_args()
    if args.stage == "resident-only":
        start_resident_stack()
    elif args.stage == "ds41f-arms":
        try:
            run_ds41f_arms()
        finally:
            kill_ports(list(PORTS.values()))
            print(f"[CLEANUP] All ports cleared; VRAM={read_vram_gib()}", flush=True)
    elif args.stage == "cleanup":
        kill_ports(list(PORTS.values()))
        print(f"[CLEANUP] All ports cleared; VRAM={read_vram_gib()}", flush=True)


if __name__ == "__main__":
    main()
