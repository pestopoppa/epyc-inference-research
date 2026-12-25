#!/usr/bin/env python3
"""Stage 3 live co-resident verification on sealed v14 and two MI210s."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

V14_BIN = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/llama-server")
V14_REV = "v14@3be46ad2a"
V14_LIB = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin:/opt/rocm/lib"
OUT_DIR = Path(__file__).resolve().parent
STATE_FILE = OUT_DIR / "resident_state.json"

QWEN4_MODEL = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
QWEN4_DRAFT = "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
LFM_MODEL = "/mnt/raid0/llm/models/LFM2.5-1.2B-Instruct-Q8_0.gguf"
Q27_MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
Q27_DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
DS41F_MODEL = "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf"

DRAFT_MODEL = Path(
    "/mnt/raid0/llm/tmp/colab_results/wave5_ds41f_dflash2_v1_20261225/"
    "ds41f_dflash2_drafter_q8_0.gguf"
)
RECEIPT = OUT_DIR / "COLAB-DS41F-1214-DFLASH2-DRAFTER-1-STAGE3-MI210.json"
SCHEMA = "epyc.ds41f.dflash2.stage3.mi210.v1"
PORTS = {"qwen4": 18310, "lfm": 18311, "q27": 18320, "ds41f": 18330}
RESIDENTS = ("qwen4", "lfm", "q27")
N_MAX_VALUES = (3, 4, 5, 7)
LAYER_EXP_GIB = 6.724
DFLASH2_GIB = 2.6
RESERVE_GIB = 4.0
PRIOR_CED_TPS = 18.31
GIB = 1024**3

PARITY_PROMPTS = {
    "python_async_lru": (
        "Implement an asyncio LRU cache with per-entry TTL and single-flight loading per key. "
        "Use monotonic time and explain how cancellation, failed loads and eviction interact."
    ),
    "rust_lock_free_ring": (
        "Implement a bounded lock-free SPSC ring buffer in Rust using atomics and MaybeUninit. "
        "Show producer and consumer operations and justify the Acquire/Release edges and wraparound."
    ),
    "numa_moe_bandwidth": (
        "Derive a decode bandwidth bound for a 40-layer MoE with top-6 routing, hot expert "
        "weights in GPU HBM and cold weights in dual-socket NUMA DDR5. Account for routing skew, "
        "parallel DDR channels, PCIe traffic and a remote NUMA link. Give a worked numerical example."
    ),
    "raft_log_compaction": (
        "Analyze Raft log compaction when a follower is behind the leader snapshot, receives an "
        "overlapping InstallSnapshot, and crashes after persisting the snapshot but before truncating "
        "the log. State the term, index and commit invariants and recovery rules."
    ),
}


def chat_prompt(body: str) -> str:
    return f"<｜User｜>{body}\n<｜Assistant｜>"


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


def build_ds41f_ot_args(n0: int, n1: int) -> list[str]:
    """Pin blk.0..n0-1 routed exps on ROCm0, blk.n0..n0+n1-1 on ROCm1, rest + Engram on CPU (single comma -ot!)."""
    ot = [r"per_layer_token_embd\.weight=CPU"]
    if n0 > 0:
        g0 = "|".join(str(i) for i in range(n0))
        ot.append(rf"blk\.({g0})\.ffn_.*_exps\.weight=ROCm0")
    if n1 > 0:
        g1 = "|".join(str(i) for i in range(n0, n0 + n1))
        ot.append(rf"blk\.({g1})\.ffn_.*_exps\.weight=ROCm1")
    rest = "|".join(str(i) for i in range(n0 + n1, 40))
    if rest:
        ot.append(rf"blk\.({rest})\.ffn_.*_exps\.weight=CPU")
    return ["-ot", ",".join(ot)]


def choose_layers_dflash2(vram_res: dict, reserve_gib: float = RESERVE_GIB) -> tuple[int, int]:
    """Budget both arms against the same resident stack and ROCm1 draft overhead."""
    available = [
        vram_res["hip0_free_gib"] - reserve_gib - 5.8,
        vram_res["hip1_free_gib"] - reserve_gib - 6.2 - DFLASH2_GIB,
    ]
    n0, n1 = (max(0, int((gib + 1e-9) // LAYER_EXP_GIB)) for gib in available)
    n0 = min(n0, 40)
    return n0, min(n1, 40 - n0)


def compute_spec_metrics(draft_n: int, draft_acc: int, n_max: int | None) -> dict:
    if not 0 <= draft_acc <= draft_n or (draft_n and not (n_max and n_max > 0)):
        raise ValueError("Invalid draft counters or n_max")
    rate = draft_acc / draft_n if draft_n else None
    length = draft_acc / (draft_n / n_max) if draft_n else None
    return {
        "draft_n": draft_n,
        "draft_acc": draft_acc,
        "draft_accept_rate": rate,
        "mean_accept_len": length,
        "tokens_per_verify": 1 + length if length is not None else None,
    }


OOM_PATTERN = re.compile(
    r"\bout of memory\b|\boom\b|hipErrorOutOfMemory|std::bad_alloc|"
    r"\b(?:failed|unable) to allocate\b|\ballocation failed\b", re.IGNORECASE
)
LOAD_ERROR_PATTERN = re.compile(
    r"\berror\b(?!\s*(?:=|:)\s*0\b)|\berror_[a-z_]+\b|"
    r"\bfailed\b|\bfailure\b|\b(?:missing|unexpected) tensor\b", re.IGNORECASE
)


def parse_dflash_log(log: str) -> dict:
    errors = [
        line for line in log.splitlines()
        if LOAD_ERROR_PATTERN.search(line)
        and "normal during memory fitting" not in line
        and "failed to measure draft model memory" not in line
    ]
    extract = re.search(r"dflash\.target_layers\s+arr\[[^\]]+\]\s*=\s*\[([\d,\s]+)\]", log)
    if not extract:
        extract = re.search(r"DFlash extract_layers\s*=\s*\[([\d,\s]+)\]", log)
    sizes = re.search(r"block_size\s*=\s*(\d+),\s*mask_token_id\s*=\s*(-?\d+)", log)
    devices = []
    buffers = []
    draft_marker = re.search(r"loading draft model", log)
    if draft_marker:
        draft_log = log[draft_marker.start():]
        devices = re.findall(r"\busing device (ROCm\d+)\b", draft_log)
        buffer_sizes = re.findall(
            r"\b(ROCm\d+)\s+model buffer size\s*=\s*([\d.]+)\s+MiB",
            draft_log,
        )
        buffers = [device for device, mib in buffer_sizes if float(mib) > 0]
    elif extract:
        # Fallback for compact logs without the draft loader banner.
        before = log[:extract.start()]
        device_groups = re.findall(r"(?:^.*\busing device ROCm\d+ .*\n)+", before, re.MULTILINE)
        if device_groups:
            devices = re.findall(r"\busing device (ROCm\d+)\b", device_groups[-1])
        buffer_sizes = re.findall(
            r"\b(ROCm\d+)\s+model buffer size\s*=\s*([\d.]+)\s+MiB",
            log[extract.end():],
        )
        buffers = [device for device, mib in buffer_sizes if float(mib) > 0]
    return {
        "load_error_count": len(errors),
        "load_error_lines": errors,
        "extract_layers": [int(item) for item in extract[1].split(",")] if extract else [],
        "block_size": int(sizes[1]) if sizes else None,
        "mask_token_id": int(sizes[2]) if sizes else None,
        "draft_devices": sorted(set(devices)),
        "draft_model_buffer_devices": sorted(set(buffers)),
        "draft_on_rocm1": set(devices) == set(buffers) == {"ROCm1"},
    }


def read_vram_gib() -> dict:
    data = json.loads(subprocess.check_output(
        ["rocm-smi", "--showmeminfo", "vram", "--json"], text=True, timeout=15
    ))
    snapshot = {}
    for hip, card in ((0, "card1"), (1, "card0")):
        total = int(data[card]["VRAM Total Memory (B)"])
        used = int(data[card]["VRAM Total Used Memory (B)"])
        for key, value in (("used", used), ("free", total - used), ("total", total)):
            snapshot[f"hip{hip}_{key}_bytes"] = value
            snapshot[f"hip{hip}_{key}_gib"] = value / GIB
    snapshot["total_used_bytes"] = snapshot["hip0_used_bytes"] + snapshot["hip1_used_bytes"]
    snapshot["total_used_gib"] = snapshot["total_used_bytes"] / GIB
    return snapshot


def vram_delta(after: dict, before: dict) -> dict:
    return {
        key: after[key] - before[key]
        for key in after if key.endswith(("_used_bytes", "_used_gib"))
    }


def read_max_cpu_temp_c() -> float:
    readings = [
        int(sensor.read_text()) / 1000
        for name in Path("/sys/class/hwmon").glob("hwmon*/name")
        if name.read_text().strip() == "k10temp"
        for sensor in name.parent.glob("temp*_input")
    ]
    return max(readings)


def process_stat(pid: int) -> list[str]:
    try:
        # The comm field in /proc stat can contain spaces and parentheses.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return []


def process_start(pid: int) -> str | None:
    stat = process_stat(pid)
    return stat[19] if stat else None


class Servers:
    def __init__(self):
        self.active = {}
        self.children = {}
        self.records = []
        self.lock = threading.RLock()

    def launch(self, name, port, argv, env, monitor):
        with self.lock:
            monitor.check()
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            path = OUT_DIR / f"{name}.log"
            with path.open("wb") as stream:
                proc = subprocess.Popen(
                    argv + ["--host", "127.0.0.1", "--port", str(port)],
                    stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                )
            self.children[port] = proc
            record = {
                "pid": proc.pid, "port": port, "start": process_start(proc.pid),
                "log": str(path), "load_bytes": None,
            }
            self.active[port] = record
            self.records.append(record)
            return proc, record

    def stop(self, port):
        with self.lock:
            record = self.active.pop(port, None)
            proc = self.children.pop(port, None)
            if record is None:
                return
            pid = record["pid"]
            if record["start"] and process_start(pid) == record["start"]:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if proc is not None:
                        proc.poll()
                    stat = process_stat(pid)
                    if not stat or stat[19] != record["start"] or stat[0] == "Z":
                        break
                    time.sleep(0.1)
                else:
                    if process_start(pid) == record["start"]:
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            if proc is not None:
                proc.wait(timeout=10)

    def stop_all(self):
        with self.lock:
            failures = []
            for port in tuple(self.active):
                try:
                    self.stop(port)
                except (OSError, subprocess.SubprocessError) as exc:
                    failures.append(str(exc))
            if failures:
                raise RuntimeError("Server teardown failed: " + "; ".join(failures))


class ThermalMonitor:
    def __init__(self, servers: Servers, limit_c: float = 80.0):
        self.servers = servers
        self.limit_c = limit_c
        self.max_temp_c = None
        self.failure = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        temp = read_max_cpu_temp_c()
        self.max_temp_c = max(self.max_temp_c if self.max_temp_c is not None else temp, temp)
        if temp >= self.limit_c:
            self.failure = f"CPU temperature {temp} C reached limit {self.limit_c} C"

    def run(self):
        while not self.done.wait(1):
            try:
                self.sample()
            except (OSError, ValueError) as exc:
                self.failure = f"CPU temperature read failed: {exc}"
            if self.failure:
                self.servers.stop_all()
                return

    def check(self):
        if self.failure:
            raise RuntimeError(self.failure)

    def start(self):
        self.sample()
        self.check()
        self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join()


def server_env(devices: str, **flags: str) -> dict:
    env = os.environ.copy()
    # Prevent inherited server options from silently changing the measured configuration.
    for key in tuple(env):
        if key.startswith("LLAMA_ARG_") or key in {
            "LLAMA_DFLASH_NP4_NMAX", "GGML_CUDA_NO_PINNED", "LLAMA_PLE_PINNED",
        }:
            del env[key]
    env.update(LD_LIBRARY_PATH=V14_LIB, HIP_VISIBLE_DEVICES=devices, **flags)
    return env


def wait_health(port, proc, monitor, timeout_s):
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        monitor.check()
        if proc.poll() is not None:
            raise RuntimeError(f"Server on port {port} exited with status {proc.returncode}")
        try:
            if http_get(f"http://127.0.0.1:{port}/health", timeout=2) == 200:
                return time.monotonic() - start
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Health timeout on port {port}")


def verify_load(record, n_max=None):
    raw = Path(record["log"]).read_bytes()
    record["load_bytes"] = len(raw)
    report = parse_dflash_log(raw.decode(errors="replace"))
    record["load_report"] = report
    if OOM_PATTERN.search(raw.decode(errors="replace")):
        raise RuntimeError(f"OOM during load in {record['log']}")
    if report["load_error_count"]:
        raise RuntimeError(f"Load error in {record['log']}")
    if n_max and (
        not report["draft_on_rocm1"] or not report["extract_layers"]
        or not report["block_size"] or report["block_size"] <= n_max
        or report["mask_token_id"] is None or report["mask_token_id"] < 0
    ):
        raise RuntimeError(f"DFlash metadata or ROCm1 placement missing in {record['log']}")
    return report


def checked_post(port, endpoint, payload, timeout=600):
    try:
        return http_post_json(f"http://127.0.0.1:{port}/{endpoint}", payload, timeout)
    except urllib.error.HTTPError as exc:
        details = exc.read().decode(errors="replace")
        raise RuntimeError(f"{endpoint} on port {port}: HTTP {exc.code}: {details}") from exc


def probe_resident(name: str, port: int, n_predict: int = 64) -> dict:
    payload = {
        "messages": [{"role": "user", "content": (
            "Explain why NUMA-interleaved memory bandwidth matters for sparse "
            "Mixture-of-Experts inference in three concise bullets."
        )}],
        "max_tokens": n_predict, "temperature": 0.0, "seed": 42, "cache_prompt": False,
    }
    checked_post(port, "v1/chat/completions", payload, timeout=180)
    runs = []
    for _ in range(2):
        body, wall = checked_post(port, "v1/chat/completions", payload, timeout=180)
        timings = body["timings"]
        rate = timings["predicted_per_second"]
        if rate <= 0 or timings["predicted_n"] <= 0:
            raise RuntimeError(f"No resident decode throughput for {name}")
        runs.append({"wall_s": wall, "pred_tps": rate, "timings": timings})
    return {"name": name, "port": port, "mean_pred_tps": mean(r["pred_tps"] for r in runs), "runs": runs}


def start_resident_stack(servers, monitor):
    state = {"vram_empty": read_vram_gib(), "servers": {}, "load_times_s": {}}
    common = ["-ngl", "99", "-np", "1", "-fa", "on", "--fit", "off", "-t", "2", "-tb", "2"]
    spec = ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngld", "99",
            "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0", "--reasoning", "off"]
    configs = {
        "qwen4": ("0", "0-1", QWEN4_MODEL,
                  ["-md", QWEN4_DRAFT, *spec, "-ot", r"per_layer_token_embd\.weight=CPU",
                   "--no-kv-unified"], {"LLAMA_PLE_PINNED": "1"}),
        "lfm": ("1", "2-3", LFM_MODEL, ["-c", "16384"], {}),
        "q27": ("1", "2-3", Q27_MODEL, ["-md", Q27_DRAFT, *spec, "--kv-unified"], {}),
    }
    for name, (gpu, cores, model, args, flags) in configs.items():
        port = PORTS[name]
        proc, record = servers.launch(
            f"resident_{name}", port,
            ["taskset", "-c", cores, str(V14_BIN), "-m", model, *common, *args],
            server_env(gpu, **flags), monitor,
        )
        state["servers"][name] = record
        state["load_times_s"][name] = wait_health(port, proc, monitor, 360)
        verify_load(record)
    state["vram_resident_loaded"] = read_vram_gib()
    state["vram_delta"] = vram_delta(state["vram_resident_loaded"], state["vram_empty"])
    state["resident_baselines"] = {}
    for name in RESIDENTS:
        monitor.check()
        state["resident_baselines"][name] = probe_resident(name, PORTS[name])
    return state


@contextmanager
def ds41f_arm(label, layers, slots, n_max, row, servers, monitor):
    port = PORTS["ds41f"]
    ctx = 40960 if slots == 1 else 32768
    row.update(ctx=ctx, b=36864, ub=512, np=slots, n_max=n_max, status="running")
    row["vram_before"] = read_vram_gib()
    argv = [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95",
        str(V14_BIN), "-m", DS41F_MODEL, "-sm", "layer", "-ts", "0.45,0.55", "-ngl", "99",
        *build_ds41f_ot_args(*layers), "-c", str(ctx), "-b", "36864", "-ub", "512",
        "-np", str(slots), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--kv-unified",
        "--no-jinja", "--chat-template", "chatml", "--fit", "off", "-lv", "4", "-t", "48", "-tb", "48",
    ]
    if n_max is not None:
        argv += [
            "-md", str(DRAFT_MODEL), "--spec-type", "draft-dflash", "--spec-draft-n-max", str(n_max),
            "--spec-draft-device", "ROCm1", "-otd", ".*=ROCm1", "-ngld", "99",
        ]
    env = server_env(
        "0,1", GGML_IQK="1", GGML_IQK_MXFP4="1", GGML_IQK_MXFP4_NY1_ROWS="1",
        GGML_IQK_MXFP4_FUSE_UPGATE="1", LLAMA_DSV41_ZERO_CONCAT="1",
        LLAMA_DSV41_CED_TAIL="2688", GGML_CUDA_NO_PINNED="1",
    )
    print(f"Starting {label}", flush=True)
    proc, record = servers.launch(label, port, argv, env, monitor)
    row["server"] = record
    try:
        row["load_s"] = wait_health(port, proc, monitor, 480)
        verify_load(record, n_max)
        row["vram_loaded"] = read_vram_gib()
        row["vram_delta"] = vram_delta(row["vram_loaded"], row["vram_before"])
        complete(chat_prompt("Respond with OK."), 8, n_max, monitor)
        yield
        monitor.check()
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited unexpectedly")
        row["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        row.update(status="error", error=str(exc))
        raise
    finally:
        servers.stop(port)


def complete(prompt, n_predict, n_max, monitor):
    monitor.check()
    body, wall = checked_post(PORTS["ds41f"], "completion", {
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
        "ignore_eos": True, "cache_prompt": False,
    })
    monitor.check()
    content = body["content"]
    timings = body["timings"]
    if timings["predicted_n"] != n_predict or timings["predicted_per_second"] <= 0:
        raise RuntimeError(f"Expected {n_predict} generated tokens, got {timings}")
    if isinstance(prompt, list) and timings["prompt_n"] != len(prompt):
        raise RuntimeError(f"Expected {len(prompt)} prompt tokens, got {timings['prompt_n']}")
    return {
        "content": content,
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
        "pred_tps": timings["predicted_per_second"],
        "wall_s": wall,
        "timings": {**timings, **compute_spec_metrics(
            timings.get("draft_n", 0), timings.get("draft_n_accepted", 0), n_max
        )},
    }


def depth_prompt(depth, slot, monitor):
    monitor.check()
    # Send token IDs to avoid retokenization changing the depth or shifting the assistant marker.
    port = PORTS["ds41f"]
    prefix = "\n".join(
        f"Section {i:04d} for stream {slot}. Heterogeneous inference clusters use MI210 HBM2e "
        "and EPYC DDR5 to serve sparse Mixture-of-Experts models. Consequently, routed expert "
        "placement and NUMA interleaving affect prefill latency and steady-state decode throughput."
        for i in range(depth // 32)
    )
    body, _ = checked_post(port, "tokenize", {
        "content": "<｜User｜>" + prefix, "add_special": True, "parse_special": True,
    })
    suffix, _ = checked_post(port, "tokenize", {
        "content": "\n\nExplain the bandwidth bottlenecks in this system.\n<｜Assistant｜>",
        "add_special": False, "parse_special": True,
    })
    tokens = body["tokens"][:depth - len(suffix["tokens"])] + suffix["tokens"]
    if len(tokens) != depth:
        raise RuntimeError(f"Unable to construct the {depth}-token prompt")
    return tokens


def run_batch(prompts, n_predict, n_max, slots, monitor):
    started = time.perf_counter()
    if slots == 1:
        rows = {key: complete(prompt, n_predict, n_max, monitor) for key, prompt in prompts.items()}
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
            jobs = {
                key: pool.submit(complete, prompt, n_predict, n_max, monitor)
                for key, prompt in prompts.items()
            }
            rows = {key: job.result() for key, job in jobs.items()}
    wall = time.perf_counter() - started
    if n_max and not any(row["timings"]["draft_n"] for row in rows.values()):
        raise RuntimeError("The speculative batch produced no draft tokens")
    return {
        "np": slots, "n_predict": n_predict, "rows": rows, "wall_s": wall,
        "mean_pred_tps": mean(row["pred_tps"] for row in rows.values()),
        "wall_agg_pred_tps": sum(row["timings"]["predicted_n"] for row in rows.values()) / wall,
    }


def run_depths(row, depths, monitor):
    for depth in depths:
        prompts = {
            f"slot_{slot}": depth_prompt(depth, slot, monitor) for slot in range(row["np"])
        }
        row.setdefault("depths", {})[f"d{depth}"] = run_batch(
            prompts, 64 if depth == 16384 else 128, row["n_max"], row["np"], monitor
        )


def run_holdouts(row, monitor):
    row["holdouts"] = run_batch(
        {name: chat_prompt(body) for name, body in PARITY_PROMPTS.items()},
        128, row["n_max"], row["np"], monitor,
    )


def compare_parity(baseline, candidate):
    table = {}
    for key, base in baseline["holdouts"]["rows"].items():
        draft = candidate["holdouts"]["rows"][key]
        table[key] = {
            "base_sha256": base["sha256"], "draft_sha256": draft["sha256"],
            "exact": base["sha256"] == draft["sha256"] and base["content"] == draft["content"],
        }
    return {"rows": table, "parity_exact_count": sum(row["exact"] for row in table.values())}


def run_arms(result, layers, servers, monitor):
    arms = result["arms"]
    base = arms["base_ced_np1"] = {}
    with ds41f_arm("base_ced_np1", layers, 1, None, base, servers, monitor):
        run_holdouts(base, monitor)
        run_depths(base, (512, 4096, 16384), monitor)

    sweep = arms["dflash2_sweep_np1"] = {}
    table = result["n_max_sweep"]
    for n_max in N_MAX_VALUES:
        key = str(n_max)
        row = sweep[key] = {}
        with ds41f_arm(f"dflash2_np1_n{n_max}", layers, 1, n_max, row, servers, monitor):
            run_holdouts(row, monitor)
            parity = result["greedy_parity"][key] = compare_parity(base, row)
            run_depths(row, (512, 4096), monitor)
            tps = row["holdouts"]["mean_pred_tps"]
            table[key] = {
                "mean_parity_pred_tps": tps, "parity_exact_count": parity["parity_exact_count"],
                "speedup_vs_arm1": tps / base["holdouts"]["mean_pred_tps"],
                "speedup_vs_prior_ced": tps / PRIOR_CED_TPS,
            }

    best = result["best_n_max"] = int(max(table, key=lambda key: table[key]["mean_parity_pred_tps"]))
    winner = arms["dflash2_winner_np1"] = {}
    with ds41f_arm("dflash2_winner_np1", layers, 1, best, winner, servers, monitor):
        run_depths(winner, (16384,), monitor)
        for name in RESIDENTS:
            monitor.check()
            live = probe_resident(name, PORTS[name])
            baseline = result["resident_state"]["resident_baselines"][name]["mean_pred_tps"]
            delta = live["mean_pred_tps"] - baseline
            result["coresident_live_probes"][name] = {
                **live, "baseline_pred_tps": baseline, "delta_pred_tps": delta,
                "regression_pct": -100 * delta / baseline,
            }

    draft_np4 = arms["dflash2_np4"] = {}
    with ds41f_arm("dflash2_np4", layers, 4, best, draft_np4, servers, monitor):
        run_holdouts(draft_np4, monitor)
        run_depths(draft_np4, (512, 4096), monitor)

    base_np4 = arms["base_ced_np4"] = {}
    with ds41f_arm("base_ced_np4", layers, 4, None, base_np4, servers, monitor):
        run_holdouts(base_np4, monitor)
        run_depths(base_np4, (512,), monitor)

    winning_sweep = sweep[str(best)]
    for depth, base_batch in base["depths"].items():
        draft_batch = (winner if depth == "d16384" else winning_sweep)["depths"][depth]
        result["depth_scaling"][depth] = {
            "base_pred_tps": base_batch["mean_pred_tps"],
            "draft_pred_tps": draft_batch["mean_pred_tps"],
            "speedup_vs_arm1": draft_batch["mean_pred_tps"] / base_batch["mean_pred_tps"],
            "speedup_vs_prior_ced": draft_batch["mean_pred_tps"] / PRIOR_CED_TPS,
        }
    result["np4_comparison"] = {
        workload: {
            "draft_wall_agg_pred_tps": draft["wall_agg_pred_tps"],
            "base_wall_agg_pred_tps": control["wall_agg_pred_tps"],
            "speedup": draft["wall_agg_pred_tps"] / control["wall_agg_pred_tps"],
        }
        for workload, draft, control in (
            ("holdouts", draft_np4["holdouts"], base_np4["holdouts"]),
            ("d512", draft_np4["depths"]["d512"], base_np4["depths"]["d512"]),
        )
    }
    result["speedup_vs_arm1"] = table[str(best)]["speedup_vs_arm1"]
    result["speedup_vs_prior_ced"] = table[str(best)]["speedup_vs_prior_ced"]
    result["np4_comparison"]["holdout_parity"] = compare_parity(base_np4, draft_np4)


def log_checks(records):
    load_errors, oom_events = [], []
    for record in records:
        raw = Path(record["log"]).read_bytes()
        load_size = record["load_bytes"]
        report = parse_dflash_log(raw[:load_size].decode(errors="replace"))
        record["load_report"] = report
        load_errors.extend({"log": record["log"], "line": line} for line in report["load_error_lines"])
        oom_lines = [line for line in raw.decode(errors="replace").splitlines() if OOM_PATTERN.search(line)]
        record["oom_count"] = len(oom_lines)
        oom_events.extend({"log": record["log"], "line": line} for line in oom_lines)
    return load_errors, oom_events


def apply_verdict(result):
    key = str(result["best_n_max"])
    sweep = result["n_max_sweep"]
    result["checks"] = {
        "completed": result["status"] == "complete",
        "zero_load_errors": result["load_error_count"] == 0,
        "zero_oom": result["oom_count"] == 0,
        "exact_greedy_parity": all(
            sweep.get(str(n), {}).get("parity_exact_count") == len(PARITY_PROMPTS)
            for n in N_MAX_VALUES
        ),
        "faster_than_arm1": sweep.get(key, {}).get("speedup_vs_arm1", 0) > 1,
        "thermal_under_80c": (
            result["max_cpu_temp_c"] is not None and result["max_cpu_temp_c"] < 80
        ),
        "resident_regressions_under_5pct": all(
            result["coresident_live_probes"].get(name, {}).get("regression_pct", float("inf")) < 5
            for name in RESIDENTS
        ),
    }
    result["verdict"] = "GO" if all(result["checks"].values()) else "NO_GO"


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def adopt_residents(servers):
    state = json.loads(STATE_FILE.read_text())
    for name in RESIDENTS:
        record = state["servers"][name]
        port = PORTS[name]
        if record["port"] == port and record["start"] and process_start(record["pid"]) == record["start"]:
            servers.active[port] = record
            servers.records.append(record)
    if len(servers.active) != len(RESIDENTS):
        raise RuntimeError("The recorded resident stack is incomplete; run --stage resident-only")
    for port in servers.active:
        if http_get(f"http://127.0.0.1:{port}/health") != 200:
            raise RuntimeError(f"Resident server on port {port} is unhealthy")
    return state


def selected_layers(snapshot, n0, n1):
    safe = choose_layers_dflash2(snapshot)
    selected = (safe[0] if n0 is None else n0, safe[1] if n1 is None else n1)
    if any(selected[i] > safe[i] for i in range(2)):
        raise ValueError(f"Layer overrides {selected} exceed the measured safe limits {safe}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("resident-only", "ds41f-arms", "all"), required=True)
    parser.add_argument("--n0", type=int, choices=range(41))
    parser.add_argument("--n1", type=int, choices=range(41))
    args = parser.parse_args()
    servers = Servers()
    monitor = ThermalMonitor(servers, limit_c=80.0)
    result = {
        "schema": SCHEMA, "stage": args.stage, "status": "running",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary": str(V14_BIN), "binary_revision": V14_REV,
        "drafter": {"path": str(DRAFT_MODEL), "sha256": None},
        "prior_ced_pred_tps": PRIOR_CED_TPS,
        "resident_state": None, "vram_before_ds41f": None, "gpu_moe_layers": None,
        "arms": {}, "greedy_parity": {}, "n_max_sweep": {}, "best_n_max": None,
        "depth_scaling": {}, "np4_comparison": {}, "coresident_live_probes": {}, "errors": [],
        "speedup_vs_arm1": None, "speedup_vs_prior_ced": None,
    }

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, interrupted)
    leave_residents = False
    try:
        if args.stage == "ds41f-arms":
            result["resident_state"] = adopt_residents(servers)
        monitor.start()
        if args.stage != "ds41f-arms":
            result["resident_state"] = start_resident_stack(servers, monitor)
        if args.stage == "resident-only":
            monitor.stop()
            monitor.check()
            write_json(STATE_FILE, result["resident_state"])
            leave_residents = True
            return 0
        with DRAFT_MODEL.open("rb") as stream:
            result["drafter"]["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        result["vram_before_ds41f"] = read_vram_gib()
        n0, n1 = selected_layers(result["vram_before_ds41f"], args.n0, args.n1)
        result["gpu_moe_layers"] = {
            "rocm0": n0, "rocm1": n1, "total": n0 + n1, "reserve_gib": RESERVE_GIB,
            "delta_layers_vs_prior_ced": n0 + n1 - 5,
        }
        run_arms(result, (n0, n1), servers, monitor)
        monitor.check()
        result["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - record aborts after teardown
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["status"] = "error"
        print(result["errors"][-1], flush=True)
    finally:
        monitor.stop()
        if not leave_residents:
            try:
                servers.stop_all()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                result["errors"].append(str(exc))
                result["status"] = "error"
        if args.stage != "resident-only":
            try:
                load_errors, oom_events = log_checks(servers.records)
            except OSError as exc:
                result["errors"].append(str(exc))
                result["status"] = "error"
                load_errors, oom_events = [], []
            if not oom_events:
                oom_events = [
                    {"log": None, "line": line} for line in result["errors"]
                    if OOM_PATTERN.search(line)
                ]
            result.update(
                max_cpu_temp_c=monitor.max_temp_c, thermal_failure=monitor.failure,
                load_error_count=len(load_errors), load_errors=load_errors,
                oom_count=len(oom_events), oom_events=oom_events,
            )
            if monitor.failure:
                result["status"] = "error"
            apply_verdict(result)
            write_json(RECEIPT, result)
            print(f"{result['verdict']} {RECEIPT}", flush=True)
    return 0 if result.get("verdict") == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
