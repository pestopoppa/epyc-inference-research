#!/usr/bin/env python3
"""Stage 1 baseline. Run --help for inputs. GPU launch requires --execute.

Use local GGUFs, a dedicated MI210 and rocprofv3 counters supported by that
installation. Each pass gets its own artifacts. The gate uses the trace-only
pass because counter collection can serialize or perturb dispatches.
"""
import argparse
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener

BIN = Path("/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin")
DEPTHS = (32768, 65536)
RECEIPT = Path(__file__).resolve().with_name("KV-ROW-PAD-128B-STAGE1.json")
ATTENTION = re.compile(r"flash.?attn|flash.?attention|fattn", re.I)
HTTP = build_opener(ProxyHandler({}))
MIB = 1024**2
CLOCK = time.CLOCK_MONOTONIC
TURN_COUNT = 20
TURN_TOKENS = 128
NAMED = ("Qwen3.8-27B-Q8_0", "Qwen4-35B-A3B-Q8_0")


def eligible(cache_type, row_bytes):
    return cache_type.lower() == "f16" and row_bytes in (2048, 4096)


def attention_gate(shares, threshold):
    return (
        0 < threshold <= 1
        and set(shares) == set(DEPTHS)
        and all(threshold <= share <= 1 for share in shares.values())
    )


def slope_result(samples, limit=0.05, growth_limit=1.0):
    if len(samples) != TURN_COUNT + 1 or any(n <= 0 for n in samples):
        raise ValueError("Expected positive VRAM samples at baseline and after 20 turns")
    mean = sum(samples) / len(samples)
    midpoint = TURN_COUNT / 2
    slope = sum((i - midpoint) * (n - mean) for i, n in enumerate(samples))
    slope /= MIB * sum((i - midpoint)**2 for i in range(len(samples)))
    growth = (max(samples) - samples[0]) / MIB
    return {"mib_per_turn": slope, "peak_growth_mib": growth,
            "pass": slope <= limit and growth <= growth_limit}


def gguf_rows(path):
    """Read GQA geometry without loading weights or tensor payloads."""
    with path.open("rb") as stream:
        def scalar(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def string(keep):
            size = scalar("Q")
            if keep:
                if size > 65536:
                    raise ValueError("Unexpected GGUF metadata string length")
                return stream.read(size).decode()
            stream.seek(size, os.SEEK_CUR)

        formats = dict(enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None,
                                  None, "Q", "q", "d")))

        def value(kind, keep):
            if kind == 8:
                return string(keep)
            if kind == 9:
                item_kind, count = scalar("I"), scalar("Q")
                if not keep and formats[item_kind]:
                    stream.seek(count * struct.calcsize("<" + formats[item_kind]), os.SEEK_CUR)
                    return None
                if count > 2_000_000 or (keep and count > 4096):
                    raise ValueError("Unexpected GGUF metadata array length")
                if keep:
                    return [value(item_kind, True) for _ in range(count)]
                for _ in range(count):
                    value(item_kind, False)
                return None
            return scalar(formats[kind])

        if stream.read(4) != b"GGUF" or scalar("I") not in (2, 3):
            raise ValueError("Expected a little-endian GGUF v2/v3")
        tensor_count = scalar("Q")
        count = scalar("Q")
        if count > 100_000:
            raise ValueError("Unexpected GGUF metadata count")
        suffixes = (".block_count", ".embedding_length", ".attention.head_count",
                    ".attention.head_count_kv", ".attention.key_length", ".attention.value_length",
                    ".attention.kv_lora_rank")
        meta = {}
        for _ in range(count):
            key, kind = string(True), scalar("I")
            keep = key == "general.architecture" or key.endswith(suffixes)
            item = value(kind, keep)
            if keep:
                meta[key] = item

        # Separate K/V projections identify attention layers in hybrid GGUFs.
        projections = {}
        if tensor_count > 1_000_000:
            raise ValueError("Unexpected GGUF tensor count")
        for _ in range(tensor_count):
            name = string(True)
            rank = scalar("I")
            if not 1 <= rank <= 4:
                raise ValueError("Invalid GGUF tensor rank")
            dims = [scalar("Q") for _ in range(rank)]
            scalar("I")
            scalar("Q")
            match = re.fullmatch(r"blk\.(\d+)\.attn_([kv])\.weight", name)
            if match and len(dims) == 2:
                projections.setdefault(int(match[1]), {})[match[2]] = dims[1]

    arch = meta["general.architecture"]
    if meta.get(arch + ".attention.kv_lora_rank", 0):
        raise ValueError("MLA geometry is outside this GQA profile")
    layers = meta[arch + ".block_count"]

    def layer_value(suffix, layer, default=None):
        data = meta.get(arch + "." + suffix, default)
        return data[layer] if isinstance(data, list) else data

    rows = []
    for layer in range(layers):
        if projections and layer not in projections:
            continue
        heads = layer_value("attention.head_count", layer)
        kv_heads = layer_value("attention.head_count_kv", layer, heads)
        if not heads or not kv_heads:
            continue
        embedding = layer_value("embedding_length", layer)
        fallback = embedding // heads if embedding % heads == 0 else None
        k_dim = layer_value("attention.key_length", layer, fallback)
        v_dim = layer_value("attention.value_length", layer, fallback)
        if not k_dim or not v_dim:
            raise ValueError(f"Unknown attention dimensions for layer {layer}")
        k, v = 2 * kv_heads * k_dim, 2 * kv_heads * v_dim
        projection = projections.get(layer, {})
        confirmed = projection == {"k": k // 2, "v": v // 2}
        if projection and not confirmed:
            raise ValueError(f"GQA metadata disagrees with K/V projection widths at layer {layer}")
        rows.append({"layer": layer, "kv_heads": kv_heads, "k_bytes": k, "v_bytes": v,
                     "confirmed_by_separate_projections": confirmed,
                     "eligible": eligible("f16", k) or eligible("f16", v)})
    if not rows:
        raise ValueError("No GQA rows found")
    return {"architecture": arch, "f16_gqa_rows": rows}


def now():
    return time.clock_gettime_ns(CLOCK)


def request(port, route, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1:{port}/{route}", data,
                  {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)


def reserve_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def terminate(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def server_pid(root):
    pending = [root]
    while pending:
        pid = pending.pop()
        proc = Path("/proc") / str(pid)
        try:
            if (proc / "exe").resolve(strict=True).name == "llama-server":
                return pid
            pending.extend(map(int, (proc / f"task/{pid}/children").read_text().split()))
        except FileNotFoundError:
            continue
    raise RuntimeError("Could not identify owned llama-server PID")


def own_vram(pid):
    process = Path("/sys/class/kfd/kfd/proc") / str(pid)
    samples = [int(p.read_text().strip()) for p in process.glob("vram_*")]
    active = [n for n in samples if n > 0]
    if len(active) != 1:
        raise RuntimeError(f"Expected own-PID KFD VRAM on exactly one GPU, got {active}")
    return active[0]


def common(model):
    return ["-m", str(model), "-ngl", "999", "-ctk", "f16", "-ctv", "f16"]


@contextmanager
def server(model, depth, directory, args, env, mode, counter=None):
    port = reserve_port()
    trace = ["--hip-trace"] if mode == "slope" else ["--kernel-trace"]
    prefix = [args.rocprof, *trace, "--output-format", "csv",
              "--output-directory", str(directory)]
    directory.mkdir(parents=True, exist_ok=True)
    if counter:
        pmc_file = directory / "pmc.txt"
        pmc_file.write_text(f"pmc: {counter}\n")
        prefix += ["-i", str(pmc_file)]
    cmd = prefix + ["--", str(BIN / "llama-server"), *common(model), "-fa", "on",
                    "--host", "127.0.0.1", "--port", str(port),
                    "-c", str(depth + 4096), "-np", "1", "--kv-unified", "--no-context-shift"]
    (directory / "command.json").write_text(json.dumps(cmd))
    with (directory / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        owned = None
        try:
            deadline = time.monotonic() + args.timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if request(port, "health", timeout=1).get("status") == "ok":
                        owned = server_pid(proc.pid)
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            if owned is None:
                raise RuntimeError(f"Server failed readiness, see {directory}")
            startup = (directory / "server.log").read_text(errors="ignore")
            if "gfx90a" not in startup or "MI210" not in startup:
                prod = subprocess.check_output(["rocm-smi", "--showproductname"], text=True, timeout=15)
                if "MI210" not in prod and "0x740f" not in prod:
                    raise RuntimeError("Server log and rocm-smi did not identify an MI210 gfx90a")
            own_vram(owned)
            yield port, owned
            os.kill(owned, signal.SIGINT)
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Profiler exited unsuccessfully, see {directory}")
        finally:
            terminate(proc)


def complete(port, tokens, n_predict, timeout):
    return request(port, "completion", {
        "prompt": tokens, "n_predict": n_predict, "cache_prompt": True,
        "temperature": 0, "ignore_eos": True, "return_tokens": True,
        "seed": 1234, "id_slot": 0,
    }, timeout)


def workload(port, depth, timeout):
    seed = request(port, "tokenize", {
        "content": "The survey measured water temperature before sunrise. ",
        "add_special": True,
    }, timeout)["tokens"]
    if not seed:
        raise RuntimeError("Empty tokenization")
    prompt = (seed * math.ceil(depth / len(seed)))[:depth]
    result = complete(port, prompt, 1, timeout)
    if result["timings"]["prompt_n"] != depth or result.get("truncated"):
        raise RuntimeError("Cold prefill did not evaluate the requested depth")
    return prompt


def decode(port, prompt, count, timeout, prompt_n=1):
    start = now()
    result = complete(port, prompt, count, timeout)
    end = now()
    timing = result["timings"]
    if (not (1 <= timing["prompt_n"] <= max(prompt_n, 16)) or timing["predicted_n"] != count
            or len(result.get("tokens", [])) != count or result.get("truncated")):
        raise RuntimeError(f"Expected 1..{max(prompt_n, 16)} prompt evaluations and {count} generated tokens: {timing}")
    return (start, end), result["tokens"]


def read_trace(directory, fragment):
    paths = sorted(directory.rglob(f"*{fragment}*.csv"))
    if not paths:
        raise RuntimeError(f"Missing {fragment} CSV in {directory}")
    for path in paths:
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)


def events(directory, fragment, window, pid):
    start, end = window
    for row in read_trace(directory, fragment):
        if row.get("Process_Id") and int(row["Process_Id"]) != pid:
            continue
        begin, finish = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if start <= begin < finish <= end:
            yield row, (begin, finish)


def union_ns(intervals):
    total = end = 0
    for begin, finish in sorted(intervals):
        total += max(0, finish - max(begin, end))
        end = max(end, finish)
    return total


def measure(directory, window, pid, counter=None):
    kernels = list(events(directory, "kernel_trace", window, pid))
    attention = [(row, span) for row, span in kernels if ATTENTION.search(row["Kernel_Name"])]
    if not attention:
        raise RuntimeError("No attention dispatches inside the CLOCK_MONOTONIC decode window")
    wall = window[1] - window[0]
    attn_ns = union_ns(span for _, span in attention)
    result = {"window_monotonic_ns": window, "pid": pid, "request_wall_ns": wall, "gpu_active_ns": union_ns(span for _, span in kernels),
              "attention_wall_ns": attn_ns, "attention_share": attn_ns / wall,
              "attention_dispatches": len(attention),
              "attention_kernels": sorted({row["Kernel_Name"] for row, _ in attention})}
    if counter:
        id_col = "Dispatch_Id" if ("Dispatch_Id" in attention[0][0]) else "Correlation_Id"
        ids = {row[id_col] for row, _ in attention}
        values = {}
        for row in read_trace(directory, "counter_collection"):
            k_id = row.get(id_col) or row.get("Dispatch_Id") or row.get("Correlation_Id")
            if k_id in ids and row["Counter_Name"] == counter:
                if k_id in values:
                    values[k_id] += float(row["Counter_Value"])
                else:
                    values[k_id] = float(row["Counter_Value"])
        if not values or not all(math.isfinite(v) and v >= 0 for v in values.values()):
            raise RuntimeError(f"Incomplete or invalid {counter} coverage for attention dispatches")
        result["counter"] = {"name": counter, "sum": sum(values.values()), "matched": len(values), "expected": len(ids)}
    return result


def slope_probe(model, directory, args, env):
    with server(model, DEPTHS[-1], directory, args, env, "slope") as (port, pid):
        prompt = workload(port, DEPTHS[-1], args.timeout)
        _, warm = decode(port, prompt, TURN_TOKENS, args.timeout)
        prompt += warm
        samples = [own_vram(pid)]
        windows = []
        turn_token = request(port, "tokenize", {"content": " Continue"}, args.timeout)["tokens"][-1]
        for _ in range(TURN_COUNT):
            prompt.append(turn_token)
            window, reply = decode(port, prompt, TURN_TOKENS, args.timeout, prompt_n=2)
            prompt += reply
            windows.append(window)
            samples.append(own_vram(pid))
    calls = [
        [row["Function"] for row, _ in events(directory, "hip_api_trace", window, pid)]
        for window in windows
    ]
    launches = [sum(name.startswith("hipGraphLaunch") for name in turn) for turn in calls]
    instantiates = sum(name.startswith("hipGraphInstantiate") for turn in calls for name in turn)
    destroys = sum(name == "hipGraphExecDestroy" for turn in calls for name in turn)
    updates = sum(name.startswith("hipGraphExecUpdate") for turn in calls for name in turn)
    result = slope_result(samples, args.slope_limit, args.growth_limit)
    result["pass"] &= all(launches) and instantiates > 0 and destroys > 0 and updates == 0
    return {**result, "pid": pid, "samples_bytes": samples, "graph_launches_per_turn": launches,
            "graph_instantiates": instantiates, "graph_exec_destroys": destroys,
            "graph_exec_updates": updates, "tokens_per_turn": TURN_TOKENS}


def bench(model, depth, directory, args, env):
    cmd = [str(BIN / "llama-bench"), *common(model), "-fa", "1", "-p", "0",
           "-n", "16", "-d", str(depth), "-r", "1", "-o", "json"]
    with (directory / f"bench-{depth}.json").open("w") as out, (
            directory / f"bench-{depth}.log").open("w") as err:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True)
        try:
            if proc.wait(timeout=args.timeout):
                raise RuntimeError(f"llama-bench failed at {depth}, see {err.name}")
        finally:
            terminate(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=GGUF",
                        help="Provide both named Qwen models and up to two extra GQA candidates")
    parser.add_argument("--execute", action="store_true", help="Explicitly allow GPU execution")
    parser.add_argument("--device", default="0", help="HIP visible device for an authorized run")
    parser.add_argument("--rocprof", default="rocprofv3")
    parser.add_argument("--l2-stall-counter", help="Installed gfx90a L2 stall counter")
    parser.add_argument("--hbm-stall-counter", help="Installed gfx90a HBM-facing stall counter")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--slope-limit", type=float, default=0.05, help="MiB per turn")
    parser.add_argument("--growth-limit", type=float, default=1.0, help="Peak MiB above baseline")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per request/start/bench")
    args = parser.parse_args()
    models = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in models:
            parser.error("Use unique NAME=GGUF arguments")
        models[name] = Path(path).resolve()
    if not set(NAMED) <= models.keys() or len(models) > 4:
        parser.error(f"Specify {', '.join(NAMED)} and at most two additional models")
    if (not 0 < args.threshold <= 1 or not 1 <= args.timeout <= 1800
            or not all(math.isfinite(v) and v >= 0 for v in (args.slope_limit, args.growth_limit))):
        parser.error("Invalid gate, slope/growth limit, or timeout")
    stall_counters = {"l2": args.l2_stall_counter, "hbm": args.hbm_stall_counter}
    if args.execute and (os.environ.get("HIP_VISIBLE_DEVICES") == "-1" or not all(stall_counters.values())):
        parser.error("GPU execution requires a GPU-enabled shell and both stall counters")
    if any(v and not re.fullmatch(r"[A-Za-z0-9_]+", v) for v in stall_counters.values()):
        parser.error("Use installed gfx90a stall counter names")
    if args.l2_stall_counter and args.l2_stall_counter == args.hbm_stall_counter:
        parser.error("L2 and HBM stall counters must be distinct")
    counters = list(dict.fromkeys(["TCC_HIT", "TCC_EA_RDREQ", "FETCH_SIZE",
                                  *(v for v in stall_counters.values() if v)]))
    receipt = {"status": "metadata_only", "patch_gate": False, "threshold": args.threshold,
               "slope_limit_mib_per_turn": args.slope_limit, "growth_limit_mib": args.growth_limit,
               "counters": counters, "stall_counters": stall_counters, "models": {}}
    try:
        for name, path in models.items():
            receipt["models"][name] = {"path": str(path), **gguf_rows(path), "depths": {}}
        if args.execute:
            env = dict(os.environ, HIP_VISIBLE_DEVICES=args.device, LLAMA_KV_PADDING="0",
                       LLAMA_KV_HEAD_MAJOR="0")
            for key in ("GGML_CUDA_DISABLE_GRAPHS", "GGML_HIP_DISABLE_GRAPHS"):
                env.pop(key, None)
            artifacts = Path(tempfile.mkdtemp(prefix="kv-pad-stage1-", dir=RECEIPT.parent))
            receipt["artifacts"] = str(artifacts)
            for name, path in models.items():
                target = receipt["models"][name]
                directory = artifacts / name
                directory.mkdir()
                for depth in DEPTHS:
                    profile = {"counters": {}}
                    target["depths"][depth] = profile
                    for counter in [None, *counters]:
                        pass_dir = directory / f"{depth}-{counter or 'trace'}"
                        with server(path, depth, pass_dir, args, env, "profile", counter) as (port, pid):
                            prompt = workload(port, depth, args.timeout)
                            window, _ = decode(port, prompt, 16, args.timeout)
                        stats = measure(pass_dir, window, pid, counter)
                        if counter:
                            profile["counters"][counter] = stats
                        else:
                            profile["trace"] = stats
                            bench(path, depth, directory, args, env)
                target["attention_gate"] = attention_gate(
                    {depth: profile["trace"]["attention_share"]
                     for depth, profile in target["depths"].items()}, args.threshold)
                target["eligible"] = any(row["eligible"] for row in target["f16_gqa_rows"])
            candidates = [name for name, result in receipt["models"].items() if result["eligible"]]
            probe_name = next((name for name in candidates if receipt["models"][name]["attention_gate"]),
                              candidates[0] if candidates else next(iter(models)))
            receipt["vram_model"] = probe_name
            receipt["vram"] = slope_probe(models[probe_name], artifacts / "slope", args, env)
            receipt["patch_gate"] = bool(candidates and receipt["models"][probe_name]["attention_gate"]
                                         and receipt["vram"]["pass"])
            receipt["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        receipt.update(status="failed", patch_gate=False, error=f"{type(exc).__name__}: {exc}")
    temporary = RECEIPT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    temporary.replace(RECEIPT)
    print(f"{RECEIPT}: {receipt['status']}, patch_gate={receipt['patch_gate']}")
    return int(receipt["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
