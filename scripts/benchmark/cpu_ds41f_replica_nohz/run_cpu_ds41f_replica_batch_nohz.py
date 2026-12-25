"""Stage with --dry-run. Live use requires --run under taskset -c 48-95."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import itertools
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from host_irq_c6_audit import (
    AUDIT,
    HERE,
    audit,
    irq_rates,
    parse_loc,
    read,
    rounded,
    telemetry,
    write_json,
)

SERVER = Path("/mnt/raid0/llm/tmp/wt-s2-v14-unified-cert/build-cpu-llg/bin/llama-server")
MODEL_DIR = Path("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4")
SHARDS = tuple(MODEL_DIR / f"DeepSeek-V4.1-Flash-1214-AD-MXFP4-{i:05d}-of-00010.gguf"
               for i in range(1, 11))
ALL = tuple(range(48, 96))
REPLICAS = (ALL[:24], ALL[24:])
GIB = 1024 ** 3
GEN = 64
PORTS = (18460, 18461, 18462, 18463, 18464, 18465)
RECEIPT = HERE / "cpu_ds41f_replica_batch_nohz.json"
TASK = "CPU-DS41F-REPLICA-VS-BATCH-AND-NOHZ-1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def guard(cpus, threads):
    if not 1 <= threads <= 48 or len(cpus) != threads or len(set(cpus)) != threads:
        raise ValueError("CPU count must match thread count within 1–48")
    if not set(cpus) <= set(ALL):
        raise ValueError("CPU affinity must stay within cores 48–95")


def command(cpus, threads, port, slots, cache_mib, context):
    guard(cpus, threads)
    if port not in PORTS:
        raise ValueError("unapproved port")
    return [
        "nice", "-n", "19", "taskset", "-c", ",".join(map(str, cpus)),
        "numactl", "--interleave=2,3", str(SERVER), "-m", str(SHARDS[0]),
        "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "--no-kv-offload",
        "-t", str(threads), "-tb", str(threads), "-np", str(slots), "-c", str(context),
        "--mmap", "--no-jinja", "--chat-template", "chatml", "--cache-ram", str(cache_mib), "--kv-unified",
    ]


def plan():
    return {
        "batch2": [command(ALL, 48, 18460, 2, 0, 2048)],
        "batch4": [command(ALL, 48, 18461, 4, 0, 4096)],
        "replica2": [command(cpus, 24, port, 1, 0, 1024)
                     for cpus, port in zip(REPLICAS, PORTS[2:4])],
        "replica4": [command(cpus, 24, port, 2, 0, 2048)
                     for cpus, port in zip(REPLICAS, PORTS[2:4])],
        "hydration": [command(ALL, 48, 18464, 1, 16384, 45056)],
        "hydration_control": [command(ALL, 48, 18465, 1, 0, 45056)],
    }


def memory_budget(nodes, weight_bytes):
    capacity = [
        (nodes[str(node)].get("capacity_kib") or nodes[str(node)]["size_mib"] * 1024) * 1024
        for node in (2, 3)
    ]
    # Allow for two server heaps, a 16 GiB RAM cache in the separate hydration
    # arm, KV/compute buffers, page-placement skew and other host allocations.
    required = (weight_bytes + 1) // 2 + 48 * GIB
    return {"node_capacity_bytes": capacity, "weight_bytes": weight_bytes,
            "private_replica_weight_fit": all(size >= weight_bytes for size in capacity),
            "shared_mmap_capacity_fit": all(size >= required for size in capacity),
            "required_per_node_bytes": required, "policy": "shared mmap, both memory policies interleave 2,3"}


def live_memory(nodes, budget):
    for node, cpus in zip((2, 3), REPLICAS):
        if not set(cpus) <= set(nodes[str(node)]["cpus"]):
            raise RuntimeError("benchmark CPU/NUMA topology changed")
        raw = read(f"/sys/devices/system/node/node{node}/meminfo") or ""
        fields = {key: int(value) for key, value in
                  re.findall(r"^Node \d+ (\S+):\s+(\d+) kB", raw, re.MULTILINE)}
        # Estimate reclaimable clean file pages, without taking credit for swap.
        available = (fields["MemFree"] + max(0, fields["Active(file)"] + fields["Inactive(file)"]
                     - fields["Dirty"] - fields["Writeback"] - fields["Shmem"]
                     - fields["Unevictable"])) * 1024
        if available < budget["required_per_node_bytes"]:
            raise RuntimeError(f"NUMA node {node} lacks estimated reclaimable RAM")
    if not budget["shared_mmap_capacity_fit"]:
        raise RuntimeError("shared weights and runtime reserve exceed node capacity")
    cgroup = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                  if line.startswith("0::"))
    group = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    root = Path("/sys/fs/cgroup")
    while group == root or root in group.parents:
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            current = int((group / "memory.current").read_text())
            if int(limit) - current < 2 * budget["required_per_node_bytes"]:
                raise RuntimeError("cgroup memory headroom is insufficient")
        if group == root:
            break
        group = group.parent


def expected_union(experts, fanout, width):
    if not 1 <= fanout <= experts or width < 1:
        raise ValueError("invalid expert dimensions")
    return experts * (1 - (1 - fanout / experts) ** width)


def empirical_union(steps, width):
    """Compare co-scheduled per-layer routed IDs to separate request reads."""
    union = separate = layers = 0
    for requests in steps:
        if len(requests) != width or not requests[0] or any(
            len(request) != len(requests[0]) for request in requests
        ):
            raise ValueError("expected [step][request][layer][expert_id] with matched layers")
        for layer in zip(*requests):
            sets = [set(ids) for ids in layer]
            if any(len(ids) != 6 or min(ids) < 0 or max(ids) >= 256 for ids in sets):
                raise ValueError("expected six unique DS41F expert IDs in 0–255 per layer")
            union += len(set.union(*sets))
            separate += sum(map(len, sets))
            layers += 1
    if not layers:
        raise ValueError("empty expert trace")
    return {"step_layers": layers, "mean_union": union / layers,
            "mean_separate": separate / layers, "separate_to_union": separate / union}


def aggregate(rows):
    tokens = sum(row["tokens"] for row in rows)
    first, last = min(row["start"] for row in rows), max(row["end"] for row in rows)
    decode_start = min(row["first"] for row in rows)
    overlap_start, overlap_end = max(row["first"] for row in rows), min(row["end"] for row in rows)
    decode_duration = last - decode_start
    return {
        "aggregate_tok_s": tokens / (last - first),
        "decode_window_tok_s": (tokens - len(rows)) / decode_duration if decode_duration > 0 else None,
        "all_requests_decode_overlap_s": max(0, overlap_end - overlap_start),
        "requests": [{key: value for key, value in row.items() if key not in {"start", "first", "end", "output_ids"}}
                     for row in rows],
    }


def hydration_math(rows):
    cold = rows[0]
    return [{"turn": index, "ttft_s": row["ttft_s"], "cache_n": row["cache_n"],
             "cold_over_turn_ttft": cold["ttft_s"] / row["ttft_s"],
             "ttft_saved_s": cold["ttft_s"] - row["ttft_s"],
             "matches_cold_tokens": row["output_ids"] == cold["output_ids"]}
            for index, row in enumerate(rows, 1)]


def request(port, route, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=data,
                                 headers={"Content-Type": "application/json"})
    return HTTP.open(req, timeout=timeout)


def complete(port, prompt, count, cache, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=30)
    start = time.monotonic()
    stamps, output_ids = [], []
    timing = None
    body = {"prompt": prompt, "stream": True, "return_tokens": True, "n_predict": count,
            "cache_prompt": cache, "temperature": 0, "seed": 42, "ignore_eos": True}
    with request(port, "/completion", body) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            stamp = time.monotonic()
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError("completion stream returned an error")
            if event.get("stop"):
                timing = event.get("timings")
                continue
            ids = event.get("tokens") or []
            if ids:
                stamps.append(stamp)
                output_ids.extend(ids)
    if timing is None or timing["predicted_n"] != count or len(output_ids) != count:
        raise RuntimeError("missing final timing or completion token count mismatch")
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    return {"start": start, "first": stamps[0], "end": stamps[-1], "tokens": count,
            "output_ids": output_ids, "ttft_s": stamps[0] - start,
            "per_request_tok_s": (count - 1) / (stamps[-1] - stamps[0]) if gaps else None,
            "mean_itl_s": statistics.mean(gaps) if len(stamps) == count and gaps else None,
            "mean_stream_event_gap_s": statistics.mean(gaps) if gaps else None,
            "stream_token_events": len(stamps), "server_decode_tok_s": timing["predicted_per_second"],
            "cache_n": timing["cache_n"], "prompt_n": timing["prompt_n"]}


def memory_sample(pid):
    raw = read(f"/proc/{pid}/smaps_rollup") or ""
    sample = {key.lower() + "_kib": int(value) for key, value in
              re.findall(r"^(Rss|Pss):\s+(\d+) kB", raw, re.MULTILINE)}
    # Page-cache placement is observed per mapping. These counts can include
    # the same physical pages in multiple replicas.
    for line in (read(f"/proc/{pid}/numa_maps") or "").splitlines():
        if "file=" in line and "DeepSeek-V4.1-Flash-1214-AD-MXFP4-" in line:
            for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
                key = f"model_mapped_node{node}_pages"
                sample[key] = sample.get(key, 0) + int(pages)
    return sample


@contextlib.contextmanager
def servers(commands, label, nodes, budget):
    live_memory(nodes, budget)
    ports = [int(cmd[cmd.index("--port") + 1]) for cmd in commands]
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    peaks = {}
    stop = threading.Event()
    with contextlib.ExitStack() as stack:
        processes = []
        for port, cmd in zip(ports, commands):
            log = HERE / f"{label}-{port}.log"
            fd = os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            handle = stack.enter_context(os.fdopen(fd, "ab"))
            env = {"PATH": os.defpath, "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
                   "CUDA_VISIBLE_DEVICES": "-1", "TMPDIR": str(HERE)}
            proc = subprocess.Popen(
                cmd, cwd=HERE, stdout=handle, stderr=handle, env=env, start_new_session=True,
            )
            processes.append(proc)
            stack.callback(terminate, proc)

        def sample():
            while not stop.is_set():
                current = {}
                for port, proc in zip(ports, processes):
                    if proc.poll() is None:
                        for key, value in memory_sample(proc.pid).items():
                            per_port = peaks.setdefault(str(port), {})
                            per_port[key] = max(per_port.get(key, 0), value)
                            current[key] = current.get(key, 0) + value
                for key, value in current.items():
                    total = peaks.setdefault("simultaneous_total", {})
                    total[key] = max(total.get(key, 0), value)
                stop.wait(1)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        stack.callback(sampler.join)
        stack.callback(stop.set)
        deadline = time.monotonic() + 1800
        for port, proc in zip(ports, processes):
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with request(port, "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"server on port {port} did not become ready")
        for cmd, proc in zip(commands, processes):
            mask = set(map(int, cmd[cmd.index("-c") + 1].split(",")))
            if os.sched_getaffinity(proc.pid) != mask:
                raise RuntimeError("server affinity differs from the requested mask")
        yield ports, peaks


def terminate(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def tokenized(port, text):
    with request(port, "/tokenize", {"content": text, "add_special": True}) as response:
        return json.load(response)["tokens"]


def hydration(port):
    result = {}
    for size in (16384, 40960):
        text = f"Document {size}\n" + "The orchard ledger records rainfall and harvest dates.\n" * 6500
        ids = tokenized(port, text)
        if len(ids) < size:
            raise RuntimeError("hydration fixture is too short")
        prompt = ids[:size]
        rows = []
        for turn in range(3):
            if turn:
                # A different prompt displaces the prior slot prefix. The
                # cache-disabled arm controls for the same intervening work.
                complete(port, "Unrelated control: list three geometric shapes.", 4, True)
            rows.append(complete(port, prompt, 8, turn != 0))
            if rows[-1]["prompt_n"] + rows[-1]["cache_n"] != size:
                raise RuntimeError("unexpected hydration prompt token accounting")
        turns = hydration_math(rows)
        result[str(size)] = {
            "turns": turns,
            "verified_warm_turns": [turn["turn"] for turn in turns[1:]
                                    if turn["cache_n"] >= size - 2 and turn["matches_cold_tokens"]],
        }
    return result


def workloads():
    prose = ("Compare the advantages of crop rotation with monoculture.",
             "Explain why coastal cities often have milder winters.",
             "Describe how a library decides which books to preserve.",
             "Explain how measurement errors affect an engineering design.")
    code = ("Write Python to merge sorted timestamps from two iterators.",
            "Write Go code to filter empty strings from a slice.",
            "Write Rust code to count words without allocating copies.",
            "Write C code to reverse a bounded array of integers.")
    prefix = "Give a concise explanation, one example, and a final check. "
    return (prose, tuple(prefix + item for item in code))


def collect(arm, block, commands, nodes, budget):
    label = f"{arm}-{block}"
    with servers(commands, label, nodes, budget) as (ports, peaks):
        initial = telemetry()
        before = parse_loc(read("/proc/interrupts") or "")
        start = time.monotonic()
        if arm.startswith("hydration"):
            result = {"hydration": hydration(ports[0])}
        else:
            width = int(arm[-1])
            prompts = workloads()[block % 2][:width]
            barrier = threading.Barrier(width)
            with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
                tasks = [pool.submit(complete, ports[i % len(ports)], prompt, GEN, False, barrier)
                         for i, prompt in enumerate(prompts)]
                result = aggregate([task.result() for task in tasks])
        after = parse_loc(read("/proc/interrupts") or "")
        elapsed = time.monotonic() - start
        result.update(irq=irq_rates(before, after, elapsed), telemetry_before=initial,
                      telemetry_after=telemetry())
    result["peak_sampled_memory"] = peaks
    return result


def comparison(results):
    return {f"width{width}": [
        {"block": block,
         "replica_over_batch_tok_s": results[f"replica{width}-{block}"]["aggregate_tok_s"]
         / results[f"batch{width}-{block}"]["aggregate_tok_s"]}
        for block in (0, 1)
        if all(f"{arm}{width}-{block}" in results for arm in ("replica", "batch"))]
        for width in (2, 4)}


def identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--expert-trace", type=Path, help=(
        "Optional aligned DS41F trace JSON keyed by 2 and 4, then step/request/layer/expert ID"))
    args = parser.parse_args()
    if args.run and os.sched_getaffinity(0) != set(ALL):
        parser.error("live mode requires caller affinity exactly 48–95")
    commands = plan()
    host = json.loads(AUDIT.read_text()) if args.dry_run else audit()
    artifacts = [identity(path) for path in (SERVER, *SHARDS)]
    budget = memory_budget(host["numa"], sum(item[2] for item in artifacts[1:]))
    trace = json.loads(args.expert_trace.read_text()) if args.expert_trace else None
    scaling = {}
    for width in (2, 4):
        union = expected_union(256, 6, width)
        scaling[str(width)] = {"uniform_expected_union": union,
                               "uniform_expected_growth_from_one": union / 6,
                               "uniform_expected_routed_bytes_per_step": union / 6 * 4512153600,
                               "empirical": empirical_union(trace[str(width)], width) if trace else None}
    receipt = {"schema_version": 1, "task": TASK, "mode": "dry-run" if args.dry_run else "live",
               "audit": host, "memory": budget, "commands": commands,
               "artifact_stat_identity": artifacts, "expert_union": scaling,
               "empirical_source": "external aligned trace" if trace else "unavailable",
               "results": {}, "comparison": comparison({})}
    if args.dry_run:
        print(json.dumps(rounded(receipt), indent=2, allow_nan=False))
        return
    order = [(f"{mode}{width}", block) for width in (2, 4) for block in (0, 1)
             for mode in (("batch", "replica") if block == 0 else ("replica", "batch"))]
    order += [("hydration", 0), ("hydration_control", 0)]
    with os.fdopen(os.open(HERE / "benchmark.lock", os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600),
                   "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = RECEIPT.with_suffix(".pending")
        if pending.exists():
            pending.unlink()
        if RECEIPT.exists():
            prior = json.loads(RECEIPT.read_text())
            for key in ("schema_version", "commands", "artifact_stat_identity"):
                if prior[key] != receipt[key]:
                    raise RuntimeError(f"resume identity mismatch: {key}")
            receipt["results"] = prior["results"]
        for arm, block in order:
            label = f"{arm}-{block}"
            if label in receipt["results"]:
                continue
            try:
                receipt["results"][label] = collect(arm, block, commands[arm], host["numa"], budget)
            except Exception:
                receipt["last_failed_arm"] = label
                write_json(RECEIPT, receipt)
                raise
            receipt["comparison"] = comparison(receipt["results"])
            write_json(RECEIPT, receipt)
        write_json(RECEIPT, receipt)


if __name__ == "__main__":
    main()
