#!/usr/bin/env python3
"""Live MI210 capture runner for SPEC-QWEN4-RETRIEVAL-CLIFF-AND-HSPEC-AUDIT-1.

Fail-closed: GPU work only with --allow-gpu. --dry-run-schema is GPU-free.
"""
import argparse
import csv
import ctypes
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

AUDIT = Path("/mnt/raid0/llm/tmp/eir-s1-live-runner/scripts/benchmark")
sys.path.insert(0, str(AUDIT))
import spec_qwen4_retrieval_cliff_hspec as H

BIN = "/mnt/raid0/llm/kernels/production/gpu/llama-server"
LD = "/mnt/raid0/llm/kernels/production/gpu:/opt/rocm/lib"
M = Path("/mnt/raid0/llm/models")
Q4 = M / "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
PLE = M / "AtomicChat/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
DF2_Q4 = M / "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/df2-ft1-w4-scaleup-H-Q8_0.gguf"
MTP_Q4 = M / "ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf"  # external MTP draft file
DENSE = M / "Qwen3.8-27B-Q8_0.gguf"
DF2_DENSE = M / "Qwen3.8-27B-DFlash2-Q8_0.gguf"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ACCEPTED_STEP = re.compile(rb"add accepted tokens: sampled=(\d+), ids\.size=(\d+), n_draft=(\d+)")


def server_cmd(req, port, ctx, np_):
    dense = req["leg"] == "dense"
    cmd = [BIN, "-m", str(DENSE if dense else Q4), "--host", "127.0.0.1", "--port", str(port),
           "-np", str(np_), "-c", str(ctx * np_), "-t", "8", "-ub", "2048", "--flash-attn", "on",
           "-ctk", "q8_0", "-ctv", "q4_0" if dense else "q8_0", "--no-kv-unified", "--no-mmap", "-ngl", "all",
           "--device", "ROCm0", "--device-draft", "ROCm0", "--draft-p-min", "0.0",
           "--cache-ram", "0", "--slots", "--metrics"]
    if dense:
        cmd += ["--verbosity", "4", "-ctkd", "f16", "-ctvd", "f16"]
    else:
        cmd += ["--verbosity", "5", "-ot", "per_layer_token_embd=CPU", "--ple", str(PLE)]
    arm = req["arm"]
    if arm == "dflash2":
        cmd += ["-md", str(DF2_DENSE if dense else DF2_Q4), "--spec-type", "draft-dflash",
                "--spec-draft-n-max", "7"]
    elif arm == "mtp":
        cmd += ["-md", str(MTP_Q4), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    return cmd


def http(port, path, body=None, timeout=1800):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                               data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with OPENER.open(r, timeout=timeout) as f:
        return json.loads(f.read())


def start(cmd, port, logf, profile=False):
    visible = os.environ.get("HIP_VISIBLE_DEVICES")
    if visible is None:
        visible = "0"
    if not re.fullmatch(r"\d+|GPU-[0-9a-fA-F]+", visible):
        raise RuntimeError("select exactly one GPU with HIP_VISIBLE_DEVICES")
    env = {**os.environ, "LD_LIBRARY_PATH": LD, "HIP_VISIBLE_DEVICES": visible}
    if profile:
        # Keep individual dispatches visible and avoid fused writes with hidden extents.
        env.update(GGML_CUDA_DISABLE_GRAPHS="1", GGML_CUDA_DISABLE_FUSION="1")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    try:
        for _ in range(900):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early; see {logf.name}")
            try:
                if http(port, "/health", timeout=3).get("status") == "ok":
                    return proc
            except (OSError, ValueError):
                time.sleep(2)
        raise RuntimeError(f"server health timeout; see {logf.name}")
    except BaseException:
        stop(proc)
        raise


def stop(proc):
    proc.terminate()
    try:
        return proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError("server failed to shut down cleanly")


def vram_used(logpath):
    # Use the opened device's PCI address since HIP can remap physical ordinals.
    pci = set(re.findall(
        r"using device ROCm0 .*?\(([0-9a-fA-F]{4,8}:\w{2}:\w{2}\.\d)\)",
        logpath.read_text(errors="replace"),
    ))
    if len(pci) != 1:
        raise RuntimeError(f"could not identify server GPU in {logpath}")
    out = subprocess.run(["rocm-smi", "--showbus", "--showmeminfo", "vram", "--json"],
                         capture_output=True, text=True, check=True).stdout
    address = next(iter(pci)).lower().lstrip("0")
    cards = [card for key, card in json.loads(out).items()
             if re.fullmatch(r"card\d+", key)
             and card.get("PCI Bus", "").lower().lstrip("0") == address]
    if len(cards) != 1:
        raise RuntimeError(f"could not match PCI device {next(iter(pci))} to a rocm-smi card")
    return int(cards[0]["VRAM Total Used Memory (B)"])


def accepted_trace(tokens, log, timings, n_predict, stopped_at_limit):
    steps = [tuple(map(int, match.groups())) for match in ACCEPTED_STEP.finditer(log)]
    accepted = timings.get("draft_n_accepted", 0)
    proposed = timings.get("draft_n", 0)
    if not steps and proposed:
        raise RuntimeError("speculative completion has no verification log")
    if not 0 <= accepted <= proposed:
        raise RuntimeError("invalid speculative timings")
    if not steps:
        return [{"target_token_id": token, "accepted": None} for token in tokens]

    flags = [None]
    truncated = False
    if not tokens:
        raise RuntimeError("verification logged for an empty completion")
    for idx, (sampled, size, n_draft) in enumerate(steps):
        if not 1 <= size <= n_draft + 1 or len(flags) >= len(tokens):
            raise RuntimeError("invalid verification step or extra verification log")
        flags.extend([True] * (size - 1))
        flags.append(False if size - 1 < n_draft else None)
        if len(flags) <= len(tokens):
            if tokens[len(flags) - 1] != sampled:
                raise RuntimeError("verification token does not match completion")
        elif idx == len(steps) - 1 and stopped_at_limit and len(tokens) == n_predict:
            truncated = True
        else:
            raise RuntimeError("verification log overruns completion")
    # When exactly 1 token remains before n_predict, llama-server has max_possible_draft=0
    # and runs a final non-speculative target step (no draft proposal -> accepted=None).
    if (len(flags) == len(tokens) - 1 and stopped_at_limit and len(tokens) == n_predict
            and sum(n_draft for _, _, n_draft in steps) == proposed
            and flags.count(True) == accepted):
        flags.append(None)
    if (len(flags) < len(tokens)
            or (not truncated and (flags.count(True) != accepted
                                   or sum(n_draft for _, _, n_draft in steps) != proposed))):
        raise RuntimeError(
            f"verification log disagrees with completion length or accepted count "
            f"(flags={len(flags)} tokens={len(tokens)} acc={flags.count(True)}/{accepted} "
            f"prop={sum(n_draft for _, _, n_draft in steps)}/{proposed} trunc={truncated})")
    return [{"target_token_id": token, "accepted": flag}
            for token, flag in zip(tokens, flags)]


def kv_bytes(log):
    """Parse non-zero 'KV buffer size = X MiB' lines -> resident bytes (target first, drafter last)."""
    sizes = [int(round(float(m) * 1048576)) for m in re.findall(r"KV buffer size\s*=\s*([\d.]+) MiB", log)]
    return [s for s in sizes if s > 0]


def recover_retrieval_log(logpath, manifest):
    """Losslessly recover full per-token + accepted trace from a completed --verbosity 5 retrieval log."""
    tok_re = re.compile(rb"slot process_toke: id\s+0 \| task\s+(\d+) \| n_decoded = (\d+), n_remaining = (\d+), next token:\s+(\d+) ")
    acc_re = re.compile(rb"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)")
    lim_re = re.compile(rb"stopped by limit, n_decoded = (\d+), n_predict = (\d+)")
    data = logpath.read_bytes()
    chunks = re.split(rb"slot launch_slot_: id\s+0 \| task\s+\d+ \| processing task", data)[1:]
    expected = [(e["id"], len(e["answer_tokens"])) for e in manifest["prompts"]]
    if len(chunks) != len(expected):
        raise RuntimeError(f"{logpath.name}: got {len(chunks)} chunks vs {len(expected)} expected")
    rows = []
    for chunk, (pid, n_pred) in zip(chunks, expected):
        toks = [int(m.group(4)) for m in tok_re.finditer(chunk)]
        if len(toks) != n_pred:
            raise RuntimeError(f"{logpath.name} {pid}: recovered {len(toks)} tokens != {n_pred}")
        m_acc = acc_re.search(chunk)
        timings = ({"draft_n_accepted": int(m_acc.group(1)), "draft_n": int(m_acc.group(2))}
                   if m_acc else {"draft_n_accepted": 0, "draft_n": 0})
        trace = accepted_trace(toks, chunk, timings, n_pred, bool(lim_re.search(chunk)))
        rows.append({"prompt_id": pid, "trace": trace})
    sizes = kv_bytes(data.decode("utf-8", errors="replace"))
    drafter_bytes = sizes[-1] if len(sizes) >= 2 else 0
    return {
        "prompts": rows,
        "drafter_vram": [{"context_tokens": c, "drafter_vram_bytes": drafter_bytes} for c in H.CONTEXTS],
    }


def run_retrieval(req, port, inputs, logpath):
    rows, vram = [], {}
    base = vram_used(logpath)
    for pid, (ids, n) in inputs.items():
        with logpath.open("rb") as log:
            log.seek(0, os.SEEK_END)
            out = http(port, "/completion", {"prompt": list(ids), "n_predict": n, "temperature": 0,
                                             "seed": 42, "cache_prompt": False, "stream": False,
                                             "return_tokens": True, "add_special": False,
                                             "ignore_eos": True})
            # SLT logs are flushed by a worker. The end-of-request timing
            # line follows all verifier records in that worker's FIFO.
            end = time.monotonic() + 5
            new_log = bytearray(log.read())
            while not re.search(rb"slot +print_timing:.*total time =[^\n]*\n", new_log):
                if time.monotonic() >= end:
                    raise RuntimeError(f"missing completion timing log for {pid}")
                time.sleep(0.01)
                new_log.extend(log.read())
            trace = accepted_trace(out["tokens"], new_log, out["timings"], n,
                                   out.get("stop_type") == "limit")
        rows.append({"prompt_id": pid, "trace": trace})
        ctx = len(ids)
        vram[ctx] = max(vram.get(ctx, 0), vram_used(logpath) - base)
    return {"prompts": rows, "drafter_vram": [{"context_tokens": c, "drafter_vram_bytes": b}
                                              for c, b in sorted(vram.items())]}


def profiler_clock():
    sdk = ctypes.CDLL("/opt/rocm/lib/librocprofiler-sdk.so")
    timestamp = sdk.rocprofiler_get_timestamp
    timestamp.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    timestamp.restype = ctypes.c_int

    def now():
        value = ctypes.c_uint64()
        if timestamp(ctypes.byref(value)) != 0:
            raise RuntimeError("could not read rocprofiler clock")
        return value.value

    return now


def kv_dispatch(row):
    name = row["Kernel_Name"]
    # afb3717a1's attention cache updates use SET_ROWS. Generic CPY kernels also
    # serve unrelated tensors and carry no destination identity in this CSV.
    if "k_set_rows_quant_q8_0_w32" in name:
        kind = "target_k"
    elif "k_set_rows_quant" in name and "block_q4_0" in name:
        kind = "target_v"
    elif re.search(r"k_set_rows<\s*float,\s*[^,]+,\s*__half\s*>|_ZL10k_set_rowsIf[ilx]6__half", name):
        kind = "drafter"
    elif "set_rows" in name.lower():
        if re.search(r"k_set_rows<\s*float,\s*[^,]+,\s*float\s*>|_ZL10k_set_rowsIf[ilx]f", name):
            return None  # f32 scratch/state, neither configured attention cache
        raise RuntimeError(f"unattributed SET_ROWS dispatch: {name}")
    else:
        return None

    grid = tuple(int(row[f"Grid_Size_{axis}"]) for axis in "XYZ")
    group = tuple(int(row[f"Workgroup_Size_{axis}"]) for axis in "XYZ")
    if group != (256, 1, 1) or grid[1:] != (1, 1) or grid[0] <= 0 or grid[0] % group[0]:
        raise RuntimeError(f"unexpected KV launch geometry: {name}, {grid}, {group}")
    return kind, grid[0]


def dense_steps(trace_path, start_ns, end_ns, np_, speculative, replay_tokens_per_slot=1):
    dispatches = []
    with trace_path.open(newline="") as trace:
        for row in csv.DictReader(trace):
            start = int(row["Start_Timestamp"])
            end = int(row["End_Timestamp"])
            if end <= start_ns or start >= end_ns:
                continue
            dispatch = kv_dispatch(row)
            if dispatch is not None:
                if not start_ns <= start < end <= end_ns:
                    raise RuntimeError("KV dispatch crosses a profiler window boundary")
                dispatches.append((start, end, row["Agent_Id"], *dispatch))
    dispatches.sort()
    if not dispatches or len({d[2] for d in dispatches}) != 1:
        raise RuntimeError("expected KV writes on one profiled GPU")
    if any(left[1] > right[0] for left, right in zip(dispatches, dispatches[1:])):
        raise RuntimeError("overlapping KV dispatches prevent decode-step attribution")

    # Each graph writes K and V in layer order. The target's CDNA2 Q8_0
    # kernel writes one 34-byte block per 32 lanes, with exactly 1024
    # elements per token. Its paired Q4_0 write has padded launch threads.
    # Recover its live lanes from the K dispatch and verify its rounded grid.
    writes = [(kind, grid) for _, _, _, kind, grid in dispatches]
    cursor = 0

    def target_graph():
        nonlocal cursor
        kind, grid = writes[cursor]
        rows, remainder = divmod(grid, 1024)
        if kind != "target_k" or remainder:
            raise RuntimeError("cannot determine target KV rows from Q8_0 dispatch")
        graph = [("target_k", grid), ("target_v", ((rows + 7) // 8) * 256)]
        if writes[cursor:cursor + 32] != graph * 16:
            raise RuntimeError("incomplete or inconsistent target K/V dispatch sequence")
        cursor += 32
        return rows, 16 * (grid // 32 * 34 + rows * 32 * 18)

    def draft_graph():
        nonlocal cursor
        kind, grid = writes[cursor]
        rows, remainder = divmod(grid, 1024)
        # 5 sliding-window layers, two F16 writes per layer, no grid padding.
        if kind != "drafter" or remainder or writes[cursor:cursor + 10] != [(kind, grid)] * 10:
            raise RuntimeError("incomplete or inconsistent DFlash2 K/V dispatch sequence")
        cursor += 10
        return rows, grid * 2 * 10

    def feature_injection(target_rows):
        total = 0
        while speculative and target_rows > 0:
            if cursor == len(writes):
                raise RuntimeError("missing DFlash2 feature injection")
            rows, written = draft_graph()
            target_rows -= rows
            total += written
        if speculative and target_rows != 0:
            raise RuntimeError("DFlash2 feature injection row count disagrees with target")
        return total

    if not speculative and any(kind == "drafter" for kind, _ in writes):
        raise RuntimeError("target-only trace contains drafter writes")
    replay_rows, _ = target_graph()
    if replay_rows != np_ * replay_tokens_per_slot:
        raise RuntimeError(
            f"cached-prompt replay rows {replay_rows} != {np_} * {replay_tokens_per_slot}")
    feature_injection(replay_rows)
    steps = []
    while cursor < len(writes):
        draft_bytes = 0
        while cursor < len(writes) and writes[cursor][0] == "drafter":
            _, written = draft_graph()
            draft_bytes += written
        if cursor == len(writes):
            raise RuntimeError("drafter writes lack a following target decode")
        rows, target_bytes = target_graph()
        draft_bytes += feature_injection(rows)
        if not speculative and rows != np_:
            raise RuntimeError("target-only decode did not maintain requested concurrency")
        steps.append({"target_write_bytes": target_bytes, "drafter_write_bytes": draft_bytes})
    if not steps or (not speculative and len(steps) != 63):
        raise RuntimeError("incomplete decode trace")
    return steps


def run_dense(req, port, prompt, np_, logpath, prof_dir):
    if len(prompt) != H.DENSE_CONTEXT:
        raise RuntimeError("dense prompt length does not match the benchmark context")
    speculative = req["arm"] == "dflash2"
    tag = f"np{np_}"
    now = profiler_clock()
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv",
           "-d", str(prof_dir), "-o", tag, "--"]
    cmd += server_cmd(req, port, H.DENSE_CONTEXT + 512, np_)
    with logpath.open("w") as log:
        proc = start(cmd, port, log, profile=True)
    try:
        body = {"prompt": list(prompt), "temperature": 0, "seed": 42, "cache_prompt": True,
                "ignore_eos": True, "stream": False, "add_special": False}
        for slot in range(np_):
            warm = http(port, "/completion", {**body, "id_slot": slot, "n_predict": 1})
            if (warm["id_slot"] != slot or warm["tokens_predicted"] != 1
                    or warm["tokens_cached"] != H.DENSE_CONTEXT):
                raise RuntimeError(f"dense warmup did not cache the full prompt in slot {slot}")
        start_ns = now()
        result = http(port, "/completion",
                      {**body, "prompt": [body["prompt"]] * np_, "n_predict": 64})
        end_ns = now()
        results = result if isinstance(result, list) else [result]
        replay_n = results[0]["timings"]["prompt_n"]
        if (len(results) != np_ or {r["id_slot"] for r in results} != set(range(np_))
                or not 1 <= replay_n <= 4
                or any(r["timings"]["cache_n"] + r["timings"]["prompt_n"] != H.DENSE_CONTEXT
                       or r["timings"]["prompt_n"] != replay_n or r["tokens_predicted"] != 64
                       for r in results)):
            raise RuntimeError("dense decode did not reuse the full warmed prefix in every slot")
        if speculative and any(r["timings"].get("draft_n", 0) <= 0 for r in results):
            raise RuntimeError("DFlash2 did not draft in every warmed slot")
    finally:
        status = stop(proc)
    if status != 0:
        raise RuntimeError(f"profiled server shutdown failed ({status}); see {logpath}")

    traces = list(prof_dir.rglob("*kernel_trace*.csv"))
    if len(traces) != 1:
        raise RuntimeError(f"expected exactly one kernel trace in {prof_dir}")
    steps = dense_steps(traces[0], start_ns, end_ns, np_, speculative,
                        replay_tokens_per_slot=replay_n)
    sizes = kv_bytes(logpath.read_text(errors="replace"))
    if len(sizes) != (2 if speculative else 1) or any(size <= 0 for size in sizes):
        raise RuntimeError(f"unexpected KV buffer allocations in {logpath}")
    return {"np": np_, "cached_tokens_per_sequence": H.DENSE_CONTEXT,
            "target_kv_storage_bytes": sizes[0], "drafter_kv_storage_bytes": sum(sizes[1:]),
            "steps": steps, "kv_write_source": "rocprofv3_kernel_trace"}


def execute(args):
    manifest, prompts = H.build_prompt_suite()
    plan = H.build_sweep_plan(args.port, manifest)
    caps = []
    for req in plan:
        base = {k: req[k] for k in ("id", "capture_schema", "arm", "port", "manifest_sha256")}
        logpath = Path(args.outdir) / f"{req['id']}.log"
        if req["leg"] == "retrieval":
            if args.reuse_retrieval_logs and logpath.is_file():
                caps.append({**base, **recover_retrieval_log(logpath, manifest)})
                print(f"[RECOVERED] {req['id']} from {logpath.name}", flush=True)
                continue
            with open(logpath, "w") as lf:
                proc = start(server_cmd(req, args.port, 65536 + 4096, 1), args.port, lf)
            try:
                inputs = {e["id"]: (prompts[e["id"]], len(e["answer_tokens"]))
                          for e in manifest["prompts"]}
                caps.append({**base, **run_retrieval(req, args.port, inputs, logpath)})
            finally:
                stop(proc)
        else:
            pr = prompts[next(i for i in prompts if i.startswith("codebase-8192"))]
            profiles = []
            for np_ in H.CONCURRENCIES:
                prefix = f"{req['id']}-np{np_}"
                prof_dir = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=args.outdir))
                profiles.append(run_dense(req, args.port, pr, np_, prof_dir / "server.log", prof_dir))
                print(f"[DENSE] {req['id']} np={np_} OK", flush=True)
            caps.append({**base, "profiles": profiles})
            (Path(args.outdir) / "captures_partial.json").write_text(json.dumps(caps))
    return manifest, caps


def synthetic(port, manifest, prompts):
    rnd = random.Random(7)
    caps = []
    for req in H.build_sweep_plan(port, manifest):
        base = {k: req[k] for k in ("id", "capture_schema", "arm", "port", "manifest_sha256")}
        if req["leg"] == "retrieval":
            rows = []
            for e in manifest["prompts"]:
                trace = [{"target_token_id": t, "accepted": (None if i % 4 == 3 else rnd.random() < 0.7)}
                         for i, t in enumerate(e["answer_tokens"])]
                rows.append({"prompt_id": e["id"], "trace": trace})
            vr = [{"context_tokens": c, "drafter_vram_bytes": 10**9 + c * 1000} for c in H.CONTEXTS]
            caps.append({**base, "prompts": rows, "drafter_vram": vr})
        else:
            spec = req["arm"] == "dflash2"
            prof = [{"np": n, "cached_tokens_per_sequence": H.DENSE_CONTEXT,
                     "drafter_kv_storage_bytes": 10**7 * n if spec else 0,
                     "target_kv_storage_bytes": 10**8 * n,
                     "steps": [{"drafter_write_bytes": 1000 if spec else 0, "target_write_bytes": 9000}]}
                    for n in H.CONCURRENCIES]
            caps.append({**base, "profiles": prof})
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18395)
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--reuse-retrieval-logs", action="store_true")
    ap.add_argument("--dry-run-schema", action="store_true")
    ap.add_argument("--outdir", default="/mnt/raid0/llm/tmp/spec_qwen4_cliff_live")
    args = ap.parse_args()
    H.validate_port(args.port)
    manifest, prompts = H.build_prompt_suite()
    if args.dry_run_schema:
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(synthetic(args.port, manifest, prompts), f)
            f.flush()
            r = subprocess.run([sys.executable, str(AUDIT / "spec_qwen4_retrieval_cliff_hspec.py"),
                                "audit", "--port", str(args.port), "--manifest-sha256",
                                manifest["manifest_sha256"], "--capture", f.name],
                               capture_output=True, text=True, check=False)
        print("audit exit", r.returncode, r.stderr[-300:])
        sys.exit(r.returncode)
    if not args.allow_gpu:
        sys.exit("refusing: GPU run requires --allow-gpu")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    manifest, caps = execute(args)
    out = Path(args.outdir) / "captures.json"
    out.write_text(json.dumps(caps))
    print(out, manifest["manifest_sha256"])


if __name__ == "__main__":
    main()
