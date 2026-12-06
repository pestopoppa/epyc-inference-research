#!/usr/bin/env python3
"""np x context-depth serving matrix, measured INCREMENTALLY per stream (operator spec 2026-11-26, C22 production receipts).

Grid: depths (tokens of context per stream) x np (concurrent slots), per (model, device), for every kernel arm
(INCUMBENT = production v10, C21, C22; INCUMBENT2 = A/A at np1 only).  One server launch per (arm, np).

Incremental depth (never prefill a depth from scratch): each stream s owns slot s (id_slot) and its OWN document (distinct
per stream, so np streams never share a prefix cache).  For depth d_k the stream sends the first d_k tokens of its
document with cache_prompt=true; the server re-uses the cached prefix d_{k-1} and prefills only the delta.  Per step and
stream we record the server's own timings: incremental prefill = prompt_n / prompt_ms (prompt_n IS the delta, the cached
part is not re-processed), decode at that depth = predicted_n / predicted_ms for a short fixed n_predict, draft
acceptance = draft_n_accepted / draft_n.  Decode tokens are DISCARDED: the next step re-sends the document prefix only,
so the cache diverges from the generated tail and the delta prefill starts at the old depth (policy recorded per row).
For np > 1 the streams of one step run concurrently; aggregate decode = sum predicted_n / the step's wall time span of
the decode phase (max over streams of predicted_ms), recorded beside the per-request values.

Capacity: -c = (deepest fitting depth + n_predict + margin) x np per launch; KV bytes = c x kv_bytes_per_token.  A cell
whose KV (+ non-KV weights) exceeds the device budget is pre-marked SKIPPED_CAPACITY with the computed KV GiB and never
launched.  Long context: every per-stream position stays <= max depth + n_predict, which must be <= the model's native
n_ctx_train; llama.cpp keys RoPE on token positions, and n_ctx_seq (= c if unified, c / np if split) only gates a
warning.  The KV mode per (model, np) is taken from the config's evidence table (most performant recorded setup), is
IDENTICAL across arms, and is recorded per cell with n_ctx_seq, n_ctx_train and the rope/YaRN flags (none needed when
positions stay native; a cell that would need them is flagged REQUIRES_CTX_EXTENSION and refused, not silently run).

Futility: a step whose wall time exceeds step_cap_s stops that launch's deeper depths (recorded as STOPPED_STEP_CAP).

Process rules (CLAUDE.md): the server PID comes from Popen and is killed only by that PID (SIGTERM -> SIGKILL -> verify);
no name-pattern kill.  Run under a rowflow grant; the driver never claims CPUs or the GPU itself.

Output: <out>/capture.jsonl, one self-hashed row per (arm, np, depth) cell (schema epyc.np_ctx_depth_matrix.v1) plus
<out>/plan.json.  `export-catalog` writes the epyc-web data/catalog.json matrix record shape from a capture.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SCHEMA = "epyc.np_ctx_depth_matrix.v1"
PLAN_SCHEMA = "epyc.np_ctx_depth_matrix_plan.v1"
DEPTH_NAMES = {"1k": 1024, "8k": 8192, "32k": 32768, "64k": 65536, "100k": 102400}
GIB = 1024 ** 3
RESEARCH_ROOT = Path(__file__).resolve().parents[2]
COMPARISON_ARMS = frozenset(("INCUMBENT", "C21", "C22"))
AA_ARM = "INCUMBENT2"


# ------------------------------------------------------------------------------------------------ hashing / rows
def canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def seal(row: dict) -> dict:
    r = {k: v for k, v in row.items() if k != "row_sha256"}
    r["schema"] = SCHEMA
    r["row_sha256"] = hashlib.sha256(canon(r).encode()).hexdigest()
    return r


def verify_row(row: dict) -> bool:
    r = {k: v for k, v in row.items() if k != "row_sha256"}
    return hashlib.sha256(canon(r).encode()).hexdigest() == row.get("row_sha256")


# ------------------------------------------------------------------------------------------------ documents
def build_documents(sources: list[str], n_streams: int, min_chars: int) -> list[str]:
    """Deterministic per-stream documents: stream s concatenates the sorted source files starting at a rotation that
    differs per stream (s * len/n), wrapping, until min_chars.  Distinct prefixes => no shared prefix cache."""
    files = sorted(set(sources))
    if not files:
        raise SystemExit("no document sources")
    texts = [Path(f).read_text(errors="replace") for f in files]
    docs = []
    for s in range(n_streams):
        start = (s * len(files)) // max(1, n_streams)
        parts, n, i = [], 0, 0
        while n < min_chars:
            j = (start + i) % len(files)
            chunk = f"\n\n===== {files[j]} =====\n\n" + texts[j]
            parts.append(chunk)
            n += len(chunk)
            i += 1
            if i > 100000:
                raise SystemExit("sources too small to reach min_chars")
        docs.append("".join(parts))
    if len({d[:4096] for d in docs}) != len(docs):
        raise SystemExit("per-stream documents share a prefix; add sources")
    return docs


def doc_manifest(docs: list[str]) -> list[dict]:
    return [{"stream": s, "chars": len(d), "sha256": hashlib.sha256(d.encode()).hexdigest()} for s, d in enumerate(docs)]


def prepare_corpus(config):
    spec = config["documents"]
    paths = [str(p) for pattern in spec["sources"] for p in sorted(Path("/").glob(pattern.lstrip("/")))]
    docs = build_documents(paths, max(config["grid"]["nps"]), int(spec["min_chars"]))
    return {"schema": "epyc.np_ctx_corpus.v1", "manifest": doc_manifest(docs), "documents": docs}


def verify_corpus(receipt, count, min_chars):
    docs = receipt.get("documents", [])
    if (receipt.get("schema") != "epyc.np_ctx_corpus.v1" or not isinstance(docs, list)
            or len(docs) != count or any(not isinstance(doc, str) or len(doc) < min_chars for doc in docs)
            or len({doc[:4096] for doc in docs}) != count or doc_manifest(docs) != receipt.get("manifest")):
        raise ValueError("matrix corpus has incomplete, non-distinct, or changed documents")
    return docs


# ------------------------------------------------------------------------------------------------ plan
def kv_mode_for(server: dict, np_: int) -> dict:
    table = server.get("kv_mode_by_np") or {}
    ent = table.get(str(np_)) or table.get("default") or {"mode": "split", "evidence": "llama-server default with -np"}
    if ent["mode"] not in ("split", "unified"):
        raise SystemExit(f"{server['id']}: kv mode {ent['mode']!r}")
    return ent


def plan_server(server: dict, depths: list[str], nps: list[int], n_predict: int, margin: int) -> dict:
    """Pure function: every launch and cell for one (model, device), capacity- and context-checked."""
    kvb = float(server["kv_bytes_per_token"])
    budget = float(server["capacity_gib"]) - float(server.get("non_kv_gib", 0.0))
    native = int(server["n_ctx_train"])
    launches, cells = [], []
    for np_ in nps:
        kv = kv_mode_for(server, np_)
        fit = []
        for dn in depths:
            d = DEPTH_NAMES[dn]
            per_slot = d + n_predict + margin
            c = per_slot * np_
            kv_gib = c * kvb / GIB
            pos_max = d + n_predict
            if pos_max > native:
                status = "REQUIRES_CTX_EXTENSION"
            elif kv_gib > budget:
                status = "SKIPPED_CAPACITY"
            else:
                status = "PLANNED"
                fit.append(d)
            cells.append({"server": server["id"], "np": np_, "depth": dn, "depth_tokens": d, "status": status,
                          "kv_gib_at_depth": round(kv_gib, 2), "kv_budget_gib": round(budget, 2)})
        if not fit:
            continue
        per_slot = max(fit) + n_predict + margin
        per_slot = int(math.ceil(per_slot / 256.0) * 256)          # llama.cpp pads n_ctx_seq to 256
        c = per_slot * np_
        n_ctx_seq = c if kv["mode"] == "unified" else per_slot
        launches.append({"server": server["id"], "np": np_, "c": c, "kv_mode": kv["mode"], "kv_evidence": kv.get("evidence"),
                         "n_ctx_seq": n_ctx_seq, "n_ctx_train": native,
                         "n_ctx_seq_over_train": n_ctx_seq > native,
                         "max_position": max(fit) + n_predict,
                         "rope": "native (no YaRN/rope flags): every per-stream position <= n_ctx_train",
                         "kv_gib": round(c * kvb / GIB, 2), "depths": [dn for dn in depths if DEPTH_NAMES[dn] in fit]})
    return {"server": server["id"], "launches": launches, "cells": cells}


def estimate_hours(server: dict, splan: dict, arms: list[str], n_predict: int) -> float:
    """Prior-based wall estimate: per launch load + per step (delta prefill at the slowest-stream rate x np concurrent
    sharing the device, + decode).  Priors come from the config (prefill_tok_s_prior, decode_tok_s_prior)."""
    pp, dec, load = float(server["prefill_tok_s_prior"]), float(server["decode_tok_s_prior"]), float(server.get("load_s_prior", 90))
    tot = 0.0
    for L in splan["launches"]:
        n_arms = sum(grid_arm(a, L["np"]) for a in arms)
        prev, t = 0, load
        for dn in L["depths"]:
            d = DEPTH_NAMES[dn]
            t += (d - prev) * L["np"] / pp + n_predict / max(1.0, dec / L["np"])
            prev = d
        tot += t * n_arms
    return tot / 3600.0


# ------------------------------------------------------------------------------------------------ server I/O
def http(port: int, path: str, body=None, timeout=3600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def launch_argv(server: dict, launch: dict, store_bin: str, port: int) -> list[str]:
    base = list(json.load(open(server["argv_file"])))
    a = [x.replace("@@BIN@@", store_bin + "/llama-server") for x in base]
    if not a[0].endswith("llama-server"):
        a[0] = store_bin + "/llama-server"
    else:
        a[0] = store_bin + "/llama-server"

    def setflag(flag, val):
        if flag in a:
            a[a.index(flag) + 1] = str(val)
        else:
            a.extend([flag, str(val)])
    for alias in ("--ctx-size",):
        if alias in a:
            a[a.index(alias)] = "-c"
    for alias in ("--parallel",):
        if alias in a:
            a[a.index(alias)] = "-np"
    setflag("-np", launch["np"])
    setflag("-c", launch["c"])
    setflag("--port", port)
    for f in ("--kv-unified", "--no-kv-unified"):
        while f in a:
            a.remove(f)
    a.append("--kv-unified" if launch["kv_mode"] == "unified" else "--no-kv-unified")
    if "--slot-save-path" in a:
        i = a.index("--slot-save-path")
        del a[i:i + 2]
    return a


class Server:
    def __init__(self, argv, env, log_path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT, env=env)

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait(30)
        self.log.close()
        return self.p.poll() is not None


def wait_healthy(port, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if http(port, "/health", timeout=5).get("status") == "ok":
                return True
        except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError):
            pass
        time.sleep(2)
    return False


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_cpus(value):
    cpus = set()
    for part in value.split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def grant_contract(device, port, environ=None, affinity=None, *, serving_cpus=None):
    env = os.environ if environ is None else environ
    if not env.get("FILLER_ID") or int(env.get("FILLER_DEADLINE", "0")) <= time.time():
        raise ValueError("an active rowflow grant with a finite deadline is required")
    if str(port) not in env.get("FILLER_PORTS", "").split(","):
        raise ValueError("the port is outside the grant")
    booked = parse_cpus(env.get("FILLER_CPUS") or env.get("WS58_CPUS", ""))
    cpus = parse_cpus(serving_cpus) if serving_cpus else booked
    allowed = os.sched_getaffinity(0) if affinity is None else affinity
    if not cpus <= booked or cpus != set(allowed):
        raise ValueError(f"driver affinity {sorted(allowed)} != serving CPUs {sorted(cpus)} within grant {sorted(booked)}")
    # CPU certifies its device mask below; GPU must also have the engine's GPU token.
    has_gpu = env.get("FILLER_GPU_FENCE") != "1" and env.get("FILLER_NEEDGPU") == "1"
    if device == "gpu" and not has_gpu:
        raise ValueError("the GPU matrix requires the rowflow GPU token")
    return {"id": env["FILLER_ID"], "cpus": sorted(cpus), "booked_cpus": sorted(booked), "threads": int(env["FILLER_THREADS"]),
            "start_deadline": int(env["FILLER_DEADLINE"]), "hard_end": int(env.get("FILLER_END", env["FILLER_DEADLINE"])),
            "stop_file": env["FILLER_STOPFILE"], "device": device, "port": port,
            "direct": env.get("FILLER_DIRECT") == "1"}


def validate_placement(server, grant, smoke):
    placement = server.get("placement") or {}
    mask = placement.get("cpus")
    if not smoke and (not mask or set(grant["cpus"]) != parse_cpus(mask)):
        raise ValueError(f"matrix grant affinity does not match the declared serving placement: {placement}")


def stored_artifacts(arm):
    store = Path(arm["store"]).resolve(strict=True)
    sums = store / "SHA256SUMS"
    if sha256(sums) != arm.get("manifest_sha256"):
        raise ValueError(f"store manifest digest mismatch: {sums}")
    pins = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        path = (store / name).resolve(strict=True)
        if not path.is_relative_to(store):
            raise ValueError(f"store manifest points outside its store: {name}")
        if path in pins and pins[path] != digest:
            raise ValueError(f"conflicting store checksums for {path}")
        pins[path] = digest
    executable = (store / "bin/llama-server").resolve(strict=True)
    if sha256(executable) != pins.get(executable):
        raise ValueError(f"store executable is not digest-verified: {executable}")
    return executable, pins


def file_stat(path, st):
    return {"path": str(path), "device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def file_identity(path, *, bind_content=False):
    resolved = Path(path).resolve(strict=True)
    st = resolved.stat()
    if not resolved.is_file() or st.st_size == 0:
        raise ValueError(f"required launch input is not a nonempty file: {resolved}")
    identity = file_stat(resolved, st)
    if bind_content:
        with resolved.open("rb") as stream:
            if file_stat(resolved, os.fstat(stream.fileno())) != identity:
                raise ValueError(f"input replaced before hashing: {resolved}")
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if file_stat(resolved, os.fstat(stream.fileno())) != identity or file_stat(resolved, resolved.stat()) != identity:
                raise ValueError(f"input changed while hashing: {resolved}")
        identity["sha256"] = checksum
    return identity


def model_input_paths(argv, env):
    inputs = []
    for flag in ("-m", "-md", "--chat-template-file", "--mmproj"):
        if flag not in argv:
            continue
        path = Path(argv[argv.index(flag) + 1])
        name, marker, total = path.name.rpartition("-00001-of-")
        if marker:
            count = int(total.removesuffix(".gguf"))
            inputs.extend(path.with_name(f"{name}-{index:05d}-of-{count:05d}.gguf") for index in range(1, count + 1))
        else:
            inputs.append(path)
    if env.get("LLAMA_MTP_DRAFT_VOCAB"):
        inputs.append(Path(env["LLAMA_MTP_DRAFT_VOCAB"]))
    return [str(path.resolve(strict=True)) for path in inputs]


def declared_input_paths(server):
    argv = json.loads(Path(server["argv_file"]).read_text())
    return {name: model_input_paths(argv, runtime_env(server, arm)) for name, arm in server["arms"].items()}


def prepare_model_pins(config, server):
    arm_paths = declared_input_paths(server)
    paths = sorted({path for paths in arm_paths.values() for path in paths})
    return {"schema": "epyc.np_ctx_input_pins.v1", "server": server["id"],
            "config_sha256": sha256(config), "argv_sha256": sha256(server["argv_file"]),
            "arm_paths": arm_paths, "files": {path: file_identity(path, bind_content=True) for path in paths}}


def verify_model_pins(receipt, config, server, *, bind_content=True):
    arm_paths = declared_input_paths(server)
    if (receipt.get("schema") != "epyc.np_ctx_input_pins.v1" or receipt.get("server") != server["id"]
            or receipt.get("config_sha256") != sha256(config) or receipt.get("argv_sha256") != sha256(server["argv_file"])
            or receipt.get("arm_paths") != arm_paths):
        raise ValueError("input content pin receipt belongs to a different model or recipe")
    for path in {path for paths in arm_paths.values() for path in paths}:
        check_cached_input(path, receipt["files"][path], bind_content=bind_content)
    return {arm: [receipt["files"][path] for path in paths] for arm, paths in arm_paths.items()}


def check_cached_input(path, identity, *, bind_content=False):
    checksum = identity.get("sha256", "")
    expected = identity if bind_content else {k: v for k, v in identity.items() if k != "sha256"}
    if (len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum)
            or expected != file_identity(path, bind_content=bind_content)):
        raise ValueError(f"cached model-input custody changed; reverify all content against the pinned SHA: {path}")


def pinned_json(path, expected):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"receipt digest did not match the launch pin: {path}")
    return json.loads(blob)


def host_identity(path, expected, boot_id_path=Path("/proc/sys/kernel/random/boot_id")):
    receipt = pinned_json(path, expected)
    boot = boot_id_path.read_text().strip()
    if receipt.get("boot_id") != boot or not boot:
        raise ValueError("host health receipt belongs to a different boot")
    return {"boot_id": boot, "health_receipt_sha256": expected}


def live_image(pid, executable, pins, grant, proc_root=Path("/proc")):
    proc = proc_root / str(pid)
    if (proc / "exe").resolve(strict=True) != executable:
        raise ValueError(f"server PID {pid} is running a different executable")
    affinity = os.sched_getaffinity(pid)
    allowed = set(grant["cpus"])
    threads = {}
    for task in (proc / "task").iterdir():
        try:
            threads[task.name] = sorted(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            continue
    if not affinity or not affinity <= allowed or not threads or any(not set(cpus) <= allowed for cpus in threads.values()):
        raise ValueError(f"server PID {pid} has threads outside the grant")
    libraries = {}
    for line in (proc / "maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        path = Path(fields[5])
        if not path.name.startswith(("libggml", "libllama")):
            continue
        resolved = path.resolve(strict=True)
        st = resolved.stat()
        dev = tuple(int(x, 16) for x in fields[3].split(":"))
        if (st.st_ino != int(fields[4]) or (os.major(st.st_dev), os.minor(st.st_dev)) != dev
                or resolved not in pins):
            raise ValueError(f"mapped library has no matching store file: {path}")
        libraries[resolved] = pins[resolved]
    for path, expected in libraries.items():
        if sha256(path) != expected:
            raise ValueError(f"mapped-library digest mismatch: {path}")
    names = {path.name.split(".so", 1)[0] for path in libraries}
    if not {"libllama", "libggml", "libggml-base", "libggml-cpu"} <= names:
        raise ValueError(f"incomplete live runtime mappings: {sorted(names)}")
    if ("libggml-hip" in names) != (grant["device"] == "gpu"):
        raise ValueError(f"HIP library presence conflicts with {grant['device']} grant")
    return {"pid": pid, "cpus": sorted(affinity), "executable": str(executable),
            "thread_affinity": threads, "executable_sha256": pins[executable],
            "libraries": {str(k): v for k, v in libraries.items()}}


def gpu_sample(pid):
    # Import the existing per-PID KFD/VRAM probe only on the GPU path.
    path = str(RESEARCH_ROOT / "scripts/kernel_rnd")
    if path not in sys.path:
        sys.path.insert(0, path)
    from autokernel.loop import residency
    own_vram = residency.kfd_pid_vram(pid)
    n_kfd = residency.kfd_processes()
    if not own_vram or own_vram < residency.RESIDENT_FLOOR_BYTES or n_kfd < 1:
        raise ValueError(f"PID {pid} lacks live GPU residency: VRAM={own_vram}, KFD count={n_kfd}")
    return {"pid": pid, "utc": time.time(), "own_vram_bytes": own_vram, "kfd_count": n_kfd}


def cell_key(row):
    return (row.get("kind", "grid"), row["arm"], row["np"], row.get("depth"), row.get("block"))


def capture_rows(path, run_sha):
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(not verify_row(row) or row.get("run_sha256") != run_sha for row in rows):
        raise ValueError("capture has a tampered row or different study inputs")
    if len({cell_key(row) for row in rows}) != len(rows):
        raise ValueError("capture contains duplicate cells")
    return rows


def append_cell(path, rows, row):
    if any(cell_key(prior) == cell_key(row) for prior in rows):
        raise ValueError(f"duplicate measurement cell {cell_key(row)}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for entry in (*rows, row):
            stream.write(canon(entry) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    rows.append(row)


class WindowClosed(Exception):
    """The rowflow deadline or stop marker ended the current attempt."""


def ensure_window(grant):
    if time.time() >= grant["start_deadline"] or Path(grant["stop_file"]).exists():
        raise WindowClosed()


MAX_DECODE_TOK_S = 50000.0  # sanity ceiling; llama-server clamps n_decoded==1 to 1us => 1e6 tok/s placeholder
MIN_PREDICTED_MS = 0.01


def decode_timing_error(t, n_predict, max_tok_s=MAX_DECODE_TOK_S):
    """Reason string if predicted_n/predicted_ms cannot be a real multi-token decode, else None."""
    n, ms = t.get("predicted_n"), t.get("predicted_ms")
    if type(n) is not int or n <= 1 or n < n_predict:
        return f"invalid decode: predicted_n={n!r} (<=1 or < n_predict={n_predict})"
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= MIN_PREDICTED_MS:
        return f"invalid decode: predicted_ms={ms!r} <= {MIN_PREDICTED_MS} (1us clamp placeholder)"
    if n / ms * 1000.0 > max_tok_s:
        return f"invalid decode: {n / ms * 1000.0:.1f} tok/s exceeds sanity ceiling {max_tok_s}"
    return None


def run_steps(req_fn, tokens_by_stream, launch, n_predict, step_cap_s, stamp, *,
              min_decode_s=0, max_decode_tok_s=MAX_DECODE_TOK_S, record=None, sample=None, start_after=None, before_step=None):
    """Incremental sweep for one launch.  req_fn(stream, prompt_tokens, n_predict) -> server response dict.
    Pure w.r.t. the server (injected), so it is unit-tested with a fake."""
    rows, stopped = [], None
    previous_depth = DEPTH_NAMES[start_after] if start_after else 0
    for dn in launch["depths"]:
        if before_step:
            before_step()
        d = DEPTH_NAMES[dn]
        res, errs, request_wall_ms = ([None] * launch["np"] for _ in range(3))

        def one(s):
            start = time.monotonic()
            try:
                res[s] = req_fn(s, tokens_by_stream[s][:d], n_predict)
            except Exception as e:  # noqa: BLE001 - recorded, never swallowed silently
                errs[s] = repr(e)[:300]
            finally:
                request_wall_ms[s] = round((time.monotonic() - start) * 1000, 3)
        t0 = time.time()
        witness = {"before": sample(), "during": []} if sample else None
        th = [threading.Thread(target=one, args=(s,)) for s in range(launch["np"])]
        [t.start() for t in th]
        if sample:
            while any(t.is_alive() for t in th):
                witness["during"].append(sample())
                for t in th:
                    t.join(timeout=1.0 / len(th))
        else:
            for t in th:
                t.join()
        wall = time.time() - t0
        if sample:
            witness["after"] = sample()
        per = []
        for s in range(launch["np"]):
            t = (res[s] or {}).get("timings") or {}
            n_prompt, n_cached = t.get("prompt_n"), t.get("cache_n")
            if errs[s] is None and not (
                type(n_prompt) is int and n_prompt > 0
                and (not previous_depth or (type(n_cached) is int and n_cached >= previous_depth - 1
                                            and n_prompt <= d - previous_depth + 1))
                and t.get("predicted_n") == n_predict
                and all(type(t.get(k)) in (int, float) and math.isfinite(t[k]) and t[k] > 0
                        for k in ("prompt_ms", "predicted_ms"))
            ):
                errs[s] = "missing/invalid timing, incomplete decode, or unproven incremental prefix reuse"
            if errs[s] is None and (bad := decode_timing_error(t, n_predict, max_decode_tok_s)):
                errs[s] = bad
            per.append({"stream": s, "ok": errs[s] is None, "error": errs[s], "request_wall_ms": request_wall_ms[s],
                        "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                        "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                        "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                        "cache_n": t.get("cache_n")})
        ok = [p for p in per if p["ok"]]

        def ratio(n, ms):
            return (n / ms * 1000.0) if ms else None
        pp = [ratio(p["prompt_n"], p["prompt_ms"]) for p in ok if p["prompt_ms"]]
        dec = [ratio(p["predicted_n"], p["predicted_ms"]) for p in ok if p["predicted_ms"]]
        dn_ = sum((p["draft_n"] or 0) for p in ok)
        agg_ms = max((p["predicted_ms"] or 0) for p in ok) if ok else 0
        status = "ERRORS" if len(ok) != launch["np"] else "MEASURED"
        if status == "MEASURED" and min(p["predicted_ms"] for p in ok) < min_decode_s * 1000:
            status = "SHORT_DECODE"
        if status != "MEASURED" and before_step:
            # The grant may have cut short a slot's HTTP deadline. Leave this
            # cell open for retry rather than recording a permanent refusal.
            before_step()
        row = dict(stamp, np=launch["np"], depth=dn, depth_tokens=d, step_wall_s=round(wall, 3), streams=per,
                   request_ok_fraction=len(ok) / launch["np"],
                   prefill_incremental_tok_s_med=_med(pp), decode_tok_s_per_request_med=_med(dec),
                   decode_tok_s_aggregate=(sum(p["predicted_n"] or 0 for p in ok) / agg_ms * 1000.0) if agg_ms else None,
                   draft_acceptance=(sum((p["draft_n_accepted"] or 0) for p in ok) / dn_) if dn_ else None,
                   decode_tokens_policy="discarded: next step re-sends the document prefix only",
                   min_decode_s=min_decode_s, utc_start=t0, utc_end=time.time(), runtime=witness, status=status)
        rows.append(seal(row))
        if record:
            record(rows[-1])
        if status != "MEASURED" or wall > step_cap_s:
            stopped = (dn, "STOPPED_STEP_CAP" if status == "MEASURED" else "STOPPED_AFTER_UNSCORED")
            break
        previous_depth = d
    if stopped:
        depth, reason = stopped
        later = launch["depths"][launch["depths"].index(depth) + 1:]
        for dn in later:
            rows.append(seal(dict(stamp, np=launch["np"], depth=dn, depth_tokens=DEPTH_NAMES[dn], status=reason,
                                  step_cap_s=step_cap_s, stopped_after=depth)))
            if record:
                record(rows[-1])
    return rows


def _med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


# ------------------------------------------------------------------------------------------------ resolution blocks
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
       12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120}


def block_order(arms: list[str], b: int) -> list[str]:
    """ABBA-style rotation: block b visits the arms in a rotated order, reversed on odd blocks."""
    k = b // 2 % len(arms)
    o = arms[k:] + arms[:k]
    return o if b % 2 == 0 else list(reversed(o))


def resolve(rows: list[dict], np_: int, depth: str, metric: str, base: str, aa: str, look: int, aa_max: float) -> dict:
    """Paired 95% t-CI over blocks of ln(arm / base) for the repeat cell; A/A guard on ln(aa/base); futility at `look`."""
    import math as m
    rs = [r for r in rows if r.get("kind") == "repeat" and r.get("np") == np_ and r.get("depth") == depth and r.get("status") == "MEASURED"]
    blocks = sorted({r["block"] for r in rs})
    val = {(r["block"], r["arm"]): r.get(metric) for r in rs}
    out = {"np": np_, "depth": depth, "metric": metric, "blocks": len(blocks), "arms": {}}
    arms = sorted({r["arm"] for r in rs} - {base})
    for a in arms:
        lr = [m.log(val[(b, a)] / val[(b, base)]) for b in blocks if val.get((b, a)) and val.get((b, base))]
        n = len(lr)
        if n < 2:
            out["arms"][a] = {"n": n}
            continue
        mu = sum(lr) / n
        sd = (sum((x - mu) ** 2 for x in lr) / (n - 1)) ** 0.5
        h = T95.get(n - 1, 1.96) * sd / n ** 0.5
        out["arms"][a] = {"n": n, "ratio": m.exp(mu), "ci95": [m.exp(mu - h), m.exp(mu + h)]}
    g = out["arms"].get(aa, {})
    out["aa_ok"] = bool(g.get("ratio")) and abs(g["ratio"] - 1) <= aa_max
    if len(blocks) >= look:
        out["futility_look"] = {a: ("decided" if v.get("ci95") and (v["ci95"][0] > 1 or v["ci95"][1] < 1) else "open")
                                for a, v in out["arms"].items() if a != aa}
    return out


# ------------------------------------------------------------------------------------------------ catalog export
def export_catalog(rows: list[dict], record_id: str, title: str, hardware: str, source: str, arms: list[str]) -> dict:
    """The epyc-web data/catalog.json matrix record shape (matrix_columns + matrix rows + study cells), from a capture."""
    for r in rows:
        if not verify_row(r):
            raise SystemExit(f"capture row hash mismatch: {r.get('arm')} np{r.get('np')} {r.get('depth')}")
    rows = [r for r in rows if r.get("kind", "grid") in ("grid", "plan")]
    meas = [r for r in rows if r.get("status") == "MEASURED"]
    cols = ["context depth", "np"]
    for a in arms:
        cols += [f"{a} per-request decode", f"{a} aggregate decode", f"{a} prefill"]
    keys = sorted({(r["depth_tokens"], r["np"], r["depth"]) for r in rows})
    by = {(r["arm"], r["depth"], r["np"]): r for r in meas}

    def f(x):
        return "" if x is None else f"{x:.1f}"
    matrix = []
    for _, np_, dn in keys:
        line = [dn, str(np_)]
        for a in arms:
            r = by.get((a, dn, np_))
            line += [f(r and r["decode_tok_s_per_request_med"]), f(r and r["decode_tok_s_aggregate"]),
                     f(r and r["prefill_incremental_tok_s_med"])] if r else ["", "", ""]
        matrix.append(line)
    study = [{"arm": r["arm"], "np": str(r["np"]), "L": str(r["depth_tokens"]), "status": r["status"],
              "draft_accept": r.get("draft_acceptance"), "kv_mode": r.get("kv_mode"), "c": r.get("c"),
              "n_ctx_seq": r.get("n_ctx_seq"), "row_sha256": r["row_sha256"]} for r in rows]
    return {"id": record_id, "status": "observed", "title": title, "hardware": hardware,
            "headline": f"{len(meas)} measured cells across {len(arms)} kernels",
            "detail": "incremental-depth matrix (prefix reuse per stream); per-request / aggregate decode and incremental prefill tok/s",
            "matrix_label": "Concurrency x context depth (per stream)",
            "matrix_note": "tok/s from the server's own timings; empty = skipped/stopped (see study)",
            "matrix_columns": cols, "matrix": matrix, "source": source, "study": study}


# ------------------------------------------------------------------------------------------------ main
def server_n_predict(server: dict, grid_n_predict: int) -> int:
    """Decode length per step: >= decode_s_target seconds at the np1 decode prior (acceptance noise averaging)."""
    tgt = server.get("decode_s_target")
    if not tgt:
        return grid_n_predict
    return max(grid_n_predict, int(math.ceil(float(tgt) * float(server["decode_tok_s_prior"]) / 64.0) * 64))


def load_config(p):
    path = Path(p).resolve()
    cfg = json.loads(path.read_text())
    for s in cfg["servers"]:
        for k in ("id", "device", "argv_file", "n_ctx_train", "kv_bytes_per_token", "capacity_gib", "arms"):
            if k not in s:
                raise SystemExit(f"config server {s.get('id')}: missing {k}")
        if set(s["arms"]) - (COMPARISON_ARMS | {AA_ARM}):
            raise SystemExit(f"config server {s['id']}: unexpected signed matrix arm")
        s["argv_file"] = str(path.parent / s["argv_file"])
    return cfg


def runtime_env(server, arm):
    cpu_mask = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"} if server["device"] == "cpu" else {}
    if cpu_mask and os.environ.get("FILLER_GPU_FENCE") == "1" and os.environ.get("LD_PRELOAD"):
        cpu_mask["LD_PRELOAD"] = os.environ["LD_PRELOAD"]
    return {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
            **(server.get("env") or {}), **(arm.get("env") or {}), **cpu_mask,
            "LD_LIBRARY_PATH": str(Path(arm["store"]) / "bin")}


def grid_arm(arm, np_):
    return arm in COMPARISON_ARMS or (arm == AA_ARM and np_ == 1)


def launch_recipes(server, plan, n_predict, margin, *, repeats_only=False, grid_only=False, smoke=False):
    if not repeats_only:
        for launch in plan["launches"]:
            if smoke and launch["np"] != 1:
                continue
            for arm in server["arms"]:
                if not grid_arm(arm, launch["np"]):
                    continue
                if smoke:
                    if arm not in ("INCUMBENT", "C22"):
                        continue
                    yield arm, dict(launch, c=2048, n_ctx_seq=2048, depths=["1k"]), 32, "smoke", None
                else:
                    yield arm, launch, n_predict, "grid", None
    if not smoke and not grid_only:
        for repeat in server.get("repeat_cells", ()):
            np_, depth, length = repeat["np"], repeat["depth"], repeat["n_predict"]
            per_slot = (DEPTH_NAMES[depth] + length + margin + 255) // 256 * 256
            launch = {"np": np_, "depths": [depth], "c": per_slot * np_,
                      "kv_mode": kv_mode_for(server, np_)["mode"]}
            for block in range(repeat["blocks"]):
                for arm in block_order(list(server["arms"]), block):
                    yield arm, launch, length, "repeat", block


def run_launch(server, arm, launch, length, kind, block, docs, outd, grant, stamp, done, record, inputs):
    ad = server["arms"][arm]
    env = runtime_env(server, ad)
    argv = launch_argv(server, launch, env["LD_LIBRARY_PATH"], grant["port"])
    argv += ["-lv", "4"] if "-lv" not in argv else []
    thread_flags = {"-t", "-tb", "--threads", "--threads-batch", "--load-threads"}
    for idx, flag in enumerate(argv[:-1]):
        if flag in thread_flags and int(argv[idx + 1]) > grant["threads"]:
            if kind != "smoke":
                raise ValueError(f"{flag} {argv[idx + 1]} exceeds grant's {grant['threads']} threads")
            argv[idx + 1] = str(grant["threads"])
    executable, pins = stored_artifacts(ad)
    linkage_check = RESEARCH_ROOT / "scripts/utils/verify_ggml_linkage.sh"
    linked = subprocess.run(["/bin/bash", str(linkage_check), argv[0], ad["store"]], env=env,
                            capture_output=True, text=True, check=True, timeout=30)
    placement = server.get("placement") or {}
    policy = placement.get("numactl_policy") if kind != "smoke" else None
    if policy:
        argv = ["/usr/bin/numactl", f"--{policy}", "--", *argv]
    stamp = dict(stamp, kind=kind, block=block, arm=arm, argv=argv, env=env, n_predict=length,
                 store=ad["store"], store_manifest_sha256=ad["manifest_sha256"], inputs=inputs,
                 c=launch["c"], kv_mode=launch["kv_mode"], grant=grant, placement=placement,
                 n_ctx_seq=launch.get("n_ctx_seq"), n_ctx_train=launch.get("n_ctx_train"),
                 kv_evidence=launch.get("kv_evidence"), rope=launch.get("rope"), linkage=linked.stdout)
    depths = launch["depths"]
    step_cap_s = server.get("step_cap_s", 1800)
    prefix = None
    for depth in depths:
        key = cell_key(dict(stamp, np=launch["np"], depth=depth))
        if key not in done:
            break
        row = done[key]
        exceeded_cap = row["status"] == "MEASURED" and row["step_wall_s"] > step_cap_s
        if row["status"] != "MEASURED" or exceeded_cap:
            # An unscored dependency remains unscored across a resumed grant.
            # Fill explicit downstream outcomes if the prior append was interrupted.
            reason = "STOPPED_STEP_CAP" if exceeded_cap or row["status"] == "STOPPED_STEP_CAP" else "STOPPED_AFTER_UNSCORED"
            for later in depths[depths.index(depth) + 1:]:
                if cell_key(dict(stamp, np=launch["np"], depth=later)) not in done:
                    record(seal(dict(stamp, np=launch["np"], depth=later, depth_tokens=DEPTH_NAMES[later],
                                     status=reason, stopped_after=row.get("stopped_after", depth))))
            return 0
        prefix = depth
    remaining = depths[depths.index(prefix) + 1:] if prefix else depths
    if not remaining:
        return 0
    ensure_window(grant)
    for entry in inputs:
        check_cached_input(entry["path"], entry)
    suffix = f"np{launch['np']}" if block is None else f"np{launch['np']}-b{block}"
    log = outd / f"server-{kind}-{arm}-{suffix}-{time.time_ns()}.log"
    starting = time.monotonic()
    srv = Server(argv, env, log)
    try:
        ready = min(float(server.get("ready_timeout_s", 1800)), max(0, grant["hard_end"] - time.time() - 30))
        if not wait_healthy(grant["port"], srv.p, ready):
            ensure_window(grant)
            raise ValueError(f"server launch failed; see {log}")
        load_seconds = time.monotonic() - starting
        image = live_image(srv.p.pid, executable, pins, grant)
        for entry in inputs:
            check_cached_input(entry["path"], entry)
        stamp = dict(stamp, live_image=image, server_log=str(log), load_seconds=load_seconds, resume_prefix=prefix)
        tokens = [http(grant["port"], "/tokenize", {"content": text})["tokens"] for text in docs[:launch["np"]]]
        if any(len(toks) < DEPTH_NAMES[depths[-1]] for toks in tokens):
            raise ValueError("document shortened below the declared context on this tokenizer")
        stamp["tokenized_documents_sha256"] = hashlib.sha256(canon(tokens).encode()).hexdigest()
        for row in done.values():
            if (row.get("arm") == arm and row.get("np") == launch["np"] and row.get("kind") == kind
                    and row.get("block") == block and row.get("status") == "MEASURED"
                    and row.get("tokenized_documents_sha256") != stamp["tokenized_documents_sha256"]):
                raise ValueError("tokenized inputs changed since the preceding cell")

        def request(stream, prompt, count):
            return http(grant["port"], "/completion", {"prompt": prompt, "n_predict": count, "cache_prompt": True,
                                                        "id_slot": stream, "temperature": 0.0, "top_k": 1,
                                                        "ignore_eos": True, "seed": 42},
                        timeout=max(1, min(server.get("step_cap_s", 1800), grant["hard_end"] - time.time() - 15)))

        if prefix:
            # Fresh process after pause: rebuild only the already scored terminal
            # prefix, outside measurement. The next scored request proves reuse.
            for stream, toks in enumerate(tokens):
                ensure_window(grant)
                restored = request(stream, toks[:DEPTH_NAMES[prefix]], 1)
                if (restored.get("timings") or {}).get("predicted_n") != 1:
                    raise ValueError(f"failed to restore prefix for slot {stream}")

        def sample():
            if time.time() >= grant["hard_end"] - 5 or Path(grant["stop_file"]).exists():
                raise WindowClosed()
            return gpu_sample(srv.p.pid) if grant["device"] == "gpu" else {"pid": srv.p.pid, "utc": time.time()}

        def save(row):
            if grant["device"] == "gpu" and row["status"] == "MEASURED" and not row["runtime"]["during"]:
                raise ValueError("no own-PID GPU sample overlapped the cell")
            for entry in inputs:
                check_cached_input(entry["path"], entry)
            record(row)
            if row["status"] == "MEASURED":
                print(f"{arm} {kind} np{row['np']} {row['depth']}: MEASURED", flush=True)

        run_steps(request, tokens, dict(launch, depths=remaining), length, step_cap_s,
                  stamp, min_decode_s=0 if kind == "smoke" else server.get("decode_s_target", 75),
                  record=save, sample=sample, start_after=prefix, before_step=lambda: ensure_window(grant))
        return 0
    finally:
        if not srv.stop():
            raise SystemExit(f"server pid {srv.p.pid} did not exit")


def early_aa_futility(server, rows, np_, depth, block):
    repeat = next(r for r in server["repeat_cells"] if (r["np"], r["depth"]) == (np_, depth))
    look = repeat["look"]
    if block < look:
        return False
    scored = [r for r in rows if r.get("kind") == "repeat" and r.get("block", look) < look]
    result = resolve(scored, np_, depth, "decode_tok_s_aggregate", "INCUMBENT", "INCUMBENT2", look,
                     repeat.get("aa_max", 0.02))
    return all(result["arms"].get(a, {}).get("n") == look for a in server["arms"] if a != "INCUMBENT") and not result["aa_ok"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--config", required=True)
    pl.add_argument("--out")
    pin = sub.add_parser("prepare-inputs", help="hash and seal complete model/drafter inputs before a timing window")
    pin.add_argument("--config", required=True)
    pin.add_argument("--server", required=True)
    pin.add_argument("--out", required=True)
    corpus = sub.add_parser("prepare-corpus", help="freeze the same input documents for every matrix scope")
    corpus.add_argument("--config", required=True)
    corpus.add_argument("--out", required=True)
    ru = sub.add_parser("run")
    ru.add_argument("--config", required=True)
    ru.add_argument("--server", required=True)
    ru.add_argument("--out", required=True)
    ru.add_argument("--port", type=int, required=True)
    ru.add_argument("--dry-run", action="store_true")
    scope = ru.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true", help="bounded np1 launcher plumbing in a separate capture")
    scope.add_argument("--resolution-only", action="store_true", help="run the signed A3B GPU dispute cell first")
    scope.add_argument("--grid-only", action="store_true", help="run the grid separately from the A3B GPU resolution")
    ru.add_argument("--input-pins", help="prepared model input receipt")
    ru.add_argument("--input-pins-sha256", help="launch-pinned hash of the input receipt")
    ru.add_argument("--host-health", help="host preflight receipt carrying the boot ID")
    ru.add_argument("--host-health-sha256", help="launch-pinned hash of the host preflight receipt")
    ru.add_argument("--corpus", help="frozen matrix documents")
    ru.add_argument("--corpus-sha256", help="launch-pinned hash of the corpus receipt")
    ex = sub.add_parser("export-catalog")
    ex.add_argument("--capture", required=True)
    ex.add_argument("--record-id", required=True)
    ex.add_argument("--title", required=True)
    ex.add_argument("--hardware", required=True)
    ex.add_argument("--source", required=True)
    ex.add_argument("--arms", default="INCUMBENT,C21,C22")
    rv = sub.add_parser("resolve")
    rv.add_argument("--capture", required=True)
    rv.add_argument("--np", type=int, required=True)
    rv.add_argument("--depth", required=True)
    rv.add_argument("--metric", default="decode_tok_s_aggregate")
    rv.add_argument("--base", default="INCUMBENT")
    rv.add_argument("--aa", default="INCUMBENT2")
    rv.add_argument("--look", type=int, default=5)
    rv.add_argument("--aa-max", type=float, default=0.02)
    a = ap.parse_args(argv)
    if a.cmd == "resolve":
        rows = [json.loads(x) for x in open(a.capture) if x.strip()]
        if any(not verify_row(row) for row in rows) or len({cell_key(row) for row in rows}) != len(rows):
            raise SystemExit("repeat capture contains a tampered or duplicate row")
        print(json.dumps(resolve(rows, a.np, a.depth, a.metric, a.base, a.aa, a.look, a.aa_max), indent=1))
        return 0
    if a.cmd == "export-catalog":
        rows = [json.loads(x) for x in open(a.capture) if x.strip()]
        print(json.dumps(export_catalog(rows, a.record_id, a.title, a.hardware, a.source, a.arms.split(",")), indent=1))
        return 0
    cfg = load_config(a.config)
    if a.cmd == "prepare-corpus":
        receipt = prepare_corpus(cfg)
        with Path(a.out).open("x") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
        print(sha256(a.out), a.out)
        return 0
    if a.cmd == "prepare-inputs":
        server = next(s for s in cfg["servers"] if s["id"] == a.server)
        receipt = prepare_model_pins(a.config, server)
        with Path(a.out).open("x") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
        print(sha256(a.out), a.out)
        return 0
    g = cfg["grid"]
    depths, nps, npred, margin = g["depths"], [int(x) for x in g["nps"]], int(g["n_predict"]), int(g.get("margin", 256))
    if a.cmd == "plan":
        out = {"schema": PLAN_SCHEMA, "grid": g, "servers": []}
        total_h = 0.0
        for s in cfg["servers"]:
            npred_s = server_n_predict(s, npred)
            sp = plan_server(s, depths, nps, npred_s, margin)
            h = estimate_hours(s, sp, list(s["arms"]), npred_s)
            for rep in s.get("repeat_cells") or []:
                rn = int(rep.get("n_predict", npred_s))
                h += int(rep["blocks"]) * len(s["arms"]) * (float(s.get("load_s_prior", 90)) + rn / max(1.0, float(s["decode_tok_s_prior"]) / int(rep["np"]))) / 3600.0
            sp["n_predict"] = npred_s
            sp["estimate_h"] = round(h, 2)
            total_h += h
            out["servers"].append(sp)
            meas = [c for c in sp["cells"] if c["status"] == "PLANNED"]
            print(f"{s['id']:<14} n_predict {npred_s} launches/arm {len(sp['launches'])}  cells planned {len(meas)}/{len(sp['cells'])}  est {h:.1f} h")
            for c in sp["cells"]:
                if c["status"] != "PLANNED":
                    print(f"    {c['status']:<24} np{c['np']} {c['depth']:<5} KV {c['kv_gib_at_depth']} GiB > budget {c['kv_budget_gib']} GiB")
            for L in sp["launches"]:
                print(f"    np{L['np']}: -c {L['c']} {L['kv_mode']} n_ctx_seq {L['n_ctx_seq']} (train {L['n_ctx_train']})"
                      f"{' [n_ctx_seq>train: warning only, positions <= ' + str(L['max_position']) + ']' if L['n_ctx_seq_over_train'] else ''}"
                      f" KV {L['kv_gib']} GiB depths {','.join(L['depths'])}")
        out["estimate_h_total"] = round(total_h, 2)
        print(f"TOTAL est {total_h:.1f} h")
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1))
        return 0
    s = next(x for x in cfg["servers"] if x["id"] == a.server)
    npred = server_n_predict(s, npred)
    sp = plan_server(s, depths, nps, npred, margin)
    recipes = list(launch_recipes(s, sp, npred, margin, repeats_only=a.resolution_only, grid_only=a.grid_only, smoke=a.smoke))
    if not recipes:
        ap.error("no declared launches for the selected scope")
    if a.dry_run:
        for arm, launch, length, kind, block in recipes:
            env = runtime_env(s, s["arms"][arm])
            print(canon({"arm": arm, "kind": kind, "block": block, "argv":
                       launch_argv(s, launch, env["LD_LIBRARY_PATH"], a.port),
                       "depths": launch["depths"], "n_predict": length, "placement": s.get("placement")}))
        return 0
    if not all((a.input_pins, a.input_pins_sha256, a.host_health, a.host_health_sha256, a.corpus, a.corpus_sha256)):
        ap.error("live capture requires launch-pinned model input, host health and corpus receipts")
    try:
        serving = None if a.smoke else (s.get("placement") or {}).get("cpus")
        grant = grant_contract(s["device"], a.port, serving_cpus=serving)
        validate_placement(s, grant, a.smoke)
        health = host_identity(a.host_health, a.host_health_sha256)
        input_receipt = pinned_json(a.input_pins, a.input_pins_sha256)
        inputs = verify_model_pins(input_receipt, a.config, s, bind_content=not a.smoke)
        corpus_receipt = pinned_json(a.corpus, a.corpus_sha256)
        docs = verify_corpus(corpus_receipt, max(nps), int(cfg["documents"]["min_chars"]))
        study = {"driver_sha256": sha256(Path(__file__)), "config_sha256": sha256(a.config),
                 "argv_file_sha256": sha256(s["argv_file"]), "documents": doc_manifest(docs),
                 "corpus_sha256": a.corpus_sha256, "server": s["id"], "smoke": a.smoke,
                 "resolution_only": a.resolution_only, "grid_only": a.grid_only,
                 "inputs": inputs, "input_receipt_sha256": a.input_pins_sha256, "host": health}
        study_sha = hashlib.sha256(canon(study).encode()).hexdigest()
        outd = Path(a.out)
        outd.mkdir(parents=True, exist_ok=True)
        with (outd / ".capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_capture(a, s, sp, recipes, docs, study, study_sha, outd, grant)
    except WindowClosed:
        return 75
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"matrix {a.server}: {exc}", file=sys.stderr)
        return 2


def run_capture(args, server, plan, recipes, docs, study, study_sha, outd, grant):
    path = outd / "capture.jsonl"
    rows = capture_rows(path, study_sha)
    (outd / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    (outd / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    done = {cell_key(row): row for row in rows}
    stamp = {"server": server["id"], "run_sha256": study_sha}
    stopped_aa = False

    def record(row):
        if row["status"] in ("ERRORS", "SHORT_DECODE"):
            print(f"{row['status']}: {cell_key(row)}", file=sys.stderr)
        append_cell(path, rows, row)
        done[cell_key(row)] = row

    if not args.smoke and not args.resolution_only:
        for arm in server["arms"]:
            for cell in plan["cells"]:
                if cell["status"] == "PLANNED" or not grid_arm(arm, cell["np"]):
                    continue
                row = seal(dict(stamp, **{k: v for k, v in cell.items() if k != "server"}, arm=arm, kind="plan"))
                if cell_key(row) not in done:
                    record(row)
    for arm, launch, length, kind, block in recipes:
        if kind == "repeat" and early_aa_futility(server, rows, launch["np"], launch["depths"][0], block):
            stopped_aa = True
            break
        rc = run_launch(server, arm, launch, length, kind, block, docs, outd, grant, stamp, done, record,
                        study["inputs"][arm])
        if rc:
            return rc
    expected = {(kind, arm, launch["np"], depth, block)
                for arm, launch, _length, kind, block in recipes for depth in launch["depths"]}
    out = capture_result(study_sha, expected, rows, server, smoke=args.smoke, stopped_aa=stopped_aa)
    (outd / "RESULT.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0 if out["verdict"] in ("SMOKE_PASS", "MATRIX_CAPTURED", "FUTILITY_HARNESS_AA") else 2


def capture_result(study_sha, expected, rows, server, *, smoke, stopped_aa):
    observed = {cell_key(row) for row in rows if row["status"] == "MEASURED"}
    refused = {cell_key(row): row["status"] for row in rows if row["status"] != "MEASURED" and cell_key(row) in expected}
    missing = expected - observed - refused.keys()
    out = {"study_sha256": study_sha, "terminal": True, "complete": not missing and not refused, "measured": len(expected & observed),
           "expected": len(expected), "missing": [list(key) for key in sorted(missing)],
           "refused": [{"cell": list(key), "status": refused[key]} for key in sorted(refused)],
           "verdict": "SMOKE_PASS" if smoke else "MATRIX_CAPTURED"}
    if not smoke and any(key[0] == "repeat" for key in expected):
        out["resolutions"] = [resolve(rows, rep["np"], rep["depth"], "decode_tok_s_aggregate", "INCUMBENT", "INCUMBENT2",
                                      rep["look"], rep.get("aa_max", 0.02)) for rep in server.get("repeat_cells", ())]
    if stopped_aa or (out["complete"] and any(not r["aa_ok"] for r in out.get("resolutions", ()))):
        out["verdict"] = "FUTILITY_HARNESS_AA"
    elif missing or refused:
        out["verdict"] = "INCOMPLETE_MATRIX"
    return out


if __name__ == "__main__":
    sys.exit(main())
