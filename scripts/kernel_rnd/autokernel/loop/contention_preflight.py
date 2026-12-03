"""Measure quarter contention before admitting concurrent CPU screens.

The CLI runs real memory traffic and should only be used with an appropriate
resource grant. Measurements are screening evidence, not canonical benchmarks.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import mmap
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from typing import Callable

SCHEMA = "epyc.autokernel.contention_preflight.v1"
SOLO_FRACTION_MIN = 0.95
CANDIDATE_SETS = (("q0", "q1", "q2"), ("q0", "q2"))
FALLBACK = ("q0",)
QUARTER_CPUS = {f"q{i}": f"{24 * i}-{24 * i + 23}" for i in range(4)}


def _valid(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def admit(solo: dict, concurrent: dict) -> tuple[tuple[str, ...], dict]:
    """Return the first passing candidate and ratios for candidates actually measured."""
    tried = {}
    for quarters in CANDIDATE_SETS:
        key = "+".join(quarters)
        if key not in concurrent:
            continue
        measured = concurrent[key]
        ratio = {q: measured[q] / solo[q] if _valid(measured.get(q))
                 and _valid(solo.get(q)) else None for q in quarters}
        tried[key] = {"concurrent": dict(measured), "ratio": ratio}
        if all(r is not None and r >= SOLO_FRACTION_MIN for r in ratio.values()):
            return quarters, tried
    return FALLBACK, tried


def run_preflight(probe: Callable[[str], float | None]) -> dict:
    """Measure solo then simultaneous sets; failed measurements never admit a set."""
    def measure(q):
        try:
            result = probe(q)
            return float(result) if _valid(result) else None
        except Exception:
            return None

    solo = {q: measure(q) for q in ("q0", "q1", "q2")}
    if solo["q0"] is None:
        raise ValueError("q0 solo measurement must be positive and finite")
    concurrent = {}
    for quarters in CANDIDATE_SETS:
        out = {}
        barrier = threading.Barrier(len(quarters))
        configure = getattr(probe, "configure_concurrent", None)
        if configure:
            configure(len(quarters))

        def run(q):
            barrier.wait()
            out[q] = measure(q)

        threads = [threading.Thread(target=run, args=(q,)) for q in quarters]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if configure:
            configure(0)
        concurrent["+".join(quarters)] = out
        admitted, tried = admit(solo, concurrent)
        if admitted == quarters:
            break
    return {"schema": SCHEMA, "solo": solo, "tried": tried, "admitted": list(admitted),
            "streams": len(admitted), "solo_fraction_min": SOLO_FRACTION_MIN}


def write_receipt(path: Path, receipt: dict) -> Path:
    body = json.dumps(receipt, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**receipt, "content_sha256": hashlib.sha256(body.encode()).hexdigest()},
                               sort_keys=True, indent=1) + "\n")
    return path


def admitted_region(receipt_path: Path, region: str) -> str:
    receipt = json.loads(Path(receipt_path).read_text())
    body = {k: v for k, v in receipt.items() if k != "content_sha256"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if receipt.get("schema") != SCHEMA or receipt.get("content_sha256") != digest:
        raise ValueError("contention preflight receipt is malformed or altered")
    if region not in receipt.get("admitted", ()):
        raise ValueError(f"quarter {region} is not admitted for concurrent streams")
    return region


def mmap_probe(size_mib: int, passes: int, timeout: float = 120):
    """Return a node-bound subprocess probe reporting decimal GB/s."""
    if size_mib <= 0 or passes <= 0 or timeout <= 0:
        raise ValueError("size, passes and timeout must be positive")

    ready_barrier = None
    start_at = [0.0]

    def configure(count):
        nonlocal ready_barrier
        def release():
            start_at[0] = time.monotonic() + 0.1
        ready_barrier = threading.Barrier(count, action=release, timeout=timeout) if count else None

    def probe(quarter):
        node = int(quarter[1:])
        command = ["taskset", "-c", QUARTER_CPUS[quarter], "numactl",
                   f"--cpunodebind={node}", f"--membind={node}", sys.executable,
                   str(Path(__file__).resolve()), "--worker", "--size-mib", str(size_mib),
                   "--passes", str(passes)]
        if ready_barrier is None:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True)
            return float(result.stdout.strip())
        command.append("--synchronized")
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            if not select.select([process.stdout], [], [], timeout)[0] or process.stdout.readline().strip() != "ready":
                raise TimeoutError("probe failed to become ready")
            ready_barrier.wait()
            stdout, _ = process.communicate(f"{start_at[0]}\n", timeout=timeout)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
            return float(stdout.strip())
        except Exception:
            ready_barrier.abort()
            process.kill()
            process.communicate()
            raise
    probe.configure_concurrent = configure
    return probe


def _worker(size_mib, passes, synchronized=False):
    size = size_mib * 1024 * 1024
    with mmap.mmap(-1, size) as memory:
        # Fault and initialize locally before timing reads.
        for offset in range(0, size, mmap.PAGESIZE):
            memory[offset] = 1
        libc = ctypes.CDLL(None)
        libc.memchr.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t)
        libc.memchr.restype = ctypes.c_void_p
        address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        if synchronized:
            print("ready", flush=True)
            start_at = float(sys.stdin.readline())
            time.sleep(max(0, start_at - time.monotonic()))
        start = time.perf_counter()
        for _ in range(passes):
            libc.memchr(address, 2, size)
        elapsed = time.perf_counter() - start
    print(size * passes / elapsed / 1e9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--size-mib", type=int, default=128)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--synchronized", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.size_mib <= 0 or args.passes <= 0 or args.timeout <= 0:
        parser.error("size, passes and timeout must be positive")
    if args.worker:
        _worker(args.size_mib, args.passes, args.synchronized)
    else:
        if args.output is None:
            parser.error("--output is required")
        write_receipt(args.output, run_preflight(mmap_probe(args.size_mib, args.passes, args.timeout)))


if __name__ == "__main__":
    main()
