#!/usr/bin/env python3
"""Offline by default. --execute requires a JSON manifest with absolute path and
sha256 for each of A, B and contention, plus route_sha256 and model_sha256.
Each binary is a probe reading a JSON request on stdin and emitting one JSON
receipt on stdout. The probe owns the simultaneous CPU expert loop and HIP copy
streams. Receipts report bytes during their common timed interval, raw output
byte hashes, numastat text and event traces. No server or model path fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

import ds41_cafe7_hybrid_parity_contract as cafe
import ds41f_pinned_expert_ab as pinned

GRAPH = "GGML_HIP_GRAPH_MOE_BOUNDARY"
KV = "GGML_HIP_KV_OVERLAP_FENCE"
LIFECYCLE = ("cancel", "replay", "relayout")
GATES = {"decode": 5, "prefill32768": 3, "prefill65536": 3}
TASK = "V141-HIPGRAPH-BOUNDARY-AND-KV-OVERLAP-1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA256")
    return value


def positive(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "invalid sample")
    return value


def pool_check():
    pool = cafe.FixedHBMSlotPool(cafe.SlotPoolGeometry(4, 2, 256))
    before = pool.captured_pointers
    pool.update(0, {0: b"a", 1: b"b"})
    for epoch, action in enumerate(LIFECYCLE, 1):
        pool.begin_graph()
        try:
            pool.update(epoch, {2: b"c"})
        except ValueError:
            pass
        else:
            raise ValueError("unfenced eviction")
        finally:
            pool.complete_graph()
        if action == "relayout":
            pool.update(epoch, {1: b"b", 2: b"c"})
            require(pool.lookup(0) is None and pool.lookup(2) == before[0], "bad relayout")
        require(pool.lookup(1) == before[1] and pool.captured_pointers == before, "pointer churn")
    return {"pointer_churn": 0, "in_flight": pool.in_flight}


def check_fences(receipt):
    require(receipt["extra_kv_bytes"] == receipt["leases"] == receipt["pointer_churn"] == 0,
            "pool invariant")
    require(receipt["staging_bytes"] == positive(receipt["baseline_staging_bytes"]), "pool grew")
    require(set(receipt["lifecycle"]) == set(LIFECYCLE), "missing lifecycle")
    for step in receipt["lifecycle"].values():
        require(step["leases"] == step["pointer_churn"] == step["extra_kv_bytes"] == 0,
                "lifecycle invariant")
        require(digest(step["output_sha256"]) == digest(step["reference_sha256"]), "lifecycle parity")
    table = -1
    readers = {}
    require(receipt["events"], "missing events")
    for event in receipt["events"]:
        slot = event["slot"]
        require(type(slot) is int and 0 <= slot < receipt["slots"], "slot")
        release, overwrite, publish, ready, read = (
            event[k] for k in ("release", "overwrite", "table", "ready", "read")
        )
        require(all(type(t) is int and t >= 0 for t in (release, overwrite, publish, ready, read)),
                "invalid clock")
        require(readers.get(slot, -1) < release < overwrite < publish < ready < read
                and table < overwrite, "fence order")
        readers[slot] = read
        table = publish


def plan(blocks):
    require(blocks in (1, 2), "block cap")
    for streams in range(3):
        yield dict(workload="contention", arm="contention", streams=streams)
    for work in GATES:
        for block in range(blocks):
            for slot, arm in enumerate(pinned.abba_order()):
                yield dict(workload=work, arm=arm, block=block, slot=slot)


def contention(rows):
    require([r["streams"] for r in rows] == [0, 1, 2], "stream coverage")
    result = []
    for r in rows:
        seconds = positive(r["elapsed_ns"]) / 1e9
        copies = r["h2d_bytes_by_stream"]
        require(len(copies) == r["streams"], "inactive stream")
        host = positive(r["expert_bytes"]) / seconds / 1e9
        result.append(dict(streams=r["streams"], expert_GB_s=host,
                           h2d_GB_s=sum(map(positive, copies)) / seconds / 1e9,
                           retained_fraction=host / result[0]["expert_GB_s"] if result else 1))
    return result


def gate(work, rows):
    require(len(rows) in (4, 8), "incomplete or excessive blocks")
    require(len({digest(r["output_sha256"]) for r in rows}) == 1, "bitwise parity")
    require(len({digest(r["route_sha256"]) for r in rows}) == 1, "route parity")
    gains = []
    errors = []
    for i in range(0, len(rows), 4):
        block = rows[i:i + 4]
        require([r["arm"] for r in block] == pinned.abba_order(), "ABBA")
        a, b, c, d = [positive(r["tokens_s"]) for r in block]
        errors.append(200 * abs(a - d) / (a + d))
        require(errors[-1] <= 2, "A/A noise")
        gains.extend([100 * (b - a) / a, 100 * (c - d) / d])
    mean = statistics.mean(gains)
    # Two-sided Student t, paired adjacent observations, df 1 or 3.
    half = {2: 12.706205, 4: 3.182447}[len(gains)] * statistics.stdev(gains) / math.sqrt(len(gains))
    passed = mean >= GATES[work] and mean - half > 0
    return dict(gain_pct=mean, ci95_pct=[mean - half, mean + half], aa_pct=max(errors),
                passed=passed, stop=passed or len(rows) == 8 or mean + half < GATES[work])


def binary(entry):
    path = Path(entry["path"])
    require(path.is_absolute() and path.is_file() and os.access(path, os.X_OK), "binary path")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest(entry["sha256"]), "binary hash")
    return str(path)


def levers(job):
    enabled = job["arm"] == "B"
    decode = job["workload"] == "decode"
    return {GRAPH: str(int(enabled and decode)), KV: str(int(enabled and not decode))}


def probe(manifest, job):
    arm = job["arm"]
    request = dict(job, route_sha256=manifest["route_sha256"], model_sha256=manifest["model_sha256"],
                   threads=48, device="MI210", lifecycle=LIFECYCLE)
    env = os.environ.copy()
    env.pop("GGML_LEVER_OVERRIDE", None)
    env.update(levers(job))
    cmd = ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95",
           binary(manifest[arm])]
    run = subprocess.run(cmd, input=json.dumps(request), text=True, capture_output=True,
                         env=env, timeout=900, check=True)
    return json.loads(run.stdout)


def execute(manifest, blocks, report, launch=probe):
    jobs = list(plan(blocks))
    for key in ("route_sha256", "model_sha256"):
        digest(manifest[key])
    samples = {w: [] for w in GATES}
    report.update(manifest=manifest, runs=[], gates={})
    for job in jobs:
        work = job["workload"]
        if report["gates"].get(work, {}).get("stop"):
            continue
        row = dict(job, levers=levers(job))
        report["runs"].append(row)
        r = launch(manifest, job)
        row["receipt"] = r
        require(r["device"] == "MI210" and r["threads"] == 48, "device or CPU count")
        require(pinned.locality(pinned.parse_numastat(r["numastat"])) >= 0.95, "NUMA locality")
        require(positive(r["max_cpu_temp_c"]) < pinned.TEMP_LIMIT_C, "temperature")
        require(r["model_sha256"] == manifest["model_sha256"] and
                r["route_sha256"] == manifest["route_sha256"], "manifest mismatch")
        if work == "contention":
            require(r["streams"] == job["streams"], "stream mismatch")
            if job["streams"] == 2:
                report["contention"] = contention([x["receipt"] for x in report["runs"]])
            continue
        require(r["arm"] == job["arm"] and r["workload"] == work, "arm or workload mismatch")
        require(r["levers"] == levers(job), "lever mismatch")
        if job["arm"] == "B":
            positive(r["lever_fires"])
        positive(r["tokens_s"])
        digest(r["output_sha256"])
        check_fences(r)
        group = samples[work]
        if group:
            require(r["output_sha256"] == group[0]["output_sha256"], "bitwise parity")
            require(r["staging_bytes"] == group[0]["staging_bytes"], "pool grew")
        group.append(r)
        if job["slot"] == 3:
            report["gates"][work] = gate(work, group)
    return all(g["passed"] for g in report["gates"].values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    report = dict(task=TASK, dry_run=not args.execute, pool=pool_check(), plan=list(plan(args.blocks)))
    passed = True
    if args.execute:
        if not args.manifest:
            parser.error("--execute requires --manifest")
        try:
            manifest = json.loads(args.manifest.read_text())
            for arm in ("A", "B", "contention"):
                binary(manifest[arm])
            passed = execute(manifest, args.blocks, report)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            report["failure"] = str(exc)
            passed = False
    print(json.dumps(report, sort_keys=True))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
