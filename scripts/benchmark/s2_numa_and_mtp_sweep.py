#!/usr/bin/env python3
"""Wave 5 pure-CPU NUMA topology, DS41 smaps/depth, Q38FN MTP depth, and WRAP-8 harness (E22).

Subcommands:
  - numa-topology     : POST1129-NUMA-TOPOLOGY single-stream + concurrent 2x48T / 4x24T sweep
  - ds41-smaps-depth  : DS41-W8b smaps_rollup proof + d0/d8k/d32k F16/Q8_0 KV sweep
  - q38fn-mtp-abba    : Q38FN 125B + MTP D5 llama-server d32k/d64k SPARSE_TOPK+TOPK_SELECT ABCCBA
  - wrap8-abba        : WRAP-8 isolated 5-block ABBA pp512/pp2048 GGML_STATIC_CHUNKS=0|1

Pure stdlib. Supports --dry-run (never executes binaries). Built-in unprivileged
POSIX_FADV_DONTNEED page-cache eviction prevents cross-model NUMA spills.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

SCHEMA = "epyc.s2.wave5_cpu_bw.v1"
ERA = "E22-cpu-membw-ddr5-5600-20261129"
DEFAULT_Q38_MODEL = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/"
    "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
)
DEFAULT_Q38_MTP = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/"
    "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
)
DEFAULT_DS41_MODEL = (
    "/mnt/raid0/llm/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts/"
    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00012.gguf"
)

_PARA = (
    "The memory subsystem of a modern server processor is organised into channels, "
    "ranks and banks, and sustained bandwidth depends on how evenly requests are "
    "spread across them. A decoder-only transformer streams its weights and its "
    "key-value cache from memory for every generated token, so throughput at long "
    "context is governed by bytes moved rather than arithmetic performed. "
)


# ----------------------------------------------------------------------------
# Helpers: provenance, NUMA telemetry, unprivileged page-cache eviction, parsing
# ----------------------------------------------------------------------------


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def make_prompt(depth: int, prompt_file: str | None = None) -> str:
    if prompt_file:
        return Path(prompt_file).read_text(encoding="utf-8")
    words_needed = max(1, int(depth / 1.25))
    para_words = _PARA.split()
    reps = words_needed // len(para_words) + 1
    words = (para_words * reps)[:words_needed]
    return " ".join(words) + "\n\nSummarize the passage above in one sentence:"


def expand_model_shards(model_path: str) -> list[str]:
    """Expand a split GGUF (e.g. *-00001-of-00012.gguf) to all shard paths on disk."""
    m = re.match(r"^(.*-)(\d{5})-of-(\d{5})\.gguf$", model_path)
    if not m:
        return [model_path] if os.path.isfile(model_path) else []
    prefix, _, total = m.groups()
    pattern = f"{prefix}*-of-{total}.gguf"
    shards = sorted(glob.glob(pattern))
    return shards if shards else ([model_path] if os.path.isfile(model_path) else [])


def evict_file_cache(paths: Sequence[str], dry_run: bool = False) -> dict[str, Any]:
    """Unprivileged POSIX_FADV_DONTNEED eviction for model shards (zero root, zero Node 0 impact)."""
    expanded: list[str] = []
    for p in paths:
        if not p:
            continue
        expanded.extend(expand_model_shards(p))
    seen = sorted(set(expanded))
    info: dict[str, Any] = {"files": len(seen), "bytes": 0, "errors": []}
    if dry_run or not hasattr(os, "posix_fadvise"):
        return info
    for fp in seen:
        try:
            st = os.stat(fp)
            info["bytes"] += st.st_size
            fd = os.open(fp, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError as exc:
            info["errors"].append(f"{fp}: {exc}")
    return info


def parse_numactl_free(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in re.finditer(r"node\s+(\d+)\s+free:\s*(\d+)\s*MB", text):
        out[f"node{m.group(1)}_free_mb"] = int(m.group(2))
    return out


def snapshot_numa_free(dry_run: bool = False) -> dict[str, int]:
    if dry_run:
        return {}
    try:
        r = subprocess.run(["numactl", "--hardware"], capture_output=True, text=True, timeout=10)
        return parse_numactl_free(r.stdout)
    except (OSError, subprocess.SubprocessError):
        return {}


def parse_smaps_rollup(text: str) -> dict[str, int]:
    """Parse /proc/<pid>/smaps_rollup fields into kB ints."""
    keys = {"Rss", "Pss", "RssFile", "RssAnon", "RssShmem", "AnonHugePages", "FilePmdMapped",
            "Shared_Clean", "Private_Clean", "Private_Dirty", "Anonymous"}
    out: dict[str, int] = {}
    for ln in text.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s+(\d+)\s+kB", ln)
        if m and m.group(1) in keys:
            out[m.group(1) + "_kb"] = int(m.group(2))
    return out


def read_smaps_rollup(pid: int) -> dict[str, int]:
    try:
        return parse_smaps_rollup(Path(f"/proc/{pid}/smaps_rollup").read_text())
    except OSError:
        return {}


def parse_numa_maps(text: str) -> dict[str, int]:
    nodes: dict[str, int] = {}
    for node_id, pages in re.findall(r"\bN(\d+)=(\d+)", text):
        k = f"N{node_id}"
        nodes[k] = nodes.get(k, 0) + int(pages)
    return nodes


def read_numa_maps(pid: int) -> dict[str, int]:
    try:
        return parse_numa_maps(Path(f"/proc/{pid}/numa_maps").read_text())
    except OSError:
        return {}


def resolve_git_sha(bin_dir: str, dry_run: bool) -> str:
    ident = Path(bin_dir) / "BUILD-IDENTITY.json"
    if ident.is_file():
        try:
            d = json.loads(ident.read_text())
            if d.get("git_sha") or d.get("commit"):
                return str(d.get("git_sha") or d.get("commit"))
        except (OSError, json.JSONDecodeError):
            pass
    if dry_run:
        return "dry-run"
    # Walk up to 3 parents to find git repo for worktree builds
    cur = Path(bin_dir).resolve()
    for parent in [cur, *cur.parents[:3]]:
        if (parent / ".git").exists():
            try:
                r = subprocess.run(["git", "-C", str(parent), "rev-parse", "--short", "HEAD"],
                                   capture_output=True, text=True, timeout=10)
                if r.returncode == 0 and r.stdout.strip():
                    return r.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
            break
    return "unknown"


def parse_bench_json(text: str) -> list[dict[str, Any]]:
    s = text.strip()
    i = s.find("[")
    if i < 0:
        return []
    try:
        data = json.loads(s[i : s.rfind("]") + 1])
    except json.JSONDecodeError:
        return []
    rows: list[dict[str, Any]] = []
    for r in data:
        n_p, n_g = int(r.get("n_prompt", 0)), int(r.get("n_gen", 0))
        rows.append({
            "test": f"pp{n_p}" if n_p and not n_g else f"tg{n_g}",
            "n_prompt": n_p, "n_gen": n_g, "n_depth": int(r.get("n_depth", 0)),
            "tps": float(r["avg_ts"]),
            "stddev_ts": float(r.get("stddev_ts", 0.0)),
            "build_commit": r.get("build_commit"),
        })
    return rows


def mean(xs: Sequence[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def stats(xs: Sequence[float | None]) -> dict[str, Any]:
    vals = [x for x in xs if x is not None]
    m = sum(vals) / len(vals) if vals else None
    sd = statistics.stdev(vals) if len(vals) > 1 else None
    cv = round(100.0 * sd / m, 3) if (sd is not None and m) else None
    return {"mean": m, "stdev": sd, "cv_pct": cv, "n": len(vals)}


def ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den in (None, 0):
        return None
    return round(num / den, 6)


def abba_order(arms: Sequence[str]) -> list[str]:
    return list(arms) + list(reversed(arms))


def base_env(bin_dir: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {"LD_LIBRARY_PATH": bin_dir, "HIP_VISIBLE_DEVICES": "-1"}
    env.update(extra or {})
    return env


def provenance(a: argparse.Namespace, sub: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA, "subcommand": sub,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA, "bin_dir": a.bin_dir, "git_sha": resolve_git_sha(a.bin_dir, a.dry_run),
        "model": a.model, "dry_run": bool(a.dry_run),
    }


def finish(a: argparse.Namespace, doc: dict[str, Any]) -> int:
    if not a.dry_run:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    else:
        print(json.dumps(doc, indent=2))
    return 0 if doc.get("verdict") in ("PASS", "DRY_RUN") else 1


def run_with_proc_sample(
    cmd: list[str],
    env: dict[str, str],
    dry_run: bool,
    *,
    sample_proc: bool = False,
    sample_delay_s: float = 20.0,
    timeout: int = 7200,
) -> dict[str, Any]:
    print("+ " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " " + shlex.join(cmd),
          file=sys.stderr)
    if dry_run:
        return {"stdout": "", "stderr": "", "rc": 0, "wall_s": 0.0, "smaps_rollup": {}, "numa_maps": {}}
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env={**os.environ, **env})
    smaps: dict[str, int] = {}
    nmaps: dict[str, int] = {}
    if sample_proc:
        # Poll until either sample_delay_s elapses or process exits; find child if numactl wrapped
        deadline = t0 + sample_delay_s
        while time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.5)
        if proc.poll() is None:
            target_pid = _descendant_pid(proc.pid) or proc.pid
            smaps = read_smaps_rollup(target_pid)
            nmaps = read_numa_maps(target_pid)
    out, err = proc.communicate(timeout=timeout)
    return {
        "stdout": out, "stderr": err, "rc": proc.returncode,
        "wall_s": round(time.monotonic() - t0, 3),
        "smaps_rollup": smaps, "numa_maps": nmaps,
    }


def _descendant_pid(pid: int) -> int | None:
    """Follow single-child wrapper (numactl/taskset) to actual llama-bench/server PID."""
    cur = pid
    for _ in range(4):
        try:
            kids = Path(f"/proc/{cur}/task/{cur}/children").read_text().split()
            if not kids:
                break
            cur = int(kids[-1])
        except (OSError, ValueError):
            break
    return cur


# ----------------------------------------------------------------------------
# Subcommand 1: POST1129-NUMA-TOPOLOGY sweep
# ----------------------------------------------------------------------------

# placement_name -> (prefix_cmd, llama_bench_extra_args, env_overrides, threads_override)
NUMA_SPECS: dict[str, tuple[list[str], list[str], dict[str, str], int | None]] = {
    "96t_interleave_all_nommap_close": (
        ["taskset", "-c", "0-95", "numactl", "--interleave=all"],
        ["-mmp", "0", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        96,
    ),
    "96t_interleave_all_nommap_dio": (
        ["taskset", "-c", "0-95", "numactl", "--interleave=all"],
        ["-mmp", "0", "-dio", "1", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        96,
    ),
    "96t_interleave_all_mmap_close": (
        ["taskset", "-c", "0-95", "numactl", "--interleave=all"],
        ["-mmp", "1", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        96,
    ),
    "96t_numa_distribute_nommap": (
        ["taskset", "-c", "0-95"],
        ["-mmp", "0", "--numa", "distribute", "-fa", "1"],
        {"OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        96,
    ),
    "96t_local_default_nommap": (
        ["taskset", "-c", "0-95"],
        ["-mmp", "0", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        96,
    ),
    "48t_nodes23_interleave23_close": (
        ["numactl", "--cpunodebind=2,3", "--interleave=2,3"],
        ["-mmp", "0", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        48,
    ),
    "48t_nodes23_interleave_all_close": (
        ["numactl", "--cpunodebind=2,3", "--interleave=all"],
        ["-mmp", "0", "-fa", "1"],
        {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        48,
    ),
    "48t_allnodes_interleave_all_spread": (
        ["taskset", "-c", "0-95", "numactl", "--interleave=all"],
        ["-mmp", "0", "-fa", "1"],
        {"OMP_PROC_BIND": "spread", "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false"},
        48,
    ),
}

CONCURRENT_TOPOLOGIES: dict[str, list[tuple[str, list[str], int]]] = {
    "concurrent_2x48t": [
        ("half01", ["numactl", "--cpunodebind=0,1", "--interleave=0,1"], 48),
        ("half23", ["numactl", "--cpunodebind=2,3", "--interleave=2,3"], 48),
    ],
    "concurrent_4x24t": [
        ("q0", ["numactl", "--cpunodebind=0", "--membind=0"], 24),
        ("q1", ["numactl", "--cpunodebind=1", "--membind=1"], 24),
        ("q2", ["numactl", "--cpunodebind=2", "--membind=2"], 24),
        ("q3", ["numactl", "--cpunodebind=3", "--membind=3"], 24),
    ],
}


def _parse_kv_env(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"expected KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_numa_topology(a: argparse.Namespace) -> int:
    doc = provenance(a, "numa-topology")
    extra_env = {"GGML_IQK": "1", **_parse_kv_env(a.env)}
    if a.evict_paths:
        doc["pre_evict"] = evict_file_cache(a.evict_paths, a.dry_run)
    doc["numa_free_before"] = snapshot_numa_free(a.dry_run)

    single_names = a.placements or list(NUMA_SPECS)
    single_runs: list[dict[str, Any]] = []
    for name in single_names:
        prefix, extra_args, p_env, thr = NUMA_SPECS[name]
        threads = thr or a.threads
        env = base_env(a.bin_dir, {**extra_env, **p_env, "OMP_NUM_THREADS": str(threads)})
        cmd = [
            *prefix, str(Path(a.bin_dir) / "llama-bench"),
            "-m", a.model, "-t", str(threads), "-o", "json", "-r", str(a.reps),
            "-p", str(a.p_prompt), "-n", str(a.n_gen), *extra_args,
        ]
        if a.depth:
            cmd += ["-d", str(a.depth)]
        res = run_with_proc_sample(cmd, env, a.dry_run, sample_proc=a.sample_proc,
                                   sample_delay_s=a.sample_delay)
        rows = parse_bench_json(res["stdout"])
        single_runs.append({
            "placement": name, "threads": threads, "cmd": cmd, "env": env,
            "rc": res["rc"], "wall_s": res["wall_s"],
            "pp_tps": mean([r["tps"] for r in rows if r["test"].startswith("pp")]),
            "tg_tps": mean([r["tps"] for r in rows if r["test"].startswith("tg")]),
            "rows": rows, "smaps_rollup": res["smaps_rollup"], "numa_maps": res["numa_maps"],
        })

    conc_runs: list[dict[str, Any]] = []
    for cname in (a.concurrent or []):
        workers = CONCURRENT_TOPOLOGIES[cname]

        def _launch(w: tuple[str, list[str], int]) -> dict[str, Any]:
            wname, prefix, wthr = w
            wenv = base_env(a.bin_dir, {
                **extra_env,
                "OMP_NUM_THREADS": str(wthr), "OMP_PROC_BIND": "close",
                "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false",
            })
            wcmd = [
                *prefix, str(Path(a.bin_dir) / "llama-bench"),
                "-m", a.model, "-t", str(wthr), "-o", "json", "-r", str(a.reps),
                "-p", str(a.p_prompt), "-n", str(a.n_gen), "-mmp", "0", "-fa", "1",
            ]
            if a.depth:
                wcmd += ["-d", str(a.depth)]
            wres = run_with_proc_sample(wcmd, wenv, a.dry_run)
            wrows = parse_bench_json(wres["stdout"])
            tg = mean([r["tps"] for r in wrows if r["test"].startswith("tg")])
            pp = mean([r["tps"] for r in wrows if r["test"].startswith("pp")])
            return {
                "worker": wname, "threads": wthr, "cmd": wcmd, "rc": wres["rc"],
                "wall_s": wres["wall_s"], "pp_tps": pp, "tg_tps": tg,
                "tpot_ms": round(1000.0 / tg, 3) if tg else None, "rows": wrows,
            }

        with ThreadPoolExecutor(max_workers=len(workers)) as ex:
            wout = list(ex.map(_launch, workers))
        tgs = [w["tg_tps"] for w in wout if w["tg_tps"] is not None]
        pps = [w["pp_tps"] for w in wout if w["pp_tps"] is not None]
        conc_runs.append({
            "topology": cname, "workers": wout,
            "aggregate_tg_tps": round(sum(tgs), 3) if tgs else None,
            "aggregate_pp_tps": round(sum(pps), 3) if pps else None,
            "mean_stream_tg_tps": round(sum(tgs) / len(tgs), 3) if tgs else None,
            "max_stream_tpot_ms": round(max(1000.0 / t for t in tgs), 3) if tgs else None,
        })

    doc["numa_free_after"] = snapshot_numa_free(a.dry_run)
    doc.update(topology="POST1129-NUMA-TOPOLOGY", depth=a.depth, reps=a.reps,
               single_runs=single_runs, concurrent_runs=conc_runs)
    best = max((r for r in single_runs if r["tg_tps"]), key=lambda r: r["tg_tps"], default=None)
    doc["summary"] = {
        "best_single_tg_placement": best["placement"] if best else None,
        "best_single_tg_tps": best["tg_tps"] if best else None,
        "concurrent_agg_tg": {c["topology"]: c["aggregate_tg_tps"] for c in conc_runs},
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if (best or conc_runs) else "FAIL_NO_DATA")
    return finish(a, doc)


# ----------------------------------------------------------------------------
# Subcommand 2: DS41-W8b smaps_rollup proof + depth/KV sweep
# ----------------------------------------------------------------------------


def cmd_ds41_smaps_depth(a: argparse.Namespace) -> int:
    doc = provenance(a, "ds41-smaps-depth")
    doc["numa_free_before"] = snapshot_numa_free(a.dry_run)
    prefix = shlex.split(a.prefix_cmd) if a.prefix_cmd.strip() else []
    common_omp = {
        "GGML_IQK": "1", "GGML_IQK_MXFP4": "1",
        "OMP_NUM_THREADS": str(a.threads), "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false",
    }
    cases: list[tuple[str, str, list[str], dict[str, str]]] = [
        ("mmap_iqk_mxfp4_d0", a.bin_dir, ["-mmp", "1", "-fa", "1", "-p", "512", "-n", "64"], common_omp),
        ("nommap_iqk_mxfp4_d0", a.bin_dir, ["-mmp", "0", "-fa", "1", "-p", "512", "-n", "64"], common_omp),
    ]
    if a.noomp_bin_dir:
        cases.append((
            "mmap_noomp_p100_d0", a.noomp_bin_dir,
            ["-mmp", "1", "-fa", "1", "--poll", "100", "-p", "512", "-n", "64"],
            {"GGML_IQK": "1", "GGML_IQK_MXFP4": "1"},
        ))
    for depth in a.depths:
        for kv in a.kv_types:
            cases.append((
                f"mmap_iqk_mxfp4_d{depth}_{kv}", a.bin_dir,
                ["-mmp", "1", "-fa", "1", "-d", str(depth), "-ctk", kv, "-ctv", kv, "-p", "0", "-n", "32"],
                common_omp,
            ))

    runs: list[dict[str, Any]] = []
    for name, bdir, args_x, env_x in cases:
        env = base_env(bdir, env_x)
        cmd = [*prefix, str(Path(bdir) / "llama-bench"), "-m", a.model, "-t", str(a.threads),
               "-o", "json", "-r", str(a.reps), *args_x]
        res = run_with_proc_sample(cmd, env, a.dry_run, sample_proc=True, sample_delay_s=a.sample_delay)
        rows = parse_bench_json(res["stdout"])
        runs.append({
            "case": name, "bin_dir": bdir, "cmd": cmd, "env": env,
            "rc": res["rc"], "wall_s": res["wall_s"],
            "pp_tps": mean([r["tps"] for r in rows if r["test"].startswith("pp")]),
            "tg_tps": mean([r["tps"] for r in rows if r["test"].startswith("tg")]),
            "smaps_rollup": res["smaps_rollup"], "numa_maps": res["numa_maps"], "rows": rows,
        })

    if a.evict_after:
        doc["post_evict"] = evict_file_cache([a.model], a.dry_run)
    doc["numa_free_after"] = snapshot_numa_free(a.dry_run)
    doc.update(threads=a.threads, prefix_cmd=a.prefix_cmd, runs=runs)
    mmap_run = next((r for r in runs if r["case"] == "mmap_iqk_mxfp4_d0"), None)
    doc["summary"] = {
        "ds41_w8b_mmap_smaps": mmap_run["smaps_rollup"] if mmap_run else {},
        "cases": {r["case"]: {"pp_tps": r["pp_tps"], "tg_tps": r["tg_tps"]} for r in runs},
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if any(r["tg_tps"] for r in runs) else "FAIL_NO_DATA")
    return finish(a, doc)


# ----------------------------------------------------------------------------
# Subcommand 3: Q38FN 125B + MTP D5 llama-server d32k/d64k SPARSE_TOPK ABCCBA
# ----------------------------------------------------------------------------

MTP_TOPK_ARMS: dict[str, dict[str, str]] = {
    "A_base": {"GGML_CPU_FA_SPARSE_TOPK": "0", "GGML_CPU_TOPK_SELECT": "0"},
    "B_topk": {"GGML_CPU_FA_SPARSE_TOPK": "1", "GGML_CPU_TOPK_SELECT": "0"},
    "C_topk_select": {"GGML_CPU_FA_SPARSE_TOPK": "1", "GGML_CPU_TOPK_SELECT": "1"},
}


def parse_server_completion(resp: dict[str, Any]) -> dict[str, Any]:
    timings = resp.get("timings") or {}
    content = str(resp.get("content") or "")
    tg = timings.get("predicted_per_second")
    pp = timings.get("prompt_per_second")
    return {
        "pp_tps": float(pp) if pp is not None else None,
        "tg_tps": float(tg) if tg is not None else None,
        "prompt_n": timings.get("prompt_n"),
        "predicted_n": timings.get("predicted_n"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "tpot_ms": round(1000.0 / float(tg), 3) if tg else None,
        "sha12": sha12(content),
    }


def _wait_health(base_url: str, timeout_s: float = 300.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1.0)
    return False


def _post_completion(base_url: str, prompt: str, n_predict: int, timeout_s: float = 1800.0) -> dict[str, Any]:
    payload = json.dumps({
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
        "seed": 42, "ignore_eos": True, "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/completion", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def cmd_q38fn_mtp_abba(a: argparse.Namespace) -> int:
    doc = provenance(a, "q38fn-mtp-abba")
    prefix = shlex.split(a.prefix_cmd) if a.prefix_cmd.strip() else []
    prompt = make_prompt(a.depth, a.prompt_file)
    order = abba_order(list(MTP_TOPK_ARMS))
    ctx_size = a.depth + a.n_predict + 1024
    runs: list[dict[str, Any]] = []

    for arm in order:
        env = base_env(a.bin_dir, {
            "GGML_IQK": "1", "GGML_FUSED_DECODE_OFF": "1",
            "GGML_NOHUGEPAGE_PROCESS": "1", "LLAMA_MTP_DRAFT_FA_SPLIT_KV": "1",
            "OMP_NUM_THREADS": str(a.threads), "OMP_PROC_BIND": a.omp_bind,
            "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false",
            **MTP_TOPK_ARMS[arm],
        })
        cmd = [
            *prefix, str(Path(a.bin_dir) / "llama-server"),
            "-m", a.model, "-md", a.mtp_model,
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(a.draft_max),
            "--spec-draft-p-min", str(a.draft_p_min),
            "-fa", "on", "-ctk", a.kv_type, "-ctv", a.kv_type, "--no-mmap",
            "-t", str(a.threads), "-c", str(ctx_size), "-b", "2048", "-ub", "512",
            "-np", "1", "--no-webui", "--host", "127.0.0.1", "--port", str(a.port),
        ]
        print("+ " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " " + shlex.join(cmd),
              file=sys.stderr)
        rec: dict[str, Any] = {"arm": arm, "cmd": cmd, "env": env}
        if a.dry_run:
            rec.update(pp_tps=None, tg_tps=None, sha12=None, wall_s=0.0)
        else:
            t0 = time.monotonic()
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    text=True, env={**os.environ, **env})
            try:
                base_url = f"http://127.0.0.1:{a.port}"
                if not _wait_health(base_url, timeout_s=300.0):
                    raise RuntimeError(f"llama-server failed to become healthy on {base_url}")
                resp = _post_completion(base_url, prompt, a.n_predict)
                rec.update(parse_server_completion(resp))
                rec["wall_s"] = round(time.monotonic() - t0, 3)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        runs.append(rec)

    doc.update(depth=a.depth, n_predict=a.n_predict, mtp_model=a.mtp_model,
               draft_max=a.draft_max, kv_type=a.kv_type, threads=a.threads, order=order, arms=runs)
    arm_tg = {k: stats([r["tg_tps"] for r in runs if r["arm"] == k]) for k in MTP_TOPK_ARMS}
    arm_pp = {k: stats([r["pp_tps"] for r in runs if r["arm"] == k]) for k in MTP_TOPK_ARMS}
    shas = {r.get("sha12") for r in runs}
    exact = len(shas) == 1 and None not in shas
    doc["summary"] = {
        "arm_stats_tg": arm_tg, "arm_stats_pp": arm_pp,
        "B_vs_A_tg_ratio": ratio(arm_tg["B_topk"]["mean"], arm_tg["A_base"]["mean"]),
        "C_vs_A_tg_ratio": ratio(arm_tg["C_topk_select"]["mean"], arm_tg["A_base"]["mean"]),
        "C_vs_B_tg_ratio": ratio(arm_tg["C_topk_select"]["mean"], arm_tg["B_topk"]["mean"]),
        "bit_exact_all": exact,
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if exact and arm_tg["A_base"]["mean"] else "FAIL_DRIFT")
    return finish(a, doc)


# ----------------------------------------------------------------------------
# Subcommand 4: WRAP-8 isolated 5-block ABBA (GGML_STATIC_CHUNKS=0|1)
# ----------------------------------------------------------------------------


def cmd_wrap8_abba(a: argparse.Namespace) -> int:
    doc = provenance(a, "wrap8-abba")
    prefix = shlex.split(a.prefix_cmd) if a.prefix_cmd.strip() else []
    blocks: list[dict[str, Any]] = []
    for blk in range(a.blocks):
        blk_runs: list[dict[str, Any]] = []
        for arm in abba_order(["A_off", "B_static1"]):
            env = base_env(a.bin_dir, {
                "GGML_IQK": "1",
                "GGML_STATIC_CHUNKS": "1" if arm == "B_static1" else "0",
                "OMP_NUM_THREADS": str(a.threads), "OMP_PROC_BIND": "close",
                "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "active", "OMP_DYNAMIC": "false",
            })
            cmd = [
                *prefix, str(Path(a.bin_dir) / "llama-bench"),
                "-m", a.model, "-t", str(a.threads), "-o", "json", "-r", "1",
                "-mmp", "0", "-fa", "1", "-p", "512,2048", "-n", "0",
            ]
            res = run_with_proc_sample(cmd, env, a.dry_run)
            rows = parse_bench_json(res["stdout"])
            blk_runs.append({
                "block": blk, "arm": arm, "cmd": cmd, "env": env, "wall_s": res["wall_s"],
                "pp512": mean([r["tps"] for r in rows if r["test"] == "pp512"]),
                "pp2048": mean([r["tps"] for r in rows if r["test"] == "pp2048"]),
                "rows": rows,
            })
        blocks.append({"block": blk, "runs": blk_runs})

    flat = [r for b in blocks for r in b["runs"]]
    s512_a = stats([r["pp512"] for r in flat if r["arm"] == "A_off"])
    s512_b = stats([r["pp512"] for r in flat if r["arm"] == "B_static1"])
    s2048_a = stats([r["pp2048"] for r in flat if r["arm"] == "A_off"])
    s2048_b = stats([r["pp2048"] for r in flat if r["arm"] == "B_static1"])
    doc.update(blocks_n=a.blocks, threads=a.threads, blocks=blocks)
    doc["summary"] = {
        "pp512_A": s512_a, "pp512_B": s512_b, "pp512_ratio": ratio(s512_b["mean"], s512_a["mean"]),
        "pp2048_A": s2048_a, "pp2048_B": s2048_b, "pp2048_ratio": ratio(s2048_b["mean"], s2048_a["mean"]),
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if s512_a["mean"] else "FAIL_NO_DATA")
    return finish(a, doc)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _common(p: argparse.ArgumentParser, *, default_model: str = DEFAULT_Q38_MODEL) -> None:
    p.add_argument("--bin-dir", required=True)
    p.add_argument("--model", default=default_model)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="sub", required=True)

    p = sub.add_parser("numa-topology", help="POST1129-NUMA-TOPOLOGY single + concurrent sweep")
    _common(p)
    p.add_argument("--placements", nargs="*", choices=list(NUMA_SPECS))
    p.add_argument("--concurrent", nargs="*", choices=list(CONCURRENT_TOPOLOGIES))
    p.add_argument("--p-prompt", type=int, default=512)
    p.add_argument("--n-gen", type=int, default=64)
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env overrides")
    p.add_argument("--evict-paths", nargs="*", default=[], help="Model shards to POSIX_FADV_DONTNEED before sweep")
    p.add_argument("--sample-proc", action="store_true")
    p.add_argument("--sample-delay", type=float, default=15.0)
    p.set_defaults(fn=cmd_numa_topology)

    p = sub.add_parser("ds41-smaps-depth", help="DS41-W8b smaps_rollup proof + depth/KV sweep")
    _common(p, default_model=DEFAULT_DS41_MODEL)
    p.add_argument("--prefix-cmd", default="taskset -c 0-95 numactl --interleave=all")
    p.add_argument("--noomp-bin-dir")
    p.add_argument("--depths", nargs="*", type=int, default=[8192, 32768])
    p.add_argument("--kv-types", nargs="*", choices=["f16", "q8_0"], default=["f16", "q8_0"])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--sample-delay", type=float, default=20.0)
    p.add_argument("--evict-after", action="store_true")
    p.set_defaults(fn=cmd_ds41_smaps_depth)

    p = sub.add_parser("q38fn-mtp-abba", help="Q38FN + MTP D5 llama-server d32k/d64k ABCCBA")
    _common(p)
    p.add_argument("--mtp-model", default=DEFAULT_Q38_MTP)
    p.add_argument("--prefix-cmd", default="numactl --cpunodebind=2,3 --interleave=2,3")
    p.add_argument("--omp-bind", choices=["close", "spread"], default="close")
    p.add_argument("--depth", type=int, default=32768)
    p.add_argument("--n-predict", type=int, default=64)
    p.add_argument("--draft-max", type=int, default=5)
    p.add_argument("--draft-p-min", type=float, default=0.5)
    p.add_argument("--kv-type", choices=["f16", "q8_0"], default="f16")
    p.add_argument("--port", type=int, default=18455)
    p.add_argument("--prompt-file")
    p.set_defaults(fn=cmd_q38fn_mtp_abba)

    p = sub.add_parser("wrap8-abba", help="WRAP-8 5-block ABBA GGML_STATIC_CHUNKS=0|1")
    _common(p)
    p.add_argument("--prefix-cmd", default="numactl --cpunodebind=2,3 --interleave=2,3")
    p.add_argument("--blocks", type=int, default=5)
    p.set_defaults(fn=cmd_wrap8_abba)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
