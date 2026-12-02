#!/usr/bin/env python3
"""S2 CPU bandwidth campaign: paired-ABBA benchmark + bit-exactness harness (E22).

Subcommands: lsa-iqk-abba, q38fn-sparse-abba, q38fn-depth-topk-abba, q8-gemv-abba,
numa-sweep, ds41-bw-sweep.
Pure stdlib. ``--dry-run`` prints planned command lines + JSON skeleton and never
executes a binary. Output JSON always carries full provenance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

SCHEMA = "epyc.s2.cpu_bw_campaign.v1"
ERA = "E22-cpu-membw-ddr5-5600-20261129"
DEFAULT_BIN_DIR = "/mnt/raid0/llm/llama.cpp/build/bin"
DEFAULT_NUMACTL = "--cpunodebind=2,3 --interleave=2,3"
ENGAGEMENT_MARKERS = ("LSA-CPU:", "[GGML_CPU_FA_SPARSE_TOPK]")

_PARA = (
    "The memory subsystem of a modern server processor is organised into channels, "
    "ranks and banks, and sustained bandwidth depends on how evenly requests are "
    "spread across them. A decoder-only transformer streams its weights and its "
    "key-value cache from memory for every generated token, so throughput at long "
    "context is governed by bytes moved rather than arithmetic performed. "
)

# ----------------------------------------------------------------------------
# Prompt generation
# ----------------------------------------------------------------------------


def make_prompt(depth: int, prompt_file: str | None = None) -> str:
    """Deterministic prompt of roughly ``depth`` tokens (~1.25 tokens / word)."""
    if prompt_file:
        return Path(prompt_file).read_text(encoding="utf-8")
    words_needed = max(1, int(depth / 1.25))
    para_words = _PARA.split()
    reps = words_needed // len(para_words) + 1
    words = (para_words * reps)[:words_needed]
    return " ".join(words) + "\n\nSummarize the passage above in one sentence:"


# ----------------------------------------------------------------------------
# Parsers
# ----------------------------------------------------------------------------

_PP_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second"
)
_TG_RE = re.compile(
    r"(?<!prompt )\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([\d.]+)\s*tokens per second"
)
_LOAD_RE = re.compile(r"load time\s*=\s*([\d.]+)\s*ms")


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def parse_completion_output(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse llama-completion timing lines (stderr+stdout) and hash generated text."""
    blob = stderr + "\n" + stdout
    out: dict[str, Any] = {
        "pp_tps": None, "tg_tps": None, "prompt_n": None, "gen_n": None,
        "load_ms": None, "sha12": sha12(stdout), "engagement": [],
    }
    m = _PP_RE.search(blob)
    if m:
        out["prompt_n"] = int(m.group(2))
        out["pp_tps"] = float(m.group(3))
    m = _TG_RE.search(blob)
    if m:
        out["gen_n"] = int(m.group(2))
        out["tg_tps"] = float(m.group(3))
    m = _LOAD_RE.search(blob)
    if m:
        out["load_ms"] = float(m.group(1))
    out["engagement"] = [
        ln.strip() for ln in blob.splitlines() if any(k in ln for k in ENGAGEMENT_MARKERS)
    ][:8]
    return out


def parse_bench_output(text: str) -> list[dict[str, Any]]:
    """Parse llama-bench ``-o json`` or markdown into [{test, n_prompt, n_gen, n_depth, tps}]."""
    rows: list[dict[str, Any]] = []
    s = text.strip()
    i = s.find("[")
    if i >= 0 and s[i:].lstrip("[").lstrip().startswith("{"):
        try:
            data = json.loads(s[i : s.rfind("]") + 1])
        except json.JSONDecodeError:
            data = []
        for r in data:
            n_p, n_g = int(r.get("n_prompt", 0)), int(r.get("n_gen", 0))
            rows.append({
                "test": f"pp{n_p}" if n_p and not n_g else f"tg{n_g}",
                "n_prompt": n_p, "n_gen": n_g, "n_depth": int(r.get("n_depth", 0)),
                "tps": float(r["avg_ts"]),
            })
        return rows
    for ln in text.splitlines():
        if not ln.startswith("|") or "test" in ln.split("|")[-3:-2] or "---" in ln:
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        m = re.match(r"^(pp|tg)(\d+)(?:\s*@\s*d(\d+))?$", cells[-2])
        mt = re.match(r"^([\d.]+)", cells[-1])
        if not (m and mt):
            continue
        n = int(m.group(2))
        rows.append({
            "test": m.group(1) + m.group(2),
            "n_prompt": n if m.group(1) == "pp" else 0,
            "n_gen": n if m.group(1) == "tg" else 0,
            "n_depth": int(m.group(3) or 0), "tps": float(mt.group(1)),
        })
    return rows


# ----------------------------------------------------------------------------
# Math / verdicts
# ----------------------------------------------------------------------------


def abba_order(arms: Sequence[str]) -> list[str]:
    """Balanced order: 2 arms -> ABBA; 3 arms -> ABCCBA."""
    return list(arms) + list(reversed(arms))


def mean(xs: Sequence[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den in (None, 0):
        return None
    return round(num / den, 6)


def arm_mean(runs: Sequence[dict[str, Any]], arm: str, key: str) -> float | None:
    return mean([r.get(key) for r in runs if r["arm"] == arm])


def bit_exact(runs: Sequence[dict[str, Any]], arm_a: str, arm_b: str) -> bool:
    """True iff every sha12 across both arms is identical (and present)."""
    shas = {r.get("sha12") for r in runs if r["arm"] in (arm_a, arm_b)}
    return len(shas) == 1 and None not in shas


def verdict_for(exact: bool) -> str:
    return "PASS" if exact else "FAIL_DRIFT"


# ----------------------------------------------------------------------------
# Command construction
# ----------------------------------------------------------------------------


def base_env(bin_dir: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {"LD_LIBRARY_PATH": bin_dir, "HIP_VISIBLE_DEVICES": "-1"}
    env.update(extra or {})
    return env


def numactl_prefix(numactl_args: str) -> list[str]:
    return ["numactl", *shlex.split(numactl_args)] if numactl_args.strip() else []


def completion_cmd(a: argparse.Namespace, prompt_path: str, *, iqk: bool | None = None,
                   extra_args: Sequence[str] = ()) -> list[str]:
    cmd = numactl_prefix(a.numactl_args) + [
        str(Path(a.bin_dir) / "llama-completion"), "-m", a.model,
        "-f", prompt_path, "-n", str(a.n_predict), "-t", str(a.threads),
        "-c", str(a.depth + a.n_predict + 256), "--temp", "0", "--seed", "42",
        "-fa", "on", "--no-display-prompt", "-no-cnv",
    ]
    if not getattr(a, "mmap", False):
        cmd += ["--no-mmap"]
    if iqk is not None:
        cmd += ["--cpu-iqk-fa", "on" if iqk else "off"]
    if getattr(a, "kv_type", None):
        cmd += ["-ctk", a.kv_type, "-ctv", a.kv_type]
    if getattr(a, "mtp_model", None):
        cmd += ["-md", a.mtp_model, "--draft-max", str(a.draft_max)]
    return cmd + list(extra_args)


def bench_cmd(a: argparse.Namespace, *, tests: Sequence[str], depth: int = 0,
              threads: int | None = None, reps: int | None = None,
              extra_args: Sequence[str] = ()) -> list[str]:
    pp = [t[2:] for t in tests if t.startswith("pp")]
    tg = [t[2:] for t in tests if t.startswith("tg")]
    cmd = numactl_prefix(a.numactl_args) + [
        str(Path(a.bin_dir) / "llama-bench"), "-m", a.model,
        "-t", str(threads or a.threads), "-o", "json", "-r", str(reps or a.reps),
        "-p", ",".join(pp) if pp else "0", "-n", ",".join(tg) if tg else "0",
    ]
    if not getattr(a, "mmap", False):
        cmd += ["-mmp", "0"]
    if depth:
        cmd += ["-d", str(depth)]
    return cmd + list(extra_args)


# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------


def git_sha(bin_dir: str, dry_run: bool) -> str:
    ident = Path(bin_dir) / "BUILD-IDENTITY.json"
    if ident.is_file():
        try:
            d = json.loads(ident.read_text())
            return str(d.get("git_sha") or d.get("commit") or "unknown")
        except (OSError, json.JSONDecodeError):
            pass
    if dry_run:
        return "dry-run"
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
    try:
        r = subprocess.run([str(Path(bin_dir) / "llama-bench"), "--version"],
                           capture_output=True, text=True, timeout=30,
                           env={**os.environ, **base_env(bin_dir)})
        m = re.search(r"\(([0-9a-f]{7,40})\)|version:\s*\d+\s*\(([0-9a-f]+)\)", r.stdout + r.stderr)
        if m:
            return m.group(1) or m.group(2)
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def run_cmd(cmd: list[str], env: dict[str, str], dry_run: bool, timeout: int = 7200
            ) -> tuple[str, str, float]:
    print("+ " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " "
          + shlex.join(cmd), file=sys.stderr)
    if dry_run:
        return "", "", 0.0
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **env})
    return r.stdout, r.stderr, time.monotonic() - t0


def provenance(a: argparse.Namespace, sub: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA, "subcommand": sub,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA, "bin_dir": a.bin_dir, "git_sha": git_sha(a.bin_dir, a.dry_run),
        "model": a.model, "threads": a.threads, "numactl_args": a.numactl_args,
        "dry_run": bool(a.dry_run),
    }


def completion_run(a, arm: str, env_extra: dict[str, str], prompt_path: str,
                   iqk: bool | None, extra_args: Sequence[str] = ()) -> dict[str, Any]:
    cmd = completion_cmd(a, prompt_path, iqk=iqk, extra_args=extra_args)
    env = base_env(a.bin_dir, env_extra)
    out, err, wall = run_cmd(cmd, env, a.dry_run)
    rec: dict[str, Any] = {"arm": arm, "cmd": cmd, "env": env, "wall_s": round(wall, 3)}
    rec.update(parse_completion_output(out, err))
    return rec


def write_prompt(a) -> str:
    p = Path(a.out).with_suffix(".prompt.txt")
    if not a.dry_run:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(make_prompt(a.depth, a.prompt_file), encoding="utf-8")
    return str(p)


def finish(a, doc: dict[str, Any]) -> int:
    if not a.dry_run:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    else:
        print(json.dumps(doc, indent=2))
    return 0 if doc.get("verdict") in ("PASS", "DRY_RUN") else 1


# ----------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------

LSA_ARMS = {
    "A_iqk_only": (True, "0"),
    "B_lsa_no_iqk": (False, "1"),
    "C_lsa_native_iqk": (True, "1"),
}


def cmd_lsa_iqk_abba(a) -> int:
    doc = provenance(a, "lsa-iqk-abba")
    pp = write_prompt(a)
    runs = []
    for arm in abba_order(list(LSA_ARMS)):
        iqk, lsa = LSA_ARMS[arm]
        env = {"LLAMA_LSA_CPU": lsa}
        if lsa == "1":
            env["LLAMA_LSA_CPU_MAP"] = a.map
        runs.append(completion_run(a, arm, env, pp, iqk))
    doc.update(depth=a.depth, n_predict=a.n_predict, map=a.map, arms=runs)
    tg = lambda k: arm_mean(runs, k, "tg_tps")  # noqa: E731
    ppm = lambda k: arm_mean(runs, k, "pp_tps")  # noqa: E731
    exact = bit_exact(runs, "B_lsa_no_iqk", "C_lsa_native_iqk")
    doc["summary"] = {
        "C_vs_A_tg_ratio": ratio(tg("C_lsa_native_iqk"), tg("A_iqk_only")),
        "C_vs_B_pp_ratio": ratio(ppm("C_lsa_native_iqk"), ppm("B_lsa_no_iqk")),
        "C_vs_B_tg_ratio": ratio(tg("C_lsa_native_iqk"), tg("B_lsa_no_iqk")),
        "bit_exact_BC": exact,
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else verdict_for(exact)
    return finish(a, doc)


def cmd_q38fn_sparse_abba(a) -> int:
    doc = provenance(a, "q38fn-sparse-abba")
    pp = write_prompt(a)
    runs = []
    for arm in abba_order(["A_topk0", "B_topk1"]):
        env = {"GGML_CPU_FA_SPARSE_TOPK": "1" if arm == "B_topk1" else "0"}
        runs.append(completion_run(a, arm, env, pp, True))
    doc.update(depth=a.depth, kv_type=a.kv_type, mtp_model=a.mtp_model,
               draft_max=a.draft_max if a.mtp_model else None, arms=runs)
    exact = bit_exact(runs, "A_topk0", "B_topk1")
    doc["summary"] = {
        "B_vs_A_tg_ratio": ratio(arm_mean(runs, "B_topk1", "tg_tps"), arm_mean(runs, "A_topk0", "tg_tps")),
        "B_vs_A_pp_ratio": ratio(arm_mean(runs, "B_topk1", "pp_tps"), arm_mean(runs, "A_topk0", "pp_tps")),
        "bit_exact_AB": exact,
        "engaged_B": any(r["engagement"] for r in runs if r["arm"] == "B_topk1"),
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else verdict_for(exact)
    return finish(a, doc)


def cmd_q8_gemv_abba(a) -> int:
    doc = provenance(a, "q8-gemv-abba")
    tests = ["tg64", "pp512"]
    runs: list[dict[str, Any]] = []
    parity: list[dict[str, Any]] = []
    pp = write_prompt(a) if a.parity else None
    for arm in abba_order(["A_zmm0", "B_zmm1"]):
        env = base_env(a.bin_dir, {"GGML_CPU_Q8_0_4ROW_ZMM": "1" if arm == "B_zmm1" else "0"})
        cmd = bench_cmd(a, tests=tests, depth=a.depth)
        out, _, wall = run_cmd(cmd, env, a.dry_run)
        runs.append({"arm": arm, "cmd": cmd, "env": env, "wall_s": round(wall, 3),
                     "rows": parse_bench_output(out)})
        if a.parity:
            parity.append(completion_run(a, arm, {"GGML_CPU_Q8_0_4ROW_ZMM": env["GGML_CPU_Q8_0_4ROW_ZMM"]},
                                         pp, True))
    doc.update(depth=a.depth, tests=tests, arms=runs, parity_runs=parity)

    def tps(arm: str, test: str) -> float | None:
        return mean([r["tps"] for x in runs if x["arm"] == arm for r in x["rows"] if r["test"] == test])

    doc["summary"] = {f"{t}_speedup": ratio(tps("B_zmm1", t), tps("A_zmm0", t)) for t in tests}
    exact = bit_exact(parity, "A_zmm0", "B_zmm1") if a.parity else True
    doc["summary"]["bit_exact_AB"] = exact if a.parity else None
    doc["verdict"] = "DRY_RUN" if a.dry_run else verdict_for(exact)
    return finish(a, doc)


def arm_stats(values: Sequence[float | None]) -> dict[str, Any]:
    """mean / sample stdev (None if n<2) / n over non-None values."""
    xs = [v for v in values if v is not None]
    return {"mean": mean(xs), "stdev": statistics.stdev(xs) if len(xs) > 1 else None, "n": len(xs)}


def bench_tps(rows: Sequence[dict[str, Any]], prefix: str) -> float | None:
    return mean([r["tps"] for r in rows if r["test"].startswith(prefix)])


DEPTH_TOPK_ARMS = {
    "A_base": {"GGML_IQK": "1", "GGML_CPU_FA_SPARSE_TOPK": "0", "GGML_CPU_TOPK_SELECT": "0"},
    "B_topk": {"GGML_IQK": "1", "GGML_CPU_FA_SPARSE_TOPK": "1", "GGML_CPU_TOPK_SELECT": "0"},
    "C_topk_select": {"GGML_IQK": "1", "GGML_CPU_FA_SPARSE_TOPK": "1", "GGML_CPU_TOPK_SELECT": "1"},
}


def cmd_q38fn_depth_topk_abba(a) -> int:
    doc = provenance(a, "q38fn-depth-topk-abba")
    order = abba_order(list(DEPTH_TOPK_ARMS))
    tests = [f"tg{a.n_predict}"]
    kv = ["-ctk", a.kv_type, "-ctv", a.kv_type]
    runs: list[dict[str, Any]] = []
    for _ in range(a.reps):
        for arm in order:
            env = base_env(a.bin_dir, DEPTH_TOPK_ARMS[arm])
            cmd = bench_cmd(a, tests=tests, depth=a.depth, reps=1, extra_args=["-fa", "1", *kv])
            out, _, wall = run_cmd(cmd, env, a.dry_run)
            rows = parse_bench_output(out)
            runs.append({"arm": arm, "cmd": cmd, "env": env, "wall_s": round(wall, 3),
                         "rows": rows, "tg_tps": bench_tps(rows, "tg")})
    parity: list[dict[str, Any]] = []
    if a.parity:
        pp = write_prompt(a)
        for arm in DEPTH_TOPK_ARMS:
            parity.append(completion_run(a, arm, DEPTH_TOPK_ARMS[arm], pp, True, ["--ignore-eos"]))
    doc.update(depth=a.depth, kv_type=a.kv_type, n_predict=a.n_predict, reps=a.reps,
               order=order, arms=runs, parity_runs=parity)
    stats = {arm: arm_stats([r["tg_tps"] for r in runs if r["arm"] == arm]) for arm in DEPTH_TOPK_ARMS}
    mm = {k: v["mean"] for k, v in stats.items()}
    summary: dict[str, Any] = {
        "arm_stats_tg": stats,
        "B_vs_A_tg_ratio": ratio(mm["B_topk"], mm["A_base"]),
        "C_vs_A_tg_ratio": ratio(mm["C_topk_select"], mm["A_base"]),
        "C_vs_B_tg_ratio": ratio(mm["C_topk_select"], mm["B_topk"]),
    }
    parity_ok = None
    if a.parity:
        shas = {r.get("sha12") for r in parity}
        parity_ok = len(shas) == 1 and None not in shas
        summary["parity_sha12"] = {r["arm"]: r.get("sha12") for r in parity}
    summary["parity_ok"] = parity_ok
    doc["summary"] = summary
    if a.dry_run:
        doc["verdict"] = "DRY_RUN"
    elif parity_ok is False:
        doc["verdict"] = "FAIL_DRIFT"
    else:
        doc["verdict"] = "PASS" if mm["A_base"] else "FAIL_NO_DATA"
    return finish(a, doc)


DS41_CONFIGS: dict[str, dict[str, str]] = {
    "bare": {"GGML_IQK": "0"},
    "iqk_mxfp4": {"GGML_IQK": "1", "GGML_IQK_MXFP4": "1"},
    "iqk_mxfp4_hcfuse": {"GGML_IQK": "1", "GGML_IQK_MXFP4": "1", "GGML_CPU_HC_FUSE": "1"},
    "iqk_mxfp4_priv": {"GGML_IQK": "1", "GGML_IQK_MXFP4": "1", "GGML_IQK_PRIV_MAX_ELEMS": "4096"},
    "iqk_mxfp4_all": {"GGML_IQK": "1", "GGML_IQK_MXFP4": "1", "GGML_CPU_HC_FUSE": "1",
                      "GGML_IQK_PRIV_MAX_ELEMS": "4096"},
}
DS41_DEFAULT_CONFIGS = "iqk_mxfp4,iqk_mxfp4_hcfuse,iqk_mxfp4_all"
_MAXRSS_RE = re.compile(r"MAXRSS_KB=(\d+)")
TIME_BIN = "/usr/bin/time"


def parse_maxrss_kb(stderr: str) -> int | None:
    mt = _MAXRSS_RE.search(stderr)
    return int(mt.group(1)) if mt else None


def parse_configs(spec: str) -> list[str]:
    names = [c.strip() for c in spec.split(",") if c.strip()]
    bad = [c for c in names if c not in DS41_CONFIGS]
    if bad or not names:
        raise argparse.ArgumentTypeError(
            f"invalid --configs {bad or spec!r}; choose from {','.join(DS41_CONFIGS)}")
    return names


def cmd_ds41_bw_sweep(a) -> int:
    doc = provenance(a, "ds41-bw-sweep")
    configs = a.configs
    use_time = os.path.exists(TIME_BIN)
    runs: list[dict[str, Any]] = []
    for _ in range(a.reps):
        for name in configs:
            env = base_env(a.bin_dir, DS41_CONFIGS[name])
            cmd = bench_cmd(a, tests=[f"pp{a.p_prompt}", f"tg{a.n_gen}"], depth=a.depth, reps=1)
            if use_time:
                cmd = [TIME_BIN, "-f", "MAXRSS_KB=%M", *cmd]
            out, err, wall = run_cmd(cmd, env, a.dry_run)
            rows = parse_bench_output(out)
            runs.append({
                "config": name, "cmd": cmd, "env": env, "elapsed_s": round(wall, 3),
                "maxrss_kb": parse_maxrss_kb(err) if use_time else None,
                "pp_tps": bench_tps(rows, "pp"), "tg_tps": bench_tps(rows, "tg"), "rows": rows,
            })
    doc.update(configs=configs, depth=a.depth, p_prompt=a.p_prompt, n_gen=a.n_gen,
               reps=a.reps, runs=runs)
    per = {n: {k: mean([r[k] for r in runs if r["config"] == n])
               for k in ("pp_tps", "tg_tps", "elapsed_s", "maxrss_kb")} for n in configs}
    base = per[configs[0]]
    doc["summary"] = {
        "per_config": per, "baseline": configs[0],
        "ratios_vs_first": {n: {f"{k}_ratio": ratio(v[k], base[k]) for k in v} for n, v in per.items()},
    }
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if base["tg_tps"] else "FAIL_NO_DATA")
    return finish(a, doc)


# name -> (numactl args or None to use none, extra llama-bench args, env)
NUMA_PLACEMENTS: dict[str, tuple[str, list[str], dict[str, str]]] = {
    "interleave_all_nommap": ("--interleave=all", ["-mmp", "0", "-fa", "1"], {"GGML_IQK": "1"}),
    "interleave_all_mmap": ("--interleave=all", ["-mmp", "1", "-fa", "1"], {"GGML_IQK": "1"}),
    "local_firsttouch_nommap": ("", ["-mmp", "0", "-fa", "1"], {"GGML_IQK": "1"}),
    "numa_distribute_nommap": ("", ["-mmp", "0", "--numa", "distribute", "-fa", "1"], {"GGML_IQK": "1"}),
    "interleave_23_nommap": ("--interleave=2,3", ["-mmp", "0", "-fa", "1"], {"GGML_IQK": "1"}),
    "membind_23_nommap": ("--membind=2,3", ["-mmp", "0", "-fa", "1"], {"GGML_IQK": "1"}),
}


def numa_maps_summary(pid: int) -> dict[str, int]:
    nodes: dict[str, int] = {}
    try:
        text = Path(f"/proc/{pid}/numa_maps").read_text()
    except OSError:
        return nodes
    for tok in re.findall(r"\bN(\d+)=(\d+)", text):
        nodes[f"N{tok[0]}"] = nodes.get(f"N{tok[0]}", 0) + int(tok[1])
    return nodes


def cmd_numa_sweep(a) -> int:
    doc = provenance(a, "numa-sweep")
    names = a.placements or list(NUMA_PLACEMENTS)
    results = []
    for name in names:
        numa, extra, env_x = NUMA_PLACEMENTS[name]
        cmd = numactl_prefix(numa) + [
            str(Path(a.bin_dir) / "llama-bench"), "-m", a.model, "-t", str(a.threads),
            "-o", "json", "-r", str(a.reps), "-p", "512", "-n", "64", *extra,
        ]
        env = base_env(a.bin_dir, env_x)
        rec: dict[str, Any] = {"placement": name, "cmd": cmd, "env": env}
        if a.dry_run:
            run_cmd(cmd, env, True)
            rec.update(rows=[], tg_tps=None, pp_tps=None, load_s=None)
        else:
            t0 = time.monotonic()
            print("+ " + shlex.join(cmd), file=sys.stderr)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, env={**os.environ, **env})
            if a.numa_maps:
                time.sleep(a.numa_maps_delay)
                rec["numa_maps"] = numa_maps_summary(proc.pid)
            out, _ = proc.communicate()
            rec["wall_s"] = round(time.monotonic() - t0, 3)
            rows = parse_bench_output(out)
            rec["rows"] = rows
            rec["pp_tps"] = mean([r["tps"] for r in rows if r["test"] == "pp512"])
            rec["tg_tps"] = mean([r["tps"] for r in rows if r["test"] == "tg64"])
            rec["load_s"] = None
        results.append(rec)
    doc.update(topology="POST1129-NUMA-TOPOLOGY", placements=results)
    best = max((r for r in results if r.get("tg_tps")), key=lambda r: r["tg_tps"], default=None)
    doc["summary"] = {"best_tg_placement": best["placement"] if best else None}
    doc["verdict"] = "DRY_RUN" if a.dry_run else ("PASS" if best else "FAIL_NO_DATA")
    return finish(a, doc)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _common(p: argparse.ArgumentParser, *, depth: int = 32768) -> None:
    p.add_argument("--model", required=True)
    p.add_argument("--bin-dir", default=DEFAULT_BIN_DIR)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--numactl-args", default=DEFAULT_NUMACTL)
    p.add_argument("--depth", type=int, default=depth)
    p.add_argument("--n-predict", type=int, default=64)
    p.add_argument("--prompt-file")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--mmap", action="store_true", help="keep mmap enabled (default passes --no-mmap / -mmp 0)")
    p.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="sub", required=True)

    p = sub.add_parser("lsa-iqk-abba", help="35B-A3B LSA x IQK-FA ABBA/ABCCBA")
    _common(p)
    p.add_argument("--map", required=True)
    p.add_argument("--mode", choices=["completion", "bench"], default="completion")
    p.set_defaults(fn=cmd_lsa_iqk_abba)

    p = sub.add_parser("q38fn-sparse-abba", help="Q38FN 125B sparse top-k ABBA")
    _common(p)
    p.add_argument("--kv-type", choices=["f16", "q8_0"], default="f16")
    p.add_argument("--mtp-model")
    p.add_argument("--draft-max", type=int, default=5)
    p.set_defaults(fn=cmd_q38fn_sparse_abba)

    p = sub.add_parser("q38fn-depth-topk-abba", help="Q38FN depth top-k/select ABCCBA")
    _common(p)
    p.set_defaults(reps=3, n_predict=32)
    p.add_argument("--kv-type", choices=["f16", "q8_0"], default="f16")
    p.add_argument("--parity", action="store_true", help="llama-completion sha12 parity across A/B/C")
    p.set_defaults(fn=cmd_q38fn_depth_topk_abba)

    p = sub.add_parser("q8-gemv-abba", help="Q8_0 4-row ZMM GEMV ABBA")
    _common(p, depth=0)
    p.add_argument("--parity", action="store_true", help="also run llama-completion for sha12 parity")
    p.set_defaults(fn=cmd_q8_gemv_abba)

    p = sub.add_parser("numa-sweep", help="POST1129 NUMA placement comparison")
    _common(p)
    p.add_argument("--placements", nargs="*", choices=list(NUMA_PLACEMENTS))
    p.add_argument("--numa-maps", action="store_true")
    p.add_argument("--numa-maps-delay", type=float, default=30.0)
    p.set_defaults(fn=cmd_numa_sweep)

    p = sub.add_parser("ds41-bw-sweep", help="DS41 MXFP4 IQK/HC-fuse llama-bench sweep")
    _common(p, depth=0)
    p.set_defaults(reps=3, fn=cmd_ds41_bw_sweep)
    p.add_argument("--configs", type=parse_configs, default=parse_configs(DS41_DEFAULT_CONFIGS),
                   help="comma list of: " + ",".join(DS41_CONFIGS))
    p.add_argument("--p-prompt", type=int, default=512)
    p.add_argument("--n-gen", type=int, default=64)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
