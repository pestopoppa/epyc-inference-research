#!/usr/bin/env python3
"""Pure-CPU showcase np x ctx matrix collector & amd-ai-lab catalog updater.

Zero-skip, monotonic-prefix collector for the four Pure-CPU LLM showcase cards
(cpu-qwen36-35b-a3b, cpu-qwen38-flash-next, cpu-qwen3-vl-30b,
cpu-deepseek-v41-flash) on the production v11 CPU llama-server
(32a68f07a, b10944).

Invariants
----------
* Two serving modes (ModelSpec.serving_mode, CLI --serving-mode):
  - single-server: one llama-server load per model, -np N slots (DS41F: 468
    GiB MLA, --no-kv-unified).
  - multi-instance: v11 iqk_flash_attn (iqk_flash_attn.cpp:242 needs
    neq1==1 && neq3==1) collapses 6.5-15x for np>1 at d32k+, so each np group
    launches np NUMA-pinned np=1 servers (instance_placements) on ports
    port..port+np-1 and measures them simultaneously.
* Every (np, depth) cell is checkpointed to the receipt JSON right after it is
  measured; reruns resume and skip valid cells (and whole np groups).
* Each slot i owns a deterministic segment chain; body(i, Short) is a strict
  string prefix of body(i, d32k) ⊂ body(i, d64k) ⊂ body(i, d128k).  Prefix
  lengths are calibrated exactly against the live server's /tokenize.
* Concurrency cells pre-warm every needed slot monotonically to the target
  depth (id_slot pinned, cache_prompt=true, n_predict=1) and then fire all np
  SSE streams simultaneously; steady-state sum tok/s is measured only on the
  window where *all* streams are decoding (min(t_last) - max(t_first)).
* Quality gate: overlap_s >= 2.0 and overlap_toks >= 100 (one retry at 2x
  n_predict); for depth >= 32k the mean cache_n must be >= 0.85 * depth
  (warning otherwise - usually a GDN checkpoint fallback).
* --sync-catalog refuses partial receipts (validate_receipt_complete).

Usage
-----
  collect_cpu_showcase_matrix.py --model cpu-qwen36-35b-a3b [--tier 48t]
      [--wait-for-clear] [--sync-catalog]
  collect_cpu_showcase_matrix.py --sync-only --model cpu-qwen3-vl-30b
"""

from __future__ import annotations

import argparse
import datetime as _dt
import http.client
import json
import os
import random
import signal
import subprocess
import sys
import math
import statistics
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[2]
BINARY = Path("/mnt/raid0/llm/kernels/production/cpu/llama-server")
BINARY_COMMIT = "32a68f07a"
BINARY_BUILD = "b10944"
CATALOG_PATH = Path("/mnt/raid0/llm/epyc-web/data/catalog.json")
CATALOG_MIRROR = Path("/workspace/dashboard/static/amd-ai-lab/data/catalog.json")
CATALOG_SCHEMA = "amd-ai-lab.catalog.v2"
DEFAULT_RECEIPT_DIR = REPO_ROOT / "data" / "cpu-showcase-matrix"
RECEIPT_SCHEMA = "cpu-showcase-matrix.v1"

SINGLE_SERVER = "single-server"
MULTI_INSTANCE = "multi-instance"
SERVING_MODES = (MULTI_INSTANCE, SINGLE_SERVER)
INSTANCE_CTX = 135168  # 132k: d128k body + GEN_SUFFIX + retry n_predict headroom
CORES_PER_NODE = 24

DEPTHS: tuple[tuple[str, int], ...] = (
    ("Short", 1024),
    ("d32k", 32768),
    ("d64k", 65536),
    ("d128k", 131072),
)
COLUMNS = [label for label, _ in DEPTHS]
ROW_AXIS = "Concurrency (np)"
ROW_AXIS_MULTI = "Concurrency (np · NUMA)"
# Compact multi-instance placement tags per tier (rows always start 'np=<N>'
# so epyc-web app.js parseNpFromRowLabel() works natively).
_MULTI_TAGS = {
    "48t": {1: "2-node", 2: "NUMA-local", 4: "NUMA-local", 8: "NUMA-local"},
    "96t": {1: "full", 2: "halves", 4: "quad-local", 8: "quad-local"},
    "24t": {1: "local", 2: "local", 4: "local", 8: "local"},
}
PREFILL_SUBS = {"Short": "Short (1k)", "d32k": "32k ctx", "d64k": "64k ctx", "d128k": "128k ctx"}
COL_AXIS = "Active Context Depth"
PREVIEW_DEPTH = "d32k"

MIN_OVERLAP_S = 2.0
MIN_OVERLAP_TOKS = 100
CACHE_HIT_MIN_RATIO = 0.85
CACHE_CHECK_MIN_DEPTH = 32768
NP1_N_PREDICT = 96
DEFAULT_CONC_N_PREDICT = 128

GEN_SUFFIX = (
    "\n\n### Task\nWrite a detailed, section-by-section technical summary of "
    "the log above. Begin now.\n"
)
DEPTH_POINT_PREFIX = "v11 CPU matrix"
NOTES_MARKER = "CPU-SHOWCASE-MATRIX"

CANONICAL_ENV = {
    "LD_LIBRARY_PATH": "/usr/lib/llvm-20/lib",
    "HIP_VISIBLE_DEVICES": "-1",
    "GGML_IQK": "1",
    "GGML_NOHUGEPAGE_PROCESS": "1",
    "OMP_PROC_BIND": "close",
    "OMP_PLACES": "cores",
    "OMP_WAIT_POLICY": "active",
}


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Tier:
    name: str
    threads: int
    cpunodebind: str
    interleave: str
    taskset: str

    @property
    def is_wide(self) -> bool:
        """48T/96T benches are DDR5-contention sensitive."""
        return self.threads >= 48


TIERS: dict[str, Tier] = {
    "24t": Tier("24t", 24, "1", "1", "24-47"),
    "48t": Tier("48t", 48, "2,3", "2,3", "48-95"),
    "96t": Tier("96t", 96, "0,1,2,3", "all", "0-95"),
}
TIER_NODES: dict[str, tuple[int, ...]] = {"24t": (1,), "48t": (2, 3), "96t": (0, 1, 2, 3)}


def tier_nodes_desc(tier_name: str) -> str:
    nodes = TIER_NODES[tier_name]
    if len(nodes) == 1:
        return f"Node {nodes[0]}"
    if len(nodes) == 4:
        return "Nodes 0-3"
    return "Nodes " + "+".join(map(str, nodes))


def instance_placements(tier_name: str, np_: int) -> list[Tier]:
    """Exact NUMA-pinned np=1 instance placements for a tier.

    np <= #nodes: contiguous node groups; np > #nodes: equal core slices per
    node (suffix a, b, ...), each bound to its own node.
    """
    nodes = TIER_NODES[tier_name]
    if np_ == 1:
        return [TIERS[tier_name]]
    out: list[Tier] = []
    if np_ <= len(nodes):
        if len(nodes) % np_:
            raise ValueError(f"np={np_} does not divide {tier_name} nodes {nodes}")
        g = len(nodes) // np_
        for k in range(np_):
            grp = nodes[k * g:(k + 1) * g]
            ids = ",".join(map(str, grp))
            thr = g * CORES_PER_NODE
            lo = grp[0] * CORES_PER_NODE
            out.append(Tier(f"{thr}t-n{''.join(map(str, grp))}", thr, ids, ids,
                            f"{lo}-{lo + thr - 1}"))
        return out
    if np_ % len(nodes) or CORES_PER_NODE % (np_ // len(nodes)):
        raise ValueError(f"np={np_} cannot slice {tier_name} nodes {nodes} evenly")
    per = np_ // len(nodes)
    thr = CORES_PER_NODE // per
    for n in nodes:
        for j in range(per):
            lo = n * CORES_PER_NODE + j * thr
            sfx = chr(ord("a") + j) if per > 1 else ""
            out.append(Tier(f"{thr}t-n{n}{sfx}", thr, str(n), str(n), f"{lo}-{lo + thr - 1}"))
    return out


def numactl_args(t: Tier) -> list[str]:
    """--membind for single-node placements, --interleave for multi-node."""
    single = t.interleave != "all" and "," not in t.interleave
    pol = f"--membind={t.interleave}" if single else f"--interleave={t.interleave}"
    return ["numactl", f"--cpunodebind={t.cpunodebind}", pol]


@dataclass(frozen=True)
class ModelSpec:
    card_id: str
    model_path: str
    flags: tuple[str, ...]
    np_list: tuple[int, ...]
    is_gdn: bool
    preview_show_np4: bool
    spec_label: str
    depths: tuple[tuple[str, int], ...] = DEPTHS
    extra_env: dict[str, str] = field(default_factory=dict)
    interleave_override: dict[str, str] = field(default_factory=dict)
    caveats: tuple[str, ...] = ()
    serving_mode: str = SINGLE_SERVER

    def __post_init__(self) -> None:
        if self.serving_mode not in SERVING_MODES:
            raise ValueError(f"serving_mode {self.serving_mode!r} not in {SERVING_MODES}")

    @property
    def grid(self) -> list[tuple[int, str, int]]:
        return [(n, label, d) for label, d in self.depths for n in self.np_list]

    def tier(self, name: str) -> Tier:
        base = TIERS[name]
        il = self.interleave_override.get(name)
        if il is None:
            return base
        return Tier(base.name, base.threads, base.cpunodebind, il, base.taskset)


_FA_Q8 = ("--no-mmap", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0")
_COMMON_KV = (*_FA_Q8, "--kv-unified")
_GDN_CKPT = (
    "--ctx-checkpoints", "40", "--checkpoint-min-step", "4096",
    "--checkpoint-after-gen",
)

MODELS: dict[str, ModelSpec] = {
    "cpu-qwen36-35b-a3b": ModelSpec(
        card_id="cpu-qwen36-35b-a3b",
        model_path="/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
        flags=(
            "--spec-type", "draft-mtp", "--spec-draft-n-max", "4",
            "--spec-draft-p-min", "0.0", *_COMMON_KV,
            "-np", "8", "-c", "1060000", "-b", "2048", "-ub", "2048",
            *_GDN_CKPT, "--no-cache-idle-slots", "--cache-ram", "0",
        ),
        np_list=(1, 2, 4, 8),
        is_gdn=True,
        preview_show_np4=True,
        spec_label="draft-mtp D4",
        serving_mode=MULTI_INSTANCE,
    ),
    "cpu-qwen38-flash-next": ModelSpec(
        card_id="cpu-qwen38-flash-next",
        model_path=(
            "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/"
            "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
        ),
        flags=(
            "-md",
            "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/"
            "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", "5",
            "--spec-draft-p-min", "0.0",
            "--no-mmap", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--kv-unified",
            "-np", "4", "-c", "540000", "-b", "2048", "-ub", "1024",
            *_GDN_CKPT, "--no-cache-idle-slots", "--cache-ram", "0",
        ),
        np_list=(1, 2, 4),
        is_gdn=True,
        preview_show_np4=True,
        spec_label="draft-mtp D5",
        serving_mode=MULTI_INSTANCE,
    ),
    "cpu-qwen3-vl-30b": ModelSpec(
        card_id="cpu-qwen3-vl-30b",
        model_path=(
            "/mnt/raid0/llm/models/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF/"
            "Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf"
        ),
        flags=(
            *_COMMON_KV, "-np", "4", "-c", "540000", "-b", "2048", "-ub", "2048",
            "--no-cache-idle-slots", "--cache-ram", "0",
        ),
        np_list=(1, 2, 4),
        is_gdn=False,
        # Vision card hides np=4 on the card preview (runbook); the detail
        # modal keeps the full matrix.
        preview_show_np4=False,
        spec_label="no drafter",
        serving_mode=MULTI_INSTANCE,
    ),
    "cpu-inkling2-mini": ModelSpec(
        card_id="cpu-inkling2-mini",
        model_path=(
            "/mnt/raid0/llm/models/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF/"
            "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        ),
        flags=(
            "-md",
            "/mnt/raid0/llm/models/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF/"
            "dspark-Inkling-2-Mini-Q8_0.gguf",
            "--spec-type", "draft-dspark", "--spec-draft-n-max", "3",
            *_COMMON_KV, "-np", "4", "-c", "540000", "-b", "2048", "-ub", "2048",
            "--no-cache-idle-slots", "--cache-ram", "0",
        ),
        np_list=(1, 2, 4),
        is_gdn=False,
        preview_show_np4=True,
        spec_label="IQ3_S + draft-dspark",
        serving_mode=MULTI_INSTANCE,
    ),
    "cpu-deepseek-v41-flash": ModelSpec(
        card_id="cpu-deepseek-v41-flash",
        model_path=(
            "/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
            "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf"
        ),
        # Split KV: 2.5x faster prefill than --kv-unified on 32a68f07a.
        flags=(
            *_FA_Q8, "--no-kv-unified", "-np", "4", "-c", "540000", "-b", "2048",
            "-ub", "2048", "--no-cache-idle-slots", "--cache-ram", "0",
        ),
        np_list=(1, 2, 4),
        is_gdn=False,
        preview_show_np4=True,
        spec_label="MXFP4 no drafter",
        extra_env={
            "GGML_IQK_MXFP4": "1",
            "GGML_IQK_MXFP4_NY1_ROWS": "1",
            "LLAMA_DSV41_ZERO_CONCAT": "0",
        },
        # 468 GiB resident must fit without touching Node 0.
        interleave_override={"48t": "1,2,3", "24t": "1,2,3"},
        caveats=(
            "v11 32a68f07a predates 590492357 zero_concat fix for nt>1 "
            "single-slot tails; LLAMA_DSV41_ZERO_CONCAT=0 pinned.",
        ),
        # 468 GiB MLA does not fit per NUMA node.
        serving_mode=SINGLE_SERVER,
    ),
}


# --------------------------------------------------------------------------- #
# Environment & command
# --------------------------------------------------------------------------- #
def canonical_cpu_env(base: dict[str, str] | None = None,
                      extra: dict[str, str] | None = None) -> dict[str, str]:
    """Strip ambient LD_LIBRARY_PATH / LLAMA_ARG_* and apply canonical v11 env."""
    src = dict(os.environ if base is None else base)
    env = {
        k: v for k, v in src.items()
        if k != "LD_LIBRARY_PATH" and not k.startswith("LLAMA_ARG_")
    }
    env.update(CANONICAL_ENV)
    if extra:
        env.update(extra)
    return env


def build_server_cmd(spec: ModelSpec, tier_name: str, port: int,
                     binary: Path = BINARY) -> list[str]:
    tier = spec.tier(tier_name)
    return [
        "taskset", "-c", tier.taskset,
        "numactl", f"--cpunodebind={tier.cpunodebind}", f"--interleave={tier.interleave}",
        str(binary), "-m", spec.model_path,
        "-t", str(tier.threads), "-tb", str(tier.threads),
        "--host", "127.0.0.1", "--port", str(port), *spec.flags,
    ]


def resolve_serving_mode(spec: ModelSpec, override: str = "auto") -> str:
    if override == "auto":
        return spec.serving_mode
    if override not in SERVING_MODES:
        raise ValueError(f"unknown serving mode {override!r}")
    if override == MULTI_INSTANCE and spec.serving_mode == SINGLE_SERVER:
        raise ValueError(f"{spec.card_id} does not fit per NUMA node; single-server only")
    return override


_DROP_FLAGS = {"--kv-unified", "--no-kv-unified", "--no-cache-idle-slots"}
_DROP_VALUED = {"-np", "--parallel", "-c", "--ctx-size", "--cache-ram"}


def instance_flags(flags: Sequence[str], ctx: int = INSTANCE_CTX) -> list[str]:
    """Rewrite single-server flags for one np=1 instance.

    -np N -c C --kv-unified ... -> -np 1 -c 135168 --no-kv-unified
    --no-cache-idle-slots --cache-ram 0; every other flag is kept in order.
    """
    out: list[str] = []
    it = iter(flags)
    for f in it:
        if f in _DROP_VALUED:
            next(it, None)
        elif f not in _DROP_FLAGS:
            out.append(f)
    return [*out, "-np", "1", "-c", str(ctx), "--no-kv-unified",
            "--no-cache-idle-slots", "--cache-ram", "0"]


def build_instance_cmd(spec: ModelSpec, placement: Tier, port: int,
                       binary: Path = BINARY) -> list[str]:
    return [
        "taskset", "-c", placement.taskset, *numactl_args(placement),
        str(binary), "-m", spec.model_path,
        "-t", str(placement.threads), "-tb", str(placement.threads),
        "--host", "127.0.0.1", "--port", str(port), *instance_flags(spec.flags),
    ]


def build_instance_cmds(spec: ModelSpec, tier_name: str, np_: int, base_port: int,
                        binary: Path = BINARY) -> list[list[str]]:
    return [build_instance_cmd(spec, p, base_port + i, binary)
            for i, p in enumerate(instance_placements(tier_name, np_))]


# --------------------------------------------------------------------------- #
# DDR5 contention guard
# --------------------------------------------------------------------------- #
def is_contending_server(cmdline: Sequence[str], numa_maps_head: str = "") -> bool:
    """True for a llama-server running with an all-node interleave policy."""
    joined = " ".join(cmdline)
    if "llama-server" not in joined:
        return False
    if "--interleave=all" in cmdline or "--interleave=all" in joined:
        return True
    # numactl execs into llama-server, so the policy only survives in numa_maps.
    return "interleave:0-3" in numa_maps_head


def find_contending_servers(exclude: Iterable[int] = ()) -> list[tuple[int, str]]:
    skip = {os.getpid(), *exclude}
    hits: list[tuple[int, str]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in skip:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
            if not argv or "llama-server" not in " ".join(argv):
                continue
            head = ""
            try:
                with open(entry / "numa_maps", errors="replace") as fh:
                    head = "".join(fh.readline() for _ in range(8))
            except OSError:
                pass
        except OSError:
            continue
        if is_contending_server(argv, head):
            hits.append((int(entry.name), " ".join(argv)[:160]))
    return hits


def contention_guard(wait_for_clear: bool, poll_s: float = 30.0,
                     finder: Callable[[], list[tuple[int, str]]] = find_contending_servers,
                     sleep: Callable[[float], None] = time.sleep,
                     log: Callable[[str], None] = print) -> None:
    while True:
        hits = finder()
        if not hits:
            return
        desc = "; ".join(f"pid {p}: {c}" for p, c in hits)
        if not wait_for_clear:
            raise SystemExit(
                f"DDR5 contention: --interleave=all llama-server running ({desc}). "
                "Stop it or rerun with --wait-for-clear."
            )
        log(f"[guard] waiting {poll_s:.0f}s for --interleave=all server(s) to exit: {desc}")
        sleep(poll_s)


# --------------------------------------------------------------------------- #
# Monotonic prefix chains
# --------------------------------------------------------------------------- #
_WORDS = (
    "kernel", "bandwidth", "expert", "router", "cache", "prefill", "decode",
    "numa", "socket", "tensor", "quant", "block", "scale", "residual", "norm",
    "attention", "slot", "token", "batch", "stream", "thread", "barrier",
    "latency", "throughput", "memory", "channel", "interleave", "page",
    "checkpoint", "gate", "matrix", "vector", "accumulate", "shard", "replica",
)


SPEC_PANEL_CONTINUATIONS: tuple[tuple[str, str], ...] = (
    ("code", "\n\n### Task\nWrite a Python function with type hints and docstring that "
             "implements an LRU cache, then its unit tests.\n\n```python\n"),
    ("structured", "\n\n### Task\nEmit a JSON array of 50 records with fields id, name, "
                   "tags (list) and nested address object.\n\n```json\n"),
    ("prose", "\n\n### Task\nWrite a long, flowing essay about the history of "
              "maritime navigation and its cultural impact.\n\n"),
)


def spec_panel(n: int) -> list[tuple[str, str]]:
    """Deterministic panel of n (domain, suffix) continuations; cycles if n > 3."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"spec panel size must be an int >= 1, got {n!r}")
    k = len(SPEC_PANEL_CONTINUATIONS)
    return [SPEC_PANEL_CONTINUATIONS[i % k] for i in range(n)]


def panel_stats(values: Sequence[float]) -> dict:
    v = [float(x) for x in values]
    return {"decode_tps_median": statistics.median(v), "decode_tps_mean": sum(v) / len(v),
            "decode_tps_min": min(v), "decode_tps_max": max(v),
            "decode_tps_spread": max(v) - min(v)}


def _panel_problems(cell: dict) -> list[str]:
    n = cell.get("spec_panel_size")
    if n is None or n == 1:
        return []
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        return [f"spec_panel_size={n!r} invalid"]
    runs = cell.get("panel_runs")
    if not isinstance(runs, list) or len(runs) != n:
        return [f"panel_runs count {len(runs) if isinstance(runs, list) else runs!r} != {n}"]
    vals = [r.get("decode_tps") if isinstance(r, dict) else None for r in runs]
    bad = [i for i, x in enumerate(vals) if not (_pos(x) and math.isfinite(x))]
    if bad:
        return [f"panel_runs[{i}].decode_tps invalid" for i in bad]
    out = []
    for k, want in panel_stats(vals).items():
        got = cell.get(k)
        if not (isinstance(got, (int, float)) and math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6)):
            out.append(f"{k}={got!r} != {want:.6g}")
    if not (isinstance(cell.get("decode_tps_spread"), (int, float)) and cell["decode_tps_spread"] >= 0):
        out.append("decode_tps_spread invalid")
    if not math.isclose(cell.get("decode_tps", -1), cell.get("decode_tps_median", -2),
                        rel_tol=1e-6, abs_tol=1e-6):
        out.append("decode_tps != decode_tps_median")
    return out


def segment_text(slot: int, j: int) -> str:
    rng = random.Random(slot * 1_000_003 + j)
    words = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(18, 30)))
    return f"[slot {slot} §{j:05d} op={rng.randint(0, 99999):05d}] {words}.\n"


class PrefixChain:
    """Deterministic per-slot text; every body is text[:offset(k)]."""

    def __init__(self, slot: int):
        self.slot = slot
        self._parts: list[str] = []
        self._offsets: list[int] = [0]

    def _ensure(self, k: int) -> None:
        while len(self._parts) < k:
            s = segment_text(self.slot, len(self._parts))
            self._parts.append(s)
            self._offsets.append(self._offsets[-1] + len(s))

    def prefix(self, k: int) -> str:
        self._ensure(k)
        return "".join(self._parts[:k])


def calibrate_chain(chain: PrefixChain, depths: Sequence[int],
                    count_tokens: Callable[[str], int]) -> list[int]:
    """Return monotone segment counts k_d with max tokens(prefix(k)) <= depth.

    tokens(prefix(k)) is non-decreasing in k, and each search starts from the
    previous depth's k, so the resulting bodies are strict prefix chains.
    """
    ks: list[int] = []
    lo = 1
    for depth in depths:
        if count_tokens(chain.prefix(lo)) > depth:
            raise ValueError(f"slot {chain.slot}: first segment exceeds depth {depth}")
        hi = max(lo * 2, 2)
        while count_tokens(chain.prefix(hi)) <= depth:
            lo, hi = hi, hi * 2
        while hi - lo > 1:  # invariant: tok(lo) <= depth < tok(hi)
            mid = (lo + hi) // 2
            if count_tokens(chain.prefix(mid)) <= depth:
                lo = mid
            else:
                hi = mid
        ks.append(lo)
    return ks


def is_prefix_chain(bodies: Sequence[str]) -> bool:
    return all(len(a) < len(b) and b.startswith(a) for a, b in zip(bodies, bodies[1:]))


# --------------------------------------------------------------------------- #
# SSE overlap math & quality gate
# --------------------------------------------------------------------------- #
def parse_sse_events(lines: Iterable[tuple[float, bytes | str]]) -> tuple[list[tuple[float, int]], dict]:
    """(t, raw line) -> ([(t, n_tokens)], final timings dict)."""
    events: list[tuple[float, int]] = []
    timings: dict = {}
    for t, raw in lines:
        line = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        obj = json.loads(payload)
        toks = obj.get("tokens")
        n = len(toks) if isinstance(toks, list) else (1 if obj.get("content") else 0)
        if n:
            events.append((t, n))
        if obj.get("timings"):
            timings = dict(obj["timings"])
    return events, timings


def compute_overlap(streams: Sequence[Sequence[tuple[float, int]]]) -> dict:
    """Steady-state window where every stream is decoding."""
    live = [s for s in streams if s]
    if len(live) != len(streams) or not streams:
        return {"overlap_s": 0.0, "overlap_toks": 0, "steady_sum_tps": 0.0}
    t0 = max(s[0][0] for s in live)
    t1 = min(s[-1][0] for s in live)
    overlap_s = t1 - t0
    if overlap_s <= 0:
        return {"overlap_s": max(overlap_s, 0.0), "overlap_toks": 0, "steady_sum_tps": 0.0}
    # Half-open (t0, t1]: tokens *completed* inside the window.
    toks = sum(n for s in live for t, n in s if t0 < t <= t1)
    return {"overlap_s": overlap_s, "overlap_toks": toks, "steady_sum_tps": toks / overlap_s}


def overlap_gate_ok(stats: dict) -> bool:
    return (stats.get("overlap_s", 0.0) >= MIN_OVERLAP_S
            and stats.get("overlap_toks", 0) >= MIN_OVERLAP_TOKS)


def cache_warning(depth: int, cache_ns: Sequence[int], is_gdn: bool) -> str | None:
    if depth < CACHE_CHECK_MIN_DEPTH or not cache_ns:
        return None
    avg = sum(cache_ns) / len(cache_ns)
    if avg >= CACHE_HIT_MIN_RATIO * depth:
        return None
    why = " (GDN checkpoint fallback?)" if is_gdn else ""
    return f"avg cache_n {avg:.0f} < {CACHE_HIT_MIN_RATIO:.2f}*{depth}{why}"


def run_conc_with_retry(fire: Callable[[int], dict], n_predict: int) -> tuple[dict, int]:
    """fire(n_predict) -> stats with overlap fields. Retries once at 2x."""
    stats = fire(n_predict)
    stats["attempts"] = 1
    if overlap_gate_ok(stats):
        return stats, n_predict
    n2 = n_predict * 2
    stats2 = fire(n2)
    stats2["attempts"] = 2
    stats2["first_attempt"] = {k: stats.get(k) for k in ("overlap_s", "overlap_toks", "n_predict")}
    return stats2, n2


# --------------------------------------------------------------------------- #
# Receipt validation
# --------------------------------------------------------------------------- #
class ReceiptIncompleteError(ValueError):
    pass


def cell_key(np_: int, label: str) -> str:
    return f"np{np_}@{label}"


def _pos(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0


def cell_problems(cell: dict | None, np_: int) -> list[str]:
    if not cell:
        return ["missing"]
    out = []
    if not _pos(cell.get("value")):
        out.append(f"value={cell.get('value')!r} not > 0")
    out.extend(_panel_problems(cell))
    if np_ == 1:
        for k in ("decode_tps", "pp_tps"):
            if not _pos(cell.get(k)):
                out.append(f"{k}={cell.get(k)!r} not > 0")
    else:
        if not (_pos(cell.get("overlap_s")) and cell["overlap_s"] >= MIN_OVERLAP_S):
            out.append(f"overlap_s={cell.get('overlap_s')!r} < {MIN_OVERLAP_S}")
        if not (_pos(cell.get("overlap_toks")) and cell["overlap_toks"] >= MIN_OVERLAP_TOKS):
            out.append(f"overlap_toks={cell.get('overlap_toks')!r} < {MIN_OVERLAP_TOKS}")
        depth = cell.get("depth")
        cache_ns = cell.get("cache_n")
        if (isinstance(depth, (int, float)) and depth >= CACHE_CHECK_MIN_DEPTH
                and isinstance(cache_ns, list) and cache_ns):
            if min(cache_ns) < CACHE_HIT_MIN_RATIO * depth:
                out.append(
                    f"min_cache_n={min(cache_ns)} < {CACHE_HIT_MIN_RATIO:.2f}*{int(depth)} (prefill collision)"
                )
    return out


def validate_receipt_complete(receipt: dict, spec: ModelSpec) -> None:
    if receipt.get("card_id") != spec.card_id:
        raise ReceiptIncompleteError(
            f"receipt card_id {receipt.get('card_id')!r} != {spec.card_id!r}")
    cells = receipt.get("cells") or {}
    problems = []
    for np_, label, _ in spec.grid:
        for p in cell_problems(cells.get(cell_key(np_, label)), np_):
            problems.append(f"{cell_key(np_, label)}: {p}")
    if problems:
        raise ReceiptIncompleteError(
            f"{spec.card_id}: {len(problems)} incomplete cell(s): " + "; ".join(problems))


# --------------------------------------------------------------------------- #
# Catalog patching
# --------------------------------------------------------------------------- #
def _f1(x: float) -> str:
    return f"{x:,.1f}"


def _f0(x: float) -> str:
    return f"{x:,.0f}"


def receipt_mode(receipt: dict) -> str:
    """Receipts predating serving_mode were single-server."""
    return receipt.get("serving_mode", SINGLE_SERVER)


def _topology(np_: int, tier_name: str) -> str:
    """'1×48T', '2×24T', ... for multi-instance rows."""
    return f"{np_}×{instance_placements(tier_name, np_)[0].threads}T"


def _row_label(np_: int, mode: str = SINGLE_SERVER, tier_name: str = "48t") -> str:
    if mode == MULTI_INSTANCE:
        tag = _MULTI_TAGS.get(tier_name, {}).get(np_, "NUMA-local")
        return f"np={np_} ({_topology(np_, tier_name)} · {tag})"
    t = tier_name.upper()
    return f"np=1 (1×{t})" if np_ == 1 else f"np={np_} ({np_} slots · {t})"


def _pp_fmt(x: float) -> str:
    """'3,023 t/s' style; 1-dec below 200 t/s."""
    return f"{_f1(x)} t/s" if x < 200 else f"{_f0(x)} t/s"


def _mode_desc(mode: str) -> str:
    if mode == MULTI_INSTANCE:
        return "multi-instance NUMA-pinned np=1 servers"
    return "single-server"


def build_matrix(receipt: dict, spec: ModelSpec) -> dict:
    tier_name = receipt.get("tier", "48t")
    tier = tier_name.upper()
    mode = receipt_mode(receipt)
    cells = receipt["cells"]
    rows = []
    for np_ in spec.np_list:
        row_cells = []
        for label, depth in spec.depths:
            c = cells[cell_key(np_, label)]
            num = round(float(c["value"]), 1)
            if np_ == 1:
                row_cells.append({
                    "value": f"{_f1(num)} t/s", "num": num,
                    "sub": f"pp {_f0(c['pp_tps'])} t/s · {spec.spec_label} · {tier}",
                })
            else:
                ctx = label if label != "Short" else "1k"
                kv_k = np_ * depth // 1024
                sub = f"steady-state overlap · {np_}×{ctx} ({kv_k:,}k KV)"
                if mode == MULTI_INSTANCE:
                    sub += f" · {_topology(np_, tier_name)}"
                row_cells.append({"value": f"{_f1(num)} sum", "num": num, "sub": sub})
        rows.append({"row": _row_label(np_, mode, tier_name), "cells": row_cells})
    return {
        "row_axis": ROW_AXIS_MULTI if mode == MULTI_INSTANCE else ROW_AXIS,
        "col_axis": COL_AXIS,
        "metric_note": (
            f"Production v11 ({BINARY_COMMIT}) {tier} ({tier_nodes_desc(tier_name)}) "
            f"{spec.spec_label} · "
            + ("NUMA-local multi-instance " if mode == MULTI_INSTANCE else "single-server ")
            + "--no-mmap · q8_0 KV · GGML_NOHUGEPAGE_PROCESS=1"
        ),
        "columns": list(COLUMNS),
        "rows": rows,
        "prefill_by_col": [
            {"num": round(float(cells[cell_key(1, col)]["pp_tps"]), 1), "sub": PREFILL_SUBS[col]}
            for col in COLUMNS
        ],
    }


def build_catalog_card_patch(existing_card: dict, receipt: dict, spec: ModelSpec) -> dict:
    """Return a new card dict; never mutates existing_card."""
    validate_receipt_complete(receipt, spec)
    card = json.loads(json.dumps(existing_card))
    cells = receipt["cells"]
    tier_name = receipt.get("tier", "48t")
    tier = tier_name.upper()
    mode = receipt_mode(receipt)

    card["ctx_np_matrix"] = build_matrix(receipt, spec)

    # depth_points: keep prior (96T single-stream, 2x48T/4x24T NUMA) notes,
    # replace only rows generated by this tool.
    kept = [dp for dp in card.get("depth_points", [])
            if not str(dp.get("label", "")).startswith(DEPTH_POINT_PREFIX)]
    gen = []
    for np_ in spec.np_list:
        parts = []
        for label, _ in spec.depths:
            c = cells[cell_key(np_, label)]
            if np_ == 1:
                parts.append(f"{_f1(c['value'])} ({label}, pp {_f0(c['pp_tps'])})")
            else:
                parts.append(f"{_f1(c['value'])} sum ({label})")
        topo = f" ({_topology(np_, tier_name)})" if mode == MULTI_INSTANCE else ""
        gen.append({"label": f"{DEPTH_POINT_PREFIX} {tier} np={np_}{topo}",
                    "value": " · ".join(parts)})
    card["depth_points"] = kept + gen

    # notes: append/replace a single marked segment, preserving prior notes.
    prior = str(card.get("notes", ""))
    if prior.startswith(NOTES_MARKER):
        prior = ""
    prior = prior.split(f" | {NOTES_MARKER}")[0]
    seg = (f"{NOTES_MARKER} {receipt.get('receipt_id', '')} ({BINARY_COMMIT}, {BINARY_BUILD}, "
           f"{tier} {tier_nodes_desc(tier_name)}, {_mode_desc(mode)}): " + "; ".join(f"{d['label'][len(DEPTH_POINT_PREFIX) + 1:]} "
                                              f"{d['value']}" for d in gen))
    card["notes"] = f"{prior} | {seg}" if prior else seg

    p1 = cells[cell_key(1, PREVIEW_DEPTH)]
    card["preview_pp"] = _pp_fmt(float(p1["pp_tps"]))
    card["preview_np1"] = f"{_f1(p1['value'])} t/s"
    if spec.preview_show_np4 and 4 in spec.np_list:
        card["preview_np4"] = f"{_f1(cells[cell_key(4, PREVIEW_DEPTH)]['value'])} t/s"
    else:
        card["preview_np4"] = "—"
    card["prefill_display"] = " · ".join(
        f"{_pp_fmt(float(cells[cell_key(1, d)]['pp_tps']))} ({d})" for d in ("d32k", "d64k", "d128k"))
    card["headline_value"] = card["preview_np1"]
    np1 = {lbl: cells[cell_key(1, lbl)]["value"] for lbl, _ in spec.depths}
    card["single_stream"] = {"value": " · ".join(
        f"{_f1(v)} ({'short' if k == 'Short' else k[1:]})" for k, v in np1.items())}
    conc = [n for n in spec.np_list if n > 1]
    card["concurrent"] = {
        "label": " / ".join(f"np={n}" for n in conc) + (" (d32k, multi-instance)" if mode == MULTI_INSTANCE else " (d32k, single-server)"),
        "value": " · ".join(
            f"{_f1(cells[cell_key(n, PREVIEW_DEPTH)]['value'])} sum (np={n})" for n in conc),
    }
    return card


def dump_catalog(catalog: dict) -> str:
    return json.dumps(catalog, indent=2) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sync_catalog(receipts: dict[str, dict], catalog_path: Path = CATALOG_PATH,
                 mirror_path: Path | None = CATALOG_MIRROR,
                 now: _dt.datetime | None = None) -> dict:
    catalog = json.loads(catalog_path.read_text())
    if catalog.get("schema") != CATALOG_SCHEMA:
        raise ValueError(f"catalog schema {catalog.get('schema')!r} != {CATALOG_SCHEMA}")
    board = catalog["scoreboard"]
    for card_id, receipt in receipts.items():
        spec = MODELS[card_id]
        idx = next((i for i, c in enumerate(board) if c.get("id") == card_id), None)
        if idx is None:
            raise KeyError(f"card {card_id} not in catalog scoreboard")
        board[idx] = build_catalog_card_patch(board[idx], receipt, spec)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    catalog["generated_at"] = now.replace(microsecond=0).isoformat()
    text = dump_catalog(catalog)
    _atomic_write(catalog_path, text)
    if mirror_path is not None:
        _atomic_write(mirror_path, text)
    return catalog


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #
class Server:
    def __init__(self, url: str, timeout: float = 7200.0):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname or "127.0.0.1", u.port or 80
        self.timeout = timeout

    def _conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def post(self, path: str, body: dict) -> dict:
        conn = self._conn()
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"POST {path} -> {resp.status}: {data[:300]!r}")
            return json.loads(data)
        finally:
            conn.close()

    def healthy(self) -> bool:
        try:
            conn = self._conn()
            conn.request("GET", "/health")
            ok = conn.getresponse().status == 200
            conn.close()
            return ok
        except OSError:
            return False

    def count_tokens(self, text: str) -> int:
        return len(self.post("/tokenize", {"content": text, "add_special": False})["tokens"])

    def stream(self, body: dict, start: threading.Barrier | None = None) -> dict:
        conn = self._conn()
        try:
            if start is not None:
                start.wait()
            t_send = time.monotonic()
            conn.request("POST", "/completion", json.dumps(body),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"stream -> {resp.status}: {resp.read()[:300]!r}")
            lines = []
            while True:
                raw = resp.readline()
                if not raw:
                    break
                lines.append((time.monotonic(), raw))
            events, timings = parse_sse_events(lines)
            return {"t_send": t_send, "events": events, "timings": timings}
        finally:
            conn.close()


def completion_body(prompt: str, slot: int, n_predict: int, stream: bool) -> dict:
    return {
        "prompt": prompt, "id_slot": slot, "cache_prompt": True, "stream": stream,
        "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True,
        "return_tokens": stream,
    }


# --------------------------------------------------------------------------- #
# Collector
# --------------------------------------------------------------------------- #
class Collector:
    """Single-server collector; targets[i] = (server, id_slot) for chain i."""

    def __init__(self, spec: ModelSpec, server: Server | None, receipt: dict, receipt_path: Path,
                 n_predict: int = DEFAULT_CONC_N_PREDICT, log: Callable[[str], None] = print,
                 spec_panel_size: int = 1):
        self.spec, self.srv, self.receipt, self.path = spec, server, receipt, receipt_path
        self.panel = spec_panel(spec_panel_size) if spec_panel_size > 1 else []
        self.suffix = GEN_SUFFIX
        self.n_predict = n_predict
        self.log = log
        n = max(spec.np_list)
        self.targets: list[tuple[Server, int]] = (
            [(server, i) for i in range(n)] if server is not None else [])
        self.cached_depth = [0] * n
        self.bodies: dict[tuple[int, str], str] = {}

    def save(self) -> None:
        self.receipt["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        _atomic_write(self.path, json.dumps(self.receipt, indent=2) + "\n")

    def calibrate(self) -> None:
        calib = self.receipt.setdefault("calibration", {})
        depths = [d for _, d in self.spec.depths]
        for slot in range(max(self.spec.np_list)):
            chain = PrefixChain(slot)
            key = str(slot)
            ks = calib.get(key, {}).get("segments")
            if not ks or len(ks) != len(depths):
                ks = calibrate_chain(chain, depths, self.srv.count_tokens)
                toks = [self.srv.count_tokens(chain.prefix(k)) for k in ks]
                calib[key] = {"segments": ks, "tokens": toks}
                self.save()
            for (label, _), k in zip(self.spec.depths, ks):
                self.bodies[(slot, label)] = chain.prefix(k)
            assert is_prefix_chain([self.bodies[(slot, lb)] for lb, _ in self.spec.depths])
        self.log(f"[calib] {self.spec.card_id}: {json.dumps(calib)}")

    def _valid(self, np_: int, label: str) -> bool:
        return not cell_problems(self.receipt["cells"].get(cell_key(np_, label)), np_)

    def _warm(self, idxs: Iterable[int], label: str, depth: int, parallel: bool = False) -> None:
        todo = [i for i in idxs if self.cached_depth[i] < depth]

        def one(i: int) -> tuple[int, dict, float]:
            srv, slot = self.targets[i]
            t = time.monotonic()
            r = srv.post("/completion", completion_body(self.bodies[(i, label)], slot, 1, False))
            return i, r.get("timings", {}), time.monotonic() - t

        if parallel and len(todo) > 1:
            with ThreadPoolExecutor(max_workers=len(todo)) as ex:
                done = list(ex.map(one, todo))
        else:
            done = [one(i) for i in todo]
        for i, tm, el in done:
            self.log(f"[warm] target {i} -> {label}: prompt_n={tm.get('prompt_n')} "
                     f"cache_n={tm.get('cache_n')} {el:.1f}s")
            self.cached_depth[i] = depth

    def _paneled(self, once: Callable[[], dict], np_: int) -> dict:
        if not self.panel:
            return once()
        runs, cells = [], []
        try:
            for idx, (domain, suffix) in enumerate(self.panel):
                self.suffix = suffix
                c = once()
                cells.append(c)
                runs.append({"panel_idx": idx, "domain": domain,
                             "decode_tps": float(c["value"] if np_ > 1 else c["decode_tps"]),
                             "prompt_tps": float(c.get("pp_tps", 0.0)),
                             "cache_n": c.get("cache_n"), "prompt_n": c.get("prompt_n")})
        finally:
            self.suffix = GEN_SUFFIX
        stats = panel_stats([r["decode_tps"] for r in runs])
        mid = sorted(range(len(runs)), key=lambda i: runs[i]["decode_tps"])[(len(runs) - 1) // 2]
        cell = dict(cells[mid])
        cell.update(stats)
        cell.update(value=stats["decode_tps_median"], decode_tps=stats["decode_tps_median"],
                    panel_runs=runs, spec_panel_size=len(runs),
                    spec_panel_domains=[r["domain"] for r in runs],
                    spec_panel_aggregation="median")
        return cell

    def run_np1(self, label: str, depth: int) -> dict:
        return self._paneled(lambda: self._run_np1_once(label, depth), 1)

    def _run_np1_once(self, label: str, depth: int) -> dict:
        srv, slot = self.targets[0]
        r = srv.stream(completion_body(self.bodies[(0, label)] + self.suffix, slot,
                                       NP1_N_PREDICT, True))
        tm = r["timings"]
        self.cached_depth[0] = depth
        prompt_n, cache_n = int(tm.get("prompt_n", 0)), int(tm.get("cache_n", 0))
        cell = {
            "np": 1, "depth_label": label, "depth": depth,
            "value": float(tm.get("predicted_per_second", 0.0)),
            "decode_tps": float(tm.get("predicted_per_second", 0.0)),
            "pp_tps": float(tm.get("prompt_per_second", 0.0)),
            "prompt_n": prompt_n, "cache_n": cache_n,
            "cache_hit_ratio": cache_n / max(prompt_n + cache_n, 1),
            "predicted_n": int(tm.get("predicted_n", 0)), "n_predict": NP1_N_PREDICT,
        }
        return cell

    def _fire(self, np_: int, label: str, depth: int, n_predict: int) -> dict:
        barrier = threading.Barrier(np_)
        results: list[dict | BaseException | None] = [None] * np_

        def worker(i: int) -> None:
            srv, slot = self.targets[i]
            try:
                results[i] = srv.stream(completion_body(
                    self.bodies[(i, label)] + self.suffix, slot, n_predict, True), barrier)
            except BaseException as e:  # noqa: BLE001 - surfaced below
                results[i] = e
                barrier.abort()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(np_)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        errs = [r for r in results if isinstance(r, BaseException) or r is None]
        if errs:
            raise RuntimeError(f"np={np_} {label} stream failed: {errs[0]!r}")
        ok = [r for r in results if isinstance(r, dict)]
        stats = compute_overlap([r["events"] for r in ok])
        cache_ns = [int(r["timings"].get("cache_n", 0)) for r in ok]
        prompt_ns = [int(r["timings"].get("prompt_n", 0)) for r in ok]
        stats.update({
            "n_predict": n_predict,
            "per_slot_decode_tps": [float(r["timings"].get("predicted_per_second", 0.0)) for r in ok],
            "cache_n": cache_ns, "prompt_n": prompt_ns,
            "avg_cache_n": sum(cache_ns) / np_,
            "cache_hit_ratio": sum(cache_ns) / max(sum(cache_ns) + sum(prompt_ns), 1),
        })
        return stats

    def run_conc(self, np_: int, label: str, depth: int, parallel_warm: bool = False) -> dict:
        return self._paneled(lambda: self._run_conc_once(np_, label, depth, parallel_warm), np_)

    def _run_conc_once(self, np_: int, label: str, depth: int, parallel_warm: bool = False) -> dict:
        self._warm(range(np_), label, depth, parallel=parallel_warm)
        stats, used = run_conc_with_retry(lambda n: self._fire(np_, label, depth, n),
                                          self.n_predict)
        if used > self.n_predict:  # adaptive: keep the larger budget for later cells
            self.n_predict = used
        for i in range(np_):
            self.cached_depth[i] = max(self.cached_depth[i], depth)
        cell = {"np": np_, "depth_label": label, "depth": depth,
                "value": stats["steady_sum_tps"], **stats}
        cell["gate_pass"] = overlap_gate_ok(stats)
        warn = cache_warning(depth, stats["cache_n"], self.spec.is_gdn)
        if warn:
            cell["warning"] = warn
            self.log(f"[warn] {cell_key(np_, label)}: {warn}")
        return cell

    def _record(self, np_: int, label: str, cell: dict) -> None:
        key = cell_key(np_, label)
        cell["measured_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.receipt["cells"][key] = cell
        self.save()
        self.log(f"[cell] {key}: {cell['value']:.2f} "
                 f"{'t/s' if np_ == 1 else 'sum'} problems={cell_problems(cell, np_)}")

    def run(self) -> dict:
        self.receipt.setdefault("cells", {})
        self.calibrate()
        for label, depth in self.spec.depths:
            for np_ in self.spec.np_list:
                if self._valid(np_, label):
                    self.log(f"[skip] {cell_key(np_, label)} already valid")
                    continue
                cell = self.run_np1(label, depth) if np_ == 1 else self.run_conc(np_, label, depth)
                self._record(np_, label, cell)
        return self.receipt


# launcher(np_) -> (np_ healthy servers on port..port+np_-1, stop-all callable)
Launcher = Callable[[int], tuple[list[Server], Callable[[], None]]]


class MultiInstanceCollector(Collector):
    """np NUMA-pinned np=1 servers per np group; target i = (instance i, slot 0)."""

    def __init__(self, spec: ModelSpec, launcher: Launcher, receipt: dict, receipt_path: Path,
                 n_predict: int = DEFAULT_CONC_N_PREDICT, log: Callable[[str], None] = print,
                 spec_panel_size: int = 1):
        super().__init__(spec, None, receipt, receipt_path, n_predict, log, spec_panel_size)
        self.launcher = launcher

    def run(self) -> dict:
        self.receipt.setdefault("cells", {})
        for np_ in self.spec.np_list:
            if all(self._valid(np_, label) for label, _ in self.spec.depths):
                self.log(f"[skip] np={np_} group already valid; not launching")
                continue
            servers, stop = self.launcher(np_)
            try:
                if len(servers) != np_:
                    raise RuntimeError(f"launcher returned {len(servers)} servers for np={np_}")
                self.srv = servers[0]
                self.targets = [(s, 0) for s in servers]
                self.cached_depth = [0] * np_
                self.calibrate()  # receipt-cached after the first group
                for label, depth in self.spec.depths:
                    if self._valid(np_, label):
                        self.log(f"[skip] {cell_key(np_, label)} already valid")
                        continue
                    if np_ == 1:
                        cell = self.run_np1(label, depth)
                    else:
                        cell = self.run_conc(np_, label, depth, parallel_warm=True)
                    cell.update(serving_mode=MULTI_INSTANCE, instances=np_)
                    self._record(np_, label, cell)
            finally:
                stop()
        return self.receipt


# --------------------------------------------------------------------------- #
# Server lifecycle & CLI
# --------------------------------------------------------------------------- #
def _spawn(cmd: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)


def _wait_healthy(procs: Sequence[subprocess.Popen], servers: Sequence[Server],
                  log_paths: Sequence[Path], ready_timeout_s: float) -> None:
    pending = set(range(len(procs)))
    deadline = time.monotonic() + ready_timeout_s
    while pending and time.monotonic() < deadline:
        for i in sorted(pending):
            if procs[i].poll() is not None:
                raise RuntimeError(
                    f"llama-server exited rc={procs[i].returncode}; see {log_paths[i]}")
            if servers[i].healthy():
                pending.discard(i)
        if pending:
            time.sleep(5)
    if pending:
        raise TimeoutError(f"{len(pending)} llama-server(s) not healthy after "
                           f"{ready_timeout_s:.0f}s")


def launch_server(spec: ModelSpec, tier: str, port: int, log_path: Path,
                  ready_timeout_s: float = 3600.0) -> tuple[subprocess.Popen, Server]:
    proc = _spawn(build_server_cmd(spec, tier, port),
                  canonical_cpu_env(extra=spec.extra_env), log_path)
    srv = Server(f"http://127.0.0.1:{port}")
    try:
        _wait_healthy([proc], [srv], [log_path], ready_timeout_s)
    except BaseException:
        stop_server(proc)
        raise
    return proc, srv


def launch_instances(spec: ModelSpec, tier: str, np_: int, base_port: int, log_dir: Path,
                     stem: str, ready_timeout_s: float = 3600.0
                     ) -> tuple[list[Server], Callable[[], None]]:
    """Start np_ pinned np=1 instances in parallel; stop all if any fails."""
    env = canonical_cpu_env(extra=spec.extra_env)
    procs: list[subprocess.Popen] = []

    def stop_all() -> None:
        for p in procs:
            stop_server(p)

    try:
        cmds = build_instance_cmds(spec, tier, np_, base_port)
        logs = [log_dir / f"{stem}.np{np_}.i{i}.server.log" for i in range(np_)]
        for cmd, lp in zip(cmds, logs):
            procs.append(_spawn(cmd, env, lp))
        servers = [Server(f"http://127.0.0.1:{base_port + i}") for i in range(np_)]
        _wait_healthy(procs, servers, logs, ready_timeout_s)
    except BaseException:
        stop_all()
        raise
    return servers, stop_all


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def receipt_path_for(card_id: str, tier: str, receipt_dir: Path,
                     mode: str = SINGLE_SERVER) -> Path:
    sfx = "-MI" if mode == MULTI_INSTANCE else ""
    return receipt_dir / f"CPU-SHOWCASE-MATRIX-{card_id}-{tier.upper()}{sfx}.json"


def _placement_dict(t: Tier) -> dict:
    return {"threads": t.threads, "cpunodebind": t.cpunodebind,
            "interleave": t.interleave, "taskset": t.taskset}


def load_or_init_receipt(path: Path, spec: ModelSpec, tier: str,
                         mode: str = SINGLE_SERVER) -> dict:
    if path.exists():
        r = json.loads(path.read_text())
        if r.get("card_id") != spec.card_id or r.get("tier") != tier or receipt_mode(r) != mode:
            raise ValueError(f"{path}: receipt is for {r.get('card_id')}/{r.get('tier')}/"
                             f"{receipt_mode(r)}")
        return r
    if mode == MULTI_INSTANCE:
        server_cmd: object = {str(n): build_instance_cmds(spec, tier, n, 0) for n in spec.np_list}
        placement: dict = {str(n): [{"name": p.name, **_placement_dict(p)}
                                    for p in instance_placements(tier, n)]
                           for n in spec.np_list}
    else:
        server_cmd = build_server_cmd(spec, tier, 0)
        placement = _placement_dict(spec.tier(tier))
    return {
        "schema": RECEIPT_SCHEMA,
        "receipt_id": path.stem,
        "card_id": spec.card_id,
        "tier": tier,
        "serving_mode": mode,
        "binary": str(BINARY), "commit": BINARY_COMMIT, "build": BINARY_BUILD,
        "model_path": spec.model_path,
        "server_cmd": server_cmd,
        "env": {**CANONICAL_ENV, **spec.extra_env},
        "placement": placement,
        "grid": {"np": list(spec.np_list), "depths": [list(d) for d in spec.depths]},
        "gates": {"min_overlap_s": MIN_OVERLAP_S, "min_overlap_toks": MIN_OVERLAP_TOKS,
                  "cache_hit_min_ratio": CACHE_HIT_MIN_RATIO},
        "caveats": list(spec.caveats),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "cells": {},
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", choices=[*MODELS, "all"], required=True)
    ap.add_argument("--tier", choices=list(TIERS), default="48t")
    ap.add_argument("--serving-mode", choices=["auto", *SERVING_MODES], default="auto",
                    help="auto = per-model default (multi-instance except DS41F)")
    ap.add_argument("--port", type=int, default=18410,
                    help="multi-instance uses port..port+np-1")
    ap.add_argument("--server-url", help="use an already-running server (single-server only)")
    ap.add_argument("--receipt-dir", type=Path, default=DEFAULT_RECEIPT_DIR)
    ap.add_argument("--n-predict", type=int, default=DEFAULT_CONC_N_PREDICT)
    ap.add_argument("--spec-panel", type=int, default=1,
                    help="N>1: run N fixed continuations (code/structured/prose, cycling) per "
                         "cell and report the median decode t/s (default 1 = legacy)")
    ap.add_argument("--wait-for-clear", action="store_true")
    ap.add_argument("--sync-catalog", action="store_true")
    ap.add_argument("--sync-only", action="store_true", help="validate & sync existing receipts")
    ap.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    ap.add_argument("--mirror", type=Path, default=CATALOG_MIRROR)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print commands and exit")
    a = ap.parse_args(argv)
    if a.spec_panel < 1:
        ap.error("--spec-panel must be >= 1")

    ids = list(MODELS) if "all" in a.model else list(dict.fromkeys(a.model))
    receipts: dict[str, dict] = {}
    for card_id in ids:
        spec = MODELS[card_id]
        try:
            mode = resolve_serving_mode(spec, a.serving_mode)
        except ValueError as e:
            ap.error(str(e))
        if mode == MULTI_INSTANCE and a.server_url and not (a.dry_run or a.sync_only):
            ap.error("--server-url is single-server only")
        path = receipt_path_for(card_id, a.tier, a.receipt_dir, mode)
        if a.dry_run:
            env = " ".join(f"{k}={v}" for k, v in {**CANONICAL_ENV, **spec.extra_env}.items())
            if mode == MULTI_INSTANCE:
                for n in spec.np_list:
                    for cmd in build_instance_cmds(spec, a.tier, n, a.port):
                        print(f"[np={n}]", env, " ".join(cmd))
            else:
                print(env, " ".join(build_server_cmd(spec, a.tier, a.port)))
            print(f"  -> {path} ({len(spec.grid)} cells, {mode})")
            continue
        receipt = load_or_init_receipt(path, spec, a.tier, mode)
        if a.spec_panel > 1 and not a.sync_only:
            receipt["spec_panel_size"] = a.spec_panel
            receipt["spec_panel_domains"] = [d for d, _ in spec_panel(a.spec_panel)]
            receipt["spec_panel_aggregation"] = "median"
        if not a.sync_only:
            if spec.tier(a.tier).is_wide and not a.server_url:
                contention_guard(a.wait_for_clear)
            proc = None
            try:
                if mode == MULTI_INSTANCE:
                    def launcher(n: int, spec: ModelSpec = spec, path: Path = path):
                        return launch_instances(spec, a.tier, n, a.port, path.parent, path.stem)
                    MultiInstanceCollector(spec, launcher, receipt, path,
                                           n_predict=a.n_predict,
                                           spec_panel_size=a.spec_panel).run()
                else:
                    if a.server_url:
                        srv = Server(a.server_url)
                    else:
                        proc, srv = launch_server(spec, a.tier, a.port,
                                                  path.with_suffix(".server.log"))
                    Collector(spec, srv, receipt, path, n_predict=a.n_predict,
                              spec_panel_size=a.spec_panel).run()
            finally:
                if proc is not None:
                    stop_server(proc)
                if card_id == "cpu-deepseek-v41-flash" and not a.server_url:
                    subprocess.run(
                        [
                            sys.executable,
                            "/workspace/scripts/session/preflight_membw_numa.py",
                            "--reclaim-dir",
                            str(Path(spec.model_path).parent),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
        try:
            validate_receipt_complete(receipt, spec)
        except ReceiptIncompleteError as e:
            print(f"[INCOMPLETE] {e}", file=sys.stderr)
            if a.sync_catalog or a.sync_only:
                return 2
            continue
        print(f"[COMPLETE] {card_id}: {len(spec.grid)}/{len(spec.grid)} cells ({mode}) -> {path}")
        receipts[card_id] = receipt
        if a.sync_catalog or a.sync_only:
            sync_catalog({card_id: receipt}, a.catalog, None if a.no_mirror else a.mirror)
            print(f"[SYNC] {card_id} -> {a.catalog}"
                  + ("" if a.no_mirror else f" + {a.mirror}"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
