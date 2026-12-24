#!/usr/bin/env python3
"""DS41F-HYBRID-SWAP-ROOFLINE-1 zero-inference planner/harness.

Cooling-safe: 48T on Nodes 2+3 only. 96T / Nodes 0-1 refused unless
--unsafe-allow-96t-override. --dry-run never launches anything or touches GPUs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "epyc.ds41f_hybrid_swap_roofline.v1"
GIB = 1 << 30
SAFE_CPUS = (48, 95)
SAFE_THREADS = 48
DEFAULT_GGUF_DIR = (
    "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4"
)
ARMS = ("arm_cpu48", "arm_hybrid48_1gpu", "arm_hybrid48_2gpu")
ARM_GPUS = {"arm_cpu48": [], "arm_hybrid48_1gpu": [1], "arm_hybrid48_2gpu": [0, 1]}
GPU_BUDGET_GIB = 60.0  # usable per MI210 (64 GiB minus runtime/KV headroom)
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")


class CoolingSafetyError(ValueError):
    pass


def parse_cpu_set(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def check_cooling_safety(threads: int, cpus: str, unsafe: bool = False) -> list[str]:
    """Raise CoolingSafetyError on unsafe config; return warnings if overridden."""
    cpuset = parse_cpu_set(cpus)
    problems = []
    if threads > SAFE_THREADS:
        problems.append(f"threads={threads} > {SAFE_THREADS}")
    if any(c < SAFE_CPUS[0] or c > SAFE_CPUS[1] for c in cpuset):
        problems.append(f"cpus {cpus} touch Nodes 0/1 (0-47) or are out of range")
    if not problems:
        return []
    if not unsafe:
        raise CoolingSafetyError(
            "REFUSED (cooling): " + "; ".join(problems)
            + ". 96T/Nodes 0-1 forbidden until cooling resolved; "
            "needs --unsafe-allow-96t-override."
        )
    return ["WARNING: --unsafe-allow-96t-override active: " + "; ".join(problems)]


def read_tensor_sizes(gguf_dir: str) -> dict[str, int]:
    """Header-only read of tensor name -> bytes across all shards."""
    import gguf  # local import: only needed for real GGUFs

    sizes: dict[str, int] = {}
    for shard in sorted(Path(gguf_dir).glob("*.gguf")):
        for t in gguf.GGUFReader(str(shard)).tensors:
            sizes[t.name] = int(t.n_bytes)
    return sizes


def plan_offload(sizes: dict[str, int], n_gpu: int,
                 budget_gib: float = GPU_BUDGET_GIB) -> dict:
    """Greedy fit: per layer non-expert tensors first (attn/shared/dense), then
    routed-expert tensors (hot-first = lowest layer index) while under budget."""
    budget = int(budget_gib * GIB) * n_gpu
    total = sum(sizes.values())
    if n_gpu == 0:
        return {"n_gpu": 0, "budget_bytes": 0, "gpu_bytes": 0, "total_bytes": total,
                "ngl": 0, "ot_overrides": [], "resident_layers": [],
                "expert_layers_on_gpu": [], "fits": True}
    layers: dict[int, dict[str, int]] = {}
    nonlayer = 0
    for name, n in sizes.items():
        m = _BLK.match(name)
        if not m:
            nonlayer += n
            continue
        kind = "exp" if "_exps" in m.group(2) else "dense"
        d = layers.setdefault(int(m.group(1)), {"dense": 0, "exp": 0})
        d[kind] += n
    used = 0
    resident: list[int] = []
    for i in sorted(layers):
        if used + layers[i]["dense"] > budget:
            break
        used += layers[i]["dense"]
        resident.append(i)
    exp_gpu: list[int] = []
    for i in resident:
        if used + layers[i]["exp"] <= budget:
            used += layers[i]["exp"]
            exp_gpu.append(i)
    cpu_exp = [i for i in resident if i not in exp_gpu]
    ot = []
    if cpu_exp:
        ot = [rf"blk\.({'|'.join(map(str, cpu_exp))})\.ffn_.*_exps\.=CPU"]
    if len(resident) < len(layers):
        ot.append(rf"blk\.({'|'.join(str(i) for i in sorted(layers) if i not in resident)})\..*=CPU")
    return {"n_gpu": n_gpu, "budget_bytes": budget, "gpu_bytes": used,
            "total_bytes": total, "ngl": len(resident), "ot_overrides": ot,
            "resident_layers": resident, "expert_layers_on_gpu": exp_gpu,
            "n_layers": len(layers), "fits": used <= budget}


def break_even_calls(swap_cost_s: float, t_cpu_s: float, t_hyb_s: float) -> float:
    """Smallest N with N*(t_cpu - t_hyb) >= C. inf if hybrid is not faster."""
    gain = t_cpu_s - t_hyb_s
    if swap_cost_s <= 0:
        return 0.0
    if gain <= 0:
        return math.inf
    return swap_cost_s / gain


def break_even_ceil(swap_cost_s: float, t_cpu_s: float, t_hyb_s: float):
    n = break_even_calls(swap_cost_s, t_cpu_s, t_hyb_s)
    return None if math.isinf(n) else math.ceil(n)


def build_command(arm: str, model: str, threads: int, cpus: str, plan: dict,
                  split_mode: str, ctx: int, unsafe: bool) -> dict:
    gpus = ARM_GPUS[arm]
    env = {"HIP_VISIBLE_DEVICES": ",".join(map(str, gpus)) if gpus else "-1"}
    pin = ["taskset", "-c", cpus]
    if not unsafe:
        pin = ["numactl", "--cpunodebind=2,3", "--interleave=2,3"] + pin
    cmd = pin + ["llama-bench", "-m", model, "-t", str(threads),
                 "-ngl", str(plan["ngl"]), "-p", "512", "-n", "128",
                 "-d", "1024,8192,32768"]
    if gpus:
        cmd += ["-sm", split_mode if len(gpus) > 1 else "none"]
        for o in plan["ot_overrides"]:
            cmd += ["-ot", o]
    return {"env": env, "argv": cmd, "ctx": ctx}


def build_plan(args, sizes: dict[str, int]) -> dict:
    warnings = check_cooling_safety(args.threads, args.cpus, args.unsafe_allow_96t_override)
    arms = {}
    for arm in ARMS:
        plan = plan_offload(sizes, len(ARM_GPUS[arm]), args.gpu_budget_gib)
        arms[arm] = {"gpus": ARM_GPUS[arm], "offload": plan,
                     "command": build_command(arm, args.model, args.threads, args.cpus,
                                              plan, args.split_mode, args.ctx,
                                              args.unsafe_allow_96t_override),
                     "measured": None}
    be = None
    if args.swap_cost_s is not None and args.t_cpu_s and args.t_hyb_s:
        be = {"swap_cost_s": args.swap_cost_s, "t_cpu_s": args.t_cpu_s,
              "t_hyb_s": args.t_hyb_s,
              "n_star": break_even_ceil(args.swap_cost_s, args.t_cpu_s, args.t_hyb_s),
              "formula": "N* = ceil(C / (t_cpu - t_hyb))"}
    return {"schema": SCHEMA,
            "kind": "dry_run_plan" if args.dry_run else "receipt",
            "model": args.model, "threads": args.threads, "cpus": args.cpus,
            "warnings": warnings, "arms": arms, "break_even": be,
            "measured_tok_s": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf-dir", default=DEFAULT_GGUF_DIR)
    ap.add_argument("--model", default=None, help="first shard (default: shard 1 in dir)")
    ap.add_argument("--threads", type=int, default=SAFE_THREADS)
    ap.add_argument("--cpus", default="48-95")
    ap.add_argument("--split-mode", choices=["layer", "row"], default="layer")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gpu-budget-gib", type=float, default=GPU_BUDGET_GIB)
    ap.add_argument("--swap-cost-s", type=float)
    ap.add_argument("--t-cpu-s", type=float, help="per-call wall time, CPU arm")
    ap.add_argument("--t-hyb-s", type=float, help="per-call wall time, hybrid arm")
    ap.add_argument("--dry-run", "--plan", dest="dry_run", action="store_true")
    ap.add_argument("--unsafe-allow-96t-override", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.model is None:
        args.model = str(Path(args.gguf_dir) / "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf")
    try:
        check_cooling_safety(args.threads, args.cpus, args.unsafe_allow_96t_override)
    except CoolingSafetyError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not args.dry_run:
        print("real execution mode is Kernel-Sprint-gated; use --dry-run", file=sys.stderr)
        return 3
    doc = build_plan(args, read_tensor_sizes(args.gguf_dir))
    for w in doc["warnings"]:
        print(w, file=sys.stderr)
    text = json.dumps(doc, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
