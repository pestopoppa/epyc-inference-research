#!/usr/bin/env python3
"""V141-HIP-VARSHAPE-VRAM-LEAK-AUDIT-1: 200-request variable-shape VRAM/RSS replay harness.

Live mode attaches to an ALREADY RUNNING llama-server (launched by the orchestrator on the MI210 with
--cache-ram 0 and a frozen n_ctx_checkpoints); it never starts or stops servers and never calls rocm-smi.
Per request it samples MI210 VRAM from the amdgpu sysfs counter and host RSS from /proc/<pid>/status.

--dry-run validates the schedule and gate code paths and writes a receipt with ZERO GPU touch: no sysfs,
no /dev/kfd, no network, no subprocess.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "v141.hip_varshape_vram_audit.receipt.v1"
BRIEF_ID = "V141-HIP-VARSHAPE-VRAM-LEAK-AUDIT-1"
LLAMA_COMMIT = "3be46ad2aeaff3f2907535607935b1ed50b7249c"

N_REQUESTS = 200
WARMUP = 20
PROMPT_MIN, PROMPT_MAX = 64, 16384
DECODE_MIN, DECODE_MAX = 16, 512
DEFAULT_SEED = 141

# Drift gate: max post-warmup drift must be <= 0 MiB after removing a declared measurement noise floor
# (amdgpu VRAM accounting moves in 2 MiB-ish steps; RSS has allocator jitter). The OLS slope over the
# post-warmup window must not exceed slope_tol MiB/request.
DEFAULT_NOISE_FLOOR_MIB = 2.0
DEFAULT_SLOPE_TOL_MIB_PER_REQ = 0.05


@dataclass(frozen=True)
class Request:
    idx: int
    prompt_len: int
    decode_len: int
    warmup: bool
    token_seed: int


def build_schedule(seed: int = DEFAULT_SEED, n: int = N_REQUESTS, warmup: int = WARMUP) -> list[Request]:
    """Deterministic variable-shape schedule.

    Warmup front-loads the extreme shapes (max/min prompt and decode) so high-water-mark owners
    (pool_vmm, h20, gdn caps, fattn rows registry) plateau inside the warmup window. The post-warmup
    window draws log-uniform prompt lengths and uniform decode lengths, so nearly every request is a
    distinct length (the vLLM-Ascend #27801 trigger).
    """
    if n <= warmup or warmup < 4:
        raise ValueError("need n > warmup >= 4")
    rng = random.Random(seed)
    lo, hi = math.log(PROMPT_MIN), math.log(PROMPT_MAX)
    shapes: list[tuple[int, int]] = [
        (PROMPT_MAX, DECODE_MAX),
        (PROMPT_MIN, DECODE_MIN),
        (PROMPT_MAX, DECODE_MIN),
        (PROMPT_MIN, DECODE_MAX),
    ]
    while len(shapes) < n:
        p = round(math.exp(rng.uniform(lo, hi)))
        d = rng.randint(DECODE_MIN, DECODE_MAX)
        shapes.append((min(max(p, PROMPT_MIN), PROMPT_MAX), d))
    return [
        Request(idx=i, prompt_len=p, decode_len=d, warmup=i < warmup, token_seed=rng.randrange(1 << 31))
        for i, (p, d) in enumerate(shapes)
    ]


def schedule_digest(schedule: list[Request]) -> str:
    blob = json.dumps([asdict(r) for r in schedule], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def validate_schedule(schedule: list[Request], warmup: int = WARMUP) -> dict:
    prompts = [r.prompt_len for r in schedule]
    decodes = [r.decode_len for r in schedule]
    post = [r for r in schedule if not r.warmup]
    errors = []
    if len(schedule) != N_REQUESTS:
        errors.append(f"expected {N_REQUESTS} requests, got {len(schedule)}")
    if sum(r.warmup for r in schedule) != warmup:
        errors.append("warmup split mismatch")
    if any(r.warmup != (r.idx < warmup) for r in schedule):
        errors.append("warmup is not a contiguous prefix")
    if not all(PROMPT_MIN <= p <= PROMPT_MAX for p in prompts):
        errors.append("prompt length out of range")
    if not all(DECODE_MIN <= d <= DECODE_MAX for d in decodes):
        errors.append("decode length out of range")
    if max(prompts[:warmup]) != PROMPT_MAX or max(decodes[:warmup]) != DECODE_MAX:
        errors.append("warmup does not reach max shape")
    info = {
        "n_requests": len(schedule),
        "n_warmup": sum(r.warmup for r in schedule),
        "n_post_warmup": len(post),
        "prompt_len_min": min(prompts),
        "prompt_len_max": max(prompts),
        "decode_len_min": min(decodes),
        "decode_len_max": max(decodes),
        "distinct_prompt_lens": len(set(prompts)),
        "distinct_decode_lens": len(set(decodes)),
        "post_warmup_distinct_prompt_lens": len({r.prompt_len for r in post}),
        "total_prompt_tokens": sum(prompts),
        "total_decode_tokens": sum(decodes),
        "errors": errors,
        "ok": not errors,
    }
    return info


def ols_slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    return sxy / sxx


def drift_gate(
    series_mib: list[float],
    warmup: int = WARMUP,
    noise_floor_mib: float = DEFAULT_NOISE_FLOOR_MIB,
    slope_tol: float = DEFAULT_SLOPE_TOL_MIB_PER_REQ,
) -> dict:
    """Gate one per-request series (MiB). baseline = warmup high-water mark (warmup must plateau)."""
    if len(series_mib) <= warmup:
        raise ValueError("series shorter than warmup")
    base = max(series_mib[:warmup])
    post = series_mib[warmup:]
    max_drift = max(post) - base
    excess = max(0.0, max_drift - noise_floor_mib)
    slope = ols_slope(post)
    slope_ok = slope <= slope_tol
    # projected end-of-window growth from the fitted slope must also stay inside the noise floor
    projected = slope * (len(post) - 1)
    projected_ok = projected <= noise_floor_mib
    return {
        "baseline_mib": base,
        "max_post_warmup_drift_mib": max_drift,
        "excess_drift_mib": excess,
        "ols_slope_mib_per_req": slope,
        "projected_growth_mib": projected,
        "noise_floor_mib": noise_floor_mib,
        "slope_tol_mib_per_req": slope_tol,
        "drift_ok": excess <= 0.0,
        "slope_ok": slope_ok,
        "projected_ok": projected_ok,
        "passed": excess <= 0.0 and slope_ok and projected_ok,
    }


# ----------------------------------------------------------------------------------------------- live mode only
def read_vram_used_mib(sysfs_path: str) -> float:
    with open(sysfs_path) as f:
        return int(f.read().strip()) / (1 << 20)


def read_rss_mib(pid: int) -> float:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(f"VmRSS missing for pid {pid}")


def make_prompt_tokens(req: Request, vocab_lo: int = 1000, vocab_hi: int = 30000) -> list[int]:
    rng = random.Random(req.token_seed)
    return [rng.randrange(vocab_lo, vocab_hi) for _ in range(req.prompt_len)]


def post_completion(url: str, req: Request, timeout: float) -> dict:
    body = {
        "prompt": make_prompt_tokens(req),
        "n_predict": req.decode_len,
        "ignore_eos": True,
        "cache_prompt": False,
        "temperature": 0.0,
        "seed": req.token_seed,
    }
    r = urllib.request.Request(
        url.rstrip("/") + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        out = json.loads(resp.read())
    return {"tokens_predicted": out.get("tokens_predicted"), "tokens_evaluated": out.get("tokens_evaluated")}


def run_live(args: argparse.Namespace, schedule: list[Request]) -> dict:
    if os.environ.get("HIP_VISIBLE_DEVICES") == "-1":
        raise SystemExit("live mode refused: HIP_VISIBLE_DEVICES=-1 (use --dry-run for offline validation)")
    if not (args.server_url and args.server_pid and args.vram_sysfs):
        raise SystemExit("live mode needs --server-url, --server-pid and --vram-sysfs")
    samples = []
    for req in schedule:
        t0 = time.monotonic()
        res = post_completion(args.server_url, req, args.timeout)
        time.sleep(args.settle_s)
        samples.append(
            {
                **asdict(req),
                **res,
                "latency_s": time.monotonic() - t0,
                "vram_mib": read_vram_used_mib(args.vram_sysfs),
                "rss_mib": read_rss_mib(args.server_pid),
            }
        )
        if res.get("tokens_evaluated") not in (None, req.prompt_len):
            raise SystemExit(f"request {req.idx}: tokens_evaluated {res['tokens_evaluated']} != {req.prompt_len}")
    vram = drift_gate([s["vram_mib"] for s in samples], WARMUP, args.noise_floor_mib, args.slope_tol)
    rss = drift_gate([s["rss_mib"] for s in samples], WARMUP, args.rss_noise_floor_mib, args.slope_tol)
    return {"samples": samples, "vram_gate": vram, "rss_gate": rss, "passed": vram["passed"] and rss["passed"]}


# ----------------------------------------------------------------------------------------------------- CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="validate schedule + gate, zero GPU touch")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=Path("v141_varshape_receipt.json"))
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--vram-sysfs", default=None, help="e.g. /sys/class/drm/card1/device/mem_info_vram_used")
    ap.add_argument("--noise-floor-mib", type=float, default=DEFAULT_NOISE_FLOOR_MIB)
    ap.add_argument("--rss-noise-floor-mib", type=float, default=16.0)
    ap.add_argument("--slope-tol", type=float, default=DEFAULT_SLOPE_TOL_MIB_PER_REQ)
    ap.add_argument("--settle-s", type=float, default=0.25)
    ap.add_argument("--timeout", type=float, default=600.0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    schedule = build_schedule(args.seed)
    sched_info = validate_schedule(schedule)
    receipt = {
        "schema": SCHEMA,
        "brief_id": BRIEF_ID,
        "llama_cpp_commit": LLAMA_COMMIT,
        "mode": "dry-run" if args.dry_run else "live",
        "seed": args.seed,
        "warmup": WARMUP,
        "schedule_sha256": schedule_digest(schedule),
        "schedule_summary": sched_info,
        "env": {"HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES")},
        "required_server_config": {"cache_ram_mib": 0, "cache_prompt": False, "n_ctx_checkpoints": "frozen"},
    }
    if args.dry_run:
        flat = drift_gate([1000.0] * N_REQUESTS)
        leak = drift_gate([1000.0 + 0.5 * max(0, i - WARMUP) for i in range(N_REQUESTS)])
        receipt.update(
            gpu_touched=False,
            network_touched=False,
            gate_selftest={"flat_passed": flat["passed"], "leak_0p5_mib_per_req_failed": not leak["passed"]},
            passed=sched_info["ok"] and flat["passed"] and not leak["passed"],
        )
    else:
        if not sched_info["ok"]:
            raise SystemExit(f"schedule invalid: {sched_info['errors']}")
        receipt.update(gpu_touched=True, network_touched=True, **run_live(args, schedule))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "mode": receipt["mode"], "passed": receipt["passed"]}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
