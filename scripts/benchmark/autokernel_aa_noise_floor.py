#!/usr/bin/env python3
"""Measure the screening instrument's noise floor by running it against ITSELF.

WHY THIS EXISTS
---------------
The loop nominated candidates against a 3% threshold without ever measuring what 3%
means on its own instrument. It could not: a mismatched estimator was injecting
+2.014pp on every run (fixed, research c3034ede), and the workload dispatched Q5_0
rather than production's Q4_K (fixed, research abcdf787).

An A/A run is the same binary against the same binary. Every non-zero effect it
reports is noise BY CONSTRUCTION, so the distribution of those effects is the floor
below which no candidate result means anything. Without it, "+2.5%" is a number with
no scale.

DESIGN, taken from scripts/benchmark/mmq_mfma_recheck.py -- the 154-line harness that
produced this project's actual decision-grade results:

  * arms ALTERNATE rather than running in blocks, so drift over the window hits both
    arms equally instead of loading onto whichever ran second;
  * one estimator on BOTH arms (median/median), matching the corrected producer;
  * the full sample vector is printed, not just the median, because the failure mode
    that produced a bogus +46.9% was BIMODALITY, which a median hides;
  * a max/min spread check flags a suspect arm;
  * GPU residency is PROVEN -- VRAM sampled DURING the run and the KFD process count
    -- because "I invoked the HIP build" is not evidence of a HIP run and ldd cannot
    supply it (llama.cpp dlopens libggml-hip.so).

It holds the mi210_0 flock for the whole window and never signals a process it did
not start.
"""
from __future__ import annotations

import argparse
import fcntl
from importlib import util as importlib_util
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from typing import Any

DEVICE_LOCK = Path("/mnt/raid0/llm/tmp/gpu_device.mi210_0.lock")
VRAM_SYSFS = Path("/sys/class/drm/card2/device/mem_info_vram_used")
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
CPU_LIST = "184-191"

# Import only the dependency-free unit leaf; the benchmark script remains standalone.
_FLOOR_UNITS_PATH = (Path(__file__).resolve().parents[1] /
                     "kernel_rnd/autokernel/loop/floor_units.py")
_FLOOR_UNITS_SPEC = importlib_util.spec_from_file_location("_aa_floor_units", _FLOOR_UNITS_PATH)
if _FLOOR_UNITS_SPEC is None or _FLOOR_UNITS_SPEC.loader is None:
    raise RuntimeError(f"cannot load floor-unit vocabulary: {_FLOOR_UNITS_PATH}")
_FLOOR_UNITS = importlib_util.module_from_spec(_FLOOR_UNITS_SPEC)
_FLOOR_UNITS_SPEC.loader.exec_module(_FLOOR_UNITS)

# Each recorded sample is one fresh llama-bench subprocess invocation.
SAMPLE_UNIT = _FLOOR_UNITS.UNIT_PROCESS

# AK-XRAY-SALVAGE-AND-INVARIANCE-GATES-1: CONTROL_VARIANCE precedence gate for A/A controls.
# Evaluated BEFORE any paired speedup inference; delegates to the pure-stdlib state machine.
def control_variance_precedes_speedup(control: list[float]) -> dict:
    spec = importlib_util.spec_from_file_location(
        "_aa_xray_salvage", Path(__file__).resolve().parents[1] /
        "kernel_rnd/autokernel/loop/xray_salvage_invariance.py")
    if spec is None or spec.loader is None:
        return {"stable": False, "reason": "gate_module_unloadable"}
    mod = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.evaluate_control_variance(control)


# ---------------------------------------------------------------------------
# EV-GREEDY-NOISE-RECEIPT-1: provenance + cross-device floor helpers (pure stdlib)
# Constants from arXiv:2612.01085v1 Study B.
# ---------------------------------------------------------------------------
STUDY_B_SAME_DEVICE_AA_FLOOR_PCT = (0.0, 0.013)
STUDY_B_CROSS_DEVICE_FLOOR_PCT = (3.8, 5.0)
REQUIRED_PROVENANCE_FIELDS = ("device", "concurrency", "request_order_seed", "cache_state",
                              "same_device_aa_flip_rate_floor", "same_device_aa_n")


def build_receipt_provenance(*, device: str, concurrency: int,
                             request_order_seed: int | str, cache_state: str,
                             same_device_aa_flip_rate_floor: float,
                             same_device_aa_n: int) -> dict[str, Any]:
    return {"device": device, "concurrency": concurrency,
            "request_order_seed": request_order_seed, "cache_state": cache_state,
            "same_device_aa_flip_rate_floor": same_device_aa_flip_rate_floor,
            "same_device_aa_n": same_device_aa_n}


def _present(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def validate_receipt_provenance(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed: returns (is_valid, missing_fields)."""
    nested = receipt.get("provenance") if isinstance(receipt, Mapping) else None
    src: Mapping[str, Any] = nested if isinstance(nested, Mapping) else receipt
    missing: list[str] = []
    for name in REQUIRED_PROVENANCE_FIELDS:
        value = src.get(name)
        if name == "concurrency" and value is None:
            value = src.get("np")
        if name in ("concurrency", "same_device_aa_n"):
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif name == "same_device_aa_flip_rate_floor":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            ok = _present(value) or (name == "request_order_seed"
                                     and isinstance(value, int) and not isinstance(value, bool))
        if not ok:
            missing.append(name)
    return (not missing, missing)


def normalize_device_family(device: str) -> str:
    key = str(device).strip().lower()
    if any(t in key for t in ("mi210", "rocm", "gfx90a")):
        return "mi210"
    if any(t in key for t in ("epyc", "cpu", "zen5")):
        return "epyc_cpu"
    return key


def validate_comparison_floor(arm_a_device: str, arm_b_device: str, *, floor_scope: str,
                              same_device_aa_floor_pct: float | None = None,
                              cross_device_floor_pct: float | None = None) -> tuple[bool, str]:
    """Fail-closed: cross-device comparisons may not use the same-device A/A floor."""
    fam_a, fam_b = normalize_device_family(arm_a_device), normalize_device_family(arm_b_device)
    scope = str(floor_scope).strip().lower()
    if fam_a != fam_b:
        if scope in ("same_device", "single_device"):
            return False, (f"cross-device comparison {fam_a} vs {fam_b} cannot be judged "
                           f"against a {scope} A/A floor "
                           f"({STUDY_B_SAME_DEVICE_AA_FLOOR_PCT[0]}-"
                           f"{STUDY_B_SAME_DEVICE_AA_FLOOR_PCT[1]}% vs cross-device "
                           f"{STUDY_B_CROSS_DEVICE_FLOOR_PCT[0]}-"
                           f"{STUDY_B_CROSS_DEVICE_FLOOR_PCT[1]}%, arXiv:2612.01085v1 Study B)")
        if scope != "cross_device":
            return False, f"unknown floor_scope {floor_scope!r}"
        if cross_device_floor_pct is None:
            return False, "cross_device floor requires explicit cross_device_floor_pct"
        return True, "ok: cross-device comparison with cross-device floor"
    if scope not in ("same_device", "single_device"):
        return False, f"same-device comparison needs same_device scope, got {floor_scope!r}"
    if same_device_aa_floor_pct is None:
        return False, "same_device floor requires explicit same_device_aa_floor_pct"
    return True, "ok: same-device comparison with same-device A/A floor"


def find_global_rng_calls(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """AST scan for global-RNG use: random.<fn> (not Random) / np.random.<fn> (not
    default_rng/RandomState/Generator)."""
    import ast
    allowed_np = {"default_rng", "RandomState", "Generator"}
    hits: list[dict[str, Any]] = []
    for path in paths:
        path = Path(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            base = node.value
            if isinstance(base, ast.Name) and base.id == "random" and node.attr != "Random":
                hits.append({"file": str(path), "line": node.lineno, "call": f"random.{node.attr}"})
            elif (isinstance(base, ast.Attribute) and base.attr == "random"
                  and isinstance(base.value, ast.Name) and base.value.id in ("np", "numpy")
                  and node.attr not in allowed_np):
                hits.append({"file": str(path), "line": node.lineno,
                             "call": f"{base.value.id}.random.{node.attr}"})
    return hits


def read_vram() -> int:
    try:
        return int(VRAM_SYSFS.read_text().strip())
    except (OSError, ValueError):
        return -1


def kfd_count() -> int:
    try:
        return len(list(KFD_PROC.iterdir()))
    except OSError:
        return -1


class ResidencySampler:
    """Sample VRAM and KFD DURING the run.

    A sample taken after the process exits proves nothing -- llama-bench frees its
    allocation on the way out, which is exactly why a post-hoc reading of 0% VRAM is
    the NORMAL result and not evidence of a CPU run.
    """

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_vram = 0
        self.peak_kfd = 0
        self.samples = 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_vram = max(self.peak_vram, read_vram())
            self.peak_kfd = max(self.peak_kfd, kfd_count())
            self.samples += 1
            self._stop.wait(self.interval)

    def __enter__(self) -> "ResidencySampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def run_bench(binary: Path, model: Path, *, pp: int, tg: int,
              reps: int = 1) -> tuple[dict[str, float], dict[str, int]]:
    """One llama-bench invocation, with residency proven while it runs."""
    argv = ["taskset", "-c", CPU_LIST, "numactl", "--interleave=all",
            str(binary), "-m", str(model), "-p", str(pp), "-n", str(tg),
            "-r", str(reps), "-ngl", "99", "-fa", "1", "-o", "json"]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{binary.parent}:/opt/rocm/lib"
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)

    with ResidencySampler() as sampler:
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=3600, env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"llama-bench rc={completed.returncode}: "
                           f"{completed.stderr[-400:]}")
    try:
        rows = json.loads(completed.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"llama-bench emitted non-JSON: {completed.stdout[:300]}")

    metrics = {}
    for row in rows:
        key = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg{row['n_gen']}"
        metrics[key] = float(row["avg_ts"])
    residency = {"peak_vram_bytes": sampler.peak_vram,
                 "peak_kfd_processes": sampler.peak_kfd,
                 "residency_samples": sampler.samples}
    return metrics, residency


def spread_flag(samples: list[float]) -> str:
    if not samples or min(samples) <= 0:
        return ""
    ratio = max(samples) / min(samples)
    return f"  ** SUSPECT max/min={ratio:.2f}x (bimodal?)" if ratio > 1.3 else ""


def summarise(label: str, arm_a: list[float], arm_b: list[float]) -> dict:
    """Both arms are the same binary, so every effect here is noise."""
    median_a, median_b = st.median(arm_a), st.median(arm_b)
    effect = (median_b / median_a - 1.0) * 100.0
    paired = [(b / a - 1.0) * 100.0 for a, b in zip(arm_a, arm_b)]
    abs_paired = sorted(abs(value) for value in paired)
    p95 = abs_paired[max(0, int(round(0.95 * len(abs_paired))) - 1)] if abs_paired else 0.0

    print(f"\n  {label}")
    print(f"    arm A  median {median_a:10.3f}  n={len(arm_a)}  "
          f"{[round(v, 2) for v in sorted(arm_a)]}{spread_flag(arm_a)}")
    print(f"    arm B  median {median_b:10.3f}  n={len(arm_b)}  "
          f"{[round(v, 2) for v in sorted(arm_b)]}{spread_flag(arm_b)}")
    print(f"    median/median effect (should be ~0): {effect:+.3f}%")
    print(f"    per-pair |effect|: p95 = {p95:.3f}%   max = "
          f"{max(abs_paired) if abs_paired else 0.0:.3f}%")
    print(f"    NOISE FLOOR (p95 of |paired effect|): {p95:.3f}%")
    return {"surface": label, "median_a": median_a, "median_b": median_b,
            "median_over_median_effect_pct": effect,
            "paired_effects_pct": paired,
            "noise_floor_p95_pct": p95,
            "noise_floor_max_pct": max(abs_paired) if abs_paired else 0.0,
            "samples_a": arm_a, "samples_b": arm_b, "pairs": len(paired)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True, help="llama-bench path")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=20,
                        help="alternating A/A pairs (default 20)")
    parser.add_argument("--reps", type=int, default=9,
                        help="llama-bench -r per invocation. Defaults to 9 to match "
                             "the loop's own --calls 9 shape, so the floor "
                             "characterises the instrument as the loop uses it.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="MI210")
    parser.add_argument("--concurrency", "--np", dest="concurrency", type=int, default=1)
    parser.add_argument("--request-order-seed", default="0")
    parser.add_argument("--cache-state", default="warm")
    parser.add_argument("--aa-flip-rate-floor", type=float, default=0.0)
    args = parser.parse_args(argv)

    if not args.binary.is_file():
        print(f"REFUSED: no llama-bench at {args.binary}", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"REFUSED: no model at {args.model}", file=sys.stderr)
        return 2

    # The claim is ACQUIRED, never observed. Held for the whole window.
    lock_handle = DEVICE_LOCK.open("a")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"REFUSED: mi210_0 is claimed by another holder ({DEVICE_LOCK})",
              file=sys.stderr)
        return 3

    started = time.time()
    baseline_vram = read_vram()
    print(f"claim acquired  baseline VRAM {baseline_vram / 2**30:.3f} GB  "
          f"KFD procs {kfd_count()}")
    print(f"binary {args.binary}\nmodel  {args.model}")

    surfaces = [("prefill pp512", 512, 0), ("decode tg128", 0, 128)]
    results, residency_proofs = [], []
    try:
        for label, pp, tg in surfaces:
            key = f"pp{pp}" if pp else f"tg{tg}"
            arm_a: list[float] = []
            arm_b: list[float] = []
            print(f"\n[{time.strftime('%H:%M:%S')}] {label} — {args.pairs} "
                  f"ALTERNATING A/A pairs")
            for index in range(args.pairs):
                for arm, sink in (("A", arm_a), ("B", arm_b)):
                    try:
                        metrics, residency = run_bench(args.binary, args.model,
                                                       pp=pp, tg=tg, reps=args.reps)
                        sink.append(metrics[key])
                        residency_proofs.append(residency)
                    except Exception as exc:                      # noqa: BLE001
                        print(f"    pair {index} arm {arm}: FAILED {exc}")
            if arm_a and arm_b:
                results.append(summarise(label, arm_a, arm_b))
    finally:
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()

    resident = [proof for proof in residency_proofs if proof["peak_vram_bytes"] > 2**30]
    proof = {
        "invocations": len(residency_proofs),
        "invocations_with_vram_above_1GiB": len(resident),
        "peak_vram_bytes": max((p["peak_vram_bytes"] for p in residency_proofs),
                               default=0),
        "peak_kfd_processes": max((p["peak_kfd_processes"] for p in residency_proofs),
                                  default=0),
        "baseline_vram_bytes": baseline_vram,
    }
    print(f"\nGPU RESIDENCY: {proof['invocations_with_vram_above_1GiB']}/"
          f"{proof['invocations']} invocations sampled >1 GiB VRAM while running; "
          f"peak {proof['peak_vram_bytes'] / 2**30:.2f} GB, "
          f"peak KFD procs {proof['peak_kfd_processes']}")
    if not resident:
        print("  WARNING: no invocation was sampled resident. Treat every number "
              "above as unproven -- this may not have run on the GPU at all.")

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "epyc.autokernel.aa_noise_floor.v1",
        "authority": "instrument_characterisation_not_a_claim",
        "unit": SAMPLE_UNIT,
        "binary": str(args.binary), "model": str(args.model),
        "pairs": args.pairs, "reps_per_invocation": args.reps, "elapsed_s": round(time.time() - started, 1),
        "results": results, "gpu_residency": proof,
        "provenance": build_receipt_provenance(
            device=args.device, concurrency=args.concurrency,
            request_order_seed=(int(args.request_order_seed)
                                if str(args.request_order_seed).lstrip("-").isdigit()
                                else args.request_order_seed),
            cache_state=args.cache_state,
            same_device_aa_flip_rate_floor=args.aa_flip_rate_floor,
            same_device_aa_n=args.pairs),
    }
    (args.out / "aa-noise-floor.json").write_text(json.dumps(payload, indent=2),
                                                  encoding="utf-8")
    print(f"\nwrote {args.out / 'aa-noise-floor.json'}  "
          f"({payload['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
