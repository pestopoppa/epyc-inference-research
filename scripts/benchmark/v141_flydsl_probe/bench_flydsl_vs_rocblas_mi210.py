"""Offline by default. For a later isolated MI210 run use --candidate MODULE.

MODULE.launch(a,b,out) must enqueue FlyDSL GEMM on the current PyTorch HIP
stream, overwriting contiguous FP32 out with row-major a @ b. Compile during
warmup. The caller supplies the separately reviewed gfx90a kernel and isolation.
"""

import argparse
import ctypes as ct
import importlib
import json
import math
import os
from fractions import Fraction
from statistics import median

from flydsl_gfx90a_layout_oracle import probe_host_toolchain, verify_swizzle

MIN_RATIO = Fraction(102, 100)


def evaluate(pairs):
    """Use median of within-pair throughput ratios, including exact boundary."""
    ratios = []
    for baseline, candidate in pairs:
        if not all(math.isfinite(x) and x > 0 for x in (baseline, candidate)):
            raise ValueError("invalid event timing")
        ratios.append(Fraction(str(baseline)) / Fraction(str(candidate)))
    ratio = median(ratios)
    return {
        "pairs_ms": pairs,
        "speedup_pct": float(100 * (ratio - 1)),
        "status": "futility_stop" if ratio < MIN_RATIO else "continue",
    }


def paired_samples(baseline, candidate, time_ms, count):
    calls = (baseline, candidate)
    pairs = []
    for i in range(count):
        order = (i % 2, 1 - i % 2)
        pair = [None, None]
        for j in order:
            pair[j] = time_ms(calls[j])
        pairs.append(pair)
    return pairs


def check(status):
    if status:
        raise RuntimeError(f"rocBLAS status {status}")


def measure(args, library):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("requires one visible HIP device")
    gpu = torch.cuda.get_device_properties(0)
    if "MI210" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("requires MI210 gfx90a")
    os.environ["FLYDSL_GPU_ARCH"] = "gfx90a"
    launch = importlib.import_module(args.candidate).launch
    m, n, k = args.shape
    dtype, code = {"fp16": (torch.float16, 150), "bf16": (torch.bfloat16, 168)}[
        args.dtype
    ]
    # Bounded integer products are exact in FP32 for the usual prefill sizes.
    generator = torch.Generator(device="cuda").manual_seed(141)

    def matrix(rows, cols):
        return torch.randint(
            -2, 3, (rows, cols), generator=generator, device="cuda", dtype=torch.int32
        ).to(dtype)

    a, b = matrix(m, k), matrix(k, n)
    ref = torch.full((m, n), math.nan, device="cuda", dtype=torch.float32)
    out = torch.full_like(ref, math.nan)
    lib = ct.CDLL(library)
    ptr = ct.c_void_p
    handle = ptr()
    one, zero = ct.c_float(1), ct.c_float(0)
    # Column-major rocBLAS computes C^T = B^T A^T. FP32 C/D and compute.
    params = (
        handle,
        111,
        111,
        n,
        m,
        k,
        ct.byref(one),
        ptr(b.data_ptr()),
        code,
        n,
        ptr(a.data_ptr()),
        code,
        k,
        ct.byref(zero),
        ptr(ref.data_ptr()),
        151,
        n,
        ptr(ref.data_ptr()),
        151,
        n,
        151,
        0,
        0,
        0,
    )

    def baseline():
        check(lib.rocblas_gemm_ex(*params))

    def candidate():
        launch(a, b, out)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def time_ms(call):
        start.record()
        call()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    check(lib.rocblas_create_handle(ct.byref(handle)))
    try:
        check(
            lib.rocblas_set_stream(handle, ptr(torch.cuda.current_stream().cuda_stream))
        )
        for _ in range(5):
            baseline()
            candidate()

        def verify():
            if not torch.isfinite(ref).all().item() or not torch.equal(ref, out):
                raise ValueError("nonfinite or mismatched GEMM output")

        verify()
        samples = paired_samples(baseline, candidate, time_ms, args.pairs)
        verify()
        return evaluate(samples)
    finally:
        check(lib.rocblas_destroy_handle(handle))


def run(args):
    probe = probe_host_toolchain()
    dry = args.dry_run or not args.candidate
    receipt = {
        "task": "V141-FLYDSL-GFX90A-A16W16-PROBE-1",
        "target": "gfx90a",
        "wave": 64,
        "loop_held": True,
        "dry_run": dry,
        "shape": args.shape,
        "dtype": args.dtype,
        "candidate": args.candidate,
        "baseline": "rocblas_gemm_ex",
        "pair_order": ["rocblas", "flydsl"],
        "requested_pairs": args.pairs,
        "minimum_speedup_pct": 2,
        "toolchain_probe": probe,
        "measurement": None,
    }
    if not verify_swizzle():
        receipt.update(status="invalid_layout")
    elif probe["missing"]:
        receipt.update(status=probe["classification"], reason=probe["missing"])
    elif dry:
        receipt.update(status="dry_run")
    elif os.getenv("HIP_VISIBLE_DEVICES") == "-1":
        receipt.update(status="disabled")
    else:
        try:
            result = measure(args, probe["paths"]["rocblas_library"])
        except (
            ImportError,
            OSError,
            AttributeError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            receipt.update(
                status="benchmark_error", reason=f"{type(exc).__name__}: {exc}"
            )
        else:
            receipt.update(measurement_fields(result))
    return receipt


def measurement_fields(result):
    fields = {"status": result["status"], "measurement": result}
    if result["status"] == "futility_stop":
        fields.update(
            classification="compiler_gap", reason="median paired speedup below 2%"
        )
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--candidate", help="FlyDSL launch module (enables live mode unless --dry-run)"
    )
    parser.add_argument(
        "--shape", type=int, nargs=3, metavar=("M", "N", "K"), default=[2048] * 3
    )
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    if min(args.shape) < 2048 or max(args.shape) >= 2**31 or args.pairs < 1:
        parser.error(
            "require M,N,K >= 2048 within rocBLAS int32 range and positive pairs"
        )
    receipt = run(args)
    print(json.dumps(receipt, allow_nan=False))
    return int(receipt["status"] in {"benchmark_error", "invalid_layout", "disabled"})


if __name__ == "__main__":
    raise SystemExit(main())
