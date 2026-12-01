#!/usr/bin/env python3
"""AK-CPU-KSHIFT-1 prep: KernelShift CPU bench harness plan (q8_0 vec_dot / iqk baseline). Offline by default."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "scripts" / "benchmark" / "preflight_membw.sh"
KERNEL_SHIFT_PIN = "610e835"
BASELINE_SYMBOLS = ("ggml_vec_dot_q8_0_q8_0", "iqk_mul_mat")
ISA_ARMS = {"avx2": ["-mavx2", "-mfma"], "avx512": ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"]}
QK8_0 = 32


def quantize_q8_0(x):
    """Block-quantize floats to (scale, int8[32]) blocks, like ggml q8_0."""
    blocks = []
    for i in range(0, len(x), QK8_0):
        b = x[i:i + QK8_0]
        d = max(abs(v) for v in b) / 127.0
        inv = 1.0 / d if d else 0.0
        blocks.append((d, [round(v * inv) for v in b]))
    return blocks


def vec_dot_q8_0_ref(a, b):
    return sum(da * db * sum(p * q for p, q in zip(qa, qb)) for (da, qa), (db, qb) in zip(a, b))


def sqnr_db(ref, test):
    num = sum(r * r for r in ref)
    den = sum((r - t) ** 2 for r, t in zip(ref, test))
    return math.inf if den == 0 else 10 * math.log10(num / den)


def synthetic_reduction_check(n=4096, seed=0, floor_db=30.0):
    """Quantized block dot vs float dot; also order-shuffled block reduction (A/A) must agree."""
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in range(n)]
    y = [rng.gauss(0, 1) for _ in range(n)]
    qx, qy = quantize_q8_0(x), quantize_q8_0(y)
    q = vec_dot_q8_0_ref(qx, qy)
    f = sum(a * b for a, b in zip(x, y))
    pairs = list(zip(qx, qy))
    rng.shuffle(pairs)
    q2 = vec_dot_q8_0_ref([p[0] for p in pairs], [p[1] for p in pairs])
    rel = abs(q - f) / math.sqrt(sum(a * a for a in x) * sum(b * b for b in y))
    return {"quant_dot": q, "float_dot": f, "aa_delta": abs(q - q2), "rel_err": rel,
            "ok": abs(q - q2) < 1e-6 * max(1.0, abs(q)) and rel < 10 ** (-floor_db / 20)}


def compile_plan(scratch="kernel-shift-scratch"):
    return {"kernel_shift_pin": KERNEL_SHIFT_PIN, "scratch_dir": scratch, "baseline_symbols": list(BASELINE_SYMBOLS),
            "isa_arms": {k: ["-O3", *v] for k, v in ISA_ARMS.items()},
            "instruction_count": "objdump -d <obj> | wc -l per arm",
            "preflight": str(PREFLIGHT), "preflight_present": PREFLIGHT.exists()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scratch", default="kernel-shift-scratch")
    a = ap.parse_args(argv)
    if a.dry_run:
        chk = synthetic_reduction_check()
        print(json.dumps({"plan": compile_plan(a.scratch), "synthetic": chk}))
        return 0 if chk["ok"] else 1
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        print("REFUSED: live bench requires WINDOW_CONFIRMED=1", file=sys.stderr)
        return 2
    if not PREFLIGHT.exists():
        print(f"BLOCKED: {PREFLIGHT} missing (membw precheck required)", file=sys.stderr)
        return 3
    print("live bench not implemented in prep harness", file=sys.stderr)  # pragma: no cover
    return 4  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
