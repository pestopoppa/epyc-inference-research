"""Offline by default. --run explicitly opts into a later hardware screen."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parents[1] / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import gfx90a_hazard_gate as hazard  # noqa: E402
from subcuber_winograd_ref import SHAPES, canary, model  # noqa: E402

BOX_ID = "V141-SUBCUBER-GFX90A-FP16-PREFILL-1"
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "subcuber_gfx90a_winograd.hip"
BINARY = ROOT / (SOURCE.stem + "_bench")
ISA = SOURCE.with_suffix(".s")


def evaluate_gate(speedup_pct, max_abs_err):
    if not (0 <= max_abs_err <= 0.01):
        return "STOP_NUMERICAL"
    if not math.isfinite(speedup_pct) or speedup_pct < 2:
        return "STOP_SCREEN_CUTOFF"
    if speedup_pct < 3:
        return "HOLD_FUTILITY"
    return "PROMOTE_V141"


def static_check():
    target = "amdgcn-amd-amdhsa--gfx90a"
    binary = BINARY.read_bytes() if BINARY.is_file() else None
    if binary is not None and not (
        binary.startswith(b"\x7fELF")
        and target.encode() in binary
        and b"rocblas_gemm_ex" in binary
        and os.access(BINARY, os.X_OK)
    ):
        raise ValueError("invalid gfx90a rocBLAS executable")
    asm = ISA.read_text().expandtabs()
    spills = re.findall(r"\.vgpr_spill_count:\s*(\d+)", asm)
    kernels = re.findall(
        r"^(_Z\w+):(.*?)^\.Lfunc_end\d+:", asm, re.MULTILINE | re.DOTALL
    )
    if (
        re.findall(r'\.amdgcn_target\s+"([^"]+)"', asm) != [target]
        or len(kernels) != 6
        or spills != ["0"] * 6
        or re.search(r"v_\w*(?:add|sub)_f16", asm)
    ):
        raise ValueError("unexpected ISA target, kernel count, spills or FP16 sums")
    # The pinned CFG walker stops at s_endpgm. Start at every kernel entry.
    checked = []
    for name, body in kernels:
        if (
            (binary is not None and name.encode() not in binary)
            or "s_endpgm" not in body
            or "global_store" not in body
        ):
            raise ValueError(name)
        result = hazard.audit(body)
        if result["status"] != "OK" or result["findings"]:
            raise ValueError((name, result))
        checked.append(name)
    return {
        "kernels": checked,
        "hazard_violations": 0,
        "vgpr_spills": 0,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (SOURCE, ISA, Path(hazard.__file__), *((BINARY,) if BINARY.is_file() else ()))
        },
    }


def screen(shape):
    proc = subprocess.run(
        [str(BINARY), *map(str, shape)], capture_output=True, text=True, check=False
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError((proc.returncode, proc.stderr))
    row = json.loads(proc.stdout)
    a, b = row["rocblas_ms"], row["subcuber_low_fusion_ms"]
    if (
        row["fallback"]
        or tuple(row[x] for x in "MNK") != shape
        or not all(math.isfinite(x) and x > 0 for x in (a, b))
    ):
        raise ValueError(row)
    # Throughput gain relative to direct rocBLAS, consistent with A100 ratios.
    gain = 100 * (a - b) / b
    return dict(row, speedup_pct=gain, gate=evaluate_gate(gain, row["max_abs_err"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    receipt = {
        "box_id": BOX_ID,
        "dry_run": not args.run,
        "static": static_check(),
        "canaries": [canary(k) for k in sorted({s[2] for s in SHAPES})],
        "model": [model(*s) for s in SHAPES],
    }
    if args.run:
        if os.getenv("HIP_VISIBLE_DEVICES") in ("", "-1"):
            parser.error("GPU visibility disabled")
        receipt["measurements"] = [screen(s) for s in SHAPES]
    path = ROOT / ("screen_receipt.json" if args.run else "dry_run_receipt.json")
    data = json.dumps(receipt, indent=2, allow_nan=False)
    path.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
