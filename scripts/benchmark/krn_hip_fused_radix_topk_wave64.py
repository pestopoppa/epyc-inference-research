#!/usr/bin/env python3
"""KRN-HIP-FUSED-RADIX-TOPK-WAVE64-1: offline audit + radix top-k reference + staged MI210 ABBA harness.

--offline-preflight is pure CPU/zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PRODUCTION_ROOT = "/mnt/raid0/llm/kernels/production"
LIVE_PORTS = frozenset({8070, 8083, 8198, 8102, 8099, 8000, 9000})
PORT_RANGE = range(18300, 18400)


class SafetyError(RuntimeError):
    pass


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _production_roots() -> list[str]:
    roots = [PRODUCTION_ROOT, os.path.realpath(PRODUCTION_ROOT)]
    try:
        for ent in os.scandir(PRODUCTION_ROOT):
            roots.append(os.path.realpath(ent.path))
    except OSError:
        pass
    return sorted(set(roots))


def assert_experimental_path(path) -> str:
    raw = os.fspath(path)
    lex = os.path.abspath(raw)
    real = os.path.realpath(raw)
    for cand in (lex, real):
        for root in _production_roots():
            if _under(cand, root):
                raise SafetyError(f"refusing production path: {raw} -> {cand}")
    return real


def assert_experimental_port(port) -> int:
    p = int(port)
    if p in LIVE_PORTS:
        raise SafetyError(f"refusing live port {p}")
    if p not in PORT_RANGE:
        raise SafetyError(f"port {p} outside 18300..18399")
    return p


def require_live_confirmation(confirm: bool) -> None:
    if not confirm:
        raise SafetyError("--live requires --confirm-mi210-unlocked")


def _read(repo: Path, rel: str) -> str:
    try:
        return (repo / rel).read_text(errors="replace")
    except OSError:
        return ""


def _all(repo: Path, rels) -> str:
    return "\n".join(_read(repo, r) for r in rels)


def _run(cmd, env=None, timeout=3600) -> tuple[int, str]:
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _finish(ap, args, receipt, ok) -> int:
    receipt["ok"] = ok
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, default=str))
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1

CUDA = "ggml/src/ggml-cuda/"
PASSES = (11, 11, 10)


# ---------------------------------------------------------------- audit
def audit_radix_topk_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    hdr = _read(repo, CUDA + "topk-radix-wave64.h")
    cu = _read(repo, CUDA + "top-k.cu")
    both = hdr + "\n" + cu
    checks = {
        "lds_8kib_2048_bins": bool(re.search(r"\b2048\b|1\s*<<\s*11", both)) and bool(re.search(r"8192|8\s*\*\s*1024|8\s*KiB", both, re.I)),
        "passes_11_11_10": bool(re.search(r"\b11\b[^;\n]*\b11\b[^;\n]*\b10\b|\b21\b[^;\n]*\b10\b[^;\n]*\b0\b", both)),
        "float4_loads": "float4" in both,
        "wave64_suffix_scan": bool(re.search(r"suffix", both, re.I)) and bool(re.search(r"wave64|WARP_SIZE\s*==\s*64|\b64\b", both, re.I)),
        "exact_bin_early_exit": bool(re.search(r"early[_ -]?exit|exact[_ -]?bin", both, re.I)),
        "lowest_column_tiebreak": bool(re.search(r"lowest[_ -]?col|tie[_ -]?break", both, re.I)),
        "fused_default_off": bool(re.search(r"GGML_HIP_TOPK_RADIX_FUSED", both)) and bool(
            re.search(r"GGML_HIP_TOPK_RADIX_FUSED[^\n]*(?:\b0\b|false|off|default)|getenv\s*\(\s*\"GGML_HIP_TOPK_RADIX_FUSED\"", both, re.I)),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ---------------------------------------------------------------- reference radix top-k
def float_to_ordered_u32(x: float) -> int:
    """Monotone float32->u32 map; -0.0 is canonicalised to +0.0 so ties compare equal."""
    import struct
    if x == 0.0:
        x = 0.0
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return (~u & 0xFFFFFFFF) if u & 0x80000000 else (u | 0x80000000)


def radix_topk(row, k: int) -> list[tuple[int, float]]:
    """Top-k largest via 3-pass 11+11+10-bit radix select; ties -> lowest column. Returns sorted (col, val)."""
    n = len(row)
    k = min(k, n)
    keys = [float_to_ordered_u32(v) for v in row]
    cand = list(range(n))
    need = k
    taken: list[int] = []
    shift = 32
    for bits in PASSES:
        shift -= bits
        hist = [0] * (1 << bits)
        for i in cand:
            hist[(keys[i] >> shift) & ((1 << bits) - 1)] += 1
        acc, sel = 0, 0
        for b in range((1 << bits) - 1, -1, -1):  # suffix scan from the top bin
            if acc + hist[b] >= need:
                sel = b
                break
            acc += hist[b]
        mask = (1 << bits) - 1
        taken += [i for i in cand if ((keys[i] >> shift) & mask) > sel]
        cand = [i for i in cand if ((keys[i] >> shift) & mask) == sel]
        need -= acc
        if need == len(cand) or need == 0:  # exact-bin early exit
            break
    taken += sorted(cand)[:need]
    return sorted(((i, row[i]) for i in taken), key=lambda t: (-t[1], t[0]))


def reference_topk(row, k: int) -> list[tuple[int, float]]:
    return sorted(enumerate(row), key=lambda t: (-t[1], t[0]))[:k]


def verify_radix_topk(rows, k: int) -> dict:
    bad = [i for i, r in enumerate(rows) if radix_topk(r, k) != reference_topk(r, k)]
    return {"rows": len(rows), "k": k, "mismatches": bad, "pass": not bad}


# ---------------------------------------------------------------- live evaluators
def parse_perf_us(text: str) -> float:
    m = re.findall(r"([0-9.]+)\s*us/run", text)
    return min((float(x) for x in m), default=0.0)


def evaluate_abba(off_runs, on_runs, max_vram_growth_mib: float = 16.0, min_speedup: float = 1.0) -> dict:
    """runs: list of {latency_us, vram_mib|None}. GO if fused(1) is no slower and VRAM growth bounded."""
    if not off_runs or not on_runs:
        return {"verdict": "NO-GO", "reason": "empty runs"}
    lat0 = sum(r["latency_us"] for r in off_runs) / len(off_runs)
    lat1 = sum(r["latency_us"] for r in on_runs) / len(on_runs)
    v0 = [r["vram_mib"] for r in off_runs if r.get("vram_mib") is not None]
    v1 = [r["vram_mib"] for r in on_runs if r.get("vram_mib") is not None]
    growth = (sum(v1) / len(v1) - sum(v0) / len(v0)) if v0 and v1 else 0.0
    speedup = lat0 / lat1 if lat1 > 0 else 0.0
    ok = speedup >= min_speedup and growth <= max_vram_growth_mib
    return {"verdict": "GO" if ok else "NO-GO", "speedup": speedup, "vram_growth_mib": growth,
            "lat_off_us": lat0, "lat_on_us": lat1}


def _vram_mib():
    try:
        _, out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"], timeout=30)
        m = re.search(r"Used Memory \(B\)\"?:\s*\"?(\d+)", out)
        return int(m.group(1)) / 2**20 if m else None
    except (OSError, subprocess.SubprocessError):
        return None


def run_live(args) -> dict:
    require_live_confirmation(args.confirm_mi210_unlocked)
    if not args.test_backend_ops:
        raise SafetyError("--test-backend-ops required for --live")
    tbo = assert_experimental_path(args.test_backend_ops)
    if not os.path.isfile(tbo):
        raise SafetyError(f"binary not found: {tbo}")
    rc, out = _run([tbo, "-o", "TOP_K"], env=dict(os.environ, GGML_HIP_TOPK_RADIX_FUSED="1"))
    correct = rc == 0 and bool(re.search(r"\bOK\b", out)) and not re.search(r"\bFAIL", out)
    runs = {"0": [], "1": []}
    for arm in ("0", "1", "1", "0"):  # ABBA
        rc2, txt = _run([tbo, "perf", "-o", "TOP_K"], env=dict(os.environ, GGML_HIP_TOPK_RADIX_FUSED=arm))
        runs[arm].append({"latency_us": parse_perf_us(txt), "vram_mib": _vram_mib(), "rc": rc2})
    ev = evaluate_abba(runs["0"], runs["1"])
    return {"correct": correct, "runs": runs, "abba": ev,
            "verdict": "GO" if correct and ev["verdict"] == "GO" else "NO-GO"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--out")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--test-backend-ops")
    args = ap.parse_args(argv)
    try:
        if args.live:
            receipt = run_live(args)
            ok = receipt["verdict"] == "GO"
        elif args.offline_preflight:
            if not args.llama_src:
                ap.error("--llama-src required")
            audit = audit_radix_topk_tree(assert_experimental_path(args.llama_src))
            rows = [[-1.0, -0.0, 0.0, 2.5, 2.5, -3.0, 2.5, 1e-30, -1e-30, 7.0]] * 2
            ver = verify_radix_topk(rows, 5)
            receipt = {"audit": audit, "radix_verify": ver, "gpu_used": False}
            ok = audit["pass"] and ver["pass"]
        else:
            ap.error("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    return _finish(ap, args, receipt, ok)


if __name__ == "__main__":
    sys.exit(main())
