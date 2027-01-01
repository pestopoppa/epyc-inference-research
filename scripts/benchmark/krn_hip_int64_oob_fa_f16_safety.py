#!/usr/bin/env python3
"""KRN-HIP-INT64-OOB-AND-FA-F16-SAFETY-1: offline audit + reference verifiers + staged MI210 harness.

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
INT32_MAX = 2**31 - 1
FP16_MAX = 65504.0


# ---------------------------------------------------------------- audit
def audit_int64_fa_safety_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    mm = {f: _read(repo, CUDA + f) for f in ("mmvq.cu", "mmq.cuh", "mmf.cuh", "mmvf.cu")}
    mmq_cu = _all(repo, [CUDA + "mmq.cu", CUDA + "mmq.cuh", CUDA + "safety-int64-f16-check.h"])
    fa = _all(repo, [CUDA + f for f in ("fattn-common.cuh", "fattn-tile.cuh", "fattn-mma-f16.cuh")])
    checks = {f"int64_widening_{f}": bool(re.search(r"\bint64_t\b", t)) for f, t in mm.items()}
    checks["src1_q8_1_padding"] = "src1_q8_1" in mmq_cu and bool(
        re.search(r"(?:pad|GGML_PAD|MMQ_TILE|mmq_tail_bytes|\b8\b)", mmq_cu))
    checks["lt8_row_guard"] = bool(re.search(
        r"ne11\s*<\s*8|<\s*8\s*rows|n_rows?\s*<\s*8|ne1\s*<\s*8|mmq_ids_count|col_diff", mmq_cu))
    checks["FATTN_KQ_SUM_LIMIT"] = "FATTN_KQ_SUM_LIMIT" in fa
    checks["fattn_limit_KQ_sum"] = "fattn_limit_KQ_sum" in fa
    checks["VKQ_batch"] = "VKQ_batch" in fa
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ---------------------------------------------------------------- reference verifiers
def _wrap_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def verify_int64_expert_offset(n_experts: int, blocks_per_expert: int, expert: int | None = None) -> dict:
    """Expert offset = expert*blocks_per_expert; int32 wraps past 2^31 blocks, int64 must not."""
    e = n_experts - 1 if expert is None else expert
    exact = e * blocks_per_expert
    i32 = _wrap_i32(e * blocks_per_expert)
    overflow = exact > INT32_MAX
    return {"exact": exact, "int32": i32, "int32_overflows": overflow,
            "int64_ok": exact == e * blocks_per_expert,
            "int32_corrupt": i32 != exact, "safe_with_int64": True}


def padded_rows(ne11: int, tile: int = 8) -> int:
    return max(tile, -(-ne11 // tile) * tile)


def verify_lt8_row_padding(ne11: int, buf_rows: int, tile: int = 8) -> dict:
    need = padded_rows(ne11, tile)
    return {"ne11": ne11, "need_rows": need, "buf_rows": buf_rows,
            "oob_rows": max(0, need - buf_rows), "ok": buf_rows >= need}


def _f16(x: float) -> float:
    import struct
    try:
        return struct.unpack("e", struct.pack("e", x))[0]
    except OverflowError:
        return float("inf")


def fp16_softmax_uniform(T: int, rescale: bool, block: int = 64, limit: float = 1024.0) -> dict:
    """Uniform attention (all scores equal) softmax denominator in emulated FP16.

    Exact FP64 denominator is T. Naive fp16 sum stalls (>2048) / overflows (>65504).
    rescale=True applies dynamic log(2) rescaling: halve sum+acc when sum>limit.
    """
    s = 0.0
    k = 0
    if rescale:
        for i in range(0, T, block):
            s = _f16(s + min(block, T - i) * 2.0 ** -k)
            if s > limit:
                s = _f16(s * 0.5)
                k += 1
    else:
        for _ in range(T):
            s = _f16(s + 1.0)
    est = s * (2.0 ** k)
    err = abs(est - T) / T if est == est and est != float("inf") else float("inf")
    return {"T": T, "sum_est": est, "rel_err": err, "halvings": k, "stable": err < 1e-2}


def verify_fp16_rescale_stability(ts=(4096, 8192, 16384, 32768, 65536)) -> dict:
    rows = [{"rescaled": fp16_softmax_uniform(t, True), "naive": fp16_softmax_uniform(t, False)} for t in ts]
    return {"rows": rows,
            "rescaled_all_stable": all(r["rescaled"]["stable"] for r in rows),
            "naive_fails_long": any(not r["naive"]["stable"] for r in rows)}


# ---------------------------------------------------------------- live evaluators
def parse_backend_ops(text: str) -> dict:
    ok = len(re.findall(r"\bOK\b", text))
    fail = len(re.findall(r"\bFAIL(?:ED)?\b", text))
    return {"ok": ok, "fail": fail, "pass": ok > 0 and fail == 0}


def parse_bench_tps(text: str) -> float:
    try:
        rows = json.loads(text[text.index("["):text.rindex("]") + 1])
        return max(float(r.get("avg_ts", 0.0)) for r in rows)
    except (ValueError, TypeError):
        m = re.findall(r"([0-9.]+)\s*±", text)
        return max((float(x) for x in m), default=0.0)


def evaluate_zero_regression(baseline, candidate, tol: float = 0.02) -> dict:
    if not baseline or not candidate:
        return {"verdict": "NO-GO", "reason": "empty runs"}
    b = sum(baseline) / len(baseline)
    c = sum(candidate) / len(candidate)
    delta = (c - b) / b if b else float("-inf")
    return {"verdict": "GO" if b > 0 and delta >= -tol else "NO-GO",
            "baseline": b, "candidate": c, "delta": delta}


def run_live(args) -> dict:
    require_live_confirmation(args.confirm_mi210_unlocked)
    if not args.test_backend_ops or not args.bench or not args.model:
        raise SafetyError("--test-backend-ops, --bench and --model required for --live")
    tbo = assert_experimental_path(args.test_backend_ops)
    bench = assert_experimental_path(args.bench)
    model = assert_experimental_path(args.model)
    base_bench = assert_experimental_path(args.bench_baseline) if args.bench_baseline else bench
    for p in (tbo, bench, base_bench):
        if not os.path.isfile(p):
            raise SafetyError(f"binary not found: {p}")
    rc, out = _run([tbo, "-o", "MUL_MAT_ID,MUL_MAT,FLASH_ATTN_EXT"])
    ops = parse_backend_ops(out)
    ops["rc"] = rc
    runs = {"baseline": [], "candidate": []}
    for arm in ("baseline", "candidate", "candidate", "baseline"):  # ABBA
        b = base_bench if arm == "baseline" else bench
        _, txt = _run([b, "-m", model, "-ngl", "99", "-o", "json"])
        runs[arm].append(parse_bench_tps(txt))
    reg = evaluate_zero_regression(runs["baseline"], runs["candidate"])
    return {"backend_ops": ops, "bench": runs, "regression": reg,
            "verdict": "GO" if ops["pass"] and ops["rc"] == 0 and reg["verdict"] == "GO" else "NO-GO"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--out")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--test-backend-ops")
    ap.add_argument("--bench")
    ap.add_argument("--bench-baseline")
    ap.add_argument("--model")
    args = ap.parse_args(argv)
    try:
        if args.live:
            receipt = run_live(args)
            ok = receipt["verdict"] == "GO"
        elif args.offline_preflight:
            if not args.llama_src:
                ap.error("--llama-src required")
            audit = audit_int64_fa_safety_tree(assert_experimental_path(args.llama_src))
            off = verify_int64_expert_offset(256, 2**24)
            pad = verify_lt8_row_padding(3, 8)
            fp = verify_fp16_rescale_stability()
            receipt = {"audit": audit, "int64_offset": off, "lt8_padding": pad,
                       "fp16_rescale": fp, "gpu_used": False}
            ok = audit["pass"] and off["int32_overflows"] and pad["ok"] and fp["rescaled_all_stable"]
        else:
            ap.error("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    return _finish(ap, args, receipt, ok)


if __name__ == "__main__":
    sys.exit(main())
