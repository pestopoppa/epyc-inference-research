"""Bit-exact + FP64-oracle + objdump verification of Z1/Z2 MXFP4 Zen 5 candidates vs v14@3be46ad2a."""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORACLE_DIR = Path("/mnt/raid0/llm/tmp/s1_ak_isa_superopt")
sys.path.insert(0, str(ORACLE_DIR))
from ak_nocompiler_cert_fp64_oracle import (
    BitVectorRewriteLemma,
    KernelEquivalenceContract,
    evaluate_fp64_oracle_ceiling,
    verify_integer_loop_contract,
)

LIB_PATH = HERE / "libz1z2_verify.so"
SRC_PATH = HERE / "z1z2_kernels.cpp"
BUILD_CMD = ["g++", "-O3", "-march=native", "-shared", "-fPIC", "-fno-omit-frame-pointer",
             "-o", str(LIB_PATH), str(SRC_PATH)]

MXFP4_BYTES = 17
Q8_BYTES = 36
MAG = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int64)

Z1_VARIANTS = ("z1_1a_up_gate_ny1", "z1_1b_up_gate_ny1", "z1_1ab_up_gate_ny1")
Z2_PAIRS = (("z2_base_ny4", "z2_opt_ny4", 4), ("z2_base_ny8", "z2_opt_ny8", 8))
NB_LIST = (1, 2, 3, 5, 7, 160)
NRC_X_LIST = (1, 15, 16, 32, 48, 64)
LIMITS = (0.0, 7.0)

# objdump symbol groups (demangled substrings) per audited variant.
AUDIT_GROUPS = {
    "z1_base": ("z1_base_up_gate_ny1>", "z1_base_impl("),
    "z1_1a": ("z1_1a_up_gate_ny1>", "z1_variant_impl<1, 0>"),
    "z1_1b": ("z1_1b_up_gate_ny1>", "z1_variant_impl<0, 1>"),
    "z1_1ab": ("z1_1ab_up_gate_ny1>", "z1_variant_impl<1, 1>"),
    "z2_base_ny4": ("z2_base_ny4>",),
    "z2_opt_ny4": ("z2_opt_ny4>",),
    "z2_base_ny8": ("z2_base_ny8>",),
    "z2_opt_ny8": ("z2_opt_ny8>",),
}


# ------------------------------------------------------------------------------------------ build/load
def build(force: bool = False) -> Path:
    if force or not LIB_PATH.exists() or LIB_PATH.stat().st_mtime < SRC_PATH.stat().st_mtime:
        subprocess.run(BUILD_CMD, check=True)
    return LIB_PATH


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build()))
    vp, sz, i, f = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float
    for name in (*Z1_VARIANTS, "z1_base_up_gate_ny1", "z1_negctl_up_gate_ny1"):
        getattr(lib, name).argtypes = [i, vp, vp, sz, vp, vp, i, f]
        getattr(lib, name).restype = None
    for base, opt, _ in Z2_PAIRS:
        for name in (base, opt):
            getattr(lib, name).argtypes = [i, vp, sz, vp, sz, vp, sz, i]
            getattr(lib, name).restype = None
    lib.bench_z1_ms.argtypes = [i, i, i, i, vp, vp, sz, vp, vp, i, f]
    lib.bench_z1_ms.restype = ctypes.c_double
    lib.bench_z2_ms.argtypes = [i, i, i, i, vp, sz, vp, sz, vp, sz, i]
    lib.bench_z2_ms.restype = ctypes.c_double
    return lib


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


# ------------------------------------------------------------------------------------------ data
def make_weights(rng, rows: int, nb: int, e_mode: str = "mid"):
    """Return (packed uint8 [rows, nb*17], e [rows, nb], nibbles [rows, nb, 32])."""
    if e_mode == "all":
        e = (np.arange(rows * nb, dtype=np.int64).reshape(rows, nb) * 37 + rng.integers(0, 256)) % 256
    else:
        e = rng.integers(118, 138, size=(rows, nb))
    nib = rng.integers(0, 16, size=(rows, nb, 32))
    packed = np.zeros((rows, nb, MXFP4_BYTES), dtype=np.uint8)
    packed[:, :, 0] = e
    packed[:, :, 1:] = nib[:, :, :16] | (nib[:, :, 16:] << 4)
    return np.ascontiguousarray(packed.reshape(rows, nb * MXFP4_BYTES)), e, nib


def make_acts(rng, rows: int, nb: int, q_mode: str = "rand"):
    """Return (packed uint8 [rows, nb*36], d16 [rows, nb] uint16, q [rows, nb, 32] int8)."""
    if q_mode == "wrap":
        q = rng.integers(-127, 128, size=(rows, nb, 32))
        q[rng.random(q.shape) < 0.3] = -128
    else:
        q = rng.integers(-127, 128, size=(rows, nb, 32))
    q = q.astype(np.int8)
    d = (rng.standard_normal((rows, nb)) * 0.02).astype(np.float16)
    d[rng.random(d.shape) < 0.05] = np.float16(0.0)
    d16 = d.view(np.uint16)
    buf = np.zeros((rows, nb * Q8_BYTES), dtype=np.uint8)
    nb4 = nb // 4
    for b in range(nb):
        if b < 4 * nb4:
            g, k = divmod(b, 4)
            base = g * 4 * Q8_BYTES
            buf[:, base + 2 * k: base + 2 * k + 2] = d16[:, b:b + 1].view(np.uint8).reshape(rows, 2)
            qo = base + 16 + 32 * k
        else:
            base = b * Q8_BYTES
            buf[:, base: base + 2] = d16[:, b:b + 1].view(np.uint8).reshape(rows, 2)
            qo = base + 4
        buf[:, qo: qo + 32] = q[:, b, :].view(np.uint8)
    return np.ascontiguousarray(buf), d16, q


# ------------------------------------------------------------------------------------------ runners
def run_z1(lib, name, nb, xu, xg, y, nrc_x, limit):
    out = np.full(nrc_x, np.nan, dtype=np.float32)
    getattr(lib, name)(nb * 32, _ptr(xu), _ptr(xg), nb * MXFP4_BYTES, _ptr(y), _ptr(out), nrc_x, limit)
    return out


def run_z2(lib, name, nb, x, y, ny, nrc_x):
    out = np.full((ny, nrc_x), np.nan, dtype=np.float32)
    getattr(lib, name)(nb * 32, _ptr(x), nb * MXFP4_BYTES, _ptr(y), nb * Q8_BYTES, _ptr(out), nrc_x, nrc_x)
    return out


def bits_equal(a: np.ndarray, b: np.ndarray) -> int:
    """Number of mismatching FP32 bit patterns (0 == 0 ULP bit-exact, NaN/Inf payloads included)."""
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


# ------------------------------------------------------------------------------------------ FP64 oracle
def fp64_dots(e, nib, d16, q):
    """True-math FP64 dot[x_row, y_row] (no int8 wrap)."""
    w = np.ldexp(1.0, e.astype(np.int64) - 128)  # e8m0 half: magnitude LUT is 2x
    mag = MAG[nib & 7] * np.where(nib & 8, -1, 1)
    xv = (mag * w[:, :, None]).astype(np.float64)
    yv = q.astype(np.float64) * d16.view(np.float16).astype(np.float64)[:, :, None]
    return np.einsum("rbj,ybj->yr", xv, yv)


def fp64_swiglu(g, u, limit):
    if limit > 1e-6:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    eg = np.exp(-np.abs(g))  # overflow-free logistic
    sig = np.where(g >= 0, 1.0 / (1.0 + eg), eg / (1.0 + eg))
    return g * sig * u


def oracle_z1(lib, variant, rng, nb=8, nrc_x=48, limit=7.0, q_mode="rand"):
    xu, eu, nu = make_weights(rng, nrc_x, nb)
    xg, eg, ng = make_weights(rng, nrc_x, nb)
    y, d16, q = make_acts(rng, 1, nb, q_mode)
    base = run_z1(lib, "z1_base_up_gate_ny1", nb, xu, xg, y, nrc_x, limit).astype(np.float64)
    cand = run_z1(lib, variant, nb, xu, xg, y, nrc_x, limit).astype(np.float64)
    gd = fp64_dots(eg, ng, d16, q)[0]
    ud = fp64_dots(eu, nu, d16, q)[0]
    return evaluate_fp64_oracle_ceiling(lambda g, u: fp64_swiglu(g, u, limit), (gd, ud), base, cand, tol=0.0)


def oracle_z2(lib, base_name, opt_name, ny, rng, nb=7, nrc_x=32, q_mode="rand"):
    x, e, nib = make_weights(rng, nrc_x, nb)
    y, d16, q = make_acts(rng, ny, nb, q_mode)
    base = run_z2(lib, base_name, nb, x, y, ny, nrc_x).astype(np.float64)
    cand = run_z2(lib, opt_name, nb, x, y, ny, nrc_x).astype(np.float64)
    ref = fp64_dots(e, nib, d16, q)
    return evaluate_fp64_oracle_ceiling(lambda r: r, (ref,), base, cand, tol=0.0)


# ------------------------------------------------------------------------------------------ exactness sweeps
def sweep_z1(lib, variant, seed=1):
    rng = np.random.default_rng(seed)
    fails = []
    for nb in NB_LIST:
        for nrc_x in NRC_X_LIST:
            for q_mode in ("rand", "wrap"):
                xu, *_ = make_weights(rng, nrc_x, nb, "all")
                xg, *_ = make_weights(rng, nrc_x, nb, "all")
                y, *_ = make_acts(rng, 1, nb, q_mode)
                for limit in LIMITS:
                    base = run_z1(lib, "z1_base_up_gate_ny1", nb, xu, xg, y, nrc_x, limit)
                    cand = run_z1(lib, variant, nb, xu, xg, y, nrc_x, limit)
                    bad = bits_equal(base, cand)
                    if bad:
                        fails.append((nb, nrc_x, q_mode, limit, bad))
    return fails


def sweep_z2(lib, base_name, opt_name, ny, seed=2):
    rng = np.random.default_rng(seed)
    fails = []
    for nb in NB_LIST:
        for nrc_x in NRC_X_LIST:
            for q_mode in ("rand", "wrap"):
                for e_mode in ("all", "mid"):
                    x, *_ = make_weights(rng, nrc_x, nb, e_mode)
                    y, *_ = make_acts(rng, ny, nb, q_mode)
                    bad = bits_equal(run_z2(lib, base_name, nb, x, y, ny, nrc_x),
                                     run_z2(lib, opt_name, nb, x, y, ny, nrc_x))
                    if bad:
                        fails.append((nb, nrc_x, q_mode, e_mode, bad))
    return fails


def e8m0_codes_covered(nb=8, nrc_x=64) -> int:
    rng = np.random.default_rng(0)
    _, e, _ = make_weights(rng, nrc_x, nb, "all")
    return len(np.unique(e))


# ------------------------------------------------------------------------------------------ integer lemmas
CONTRACT_U8 = KernelEquivalenceContract(bit_width=8, signed=False, overflow="wrap", alignment=64,
                                        non_aliasing=True, loop_bounds=(0, 512), loop_multiple=4)
CONTRACT_S8 = KernelEquivalenceContract(bit_width=8, signed=True, overflow="wrap", alignment=64,
                                        non_aliasing=True, loop_bounds=(0, 512), loop_multiple=4)
# vpshufb(lut16 period 8, sh & 0x0f) selects entry (sh & 15) & 7; vpermb(lut64 period 8, sh) selects (sh & 63) & 7.
LEMMA_VPERMB_INDEX = BitVectorRewriteLemma(("sh",), ("and", ("and", "sh", 15), 7), ("and", ("and", "sh", 63), 7))
# Sign test unchanged: bit 3 of sh in both paths.
LEMMA_SIGN_BIT = BitVectorRewriteLemma(("sh",), ("and", "sh", 8), ("and", ("and", "sh", 15), 8))
# vpsubb{k}(0 - q) vs blend(q, 0 - q): identical int8 wrap incl. -128 -> -128.
LEMMA_NEG_WRAP = BitVectorRewriteLemma(("q",), ("sub", 0, "q"), ("mul", "q", -1))
# Negative control: dropping the period-8 fold (a LUT indexed by 16 distinct entries) must FAIL.
LEMMA_BROKEN = BitVectorRewriteLemma(("sh",), ("and", ("and", "sh", 15), 7), ("and", "sh", 15))


def integer_lemmas() -> dict:
    return {
        "vpermb_index": verify_integer_loop_contract(CONTRACT_U8, LEMMA_VPERMB_INDEX, trip_count=160),
        "sign_bit": verify_integer_loop_contract(CONTRACT_U8, LEMMA_SIGN_BIT, trip_count=160),
        "neg_wrap_int8": verify_integer_loop_contract(CONTRACT_S8, LEMMA_NEG_WRAP, trip_count=160),
        "negctl_broken_lut": verify_integer_loop_contract(CONTRACT_U8, LEMMA_BROKEN, trip_count=160),
    }


# ------------------------------------------------------------------------------------------ objdump audit
_INSN = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
_FUNC = re.compile(r"^([0-9a-f]+) <(.*)>:$")
_JUMP_TARGET = re.compile(r"^([0-9a-f]+) <")
_STACK = re.compile(r"\[(rsp|rbp)[^\]]*\]")


def disassemble() -> dict[str, list[tuple[int, str, str]]]:
    text = subprocess.run(["objdump", "-d", "-C", "-M", "intel", "--no-show-raw-insn", str(LIB_PATH)],
                          check=True, capture_output=True, text=True).stdout
    funcs: dict[str, list[tuple[int, str, str]]] = {}
    cur = None
    for line in text.splitlines():
        m = _FUNC.match(line)
        if m:
            cur = m.group(2)
            funcs[cur] = []
            continue
        m = _INSN.match(line)
        if m and cur is not None:
            funcs[cur].append((int(m.group(1), 16), m.group(2), m.group(3)))
    return funcs


def _innermost_loops(insns):
    loops = []
    lo = insns[0][0] if insns else 0
    for addr, mn, ops in insns:
        if mn.startswith("j"):
            t = _JUMP_TARGET.match(ops)
            if t:
                tgt = int(t.group(1), 16)
                if lo <= tgt <= addr:
                    loops.append((tgt, addr))
    loops = sorted(set(loops))
    return [a for a in loops if not any(b != a and a[0] <= b[0] and b[1] <= a[1] for b in loops)]


def _classify(mn: str, ops: str) -> dict:
    zmm_stack = "zmm" in ops and _STACK.search(ops) is not None and mn.startswith("vmov")
    vec = any(r in ops for r in ("xmm", "ymm", "zmm"))
    const_reload = (mn in ("vmovdqa32", "vmovdqa64", "vmovaps", "vmovapd") and "zmm" in ops
                    and "ZMMWORD PTR" in ops and not zmm_stack) or ("rip" in ops and "zmm" in ops)
    gpr_mem = (not vec and mn not in ("prefetcht0", "lea", "nop") and not mn.startswith("movzx")
               and ("QWORD PTR" in ops or "DWORD PTR" in ops) and "BYTE PTR" not in ops)
    return {"zmm_spills": int(zmm_stack), "const_reloads": int(const_reload), "gpr_mem_loads": int(gpr_mem),
            "vpermb": int(mn == "vpermb"), "vpandd": int(mn in ("vpandd", "vpandq", "vpand")),
            "vpshufb": int(mn == "vpshufb"), "vpdpbusd_zmm": int(mn == "vpdpbusd" and "zmm" in ops)}


def audit(funcs=None) -> dict[str, dict]:
    funcs = funcs if funcs is not None else disassemble()
    report = {}
    for key, pats in AUDIT_GROUPS.items():
        syms = [s for s in funcs if any(p in s + ">" for p in pats) and "_State_impl" not in s]
        tot = {"insns": 0, "zmm_spills": 0, "vpermb": 0, "vpandd": 0, "vpshufb": 0}
        hot = []
        for s in syms:
            insns = funcs[s]
            tot["insns"] += len(insns)
            for _, mn, ops in insns:
                c = _classify(mn, ops)
                for k in ("zmm_spills", "vpermb", "vpandd", "vpshufb"):
                    tot[k] += c[k]
            for lo, hi in _innermost_loops(insns):
                body = [(mn, ops) for a, mn, ops in insns if lo <= a <= hi]
                agg = {"insns": len(body)}
                for mn, ops in body:
                    for k, v in _classify(mn, ops).items():
                        agg[k] = agg.get(k, 0) + v
                if agg.get("vpdpbusd_zmm", 0):
                    agg["symbol"] = s[:60]
                    hot.append(agg)
        inner = {k: sum(h.get(k, 0) for h in hot)
                 for k in ("insns", "zmm_spills", "const_reloads", "gpr_mem_loads", "vpermb", "vpandd", "vpshufb")}
        report[key] = {"symbols": len(syms), "total": tot, "inner": inner, "inner_loops": hot}
    return report


# ------------------------------------------------------------------------------------------ main
def main() -> int:
    lib = load_lib()
    ok = True
    print(f"[build] {LIB_PATH.name}  e8m0 codes covered by 'all' mode: {e8m0_codes_covered()}/256")
    for v in Z1_VARIANTS:
        f = sweep_z1(lib, v)
        ok &= not f
        print(f"[exact] {v:22s} vs base: {'PASS 0-ULP' if not f else f'FAIL {f[:3]}'}")
    for base, opt, ny in Z2_PAIRS:
        f = sweep_z2(lib, base, opt, ny)
        ok &= not f
        print(f"[exact] {opt:22s} vs {base}: {'PASS 0-ULP' if not f else f'FAIL {f[:3]}'}")
    neg = sweep_z1(lib, "z1_negctl_up_gate_ny1")
    ok &= bool(neg)
    print(f"[negctl] broken vpermb LUT: {len(neg)} mismatching configs -> {'CAUGHT' if neg else 'MISSED!'}")
    rng = np.random.default_rng(7)
    for v in Z1_VARIANTS:
        for q_mode in ("rand", "wrap"):
            r = oracle_z1(lib, v, rng, q_mode=q_mode)
            ok &= r["verdict"] == "PASS"
            print(f"[fp64 ] {v:22s} {q_mode}: {r['verdict']} ulp={r.get('candidate_errors', {}).get('max_ulp')}")
    for base, opt, ny in Z2_PAIRS:
        r = oracle_z2(lib, base, opt, ny, rng, q_mode="wrap")
        ok &= r["verdict"] == "PASS"
        print(f"[fp64 ] {opt:22s} wrap: {r['verdict']} ulp={r.get('candidate_errors', {}).get('max_ulp')}")
    r = oracle_z1(lib, "z1_negctl_up_gate_ny1", rng)
    ok &= r["verdict"] == "FAIL"
    print(f"[fp64 ] negctl broken LUT: {r['verdict']} (expected FAIL) exceeded={r.get('exceeded_metrics')}")
    for k, r in integer_lemmas().items():
        expect = "FAIL" if k.startswith("negctl") else "PASS"
        ok &= r["verdict"] == expect
        print(f"[lemma] {k:18s} {r['verdict']} ({r['coverage']}, {r['checked_vectors']} vectors; expect {expect})")
    print(f"{'variant':12s} {'tot_insn':>8s} {'tot_spill':>9s} | {'in_insn':>7s} {'in_spill':>8s} "
          f"{'in_creload':>10s} {'in_gprld':>8s} {'vpermb':>6s} {'vpandd':>6s} {'vpshufb':>7s}")
    for k, r in audit().items():
        t, i = r["total"], r["inner"]
        print(f"{k:12s} {t['insns']:8d} {t['zmm_spills']:9d} | {i['insns']:7d} {i['zmm_spills']:8d} "
              f"{i['const_reloads']:10d} {i['gpr_mem_loads']:8d} {i['vpermb']:6d} {i['vpandd']:6d} {i['vpshufb']:7d}")
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
