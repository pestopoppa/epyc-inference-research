#!/usr/bin/env python3
"""AK-ISA-ASM-SUPEROPT-PILOT-1: bounded untrusted-search / trusted-replay Zen 5 asm superoptimizer.

Untrusted side: a bounded proposer enumerates clean-room AVX-512 inline-asm schedules from a
fixed candidate pool (including deliberately broken negative controls).
Trusted side: every proposal is replayed through five gates before it may be benchmarked:

  1. exhaustive 16-bit gates (fp16->fp32 scale conversion, IQ4_XS nibble unpack, Q1_0 sign masks)
  2. integer loop contracts (KernelEquivalenceContract + BitVectorRewriteLemma)
  3. Zen 5 disassembly spill / ZMM-VNNI hazard audit (objdump -d -M intel)
  4. FP64 oracle eager-error ceiling + per-block int32 zero-drift replay
  5. NaN-prefill + canary OOB output guards and guard-page input over-read check

``--verify-only`` builds and runs the gates; ``--bench`` additionally runs the thermally gated
paired ABBA microbenchmark + ``perf stat`` attribution and emits a PII-clean GO/NO_GO receipt.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import mmap
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "zen5_asm_kernels.c"
HEADER = HERE / "zen5_asm_kernels.h"
LIB_NAME = "libzen5_superopt.so"
BENCH_NAME = "zen5_superopt_bench"
VERIFY_JSON = "AK-ISA-ASM-SUPEROPT-ZEN5-VERIFY.json"
RECEIPT_JSON = "AK-ISA-ASM-SUPEROPT-ZEN5-RECEIPT.json"
SCHEMA = "AK-ISA-ASM-SUPEROPT-PILOT-1"

CFLAGS = ("-O3", "-march=znver5", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni",
          "-mavx512vbmi", "-fopenmp")

ORACLE_ENV = "AK_FP64_ORACLE_PATH"
ORACLE_CANDIDATES = (
    HERE.parents[1] / "analysis/ak_nocompiler_cert_fp64_oracle.py",
    Path("/workspace/repos/epyc-inference-research/scripts/analysis/ak_nocompiler_cert_fp64_oracle.py"),
    Path("/mnt/raid0/llm/tmp/s1_ak_isa_superopt/ak_nocompiler_cert_fp64_oracle.py"),
    Path("/mnt/raid0/llm/worktrees/wt-s3-w21-c610-loop4/scripts/analysis/ak_nocompiler_cert_fp64_oracle.py"),
)

TARGET_IQ4, TARGET_Q1 = 0, 1
TARGET_NAMES = {TARGET_IQ4: "iq4_xs", TARGET_Q1: "q1_0"}
QK_K = 256

KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                         dtype=np.int64)
LUT_U8 = (KVALUES_IQ4NL + 128).astype(np.uint8)

IQ4_DT = np.dtype([("d", "<u2"), ("scales_h", "<u2"), ("scales_l", "u1", (4,)), ("qs", "u1", (128,))])
Q8K_DT = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))])
Q1_DT = np.dtype([("d", "<u2"), ("pad", "<u2", (3,)), ("qs", "<u8", (4,))])
Q80_DT = np.dtype([("d", "<u2"), ("qs", "i1", (32,))])

BASELINES = {TARGET_IQ4: ("iq4_xs_ref_opt188", "iq4_xs_ref_avx2"), TARGET_Q1: ("q1_0_ref_avx512_c",)}
SCALAR = {TARGET_IQ4: "iq4_xs_scalar", TARGET_Q1: "q1_0_scalar"}

PERF_EVENTS = "cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses"
BENCH_SHAPES = (
    {"label": "l2_1t_pure_op", "M": 512, "K": 4096, "threads_override": 1},
    {"label": "l3_resident_48t", "M": 4096, "K": 4096},
    {"label": "dram_resident_48t", "M": 14336, "K": 5120},
)
GO_SPEEDUP = 1.05
CANARY_WORDS = (0x7FF80000, 0xDEADBEEF)
NAN_FILL = 0x7FC00000
PII_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")


@dataclass(frozen=True)
class Candidate:
    """One untrusted proposal: an inline-asm schedule compiled into the shared library."""

    name: str
    target: int
    schedule: str
    negative_control: bool = False


CANDIDATE_POOL = (
    Candidate("iq4_xs_asm_v1_vnni", TARGET_IQ4,
              "vpermq/vpsrlw{k}/vpandq/vpshufb u8-LUT + vpdpbusd zmm, vpermd+vpmulld ls, vpmaddwd bsums"),
    Candidate("iq4_xs_asm_v2_unroll2", TARGET_IQ4,
              "2-block software-pipelined v1, interleaved pair stages, 2 independent zmm acc chains"),
    Candidate("iq4_xs_asm_neg_control_buggy", TARGET_IQ4,
              "v1 schedule with the -128*sum(ls*bsums) compensation dropped", negative_control=True),
    Candidate("q1_0_asm_v1_vnni", TARGET_Q1,
              "kmovq + vmovdqu8{k}{z} {0,2} + 2x vpdpbusd zmm (2*pos - all), 2-block unroll, transpose-reduce"),
    Candidate("q1_0_asm_neg_control_buggy", TARGET_Q1,
              "v1 schedule loading only 32 of 64 sign bits (kmovd)", negative_control=True),
)


# ----------------------------------------------------------------------------------------------
# Oracle import, build, ctypes bindings
# ----------------------------------------------------------------------------------------------

def load_oracle(path: str | os.PathLike | None = None):
    """Import ak_nocompiler_cert_fp64_oracle from an explicit path, env var, or known checkouts."""
    options = [Path(path)] if path else []
    if os.environ.get(ORACLE_ENV):
        options.append(Path(os.environ[ORACLE_ENV]))
    options.extend(ORACLE_CANDIDATES)
    for option in options:
        if option.is_file():
            spec = importlib.util.spec_from_file_location("ak_nocompiler_cert_fp64_oracle", option)
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("ak_nocompiler_cert_fp64_oracle", module)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("ak_nocompiler_cert_fp64_oracle.py not found; set " + ORACLE_ENV)


def build(out_dir: Path = HERE, force: bool = False) -> tuple[Path, Path]:
    """Compile libzen5_superopt.so and the zen5_superopt_bench binary with the pinned flags."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib, bench = out_dir / LIB_NAME, out_dir / BENCH_NAME
    newest = max(SOURCE.stat().st_mtime, HEADER.stat().st_mtime)
    jobs = ((lib, ("-shared", "-fPIC")), (bench, ("-DZEN5_BENCH_MAIN",)))
    for output, extra in jobs:
        if not force and output.exists() and output.stat().st_mtime >= newest:
            continue
        cmd = ["gcc", *CFLAGS, "-Wall", "-Wextra", *extra, str(SOURCE), "-o", str(output), "-lm"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError("build failed:\n" + result.stderr)
    return lib, bench


class Zen5Lib:
    """Thin ctypes wrapper around the kernel registry exported by libzen5_superopt.so."""

    def __init__(self, path: Path):
        self.path = Path(path)
        lib = ctypes.CDLL(str(path))
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        lib.zen5_kernel_count.argtypes = [i32]
        lib.zen5_kernel_name.argtypes = [i32, i32]
        lib.zen5_kernel_name.restype = ctypes.c_char_p
        lib.zen5_kernel_find.argtypes = [i32, ctypes.c_char_p]
        lib.zen5_sizeof.argtypes = [i32]
        lib.zen5_isum.argtypes = [i32, i32, i32, vp, vp, vp]
        lib.zen5_dot.argtypes = [i32, i32, i32, vp, vp]
        lib.zen5_dot.restype = ctypes.c_float
        lib.zen5_matvec.argtypes = [i32, i32, i32, i32, vp, vp, vp]
        lib.zen5_matvec_isum.argtypes = [i32, i32, i32, i32, vp, vp, vp]
        lib.zen5_fp16_to_fp32_bits.argtypes = [vp, vp, i32]
        lib.zen5_iq4_unpack16.argtypes = [vp, i32, vp, vp, i32]
        lib.zen5_q1_signdot16.argtypes = [vp, i32, vp, vp, i32]
        self.lib = lib

    def kernels(self, target: int) -> list[str]:
        return [self.lib.zen5_kernel_name(target, i).decode() for i in range(self.lib.zen5_kernel_count(target))]

    def index(self, target: int, name: str) -> int:
        idx = self.lib.zen5_kernel_find(target, name.encode())
        if idx < 0:
            raise KeyError(name)
        return idx

    def sizeof(self, which: int) -> int:
        return self.lib.zen5_sizeof(which)

    def matvec_isum(self, target: int, name: str, W: np.ndarray, y: np.ndarray, M: int, nb: int,
                    out: np.ndarray | None = None) -> np.ndarray:
        per = 8 if target == TARGET_Q1 else 1
        if out is None:
            out = np.empty(M * nb * per, dtype=np.int32)
        self.lib.zen5_matvec_isum(target, self.index(target, name), M, nb, W.ctypes.data, y.ctypes.data,
                                  out.ctypes.data)
        return out.reshape(M, nb * per)

    def matvec(self, target: int, name: str, W: np.ndarray, y: np.ndarray, M: int, nb: int,
               out: np.ndarray | None = None) -> np.ndarray:
        if out is None:
            out = np.empty(M, dtype=np.float32)
        self.lib.zen5_matvec(target, self.index(target, name), M, nb, W.ctypes.data, y.ctypes.data,
                             out.ctypes.data)
        return out

    def fp16_to_fp32_bits(self, words: np.ndarray) -> np.ndarray:
        words = np.ascontiguousarray(words, dtype=np.uint16)
        out = np.empty(words.size, dtype=np.uint32)
        self.lib.zen5_fp16_to_fp32_bits(words.ctypes.data, out.ctypes.data, words.size)
        return out

    def iq4_unpack16(self, words: np.ndarray, variant: int = 0) -> tuple[np.ndarray, np.ndarray]:
        words = np.ascontiguousarray(words, dtype=np.uint16)
        lo = np.empty(words.size * 2, dtype=np.uint8)
        hi = np.empty(words.size * 2, dtype=np.uint8)
        self.lib.zen5_iq4_unpack16(words.ctypes.data, words.size, lo.ctypes.data, hi.ctypes.data, variant)
        return lo.view(np.uint16), hi.view(np.uint16)

    def q1_signdot16(self, masks: np.ndarray, q8: np.ndarray, variant: int = 0) -> np.ndarray:
        masks = np.ascontiguousarray(masks, dtype=np.uint16)
        q8 = np.ascontiguousarray(q8, dtype=np.int8)
        out = np.empty(masks.size, dtype=np.int32)
        self.lib.zen5_q1_signdot16(masks.ctypes.data, masks.size, q8.ctypes.data, out.ctypes.data, variant)
        return out


# ----------------------------------------------------------------------------------------------
# Data generation + exact NumPy references
# ----------------------------------------------------------------------------------------------

def aligned_empty(count: int, dtype, align: int = 64) -> np.ndarray:
    dtype = np.dtype(dtype)
    raw = np.zeros(count * dtype.itemsize + align, dtype=np.uint8)
    offset = (-raw.ctypes.data) % align
    return raw[offset:offset + count * dtype.itemsize].view(dtype)


def _fp16_bits(rng: np.random.Generator, n: int, lo: float = 1e-3, hi: float = 1e-2) -> np.ndarray:
    values = rng.uniform(lo, hi, n) * rng.choice([-1.0, 1.0], n)
    return values.astype(np.float16).view(np.uint16)


def make_iq4_data(seed: int, M: int, nb: int, q8_min: int = -127) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = aligned_empty(M * nb, IQ4_DT)
    W["d"] = _fp16_bits(rng, M * nb)
    W["scales_h"] = rng.integers(0, 1 << 16, M * nb, dtype=np.uint16)
    W["scales_l"] = rng.integers(0, 256, (M * nb, 4), dtype=np.uint8)
    W["qs"] = rng.integers(0, 256, (M * nb, 128), dtype=np.uint8)
    y = aligned_empty(nb, Q8K_DT)
    y["d"] = rng.uniform(1e-3, 2e-2, nb).astype(np.float32)
    y["qs"] = rng.integers(q8_min, 128, (nb, 256)).astype(np.int8)
    y["bsums"] = y["qs"].astype(np.int32).reshape(nb, 16, 16).sum(-1).astype(np.int16)
    return W, y


def make_q1_data(seed: int, M: int, nb: int, q8_min: int = -127) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = aligned_empty(M * nb, Q1_DT)
    W["d"] = _fp16_bits(rng, M * nb, 1e-2, 1e-1)
    W["pad"] = 0
    W["qs"] = rng.integers(0, np.iinfo(np.uint64).max, (M * nb, 4), dtype=np.uint64, endpoint=True)
    y = aligned_empty(8 * nb, Q80_DT)
    y["d"] = _fp16_bits(rng, 8 * nb, 1e-3, 2e-2)
    y["qs"] = rng.integers(q8_min, 128, (8 * nb, 32)).astype(np.int8)
    return W, y


def make_data(target: int, seed: int, M: int, nb: int, q8_min: int = -127):
    return (make_iq4_data if target == TARGET_IQ4 else make_q1_data)(seed, M, nb, q8_min)


def iq4_ls(W: np.ndarray) -> np.ndarray:
    ib = np.arange(8)
    lo = (W["scales_l"][:, ib // 2].astype(np.int64) >> (4 * (ib % 2))) & 0xF
    hi = (W["scales_h"].astype(np.int64)[:, None] >> (2 * ib)) & 3
    return (lo | (hi << 4)) - 32


def iq4_isum_ref(W: np.ndarray, y: np.ndarray, M: int, nb: int) -> np.ndarray:
    qs = W["qs"].astype(np.int64).reshape(M * nb, 8, 16)
    weights = np.concatenate([KVALUES_IQ4NL[qs & 0xF], KVALUES_IQ4NL[qs >> 4]], axis=2)
    q8 = y["qs"].astype(np.int64).reshape(nb, 8, 32)
    dots = np.einsum("rbsj,bsj->rbs", weights.reshape(M, nb, 8, 32), q8)
    return (dots * iq4_ls(W).reshape(M, nb, 8)).sum(-1)


def q1_signs(W: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(W["qs"]).astype("<u8").view(np.uint8).reshape(-1, 32)
    return np.unpackbits(raw, axis=1, bitorder="little").astype(np.int64) * 2 - 1


def q1_isum_ref(W: np.ndarray, y: np.ndarray, M: int, nb: int) -> np.ndarray:
    signs = q1_signs(W).reshape(M, nb, 8, 32)
    q8 = y["qs"].astype(np.int64).reshape(nb, 8, 32)
    return np.einsum("rbkj,bkj->rbk", signs, q8).reshape(M, nb * 8)


def isum_ref(target: int, W, y, M: int, nb: int) -> np.ndarray:
    return (iq4_isum_ref if target == TARGET_IQ4 else q1_isum_ref)(W, y, M, nb)


def fp16_to_fp32_bits_ref(words: np.ndarray) -> np.ndarray:
    """IEEE binary16 -> binary32 with x86 F16C semantics (exact; signalling NaNs are quieted)."""
    w = words.astype(np.uint32)
    sign = (w >> 15) << 31
    exp = (w >> 10) & 0x1F
    frac = w & 0x3FF
    normal = sign | ((exp + 112) << 23) | (frac << 13)
    sub = (frac.astype(np.float32) * np.float32(2.0 ** -24)).view(np.uint32) | sign
    special = sign | 0x7F800000 | (frac << 13) | np.where(frac != 0, 0x400000, 0).astype(np.uint32)
    out = np.where(exp == 0, sub, np.where(exp == 31, special, normal))
    return out.astype(np.uint32)


# ----------------------------------------------------------------------------------------------
# Gate 1: exhaustive 16-bit equivalence
# ----------------------------------------------------------------------------------------------

def _strip(result: dict) -> dict:
    keep = ("verdict", "count", "mismatches", "first_counterexample", "reason")
    return {k: result[k] for k in keep if k in result}


def gate_exhaustive_16bit(oracle, lib: Zen5Lib) -> dict:
    verify = oracle.verify_exhaustive_16bit
    rows: dict[str, dict] = {}

    def fp16_half(shift: int):
        def run(fn):
            return lambda w: ((fn(w) >> shift) & 0xFFFF).astype(np.uint16)
        return run(fp16_to_fp32_bits_ref), run(lib.fp16_to_fp32_bits)

    for label, shift, out_fmt in (("fp16_to_fp32_hi16", 16, "bf16"), ("fp16_to_fp32_lo16", 0, "fp16")):
        ref, cand = fp16_half(shift)
        rows[label] = _strip(verify("fp16", ref, cand, output_format=out_fmt))

    def unpack_ref(w: np.ndarray, high: bool) -> np.ndarray:
        w = w.astype(np.uint32)
        b0, b1 = (w >> 4) & 0xF if high else w & 0xF, (w >> 12) & 0xF if high else (w >> 8) & 0xF
        return (LUT_U8[b0].astype(np.uint16) | (LUT_U8[b1].astype(np.uint16) << 8)).astype(np.uint16)

    for variant, tag in ((0, "iq4_unpack"), (1, "iq4_unpack_neg_control")):
        for half, high in (("lo_nibbles", False), ("hi_nibbles", True)):
            rows[f"{tag}_{half}"] = _strip(verify(
                "fp16", lambda w, h=high: unpack_ref(w, h),
                lambda w, h=high, v=variant: lib.iq4_unpack16(w, v)[1 if h else 0]))

    rng = np.random.default_rng(16)
    probes = [np.eye(16, dtype=np.int64)[j] for j in range(16)]
    probes += [np.full(16, 127), np.full(16, -128), rng.integers(-128, 128, 16)]
    lanes = np.arange(16)

    def q1_ref(w: np.ndarray, q: np.ndarray) -> np.ndarray:
        signs = ((w.astype(np.int64)[:, None] >> lanes) & 1) * 2 - 1
        return (signs @ q).astype(np.int16).view(np.uint16)

    for variant, tag in ((0, "q1_signmask"), (1, "q1_signmask_neg_control")):
        results = [verify("fp16", lambda w, q=q: q1_ref(w, q),
                          lambda w, q=q, v=variant: lib.q1_signdot16(w, q, v).astype(np.int16).view(np.uint16))
                   for q in probes]
        failing = [i for i, r in enumerate(results) if r["verdict"] != "PASS"]
        rows[tag] = {"verdict": "FAIL" if failing else "PASS", "probes": len(probes),
                     "patterns_per_probe": 65536, "failing_probes": len(failing),
                     "mismatches": int(sum(r.get("mismatches", 0) for r in results)),
                     "first_counterexample": results[failing[0]].get("first_counterexample") if failing else None}

    positive = [k for k in rows if "neg_control" not in k]
    neg_rejected = (rows["iq4_unpack_neg_control_hi_nibbles"]["verdict"] == "FAIL"
                    and rows["q1_signmask_neg_control"]["verdict"] == "FAIL")
    ok = all(rows[k]["verdict"] == "PASS" for k in positive) and neg_rejected
    return {"verdict": "PASS" if ok else "FAIL", "negative_controls_rejected": neg_rejected, "checks": rows}


# ----------------------------------------------------------------------------------------------
# Gate 2: integer loop contracts
# ----------------------------------------------------------------------------------------------

def loop_contract(oracle):
    return oracle.KernelEquivalenceContract(bit_width=32, signed=True, overflow="no_overflow", alignment=64,
                                            non_aliasing=True, loop_bounds=(QK_K, 1 << 24), loop_multiple=QK_K)


def lemmas(oracle) -> dict:
    Lemma = oracle.BitVectorRewriteLemma
    q_domain = tuple(range(-128, 128))
    kv = tuple(int(v) for v in KVALUES_IQ4NL)
    return {
        "iq4_unsigned_shift": (Lemma(("w", "q"), ("mul", "w", "q"),
                                     ("sub", ("mul", ("add", "w", 128), "q"), ("mul", 128, "q")),
                                     (kv, q_domain)), True),
        "q1_bitmask": (Lemma(("b", "q"), ("mul", ("sub", ("mul", 2, "b"), 1), "q"),
                             ("sub", ("mul", 2, ("mul", "b", "q")), "q"), ((0, 1), q_domain)), True),
        "iq4_int32_headroom": (Lemma(("ls", "u", "q"),
                                     ("mul", ("mul", ("mul", 256, "ls"), "u"), "q"),
                                     ("mul", ("mul", ("mul", "ls", "u"), "q"), 256),
                                     ((-32, 31), (1, 241), (-128, 127))), True),
        "iq4_neg_control_no_compensation": (Lemma(("w", "q"), ("mul", "w", "q"),
                                                  ("mul", ("add", "w", 128), "q"), (kv, q_domain)), False),
        "q1_neg_control_no_bias": (Lemma(("b", "q"), ("mul", ("sub", ("mul", 2, "b"), 1), "q"),
                                         ("mul", 2, ("mul", "b", "q")), ((0, 1), q_domain)), False),
    }


def gate_loop_contracts(oracle, K: int = 4096, M: int = 64) -> dict:
    contract = loop_contract(oracle)
    nb = K // QK_K
    W, y = make_iq4_data(1, M, nb)
    out = aligned_empty(M * nb, np.int32)
    regions = tuple((a.ctypes.data, a.nbytes) for a in (W, y, out))
    rows = {}
    for name, (lemma, expect_pass) in lemmas(oracle).items():
        result = oracle.verify_integer_loop_contract(contract, lemma, trip_count=K, regions=regions)
        rows[name] = {"verdict": result["verdict"], "expected": "PASS" if expect_pass else "FAIL",
                      "coverage": result["coverage"], "checked_vectors": result["checked_vectors"],
                      "counterexample": result["counterexample"]}
    base = lemmas(oracle)["iq4_unsigned_shift"][0]
    bad_trip = oracle.verify_integer_loop_contract(contract, base, trip_count=K + 4, regions=regions)
    alias = ((regions[0][0], regions[0][1]), (regions[0][0] + 64, 64))
    bad_alias = oracle.verify_integer_loop_contract(contract, base, trip_count=K, regions=alias)
    rows["trip_count_violation"] = {"verdict": bad_trip["verdict"], "expected": "FAIL", "reason": bad_trip.get("reason")}
    rows["aliasing_violation"] = {"verdict": bad_alias["verdict"], "expected": "FAIL", "reason": bad_alias.get("reason")}
    ok = all(r["verdict"] == r["expected"] for r in rows.values())
    return {"verdict": "PASS" if ok else "FAIL", "trip_count": K, "alignment": contract.alignment,
            "loop_multiple": contract.loop_multiple, "lemmas": rows}


# ----------------------------------------------------------------------------------------------
# Gate 3: disassembly spill / hazard audit
# ----------------------------------------------------------------------------------------------

_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+(.*\S)\s*$")
_JUMP_RE = re.compile(r"^(j[a-z]+)\s+([0-9a-f]+)\b")


def audit_disassembly_text(text: str) -> dict:
    """Find backward-branch loops; require vpdpbusd zmm and no rsp/rbp stack traffic inside them."""
    insns = []
    for line in text.splitlines():
        m = _INSN_RE.match(line)
        if m:
            insns.append((int(m.group(1), 16), m.group(2).split("#")[0].strip()))
    loops = []
    for addr, text_insn in insns:
        jm = _JUMP_RE.match(text_insn)
        if jm and jm.group(1) != "jmp" and int(jm.group(2), 16) < addr:
            target = int(jm.group(2), 16)
            body = [t for a, t in insns if target <= a <= addr]
            loops.append(body)
    hot = [b for b in loops if any(t.startswith("vpdpbusd") for t in b)]
    if not hot:
        return {"verdict": "FAIL", "reason": "no vpdpbusd inner loop", "loops": len(loops)}
    body = max(hot, key=len)
    spills = [t for t in body if "[rsp" in t or "[rbp" in t]
    vnni = [t for t in body if t.startswith("vpdpbusd")]
    vnni_zmm = [t for t in vnni if "zmm" in t]
    reasons = []
    if spills:
        reasons.append("stack spill in hot loop")
    if len(vnni_zmm) != len(vnni) or not vnni_zmm:
        reasons.append("non-ZMM vpdpbusd fallback")
    return {"verdict": "FAIL" if reasons else "PASS", "reason": "; ".join(reasons) or None,
            "loop_instructions": len(body), "vpdpbusd_zmm": len(vnni_zmm), "vpdpbusd_total": len(vnni),
            "stack_refs": len(spills), "zmm_regs_used": len(set(re.findall(r"zmm\d+", " ".join(body))))}


def audit_zen5_disassembly(lib_path: Path, symbol: str) -> dict:
    cmd = ["objdump", "-d", "-M", "intel", "--no-show-raw-insn", f"--disassemble={symbol}", str(lib_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or f"<{symbol}>:" not in proc.stdout:
        return {"verdict": "FAIL", "reason": "objdump failed or symbol missing"}
    return {"symbol": symbol, **audit_disassembly_text(proc.stdout)}


# ----------------------------------------------------------------------------------------------
# Gate 4: FP64 oracle ceiling + int32 drift
# ----------------------------------------------------------------------------------------------

def _decode_half(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)


def oracle_problem(target: int, M: int = 64, K: int = 4096, seed: int = 4):
    nb = K // QK_K
    W, y = make_data(target, seed, M, nb)
    exact = isum_ref(target, W, y, M, nb)
    if target == TARGET_IQ4:
        inputs = (_decode_half(W["d"]).reshape(M, nb), y["d"].astype(np.float64), exact.astype(np.float64))

        def reference(dx, dy, s):
            return np.cumsum((dx * dy[None, :]) * s, axis=1)[:, -1]
    else:
        inputs = (_decode_half(W["d"]).reshape(M, nb), _decode_half(y["d"]), exact.astype(np.float64))

        def reference(d0, d1, s):
            inner = (s * d1[None, :]).reshape(M, nb, 8).sum(-1)
            return (d0 * inner).sum(-1)
    return W, y, nb, exact, inputs, reference


def drift_report(lib: Zen5Lib, target: int, name: str, W, y, M: int, nb: int, exact: np.ndarray) -> dict:
    got = lib.matvec_isum(target, name, W, y, M, nb).astype(np.int64)
    bad = np.argwhere(got != exact)
    first = None
    if bad.size:
        r, c = (int(v) for v in bad[0])
        first = {"row": r, "isum_index": c, "reference": int(exact[r, c]), "candidate": int(got[r, c])}
    return {"mismatches": int(bad.shape[0]), "total": int(exact.size), "first_counterexample": first}


def candidate_numeric_gate(oracle, lib: Zen5Lib, cand: Candidate, M: int = 64, K: int = 4096) -> dict:
    target = cand.target
    W, y, nb, exact, inputs, reference = oracle_problem(target, M, K)
    drift = {"vs_scalar_exact": drift_report(lib, target, cand.name, W, y, M, nb, exact)}
    for base in BASELINES[target]:
        base_isum = lib.matvec_isum(target, base, W, y, M, nb).astype(np.int64)
        drift[f"vs_{base}"] = drift_report(lib, target, cand.name, W, y, M, nb, base_isum)
    Wf, yf = make_data(target, 5, 8, 7, q8_min=-128)  # full int8 domain + odd tail
    drift["full_int8_domain_vs_scalar"] = drift_report(lib, target, cand.name, Wf, yf, 8, 7,
                                                       isum_ref(target, Wf, yf, 8, 7))
    candidate_out = lib.matvec(target, cand.name, W, y, M, nb).astype(np.float64)
    ceilings = {}
    for base in BASELINES[target]:
        eager = lib.matvec(target, base, W, y, M, nb).astype(np.float64)
        res = oracle.evaluate_fp64_oracle_ceiling(reference, inputs, eager, candidate_out, tol=0.0)
        ceilings[base] = {k: res.get(k) for k in ("verdict", "exceeded_metrics", "eager_baseline_errors",
                                                   "candidate_errors", "reason")}
    zero_drift = all(d["mismatches"] == 0 for d in drift.values())
    ok = zero_drift and all(c["verdict"] == "PASS" for c in ceilings.values())
    return {"verdict": "PASS" if ok else "FAIL", "M": M, "K": K, "zero_int32_drift": zero_drift,
            "int32_drift": drift, "fp64_ceiling": ceilings}


# ----------------------------------------------------------------------------------------------
# Gate 5: NaN prefill + canaries + guard-page input over-read
# ----------------------------------------------------------------------------------------------

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_PAGE = mmap.PAGESIZE
_GUARD_KEEP: list = []


def guarded_copy(arr: np.ndarray) -> np.ndarray:
    """Copy arr so its last byte abuts a PROT_NONE page (any over-read faults)."""
    nbytes = arr.nbytes
    pages = (nbytes + _PAGE - 1) // _PAGE
    mm = mmap.mmap(-1, (pages + 1) * _PAGE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    start = pages * _PAGE - nbytes
    view = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=start)
    view[:] = arr.view(np.uint8).reshape(-1)
    if _LIBC.mprotect(base + pages * _PAGE, _PAGE, 0) != 0:
        raise OSError(ctypes.get_errno(), "mprotect failed")
    _GUARD_KEEP.append(mm)
    return view.view(arr.dtype)


def canary_buffer(n_words: int, guard: int = 16) -> np.ndarray:
    buf = np.empty(n_words + 2 * guard, dtype=np.uint32)
    buf[:guard] = np.resize(np.array(CANARY_WORDS, dtype=np.uint32), guard)
    buf[guard + n_words:] = np.resize(np.array(CANARY_WORDS, dtype=np.uint32), guard)
    buf[guard:guard + n_words] = NAN_FILL
    return buf


def canary_intact(buf: np.ndarray, n_words: int, guard: int = 16) -> bool:
    pattern = np.resize(np.array(CANARY_WORDS, dtype=np.uint32), guard)
    return bool(np.array_equal(buf[:guard], pattern) and np.array_equal(buf[guard + n_words:], pattern))


def candidate_canary_gate(lib: Zen5Lib, name: str, target: int, guard: int = 16) -> dict:
    rows = []
    for M, nb in ((3, 1), (4, 3), (2, 16)):
        W, y = make_data(target, 7 + nb, M, nb, q8_min=-128)
        Wg, yg = guarded_copy(W), guarded_copy(y)
        per = 8 if target == TARGET_Q1 else 1
        n_int = M * nb * per
        ibuf = canary_buffer(n_int, guard)
        lib.matvec_isum(target, name, Wg, yg, M, nb, out=ibuf[guard:guard + n_int].view(np.int32))
        fbuf = canary_buffer(M, guard)
        lib.matvec(target, name, Wg, yg, M, nb, out=fbuf[guard:guard + M].view(np.float32))
        floats = fbuf[guard:guard + M].view(np.float32)
        rows.append({
            "M": M, "nb": nb,
            "isum_canary_intact": canary_intact(ibuf, n_int, guard),
            "isum_nan_prefill_overwritten": bool(np.all(ibuf[guard:guard + n_int] != NAN_FILL)),
            "dot_canary_intact": canary_intact(fbuf, M, guard),
            "dot_outputs_finite": bool(np.all(np.isfinite(floats))),
            "dot_matches_unguarded": bool(np.array_equal(floats, lib.matvec(target, name, W, y, M, nb))),
        })
    ok = all(all(v for k, v in r.items() if k not in ("M", "nb")) for r in rows)
    return {"verdict": "PASS" if ok else "FAIL", "guard_words": guard, "input_guard_page": True, "cases": rows}


# ----------------------------------------------------------------------------------------------
# Untrusted search + trusted replay
# ----------------------------------------------------------------------------------------------

def untrusted_search(budget: int, seed: int = 0) -> list[Candidate]:
    """Bounded proposer: a seeded permutation of the candidate pool truncated to `budget`."""
    order = np.random.default_rng(seed).permutation(len(CANDIDATE_POOL))
    return [CANDIDATE_POOL[i] for i in order[:max(0, budget)]]


def trusted_replay(oracle, lib: Zen5Lib, cand: Candidate) -> dict:
    numeric = candidate_numeric_gate(oracle, lib, cand)
    audit = audit_zen5_disassembly(lib.path, cand.name + "_isum")
    canary = candidate_canary_gate(lib, cand.name, cand.target)
    gates = {"disassembly_audit": audit, "fp64_oracle_and_drift": numeric, "canary_oob": canary}
    accepted = all(g["verdict"] == "PASS" for g in gates.values())
    counterexample = None
    if not numeric["zero_int32_drift"]:
        counterexample = next(d["first_counterexample"] for d in numeric["int32_drift"].values()
                              if d["first_counterexample"])
    return {"name": cand.name, "target": TARGET_NAMES[cand.target], "schedule": cand.schedule,
            "negative_control": cand.negative_control, "decision": "ACCEPT" if accepted else "REJECT",
            "counterexample": counterexample, "gates": gates}


def run_verification(lib_path: Path | None = None, oracle_path: str | None = None, budget: int = 16,
                     seed: int = 0) -> dict:
    started = time.perf_counter()
    if lib_path is None:
        lib_path, _ = build()
    oracle = load_oracle(oracle_path)
    lib = Zen5Lib(lib_path)
    layout = {"iq4_xs": lib.sizeof(0), "q8_K": lib.sizeof(1), "q1_0": lib.sizeof(2), "q8_0": lib.sizeof(3)}
    layout_ok = layout == {"iq4_xs": IQ4_DT.itemsize, "q8_K": Q8K_DT.itemsize, "q1_0": Q1_DT.itemsize,
                           "q8_0": Q80_DT.itemsize}
    global_gates = {"exhaustive_16bit": gate_exhaustive_16bit(oracle, lib),
                    "integer_loop_contracts": gate_loop_contracts(oracle)}
    proposals = untrusted_search(budget, seed)
    replays = [trusted_replay(oracle, lib, c) for c in proposals]
    valid_ok = all(r["decision"] == "ACCEPT" for r in replays if not r["negative_control"])
    neg_ok = all(r["decision"] == "REJECT" and r["counterexample"] for r in replays if r["negative_control"])
    ok = (layout_ok and valid_ok and neg_ok and all(g["verdict"] == "PASS" for g in global_gates.values()))
    return {
        "schema": SCHEMA, "kind": "verification", "verdict": "PASS" if ok else "FAIL",
        "layout_bytes": layout, "layout_ok": layout_ok,
        "search": {"pool": len(CANDIDATE_POOL), "budget": budget, "proposed": len(proposals)},
        "accepted": sorted(r["name"] for r in replays if r["decision"] == "ACCEPT"),
        "rejected": sorted(r["name"] for r in replays if r["decision"] == "REJECT"),
        "valid_candidates_accepted": valid_ok, "negative_controls_rejected": neg_ok,
        "global_gates": global_gates, "candidates": replays,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


# ----------------------------------------------------------------------------------------------
# Benchmark side: thermal gate, ABBA runner, perf stat, receipt
# ----------------------------------------------------------------------------------------------

def read_k10temp(hwmon_root: Path = Path("/sys/class/hwmon")) -> float | None:
    temps = []
    for node in sorted(Path(hwmon_root).glob("hwmon*")):
        try:
            if (node / "name").read_text().strip() != "k10temp":
                continue
            for sensor in node.glob("temp*_input"):
                temps.append(int(sensor.read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


def wait_for_thermal(limit_c: float = 75.0, timeout_s: float = 300.0, poll_s: float = 5.0,
                     reader=read_k10temp) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        temp = reader()
        if temp is None or temp <= limit_c:
            return {"ok": True, "temp_c": temp, "limit_c": limit_c}
        if time.monotonic() >= deadline:
            return {"ok": False, "temp_c": temp, "limit_c": limit_c}
        time.sleep(poll_s)


def bench_env(threads: int) -> dict:
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "close", "OMP_PLACES": "threads"})
    return env


def run_abba(bench: Path, target: int, a: str, b: str, M: int, K: int, threads: int, cpus: str,
             rounds: int = 7, reps: int = 20) -> dict:
    cmd = ["taskset", "-c", cpus, str(bench), "--target", TARGET_NAMES[target], "--a", a, "--b", b,
           "--M", str(M), "--K", str(K), "--threads", str(threads), "--rounds", str(rounds), "--reps", str(reps)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=bench_env(threads))
    return json.loads(proc.stdout.strip().splitlines()[-1])


def parse_perf_csv(text: str) -> dict:
    counters = {}
    for line in text.splitlines():
        parts = line.split(",")
        if len(parts) < 3 or parts[2] not in PERF_EVENTS.split(","):
            continue
        try:
            counters[parts[2]] = float(parts[0])
        except ValueError:
            counters[parts[2]] = None
    return counters


def find_perf_binary() -> str:
    """Resolve a working perf binary (handles Ubuntu kernel-matched wrapper mismatch)."""
    for candidate in sorted(Path("/usr/lib").glob("linux-tools-*/perf"), reverse=True):
        if os.access(candidate, os.X_OK):
            return str(candidate)
    return "perf"


def run_perf(bench: Path, target: int, name: str, M: int, K: int, threads: int, cpus: str,
             rounds: int, reps: int) -> dict:
    cmd = [find_perf_binary(), "stat", "-x,", "-e", PERF_EVENTS, "--", "taskset", "-c", cpus, str(bench),
           "--target", TARGET_NAMES[target], "--only", name, "--M", str(M), "--K", str(K), "--threads",
           str(threads), "--rounds", str(rounds), "--reps", str(reps)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=bench_env(threads))
    counters = parse_perf_csv(proc.stderr)
    cyc, ins = counters.get("cycles"), counters.get("instructions")
    return {"kernel": name, "counters": counters, "ipc": (ins / cyc) if cyc and ins else None,
            "returncode": proc.returncode}


def go_verdict(rows: list[dict], verified: bool, threshold: float = GO_SPEEDUP) -> dict:
    """GO for a target when one candidate beats the baseline by >= threshold on every shape, 0 drift."""
    per_target: dict[str, dict] = {}
    for target in sorted({r["target"] for r in rows}):
        best = None
        for cand in sorted({r["b"] for r in rows if r["target"] == target}):
            mine = [r for r in rows if r["target"] == target and r["b"] == cand]
            speed = min(min(r["paired_speedup"], r["median_speedup"]) for r in mine)
            drift = sum(r["isum_drift"] for r in mine)
            if best is None or (drift == 0, speed) > (best["isum_drift"] == 0, best["min_speedup"]):
                best = {"candidate": cand, "min_speedup": speed, "isum_drift": drift}
        best["verdict"] = "GO" if verified and best["isum_drift"] == 0 and best["min_speedup"] >= threshold else "NO_GO"
        per_target[target] = best
    overall = "GO" if per_target and any(v["verdict"] == "GO" for v in per_target.values()) else "NO_GO"
    return {"verdict": overall, "threshold": threshold, "per_target": per_target}


def compact(obj, digits: int = 6):
    """Round floats and stringify huge magnitudes so receipts never carry 12-19 digit runs."""
    if isinstance(obj, dict):
        return {k: compact(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [compact(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)) or obj is None or isinstance(obj, str):
        return bool(obj) if isinstance(obj, np.bool_) else obj
    if isinstance(obj, (int, np.integer)):
        value = int(obj)
        return value if abs(value) < 10 ** 11 else f"{value:.6e}"
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not np.isfinite(value):
            return str(value)
        if value != 0 and (abs(value) >= 1e11 or abs(value) < 1e-6):
            return f"{value:.6e}"
        return round(value, digits)
    return str(obj)


def pii_findings(text: str) -> list[str]:
    return PII_RE.findall(text)


def dump_json(obj: dict, path: Path) -> str:
    text = json.dumps(compact(obj), indent=1, sort_keys=True)
    found = pii_findings(text)
    if found:
        raise ValueError(f"PII-like long digit runs in output: {len(found)}")
    Path(path).write_text(text + "\n")
    return text


def summarize_verification(summary: dict) -> dict:
    """Compact verification view for the receipt (drops bulky per-case detail)."""
    return {
        "verdict": summary["verdict"], "accepted": summary["accepted"], "rejected": summary["rejected"],
        "negative_controls_rejected": summary["negative_controls_rejected"],
        "global_gates": {k: v["verdict"] for k, v in summary["global_gates"].items()},
        "candidates": {r["name"]: {"decision": r["decision"],
                                   "gates": {k: v["verdict"] for k, v in r["gates"].items()},
                                   "counterexample": r["counterexample"]} for r in summary["candidates"]},
    }


def run_bench(args, summary: dict, bench: Path) -> dict:
    accepted = {c.name: c for c in CANDIDATE_POOL if c.name in summary["accepted"]}
    shapes = BENCH_SHAPES if not args.smoke else ({"label": "smoke", "M": 64, "K": 1024},)
    first_cpu = args.cpus.split(",")[0].split("-")[0]
    rows, aux_avx2_rows, perf_rows, thermal = [], [], [], []
    for shape in shapes:
        s_threads = shape.get("threads_override", args.threads)
        s_cpus = first_cpu if s_threads == 1 else args.cpus
        for cand in accepted.values():
            baseline = BASELINES[cand.target][0]
            gate = wait_for_thermal(args.temp_limit, args.thermal_timeout)
            thermal.append({"shape": shape["label"], **gate})
            if not gate["ok"]:
                continue
            row = run_abba(bench, cand.target, baseline, cand.name, shape["M"], shape["K"], s_threads,
                           s_cpus, args.rounds, args.reps)
            rows.append({"shape": shape["label"], **row})
            if cand.target == TARGET_IQ4 and len(BASELINES[cand.target]) > 1:
                avx2_row = run_abba(bench, cand.target, BASELINES[cand.target][1], cand.name, shape["M"],
                                    shape["K"], s_threads, s_cpus, args.rounds, args.reps)
                aux_avx2_rows.append({"shape": shape["label"], **avx2_row})
        if args.perf:
            for target in sorted({c.target for c in accepted.values()}):
                names = list(BASELINES[target]) + [c.name for c in accepted.values() if c.target == target]
                for name in names:
                    perf_rows.append({"shape": shape["label"], "threads": s_threads, **run_perf(
                        bench, target, name, shape["M"], shape["K"], s_threads, s_cpus,
                        max(1, args.rounds // 2), args.reps)})
    thermal_ok = all(t["ok"] for t in thermal)
    verdict = go_verdict(rows, summary["verdict"] == "PASS" and thermal_ok) if rows else {
        "verdict": "NO_GO", "threshold": GO_SPEEDUP, "per_target": {}}
    return {"schema": SCHEMA, "kind": "receipt", "verdict": verdict["verdict"], "decision": verdict,
            "config": {"threads": args.threads, "cpus": args.cpus, "rounds": args.rounds, "reps": args.reps,
                       "temp_limit_c": args.temp_limit, "cflags": " ".join(CFLAGS), "smoke": args.smoke},
            "thermal": thermal, "abba": rows, "abba_vs_upstream_avx2": aux_avx2_rows,
            "perf_stat": perf_rows, "verification": summarize_verification(summary)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true", help="build + run all trusted gates")
    mode.add_argument("--bench", action="store_true", help="verify, then thermally gated ABBA + perf stat")
    p.add_argument("--out-dir", type=Path, default=HERE)
    p.add_argument("--oracle-path", default=None)
    p.add_argument("--budget", type=int, default=len(CANDIDATE_POOL))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cpus", default="48-95")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--temp-limit", type=float, default=75.0)
    p.add_argument("--thermal-timeout", type=float, default=300.0)
    p.add_argument("--no-perf", dest="perf", action="store_false")
    p.add_argument("--smoke", action="store_true", help="tiny bench shape (CI smoke on few cores)")
    p.add_argument("--force-build", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    lib_path, bench = build(args.out_dir, force=args.force_build)
    summary = run_verification(lib_path, args.oracle_path, args.budget, args.seed)
    dump_json(summary, args.out_dir / VERIFY_JSON)
    brief = {"verdict": summary["verdict"], "accepted": summary["accepted"], "rejected": summary["rejected"],
             "negative_controls_rejected": summary["negative_controls_rejected"],
             "elapsed_seconds": summary["elapsed_seconds"]}
    print(json.dumps(brief))
    if args.verify_only:
        return 0 if summary["verdict"] == "PASS" else 1
    if summary["verdict"] != "PASS":
        print(json.dumps({"verdict": "NO_GO", "reason": "verification failed"}))
        return 1
    receipt = run_bench(args, summary, bench)
    dump_json(receipt, args.out_dir / RECEIPT_JSON)
    print(json.dumps({"verdict": receipt["verdict"], "decision": compact(receipt["decision"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
