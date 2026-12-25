"""KERNEL-HYPERHADAMARD-GFX90A-MFMA-1 -- offline algebra + ISA receipt gates (no GPU execution).

Mirrors bench_hyperhadamard.hip index formulas 1:1 and verifies, against exact Sylvester Hadamard matrices:
  * gfx90a v_mfma_f32_16x16x16{f16,bf16_1k} lane maps (A/B/C) and the C-layout == B-layout fixed point,
  * the derived commuting radix-2 schedule (planner over physical lane/reg bit slots, zero shuffle ops),
  * lane-exact emulation of (c1) mfma_tok and (c2) mfma_vec for N=128 and N=256,
  * the EXL3-6 baseline (LDS phase buffer coverage + 7/8-step __shfl_xor FWHT),
  * f16 / f16x2 / bf16x2 operand-split error vs the bench's rel_l2 gates,
  * gfx90a ISA receipt (VGPR/AGPR/LDS/scratch/spill + instruction census) and bench JSON receipt schema.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "scripts" / "benchmark" / "bench_hyperhadamard_gfx90a.hip"
ISA = HERE / "bench_hyperhadamard-hip-amdgcn-amd-amdhsa-gfx90a.s"
CODE_OBJ = HERE / "bench_hyperhadamard-hip-amdgcn-amd-amdhsa-gfx90a.out"
RECEIPT = HERE / "isa_receipt.json"
BENCH_JSON = HERE / "out.json"

TOL = {"fp32": 1e-6, "f16": 2e-3, "f16x2": 2e-6, "bf16x2": 3e-5}  # == VINFO[].tol_rel_l2 in the .hip
CPW = 4
VARIANTS = ["base_lds", "reg_shfl", "mfma_tok_f16", "mfma_tok_f16x2", "mfma_tok_bf16x2",
            "mfma_vec_f16", "mfma_vec_f16x2", "mfma_vec_bf16x2"]
MS = [1, 4, 8, 16, 32, 64]


# ---------------------------------------------------------------------------------------------- Hadamard basics
def hsgn(a, b):
    return np.where(np.bitwise_count(np.bitwise_and(a, b)) & 1, -1.0, 1.0)


def sylvester(n: int) -> np.ndarray:
    i = np.arange(n)
    return hsgn(i[:, None], i[None, :])


def sylvester_kron(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


@pytest.mark.parametrize("n", [16, 128, 256])
def test_sylvester_exact(n):
    h = sylvester(n)
    assert np.array_equal(h, sylvester_kron(n))
    assert np.array_equal(h @ h, n * np.eye(n))
    assert np.array_equal(h, h.T)


# ---------------------------------------------------------------------------------------------- MFMA lane maps
L = np.arange(64)[:, None]
E = np.arange(4)[None, :]
LM, G = L % 16, L // 16
# (row, col) of each (lane, reg) for each operand -- == header comment of the .hip and mma.cuh tile<16,16>
MAP_A = (LM + 0 * E, 4 * G + E)  # A[i][k]
MAP_B = (4 * G + E, LM + 0 * E)  # B[k][j]
MAP_C = (4 * G + E, LM + 0 * E)  # C[i][j]


def frag_to_mat(frag, m):
    out = np.full((16, 16), np.nan)
    out[m[0], m[1]] = frag
    assert not np.isnan(out).any()
    return out


def mat_to_frag(mat, m):
    return mat[m[0], m[1]]


def test_lane_maps_bijective():
    for m in (MAP_A, MAP_B, MAP_C):
        flat = (m[0] * 16 + m[1]).ravel()
        assert sorted(flat.tolist()) == list(range(256))


def test_c_layout_is_b_layout_fixed_point():
    # C[i][j] at (L,e) has i=4g+e, j=L%16 == B[k][j] with k=i: output feeds next B operand with no data movement
    assert np.array_equal(MAP_C[0], MAP_B[0]) and np.array_equal(MAP_C[1], MAP_B[1])
    # and C is the transpose of A's placement (A-in swaps the two 4-bit slot groups)
    assert np.array_equal(MAP_C[0], MAP_A[1]) and np.array_equal(MAP_C[1], MAP_A[0])


def to_f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return ((u >> 16) << 16).astype(np.uint32).view(np.float32).astype(np.float64)


def f16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)


def split(x, prec):
    """Operand terms exactly as mm<P,...>() in the .hip (x is f32)."""
    x = to_f32(x)
    if prec == "exact":
        return [x]
    if prec == "f16":
        return [f16(x)]
    if prec == "f16x2":
        hi = f16(x)
        return [hi, f16(to_f32(x - hi))]
    if prec == "bf16x2":
        hi = bf16(x)
        return [hi, bf16(to_f32(x - hi))]
    raise ValueError(prec)


def mfma(a_frag, b_frag, c_frag):
    a, b, c = frag_to_mat(a_frag, MAP_A), frag_to_mat(b_frag, MAP_B), frag_to_mat(c_frag, MAP_C)
    return to_f32(mat_to_frag(a @ b + c, MAP_C))  # f32 accumulator


def mm(prec, data_is_a, x, k, acc):
    for term in split(x, prec):
        acc = mfma(term, k, acc) if data_is_a else mfma(k, term, acc)
    return acc


def zero():
    return np.zeros((64, 4))


def h16_frag():  # make_op(hsgn(lm, 4g+e)) -- valid as A[i=lm][k] and as B[k][j=lm] (H16 symmetric)
    return hsgn(LM + 0 * E, 4 * G + E)


def h2_frag(hn):
    i = 4 * G + E
    if hn == 256:
        return hsgn(LM + 0 * E, i)
    return np.where((LM >> 3) == (i >> 3), hsgn(LM & 7, i & 7), 0.0)


def test_mfma_emulator_matches_matmul():
    rng = np.random.default_rng(0)
    a, b, c = rng.integers(-4, 5, (3, 16, 16)).astype(float)
    d = mfma(mat_to_frag(a, MAP_A), mat_to_frag(b, MAP_B), mat_to_frag(c, MAP_C))
    assert np.array_equal(frag_to_mat(d, MAP_C), a @ b + c)


# ---------------------------------------------------------------------------------------------- kernel emulators
def emu_mfma_tok(x16, hn, prec="exact"):
    """k_mfma_tok: x16[lm, n] for 16 vectors; lane (lm,g), tile t, reg e <-> n = 16t + 4g + e."""
    t_count = hn // 16
    hk = h16_frag()
    c = []
    for t in range(t_count):
        xf = x16[LM + 0 * E, 16 * t + 4 * G + E]
        c.append(mm(prec, False, xf, hk, zero()))
    s = 1
    while s < t_count:
        for t in range(t_count):
            if not t & s:
                a, b = c[t], c[t | s]
                c[t], c[t | s] = to_f32(a + b), to_f32(a - b)
        s <<= 1
    out = np.full_like(x16, np.nan, dtype=float)
    for t in range(t_count):
        out[LM + 0 * E, 16 * t + 4 * G + E] = c[t]
    return out


def emu_mfma_vec(chunk, hn, prec="exact"):
    """k_mfma_vec: 256-float chunk; in p = 16*lm + 4g + e (A-layout), out p = 16*(4g+e) + lm (C-layout)."""
    xf = chunk[16 * LM + 4 * G + E]
    t1 = mm(prec, True, xf, h16_frag(), zero())
    t2 = mm(prec, False, t1, h2_frag(hn), zero())
    out = np.full(256, np.nan)
    out[16 * (4 * G + E) + LM] = t2
    return out


def emu_fwht_reg(vec, q):
    """fwht_reg<Q>: lane l holds idx l + 64q; register stages, then __shfl_xor 32..1."""
    lane = np.arange(64)
    v = [vec[lane + 64 * qq].astype(float) for qq in range(q)]
    s = 1
    while s < q:
        for qq in range(q):
            if not qq & s:
                a, b = v[qq], v[qq | s]
                v[qq], v[qq | s] = a + b, a - b
        s <<= 1
    steps = int(np.log2(q))
    h = 32
    while h >= 1:
        for qq in range(q):
            p = v[qq][lane ^ h]
            v[qq] = np.where(lane & h, p - v[qq], v[qq] + p)
        h >>= 1
        steps += 1
    out = np.empty(64 * q)
    for qq in range(q):
        out[lane + 64 * qq] = v[qq]
    return out, steps


@pytest.mark.parametrize("hn", [128, 256])
def test_mfma_tok_exact(hn):
    rng = np.random.default_rng(hn)
    x = rng.integers(-1000, 1001, (16, hn)).astype(float)  # integers: exact in f32 -> bit-exact check
    assert np.array_equal(emu_mfma_tok(x, hn), x @ sylvester(hn).T)


@pytest.mark.parametrize("hn", [128, 256])
def test_mfma_vec_exact(hn):
    rng = np.random.default_rng(hn + 1)
    x = rng.integers(-1000, 1001, 256).astype(float)
    got = emu_mfma_vec(x, hn)
    want = np.concatenate([sylvester(hn) @ blk for blk in x.reshape(-1, hn)])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("hn,steps", [(128, 7), (256, 8)])
def test_baseline_fwht_reg_natural_order(hn, steps):
    rng = np.random.default_rng(7)
    x = rng.integers(-1000, 1001, hn).astype(float)
    got, n = emu_fwht_reg(x, hn // 64)
    assert n == steps
    assert np.array_equal(got, sylvester(hn) @ x)


@pytest.mark.parametrize("hn,bm", [(128, 16), (128, 32), (128, 64), (256, 16), (256, 32)])
def test_baseline_lds_phase_buffer_coverage(hn, bm):
    """k_base_lds: stage2_mfma C-layout fragments written to out[(m-mb)*HN+col] cover the tile exactly once."""
    mw = 4 if bm >= 64 else bm // 16
    mt_n, nw = bm // (16 * mw), 4 // mw
    nt = hn // 16 // nw
    hits = np.zeros(bm * hn, dtype=int)
    for wave in range(4):
        ms, nc = (wave % mw) * 16 * mt_n, (wave // mw) * nt * 16
        for mt, n, j in itertools.product(range(mt_n), range(nt), range(4)):
            m = ms + mt * 16 + G.ravel() * 4 + j
            col = nc + n * 16 + LM.ravel()
            np.add.at(hits, m * hn + col, 1)
    assert np.all(hits == 1)
    assert bm * hn * 4 <= 32768


# ---------------------------------------------------------------------------------------------- schedule planner
SLOTS = ["r0", "r1", "l4", "l5", "l0", "l1", "l2", "l3"]  # k-slots (reg e bits, lane g bits) | i/j-slots (lane%16)
K_SLOTS, IJ_SLOTS = SLOTS[:4], SLOTS[4:]


def plan(layout, n_bits, tile_bits=(), max_ops=8):
    """Greedy commuting-stage planner. layout: slot -> logical bit. Ops:
       mfma_B (data as B): transforms bits in K_SLOTS, layout unchanged (C==B fixed point);
       mfma_A (data as A): transforms bits in K_SLOTS, swaps K_SLOTS <-> IJ_SLOTS;
       reg   : radix-2 butterfly on a bit held in the in-lane tile index (VALU only).
       No shuffle/LDS op exists, so any plan found is zero-shuffle by construction."""
    layout, done, ops = dict(layout), set(), []
    todo = set(range(n_bits))
    while todo - done and len(ops) < max_ops:
        k_bits = {layout[s] for s in K_SLOTS}
        ij_bits = {layout[s] for s in IJ_SLOTS}
        if k_bits & (todo - done) == k_bits and k_bits:
            # pick A if the untransformed remainder sits in IJ slots (moves it into K slots), else B
            nxt = "mfma_A" if ij_bits & (todo - done) else "mfma_B"
            ops.append((nxt, sorted(k_bits)))
            done |= k_bits
            if nxt == "mfma_A":
                for a, b in zip(K_SLOTS, IJ_SLOTS):
                    layout[a], layout[b] = layout[b], layout[a]
            continue
        rem = sorted(set(tile_bits) & (todo - done))
        if rem:
            ops.append(("reg", [rem[0]]))
            done.add(rem[0])
            continue
        break
    return ops, layout, done == todo


def test_plan_vec256_two_mfma_zero_shuffle():
    # k_mfma_vec input: p = 16*lm + 4g + e -> p bits 0,1 = e; 2,3 = g; 4..7 = lm
    layout = dict(zip(SLOTS, [0, 1, 2, 3, 4, 5, 6, 7]))
    ops, final, ok = plan(layout, 8)
    assert ok and ops == [("mfma_A", [0, 1, 2, 3]), ("mfma_B", [4, 5, 6, 7])]
    # final placement == kernel store formula p = 16*(4g+e) + lm
    assert [final[s] for s in K_SLOTS] == [4, 5, 6, 7] and [final[s] for s in IJ_SLOTS] == [0, 1, 2, 3]


def test_plan_vec128_dual_block():
    # bit 7 (block select) must NOT be transformed: second stage operator is I2 (x) H8 on bits 4..6
    h2 = frag_to_mat(h2_frag(128), MAP_A)
    assert np.array_equal(h2, np.kron(np.eye(2), sylvester(8)))
    layout = dict(zip(SLOTS, [0, 1, 2, 3, 4, 5, 6, 7]))
    ops, _, _ = plan(layout, 8)
    assert ops[0] == ("mfma_A", [0, 1, 2, 3])


@pytest.mark.parametrize("hn", [128, 256])
def test_plan_tok_operand_swapped(hn):
    # k_mfma_tok: n = 16t + 4g + e; lane%16 = vector (batch). n bits 0..3 in K slots, 4.. in tile index.
    layout = dict(zip(SLOTS, [0, 1, 2, 3, "v0", "v1", "v2", "v3"]))
    tbits = list(range(4, int(np.log2(hn))))
    ops, final, ok = plan(layout, int(np.log2(hn)), tile_bits=tbits)
    assert ok
    assert ops[0] == ("mfma_B", [0, 1, 2, 3]) and [o[0] for o in ops[1:]] == ["reg"] * len(tbits)
    assert final == layout  # layout fixed point -> float4 store at 16t + 4g


@pytest.mark.parametrize("n", [128, 256])
def test_radix2_stages_commute(n):
    bits = int(np.log2(n))
    stages = [np.kron(np.kron(np.eye(n >> (b + 1)), sylvester(2)), np.eye(1 << b)) for b in range(bits)]
    for a, b in itertools.combinations(stages, 2):
        assert np.array_equal(a @ b, b @ a)
    rng = np.random.default_rng(n)
    for _ in range(5):
        prod = np.eye(n)
        for idx in rng.permutation(bits):
            prod = stages[idx] @ prod
        assert np.array_equal(prod, sylvester(n))
    # grouped factorization used by both MFMA schedules: H_N = H_{N/16} (x) H16
    assert np.array_equal(np.kron(sylvester(n // 16), sylvester(16)), sylvester(n))


# ---------------------------------------------------------------------------------------------- precision gates
def exl3_like(rng, shape):
    x = 256.0 * rng.standard_normal(shape)
    flat = x.reshape(-1)
    flat[::97] *= 8.0
    return to_f32(x) / 256.0  # PRESCALE applied in f32 (exact: power of two)


def rel_l2(got, want):
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


@pytest.mark.parametrize("hn", [128, 256])
@pytest.mark.parametrize("prec", ["f16", "f16x2", "bf16x2"])
def test_precision_within_bench_gate(hn, prec):
    rng = np.random.default_rng(hn * 7 + len(prec))
    h = sylvester(hn) / np.sqrt(hn)
    x = exl3_like(rng, (16, hn))
    tok = emu_mfma_tok(x, hn, prec) / np.sqrt(hn)
    e_tok = rel_l2(tok, x @ h.T)
    chunk = exl3_like(rng, 256)
    vec = emu_mfma_vec(chunk, hn, prec) / np.sqrt(hn)
    want = np.concatenate([h @ blk for blk in chunk.reshape(-1, hn)])
    e_vec = rel_l2(vec, want)
    assert e_tok <= TOL[prec] / 3 and e_vec <= TOL[prec] / 3, (e_tok, e_vec)
    if prec != "f16":  # split terms must beat single f16 by >= 100x
        assert max(e_tok, e_vec) < TOL["f16"] / 100


def test_tolerances_match_hip_source():
    src = SRC.read_text()
    for name, prec in [("mfma_tok_f16", "f16"), ("mfma_tok_f16x2", "f16x2"), ("mfma_vec_bf16x2", "bf16x2"),
                       ("base_lds", "fp32")]:
        m = re.search(r'\{"%s", "[a-z0-9]+", "%s", ([0-9.e-]+)\}' % (name, prec), src)
        assert m, name
        assert float(m.group(1)) == TOL[prec]


# ---------------------------------------------------------------------------------------------- ISA receipt
KFAM = {"k_base_lds": "a", "k_reg_shfl": "b", "k_mfma_tok": "c1", "k_mfma_vec": "c2"}
PREC_ID = {0: "f16", 1: "f16x2", 2: "bf16x2"}
INSN = {
    "mfma": r"\bv_mfma_\w+",
    "mfma_f16": r"\bv_mfma_f32_16x16x16f16\b",
    "mfma_bf16": r"\bv_mfma_f32_16x16x16bf16_1k\b",
    "ds_any": r"\bds_\w+",
    "ds_bpermute": r"\bds_bpermute_b32\b",
    "ds_swizzle": r"\bds_swizzle_b32\b",
    "ds_rw": r"\bds_(?:read|write|load|store)\w*",
    "dpp": r"\b(?:quad_perm|row_shl|row_shr|row_ror|row_mirror|row_half_mirror|row_bcast|wave_\w+):",
    "scratch": r"\b(?:scratch_\w+|buffer_(?:store|load)_\w+.*\boffen\b)",
    "global_load": r"\bglobal_load_\w+",
    "global_store": r"\bglobal_store_\w+",
    "s_barrier": r"\bs_barrier\b",
    "accvgpr": r"\bv_accvgpr_(?:read|write)_b32\b",
}


def parse_isa(path: Path) -> dict:
    import yaml

    text = path.read_text()
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx90a' in text
    blob = re.search(r"^\t\.amdgpu_metadata\n(.*?)^\t\.end_amdgpu_metadata", text, re.S | re.M).group(1)
    meta = yaml.safe_load(blob)
    out = {}
    for k in meta["amdhsa.kernels"]:
        name = k[".name"]
        body = re.search(r"^%s:[^\n]*\n(.*?)^\.Lfunc_end\d+:" % re.escape(name), text, re.S | re.M).group(1)
        code = "\n".join(ln.split(";")[0] for ln in body.splitlines())
        hsa = re.search(r"\.amdhsa_kernel %s\n(.*?)\.end_amdhsa_kernel" % re.escape(name), text, re.S).group(1)
        fam = next(v for kk, v in KFAM.items() if kk in name)
        targs = [int(a) for a in re.findall(r"Li(\d+)E", name)]
        vg, ag = k[".vgpr_count"], k.get(".agpr_count", 0)
        accum_off = int(re.search(r"\.amdhsa_accum_offset (\d+)", hsa).group(1))
        unified = (accum_off + ag) if ag else vg  # gfx90a unified VGPR file (arch + acc)
        row = {
            "name": name, "family": fam, "n": targs[0], "targs": targs,
            "prec": PREC_ID.get(targs[1]) if fam in ("c1", "c2") else "fp32",
            "bm": targs[1] if fam == "a" else None,
            "vgpr_count": vg, "agpr_count": ag, "sgpr_count": k[".sgpr_count"],
            "unified_vgprs": unified,
            "waves_per_simd": min(8, 512 // (((max(unified, 1) + 7) // 8) * 8)),
            "lds_bytes": k[".group_segment_fixed_size"],
            "scratch_bytes": k[".private_segment_fixed_size"],
            "vgpr_spill_count": k.get(".vgpr_spill_count", 0),
            "sgpr_spill_count": k.get(".sgpr_spill_count", 0),
            "max_flat_wg": k.get(".max_flat_workgroup_size"),
            "insn": {key: len(re.findall(rx, code)) for key, rx in INSN.items()},
        }
        out[name] = row
    return out


def gate_row(r: dict) -> list[str]:
    errs = []
    if r["scratch_bytes"] or r["vgpr_spill_count"] or r["sgpr_spill_count"] or r["insn"]["scratch"]:
        errs.append("scratch/spill")
    i = r["insn"]
    if r["family"] in ("c1", "c2"):
        terms = 1 if r["prec"] == "f16" else 2
        want = (r["n"] // 16) * terms if r["family"] == "c1" else CPW * 2 * terms
        if i["mfma"] != want:
            errs.append(f"mfma count {i['mfma']} != {want}")
        if (i["mfma_bf16"] > 0) != (r["prec"] == "bf16x2") or i["mfma_f16"] + i["mfma_bf16"] != i["mfma"]:
            errs.append("mfma opcode/precision mismatch")
        if r["lds_bytes"] or i["ds_any"] or i["dpp"] or i["s_barrier"]:
            errs.append("MFMA path must have zero LDS / ds_* / DPP / barrier")
    elif r["family"] == "b":
        if r["lds_bytes"] or i["ds_rw"] or i["mfma"]:
            errs.append("reg_shfl must not use LDS storage or MFMA")
        if i["ds_bpermute"] + i["ds_swizzle"] + i["dpp"] == 0:
            errs.append("reg_shfl must contain cross-lane ops")
    elif r["family"] == "a":
        if r["lds_bytes"] != r["bm"] * r["n"] * 4 or i["ds_rw"] == 0 or i["s_barrier"] == 0:
            errs.append("base_lds must use BM*N*4 LDS phase buffer + barrier")
    return errs


def build_receipt() -> dict:
    rows = parse_isa(ISA)
    gates = {n: gate_row(r) for n, r in rows.items()}
    return {
        "schema": "hyperhadamard.isa_receipt.v1",
        "task": "KERNEL-HYPERHADAMARD-GFX90A-MFMA-1",
        "arch": "gfx90a",
        "gpu_executed": False,
        "src_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "isa_sha256": hashlib.sha256(ISA.read_bytes()).hexdigest(),
        "kernels": sorted(rows.values(), key=lambda r: (r["family"], r["n"], r["targs"])),
        "gate_failures": {n: e for n, e in gates.items() if e},
        "pass": not any(gates.values()),
    }


needs_isa = pytest.mark.skipif(not ISA.exists(), reason="compile bench_hyperhadamard.hip with -save-temps first")


@needs_isa
def test_isa_receipt_gates():
    rec = build_receipt()
    RECEIPT.write_text(json.dumps(rec, indent=1) + "\n")
    fams = {(r["family"], r["n"], r["prec"]) for r in rec["kernels"]}
    for n in (128, 256):
        assert ("b", n, "fp32") in fams and ("a", n, "fp32") in fams
        for p in ("f16", "f16x2", "bf16x2"):
            assert ("c1", n, p) in fams and ("c2", n, p) in fams
    assert rec["pass"], rec["gate_failures"]


@needs_isa
@pytest.mark.skipif(not CODE_OBJ.exists() or not Path("/opt/rocm/llvm/bin/llvm-objdump").exists(), reason="no objdump")
def test_isa_matches_code_object_disassembly():
    dis = subprocess.run(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--mcpu=gfx90a", str(CODE_OBJ)],
                         capture_output=True, text=True, check=True).stdout
    rd = subprocess.run(["/opt/rocm/llvm/bin/llvm-readelf", "-h", str(CODE_OBJ)], capture_output=True, text=True,
                        check=True).stdout
    assert "AMDGPU" in rd and "gfx90a" in rd.lower()
    rows = parse_isa(ISA)
    blocks = re.split(r"\n(?=[0-9a-f]+ <)", dis)
    for name, r in rows.items():
        blk = next(b for b in blocks if f"<{name}>:" in b)
        assert len(re.findall(INSN["mfma"], blk)) == r["insn"]["mfma"], name
        assert len(re.findall(r"\bds_\w+", blk)) == r["insn"]["ds_any"], name


# ---------------------------------------------------------------------------------------------- bench JSON receipt
REQ = {"variant": str, "family": str, "prec": str, "n": int, "m": int, "grid": list, "block": int,
       "time_us": float, "gbps": float, "max_abs_err": float, "rel_l2_err": float, "tol_rel_l2": float,
       "pass": bool, "num_regs": int, "lds_bytes": int, "local_bytes": int, "mfma_per_256pt": float,
       "shfl_per_256pt": float, "lds_roundtrip": int}


def validate_bench_json(d: dict, full_grid: bool = True) -> list[str]:
    errs = []
    if d.get("schema") != "hyperhadamard.bench.v1" or d.get("k_out") != 4096:
        errs.append("schema/k_out")
    rows = d.get("results", [])
    for r in rows:
        for k, t in REQ.items():
            if k not in r or not isinstance(r[k], (int, float) if t is float else t) or isinstance(r[k], bool) != (t is bool):
                errs.append(f"field {k} in {r.get('variant')}")
                break
        else:
            if r["pass"] != (r["rel_l2_err"] <= r["tol_rel_l2"]):
                errs.append(f"pass flag inconsistent {r['variant']} n={r['n']} m={r['m']}")
            if r["family"] in ("c1", "c2") and (r["lds_bytes"] or r["shfl_per_256pt"] or r["local_bytes"]):
                errs.append(f"MFMA row uses LDS/shfl/scratch {r['variant']}")
    if d.get("all_pass") != (bool(rows) and all(r.get("pass") is True for r in rows)):
        errs.append("all_pass inconsistent")
    if full_grid:
        got = {(r.get("variant"), r.get("n"), r.get("m")) for r in rows}
        want = set(itertools.product(VARIANTS, (128, 256), MS))
        if want - got:
            errs.append(f"missing {len(want - got)} (variant,n,m) cells")
    return errs


def _synthetic_bench():  # schema fixture only -- NOT measured data
    rows = []
    for v, n, m in itertools.product(VARIANTS, (128, 256), MS):
        fam = "a" if v == "base_lds" else "b" if v == "reg_shfl" else ("c1" if "tok" in v else "c2")
        prec = "fp32" if fam in "ab" else v.rsplit("_", 1)[1]
        rows.append({"variant": v, "family": fam, "prec": prec, "n": n, "m": m, "grid": [1, 1], "block": 256,
                     "time_us": 1.0, "gbps": 1.0, "max_abs_err": 0.0, "rel_l2_err": 0.0, "tol_rel_l2": TOL[prec],
                     "pass": True, "num_regs": 32, "lds_bytes": 8192 if fam == "a" else 0, "local_bytes": 0,
                     "mfma_per_256pt": 1.0 if fam in ("c1", "c2") else 0.0,
                     "shfl_per_256pt": 0.0 if fam in ("c1", "c2") else 12.0, "lds_roundtrip": int(fam == "a")})
    return {"schema": "hyperhadamard.bench.v1", "device": "SYNTHETIC", "k_out": 4096, "all_pass": True,
            "results": rows}


def test_bench_json_validator_synthetic():
    d = _synthetic_bench()
    assert validate_bench_json(d) == []
    bad = json.loads(json.dumps(d))
    bad["results"][5]["rel_l2_err"] = 1.0
    assert any("pass flag" in e for e in validate_bench_json(bad))
    bad = json.loads(json.dumps(d))
    bad["results"] = bad["results"][:-1]
    assert any("missing" in e for e in validate_bench_json(bad))
    bad = json.loads(json.dumps(d))
    bad["results"][-1]["lds_bytes"] = 4
    assert any("MFMA row" in e for e in validate_bench_json(bad))


@pytest.mark.skipif(not BENCH_JSON.exists(), reason="out.json absent (GPU run is out of scope for this task)")
def test_bench_json_receipt_if_present():
    d = json.loads(BENCH_JSON.read_text())
    assert validate_bench_json(d) == []
    assert all(r["pass"] for r in d["rows"] if "f16x2" not in r["variant"])


if __name__ == "__main__":
    if not shutil.which("hipcc") and not ISA.exists():
        raise SystemExit("no ISA")
    print(json.dumps(build_receipt(), indent=1))
