#!/usr/bin/env python3
"""ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1.

Offline math/throughput screen of a rot-lut style format (256-wide normalized
Walsh-Hadamard rotation + per-matrix signed int8 non-uniform codebook + per-K32
u8 scale + f32 row scale) against IQ4_XS-like and Q4_K-like block quantization
on real Qwen4-35B-A3B Q8_0 expert weights, plus a Zen 5 AVX-512 VNNI/VBMI
microbench (scripts/benchmark/rotlut_zen5_microbench.cpp) and an analytic
gfx90a wave64 VGPR/LDS/occupancy budget.  Zero llama.cpp changes.

Stop rule: KEEP only if ROTLUT (equal-bit 4-bit/16-level) beats IQ4_XS on BOTH
output error AND proxy KL AND Zen 5 decode speed; otherwise DROP.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CPP = REPO / "scripts/benchmark/rotlut_zen5_microbench.cpp"
GGUF_PY = "/mnt/raid0/llm/llama.cpp/gguf-py"  # read-only import
MODEL = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf"
RECEIPT = REPO / "data/p2-cpu-probes/ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1.json"
MAGIC = 0x524C5554
KVALUES_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)


# ---------------------------------------------------------------- FWHT
def hadamard(n: int = 256) -> np.ndarray:
    h = np.array([[1]], np.int64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def fwht(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Fast WHT over the last axis (length power of 2); normalized => orthonormal involution."""
    y = np.array(x, copy=True)
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + b, a - b
        y = y.reshape(*y.shape[:-3], n)
        h *= 2
    return y / np.sqrt(n) if normalize else y


def rot_blocks(m: np.ndarray) -> np.ndarray:
    """Apply normalized 256-FWHT to every 256-wide block of the last axis."""
    s = m.shape
    return fwht(m.reshape(*s[:-1], s[-1] // 256, 256).astype(np.float64)).reshape(s)


# ---------------------------------------------------------------- activations
def quant_act(x: np.ndarray):
    """Q8_K-like int8 per-256 activation quant (f32 math mirrors C++ act_prep)."""
    t, k = x.shape
    v = x.astype(np.float32).reshape(t, k // 256, 256)
    d = (np.abs(v).max(-1) / np.float32(127)).astype(np.float32)
    idv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    xq = np.rint(v * idv[..., None]).astype(np.int8).reshape(t, k)
    bsum = xq.reshape(t, k // 32, 32).astype(np.int32).sum(-1).astype(np.int32)
    return xq, d, bsum


def proxy_acts(k: int, t: int, seed: int) -> np.ndarray:
    """Gaussian + channel-scaled outlier proxy of Qwen post-RMSNorm activations."""
    rng = np.random.default_rng(seed)
    ch = rng.lognormal(0.0, 0.6, k)
    out = rng.choice(k, max(1, k // 200), replace=False)
    ch[out] *= rng.uniform(15, 40, out.size)
    return (rng.standard_normal((t, k)) * ch).astype(np.float32)


# ---------------------------------------------------------------- formats
def nearest_sorted(z: np.ndarray, levels: np.ndarray) -> np.ndarray:
    mids = (levels[1:] + levels[:-1]) / 2.0
    return np.searchsorted(mids, z).astype(np.int64)


def lloyd(z: np.ndarray, n: int, iters: int = 40) -> np.ndarray:
    c = np.quantile(z, (np.arange(n) + 0.5) / n)
    for _ in range(iters):
        q = nearest_sorted(z, c)
        s = np.bincount(q, z, n)
        cnt = np.bincount(q, None, n)
        c = np.where(cnt > 0, s / np.maximum(cnt, 1), c)
        c.sort()
    return c


def quant_rotlut(w: np.ndarray, bits: int, seed: int = 0) -> dict:
    r, k = w.shape
    n = 1 << bits
    wr = rot_blocks(w)
    b = wr.reshape(-1, 32)
    rms = np.sqrt((b**2).mean(1)) + 1e-30
    z = (b / rms[:, None]).ravel()
    samp = np.random.default_rng(seed).choice(z, min(z.size, 400_000), replace=False)
    c = lloyd(samp, n)
    lut = np.unique(np.clip(np.rint(c * 127 / np.abs(c).max()), -127, 127)).astype(np.int64)
    while lut.size < n:  # keep exact level count (pad far-tail distinct values)
        lut = np.unique(np.append(lut, lut.max() - lut.size))
    lf = lut.astype(np.float64)
    best_s, best_e = None, None
    for f in np.linspace(0.6, 1.2, 13):
        s = rms * f * np.abs(c).max() / 127.0
        q = nearest_sorted(b / s[:, None], lf)
        lv = lf[q]
        s2 = (b * lv).sum(1) / np.maximum((lv * lv).sum(1), 1e-30)
        s2 = np.where(s2 > 0, s2, s)
        e = ((b - s2[:, None] * lv) ** 2).sum(1)
        if best_e is None:
            best_s, best_e = s2, e
        else:
            m = e < best_e
            best_s, best_e = np.where(m, s2, best_s), np.where(m, e, best_e)
    sb = best_s.reshape(r, k // 32)
    drow = (sb.max(1) / 255.0).astype(np.float32)
    sc = np.clip(np.rint(sb / drow[:, None].astype(np.float64)), 1, 255).astype(np.int64)
    sfin = (drow[:, None].astype(np.float64) * sc).reshape(-1)
    q = nearest_sorted(b / sfin[:, None], lf).reshape(r, k)
    deq_rot = (lf[q].reshape(-1, 32) * sfin[:, None]).reshape(r, k)
    return dict(fmt=0, bits=bits, q=q, lut=lut, sc=sc, drow=drow, deq_rot=deq_rot,
                bpw_nominal=bits + 8 / 32 + 32 / k, rotated=True)


def quant_iq4xs(w: np.ndarray, ntry: int = 7) -> dict:
    r, k = w.shape
    kv = KVALUES_IQ4.astype(np.float64)
    b = w.reshape(-1, 32).astype(np.float64)
    sup = w.reshape(-1, 256).astype(np.float64)
    sigma2 = np.repeat(2 * (sup**2).sum(1) / 256, 8)
    wt = np.sqrt(sigma2[:, None] + b**2)
    amax_i = np.abs(b).argmax(1)
    mx = b[np.arange(b.shape[0]), amax_i]
    mx = np.where(mx == 0, 1e-30, mx)
    best_s = mx / kv[0]
    best_m = np.full(b.shape[0], -np.inf)
    for it in range(-ntry, ntry + 1):
        idd = (it + kv[0]) / mx
        q = nearest_sorted(b * idd[:, None], kv)
        lv = kv[q]
        sx = (wt * b * lv).sum(1)
        s2 = (wt * lv * lv).sum(1)
        m = (s2 > 0) & (sx * sx > best_m * s2)
        best_s = np.where(m, sx / np.where(s2 > 0, s2, 1), best_s)
        best_m = np.where(m, sx * sx / np.where(s2 > 0, s2, 1), best_m)
    sb = best_s.reshape(-1, 8)
    ia = np.abs(sb).argmax(1)
    max_scale = sb[np.arange(sb.shape[0]), ia]
    d16 = (-max_scale / 32).astype(np.float16)
    d = d16.astype(np.float64)
    dsafe = np.where(d == 0, 1, d)
    ls = np.clip(np.rint(sb / dsafe[:, None]), -32, 31).astype(np.int64)
    ls = np.where(d[:, None] == 0, 0, ls)
    dl = (d[:, None] * ls).reshape(-1)
    q = nearest_sorted(b / np.where(dl == 0, 1, dl)[:, None], kv)
    q = np.where(dl[:, None] == 0, 8, q).reshape(r, k)
    deq = (kv[q].reshape(-1, 32) * dl[:, None]).reshape(r, k)
    return dict(fmt=1, bits=4, q=q, lut=KVALUES_IQ4.astype(np.int64), sc=ls.reshape(r, k // 32),
                d=d16.astype(np.float32).reshape(r, k // 256), deq_rot=deq, bpw_nominal=4.25, rotated=False,
                ggml_bytes=pack_iq4xs(q.reshape(-1, 256), ls + 32, d16))


def quant_q4k(w: np.ndarray, nstep: int = 20) -> dict:
    r, k = w.shape
    b = w.reshape(-1, 32).astype(np.float64)
    wt = np.sqrt((b**2).mean(1))[:, None] + np.abs(b)
    mn = np.minimum(b.min(1), 0)
    mxx = b.max(1)
    rng_ = np.where(mxx - mn > 0, mxx - mn, 1)
    sw, sx = wt.sum(1), (wt * b).sum(1)
    best_sc = (mxx - mn) / 15
    best_mn = -mn
    best_e = ((np.clip(np.rint((b - mn[:, None]) / np.where(best_sc > 0, best_sc, 1)[:, None]), 0, 15)
               * best_sc[:, None] + mn[:, None] - b) ** 2 * wt).sum(1)
    for st in range(nstep + 1):
        isc = (-1 + 0.1 * st + 15) / rng_
        lv = np.clip(np.rint(isc[:, None] * (b - mn[:, None])), 0, 15)
        sl, sl2, sxl = (wt * lv).sum(1), (wt * lv * lv).sum(1), (wt * b * lv).sum(1)
        dd = sw * sl2 - sl * sl
        ok = dd > 0
        dds = np.where(ok, dd, 1)
        s = (sw * sxl - sx * sl) / dds
        m = (sl2 * sx - sl * sxl) / dds
        pos = m > 0
        s = np.where(pos, sxl / np.where(sl2 > 0, sl2, 1), s)
        m = np.where(pos, 0, m)
        e = ((s[:, None] * lv + m[:, None] - b) ** 2 * wt).sum(1)
        upd = ok & (e < best_e)
        best_sc, best_mn, best_e = np.where(upd, s, best_sc), np.where(upd, -m, best_mn), np.where(upd, e, best_e)
    sb, mb = best_sc.reshape(-1, 8), best_mn.reshape(-1, 8)
    ms, mm = sb.max(1), mb.max(1)
    ls = np.clip(np.rint(sb * (63 / np.where(ms > 0, ms, 1))[:, None]), 0, 63).astype(np.int64)
    lm = np.clip(np.rint(mb * (63 / np.where(mm > 0, mm, 1))[:, None]), 0, 63).astype(np.int64)
    d16, dm16 = (ms / 63).astype(np.float16), (mm / 63).astype(np.float16)
    dsc = (d16.astype(np.float64)[:, None] * ls).reshape(-1)
    dmn = (dm16.astype(np.float64)[:, None] * lm).reshape(-1)
    q = np.clip(np.rint((b + dmn[:, None]) / np.where(dsc > 0, dsc, 1)[:, None]), 0, 15).astype(np.int64)
    q = np.where(dsc[:, None] > 0, q, 0)
    deq = (q * dsc[:, None] - dmn[:, None]).reshape(r, k)
    return dict(fmt=2, bits=4, q=q.reshape(r, k), lut=np.zeros(1, np.int64), sc=ls.reshape(r, k // 32),
                mn=lm.reshape(r, k // 32), d=d16.astype(np.float32).reshape(r, k // 256),
                dmin=dm16.astype(np.float32).reshape(r, k // 256), deq_rot=deq, bpw_nominal=4.5, rotated=False,
                ggml_bytes=pack_q4k(q.reshape(-1, 256), ls, lm, d16, dm16))


def pack_iq4xs(q, ls, d16):
    n = q.shape[0]
    out = np.zeros((n, 136), np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(n, 2)
    sh = np.zeros(n, np.uint16)
    for ib in range(8):
        sh |= ((ls[:, ib] >> 4) & 3).astype(np.uint16) << (2 * ib)
        out[:, 4 + ib // 2] |= ((ls[:, ib] & 15) << (4 * (ib % 2))).astype(np.uint8)
    out[:, 2:4] = sh.view(np.uint8).reshape(n, 2)
    qq = q.reshape(n, 8, 32)
    out[:, 8:] = (qq[:, :, :16] | (qq[:, :, 16:] << 4)).reshape(n, 128).astype(np.uint8)
    return out


def pack_q4k(q, ls, lm, d16, dm16):
    n = q.shape[0]
    out = np.zeros((n, 144), np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(n, 2)
    out[:, 2:4] = dm16.view(np.uint8).reshape(n, 2)
    s = np.zeros((n, 12), np.int64)
    for j in range(8):
        if j < 4:
            s[:, j] = ls[:, j]
            s[:, j + 4] = lm[:, j]
        else:
            s[:, j + 4] = (ls[:, j] & 15) | ((lm[:, j] & 15) << 4)
            s[:, j - 4] |= (ls[:, j] >> 4) << 6
            s[:, j] |= (lm[:, j] >> 4) << 6
    out[:, 4:16] = s.astype(np.uint8)
    qq = q.reshape(n, 4, 64)
    out[:, 16:] = (qq[:, :, :32] | (qq[:, :, 32:] << 4)).reshape(n, 128).astype(np.uint8)
    return out


# ---------------------------------------------------------------- integer emulation (mirrors C++)
def int_k32(fq: dict, xq: np.ndarray, bsum: np.ndarray):
    """Exact per-256 integer I (and Q4_K min term Im), int64 -> int32 like the C++ scalar ref."""
    r, k = fq["q"].shape
    w = fq["q"] if fq["fmt"] == 2 else fq["lut"][fq["q"]]
    s = np.einsum("rbj,tbj->trb", w.reshape(r, k // 32, 32).astype(np.int64),
                  xq.reshape(-1, k // 32, 32).astype(np.int64))
    ii = (s * fq["sc"][None]).reshape(-1, r, k // 256, 8).sum(-1)
    im = np.zeros_like(ii)
    if fq["fmt"] == 2:
        im = (fq["mn"][None] * bsum[:, None, :]).reshape(-1, r, k // 256, 8).sum(-1)
    return ii.astype(np.int32), im.astype(np.int32)


def fold_f32(fq: dict, ii: np.ndarray, im: np.ndarray, da: np.ndarray) -> np.ndarray:
    t, r, nb = ii.shape
    y = np.zeros((t, r), np.float32)
    for b in range(nb):
        dab = da[:, b][:, None]
        if fq["fmt"] == 0:
            y = (y + ii[:, :, b].astype(np.float32) * dab).astype(np.float32)
        else:
            y = (y + ii[:, :, b].astype(np.float32) * (fq["d"][None, :, b] * dab)).astype(np.float32)
            if fq["fmt"] == 2:
                y = (y - im[:, :, b].astype(np.float32) * (fq["dmin"][None, :, b] * dab)).astype(np.float32)
    if fq["fmt"] == 0:
        y = (y * fq["drow"][None]).astype(np.float32)
    return y


# ---------------------------------------------------------------- C++ io
def write_bin(path: Path, fq: dict, xq, da, bsum, xf) -> None:
    r, k = fq["q"].shape
    t = xq.shape[0]
    q = fq["q"].astype(np.uint8).reshape(r, k // 64, 64)
    lut = np.zeros(64, np.int8)
    lut[: fq["lut"].size] = fq["lut"].astype(np.int8)
    parts = [np.array([MAGIC, fq["fmt"], fq["bits"], r, k, t], np.int32).tobytes(), lut.tobytes()]
    if fq["bits"] == 3:
        lo = (q & 3).reshape(r, k // 64, 4, 16)
        parts.append((lo[:, :, 0] | lo[:, :, 1] << 2 | lo[:, :, 2] << 4 | lo[:, :, 3] << 6).astype(np.uint8).tobytes())
    else:
        n4 = q & 15
        parts.append((n4[:, :, :32] | (n4[:, :, 32:] << 4)).astype(np.uint8).tobytes())
    if fq["bits"] in (3, 5):
        hb = ((q >> (2 if fq["bits"] == 3 else 4)) & 1).astype(np.uint8)
        parts.append(np.packbits(hb, axis=-1, bitorder="little").tobytes())
    parts.append(fq["sc"].astype(np.int8 if fq["fmt"] == 1 else np.uint8).tobytes())
    if fq["fmt"] == 2:
        parts.append(fq["mn"].astype(np.uint8).tobytes())
    parts.append((fq["drow"] if fq["fmt"] == 0 else fq["d"]).astype(np.float32).tobytes())
    if fq["fmt"] == 2:
        parts.append(fq["dmin"].astype(np.float32).tobytes())
    parts += [xq.astype(np.int8).tobytes(), da.astype(np.float32).tobytes(), bsum.astype(np.int32).tobytes(),
              xf.astype(np.float32).tobytes()]
    path.write_bytes(b"".join(parts))


def build_cpp(out: Path) -> Path:
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", str(CPP), "-o", str(out)],
                   check=True)
    return out


def run_cpp(exe: Path, binp: Path, yout: Path, t: int, r: int, rep: int, iters: int):
    res = subprocess.run([str(exe), str(binp), str(yout), str(rep), str(iters)], check=True, capture_output=True,
                         text=True)
    j = json.loads(res.stdout.strip().splitlines()[-1])
    y = np.fromfile(yout, np.float32).reshape(2, t, r)
    return j, y[0], y[1]


# ---------------------------------------------------------------- weights
def load_qwen_slices(experts=(0,), layer: int = 0) -> dict:
    sys.path.insert(0, GGUF_PY)
    import gguf  # noqa: PLC0415

    rd = gguf.GGUFReader(MODEL)
    want = {f"blk.{layer}.ffn_{p}_exps.weight": p for p in ("gate", "up", "down")}
    out = {}
    for t in rd.tensors:
        if t.name in want:
            for e in experts:
                out[f"blk{layer}.{want[t.name]}.e{e}"] = gguf.quants.dequantize(
                    np.ascontiguousarray(t.data[e]), t.tensor_type).astype(np.float32)
    return out


# ---------------------------------------------------------------- gfx90a budget (analytic)
def gfx90a_budget() -> dict:
    def occ(vgpr, lds_per_wg, waves_per_wg, simd_vgprs=512, gran=8, max_w=8, lds_cu=65536, simds=4):
        v = -(-vgpr // gran) * gran
        w_vgpr = min(max_w, simd_vgprs // v)
        wg_lds = lds_cu // lds_per_wg if lds_per_wg else 10**9
        w_lds = wg_lds * waves_per_wg / simds
        return dict(vgpr_alloc=v, waves_per_simd_vgpr=w_vgpr, waves_per_simd_lds=round(w_lds, 2),
                    waves_per_simd=min(w_vgpr, int(w_lds)), max_waves=max_w)

    out = {}
    for name, wave in (("gfx90a_wave64", 64), ("gfx1151_wave32", 32)):
        epl = 256 // wave  # FWHT elems per lane
        in_reg = int(np.log2(epl))
        cross = 8 - in_reg
        # VGPRs: act fp32 epl + rotated int8 packed epl/4 + LUT 16xi8 (4) + 2 nib regs + 8 K32 scales
        # + 4 accum + ~12 addr/temps; row tile of 4 rows in flight
        vg = epl + max(1, epl // 4) + 4 + 4 * (2 + 2 + 4) + 12
        lds = 2048 * 1 + 2048 // 32 * 4 + 64  # K=2048 int8 rotated act + bsum + LUT, shared per WG
        out[name] = dict(lanes=wave, fwht_elems_per_lane=epl, fwht_inreg_stages=in_reg, fwht_crosslane_stages=cross,
                         crosslane_note=("DPP row ops cover <=16 lanes; stages over 16/32 lanes need ds_swizzle/"
                                         "ds_bpermute/permlane (LDS crossbar) on gfx90a" if wave == 64 else
                                         "wave32: 5 cross-lane stages, DPP16 + permlanex16"),
                         lut_unpack=("no byte-permute across >8B on gfx90a: 16-entry LUT = 2x v_perm_b32 + v_cndmask"
                                     " per 4 idx, or LDS table (ds_read_u8)" if wave == 64 else "v_perm_b32 x2"),
                         int_dot="v_dot4_i32_i8 (gfx90a has sdot4) per 4 decoded int8",
                         est_vgprs=vg, lds_bytes_per_wg=lds,
                         occupancy=occ(vg, lds, 4, simd_vgprs=512 if wave == 64 else 1536 // 2,
                                       max_w=8 if wave == 64 else 16))
    out["note"] = ("Analytic only, not device-measured. FWHT on activations is per-token (amortized over all rows of "
                   "the matvec); weight-side cost is LUT unpack identical in shape to IQ4_XS kvalues decode.")
    out["arch_constants"] = dict(gfx90a=dict(arch_vgprs_per_lane_max=256, unified_vgpr_agpr_per_simd_lane=512,
                                             lds_per_cu_kib=64, simds_per_cu=4, wave=64, max_waves_per_simd=8))
    return out


# ---------------------------------------------------------------- main
def kl_proxy(yr: np.ndarray, yq: np.ndarray, temp: float = 4.0) -> float:
    s = yr.std(1, keepdims=True) + 1e-30
    a, b = yr / s * temp, yq / s * temp
    la = a - a.max(1, keepdims=True)
    la = la - np.log(np.exp(la).sum(1, keepdims=True))
    lb = b - b.max(1, keepdims=True)
    lb = lb - np.log(np.exp(lb).sum(1, keepdims=True))
    return float((np.exp(la) * (la - lb)).sum(1).mean())


def screen(mats: dict, tokens: int, rep: int, iters: int, workdir: Path, seed: int = 1234) -> dict:
    sys.path.insert(0, GGUF_PY)
    import gguf  # noqa: PLC0415

    exe = build_cpp(workdir / "rotlut_mb")
    res = {}
    for mi, (name, w) in enumerate(mats.items()):
        r, k = w.shape
        x = proxy_acts(k, tokens, seed + mi)
        yref = x.astype(np.float64) @ w.astype(np.float64).T
        xq0, da0, bs0 = quant_act(x)
        xr = rot_blocks(x).astype(np.float32)
        xq1, da1, bs1 = quant_act(xr)
        fmts = {"rotlut3": quant_rotlut(w, 3), "rotlut4": quant_rotlut(w, 4), "rotlut5": quant_rotlut(w, 5),
                "iq4xs": quant_iq4xs(w), "q4k": quant_q4k(w)}
        per = {}
        for fn, fq in fmts.items():
            rot = fq["rotated"]
            xq, da, bs, xf = (xq1, da1, bs1, x) if rot else (xq0, da0, bs0, x)
            ii, im = int_k32(fq, xq, bs)
            ynp = fold_f32(fq, ii, im, da)
            wref = rot_blocks(w) if rot else w.astype(np.float64)
            binp = workdir / f"{name}.{fn}.bin"
            write_bin(binp, fq, xq, da, bs, xf)
            j, ys, yv = run_cpp(exe, binp, workdir / f"{name}.{fn}.y", tokens, r, rep, iters)
            binp.unlink()
            ggml_chk = None
            if "ggml_bytes" in fq:
                tt = gguf.GGMLQuantizationType.IQ4_XS if fq["fmt"] == 1 else gguf.GGMLQuantizationType.Q4_K
                g = gguf.quants.dequantize(fq["ggml_bytes"].reshape(r, -1), tt).astype(np.float64)
                ggml_chk = float(np.abs(g - fq["deq_rot"]).max())
            per[fn] = dict(
                bpw_nominal=round(fq["bpw_nominal"], 4), bpw_stored=round(j["bpw_stored"], 4),
                weight_nmse=float(((fq["deq_rot"] - wref) ** 2).sum() / (wref**2).sum()),
                out_nmse=float(((ynp - yref) ** 2).sum() / (yref**2).sum()),
                out_nmse_fp_act=float((((x.astype(np.float64) @ (fq["deq_rot"] if not rot else
                                        rot_blocks(fq["deq_rot"])).T) - yref) ** 2).sum() / (yref**2).sum()),
                kl_proxy=kl_proxy(yref, ynp.astype(np.float64)),
                k32_int_max_abs=j["k32_int_max_abs"], cpp_scalar_vs_avx_y_max_abs=j["y_max_abs"],
                cpp_vs_numpy_y_max_abs=float(max(np.abs(ys - ynp).max(), np.abs(yv - ynp).max())),
                ggml_gguf_dequant_crosscheck_max_abs=ggml_chk,
                zen5=dict(ns_per_row=j["ns_per_row"], GBps=j["GBps"], GFLOPs=j["GFLOPs"],
                          act_prep_ns=j["act_prep_ns"], bench_rows=j["bench_rows"]),
                lut=fq["lut"].tolist() if fq["fmt"] == 0 else None)
        res[name] = dict(shape=[r, k], formats=per)
    return res


def verdict(res: dict) -> dict:
    wins = {}
    for name, m in res.items():
        a, b = m["formats"]["rotlut4"], m["formats"]["iq4xs"]
        wins[name] = dict(err=a["out_nmse"] < b["out_nmse"], kl=a["kl_proxy"] < b["kl_proxy"],
                          speed=a["zen5"]["ns_per_row"] < b["zen5"]["ns_per_row"],
                          speed_ratio_rotlut4_over_iq4xs=round(a["zen5"]["ns_per_row"] / b["zen5"]["ns_per_row"], 4),
                          nmse_ratio_rotlut4_over_iq4xs=round(a["out_nmse"] / b["out_nmse"], 4))
    keep = all(v["err"] and v["kl"] and v["speed"] for v in wins.values())
    parity = all(f["k32_int_max_abs"] == 0 and f["cpp_scalar_vs_avx_y_max_abs"] == 0.0
                 and f["cpp_vs_numpy_y_max_abs"] == 0.0 for m in res.values() for f in m["formats"].values())
    return dict(rule="KEEP iff rotlut4 beats iq4xs on out_nmse AND kl_proxy AND Zen5 ns/row on every slice",
                per_slice=wins, decision="KEEP" if keep and parity else "DROP", k32_parity_all_exact=parity,
                llama_cpp_changes=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--rep", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--experts", default="0")
    ap.add_argument("--workdir", default="/mnt/raid0/llm/tmp/eir_wt_dec12_rotlut/.rotlut_work")
    ap.add_argument("--out", default=str(RECEIPT))
    a = ap.parse_args()
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    mats = load_qwen_slices(tuple(int(e) for e in a.experts.split(",")))
    res = screen(mats, a.tokens, a.rep, a.iters, wd)
    rec = dict(task="ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1", schema_version=1,
               source=dict(model=MODEL, tensors="blk.0.ffn_{gate,up,down}_exps expert slices, Q8_0->F32",
                           activations="Gaussian+lognormal channel scale+0.5% x15-40 outlier proxy (no 32K capture)",
                           act_quant="int8 per-256 (Q8_K-like); ROTLUT acts FWHT-rotated first",
                           baselines="IQ4_XS/Q4_K numpy re-implementations of ggml ref quantizers (no imatrix), "
                                     "cross-checked vs gguf-py dequantize of packed ggml blocks",
                           kl_proxy="KL(softmax(4*y_ref/std) || softmax(4*y_q/std)) over output rows, token mean"),
               host=dict(cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
                         threads=1, affinity=sorted(os.sched_getaffinity(0)),
                         build="g++ -std=c++17 -O3 -march=native -ffp-contract=off"),
               results=res, gfx90a_budget=gfx90a_budget(), verdict=verdict(res))
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
