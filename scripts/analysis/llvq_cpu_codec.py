#!/usr/bin/env python3
"""Clean-room 24-dim Leech-lattice VQ (LLVQ) CPU reference codec.

Lattice coords are the standard integer scaling (true lattice = x/sqrt(8)),
so the minimal norm is 32.  x in Lambda_24 iff: all x_i share parity m,
sum(x) = 4m (mod 8), and the set {x_i = 2 (mod 4)} (m=0) or
{x_i = 3 (mod 4)} (m=1) is an extended-Golay codeword.

The 48-bit index selects a *bounded sub-codebook* of Lambda_24:
  bit 0      m
  bits 1-12  Golay message (codeword = msg @ G)
  bits 13-46 base-3 number: 21 ternary coordinate symbols (coords 0..20)
  bit 47     reserved (0)
Coords 21,22 take their base symbol; coord 23 is the parity fixer.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DIM = 24
IDX_BITS = 48
NFREE = 21
# symbol -> value, indexed [m][codeword_bit][symbol]
SYM = np.array([[[0, 4, -4], [2, -2, 6]], [[1, -3, 5], [-1, 3, -5]]], dtype=np.int64)
POW3 = 3 ** np.arange(NFREE, dtype=np.int64)


def _golay_generator():
    g = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]  # x^11+x^10+x^6+x^5+x^4+x^2+1, low->high
    rows = np.zeros((12, 24), dtype=np.uint8)
    for r in range(12):
        for k, c in enumerate(g):
            rows[r, r + k] = c
        rows[r, 23] = rows[r, :23].sum() & 1
    return rows


GEN = _golay_generator()
_msgs = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).astype(np.uint8)
CODEWORDS = (_msgs @ GEN) % 2  # [4096,24], row index == message


def _parity_check():
    """Independent H (null space of GEN over GF(2))."""
    a = GEN.copy()
    piv, r = [], 0
    for c in range(24):
        p = next((i for i in range(r, 12) if a[i, c]), None)
        if p is None:
            continue
        a[[r, p]] = a[[p, r]]
        for i in range(12):
            if i != r and a[i, c]:
                a[i] ^= a[r]
        piv.append(c)
        r += 1
    free = [c for c in range(24) if c not in piv]
    h = np.zeros((len(free), 24), dtype=np.uint8)
    for k, f in enumerate(free):
        h[k, f] = 1
        for i, pc in enumerate(piv):
            h[k, pc] = a[i, f]
    return h


H = _parity_check()


def is_golay(bits):
    return not ((H @ (np.asarray(bits) % 2)) % 2).any()


def is_leech(x):
    """Exact Leech membership (+ norm invariant) for integer 24-vector."""
    x = np.asarray(x, dtype=np.int64)
    m = int(x[0] & 1)
    if ((x & 1) != m).any() or int(x.sum()) % 8 != (4 * m) % 8:
        return False
    cls = (x % 4 == (3 if m else 2)).astype(np.uint8)
    if not is_golay(cls):
        return False
    n = int((x * x).sum())
    return n == 0 or n >= 32


def _vals(m, cw):
    return SYM[m][cw]  # [...,24,3]


def _build(m, msg, syms):
    """syms: [21] ternary. returns int lattice vector."""
    cw = CODEWORDS[msg]
    v = np.empty(DIM, dtype=np.int64)
    for i in range(NFREE):
        v[i] = SYM[m, cw[i], syms[i]]
    v[21], v[22] = SYM[m, cw[21], 0], SYM[m, cw[22], 0]
    base = SYM[m, cw[23], 0]
    for cand in (base, base + 4):
        v[23] = cand
        if (int(v.sum()) - 4 * m) % 8 == 0:
            return v
    raise AssertionError("parity unfixable")


def index_to_lattice(idx):
    idx = int(idx)
    m, msg = idx & 1, (idx >> 1) & 0xFFF
    t = (idx >> 13) & ((1 << 34) - 1)
    syms = []
    for _ in range(NFREE):
        syms.append(t % 3)
        t //= 3
    return _build(m, msg, syms)


def lattice_to_index(v):
    v = np.asarray(v, dtype=np.int64)
    m = int(v[0] & 1)
    cls = (v % 4 == (3 if m else 2)).astype(np.uint8)
    msg = int(np.argmax((CODEWORDS == cls).all(1)))
    t = 0
    for i in range(NFREE - 1, -1, -1):
        s = int(np.where(SYM[m, cls[i]] == v[i])[0][0])
        t = t * 3 + s
    return m | (msg << 1) | (t << 13)


def encode_blocks(y, topk=8):
    """Nearest sub-codebook point for y [N,24] (lattice coords). -> idx list, lattice [N,24]."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    idxs = np.zeros(n, dtype=object)
    lat = np.zeros((n, DIM), dtype=np.int64)
    best = np.full(n, np.inf)
    for m in (0, 1):
        c = (y[:, None, :, None] - SYM[m][None, :, None, :]) ** 2  # [N,2,24,3]
        # c indexed by codeword bit via axis1
        cost = np.stack([c[:, 0], c[:, 1]], 1).min(-1)  # [N,2,24]
        tot = cost[:, 0, :].sum(-1)[:, None] + (CODEWORDS @ (cost[:, 1, :] - cost[:, 0, :]).T).T  # [N,4096]
        cand = np.argsort(tot, 1)[:, :topk]
        for b in range(n):
            for msg in cand[b]:
                cw = CODEWORDS[msg]
                syms = [int(np.argmin((y[b, i] - SYM[m, cw[i]]) ** 2)) for i in range(NFREE)]
                v = _build(m, int(msg), syms)
                e = float(((y[b] - v) ** 2).sum())
                if e < best[b]:
                    best[b], lat[b] = e, v
                    idxs[b] = lattice_to_index(v)
    return [int(i) for i in idxs], lat


def pack48(idxs):
    a = np.asarray(idxs, dtype=np.uint64)
    out = np.zeros((len(a), 6), dtype=np.uint8)
    for k in range(6):
        out[:, k] = ((a >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out.reshape(-1)


def unpack48(buf):
    b = np.asarray(buf, dtype=np.uint8).reshape(-1, 6).astype(np.uint64)
    a = np.zeros(len(b), dtype=np.uint64)
    for k in range(6):
        a |= b[:, k] << np.uint64(8 * k)
    return [int(i) for i in a]


def effective_bpw(group_blocks):
    """48 index bits / 24 dims + one fp16 scale per `group_blocks` blocks."""
    return IDX_BITS / DIM + 16 / (DIM * group_blocks)


REFERENCE_BPW = {"IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "EXL3_2bpw": 2.0}


def _f16(s):
    return np.float16(s).astype(np.float32)


def quantize_row(w, group_blocks, rms_grid=np.linspace(1.0, 3.5, 11)):
    """w: float row of length multiple of 24*group_blocks. -> (packed bytes, fp16 scales)."""
    g = DIM * group_blocks
    wg = w.reshape(-1, g)
    all_idx, scales = [], []
    for grp in wg:
        rms = float(np.sqrt((grp ** 2).mean())) + 1e-12
        best = None
        for r in rms_grid:
            s = _f16(rms / r)
            idx, lat = encode_blocks(grp.reshape(-1, DIM) / s)
            err = float(((grp - s * lat.reshape(-1)) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, s, idx)
        all_idx += best[2]
        scales.append(np.float16(best[1]))
    return pack48(all_idx), np.array(scales, dtype=np.float16)


def decode_row(packed, scales, group_blocks):
    idx = unpack48(packed)
    lat = np.stack([index_to_lattice(i) for i in idx]).astype(np.float32)
    lat = lat.reshape(len(scales), -1)
    return (lat * scales.astype(np.float32)[:, None]).reshape(-1)


def fused_dot(x, packed, scales, group_blocks):
    """dot(x, row) straight from packed indices: integer decode, scale applied per group."""
    idx = unpack48(packed)
    g = group_blocks
    x = np.asarray(x, dtype=np.float32).reshape(len(idx), DIM)
    acc = np.float32(0)
    for gi in range(len(scales)):
        part = np.float32(0)
        for b in range(gi * g, (gi + 1) * g):
            part += np.float32(x[b] @ index_to_lattice(idx[b]).astype(np.float32))
        acc += part * np.float32(scales[gi])
    return float(acc)


def lloyd_max_2bit(w, group):
    """IQ2-proxy: 4-level Gaussian Lloyd-Max, fp16 scale per `group` (2 + 16/group BPW)."""
    lv = np.array([-1.5104, -0.4528, 0.4528, 1.5104])
    wg = w.reshape(-1, group)
    s = np.float16(np.sqrt((wg ** 2).mean(1)) + 1e-12).astype(np.float32)[:, None]
    q = lv[np.abs(wg[..., None] / s[..., None] - lv).argmin(-1)] * s
    return q.reshape(-1)


def uniform_2bit(w, group):
    wg = w.reshape(-1, group)
    s = np.float16(np.abs(wg).max(1) / 2 + 1e-12).astype(np.float32)[:, None]
    q = (np.clip(np.floor(wg / s), -2, 1) + 0.5) * s
    return q.reshape(-1)


def load_real_slice(path, tensor, rows, cols):
    import gguf
    from gguf import quants
    r = gguf.GGUFReader(path)
    t = next(t for t in r.tensors if t.name == tensor)
    arr = quants.dequantize(t.data, t.tensor_type)
    return np.asarray(arr[0][:rows, :cols], dtype=np.float32)


def snr_db(w, q):
    return float(10 * np.log10((w ** 2).sum() / ((w - q) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tensor", default="blk.0.ffn_gate_exps.weight")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--group-blocks", type=int, default=17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols = 24 * a.group_blocks * 5
    w = load_real_slice(a.gguf, a.tensor, a.rows, cols)
    g = 24 * a.group_blocks
    mism, qs, dec_err = 0, [], 0.0
    rng = np.random.default_rng(7)
    for row in w:
        p, s = quantize_row(row, a.group_blocks)
        d = decode_row(p, s, a.group_blocks)
        re = decode_row(pack48(unpack48(p)), s, a.group_blocks)
        mism += int((d != re).sum())
        qs.append(d)
        x = rng.standard_normal(cols).astype(np.float32)
        dec_err = max(dec_err, abs(fused_dot(x, p, s, a.group_blocks) - float(x @ d)))
    q = np.stack(qs)
    bpw = effective_bpw(a.group_blocks)
    res = {
        "tensor": a.tensor, "rows": a.rows, "cols": cols,
        "llvq_effective_bpw": round(bpw, 6), "reference_bpw": REFERENCE_BPW,
        "real_roundtrip_mismatches": mism, "real_fused_vs_decoded_max_abs_err": round(dec_err, 6),
        "llvq": {"mse": float(((w - q) ** 2).mean()), "snr_db": round(snr_db(w, q), 6), "bpw": round(bpw, 6)},
    }
    pad = np.pad(w, ((0, 0), (0, (-cols) % 256)))  # zero-pad rows to g256 (pad excluded from MSE)
    iq = lloyd_max_2bit(pad.reshape(-1), 256).reshape(pad.shape)[:, :cols]
    u = uniform_2bit(w.reshape(-1), g).reshape(w.shape)
    res["iq2_proxy_lloydmax_g256"] = {"mse": float(((w - iq) ** 2).mean()), "snr_db": round(snr_db(w, iq), 6), "bpw": 2.0625}
    res["uniform2_matched_group"] = {"mse": float(((w - u) ** 2).mean()), "snr_db": round(snr_db(w, u), 6), "bpw": round(2 + 16 / g, 6)}
    for k in ("llvq", "iq2_proxy_lloydmax_g256", "uniform2_matched_group"):
        res[k]["mse"] = round(res[k]["mse"], 6) if res[k]["mse"] > 1e-5 else float(f"{res[k]['mse']:.6g}")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
