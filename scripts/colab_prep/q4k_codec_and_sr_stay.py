"""Pure-NumPy Q4_K/Q8_0 codec, SR / SR-Stay frozen-scale GGUF LoRA merge, no 16-bit master.

Clean-room from the public GGML block layout; no third-party code reused.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

QK_K = 256
Q4K_BYTES = 144
Q8_BYTES = 34
GGML_Q4_K, GGML_Q8_0 = 12, 8
_F16MAX = 65504.0


def get_scale_min_k4(j, q):
    """Byte-level reference of GGML get_scale_min_k4 (q: 12 uint8)."""
    q = [int(x) for x in q]
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def pack_scales_mins(sc, mn):
    """6-bit scales/mins (8 each) -> 12 bytes, GGML layout; values clamped to [0,63]."""
    sc = np.clip(np.asarray(sc, np.int64), 0, 63)
    mn = np.clip(np.asarray(mn, np.int64), 0, 63)
    out = np.zeros(12, np.uint8)
    for j in range(4):
        out[j] = sc[j]
        out[j + 4] = mn[j]
    for j in range(4, 8):
        out[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4)
        out[j - 4] |= (sc[j] >> 4) << 6
        out[j] |= (mn[j] >> 4) << 6
    return out


def unpack_scales_mins(q):
    pairs = [get_scale_min_k4(j, q) for j in range(8)]
    return (np.array([p[0] for p in pairs], np.int64), np.array([p[1] for p in pairs], np.int64))


def _f16(x):
    return np.float16(np.clip(np.nan_to_num(x, nan=0.0, posinf=_F16MAX, neginf=-_F16MAX), -_F16MAX, _F16MAX))


def _split(raw):
    raw = np.asarray(raw, np.uint8).reshape(-1, Q4K_BYTES)
    d = raw[:, 0:2].copy().view(np.float16).reshape(-1).astype(np.float32)
    dmin = raw[:, 2:4].copy().view(np.float16).reshape(-1).astype(np.float32)
    return raw, d, dmin


def decode_q4k(raw):
    raw, d, dmin = _split(raw)
    out = np.zeros((len(raw), QK_K), np.float32)
    for b in range(len(raw)):
        sc, mn = unpack_scales_mins(raw[b, 4:16])
        qs = raw[b, 16:].reshape(4, 32)
        q = np.empty((8, 32), np.float32)
        q[0::2], q[1::2] = qs & 0xF, qs >> 4
        out[b] = (d[b] * sc[:, None] * q - dmin[b] * mn[:, None]).reshape(-1)
    return out.reshape(-1)


def _pack_qs(q):
    q = np.clip(q, 0, 15).astype(np.uint8).reshape(8, 32)
    return (q[0::2] | (q[1::2] << 4)).reshape(-1)


def encode_q4k(x):
    x = np.nan_to_num(np.asarray(x, np.float32).reshape(-1, 8, 32), nan=0.0, posinf=_F16MAX, neginf=-_F16MAX)
    out = np.zeros((len(x), Q4K_BYTES), np.uint8)
    for b, blk in enumerate(x):
        lo = np.minimum(blk.min(1), 0.0)
        scale = (blk.max(1) - lo) / 15.0
        mins = -lo
        d, dmin = float(scale.max()) / 63.0, float(mins.max()) / 63.0
        d16, dm16 = _f16(d), _f16(dmin)
        d, dmin = float(d16), float(dm16)
        sc = np.clip(np.rint(scale / d), 0, 63).astype(np.int64) if d > 0 else np.zeros(8, np.int64)
        mn = np.clip(np.rint(mins / dmin), 0, 63).astype(np.int64) if dmin > 0 else np.zeros(8, np.int64)
        s, m = d * sc[:, None], dmin * mn[:, None]
        q = np.where(s > 0, np.rint((blk + m) / np.where(s > 0, s, 1.0)), 0)
        out[b, 0:2] = np.frombuffer(d16.tobytes(), np.uint8)
        out[b, 2:4] = np.frombuffer(dm16.tobytes(), np.uint8)
        out[b, 4:16] = pack_scales_mins(sc, mn)
        out[b, 16:] = _pack_qs(q)
    return out


def decode_q8_0(raw):
    raw = np.asarray(raw, np.uint8).reshape(-1, Q8_BYTES)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    return (d * raw[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)


def sr_round(q, rng, mode, q0):
    """Unbiased SR to integers; 'sr_stay' keeps q0 when q is inside q0's rounding bucket."""
    r = np.floor(q + rng.random(q.shape))
    if mode == "sr_stay":
        r = np.where(np.abs(q - q0) < 0.5, q0, r)
    return r


def requant_frozen(raw, qtype, target, rng, mode):
    """Re-quantize to `target` values keeping every block scale/min bytes untouched."""
    if qtype == GGML_Q4_K:
        raw, d, dmin = _split(raw)
        new = raw.copy()
        t = np.asarray(target, np.float32).reshape(len(raw), 8, 32)
        for b in range(len(raw)):
            sc, mn = unpack_scales_mins(raw[b, 4:16])
            s, m = (d[b] * sc)[:, None], (dmin[b] * mn)[:, None]
            qs = raw[b, 16:].reshape(4, 32)
            q0 = np.empty((8, 32), np.float32)
            q0[0::2], q0[1::2] = qs & 0xF, qs >> 4
            qf = np.where(s > 0, (t[b] + m) / np.where(s > 0, s, 1.0), 0.0)
            new[b, 16:] = _pack_qs(np.where(s > 0, np.clip(sr_round(qf, rng, mode, q0), 0, 15), q0))
        return new
    if qtype == GGML_Q8_0:
        raw = np.asarray(raw, np.uint8).reshape(-1, Q8_BYTES)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)
        q0 = raw[:, 2:].view(np.int8).astype(np.float32)
        t = np.asarray(target, np.float32).reshape(-1, 32)
        qf = np.where(d > 0, t / np.where(d > 0, d, 1.0), 0.0)
        new = raw.copy()
        new[:, 2:] = np.where(d > 0, np.clip(sr_round(qf, rng, mode, q0), -128, 127), q0).astype(np.int8).view(np.uint8)
        return new
    raise ValueError(f"unsupported ggml type {qtype}")


# ---- minimal GGUF v3 reader ------------------------------------------------
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip(buf, p, t):
    if t in _SCALAR:
        return p + _SCALAR[t]
    if t == 8:
        return p + 8 + struct.unpack_from("<Q", buf, p)[0]
    et, n = struct.unpack_from("<IQ", buf, p)
    p += 12
    for _ in range(n):
        p = _skip(buf, p, et)
    return p


def read_gguf_tensors(buf):
    """-> (tensors{name:(type,shape,abs_offset)}, align)."""
    assert buf[:4] == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", buf, 4)
    p, align = 24, 32
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", buf, p)[0]
        key = bytes(buf[p + 8:p + 8 + kl]).decode()
        p += 8 + kl
        t = struct.unpack_from("<I", buf, p)[0]
        p += 4
        if key == "general.alignment" and t == 4:
            align = struct.unpack_from("<I", buf, p)[0]
        p = _skip(buf, p, t)
    infos = []
    for _ in range(nt):
        nl = struct.unpack_from("<Q", buf, p)[0]
        name = bytes(buf[p + 8:p + 8 + nl]).decode()
        p += 8 + nl
        nd = struct.unpack_from("<I", buf, p)[0]
        shape = struct.unpack_from(f"<{nd}Q", buf, p + 4)
        p += 4 + 8 * nd
        ty, off = struct.unpack_from("<IQ", buf, p)
        p += 12
        infos.append((name, ty, shape, off))
    base = (p + align - 1) // align * align
    return {n: (ty, sh, base + off) for n, ty, sh, off in infos}, align


def _nbytes(ty, shape):
    n = int(np.prod(shape))
    return n // QK_K * Q4K_BYTES if ty == GGML_Q4_K else n // 32 * Q8_BYTES


def merge_gguf_lora(src, dst, deltas, *, mode="sr", seed=0, alpha=1.0):
    """Copy src->dst byte-for-byte, rewriting only tensors in `deltas`.

    deltas: {name: (B[out,r], A[r,in])}. Only one tensor's fp32 view is live at a time.
    """
    assert mode in ("sr", "sr_stay")
    buf = bytearray(Path(src).read_bytes())
    tensors, _ = read_gguf_tensors(buf)
    rng = np.random.default_rng(seed)
    for name, (B, A) in deltas.items():
        ty, shape, off = tensors[name]
        n = _nbytes(ty, shape)
        raw = np.frombuffer(buf, np.uint8, n, off)
        cur = decode_q4k(raw) if ty == GGML_Q4_K else decode_q8_0(raw)
        delta = alpha * (np.asarray(B, np.float32) @ np.asarray(A, np.float32))
        new = requant_frozen(raw, ty, cur + delta.reshape(-1), rng, mode)
        buf[off:off + n] = new.tobytes()
    Path(dst).write_bytes(bytes(buf))
    return {"tensors_rewritten": sorted(deltas), "mode": mode, "seed": seed}
