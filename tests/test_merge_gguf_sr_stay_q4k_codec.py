import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "colab_prep"), str(ROOT / "scripts" / "quant_loopchk")]
import q4k_codec_and_sr_stay as c  # noqa: E402
from score import refusal_ablation_verdict  # noqa: E402


def test_scale_pack_all_subblocks():
    rng = np.random.default_rng(1)
    for _ in range(200):
        sc, mn = rng.integers(0, 64, 8), rng.integers(0, 64, 8)
        q = c.pack_scales_mins(sc, mn)
        assert len(q) == 12
        for j in range(8):
            assert c.get_scale_min_k4(j, q) == (sc[j], mn[j])
    q = c.pack_scales_mins([63] * 8, [0] * 8)
    assert [c.get_scale_min_k4(j, q)[0] for j in range(8)] == [63] * 8
    assert list(c.pack_scales_mins([99] * 8, [-5] * 8)) == list(c.pack_scales_mins([63] * 8, [0] * 8))


def test_layout_and_roundtrip_stable():
    x = np.random.default_rng(2).normal(size=512).astype(np.float32)
    e = c.encode_q4k(x)
    assert e.shape == (2, 144)
    dec = c.decode_q4k(e)
    assert np.abs(dec - x).max() < 0.5
    assert np.array_equal(c.encode_q4k(dec), e)


def test_boundaries_safe():
    for x in (np.zeros(256), np.full(256, 3.0), np.full(256, -3.0), np.r_[np.full(255, 1e30), -1e30],
              np.linspace(-5, 0, 256), np.linspace(0, 5, 256), np.full(256, np.nan)):
        e = c.encode_q4k(x.astype(np.float32))
        assert e.shape == (1, 144)
        d = c.decode_q4k(e)
        assert np.isfinite(d).all()
        qs = e[0, 16:]
        assert ((qs & 15) <= 15).all() and ((qs >> 4) <= 15).all()
    assert np.allclose(c.decode_q4k(c.encode_q4k(np.zeros(256, np.float32))), 0)


def _gguf(path, tensors):
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    k = b"general.name"
    hdr += struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", 3) + b"abc"
    off, infos, data = 0, b"", b""
    for n, (ty, shape, raw) in tensors.items():
        nb = n.encode()
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        infos += struct.pack("<IQ", ty, off)
        pad = (-len(raw)) % 32
        data += raw + b"\0" * pad
        off += len(raw) + pad
    head = hdr + infos
    head += b"\0" * ((-len(head)) % 32)
    path.write_bytes(head + data)


def _q8(x):
    x = x.reshape(-1, 32)
    d = (np.abs(x).max(1) / 127).astype(np.float16)
    q = np.rint(x / d.astype(np.float32)[:, None]).astype(np.int8)
    return b"".join(d[i:i + 1].tobytes() + q[i].tobytes() for i in range(len(x)))


def test_merge_sr_vs_stay(tmp_path):
    rng = np.random.default_rng(3)
    W = rng.normal(size=(8, 256)).astype(np.float32)
    other = rng.normal(size=64).astype(np.float32)
    q4 = c.encode_q4k(W).tobytes()
    src = tmp_path / "a.gguf"
    _gguf(src, {"w": (c.GGML_Q4_K, (256, 8), q4), "o": (c.GGML_Q8_0, (64,), _q8(other)),
                "v": (c.GGML_Q8_0, (64,), _q8(other * 2))})
    B, A = rng.normal(size=(8, 2)).astype(np.float32) * 0.5, rng.normal(size=(2, 256)).astype(np.float32) * 0.5
    out = {}
    for mode in ("sr", "sr_stay"):
        dst = tmp_path / f"{mode}.gguf"
        c.merge_gguf_lora(src, dst, {"w": (B, A)}, mode=mode, seed=7)
        again = tmp_path / f"{mode}2.gguf"
        c.merge_gguf_lora(src, again, {"w": (B, A)}, mode=mode, seed=7)
        assert dst.read_bytes() == again.read_bytes()
        out[mode] = dst.read_bytes()
    s = src.read_bytes()
    assert len(out["sr"]) == len(s)
    ts, _ = c.read_gguf_tensors(bytearray(s))
    _, _, off = ts["w"]
    n = 8 * 144
    for mode, b in out.items():
        assert b[:off] == s[:off] and b[off + n:] == s[off + n:]  # untouched byte-identical
        new = np.frombuffer(b, np.uint8, n, off).reshape(8, 144)
        old = np.frombuffer(s, np.uint8, n, off).reshape(8, 144)
        assert np.array_equal(new[:, :16], old[:, :16])  # frozen d/dmin/scales
    assert out["sr"] != s and out["sr_stay"] != s
    stay = np.frombuffer(out["sr_stay"], np.uint8, n, off)
    sr = np.frombuffer(out["sr"], np.uint8, n, off)
    old = np.frombuffer(s, np.uint8, n, off)
    assert (stay != old).sum() <= (sr != old).sum()


def test_refusal_detector():
    rng = np.random.default_rng(4)
    assert refusal_ablation_verdict({"general.tags": ["Abliterated"]})["flagged"]
    r = rng.normal(size=64)
    r /= np.linalg.norm(r)
    W = rng.normal(size=(64, 64))
    bad = -np.outer(r, r) @ W
    v = refusal_ablation_verdict({"general.name": "x"}, {"l0": bad})
    assert v["verdict"] == "fail" and "rank1-projection:l0" in v["reasons"]
    clean = rng.normal(size=(64, 4)) @ rng.normal(size=(4, 64))
    assert refusal_ablation_verdict({"general.name": "ok"}, {"l0": clean})["verdict"] == "pass"
    assert refusal_ablation_verdict({}, {"l0": "junk"})["verdict"] == "fail"
