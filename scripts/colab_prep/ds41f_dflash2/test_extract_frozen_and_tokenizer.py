import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import extract_frozen_and_tokenizer as ex  # noqa: E402


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv_str(k, v):
    return _s(k) + struct.pack("<I", 8) + _s(v)


def _kv_u32(k, v):
    return _s(k) + struct.pack("<II", 4, v)


def _kv_arr_str(k, arr):
    return _s(k) + struct.pack("<IIQ", 9, 8, len(arr)) + b"".join(_s(x) for x in arr)


def _kv_arr_i32(k, arr):
    return _s(k) + struct.pack("<IIQ", 9, 5, len(arr)) + struct.pack(f"<{len(arr)}i", *arr)


def make_shard(path, kvs=b"", nkv=0, tensors=(), align=None):
    if align:
        kvs += _kv_u32("general.alignment", align)
        nkv += 1
    a = align or 32
    info, data, off = b"", b"", 0
    for name, ne, ty, raw in tensors:
        info += _s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        info += struct.pack("<IQ", ty, off)
        pad = (-len(raw)) % a
        data += raw + b"\0" * pad
        off += len(raw) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), nkv) + kvs + info
    head += b"\0" * ((-len(head)) % a)
    Path(path).write_bytes(head + data)


@pytest.mark.parametrize("align", [None, 64])
def test_tensor_passthrough(tmp_path, align):
    ne0, rows = 64, 6  # 64 elems -> 2 blocks -> 68 bytes/row
    row = ne0 // 32 * 34
    raw = {n: os.urandom(row * rows) for n in ("token_embd.weight", "output.weight")}
    make_shard(tmp_path / "a.gguf", tensors=[("blk.0.x", [3], 0, b"\1" * 12),
                                              ("token_embd.weight", [ne0, rows], 8, raw["token_embd.weight"])],
               align=align)
    make_shard(tmp_path / "b.gguf", tensors=[("output.weight", [ne0, rows], 8, raw["output.weight"])], align=align)
    srcs = []
    for n, p in (("token_embd.weight", "a.gguf"), ("output.weight", "b.gguf")):
        _, ts, ds = ex.read_gguf(tmp_path / p, set())
        ne, ty, off = ts[n]
        assert ty == 8 and ds % (align or 32) == 0
        srcs.append((n, {"path": tmp_path / p, "offset": off}))
    out = tmp_path / "f.safetensors"
    ex.write_safetensors(out, srcs, row=row, nrows=rows)
    res = ex.verify_exact(out, srcs, row=row, nrows=rows)
    assert res["output.weight"] == hashlib.sha256(raw["output.weight"]).hexdigest()
    n = struct.unpack("<Q", out.read_bytes()[:8])[0]
    hdr = json.loads(out.read_bytes()[8:8 + n])
    assert n % 8 == 0 and hdr["token_embd.weight"]["shape"] == [rows, row]
    assert out.read_bytes()[8 + n:] == raw["token_embd.weight"] + raw["output.weight"]


def _tok_meta():
    toks = [f"t{i}" for i in range(ex.N_VOCAB)]
    toks[ex.MASK_ID] = "<｜System｜>"
    tt = [1] * ex.N_VOCAB
    tt[ex.MASK_ID] = 3
    kvs = (_kv_str("tokenizer.ggml.model", "gpt2") + _kv_str("tokenizer.ggml.pre", "joyai-llm")
           + _kv_arr_str("tokenizer.ggml.tokens", toks) + _kv_arr_i32("tokenizer.ggml.token_type", tt)
           + _kv_arr_str("tokenizer.ggml.merges", ["a b", "c d"]) + _kv_u32("tokenizer.ggml.bos_token_id", 0)
           + _kv_u32("tokenizer.ggml.eos_token_id", 1) + _kv_u32("tokenizer.ggml.padding_token_id", 1))
    return kvs, 8


def test_tokenizer_bundle_and_build_meta(tmp_path):
    kvs, n = _tok_meta()
    make_shard(tmp_path / "s.gguf", kvs, n)
    keys = {f"tokenizer.ggml.{k}" for k in ("model", "pre", "tokens", "token_type", "merges",
            "bos_token_id", "eos_token_id", "padding_token_id")}
    meta, _, _ = ex.read_gguf(tmp_path / "s.gguf", keys)
    b = ex.build_bundle(meta)
    assert set(b) == {"model", "pre", "tokens", "token_type", "merges", "bos_token_id",
                      "eos_token_id", "padding_token_id", "mask_token_id"}
    assert b["mask_token_id"] == 128799 and b["merges"] == ["a b", "c d"]
    if ex.DRAFTER.exists():
        assert ex.check_build_meta(b)


def test_bad_mask_rejected(tmp_path):
    kvs, n = _tok_meta()
    kvs = kvs.replace("<｜System｜>".encode(), "<｜Xystem｜>".encode())
    make_shard(tmp_path / "s.gguf", kvs, n)
    meta, _, _ = ex.read_gguf(tmp_path / "s.gguf")
    with pytest.raises(AssertionError):
        ex.build_bundle(meta)


@pytest.mark.skipif(not (ex.OUT / "frozen_and_tokenizer_receipt.json").exists(), reason="no artifacts")
def test_real_artifacts():
    rc = json.loads((ex.OUT / "frozen_and_tokenizer_receipt.json").read_text())
    fz = ex.OUT / "frozen_head_and_embd.safetensors"
    assert ex.sha_file(fz) == rc["frozen_sha256"]
    assert ex.sha_file(ex.OUT / "tokenizer_bundle.json") == rc["tokenizer_sha256"]
    with open(fz, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    for k in ("token_embd.weight", "output.weight"):
        assert hdr[k]["dtype"] == "U8" and hdr[k]["shape"] == [129280, 5440]
    assert rc["byte_exact_verified"] and rc["build_meta_compat_verified"]
