#!/usr/bin/env python3
"""Extract frozen embd/head (raw Q8_0) + tokenizer bundle from DS41F GGUF shards (stdlib only)."""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import struct
import sys
from pathlib import Path

SRC = Path("/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/AD-MXFP4")
OUT = Path("/mnt/raid0/llm/tmp/ds41f_dflash2_dump")
DRAFTER = Path("/mnt/raid0/llm/tmp/s4_wave5_ds41f_dflash2_stage/run_colab_ds41f_dflash2_drafter.py")
N_VOCAB, N_EMBD, T_Q8_0, MASK_ID = 129280, 5120, 8, 128799
ROW = N_EMBD // 32 * 34
NBYTES = N_VOCAB * ROW
CHUNK = 8 << 20
_SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _str(f):
    return f.read(_rd(f, "<Q")).decode("utf-8")


def _val(f, t):
    if t in _SC:
        return _rd(f, _SC[t])
    if t == 8:
        return _str(f)
    if t == 9:
        et, n = _rd(f, "<I"), _rd(f, "<Q")
        if et in _SC:
            sz = struct.calcsize(_SC[et])
            return list(struct.unpack(f"<{n}{_SC[et][1]}", f.read(sz * n)))
        return [_val(f, et) for _ in range(n)]
    raise ValueError(f"bad gguf type {t}")


def read_gguf(path, want_keys=None):
    """Return (meta, tensors{name:(ne,type,abs_offset)}, data_start). want_keys=None: keep all."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = _rd(f, "<I")
        assert ver == 3, ver
        nt, nkv = _rd(f, "<Q"), _rd(f, "<Q")
        meta = {}
        for _ in range(nkv):
            k = _str(f)
            v = _val(f, _rd(f, "<I"))
            if want_keys is None or k in want_keys or k == "general.alignment":
                meta[k] = v
        infos = []
        for _ in range(nt):
            name = _str(f)
            nd = _rd(f, "<I")
            ne = [_rd(f, "<Q") for _ in range(nd)]
            ty, off = _rd(f, "<I"), _rd(f, "<Q")
            infos.append((name, ne, ty, off))
        al = int(meta.get("general.alignment", 32))
        ds = (f.tell() + al - 1) // al * al
    return meta, {n: (ne, ty, ds + off) for n, ne, ty, off in infos}, ds


def sha_range(path, off, n):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(off)
        while n:
            b = f.read(min(CHUNK, n))
            assert b
            h.update(b)
            n -= len(b)
    return h.hexdigest()


def sha_file(path):
    return sha_range(path, 0, os.path.getsize(path))


def find_tensor(shards, name, nbytes):
    for i, p in enumerate(shards, 1):
        _, ts, ds = read_gguf(p, set())
        if name in ts:
            ne, ty, off = ts[name]
            assert ne == [N_EMBD, N_VOCAB] and ty == T_Q8_0, (name, ne, ty)
            return {"shard": i, "path": p, "data_start": ds, "offset": off, "nbytes": nbytes}
    raise KeyError(name)


def write_safetensors(path, srcs, row=ROW, nrows=N_VOCAB):
    nb = row * nrows
    hdr, off = {}, 0
    for n, _ in srcs:
        hdr[n] = {"dtype": "U8", "shape": [nrows, row], "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as o:
        o.write(struct.pack("<Q", len(h)))
        o.write(h)
        for _, s in srcs:
            with open(s["path"], "rb") as f:
                f.seek(s["offset"])
                left = nb
                while left:
                    b = f.read(min(CHUNK, left))
                    assert b
                    o.write(b)
                    left -= len(b)
    os.replace(tmp, path)
    return 8 + len(h)


def verify_exact(st_path, srcs, row=ROW, nrows=N_VOCAB, seed=1214):
    with open(st_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    rng = random.Random(seed)
    rows = sorted({0, nrows // 2, nrows - 1, *(rng.randrange(nrows) for _ in range(64))})
    res = {}
    for name, s in srcs:
        a, b = hdr[name]["data_offsets"]
        assert b - a == row * nrows and hdr[name]["dtype"] == "U8" and hdr[name]["shape"] == [nrows, row]
        with open(st_path, "rb") as fo, open(s["path"], "rb") as fi:
            for r in rows:
                fo.seek(base + a + r * row)
                fi.seek(s["offset"] + r * row)
                assert fo.read(row) == fi.read(row), (name, r)
        h1 = sha_range(s["path"], s["offset"], row * nrows)
        h2 = sha_range(st_path, base + a, row * nrows)
        assert h1 == h2, name
        res[name] = h1
    return res


def build_bundle(meta):
    g = lambda k: meta[f"tokenizer.ggml.{k}"]  # noqa: E731
    toks, tt = g("tokens"), g("token_type")
    assert len(toks) == N_VOCAB and len(tt) == N_VOCAB
    assert toks[MASK_ID] == "<｜System｜>" and tt[MASK_ID] == 3, (toks[MASK_ID], tt[MASK_ID])
    pad = meta.get("tokenizer.ggml.padding_token_id", g("eos_token_id"))
    return {"model": g("model"), "pre": g("pre"), "tokens": toks, "token_type": tt,
            "merges": g("merges"), "bos_token_id": g("bos_token_id"),
            "eos_token_id": g("eos_token_id"), "padding_token_id": pad, "mask_token_id": MASK_ID}


def check_build_meta(bundle, drafter=DRAFTER):
    spec = importlib.util.spec_from_file_location("ds41f_drafter_ref", drafter)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds41f_drafter_ref"] = mod
    spec.loader.exec_module(mod)
    m = mod.build_meta(mod.Cfg(), bundle, "x")
    assert len(m["tokenizer.ggml.tokens"]) == mod.Cfg().n_vocab
    assert m["tokenizer.ggml.mask_token_id"] == bundle["mask_token_id"]
    for k in ("model", "pre", "merges", "bos_token_id", "eos_token_id", "padding_token_id"):
        assert m[f"tokenizer.ggml.{k}"] == bundle[k]
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    shards = sorted(a.src.glob("*-of-00010.gguf"))
    assert len(shards) == 10
    emb = find_tensor(shards, "token_embd.weight", NBYTES)
    head = find_tensor(shards, "output.weight", NBYTES)
    srcs = [("token_embd.weight", emb), ("output.weight", head)]
    fz, tk, rc = (a.out / n for n in ("frozen_head_and_embd.safetensors", "tokenizer_bundle.json",
                                      "frozen_and_tokenizer_receipt.json"))
    write_safetensors(fz, srcs)
    raw = verify_exact(fz, srcs)
    keys = {f"tokenizer.ggml.{k}" for k in ("model", "pre", "tokens", "token_type", "merges",
            "bos_token_id", "eos_token_id", "padding_token_id")}
    meta, _, _ = read_gguf(shards[0], keys)
    bundle = build_bundle(meta)
    tmp = str(tk) + ".tmp"
    Path(tmp).write_text(json.dumps(bundle))
    os.replace(tmp, tk)
    ok = check_build_meta(json.loads(tk.read_text()))
    src = lambda s, n: {k: s[k] for k in ("shard", "data_start", "offset", "nbytes")} | {"raw_sha256": raw[n]}  # noqa: E731
    rec = {"frozen_sha256": sha_file(fz), "tokenizer_sha256": sha_file(tk),
           "frozen_bytes": fz.stat().st_size, "tokenizer_bytes": tk.stat().st_size,
           "token_embd_source": src(emb, "token_embd.weight"), "output_source": src(head, "output.weight"),
           "tokenizer_summary": {
               "model": bundle["model"], "pre": bundle["pre"], "n_tokens": len(bundle["tokens"]),
               "n_merges": len(bundle["merges"]), "bos_token_id": bundle["bos_token_id"],
               "eos_token_id": bundle["eos_token_id"], "padding_token_id": bundle["padding_token_id"],
               "mask_token_id": MASK_ID, "mask_token_str": bundle["tokens"][MASK_ID],
               "mask_token_type": bundle["token_type"][MASK_ID]},
           "padding_token_in_shard1": "tokenizer.ggml.padding_token_id" in meta,
           "byte_exact_verified": True, "build_meta_compat_verified": ok}
    Path(str(rc) + ".tmp").write_text(json.dumps(rec, indent=1))
    os.replace(str(rc) + ".tmp", rc)
    print(json.dumps({k: v for k, v in rec.items() if k != "tokenizer_summary"} |
                     {"tokenizer_summary": rec["tokenizer_summary"]}, indent=1))


if __name__ == "__main__":
    main()
