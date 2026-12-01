#!/usr/bin/env python3
"""INK2-INKBLOT-ART audit: GGUF header/tensor diff + matched IQ4_NL pair plan/verifier.

Pure stdlib, streaming (one chunk of one tensor from each file in RAM at a time).
Never runs inference, never touches GPU. ``--dry-run`` builds synthetic GGUFs and self-tests.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data/c26-campaign-20261130/INK2-INKBLOT-ART-PREP.json"
MODELS_ROOT = Path("/mnt/raid0/llm/models")
EXPECTED_TENSORS = 1244
CHUNK = 1 << 16

# ggml type id -> (name, block_elems, block_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}
TYPE_ID = {v[0]: k for k, v in GGML_TYPES.items()}
FLOAT_TYPES = {"F32", "F16", "BF16", "F64"}
# metadata value type id -> struct fmt
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUFError(ValueError):
    pass


def _read(f, fmt):
    sz = struct.calcsize(fmt)
    b = f.read(sz)
    if len(b) != sz:
        raise GGUFError("truncated GGUF")
    return struct.unpack("<" + fmt, b)[0]


def _read_str(f):
    n = _read(f, "Q")
    if n > 1 << 28:
        raise GGUFError("absurd string length")
    return f.read(n).decode("utf-8", "replace")


def _read_value(f, t):
    if t in _SCALAR:
        return _read(f, _SCALAR[t])
    if t == 8:
        return _read_str(f)
    if t == 9:
        et = _read(f, "I")
        n = _read(f, "Q")
        return [_read_value(f, et) for _ in range(n)]
    raise GGUFError(f"unknown metadata type {t}")


def tensor_nbytes(type_name: str, n_elems: int) -> int:
    tid = TYPE_ID.get(type_name)
    if tid is None:
        raise GGUFError(f"unsupported type {type_name}")
    _, be, bb = GGML_TYPES[tid]
    return (n_elems // be) * bb


def parse_gguf(path) -> dict:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise GGUFError("bad magic")
        version = _read(f, "I")
        n_tensors = _read(f, "Q")
        n_kv = _read(f, "Q")
        meta = {}
        for _ in range(n_kv):
            k = _read_str(f)
            meta[k] = _read_value(f, _read(f, "I"))
        tensors = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read(f, "I")
            dims = [_read(f, "Q") for _ in range(nd)]
            tid = _read(f, "I")
            off = _read(f, "Q")
            if tid not in GGML_TYPES:
                raise GGUFError(f"unknown ggml type {tid} for {name}")
            tname = GGML_TYPES[tid][0]
            ne = math.prod(dims) if dims else 1
            tensors.append({"name": name, "dims": dims, "type": tname, "offset": off,
                            "n_elems": ne, "nbytes": tensor_nbytes(tname, ne)})
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return {"path": str(path), "version": version, "metadata": meta, "alignment": align,
            "data_start": data_start, "tensors": tensors}


def file_sha256(path, block=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def _decode(buf: bytes, tname: str):
    if tname == "F32":
        a = array.array("f")
        a.frombytes(buf)
        return a
    if tname == "F64":
        a = array.array("d")
        a.frombytes(buf)
        return a
    if tname == "BF16":
        u = array.array("H")
        u.frombytes(buf)
        return array.array("f", struct.unpack(f"<{len(u)}f", b"".join(struct.pack("<I", x << 16) for x in u)))
    if tname == "F16":
        return array.array("f", struct.unpack(f"<{len(buf) // 2}e", buf))
    raise GGUFError(tname)


def _elem_size(tname):
    return GGML_TYPES[TYPE_ID[tname]][2]


def diff_tensor(fa, fb, ga, gb, ta, tb) -> dict:
    """Compare one tensor across two open files. Streaming."""
    row = {"name": ta["name"], "type_a": ta["type"], "type_b": tb["type"],
           "dims_a": ta["dims"], "dims_b": tb["dims"]}
    if ta["dims"] != tb["dims"]:
        row["classification"] = "shape_mismatch"
        return row
    if ta["type"] != tb["type"]:
        row["classification"] = "type_exception"
        return row
    fa.seek(ga["data_start"] + ta["offset"])
    fb.seek(gb["data_start"] + tb["offset"])
    if ta["type"] in FLOAT_TYPES:
        es = _elem_size(ta["type"])
        remaining = ta["n_elems"]
        dd = aa = bb = ab = 0.0
        mx = 0.0
        while remaining:
            n = min(CHUNK, remaining)
            xa = _decode(fa.read(n * es), ta["type"])
            xb = _decode(fb.read(n * es), ta["type"])
            for p, q in zip(xa, xb):
                d = p - q
                dd += d * d
                aa += p * p
                bb += q * q
                ab += p * q
                if abs(d) > mx:
                    mx = abs(d)
            remaining -= n
        row.update(l2_delta=math.sqrt(dd), l2_a=math.sqrt(aa), l2_b=math.sqrt(bb),
                   rel_l2=math.sqrt(dd) / math.sqrt(aa) if aa else (0.0 if dd == 0 else math.inf),
                   cosine=(ab / math.sqrt(aa * bb)) if aa and bb else (1.0 if dd == 0 else 0.0),
                   max_abs=mx, sq_delta=dd)
        row["classification"] = "identical" if dd == 0 else "changed"
    else:
        ha, hb = hashlib.sha256(), hashlib.sha256()
        rem = ta["nbytes"]
        diff_bytes = 0
        while rem:
            n = min(1 << 20, rem)
            ba, bbb = fa.read(n), fb.read(n)
            ha.update(ba)
            hb.update(bbb)
            if ba != bbb:
                diff_bytes += sum(1 for x, y in zip(ba, bbb) if x != y)
            rem -= n
        row.update(sha_a=ha.hexdigest(), sha_b=hb.hexdigest(), differing_bytes=diff_bytes)
        row["classification"] = "identical" if diff_bytes == 0 else "changed_quantized_bytes"
    return row


_LAYER = re.compile(r"^blk\.(\d+)\.")


def layer_of(name):
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def concentration(rows) -> dict:
    per = {}
    for r in rows:
        sq = r.get("sq_delta")
        if sq is None:
            sq = float(r.get("differing_bytes", 0))  # proxy for quantized tensors
        lay = layer_of(r["name"])
        key = "non_layer" if lay is None else str(lay)
        per[key] = per.get(key, 0.0) + sq
    tot = sum(per.values())
    shares = {k: (v / tot if tot else 0.0) for k, v in per.items()}
    top = sorted(shares.items(), key=lambda kv: -kv[1])[:5]
    vals = sorted(shares.values())
    n = len(vals)
    gini = (sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals)) / n) if n and tot else 0.0
    return {"per_layer_share": shares, "top5": top, "gini": gini,
            "top1_share": top[0][1] if top else 0.0}


def audit_pair(path_a, path_b, max_tensors=None) -> dict:
    ga, gb = parse_gguf(path_a), parse_gguf(path_b)
    ia = {t["name"]: t for t in ga["tensors"]}
    ib = {t["name"]: t for t in gb["tensors"]}
    only_a = sorted(set(ia) - set(ib))
    only_b = sorted(set(ib) - set(ia))
    rows = []
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        for name in [t["name"] for t in ga["tensors"] if t["name"] in ib][:max_tensors]:
            rows.append(diff_tensor(fa, fb, ga, gb, ia[name], ib[name]))
    cls = {}
    for r in rows:
        cls[r["classification"]] = cls.get(r["classification"], 0) + 1
    meta_diff = sorted(k for k in set(ga["metadata"]) | set(gb["metadata"])
                       if ga["metadata"].get(k) != gb["metadata"].get(k)
                       and not k.startswith("general.quantization"))
    return {"tensor_count_a": len(ia), "tensor_count_b": len(ib), "only_in_a": only_a,
            "only_in_b": only_b, "classification_counts": cls, "metadata_diff_keys": meta_diff,
            "concentration": concentration(rows), "tensors": rows}


def verify_pair(audit: dict, expected=EXPECTED_TENSORS) -> dict:
    """Matched-pair verification: same tensor set/shape/type, metadata only differs by allowed keys."""
    issues = []
    if audit["only_in_a"] or audit["only_in_b"]:
        issues.append("tensor_name_set_mismatch")
    if audit["classification_counts"].get("shape_mismatch"):
        issues.append("shape_mismatch")
    if audit["classification_counts"].get("type_exception"):
        issues.append("type_exceptions_need_disposition")
    tok = [k for k in audit["metadata_diff_keys"] if k.startswith("tokenizer.")]
    if tok:
        issues.append("tokenizer_identity_drift:" + ",".join(tok))
    if audit["tensor_count_a"] != expected:
        issues.append(f"tensor_count_{audit['tensor_count_a']}_ne_{expected}")
    return {"matched": not issues, "issues": issues}


def build_commands(base_dir, ink_dir, out_dir, converter, quantizer, imatrix=None) -> list[str]:
    cmds = []
    for tag, src in (("base", base_dir), ("inkblot", ink_dir)):
        f16 = f"{out_dir}/{tag}-BF16.gguf"
        cmds.append(f"python3 {converter} {src} --outtype bf16 --outfile {f16}")
        im = f" --imatrix {imatrix}" if imatrix else ""
        cmds.append(f"{quantizer}{im} {f16} {out_dir}/{tag}-IQ4_NL.gguf IQ4_NL")
    return cmds


# ---------------- synthetic self-test ----------------
def _w_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_synthetic_gguf(path, tensors, meta=None, align=32):
    """tensors: list of (name, dims, type_name, raw bytes)."""
    meta = meta or {}
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        out += _w_str(k) + struct.pack("<I", 8) + _w_str(v)
    off = 0
    blobs = []
    for name, dims, tn, raw in tensors:
        out += _w_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", TYPE_ID[tn], off)
        pad = (-len(raw)) % align
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    out += b"\0" * ((-len(out)) % align)
    for b in blobs:
        out += b
    Path(path).write_bytes(bytes(out))


def self_test() -> dict:
    import random
    rnd = random.Random(7)
    n = 100
    base = [rnd.uniform(-1, 1) for _ in range(n)]
    delta = [(0.1 * rnd.uniform(-1, 1) if i % 2 else 0.0) for i in range(n)]
    ink = [b + d for b, d in zip(base, delta)]
    pk = lambda xs: struct.pack(f"<{len(xs)}f", *xs)  # noqa: E731
    q = bytes(range(18)) * 2
    q2 = bytes([255]) + q[1:]
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td, "a.gguf"), Path(td, "b.gguf")
        meta = {"tokenizer.chat_template": "T"}
        write_synthetic_gguf(a, [("blk.0.attn.weight", [10, 10], "F32", pk(base)),
                                 ("blk.1.attn.weight", [10, 10], "F32", pk(base)),
                                 ("blk.1.ffn.weight", [32, 2], "IQ4_NL", q),
                                 ("token_embd.weight", [32, 2], "IQ4_NL", q)], meta)
        write_synthetic_gguf(b, [("blk.0.attn.weight", [10, 10], "F32", pk(ink)),
                                 ("blk.1.attn.weight", [10, 10], "F32", pk(base)),
                                 ("blk.1.ffn.weight", [32, 2], "IQ4_NL", q2),
                                 ("token_embd.weight", [32, 2], "IQ4_NL", q)], meta)
        au = audit_pair(a, b)
        v = verify_pair(au, expected=4)
    rows = {r["name"]: r for r in au["tensors"]}
    exp_l2 = math.sqrt(sum(d * d for d in delta))
    ok = (abs(rows["blk.0.attn.weight"]["l2_delta"] - exp_l2) < 1e-5
          and abs(rows["blk.0.attn.weight"]["max_abs"] - max(abs(d) for d in delta)) < 1e-5
          and rows["blk.0.attn.weight"]["cosine"] < 1.0
          and rows["blk.1.attn.weight"]["classification"] == "identical"
          and rows["blk.1.ffn.weight"]["classification"] == "changed_quantized_bytes"
          and rows["token_embd.weight"]["classification"] == "identical"
          and v["matched"])
    return {"pass": bool(ok), "classification_counts": au["classification_counts"], "verify": v}


def disk_status(base_dir, ink_dir, base_gguf, ink_gguf) -> dict:
    cands = []
    if MODELS_ROOT.is_dir():
        for p in MODELS_ROOT.rglob("*"):
            if p.is_file() and "inkblot" in p.name.lower():
                cands.append(str(p))
            if len(cands) > 20:
                break
    st = {"inkblot_name_matches_under_models": cands,
          "base_dir": base_dir, "inkblot_dir": ink_dir,
          "base_gguf": base_gguf, "inkblot_gguf": ink_gguf}
    st["base_present"] = bool(base_gguf and os.path.isfile(base_gguf))
    st["inkblot_present"] = bool(ink_gguf and os.path.isfile(ink_gguf))
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="synthetic self-test only")
    ap.add_argument("--base-gguf")
    ap.add_argument("--inkblot-gguf")
    ap.add_argument("--base-dir", default="/mnt/raid0/llm/models/thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--inkblot-dir", default="/mnt/raid0/llm/models/inkblot/Inkblot")
    ap.add_argument("--out-dir", default="/mnt/raid0/llm/tmp/ink2-inkblot-art")
    ap.add_argument("--converter", default="/mnt/raid0/llm/llama.cpp/convert_hf_to_gguf.py")
    ap.add_argument("--quantizer", default="/mnt/raid0/llm/llama.cpp/build/bin/llama-quantize")
    ap.add_argument("--imatrix")
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    st = self_test()
    prep = {"item": "INK2-INKBLOT-ART", "schema": 1, "self_test": st,
            "expected_tensor_count": EXPECTED_TENSORS, "target_quant": "IQ4_NL",
            "build_commands": build_commands(a.base_dir, a.inkblot_dir, a.out_dir,
                                             a.converter, a.quantizer, a.imatrix)}
    if not st["pass"]:
        print(json.dumps(st), file=sys.stderr)
        return 1
    if a.dry_run:
        print(json.dumps({"dry_run": True, "self_test": st}, indent=1))
        return 0
    disk = disk_status(a.base_dir, a.inkblot_dir, a.base_gguf, a.inkblot_gguf)
    prep["disk"] = disk
    if disk["base_present"] and disk["inkblot_present"]:
        au = audit_pair(a.base_gguf, a.inkblot_gguf)
        prep["WEIGHTS_STATUS"] = "BOTH_GGUF_PRESENT_AUDITED"
        prep["audit"] = {k: v for k, v in au.items() if k != "tensors"}
        prep["audit"]["verify"] = verify_pair(au)
        prep["tensors"] = au["tensors"]
    else:
        have_dirs = os.path.isdir(a.base_dir) and os.path.isdir(a.inkblot_dir)
        prep["WEIGHTS_STATUS"] = ("HF_PRESENT_GGUF_NOT_BUILT" if have_dirs
                                  else "WEIGHTS_ABSENT_ON_DISK_NO_AUDIT_RUN")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(prep, indent=1, default=str) + "\n")
    print(f"WEIGHTS_STATUS={prep['WEIGHTS_STATUS']} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
