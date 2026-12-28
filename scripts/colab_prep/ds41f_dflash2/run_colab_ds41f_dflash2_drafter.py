#!/usr/bin/env python3
"""DS41F-1214 DFlash (dense, LLM_ARCH_DFLASH) drafter trainer + verified GGUF exporter.

Colab never loads the 404 GiB target: Stage 1 (on the host) dumps tap hidden states plus the frozen
Q8_0 token_embd/output rows; this script trains the 5-layer dense drafter from those dumps and exports a
GGUF that v14 llama.cpp loads with `--spec-type draft-dflash -md <gguf> -np 4` (no C++ change).
See STAGE1_TAP_DUMP_SCHEMA.md for the contract. Original code; nothing taken from alesha-pro/llm.asm.

  --dry-run   stdlib-only: synthetic tiny shards -> (train if torch present) -> GGUF -> verifier PASS
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

if not Path(__file__).with_name("torchspec_replay_contract.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
replay = importlib.import_module("torchspec_replay_contract")

# ------------------------------------------------------------------ contract constants
TAPDUMP_V2 = "ds41f-dflash2-tapdump/2"
DS41F_N_EMBD = 5120
DS41F_N_LAYER = 40
DS41F_N_VOCAB = 129280
DS41F_MASK_ID = 128799          # '<｜System｜>' control token (DSpark noise id); DS tokenizer has no MASK
DS41F_RMS_EPS_TARGET = 1e-20    # target value; drafter uses its own 1e-6
# 5 proportional taps of the reference [5,19,33,47,61]+1 over 64 layers, rescaled to 40 (floor(x+.5)):
DS41F_TAP_LAYERS = [4, 13, 21, 30, 39]   # GGUF target_layers == llama layer_inp index j (hc-mean of block j input)
GGUF_VERSION = 3
GGUF_ALIGN = 32
T_F32, T_F16, T_Q8_0 = 0, 1, 8
QK8_0 = 32
Q8_BLOCK_BYTES = 34


@dataclass
class Cfg:
    n_embd: int = DS41F_N_EMBD
    n_vocab: int = DS41F_N_VOCAB
    n_layer: int = 5
    n_head: int = 32
    n_head_kv: int = 8
    head_dim: int = 128
    n_ff: int = 12288
    n_taps: int = 5
    block_size: int = 8
    mask_id: int = DS41F_MASK_ID
    rms_eps: float = 1e-6
    rope_base: float = 1e6
    ctx_len: int = 4096
    tap_layers: list = field(default_factory=lambda: list(DS41F_TAP_LAYERS))


def tiny_cfg() -> Cfg:
    return Cfg(n_embd=64, n_vocab=288, n_layer=2, n_head=4, n_head_kv=2, head_dim=16, n_ff=128,
               n_taps=5, block_size=4, mask_id=250, ctx_len=64)


def layer_shapes(c: Cfg):
    """(name, torch_shape[out,in], kind) in GGUF order; GGUF ne = reversed shape."""
    d, q, kv = c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim
    out = [("fc.weight", (d, c.n_taps * d), "mat"), ("enc.output_norm.weight", (d,), "vec")]
    for i in range(c.n_layer):
        p = f"blk.{i}."
        out += [(p + "attn_norm.weight", (d,), "vec"), (p + "attn_q.weight", (q, d), "mat"),
                (p + "attn_k.weight", (kv, d), "mat"), (p + "attn_v.weight", (kv, d), "mat"),
                (p + "attn_output.weight", (d, q), "mat"), (p + "attn_q_norm.weight", (c.head_dim,), "vec"),
                (p + "attn_k_norm.weight", (c.head_dim,), "vec"), (p + "ffn_norm.weight", (d,), "vec"),
                (p + "ffn_gate.weight", (c.n_ff, d), "mat"), (p + "ffn_down.weight", (d, c.n_ff), "mat"),
                (p + "ffn_up.weight", (c.n_ff, d), "mat")]
    out.append(("output_norm.weight", (d,), "vec"))
    return out


def param_budget(c: Cfg) -> dict:
    body_mat = sum(math.prod(s) for _, s, k in layer_shapes(c) if k == "mat")
    body_vec = sum(math.prod(s) for _, s, k in layer_shapes(c) if k == "vec")
    head = c.n_vocab * c.n_embd

    def q8(p):
        return p // QK8_0 * Q8_BLOCK_BYTES

    gib = 1024 ** 3
    q8_total = q8(body_mat) + 4 * body_vec + q8(head)
    f16_body_total = 2 * body_mat + 4 * body_vec + q8(head)
    return {"trainable_params": body_mat + body_vec, "frozen_exported_params": head,
            "frozen_train_head_params": head, "total_exported_params": body_mat + body_vec + head,
            "q8_0_gib": q8_total / gib, "f16_body_gib": f16_body_total / gib,
            "q8_0_bytes_tensors": q8_total}


# ------------------------------------------------------------------ safetensors (stdlib)
_ST_DT = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "BOOL": 1}


def st_write(path, tensors: dict, metadata: dict | None = None):
    """tensors: name -> (dtype_str, shape, bytes)."""
    hdr, off, blobs = {}, 0, []
    if metadata:
        hdr["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    for k, (dt, shape, raw) in tensors.items():
        assert len(raw) == _ST_DT[dt] * math.prod(shape), (k, len(raw))
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.writelines(blobs)
    os.replace(tmp, path)


def st_header(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def st_read(path, names=None, *, data=None) -> dict:
    if data is not None:
        base = 8 + struct.unpack_from("<Q", data)[0]
        hdr = json.loads(data[8:base])
        payload = memoryview(data)[base:]
        return {k: (v["dtype"], v["shape"], payload[slice(*v["data_offsets"])])
                for k, v in hdr.items() if k != "__metadata__" and (names is None or k in names)}

    hdr, base = st_header(path)
    out = {}
    with open(path, "rb") as f:
        for k, v in hdr.items():
            if k == "__metadata__" or (names is not None and k not in names):
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = (v["dtype"], v["shape"], f.read(b - a))
    return out


def sha256_file(p, bufsize=1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                return h.hexdigest()
            h.update(b)


# ------------------------------------------------------------------ Q8_0 / F16 pure-stdlib codecs (tiny only)
def f32_to_f16_bytes(vals):
    return b"".join(struct.pack("<e", max(-65504.0, min(65504.0, v))) for v in vals)


def q8_0_quant_py(vals) -> bytes:
    out = bytearray()
    for i in range(0, len(vals), QK8_0):
        blk = vals[i:i + QK8_0]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0
        dh = struct.pack("<e", d)
        d = struct.unpack("<e", dh)[0]
        inv = 1.0 / d if d else 0.0
        out += dh + bytes((round(v * inv) & 0xFF) for v in blk)
    return bytes(out)


def q8_0_dequant_py(raw: bytes) -> list:
    out = []
    for i in range(0, len(raw), Q8_BLOCK_BYTES):
        d, = struct.unpack("<e", raw[i:i + 2])
        out += [d * (b - 256 if b > 127 else b) for b in raw[i + 2:i + Q8_BLOCK_BYTES]]
    return out


# ------------------------------------------------------------------ GGUF writer / stdlib verifier
def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _gval(v):
    """-> (type_id, payload). ints are u32 unless negative/huge; lists are homogeneous."""
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        return (4, struct.pack("<I", v)) if 0 <= v < 2 ** 32 else (11, struct.pack("<q", v))
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        return 8, _gstr(v)
    if isinstance(v, (list, tuple)):
        tys = {_gval(x)[0] for x in v}
        et = tys.pop() if len(tys) == 1 else 4
        body = b"".join(_gval(x)[1] for x in v)
        return 9, struct.pack("<IQ", et, len(v)) + body
    raise TypeError(type(v))


def ggml_nbytes(ne0: int, rows: int, gt: int) -> int:
    if gt == T_F32:
        return 4 * ne0 * rows
    if gt == T_F16:
        return 2 * ne0 * rows
    if gt == T_Q8_0:
        assert ne0 % QK8_0 == 0, ne0
        return ne0 // QK8_0 * Q8_BLOCK_BYTES * rows
    raise ValueError(gt)


def write_gguf(path, meta: dict, tensors: list):
    """tensors: [(name, torch_shape, ggml_type, nbytes, data_fn)] ; data_fn() -> bytes (streamed)."""
    kv = b"".join(_gstr(k) + struct.pack("<I", _gval(v)[0]) + _gval(v)[1] for k, v in meta.items())
    infos, offs, off = [], [], 0
    for name, shape, gt, nb, _ in tensors:
        ne = list(reversed(shape))
        infos.append(_gstr(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
                     + struct.pack("<IQ", gt, off))
        offs.append(off)
        off += (nb + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    head = b"GGUF" + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(meta)) + kv + b"".join(infos)
    pad = (GGUF_ALIGN - len(head) % GGUF_ALIGN) % GGUF_ALIGN
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head + b"\0" * pad)
        for (name, shape, gt, nb, fn), o in zip(tensors, offs):
            raw = fn()
            assert len(raw) == nb, (name, len(raw), nb)
            f.write(raw)
            f.write(b"\0" * ((GGUF_ALIGN - nb % GGUF_ALIGN) % GGUF_ALIGN))
    os.replace(tmp, path)


def read_gguf_header(path):
    """stdlib GGUF v3 reader -> (meta, tensors{name: (ne, type, offset)}, data_start, file_size)."""
    f = open(path, "rb")  # noqa: SIM115

    def r(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    def rs():
        n, = r("<Q")
        return f.read(n).decode("utf8", "replace")

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et, n = r("<IQ")
            return [rv(et) for _ in range(n)]
        return r({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
                  12: "<d"}[t])[0]

    assert f.read(4) == b"GGUF"
    ver, nt, nk = r("<IQQ")
    meta = {"__version__": ver}
    for _ in range(nk):
        k = rs()
        t, = r("<I")
        meta[k] = rv(t)
    ts = {}
    for _ in range(nt):
        n = rs()
        nd, = r("<I")
        ne = list(r(f"<{nd}Q"))
        ty, off = r("<IQ")
        ts[n] = (ne, ty, off)
    pos = f.tell()
    start = (pos + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    f.seek(0, 2)
    size = f.tell()
    f.close()
    return meta, ts, start, size


def expected_tensor_set(c: Cfg) -> dict:
    """name -> (ne list, allowed ggml types) -- exactly what src/models/dflash.cpp (dense, non-DFlash2) creates.

    NOTE: Dense LLM_ARCH_DFLASH (dflash.cpp:620-700, 1541-1548) does NOT create LLM_TENSOR_OUTPUT;
    it borrows the target's byte-identical output.weight via ctx_other. Shipping output.weight in the
    drafter GGUF fails llama-model-loader.cpp:2251 with 'wrong number of tensors'. Keep output.weight
    only in frozen_head_and_embd.safetensors for Colab CE loss.
    """
    exp = {"token_embd.weight": ([c.n_embd, c.n_vocab], {T_Q8_0, T_F16})}
    for n, s, k in layer_shapes(c):
        exp[n] = (list(reversed(s)), {T_F32} if k == "vec" else {T_F16, T_Q8_0})
    return exp


def verify_ds41f_dflash_gguf(path, cfg: Cfg | None = None, check_vocab: bool = True, fc_norm: bool = False) -> list:
    """Return list of defects ([] == PASS). Mirrors the reads in llama-arch.cpp / dflash.cpp / speculative.cpp."""
    c = cfg or Cfg()
    errs = []
    meta, ts, start, size = read_gguf_header(path)
    want = {"general.architecture": "dflash", "dflash.block_count": c.n_layer,
            "dflash.embedding_length": c.n_embd, "dflash.feed_forward_length": c.n_ff,
            "dflash.attention.head_count": c.n_head, "dflash.attention.head_count_kv": c.n_head_kv,
            "dflash.attention.key_length": c.head_dim, "dflash.attention.value_length": c.head_dim,
            "dflash.block_size": c.block_size, "dflash.target_hidden_size": c.n_embd,
            "dflash.target_layers": list(c.tap_layers), "dflash.noise_token_id": c.mask_id,
            "tokenizer.ggml.mask_token_id": c.mask_id}
    if fc_norm:
        want["dflash.fc_norm"] = True
    for k, v in want.items():
        if k not in meta:
            errs.append(f"missing {k}")
        elif meta[k] != v:
            errs.append(f"{k}={meta[k]!r} != {v!r}")
    for k in ("dflash.attention.layer_norm_rms_epsilon", "dflash.rope.freq_base", "dflash.context_length"):
        if k not in meta:
            errs.append(f"missing {k}")
    if "dflash.attention.layer_norm_rms_epsilon" in meta and not math.isclose(
        meta["dflash.attention.layer_norm_rms_epsilon"], c.rms_eps, rel_tol=1e-5
    ):
        errs.append(f"rms_eps {meta['dflash.attention.layer_norm_rms_epsilon']!r} != {c.rms_eps!r}")
    if "dflash.rope.freq_base" in meta and not math.isclose(
        meta["dflash.rope.freq_base"], c.rope_base, rel_tol=1e-5
    ):
        errs.append(f"rope.freq_base {meta['dflash.rope.freq_base']!r} != {c.rope_base!r}")
    if meta.get("__version__") != GGUF_VERSION:
        errs.append(f"gguf version {meta.get('__version__')}")
    if len(meta.get("dflash.target_layers", [])) != c.n_taps:
        errs.append("target_layers count != n_taps")
    if any(not 1 <= t <= DS41F_N_LAYER for t in meta.get("dflash.target_layers", [])):
        errs.append("target layer outside [1, n_layer_target]")
    for forbidden in ("dflash.selector_top_k", "dflash.conv_kernel_size", "dflash.sliding_window",
                      "dflash.attention.sliding_window"):
        if forbidden in meta:  # would flip the graph into DFlash2/SWA paths
            errs.append(f"forbidden key present: {forbidden}")
    if check_vocab:
        toks = meta.get("tokenizer.ggml.tokens")
        if not isinstance(toks, list) or len(toks) != c.n_vocab:
            errs.append(f"tokenizer.ggml.tokens len {None if toks is None else len(toks)} != {c.n_vocab}")
        if not 0 <= meta.get("tokenizer.ggml.mask_token_id", -1) < c.n_vocab:
            errs.append("mask token outside vocab")
        for k in ("tokenizer.ggml.model", "tokenizer.ggml.token_type"):
            if k not in meta:
                errs.append(f"missing {k}")
    exp = expected_tensor_set(c)
    if set(ts) != set(exp):
        errs.append(f"tensor set differs: +{sorted(set(ts) - set(exp))[:5]} -{sorted(set(exp) - set(ts))[:5]}")
    end = start
    for n, (ne, ty, off) in ts.items():
        if n not in exp:
            continue
        if ne != exp[n][0]:
            errs.append(f"{n}: ne {ne} != {exp[n][0]}")
        if ty not in exp[n][1]:
            errs.append(f"{n}: type {ty} not in {sorted(exp[n][1])}")
        if off % GGUF_ALIGN:
            errs.append(f"{n}: unaligned offset")
        try:
            nb = ggml_nbytes(ne[0], math.prod(ne[1:]) if len(ne) > 1 else 1, ty)
            end = max(end, start + off + nb)
        except (AssertionError, ValueError):
            errs.append(f"{n}: bad type/shape for ggml")
    if size < end:
        errs.append(f"file truncated: {size} < {end}")
    return errs


# ------------------------------------------------------------------ Stage-1 dump IO / validation
def load_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text())


def validate_dump(root: Path, c: Cfg, check_sha=True, *, defer_crc_shards=False) -> list:
    errs = []
    man = load_manifest(root)
    if man.get("tap_layers") != c.tap_layers:
        errs.append(f"manifest tap_layers {man.get('tap_layers')} != {c.tap_layers}")
    if man.get("n_embd") != c.n_embd or man.get("n_vocab") != c.n_vocab:
        errs.append("manifest dims mismatch")
    for sh in man["shards"]:
        p = root / sh["file"]
        if not p.exists():
            errs.append(f"missing shard {sh['file']}")
            continue
        if defer_crc_shards and "crc32c" in sh:
            continue  # The trainer verifies CRC32C before parsing these shards.
        if check_sha and sha256_file(p) != sh["sha256"]:
            errs.append(f"sha256 mismatch {sh['file']}")
        hdr, _ = st_header(p)
        t = hdr["tap_hidden_states"]
        if t["dtype"] != "BF16" or t["shape"][2:] != [c.n_taps, c.n_embd]:
            errs.append(f"{sh['file']}: bad tap tensor {t['dtype']} {t['shape']}")
    fh = root / "frozen_head_and_embd.safetensors"
    if check_sha and man.get("frozen_sha256") and sha256_file(fh) != man["frozen_sha256"]:
        errs.append("frozen sha256 mismatch")
    return errs


def validate_training_taps(man, c: Cfg, fc_norm: bool) -> dict:
    declared = man.get("tap_contract", {})
    if not isinstance(declared, dict):
        raise ValueError("manifest tap_contract must be an object")
    if "fc_norm" in declared and declared["fc_norm"] is not fc_norm:
        raise ValueError("manifest tap_contract.fc_norm disagrees with trainer fc_norm")
    kwargs = dict(tap_layers=c.tap_layers, target_hidden_size=c.n_embd, fc_norm=fc_norm,
                  aux_hidden_stream="hc-mean", concatenated_width=c.n_taps * c.n_embd)
    try:
        taps = replay.validate_tap_contract(**kwargs, env_override="hc-mean")
    except ValueError as exc:
        if str(exc) != "aux_hidden_stream must be prefix or attn_res":
            raise
        # Older replay modules call the prefix stream "prefix"; DS41F captures its hc-mean.
        taps = replay.validate_tap_contract(**kwargs, env_override="prefix")
    receipt = {**asdict(taps), "tap_layers": list(taps.tap_layers), "aux_hidden_stream": "hc-mean",
               "concatenated_width": taps.concatenated_width,
               "incremental_proj": replay.resolve_incremental_proj(fc_norm=fc_norm)}
    for key in receipt.keys() & declared.keys():
        if key == "aux_hidden_stream" and declared[key] == "prefix":
            continue
        if declared[key] != receipt[key]:
            raise ValueError(f"manifest tap_contract.{key} disagrees with trainer")
    return receipt


def split_shard_entries(entries, val_frac):
    if any("split" in entry for entry in entries):
        if any(entry.get("split") not in ("train", "val") for entry in entries):
            raise ValueError("every shard must declare split=train or split=val when using manifest splits")
        train = [entry for entry in entries if entry["split"] == "train"]
        val = [entry for entry in entries if entry["split"] == "val"]
    else:
        # Preserve the legacy manifest order and holdout when family IDs are absent.
        keys = [("family", entry["family_id"]) if entry.get("family_id") is not None
                else ("shard", i) for i, entry in enumerate(entries)]
        groups = list(dict.fromkeys(keys))
        n_val = max(1, int(len(groups) * val_frac)) if len(groups) > 1 else 0
        held_out = set(groups[-min(n_val, len(groups) - 1):]) if n_val else set()
        train = [entry for entry, key in zip(entries, keys) if key not in held_out]
        val = [entry for entry, key in zip(entries, keys) if key in held_out]
    train_families = {entry.get("family_id") for entry in train} - {None}
    val_families = {entry.get("family_id") for entry in val} - {None}
    if train_families & val_families:
        raise ValueError("train/val family_id leakage")
    return train, val


def verify_zero_window_leakage(train_shards, val_shards, window=7):
    """Raise if a supervised (loss_mask==1) input_ids window appears in both splits.

    Falls back to full input_ids when a shard has no mask or the mask is all ones."""
    def windows(shards):
        for shard in shards:
            msk = shard.get("msk", shard.get("loss_mask"))
            for r, row in enumerate(shard["ids"]):
                row = row.tolist() if hasattr(row, "tolist") else list(row)
                mrow = None
                if msk is not None:
                    mrow = msk[r]
                    mrow = [int(x) for x in (mrow.tolist() if hasattr(mrow, "tolist") else mrow)]
                    if all(mrow):
                        mrow = None
                for i in range(len(row) - window + 1):
                    if mrow is None or all(mrow[i:i + window]):
                        yield tuple(row[i:i + window])

    held_out = set(windows(val_shards))
    if held_out and any(tokens in held_out for tokens in windows(train_shards)):
        raise ValueError(f"train/val leakage: shared verbatim {window}-token supervised input_ids window")


# ------------------------------------------------------------------ synthetic dump (dry-run)
def make_synthetic_dump(root: Path, c: Cfg, n_shards=2, n_seq=3, seed=0):
    rnd = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    T = c.ctx_len
    shards = []
    for si in range(n_shards):
        ids = [[rnd.randrange(0, c.n_vocab - 40) for _ in range(T)] for _ in range(n_seq)]
        tgt = [row[1:] + [-1] for row in ids]
        mask = [[1] * (T - 1) + [0] for _ in range(n_seq)]
        tap = bytearray()
        for _ in range(n_seq * T * c.n_taps * c.n_embd):
            tap += struct.pack("<H", 0x3C00 | rnd.randrange(0, 0x3FF))  # bf16-ish ~[1,2) values
        name = f"shard_{si:05d}.safetensors"
        st_write(root / name, {
            "input_ids": ("I32", (n_seq, T), b"".join(struct.pack(f"<{T}i", *r) for r in ids)),
            "target_ids": ("I32", (n_seq, T), b"".join(struct.pack(f"<{T}i", *r) for r in tgt)),
            "loss_mask": ("U8", (n_seq, T), bytes(b for r in mask for b in r)),
            "tap_hidden_states": ("BF16", (n_seq, T, c.n_taps, c.n_embd), bytes(tap))})
        shards.append({"file": name, "n_seq": n_seq, "seq_len": T, "sha256": sha256_file(root / name)})
    toks = [f"<t{i}>" for i in range(c.n_vocab)]
    bundle = {"model": "gpt2", "pre": "joyai-llm", "tokens": toks, "token_type": [1] * c.n_vocab,
              "merges": ["a b"], "bos_token_id": 0, "eos_token_id": 1, "padding_token_id": 1,
              "mask_token_id": c.mask_id}
    (root / "tokenizer_bundle.json").write_text(json.dumps(bundle))
    row = c.n_embd // QK8_0 * Q8_BLOCK_BYTES
    heads = {}
    for nm in ("token_embd.weight", "output.weight"):
        raw = b"".join(q8_0_quant_py([rnd.uniform(-.5, .5) for _ in range(c.n_embd)]) for _ in range(c.n_vocab))
        heads[nm] = ("U8", (c.n_vocab, row), raw)
    st_write(root / "frozen_head_and_embd.safetensors", heads)
    man = {"schema": "ds41f-dflash2-tapdump/1", "n_embd": c.n_embd, "n_vocab": c.n_vocab,
           "tap_layers": c.tap_layers, "n_target_layer": DS41F_N_LAYER, "tap_def": "layer_inp hc-mean",
           "mask_token_id": c.mask_id, "shards": shards, "synthetic": True,
           "frozen_sha256": sha256_file(root / "frozen_head_and_embd.safetensors"),
           "tokenizer_sha256": sha256_file(root / "tokenizer_bundle.json"),
           "target_gguf": {"path": "SYNTHETIC", "sha256": "0" * 64}}
    (root / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


# ------------------------------------------------------------------ export
def build_meta(c: Cfg, bundle: dict, name: str, fc_norm: bool = False) -> dict:
    m = {"general.architecture": "dflash", "general.type": "model", "general.name": name,
         "general.quantization_version": 2,
         "dflash.context_length": c.ctx_len, "dflash.embedding_length": c.n_embd,
         "dflash.block_count": c.n_layer, "dflash.feed_forward_length": c.n_ff,
         "dflash.attention.head_count": c.n_head, "dflash.attention.head_count_kv": c.n_head_kv,
         "dflash.attention.key_length": c.head_dim, "dflash.attention.value_length": c.head_dim,
         "dflash.attention.layer_norm_rms_epsilon": c.rms_eps, "dflash.rope.freq_base": c.rope_base,
         "dflash.block_size": c.block_size, "dflash.target_layers": list(c.tap_layers),
         "dflash.target_hidden_size": c.n_embd, "dflash.noise_token_id": c.mask_id,
         "tokenizer.ggml.model": bundle["model"], "tokenizer.ggml.pre": bundle["pre"],
         "tokenizer.ggml.tokens": bundle["tokens"], "tokenizer.ggml.token_type": bundle["token_type"],
         "tokenizer.ggml.merges": bundle["merges"], "tokenizer.ggml.bos_token_id": bundle["bos_token_id"],
         "tokenizer.ggml.eos_token_id": bundle["eos_token_id"],
         "tokenizer.ggml.padding_token_id": bundle["padding_token_id"],
         "tokenizer.ggml.mask_token_id": c.mask_id, "tokenizer.ggml.add_bos_token": False,
         "tokenizer.ggml.add_eos_token": False}
    if fc_norm:
        m["dflash.fc_norm"] = True
    return m


def export_gguf(out: Path, c: Cfg, weights: dict, root: Path, body_type: str = "q8_0", fc_norm: bool = False) -> Path:
    """weights: name -> callable()->list[float]|torch tensor (row-major torch_shape) for trainable tensors."""
    bundle = json.loads((root / "tokenizer_bundle.json").read_text())
    frozen = st_read(root / "frozen_head_and_embd.safetensors")
    meta = build_meta(c, bundle, "ds41f-1214-dflash-dense-drafter", fc_norm=fc_norm)
    tl = []
    # Dense LLM_ARCH_DFLASH borrows target output.weight via ctx_other; export token_embd.weight only.
    dt, shp, raw = frozen["token_embd.weight"]
    assert dt == "U8" and shp == [c.n_vocab, c.n_embd // QK8_0 * Q8_BLOCK_BYTES], ("token_embd.weight", dt, shp)
    tl.append(("token_embd.weight", (c.n_vocab, c.n_embd), T_Q8_0, len(raw), lambda r=raw: r))
    for n, s, kind in layer_shapes(c):
        gt = T_F32 if kind == "vec" else (T_Q8_0 if body_type == "q8_0" else T_F16)
        rows, ne0 = math.prod(s[:-1]) if len(s) > 1 else 1, s[-1]
        tl.append((n, s, gt, ggml_nbytes(ne0, rows, gt), (lambda n=n, gt=gt: _encode(weights[n](), gt))))
    write_gguf(out, meta, tl)
    return out


def _encode(w, gt) -> bytes:
    try:
        import torch
        if isinstance(w, torch.Tensor):
            w = w.detach().float().cpu().contiguous().reshape(-1)
            if gt == T_F32:
                return w.numpy().tobytes()
            if gt == T_F16:
                return w.half().view(torch.uint8).numpy().tobytes()
            b = w.view(-1, QK8_0)
            d = (b.abs().amax(1, keepdim=True) / 127.0).half()
            inv = torch.where(d.float() > 0, 1.0 / d.float(), torch.zeros_like(d.float()))
            qs = torch.round(b * inv).clamp(-127, 127).to(torch.int8)
            return torch.cat([d.view(torch.uint8), qs.view(torch.uint8)], 1).numpy().tobytes()
    except ImportError:
        pass
    w = list(w)
    if gt == T_F32:
        return struct.pack(f"<{len(w)}f", *w)
    if gt == T_F16:
        return f32_to_f16_bytes(w)
    return q8_0_quant_py(w)


def context_visible_positions(T: int, anchor: int) -> list[bool]:
    """Strict causal visibility for injected target taps: only positions strictly before anchor (< anchor).

    At inference time, id_last at position `anchor` (= n_past) has been sampled but not yet run through
    the target, so injected target features only exist for positions `< anchor` (speculative.cpp:2524).
    """
    return [pos < anchor for pos in range(T)]


def valid_anchor_positions(mask_row, block_size: int, *, strict_assistant_only=False) -> list[int]:
    """Return anchor indices `t` in [1, T - block_size) whose block slots [t, t + block_size - 1)
    contain at least one active loss_mask token. Only legacy mode permits the all-position fallback.
    """
    n_tok = len(mask_row)
    limit = n_tok - block_size
    if limit <= 1:
        return []
    span = block_size - 1
    # O(T) prefix-sum window check (handles Python lists, bytes, and torch BoolTensors identically).
    pref = [0] * (n_tok + 1)
    acc = 0
    for idx, val in enumerate(mask_row):
        if bool(val):
            acc += 1
        pref[idx + 1] = acc
    active = [t for t in range(1, limit) if (pref[t + span] - pref[t]) > 0]
    anchors = active if active or strict_assistant_only else list(range(1, limit))
    if strict_assistant_only and anchors:
        replay.validate_anchor_metadata(anchors, len(anchors), True, num_tokens=n_tok)
    return anchors


# ------------------------------------------------------------------ torch training
def _have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def train(args, c: Cfg, root: Path, out_dir: Path) -> dict:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    man = load_manifest(root)
    strict = man.get("schema") == TAPDUMP_V2 or getattr(args, "strict_v2", False)
    fc_norm = getattr(args, "fc_norm", False)
    tap_contract = validate_training_taps(man, c, fc_norm)
    tr_entries, va_entries = split_shard_entries(man["shards"], args.val_frac)
    crc32c_verified_shards = 0

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rnd = random.Random(args.seed)

    def deq(nm):
        raw = torch.frombuffer(bytearray(frozen[nm][2]), dtype=torch.uint8).view(-1, Q8_BLOCK_BYTES)
        d = raw[:, :2].contiguous().view(torch.float16).float()
        q = raw[:, 2:].contiguous().view(torch.int8).float()
        return (d * q).view(c.n_vocab, c.n_embd).to(torch.bfloat16)

    class RMS(nn.Module):
        def __init__(s, n):
            super().__init__()
            s.weight = nn.Parameter(torch.ones(n))

        def forward(s, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + c.rms_eps) * s.weight.float()).to(x.dtype)

    def rope(x, pos):  # x [..., L, H, D]; neox rotate-half
        half = c.head_dim // 2
        inv = 1.0 / (c.rope_base ** (torch.arange(0, half, device=x.device).float() / half))
        ang = pos.float()[:, None] * inv[None]
        cos, sin = ang.cos()[:, None, :].to(x.dtype), ang.sin()[:, None, :].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    class Layer(nn.Module):
        def __init__(s):
            super().__init__()
            d, q, kv = c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim
            s.attn_norm, s.ffn_norm = RMS(d), RMS(d)
            s.attn_q, s.attn_k, s.attn_v = (nn.Linear(d, q, bias=False), nn.Linear(d, kv, bias=False),
                                            nn.Linear(d, kv, bias=False))
            s.attn_output = nn.Linear(q, d, bias=False)
            s.attn_q_norm, s.attn_k_norm = RMS(c.head_dim), RMS(c.head_dim)
            s.ffn_gate, s.ffn_up, s.ffn_down = (nn.Linear(d, c.n_ff, bias=False), nn.Linear(d, c.n_ff, bias=False),
                                                nn.Linear(c.n_ff, d, bias=False))

        def forward(s, x, ctx, xpos, cpos, mask):
            L, C = x.shape[0], ctx.shape[0]
            h = s.attn_norm(x)
            q = s.attn_q_norm(s.attn_q(h).view(L, c.n_head, c.head_dim))
            kb = s.attn_k_norm(s.attn_k(h).view(L, c.n_head_kv, c.head_dim))
            vb = s.attn_v(h).view(L, c.n_head_kv, c.head_dim)
            kc = s.attn_k_norm(s.attn_k(ctx).view(C, c.n_head_kv, c.head_dim))  # ctx feats feed K/V directly
            vc = s.attn_v(ctx).view(C, c.n_head_kv, c.head_dim)
            q, kb, kc = rope(q, xpos), rope(kb, xpos), rope(kc, cpos)
            k, v = torch.cat([kc, kb], 0), torch.cat([vc, vb], 0)
            g = c.n_head // c.n_head_kv
            k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.transpose(0, 1)[None], attn_mask=mask[None, None])
            x = x + s.attn_output(o[0].transpose(0, 1).reshape(L, -1))
            h = s.ffn_norm(x)
            return x + s.ffn_down(F.silu(s.ffn_gate(h)) * s.ffn_up(h))

    class Drafter(nn.Module):
        def __init__(s):
            super().__init__()
            s.fc = nn.Linear(c.n_taps * c.n_embd, c.n_embd, bias=False)
            s.enc_norm, s.output_norm = RMS(c.n_embd), RMS(c.n_embd)
            s.layers = nn.ModuleList(Layer() for _ in range(c.n_layer))
            s.register_buffer("tok_embd", deq("token_embd.weight"), persistent=False)
            s.register_buffer("out_w", deq("output.weight"), persistent=False)

        def forward(s, tap, ids, anchors):
            """tap [T,n_taps,d]; ids [T]; anchors [N] -> hidden [N,B,d] (post output_norm)."""
            B, N, T = c.block_size, anchors.numel(), tap.shape[0]
            if fc_norm:
                ctx = s.enc_norm(s.fc(replay.segmented_rmsnorm(tap, eps=c.rms_eps)))
            else:
                ctx = s.enc_norm(s.fc(tap.reshape(T, -1)))
            blk = torch.full((N, B), c.mask_id, dtype=torch.long, device=ids.device)
            blk[:, 0] = ids[anchors]
            x = s.tok_embd[blk.reshape(-1)]
            xpos = (anchors[:, None] + torch.arange(B, device=ids.device)[None]).reshape(-1)
            cpos = torch.arange(T, device=ids.device)
            bid = torch.arange(N, device=ids.device).repeat_interleave(B)
            m_ctx = cpos[None, :] < anchors[bid][:, None]             # strict < anchor: id_last not yet in target ctx
            m_blk = bid[:, None] == bid[None, :]                      # non-causal inside own block
            mask = torch.cat([m_ctx, m_blk], 1)
            for ly in s.layers:
                x = checkpoint(ly, x, ctx, xpos, cpos, mask, use_reentrant=False) if s.training else \
                    ly(x, ctx, xpos, cpos, mask)
            return s.output_norm(x).view(N, B, -1)

    def block_loss(model, h, labels, valid, gamma):
        """h [N,B,d]; labels/valid [N,B-1] for block slots 1..B-1. Position-decayed CE; also per-slot top1."""
        N, B, d = h.shape
        hs = h[:, 1:].reshape(-1, d)
        y = labels.reshape(-1)
        nll = []

        def cross_entropy(a, b):
            return F.cross_entropy((a @ model.out_w.T).float(), b, reduction="none")

        for i in range(0, hs.shape[0], 2048):
            nll.append(checkpoint(cross_entropy, hs[i:i + 2048], y[i:i + 2048], use_reentrant=False)
                       if model.training else cross_entropy(hs[i:i + 2048], y[i:i + 2048]))
        nll = torch.cat(nll).view(N, B - 1)
        w = torch.exp(-torch.arange(B - 1, device=h.device).float() / gamma)[None] * valid.float()
        return (nll * w).sum() / w.sum().clamp(min=1e-6), (nll * valid).sum() / valid.sum().clamp(min=1), nll

    def row_metadata(value, n_seq):
        if isinstance(value, list):
            if n_seq == 1 and (not value or not isinstance(value[0], list)):
                return [value]
            if len(value) == n_seq and all(isinstance(row, list) for row in value):
                return value
        raise ValueError("manifest metadata must supply one list per sequence")

    def load_shards(entries):
        nonlocal crc32c_verified_shards
        out = []
        for entry in entries:
            path = root / entry["file"]
            data = None
            if "crc32c" in entry:
                data = path.read_bytes()
                expected = entry["crc32c"]
                if isinstance(expected, str):
                    expected = int(expected, 16)
                if type(expected) is not int or replay.crc32c(data) != expected:
                    raise ValueError(f"{path.name}: CRC32C mismatch")
                if (not getattr(args, "skip_sha", False) and "sha256" in entry
                        and hashlib.sha256(data).hexdigest() != entry["sha256"]):
                    raise ValueError(f"{path.name}: sha256 mismatch")
                crc32c_verified_shards += 1
            elif strict:
                raise ValueError(f"{path.name}: missing required crc32c")
            t = st_read(path, data=data)
            S, T = t["input_ids"][1]
            if t["tap_hidden_states"][:2] != ("BF16", [S, T, c.n_taps, c.n_embd]):
                raise ValueError(f"{path.name}: invalid tap_hidden_states dtype or shape")
            tap = torch.frombuffer(bytearray(t["tap_hidden_states"][2]), dtype=torch.bfloat16)
            mask = torch.frombuffer(bytearray(t["loss_mask"][2]), dtype=torch.uint8).view(S, T)
            if strict and not (mask <= 1).all():
                raise ValueError(f"{path.name}: loss_mask must be binary")
            assistant_mask = None
            if "assistant_start_idx" in entry:
                start = entry["assistant_start_idx"]
                if type(start) is not int or not 0 < start < T - 1:
                    raise ValueError(f"{path.name}: invalid assistant_start_idx")
                if mask[:, :start].any():
                    raise ValueError(f"{path.name}: loss_mask supervises non-assistant tokens")
                assistant_mask = [0] * start + [1] * (T - start)
            if "packed_loss_mask" in entry:
                for row, spans in zip(mask, row_metadata(entry["packed_loss_mask"], S)):
                    decoded = replay.decode_packed_loss_mask(spans, num_tokens=T, assistant_mask=assistant_mask)
                    if decoded != row.tolist():
                        raise ValueError(f"{path.name}: packed_loss_mask disagrees with shard loss_mask")
            anchor_pools = [valid_anchor_positions(row, c.block_size, strict_assistant_only=strict)
                            for row in mask.tolist()]
            fixed_anchors = "anchor_positions" in entry
            if fixed_anchors or "anchor_cap" in entry or "zero_resampling" in entry:
                rows = row_metadata(entry.get("anchor_positions"), S)
                for i, anchors in enumerate(rows):
                    replay.validate_anchor_metadata(
                        anchors, entry.get("anchor_cap"), entry.get("zero_resampling"), num_tokens=T)
                    if not set(anchors).issubset(anchor_pools[i]):
                        raise ValueError(f"{path.name}: manifest anchors violate block or loss-mask eligibility")
                anchor_pools = rows
            out.append({
                "tap": tap.view(S, T, c.n_taps, c.n_embd),
                "ids": torch.frombuffer(bytearray(t["input_ids"][2]), dtype=torch.int32).view(S, T).long(),
                "tgt": torch.frombuffer(bytearray(t["target_ids"][2]), dtype=torch.int32).view(S, T).long(),
                "msk": mask.bool(), "anchor_pools": anchor_pools, "fixed_anchors": fixed_anchors,
                "eligible_rows": [i for i, pool in enumerate(anchor_pools) if pool]})
            del t, data
        return out

    def sample(sh, si, anchors, anchor_cap):
        replay.validate_anchor_metadata(anchors, anchor_cap, True, num_tokens=sh["ids"].shape[1])
        a = torch.tensor(anchors, dtype=torch.long)
        idx = a[:, None] + torch.arange(c.block_size - 1)[None]  # target slot j predicts tgt[a+j]
        return a, sh["tgt"][si][idx], sh["msk"][si][idx]

    tr, va = load_shards(tr_entries), load_shards(va_entries)
    check_windows = strict or any("family_id" in entry or "split" in entry for entry in man["shards"])
    if check_windows:
        verify_zero_window_leakage(tr, va)
    tr = [sh for sh in tr if sh["eligible_rows"]]
    va = [sh for sh in va if sh["eligible_rows"]]
    if not tr:
        raise ValueError("no training sequences with eligible anchors")
    if args.anchors < 1:
        raise ValueError("--anchors must be positive")

    frozen = st_read(root / "frozen_head_and_embd.safetensors")
    model = Drafter().to(dev)
    dtype = torch.bfloat16
    params = [p for p in model.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    def sched(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (
            1 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))

    ck = out_dir / "ckpt.pt"
    step = 0
    if args.resume and ck.exists():
        st = torch.load(ck, map_location=dev)
        if st.get("fc_norm", False) is not fc_norm:
            raise ValueError("checkpoint fc_norm disagrees with trainer fc_norm")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        rnd.setstate(st["rng"])
        print(f"resumed at step {step}", flush=True)

    def evaluate():
        model.eval()
        tot_nll = n = 0.0
        acc_len = nb = 0.0
        with torch.no_grad(), torch.autocast(dev, dtype=dtype):
            for sh in va:
                for si in sh["eligible_rows"]:
                    pool = sh["anchor_pools"][si]
                    anchors = pool if sh["fixed_anchors"] else pool[::max(1, len(pool) // 8)][:8]
                    a, lab, val = sample(sh, si, anchors, len(pool) if sh["fixed_anchors"] else 8)
                    h = model(sh["tap"][si].to(dev), sh["ids"][si].to(dev), a.to(dev))
                    _, nll_m, _nll = block_loss(model, h, lab.to(dev), val.to(dev), 1e9)
                    tot_nll += float(nll_m)
                    n += 1
                    pred = (h[:, 1:].reshape(-1, c.n_embd) @ model.out_w.T).argmax(-1).view(len(anchors), -1)
                    ok = (pred == lab.to(dev)) & val.to(dev)
                    acc_len += float(ok.long().cumprod(1).sum(1).float().mean())
                    nb += 1
        model.train()
        return {"val_nll": tot_nll / max(n, 1), "val_accept_len": acc_len / max(nb, 1)}

    model.train()
    bad, log = 0, []
    best_val = None
    best_state = None
    val_history = []
    no_improve = 0
    while step < args.steps:
        sh = tr[rnd.randrange(len(tr))]
        si = rnd.choice(sh["eligible_rows"])
        pool = sh["anchor_pools"][si]
        anchors = pool if sh["fixed_anchors"] else sorted(rnd.sample(pool, min(args.anchors, len(pool))))
        a, lab, val = sample(sh, si, anchors, len(pool) if sh["fixed_anchors"] else args.anchors)
        for g_ in opt.param_groups:
            g_["lr"] = args.lr * sched(step)
        with torch.autocast(dev, dtype=dtype):
            h = model(sh["tap"][si].to(dev), sh["ids"][si].to(dev), a.to(dev))
            loss, raw, _ = block_loss(model, h, lab.to(dev), val.to(dev), args.pos_gamma)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            if bad > args.max_bad:
                raise RuntimeError("NaN guard: too many non-finite losses")
            step += 1
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        if not torch.isfinite(gn):
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad > args.max_bad:
                raise RuntimeError("NaN guard: too many non-finite grads")
            step += 1
            continue
        bad = 0
        opt.step()
        step += 1
        if step % args.log_every == 0 or step == args.steps:
            log.append({"step": step, "loss": float(loss), "nll": float(raw), "gnorm": float(gn)})
            print(json.dumps(log[-1]), flush=True)
        if (va or not strict) and args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            ev = evaluate()
            ev["step"] = step
            val_history.append(ev)
            print(json.dumps({"eval": ev}), flush=True)
            if best_val is None or ev["val_nll"] < best_val["val_nll"]:
                best_val = dict(ev)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if args.patience > 0 and no_improve >= args.patience and step >= args.warmup:
                print(json.dumps({"early_stop_step": step, "best_val": best_val}), flush=True)
                break
        if step % args.save_every == 0 or step == args.steps:
            tmp = str(ck) + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "rng": rnd.getstate(), "fc_norm": fc_norm}, tmp)
            os.replace(tmp, ck)
    if best_state is not None:
        model.load_state_dict(best_state)
        res = dict(best_val)
        res["selected_best_step"] = best_val["step"]
    else:
        res = evaluate()
    res["steps"] = step
    res["val_history"] = val_history
    res["log"] = log
    state = {n_: p for n_, p in model.state_dict().items()}
    # Python module names -> GGUF names
    gm = {"fc.weight": "fc.weight", "enc_norm.weight": "enc.output_norm.weight", "output_norm.weight": "output_norm.weight"}
    weights = {}
    for k, v in state.items():
        if k.startswith("layers."):
            _, i, rest = k.split(".", 2)
            weights[f"blk.{i}.{rest}"] = (lambda v=v: v)
        elif k in gm:
            weights[gm[k]] = (lambda v=v: v)
    return {"weights": weights, "metrics": res, "contract": {
        "schema": man.get("schema"), "crc32c_verified_shards": crc32c_verified_shards,
        "zero_window_leak_verified": check_windows, "strict_assistant_only": strict,
        "tap_contract": tap_contract}}


# ------------------------------------------------------------------ driver
def run(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        c = tiny_cfg()
        root = out_dir / "synthetic_dump"
        make_synthetic_dump(root, c)
    else:
        c = Cfg(block_size=args.block_size)
        root = Path(args.dump_dir)
    man = load_manifest(root)
    strict = man.get("schema") == TAPDUMP_V2 or args.strict_v2
    tap_contract = validate_training_taps(man, c, args.fc_norm)
    if strict:
        for entry in man["shards"]:
            if "crc32c" not in entry:
                raise ValueError(f"{entry['file']}: missing required crc32c")
    training = _have_torch() and (not args.dry_run or args.dry_train)
    if not training and (strict or any("crc32c" in entry or "packed_loss_mask" in entry
                                       for entry in man["shards"])):
        raise RuntimeError("replay verification requires training with torch")
    errs = validate_dump(root, c, check_sha=not args.skip_sha, defer_crc_shards=training)
    if errs:
        print("DUMP INVALID:", *errs, sep="\n  ")
        return 2
    b = param_budget(c)
    print("budget", json.dumps(b), flush=True)
    summary = {"budget": b, "cfg": asdict(c), "trained": False, "schema": man.get("schema"),
               "crc32c_verified_shards": 0, "zero_window_leak_verified": False,
               "strict_assistant_only": strict, "tap_contract": tap_contract}
    if training:
        if args.dry_run:
            args.steps, args.warmup, args.anchors, args.log_every, args.save_every = 3, 1, 2, 1, 3
        r = train(args, c, root, out_dir)
        weights, summary["metrics"], summary["trained"] = r["weights"], r["metrics"], True
        summary.update(r["contract"])
    else:
        rnd = random.Random(1)
        def _pseudo(shape, kind):
            return lambda: [rnd.gauss(0, 0.02) if kind == "mat" else 1.0 for _ in range(math.prod(shape))]

        weights = {n: _pseudo(s, k) for n, s, k in layer_shapes(c)}
        summary["note"] = "torch unavailable or dry-run: GGUF written from stdlib pseudo-random weights (layout test only)"
    gg = out_dir / ("ds41f_dflash2_drafter_" + args.gguf_type + ".gguf")
    export_gguf(gg, c, weights, root, args.gguf_type, fc_norm=bool(args.fc_norm))
    verr = verify_ds41f_dflash_gguf(gg, c, fc_norm=bool(args.fc_norm))
    summary["gguf"] = str(gg)
    summary["gguf_bytes"] = gg.stat().st_size
    summary["verify"] = "PASS" if not verr else verr
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("VERIFY", "PASS" if not verr else "FAIL " + "; ".join(verr), flush=True)
    return 0 if not verr else 3


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dump-dir", default="/content/ds41f_tapdump")
    p.add_argument("--out-dir", default="/content/ds41f_dflash2_out")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dry-train", action="store_true", help="with --dry-run and torch: run 3 real steps")
    p.add_argument("--verify-only", default=None, help="verify an existing GGUF and exit")
    p.add_argument("--gguf-type", choices=["q8_0", "f16"], default="q8_0")
    p.add_argument("--block-size", type=int, default=8, choices=[8, 16])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--anchors", type=int, default=64)
    p.add_argument("--pos-gamma", type=float, default=7.0)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=6, help="early-stop after N non-improving evals (0=off)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-bad", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-sha", action="store_true")
    p.add_argument("--strict-v2", action="store_true", help="enforce v2 replay checks regardless of manifest schema")
    p.add_argument("--fc-norm", action="store_true", help="normalize each tap segment before projection")
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.verify_only:
        e = verify_ds41f_dflash_gguf(a.verify_only, Cfg(block_size=a.block_size))
        print("PASS" if not e else "FAIL\n  " + "\n  ".join(e))
        return 0 if not e else 3
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
