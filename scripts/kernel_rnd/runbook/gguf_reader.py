"""Stdlib-only GGUF v2/v3 header reader (KV + tensor info; weights are never read)."""

from __future__ import annotations

import math
import mmap
import re
import struct
from pathlib import Path

# ggml type id -> (name, block bytes, block elements)
GGML_TYPES = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256), 17: ("IQ2_XS", 74, 256), 18: ("IQ3_XXS", 98, 256),
    19: ("IQ1_S", 50, 256), 20: ("IQ4_NL", 18, 32), 21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1), 25: ("I16", 2, 1),
    26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1), 29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
}
FLOAT_TYPES = {"F32", "F16", "BF16", "F64"}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
            10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_U32, _U64 = struct.Struct("<I"), struct.Struct("<Q")
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _read_header(path: Path) -> tuple[dict, list[tuple[str, list[int], int]]]:
    """KV and tensor infos of one file. Arrays under `tokenizer.` are skipped."""
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        pos = 0

        def take(st):
            nonlocal pos
            value = st.unpack_from(buf, pos)[0]
            pos += st.size
            return value

        def string():
            nonlocal pos
            n = take(_U64)
            if pos + n > len(buf):
                raise ValueError("truncated GGUF string")
            out = buf[pos:pos + n].decode("utf-8", "replace")
            pos += n
            return out

        def value(kind, keep):
            nonlocal pos
            if kind == _STRING:
                return string()
            if kind == _ARRAY:
                inner, n = take(_U32), take(_U64)
                if not keep:
                    if inner == _STRING:
                        unpack, p = _U64.unpack_from, pos
                        for _ in range(n):
                            p += 8 + unpack(buf, p)[0]
                        pos = p
                    else:
                        pos += n * struct.calcsize("<" + _SCALARS[inner])
                    return None
                return [value(inner, keep) for _ in range(n)]
            return take(struct.Struct("<" + _SCALARS[kind]))

        try:
            if buf[:4] != b"GGUF":
                raise ValueError(f"not a GGUF file: {path}")
            pos = 4
            version = take(_U32)
            if version not in (2, 3):
                raise ValueError(f"unsupported GGUF version {version}")
            n_tensors, n_kv = take(_U64), take(_U64)
            kv = {}
            for _ in range(n_kv):
                key = string()
                kv[key] = value(take(_U32), not key.startswith("tokenizer."))
            tensors = []
            for _ in range(n_tensors):
                name = string()
                dims = [take(_U64) for _ in range(take(_U32))]
                ttype = take(_U32)
                take(_U64)  # data offset
                tensors.append((name, dims, ttype))
        except (struct.error, KeyError) as exc:
            raise ValueError(f"malformed GGUF header: {path}: {exc!r}") from None
    return kv, tensors


def read_gguf(path: Path | str) -> tuple[dict, list]:
    """Header of a model; for a split GGUF, every sibling shard's tensor table is merged."""
    path = Path(path)
    kv, tensors = _read_header(path)
    count = kv.get("split.count", 1)
    if count > 1:
        match = _SHARD.search(path.name)
        if not match or kv.get("split.no") != 0:
            raise ValueError("pass the first shard (-00001-of-NNNNN) of a split GGUF")
        for i in range(2, count + 1):
            name = _SHARD.sub(f"-{i:05d}-of-{count:05d}.gguf", path.name)
            tensors += _read_header(path.with_name(name))[1]
        if len(tensors) != kv.get("split.tensors.count", len(tensors)):
            raise ValueError("split tensor count mismatch")
    return kv, tensors


def _tensor_bytes(dims: list[int], ttype: int) -> float:
    if ttype not in GGML_TYPES:
        raise ValueError(f"unknown ggml tensor type {ttype}")
    _, size, block = GGML_TYPES[ttype]
    return math.prod(dims) * size / block


def load_model_spec(path: Path | str) -> dict:
    """Normalized model_spec. Motifs come from tensor names and arch KV keys only."""
    kv, tensors = read_gguf(path)
    arch = kv["general.architecture"]

    def get(key, default=None):
        v = kv.get(f"{arch}.{key}", default)
        return max(v) if isinstance(v, list) else v

    layers: dict[int, list] = {}
    global_t = []
    for name, dims, ttype in tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if m:
            layers.setdefault(int(m[1]), []).append((m[2], dims, ttype))
        else:
            global_t.append((name, dims, ttype))
    if not layers:
        raise ValueError("no blk.* tensors in GGUF")
    mtp_layers = {i for i, ts in layers.items()
                  if any(n.startswith(("nextn.", "mtp.")) for n, _, _ in ts)}
    main = {i: ts for i, ts in layers.items() if i not in mtp_layers}

    hidden, n_heads = get("embedding_length"), get("attention.head_count")
    n_kv = get("attention.head_count_kv", n_heads)
    head_dim = get("attention.key_length") or (hidden // n_heads if n_heads else None)
    motifs: dict[str, None] = {}
    n_attn = n_rec = n_moe = 0
    dense = moe = 0.0
    expert_elems, expert_types, quants = 0, set(), set()
    for ts in main.values():
        names = [n for n, _, _ in ts]
        rec = any(n.startswith(("ssm_", "gdn")) for n in names)
        sparse = any(n.startswith(("indexer.", "idx_", "qsa")) for n in names)
        mla = any(n.startswith(("attn_k_a", "attn_kv_a")) for n in names)
        attn = mla or any(n.startswith(("attn_q.", "attn_k.")) for n in names) or (
            not rec and any(n.startswith("attn_qkv") for n in names))
        n_rec += rec
        n_attn += attn
        if rec:
            gated = any(n.startswith(("gdn", "ssm_beta")) for n in names)
            motifs["gdn" if gated else "ssm"] = None
        if sparse:
            motifs["sparse_qsa"] = None
        elif attn:
            motifs["mla" if mla else "gqa" if n_kv < n_heads else "dense_attn"] = None
        if any(n.startswith("hc_") for n in names):
            motifs["hyper_connections"] = None
        if any("_exps" in n for n in names):
            motifs["moe"] = None
            n_moe += 1
        elif any(n.startswith("ffn_up.") for n in names):
            motifs["dense_ffn"] = None
    if kv.get(f"{arch}.hyper_connection.count"):
        motifs["hyper_connections"] = None
    if mtp_layers or get("nextn_predict_layers"):
        motifs["mtp"] = None

    tied = not any(n == "output.weight" for n, _, _ in global_t)
    step_tensors = [t for ts in main.values() for t in ts]
    step_tensors += [t for t in global_t
                     if "token_embd" not in t[0] or (tied and t[0] == "token_embd.weight")]
    for name, dims, ttype in step_tensors:
        nbytes = _tensor_bytes(dims, ttype)
        if "_exps" in name:
            moe += nbytes
            expert_elems += math.prod(dims)
            expert_types.add(GGML_TYPES[ttype][0])
        else:
            dense += nbytes
        if len(dims) > 1 and GGML_TYPES[ttype][0] not in FLOAT_TYPES:
            quants.add(GGML_TYPES[ttype][0])
    if len(expert_types) > 1:
        raise ValueError(f"mixed expert quants unsupported: {sorted(expert_types)}")
    n_experts = get("expert_count") or 0
    inner, state = get("ssm.inner_size", 0), get("ssm.state_size", 0)
    return {
        "model_name": kv.get("general.name"), "arch": arch, "n_layers": len(main),
        "n_mtp_layers": len(mtp_layers), "hidden_size": hidden, "n_heads": n_heads,
        "n_kv_heads": n_kv, "head_dim": head_dim, "n_experts": n_experts,
        "active_experts_per_tok": get("expert_used_count") or 0,
        "quants": sorted(quants), "motifs": list(motifs), "n_attn_layers": n_attn,
        "n_recurrent_layers": n_rec, "n_moe_layers": n_moe,
        "approx_dense_weight_bytes": dense, "approx_moe_expert_bytes": moe,
        "expert_params_per_layer": expert_elems / n_experts / n_moe if n_moe else 0,
        "expert_quant": next(iter(expert_types), None),
        "sparse_kv_topk": get("attention.indexer.top_k") if "sparse_qsa" in motifs else None,
        "recurrent_state_elems": inner * state,
    }


def to_g0_model(spec: dict) -> dict:
    return {"name": spec["model_name"], "arch": spec["arch"], "layer_types": spec["motifs"],
            "quants": spec["quants"],
            "shape": {"D": spec["hidden_size"], "H": spec["n_heads"],
                      "H_kv": spec["n_kv_heads"], "head_dim": spec["head_dim"]}}


def to_m_step_spec(spec: dict) -> dict:
    out = {"dense_weight_bytes": spec["approx_dense_weight_bytes"],
           "n_attn_layers": spec["n_attn_layers"], "n_head_kv": spec["n_kv_heads"],
           "head_dim": spec["head_dim"], "n_layers": spec["n_layers"],
           "hidden_dim": spec["hidden_size"],
           "n_recurrent_layers": spec["n_recurrent_layers"],
           "recurrent_state_elems": spec["recurrent_state_elems"]}
    if spec["n_moe_layers"]:
        out.update(n_experts=spec["n_experts"], n_moe_layers=spec["n_moe_layers"],
                   active_experts_per_tok=spec["active_experts_per_tok"],
                   expert_params=spec["expert_params_per_layer"],
                   expert_quant=spec["expert_quant"])
    if spec["sparse_kv_topk"]:
        # Indexer scan bytes over the full context are not modelled.
        out["sparse_kv_topk"] = spec["sparse_kv_topk"]
    return out
