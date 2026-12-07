"""Zero-GPU model and layer-motif coverage classifier (G0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import self_hash
from .gguf_reader import load_model_spec, to_g0_model

SCHEMA = "epyc.runbook.g0_classify.v1"
MOTIFS = ("dense_attn", "gqa", "mla", "sparse_qsa", "gdn", "ssm", "hyper_connections", "moe",
          "dense_ffn", "lightning_indexer", "mtp")
SHAPE_KEYS = ("D", "H", "H_kv", "head_dim")
OP_MOTIFS = {"GATED_DELTA_NET": "gdn", "MUL_MAT_ID": "moe", "SSM_CONV": "ssm",
             "SSM_SCAN": "ssm", "LIGHTNING_INDEXER": "lightning_indexer"}

def _peer(motifs: str, quants: str, d: int, h: int, h_kv: int, head_dim: int) -> dict:
    return {"motifs": motifs.split(), "quants": quants.split(),
            "shape": dict(zip(SHAPE_KEYS, (d, h, h_kv, head_dim)))}


# Shapes read from GGUF headers. Override with --peers.
DEFAULT_PEERS = {
    "Qwen3.6-35B-A3B": _peer("gdn gqa moe mtp", "Q8_0", 2048, 16, 2, 256),
    "Qwen4-35B-A3B": _peer("gdn sparse_qsa hyper_connections moe mtp", "Q8_0",
                           2048, 16, 2, 256),
    "Qwen3.8-27B": _peer("gdn gqa dense_ffn", "Q8_0", 5120, 24, 4, 256),
    "Q38FN-125B": _peer("gdn sparse_qsa hyper_connections moe mtp", "IQ4_XS",
                        2560, 24, 2, 256),
    "DS41F": _peer("mla lightning_indexer hyper_connections moe mtp", "MXFP4 Q8_0",
                   5120, 64, 1, 512),
    "Ink2": _peer("gqa moe", "IQ3_S", 2304, 24, 8, 128),
}


def _shape_match(model: dict, peer: dict) -> bool:
    """True only if every shape key and the quant set are known on both sides and equal."""
    ps, ms = peer.get("shape", {}), model.get("shape", {})
    if any(ps.get(k) is None or ps.get(k) != ms.get(k) for k in SHAPE_KEYS):
        return False
    return bool(peer.get("quants")) and set(model.get("quants", [])) <= set(peer["quants"])


def classify(model: dict, ops: list[str] | None = None, peers: dict | None = None,
             targeted_levers: list[str] | None = None) -> dict:
    peers = DEFAULT_PEERS if peers is None else peers
    motifs = list(model.get("layer_types", []))
    motifs += [OP_MOTIFS[o] for o in ops or [] if o in OP_MOTIFS]
    motifs = list(dict.fromkeys(motifs))
    if not motifs:
        raise ValueError("no layer motifs detected")

    def rank(name: str) -> tuple:
        p = peers[name]
        ms, ps = model.get("shape", {}), p.get("shape", {})
        return (len(set(motifs) & set(p["motifs"])), name == model.get("name"),
                sum(ms.get(k) is not None and ms.get(k) == ps.get(k) for k in SHAPE_KEYS),
                -len(set(p["motifs"]) - set(motifs)))

    best = max(peers, key=rank) if peers else None
    rows = []
    for motif in motifs:
        having = [n for n, p in peers.items() if motif in p["motifs"]] if motif in MOTIFS else []
        if not having:
            status = "NOVEL_LAYER"
        elif any(_shape_match(model, peers[n]) for n in having):
            status = "COVERED_GENERIC"
        else:
            status = "COVERED_SHAPE_MISMATCH"
        rows.append({"motif": motif, "status": status, "peers": having})
    novel = any(r["status"] == "NOVEL_LAYER" for r in rows)
    deep = bool({str(x).upper() for x in targeted_levers or []} & {"G7", "C5"})
    return self_hash({
        "schema": SCHEMA, "model": model.get("name"), "arch": model.get("arch"),
        "motifs": rows, "best_peer": None if novel else best,
        "target_tier": "NOVEL_CUDA_PRIOR" if novel or best is None else "PRIMARY_PEER",
        "g4a_depth_policy": {"depths": ["d32k"] + (["d128k"] if deep else []),
                             "max_fit_mandatory": deep},
        "unmapped_ops": sorted(set(ops or []) - set(OP_MOTIFS)),
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", type=Path)
    src.add_argument("--gguf", type=Path, help="GGUF file (first shard if split)")
    ap.add_argument("--ops", type=Path, help="JSON list of cgraph op names")
    ap.add_argument("--peers", type=Path)
    ap.add_argument("--levers", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    def load(p):
        return json.loads(p.read_text()) if p else None

    model = to_g0_model(load_model_spec(a.gguf)) if a.gguf else load(a.model)
    text = json.dumps(classify(model, load(a.ops), load(a.peers), a.levers), indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
