#!/usr/bin/env python3
"""EXL3-SAGE-KHIST-FIXTURE-1: per-tensor K histogram of the SAGE-REXL3 Qwen4-35B-A3B packs.

Range-only HTTP: index JSON + 8-byte length + JSON header per trunk shard. No shard body is
ever downloaded; the n-gram / mtp-patch sidecars are skipped.

K is self-describing: trellis shape is [k/16, n/16, 16*K] (I16), so K = shape[-1] // 16.
Codebook is encoded by the companion tensor suffix (`.mul1` or `.mcg`).
"""
import json
import re
import struct
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PACKS = {
    "4.65": "vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw",
    "3.27": "vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw",
}
REVISIONS = {"4.65": "439827025e0040aeba4bdab40dc3c1bb4892e5e2",
             "3.27": "634a808a77c81b984a513bc2d8d42b07b37dfb76"}
FAMILIES = ("shared_expert", "routed_experts", "gdn", "qsa", "mtp", "other")
SIDECAR = re.compile(r"ngram|ple|patch", re.I)
OUT = Path(__file__).resolve().parents[2] / "tests/fixtures/exl3_sage_qwen4_khist_fixture.json"


def rng(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"{url}: expected 206, got {r.status}")
        data = r.read()
    if len(data) != b - a + 1:
        raise RuntimeError(f"{url}: short range read")
    return data


def classify(name: str) -> str:
    if "mtp" in name:
        return "mtp"
    if "shared_expert" in name:
        return "shared_expert"
    if ".mlp.experts." in name:
        return "routed_experts"
    if "linear_attn" in name:
        return "gdn"
    if "self_attn" in name:
        return "qsa"
    return "other"


def read_header(url: str) -> dict:
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    return json.loads(rng(url, 8, 8 + n - 1))


def extract_pack(repo: str, rev: str) -> dict:
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    idx = json.loads(urllib.request.urlopen(
        base + "model.safetensors.index.json", timeout=120).read())
    shards = sorted({s for s in idx["weight_map"].values() if not SIDECAR.search(s)})
    tensors, other = [], defaultdict(lambda: [0, 0])
    for shard in shards:
        hdr = read_header(base + shard)
        hdr.pop("__metadata__", None)
        for name, t in hdr.items():
            nb = t["data_offsets"][1] - t["data_offsets"][0]
            if name.endswith(".trellis"):
                stem = name[: -len(".trellis")]
                cb = "mcg" if stem + ".mcg" in hdr else "mul1" if stem + ".mul1" in hdr else "unknown"
                if t["dtype"] != "I16" or len(t["shape"]) != 3 or t["shape"][-1] % 16:
                    raise RuntimeError(f"bad trellis {name}: {t}")
                tensors.append({"name": name, "shard": shard, "shape": t["shape"],
                                "K": t["shape"][-1] // 16, "codebook": cb, "bytes": nb,
                                "family": classify(name)})
            else:
                fam = "aux_" + name.rsplit(".", 1)[-1] if name.endswith((".suh", ".svh", ".mul1", ".mcg")) \
                    else "other"
                other[fam][0] += 1
                other[fam][1] += nb
    return {"repo": repo, "revision": rev, "shards": shards, "tensors": tensors,
            "non_trellis": {k: {"count": v[0], "bytes": v[1]} for k, v in sorted(other.items())}}


def summarize(pack: dict) -> dict:
    fb = {f: 0 for f in FAMILIES}
    fh = {f: Counter() for f in FAMILIES}
    fc = Counter()
    routed = defaultdict(lambda: defaultdict(dict))
    for t in pack["tensors"]:
        f = t["family"]
        fb[f] += t["bytes"]
        fh[f][str(t["K"])] += 1
        fc[f] += 1
        m = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.trellis$", t["name"])
        if m:
            routed[m.group(1)][m.group(2)][m.group(3)] = t["K"]
    per_layer = {}
    for lay, ex in routed.items():
        ks = Counter(k for e in ex.values() for k in e.values())
        per_layer[lay] = {"k_hist": dict(sorted(ks.items())),
                          "n_experts": len(ex),
                          "uniform_within_layer": len(ks) == 1,
                          "experts_with_mixed_proj_k": sum(len(set(e.values())) > 1 for e in ex.values())}
    layer_k = {ly: sorted(v["k_hist"]) for ly, v in per_layer.items()}
    return {"family_bytes": fb, "family_count": dict(fc),
            "family_k_hist": {f: dict(sorted(h.items())) for f, h in fh.items()},
            "total_k_hist": dict(sorted(Counter(str(t["K"]) for t in pack["tensors"]).items())),
            "routed_per_expert_k": {ly: {e: v for e, v in sorted(ex.items(), key=lambda x: int(x[0]))}
                                    for ly, ex in sorted(routed.items(), key=lambda x: int(x[0]))},
            "routed_layer_summary": dict(sorted(per_layer.items(), key=lambda x: int(x[0]))),
            "routed_k_varies_within_layer": any(not v["uniform_within_layer"] for v in per_layer.values()),
            "routed_k_varies_across_layers": len({tuple(v) for v in layer_k.values()}) > 1}


def main() -> None:
    out = {"schema": "exl3_sage_qwen4_khist/1", "packs": {}, "summary": {}}
    for tag, repo in PACKS.items():
        p = extract_pack(repo, REVISIONS[tag])
        out["packs"][tag] = p
        out["summary"][tag] = summarize(p)
        print(tag, len(p["tensors"]), "trellis tensors", file=sys.stderr)
    a, b = out["summary"]["4.65"], out["summary"]["3.27"]
    out["diff_4.65_minus_3.27"] = {
        f: {"bytes_4.65": a["family_bytes"][f], "bytes_3.27": b["family_bytes"][f],
            "bytes_delta": a["family_bytes"][f] - b["family_bytes"][f],
            "k_hist_4.65": a["family_k_hist"][f], "k_hist_3.27": b["family_k_hist"][f]}
        for f in FAMILIES}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
