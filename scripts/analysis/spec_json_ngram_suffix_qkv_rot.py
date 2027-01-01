#!/usr/bin/env python3
"""SPEC-JSON-NGRAM-SUFFIX-AND-QKV-ROT-1: offline zero-GPU simulator + rotation audit.

TRACE PROVENANCE: no archived coding-agent tool-call transcripts are assumed; the
default is a deterministic synthetic generator (trace_provenance=synthetic_deterministic).
Receipt gates are M3 runtime-port gates only; nothing here mutates serving.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

MIB = 1 << 20
CAP_BYTES = 16 * MIB
SLOT_BYTES_TAGGED = 8  # 4B continuation + 4B tag (#33856: 4M slots = 32 MiB)
PAGE = 4096
MASK = (1 << 64) - 1
OUT = "data/spec_json_ngram_suffix_qkv_rot_20270101/receipt.json"


# ---- JSON escape normalization -------------------------------------------------
def json_escape(text: str) -> str:
    return json.dumps(text, ensure_ascii=True)[1:-1]


def json_unescape(esc: str) -> str:
    return json.loads('"' + esc + '"')


_TOK = re.compile(r"\\u[0-9a-fA-F]{4}|\\.|\w+|\s|.", re.S)


def tokenize_escaped(esc: str) -> list[str]:
    """Tokens of the escaped stream; an escape sequence is one atomic token."""
    return _TOK.findall(esc)


def normalize_tokens(toks: list[str]) -> list[str]:
    """Shadow normalization: map escape tokens to canonical text-space form."""
    out = []
    for t in toks:
        out.append(json_unescape(t) if t.startswith("\\") and len(t) > 1 else t)
    return out


# ---- hashing / tagged table ----------------------------------------------------
def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def tok_id(t: str) -> int:
    h = 0x14650fb0739d0383
    for b in t.encode():
        h = ((h ^ b) * 0x100000001b3) & MASK
    return h


def ctx_hash(ctx: list[str]) -> int:
    h = 0
    for t in ctx:
        h = splitmix64(h ^ tok_id(t))
    return h


class ShadowTable:
    """Lazy tagged ngram-mod table with hard byte cap (<=16 MiB per slot)."""

    def __init__(self, cap_bytes: int = CAP_BYTES, tagged: bool = True, slot_id: int = 0, n: int = 3):
        if cap_bytes > CAP_BYTES:
            raise ValueError("per-slot cap exceeds 16 MiB")
        self.tagged, self.slot_id, self.n = tagged, slot_id, n
        self.bytes_per = SLOT_BYTES_TAGGED if tagged else 4
        self.n_slots = cap_bytes // self.bytes_per
        self.cap_bytes = cap_bytes
        self.entries: dict[int, tuple[str, int]] = {}
        self.pages: set[int] = set()
        self.foreign_rejects = 0

    def _idx_tag(self, ctx: list[str], slot_id: int):
        h = ctx_hash(ctx)
        return h % self.n_slots, (splitmix64(h ^ splitmix64(slot_id + 1)) >> 32) & 0xFFFFFFFF

    def insert(self, ctx: list[str], nxt: str, slot_id: int | None = None) -> None:
        i, tag = self._idx_tag(ctx, self.slot_id if slot_id is None else slot_id)
        self.entries[i] = (nxt, tag)
        self.pages.add(i * self.bytes_per // PAGE)

    def lookup(self, ctx: list[str]) -> str | None:
        i, tag = self._idx_tag(ctx, self.slot_id)
        e = self.entries.get(i)
        if e is None:
            return None
        if self.tagged and e[1] != tag:
            self.foreign_rejects += 1
            return None
        return e[0]

    def resident_bytes(self) -> int:
        return min(self.cap_bytes, len(self.pages) * PAGE)


def multi_slot_cap(n_slots: int) -> int:
    return n_slots * CAP_BYTES


# ---- suffix matching -----------------------------------------------------------
def positional_suffix(hist: list[str], k: int = 3, max_draft: int = 8, min_len: int = 2) -> list[str]:
    """Adaptive positional suffix: longest suffix (<=k) match, most recent occurrence."""
    for L in range(min(k, len(hist) - 1), min_len - 1, -1):
        suf = hist[-L:]
        for p in range(len(hist) - L - 1, -1, -1):
            if hist[p:p + L] == suf:
                return hist[p + L:p + L + max_draft]
    return []


def shadow_index_draft(esc_hist: list[str], **kw) -> list[str]:
    """A: match in escaped-token shadow index (no re-escape needed)."""
    return positional_suffix(esc_hist, **kw)


def text_space_draft(esc_hist: list[str], **kw) -> list[str]:
    """B: match in normalized text space, then re-escape the draft."""
    norm = normalize_tokens(esc_hist)
    d = positional_suffix(norm, **kw)
    return [json_escape(t) if t in ('"', "\\", "\n", "\t", "\r") else t for t in d]


# ---- traces --------------------------------------------------------------------
def gen_traces(n: int = 24, seed: int = 20270101) -> list[str]:
    rng = random.Random(seed)
    files = ["src/app.py", "tests/test_core.py", "lib/util.ts", "cfg/énv.json"]
    snippet = ['def f(x):\n    return "a\\b" + str(x)\n', 'print("done")\t# ✓\n']
    traces = []
    for _ in range(n):
        calls = []
        for _ in range(rng.randint(8, 14)):
            f = rng.choice(files)
            body = rng.choice(snippet) * rng.randint(1, 3)
            calls.append(json.dumps({"tool": rng.choice(["edit", "write", "read"]),
                                     "path": f, "content": body}, ensure_ascii=True))
        traces.append("\n".join(calls))
    return traces


def load_traces(root: Path) -> tuple[list[str], str]:
    cands = sorted(Path(root).glob("data/**/*toolcall*trace*.jsonl"))[:1]
    if cands:
        lines = [x for x in cands[0].read_text().splitlines() if x.strip()]
        return ["\n".join(lines[i:i + 10]) for i in range(0, len(lines), 10)], f"archived:{cands[0]}"
    return gen_traces(), "synthetic_deterministic"


def simulate(traces: list[str], n: int = 3, max_draft: int = 8) -> dict:
    agg = {k: {"drafted": 0, "accepted": 0} for k in
           ("ngram_untagged", "ngram_tagged", "suffix_shadow_A", "suffix_text_B")}
    tagged = ShadowTable(CAP_BYTES, tagged=True, n=n)
    max_res = 0
    for ti, tr in enumerate(traces):
        toks = tokenize_escaped(tr)
        ut = ShadowTable(CAP_BYTES // 4096, tagged=False, n=n)  # tiny => collisions
        tt = ShadowTable(CAP_BYTES // 4096, tagged=True, n=n)
        for i in range(n, len(toks) - 1):
            ctx = toks[i - n:i]
            for tab, key in ((ut, "ngram_untagged"), (tt, "ngram_tagged")):
                d = tab.lookup(ctx)
                if d is not None:
                    agg[key]["drafted"] += 1
                    agg[key]["accepted"] += d == toks[i]
            ut.insert(ctx, toks[i])
            tt.insert(ctx, toks[i])
            tagged.insert(ctx, toks[i], slot_id=ti)
            if i % 4 == 0:
                for fn, key in ((shadow_index_draft, "suffix_shadow_A"), (text_space_draft, "suffix_text_B")):
                    d = fn(toks[:i], max_draft=max_draft)
                    agg[key]["drafted"] += len(d)
                    acc = 0
                    for a, b in zip(d, toks[i:i + max_draft]):
                        if a != b:
                            break
                        acc += 1
                    agg[key]["accepted"] += acc
        max_res = max(max_res, tagged.resident_bytes())
    for v in agg.values():
        v["accept_rate"] = v["accepted"] / v["drafted"] if v["drafted"] else 0.0
    return {"policies": agg, "resident_bytes_max": max_res,
            "per_slot_cap_bytes": CAP_BYTES, "cap_ok": max_res <= CAP_BYTES,
            "multi_slot_cap_bytes": {str(s): multi_slot_cap(s) for s in (1, 4, 8)}}


def composition_headroom(rate: float, base_al: float = 3.2, mtp_tau: float = 0.6, n: int = 8) -> dict:
    """Additive-gain estimate: ngram only fires on tokens the draft model would miss."""
    miss = 1.0 - mtp_tau
    extra = rate * miss * min(n, 4) * 0.5  # conservative 50% overlap haircut
    return {"base_al": base_al, "est_extra_tokens_per_round": round(extra, 4),
            "est_al": round(base_al + extra, 4), "note": "analytic estimate, not measured"}


# ---- rotation audit ------------------------------------------------------------
def hadamard(v: list[float]) -> list[float]:
    v = list(v)
    h, n = 1, len(v)
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a, b = v[j], v[j + h]
                v[j], v[j + h] = a + b, a - b
        h *= 2
    s = 1 / math.sqrt(n)
    return [x * s for x in v]


def quant(v: list[float], fmt: str) -> list[float]:
    qmax = {"q8_0": 127, "q4_0": 7}[fmt]
    amax = max(abs(x) for x in v) or 1.0
    d = amax / qmax
    lo, hi = (-qmax - 1, qmax) if fmt == "q4_0" else (-qmax, qmax)
    return [max(lo, min(hi, round(x / d))) * d for x in v]


def rope(v: list[float], pos: int, theta: float = 10000.0) -> list[float]:
    out, n = list(v), len(v)
    for i in range(0, n, 2):
        a = pos * theta ** (-i / n)
        c, s = math.cos(a), math.sin(a)
        out[i], out[i + 1] = v[i] * c - v[i + 1] * s, v[i] * s + v[i + 1] * c
    return out


def rel_err(a: list[float], b: list[float]) -> float:
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return num / (math.sqrt(sum(y * y for y in b)) or 1.0)


def rotation_case(fmt: str, draft_inverts_hadamard: bool, draft_pos_offset: int = 0,
                  seed: int = 7, dim: int = 32, pos: int = 100) -> dict:
    rng = random.Random(seed)
    k = [rng.gauss(0, 1) for _ in range(dim)]
    k[3] *= 8  # outlier: the reason for Hadamard before quant
    stored = quant(hadamard(rope(k, pos)), fmt)  # target: rope, H, quantize
    read = hadamard(stored) if draft_inverts_hadamard else stored  # H is self-inverse (orthonormal)
    ref = rope(k, pos)
    got = read if draft_pos_offset == 0 else rope(rope(read, -pos), pos + draft_pos_offset)
    e = rel_err(got, ref)
    return {"fmt": fmt, "draft_inverts_hadamard": draft_inverts_hadamard,
            "draft_pos_offset": draft_pos_offset, "rel_err": round(e, 6),
            "consistent": e < (0.02 if fmt == "q8_0" else 0.2)}


def static_inspect(repo: Path) -> dict:
    if not repo.exists():
        return {"repo": str(repo), "available": False,
                "finding": "llama.cpp checkout absent; static inspection of self_k_rot_swa / "
                           "llama_dfly_inputs not possible; rely on intake notes (#36345 "
                           "rotates Q/K pre-store and inverse-rotates on draft get_rows)"}
    hits = []
    for p in list(repo.rglob("llama-graph.cpp"))[:3] + list(repo.rglob("llama-context.cpp"))[:3]:
        for n, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if "self_k_rot" in line or "dfly_inputs" in line:
                hits.append(f"{p.name}:{n}:{line.strip()[:100]}")
    return {"repo": str(repo), "available": True, "hits": hits[:20],
            "finding": "k_rot references found" if hits else "no k_rot/dfly_inputs references"}


def rotation_audit(repo: Path) -> dict:
    cases = [rotation_case(f, inv, off) for f in ("q8_0", "q4_0")
             for inv in (True, False) for off in (0, 1)]
    aligned = all(c["consistent"] for c in cases if c["draft_inverts_hadamard"] and c["draft_pos_offset"] == 0)
    mism = all(not c["consistent"] for c in cases if not c["draft_inverts_hadamard"] or c["draft_pos_offset"])
    return {"cases": cases, "aligned_parity_ok": aligned, "mismatch_detected": mism,
            "static": static_inspect(repo)}


# ---- gates ---------------------------------------------------------------------
def gates(sim: dict, rot: dict) -> dict:
    p = sim["policies"]
    tag_gain = p["ngram_tagged"]["accept_rate"] - p["ngram_untagged"]["accept_rate"]
    a, b = p["suffix_shadow_A"]["accept_rate"], p["suffix_text_B"]["accept_rate"]
    ngram = "GO" if sim["cap_ok"] and tag_gain >= 0 else "DROP"
    suffix = "GO" if max(a, b) > 0.3 else "HOLD"
    rotg = "GO" if rot["aligned_parity_ok"] and rot["mismatch_detected"] else "DROP"
    if not rot["static"]["available"]:
        rotg = "HOLD"  # cannot confirm fork graph builders without source
    return {"M3_ngram_mod_tagged_16MiB": ngram, "M3_suffix_drafting": suffix,
            "M3_qkv_rotation_consistency": rotg,
            "suffix_winner": "shadow_A" if a >= b else "text_B",
            "tag_accept_gain": round(tag_gain, 4)}


def build_receipt(root: Path, repo: Path) -> dict:
    traces, prov = load_traces(root)
    sim = simulate(traces)
    rot = rotation_audit(repo)
    best = max(sim["policies"]["suffix_shadow_A"]["accept_rate"], sim["policies"]["suffix_text_B"]["accept_rate"])
    return {"schema": "epyc.receipt.spec_json_ngram_suffix_qkv_rot.v1", "id": "SPEC-JSON-NGRAM-SUFFIX-AND-QKV-ROT-1",
            "trace_provenance": prov, "n_traces": len(traces), "simulation": sim,
            "composition_headroom": composition_headroom(best), "rotation_audit": rot,
            "gates": gates(sim, rot), "zero_gpu": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--llama-cpp", default="/workspace/repos/llama.cpp")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    r = build_receipt(Path(a.root), Path(a.llama_cpp))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
    print(json.dumps(r["gates"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
