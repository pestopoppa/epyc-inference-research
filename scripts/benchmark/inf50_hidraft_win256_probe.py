#!/usr/bin/env python3
"""INF50-HIDRAFT-AND-WIN256-PROBE-1: offline, CPU-only proxy screen.

What is measured: the TARGET's attention (captured Qwen3.8-27B Q/K/V, 16 layers) restricted to
the history tokens each drafter-context policy would keep, renormalised. This is a proxy for
what a drafter could be shown. It is NOT drafter attention and NOT token acceptance.

Causal protocol: queries are processed in draft blocks of 8. For the block starting at t0 the
history is [0, t0); each arm keeps a 2048- (or 256-) token subset of it, plus the block's own
tokens [t0, t] (identical in all arms). HiDraft page scores use only the 8 queries before t0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np

RECEIPT_ID = "INF50-HIDRAFT-AND-WIN256-PROBE-1"
BUDGET, PAGE, BLOCK, SEL_LAYER, FIRST_LAYER, TOPK = 2048, 64, 8, 31, 3, 32
LAYERS = tuple(range(3, 64, 4))
SWA_KEY = "dflash.attention.sliding_window"
MODELS = Path("/mnt/raid0/llm/models")
GGUFS = {
    "qwen38_27b": MODELS / "Qwen3.8-27B-DFlash2-Q8_0.gguf",
    "qwen4_35b_a3b": MODELS / "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
}
DUMP_ROOT = Path("/mnt/raid0/llm/tmp/lod_offline_screen_20261209")

# Pre-registered before the first run. These gate a LIVE acceptance probe, not serving work.
GATE_HIDRAFT_MASS_RATIO = 1.15  # primary HiDraft arm mass / win2048 mass
GATE_WIN256_MASS_RATIO = 0.80  # win256 mass / win2048 mass
PRIMARY = "hidraft_r512"

FREELONG_NOTE = (
    "INF50-FREELONG-DISTANCE-DIAG-1 NO-GO does not bound HiDraft: its needle depths d4k..d32k all "
    "lie outside the drafter's 2048-token window, so it compares out-of-window points with each "
    "other and has no in-window baseline. It tested decay with positional distance under a plain "
    "window; HiDraft instead selects high-attention distant pages into the same 2048 draft budget "
    "and assigns them slot positions, so it does not extrapolate positional distances."
)


# --------------------------------------------------------------------------- selection
def window_mask(t0: int, width: int) -> np.ndarray:
    m = np.zeros(t0, bool)
    m[max(t0 - width, 0):] = True
    return m


def page_mask(scores: np.ndarray, t0: int, recent: int, budget: int = BUDGET, page: int = PAGE,
              sink: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
    """Recent window plus top-scoring (or random) full pages older than it; exactly `budget` tokens.

    `scores` holds per-token attention weight over [0, t0). The window absorbs the budget
    remainder, so it is budget - n_pages*page >= recent tokens wide.
    """
    if t0 <= budget:
        return np.ones(t0, bool)
    n_pages = (budget - recent) // page
    start = t0 - (budget - n_pages * page)
    m = np.zeros(t0, bool)
    m[start:] = True
    n_cand = start // page  # only pages ending at or before the window
    cand = np.arange(n_cand)
    chosen: list[int] = []
    if sink and n_cand:
        chosen.append(0)
        cand = cand[1:]
    need = min(n_pages - len(chosen), len(cand))
    if rng is not None:
        chosen += rng.choice(cand, need, replace=False).tolist()
    else:
        ps = scores[: n_cand * page].reshape(n_cand, page).sum(1)
        chosen += cand[np.argsort(-ps[cand], kind="stable")[:need]].tolist()
    for p in chosen:
        m[p * page: (p + 1) * page] = True
    short = budget - int(m.sum())  # fewer candidate pages than slots: extend the window
    if short:
        free = np.flatnonzero(~m)
        m[free[-short:]] = True
    return m


# --------------------------------------------------------------------------- attention
def attention(q: np.ndarray, k: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Causal softmax of q (n,d) over k (L,d); query i sits at positions[i]."""
    z = (q @ k.T) / np.float32(math.sqrt(k.shape[1]))
    z[np.arange(k.shape[0])[None, :] > positions[:, None]] = -np.inf
    z -= z.max(1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(1, keepdims=True)
    return z


def restrict_metrics(p: np.ndarray, keep: np.ndarray, v: np.ndarray, out_ref: np.ndarray,
                     top: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query metrics of renormalising full attention p (n,T) onto keep (n,T)."""
    kept = np.where(keep, p, 0)
    mass = np.minimum(kept.sum(1, dtype=np.float64), 1.0)
    q = (kept / np.maximum(mass, 1e-30)[:, None]).astype(np.float32)
    kl = (p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(q, 1e-6)))).sum(1)
    out = q @ v
    rel = np.linalg.norm(out - out_ref, axis=1) / np.maximum(np.linalg.norm(out_ref, axis=1), 1e-30)
    return {
        "mass": mass,
        "neg_log_mass": -np.log(np.maximum(mass, 1e-30)),
        "kl_full_vs_restricted_floor1e-6": kl,
        "output_rel_l2": rel,
        "top32_overlap": np.take_along_axis(keep, top, 1).mean(1),
    }


def eval_blocks(length: int, nq: int) -> list[int]:
    """Block starts; the first block of queries only seeds the page scores."""
    return list(range(length - nq + BLOCK, length - BLOCK + 1, BLOCK))


def page_scores(q: np.ndarray, k: np.ndarray, t0: int, nq: int) -> np.ndarray:
    """Attention weight over [0, t0) summed over the 8 queries before t0 and all query heads."""
    length = k.shape[1]
    group = q.shape[0] // k.shape[0]
    idx0 = t0 - BLOCK - (length - nq)
    pos = np.arange(t0 - BLOCK, t0)
    total = np.zeros(t0, np.float64)
    for h in range(q.shape[0]):
        total += attention(q[h, idx0: idx0 + BLOCK], k[h // group, :t0], pos).sum(0)
    return total


def build_masks(scores_mid: list[np.ndarray], scores_first: list[np.ndarray],
                starts: list[int]) -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(20261210)
    arms: dict[str, list[np.ndarray]] = {a: [] for a in (
        "win2048", "win256", "hidraft_r512", "hidraft_r256", "hidraft_sink_r256",
        "hidraft_r512_firstlayer", "random_pages_r512")}
    for t0, sm, sf in zip(starts, scores_mid, scores_first):
        arms["win2048"].append(window_mask(t0, 2048))
        arms["win256"].append(window_mask(t0, 256))
        arms["hidraft_r512"].append(page_mask(sm, t0, 512))
        arms["hidraft_r256"].append(page_mask(sm, t0, 256))
        arms["hidraft_sink_r256"].append(page_mask(sm, t0, 256, sink=True))
        arms["hidraft_r512_firstlayer"].append(page_mask(sf, t0, 512))
        arms["random_pages_r512"].append(page_mask(sm, t0, 512, rng=rng))
    return arms


class Mean:
    def __init__(self) -> None:
        self.sum: dict[str, float] = {}
        self.n: dict[str, float] = {}

    def add(self, key: str, total: float, count: float) -> None:
        self.sum[key] = self.sum.get(key, 0.0) + float(total)
        self.n[key] = self.n.get(key, 0.0) + float(count)

    def result(self) -> dict[str, float]:
        return {k: round(self.sum[k] / self.n[k], 5) for k in sorted(self.sum) if self.n[k]}


def screen_prompt(dump: Path, needles: list[list[int]], layers: tuple[int, ...] = LAYERS) -> dict:
    def load(name: str) -> np.ndarray:
        return np.load(dump / f"{name}.npy").astype(np.float32)

    k0 = load(f"K_{SEL_LAYER}")
    q0 = load(f"Q_{SEL_LAYER}")
    length, nq = k0.shape[1], q0.shape[1]
    starts = eval_blocks(length, nq)
    mid = [page_scores(q0, k0, t0, nq) for t0 in starts]
    qf, kf = load(f"Q_{FIRST_LAYER}"), load(f"K_{FIRST_LAYER}")
    first = [page_scores(qf, kf, t0, nq) for t0 in starts]
    masks = build_masks(mid, first, starts)
    # (queries, L) keep masks: arm history selection plus the block's own causal tokens.
    qpos = np.concatenate([np.arange(t0, t0 + BLOCK) for t0 in starts])
    keep = {}
    for arm, per_block in masks.items():
        m = np.zeros((len(qpos), length), bool)
        for i, (t0, hist) in enumerate(zip(starts, per_block)):
            m[i * BLOCK:(i + 1) * BLOCK, :t0] = hist
            for j in range(BLOCK):
                m[i * BLOCK + j, t0: t0 + j + 1] = True
        keep[arm] = m
    t0q = np.repeat(starts, BLOCK)
    distant = np.arange(length)[None, :] < (t0q - BUDGET)[:, None]
    needle_col = np.zeros(length, bool)
    for a, b in needles:
        needle_col[a:b] = True

    arms = [*masks, "oracle_per_query_top2048"]
    acc = {a: Mean() for a in arms}
    per_layer: dict[str, dict] = {}
    share = Mean()
    for il in layers:
        q, k, v = load(f"Q_{il}"), load(f"K_{il}"), load(f"V_{il}")
        group = q.shape[0] // k.shape[0]
        layer_acc = {a: Mean() for a in arms}
        for h in range(q.shape[0]):
            kv = h // group
            p = attention(q[h, qpos - (length - nq)], k[kv], qpos)
            out_ref = p @ v[kv]
            top = np.argpartition(-p, TOPK - 1, axis=1)[:, :TOPK]
            far = np.where(distant, p, 0).sum(1, dtype=np.float64)
            share.add("full_mass_older_than_2048", far.sum(), len(qpos))
            nm = p[:, needle_col].sum(1, dtype=np.float64) if needles else None
            if needles:
                share.add("full_mass_on_needles", nm.sum(), len(qpos))
            # oracle: best 2048 history tokens for this query/head, plus the block tokens
            block = np.arange(length)[None, :] >= t0q[:, None]
            hist = np.where(block, -1.0, p)
            kth = -np.partition(-hist, BUDGET - 1, axis=1)[:, BUDGET - 1]
            oracle = (hist >= kth[:, None]) | (block & (np.arange(length)[None, :] <= qpos[:, None]))
            for arm in arms:
                m = oracle if arm.startswith("oracle") else keep[arm]
                met = restrict_metrics(p, m, v[kv], out_ref, top)
                for key, val in met.items():
                    acc[arm].add(key, val.sum(), len(val))
                    if key == "mass":
                        layer_acc[arm].add(key, val.sum(), len(val))
                far_kept = np.where(distant & m, p, 0).sum(dtype=np.float64)
                acc[arm].add("distant_mass_recall", far_kept, far.sum())
                if needles:
                    nk = p[:, needle_col] * m[:, needle_col]
                    acc[arm].add("needle_mass_recall", nk.sum(dtype=np.float64), nm.sum())
        per_layer[str(il)] = {a: layer_acc[a].result()["mass"] for a in arms}
        print(f"{dump.name} layer {il} done", flush=True)
    return {
        "length": length,
        "n_eval_queries": len(qpos),
        "context": share.result(),
        "arms": {a: acc[a].result() for a in arms},
        "mass_by_layer": per_layer,
    }


def average(items: list[dict]) -> dict:
    keys = {k for d in items for k in d}
    return {k: round(float(np.mean([d[k] for d in items if k in d])), 5) for k in sorted(keys)}


def verdicts(arms: dict[str, dict]) -> dict:
    base = arms["win2048"]["mass"]
    hd = arms[PRIMARY]["mass"] / base
    w = arms["win256"]["mass"] / base
    return {
        "hidraft_gpu_resident": {
            "mass_ratio_vs_win2048": round(hd, 4),
            "gate": GATE_HIDRAFT_MASS_RATIO,
            "verdict": "GO_LIVE_PROBE" if hd >= GATE_HIDRAFT_MASS_RATIO else "DROP",
        },
        "win256": {
            "mass_ratio_vs_win2048": round(w, 4),
            "gate": GATE_WIN256_MASS_RATIO,
            "verdict": "GO_LIVE_PROBE" if w >= GATE_WIN256_MASS_RATIO else "DROP",
        },
        "scope": "Target-attention proxy gate only. No arm is approved for serving; the d05 "
                 "acceptance gate (tau +15% on real traces) is NOT evaluated.",
    }


# --------------------------------------------------------------------------- GGUF
def _fields(reader) -> dict:
    return {n: ([t.name for t in f.types], f.contents()) for n, f in reader.fields.items()}


def _tensors(reader) -> list:
    return [(t.name, [int(s) for s in t.shape], int(t.tensor_type), int(t.data_offset))
            for t in reader.tensors]


def _sha_from(path: Path, offset: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def gguf_meta(path: Path) -> dict:
    from gguf import GGUFReader

    r = GGUFReader(path)
    meta = {n: f.contents() for n, f in r.fields.items()
            if n.startswith("dflash.") or n == "general.architecture"}
    out = {k: meta.get(k) for k in (
        "general.architecture", SWA_KEY, "dflash.attention.sliding_window_pattern",
        "dflash.context_length", "dflash.block_size", "dflash.block_count",
        "dflash.attention.head_count_kv", "dflash.attention.key_length",
        "dflash.attention.value_length", "dflash.target_layers")}
    out["bare_sliding_window_key_present"] = "sliding_window" in r.fields
    per_tok = (meta["dflash.block_count"] * meta["dflash.attention.head_count_kv"]
               * (meta["dflash.attention.key_length"] + meta["dflash.attention.value_length"]) * 2)
    out["draft_kv_bytes_per_token_f16"] = int(per_tok)
    return out


def override_sliding_window(src: Path, dst: Path, new: int = 256) -> dict:
    """Copy src to dst, patch the u32 SWA value in place, verify nothing else changed."""
    from gguf import GGUFReader

    src, dst = Path(src).resolve(), Path(dst).resolve()
    if src == dst or MODELS.resolve() in dst.parents:
        raise ValueError(f"refusing to write {dst}")
    if dst.exists() and dst.samefile(src):
        raise ValueError("destination aliases the source")
    ra = GGUFReader(src)
    data_offset = int(ra.data_offset)
    with src.open("rb") as f:
        header = f.read(data_offset)
    key = SWA_KEY.encode()
    needle = struct.pack("<Q", len(key)) + key + struct.pack("<I", 4)  # 4 = UINT32
    if header.count(needle) != 1:
        raise ValueError("sliding_window UINT32 key not found exactly once")
    off = header.index(needle) + len(needle)
    old = struct.unpack_from("<I", header, off)[0]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        f.seek(off)
        f.write(struct.pack("<I", new))
    rb = GGUFReader(dst)
    fa, fb = _fields(ra), _fields(rb)
    changed = [n for n in set(fa) | set(fb) if fa.get(n) != fb.get(n)]
    with dst.open("rb") as f:
        new_header = f.read(data_offset)
    n_bytes = sum(a != b for a, b in zip(header, new_header))
    sha_a, sha_b = _sha_from(src, data_offset), _sha_from(dst, data_offset)
    res = {
        "src": str(src), "dst": str(dst), "old": old, "new": int(fb[SWA_KEY][1]),
        "changed_fields": sorted(changed), "header_bytes_changed": n_bytes,
        "same_size": src.stat().st_size == dst.stat().st_size,
        "same_tensor_index": _tensors(ra) == _tensors(rb),
        "tensor_data_sha256_src": sha_a, "tensor_data_sha256_dst": sha_b,
    }
    res["lossless"] = bool(sha_a == sha_b and res["same_size"] and res["same_tensor_index"]
                           and res["changed_fields"] == [SWA_KEY] and res["new"] == new)
    return res


# --------------------------------------------------------------------------- main
def kv_overhead(meta: dict, context: int) -> dict:
    per = meta["draft_kv_bytes_per_token_f16"]
    mib = 1024 * 1024
    return {
        "bytes_per_token_f16": per,
        "active_kv_mib": {"win2048": per * 2048 / mib, "win256": per * 256 / mib,
                          "hidraft_active": per * 2048 / mib},
        "hidraft_gpu_resident_retained_kv_mib_at_context": per * context / mib,
        "context": context,
        "win256_active_saving_x": 8.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump-root", type=Path, default=DUMP_ROOT)
    ap.add_argument("--gguf-out", type=Path,
                    default=Path("/mnt/raid0/llm/tmp/dec10-ni/hidraft-win256-gguf"))
    ap.add_argument("--out", type=Path,
                    default=Path(f"data/dec10-non-inference/{RECEIPT_ID}.json"))
    a = ap.parse_args()

    metas = {n: gguf_meta(p) for n, p in GGUFS.items()}
    overrides = {n: override_sliding_window(p, a.gguf_out / p.name.replace(".gguf", "-swa256.gguf"))
                 for n, p in GGUFS.items()}
    prompts = {}
    for name in ("p0", "p1"):
        pj = json.loads((a.dump_root / f"prompts_32k/{name}.json").read_text())
        res = screen_prompt(a.dump_root / f"dump_32k_{name}", pj.get("needle_positions", []))
        res["kind"] = pj["kind"]
        prompts[name] = res
    arms = {arm: average([prompts[p]["arms"][arm] for p in prompts]) for arm in prompts["p0"]["arms"]}
    receipt = {
        "receipt_id": RECEIPT_ID,
        "date": "2026-12-10",
        "script": "scripts/benchmark/inf50_hidraft_win256_probe.py",
        "champion_contact": False,
        "gpu_used": False,
        "inputs": {"dumps": [str(a.dump_root / f"dump_32k_{p}") for p in prompts],
                   "layers": list(LAYERS), "selection_layer": SEL_LAYER},
        "config": {"budget": BUDGET, "page": PAGE, "block": BLOCK, "score_queries": BLOCK,
                   "top_k": TOPK, "primary_hidraft_arm": PRIMARY},
        "measured": {"scope": "target attention on real captured 32K Qwen3.8-27B Q/K/V, "
                              "equal-weight mean over layers, query heads, queries, 2 prompts",
                     "arms_mean": arms, "prompts": prompts},
        "verdicts": verdicts(arms),
        "not_measured": {
            "acceptance_length": None,
            "draft_ms": None,
            "why": "needs a live decode with the drafter; target attention is not drafter attention",
        },
        "caveats": [
            "Two synthetic prompts built from a few repeated filler sentences, so recent tokens "
            "duplicate distant ones; not agentic traces.",
            "Queries are the last 256 prompt positions, not generated tokens.",
            "32K only; no 64K/128K dumps.",
            "Slot re-positioning, drafter RoPE and PCIe offload are not modelled.",
            "Qwen4-35B-A3B has no Q/K/V dump: only its GGUF metadata and override were checked.",
        ],
        "draft_kv_overhead": {n: kv_overhead(m, 32768) for n, m in metas.items()},
        "draft_kv_note": "Logical cells from GGUF shapes at f16; llama.cpp SWA allocation adds "
                         "ubatch headroom, so real VRAM saving is below 8x (not measured).",
        "gguf": {"metadata": metas, "override_2048_to_256": overrides,
                 "runtime_load_tested": False},
        "freelong_boundary_note": FREELONG_NOTE,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"arms": arms, "verdicts": receipt["verdicts"],
                      "context": {p: prompts[p]["context"] for p in prompts},
                      "needle": {x: prompts["p0"]["arms"][x].get("needle_mass_recall")
                                 for x in prompts["p0"]["arms"]},
                      "lossless": {n: o["lossless"] for n, o in overrides.items()}}, indent=1))


if __name__ == "__main__":
    main()
