"""AKX-GRIDORDER-GQA-STAGE-AND-SKEWED-MOE-1: pure-CPU planners (no GPU, no registry wiring)."""
from __future__ import annotations

import math
import random

LDS_BUDGET_BYTES = 64 * 1024
VEC_BYTES = 16
PITCH_N = (4096, 8192, 16384)
GRID_ORDERS = ("column_fastest", "row_major_flat", "row_fastest_legacy")
VERIFY_BATCHES = (1, 2, 4, 8, 16)
VERIFY_BLOCKS = (8, 16)
_BANNED = ("wgmma", "fp8", "tma", "pdl")


def pitch_shapes(m: int = 16384) -> list[dict]:
    """Pitch-alias shapes: power-of-two N, N+16 padded, 5120/5376 controls, N+1 canary."""
    out = []
    for n in PITCH_N:
        out.append({"M": m, "N": n, "pitch": n, "kind": "alias"})
        out.append({"M": m, "N": n, "pitch": n + 16, "kind": "padded"})
    for n in (5120, 5376):
        out.append({"M": m, "N": n, "pitch": n, "kind": "control"})
    out.append({"M": m, "N": 4096, "pitch": 4097, "kind": "misaligned_canary"})
    return out


def vec16_ok(n: int, pitch: int, elem_bytes: int = 2, base_addr: int = 0) -> bool:
    return base_addr % VEC_BYTES == 0 and (n * elem_bytes) % VEC_BYTES == 0 and (pitch * elem_bytes) % VEC_BYTES == 0


def grid_index(order: str, tile: int, rows: int, cols: int) -> tuple[int, int]:
    """Map linear tile id -> (row, col) for a launch-order variant."""
    if order in ("column_fastest", "row_major_flat"):
        return tile // cols, tile % cols
    if order == "row_fastest_legacy":
        return tile % rows, tile // rows
    raise ValueError(f"unknown grid order {order}")


def grid_order_plan(shape: dict, tile_m: int = 128, tile_n: int = 128) -> dict:
    rows, cols = math.ceil(shape["M"] / tile_m), math.ceil(shape["N"] / tile_n)
    gate = vec16_ok(shape["N"], shape["pitch"])
    covers = {o: sorted(grid_index(o, t, rows, cols) for t in range(rows * cols)) for o in GRID_ORDERS}
    full = sorted((r, c) for r in range(rows) for c in range(cols))
    return {"shape": shape, "vec16_gate": gate, "orders": list(GRID_ORDERS),
            "bijective": all(v == full for v in covers.values()),
            "schedule": ["A", "B", "B", "A"], "bit_exact": "torch.equal", "min_spread_pct": 3.0}


def lds_bytes(stages: int, block: int, head_dim: int, elem_bytes: int = 2, kv: int = 2) -> int:
    return stages * block * head_dim * elem_bytes * kv


def check_stage_config(cfg: dict) -> dict:
    """Guard async KV-prefetch stage configs for gfx90a; returns verdict with reasons."""
    reasons = []
    if cfg.get("arch", "gfx90a") != "gfx90a":
        reasons.append("non_gfx90a")
    blob = " ".join(str(v).lower() for v in cfg.values())
    reasons += [f"banned_{b}" for b in _BANNED if b in blob]
    for k in ("tile", "split", "v_layout", "reduction_order"):
        if cfg.get(k) is None:
            reasons.append(f"missing_{k}")
    stages = int(cfg.get("stages", 1))
    if not 1 <= stages <= 4:
        reasons.append("stages_out_of_range")
    used = lds_bytes(stages, cfg.get("block", 32), cfg.get("head_dim", 128))
    if used > LDS_BUDGET_BYTES:
        reasons.append("lds_over_64KiB")
    return {"ok": not reasons, "reasons": reasons, "lds_bytes": used}


def stage_sweep(block: int = 32, head_dim: int = 128, depths=(1, 2, 3)) -> list[dict]:
    base = {"arch": "gfx90a", "tile": (block, head_dim), "split": 1, "v_layout": "row",
            "reduction_order": "fixed_tree", "block": block, "head_dim": head_dim}
    return [{**base, "stages": d, **{"verdict": check_stage_config({**base, "stages": d})}} for d in depths]


def zipf_routes(batch: int, block: int, experts: int = 64, topk: int = 8, s: float = 1.2, seed: int = 0) -> list[int]:
    """Per-expert row counts under Zipf-skewed routing (deterministic)."""
    rng = random.Random(seed)
    w = [1.0 / (i + 1) ** s for i in range(experts)]
    counts = [0] * experts
    for _ in range(batch * block):
        for e in _pick(rng, w, topk):
            counts[e] += 1
    return counts


def _pick(rng: random.Random, w: list[float], k: int) -> list[int]:
    chosen: list[int] = []
    ww = list(w)
    for _ in range(k):
        e = rng.choices(range(len(ww)), ww)[0]
        chosen.append(e)
        ww[e] = 1e-12
    return chosen


def uniform_routes(batch: int, block: int, experts: int = 64, topk: int = 8) -> list[int]:
    total = batch * block * topk
    base, rem = divmod(total, experts)
    return [base + (1 if i < rem else 0) for i in range(experts)]


def select_m_tile(counts: list[int]) -> int:
    """Pick M tile from mean rows over active experts."""
    active = [c for c in counts if c > 0]
    if not active:
        return 0
    mean = sum(active) / len(active)
    for t in (16, 32, 64, 128):
        if mean <= t:
            return t
    return 128


def dispatch_key(m: int, n: int, k: int, experts: int, topk: int, mean_rows: float, dtype: str = "bf16") -> tuple:
    """Shape-only key (no data/route-dependent values): graph-stable."""
    bucket = select_m_tile([max(1, math.ceil(mean_rows))]) if m > 0 else 0
    return ("moe_mmq", dtype, n, k, experts, topk, bucket)


def moe_dispatch(m: int, ptr_align: int = 16, **kw) -> dict:
    if m == 0:  # early return BEFORE any alignment check
        return {"action": "noop", "m": 0}
    if ptr_align % VEC_BYTES:
        raise ValueError("misaligned pointer")
    return {"action": "launch", "m": m, **kw}


def verify_replays(experts: int = 64, topk: int = 8) -> list[dict]:
    rows = []
    for b in VERIFY_BATCHES:
        for blk in VERIFY_BLOCKS:
            for name, counts in (("uniform", uniform_routes(b, blk, experts, topk)),
                                 ("zipf", zipf_routes(b, blk, experts, topk))):
                active = [c for c in counts if c]
                mean = sum(active) / len(active)
                rows.append({"B": b, "block": blk, "routing": name, "total": sum(counts),
                             "mean_rows": mean, "m_tile": select_m_tile(counts),
                             "key": dispatch_key(b * blk, 4096, 4096, experts, topk, mean)})
    return rows
