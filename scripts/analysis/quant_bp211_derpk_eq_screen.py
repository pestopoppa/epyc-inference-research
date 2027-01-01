"""CPU-only BP211 residency and matched synthetic trellis feasibility screen."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.analysis.quant_companion_tail_metrics import score_positions
from scripts.kernel_rnd.exl3.oracle import decode as exl3_decode

PAGE = 65536
LINE = 128
PLANES = ("hi2", "mid1", "fine1")
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])


def align(size, boundary):
    return ((size + boundary - 1) // boundary) * boundary


@dataclass
class PackedExpert:
    count: int
    backing: np.ndarray
    regions: dict

    def extent(self, name):
        offset, size = self.regions[name]
        return self.backing[offset:offset + align(size, LINE)]

    def payload(self, name):
        return self.extent(name)[:self.regions[name][1]]


def pack_expert(codes, scale_bytes):
    codes = np.asarray(codes)
    scale_bytes = np.asarray(scale_bytes)
    if (codes.ndim != 1 or not codes.size or codes.dtype.kind not in "ui"
            or np.any((codes < 0) | (codes > 15))):
        raise ValueError("expected a nonempty vector of E2M1 nibbles")
    if (scale_bytes.shape != (math.ceil(codes.size / 32),)
            or scale_bytes.dtype.kind not in "ui"
            or np.any((scale_bytes < 0) | (scale_bytes > 254))):
        raise ValueError("expected one finite E8M0 byte per 32 weights")
    codes = codes.astype(np.uint8)
    hi = codes >> 2
    hi = np.pad(hi, (0, -len(hi) % 4)).reshape(-1, 4)
    parts = {
        "hi2": np.bitwise_or.reduce(hi << np.arange(0, 8, 2, dtype=np.uint8), axis=1),
        "mid1": np.packbits((codes >> 1) & 1, bitorder="little"),
        "fine1": np.packbits(codes & 1, bitorder="little"),
        "scales": scale_bytes,
    }
    regions = {}
    size = 0
    for name, part in parts.items():
        regions[name] = (size, part.size)
        size += align(part.size, PAGE)
    owner = np.zeros(size + PAGE - 1, dtype=np.uint8)
    start = -owner.ctypes.data % PAGE
    backing = owner[start:start + size]
    for name, (offset, length) in regions.items():
        backing[offset:offset + length] = parts[name]
    backing.flags.writeable = False
    return PackedExpert(codes.size, backing, regions)


def required_planes(bits):
    if bits not in (2, 3, 4):
        raise ValueError("precision must be 2, 3 or 4")
    return (*PLANES[:bits - 1], "scales")


def recover_expert(expert, bits, resident=(), *, promote=False):
    """Reuse resident shards of this immutable expert, fetching missing extents.

    A promoted entry always contains all planes. An ordinary cold read leaves
    the shelf unchanged. Plane residency is scoped to the supplied expert.
    """
    resident = frozenset(resident)
    if not resident <= expert.regions.keys():
        raise ValueError("unknown resident plane")
    required = required_planes(bits)
    if promote:
        required = required_planes(4)
    fetched = tuple(name for name in required if name not in resident)
    planes = {name: expert.payload(name) for name in required}
    hi = planes["hi2"][:, None] >> np.arange(0, 8, 2, dtype=np.uint8)
    codes = ((hi.ravel()[:expert.count] & 3) << 2)
    for name, shift in (("mid1", 1), ("fine1", 0)):
        if name in planes:
            codes |= np.unpackbits(planes[name], count=expert.count, bitorder="little") << shift
    return codes, {
        "fetched": fetched,
        "h2d_bytes": sum(expert.extent(name).size for name in fetched),
        "resident_after": sorted(resident.union(required) if promote else resident),
        "effective_bits": 4 if promote else bits,
    }


def reconstruct(codes, scales, bits):
    required_planes(bits)
    if bits == 4:
        magnitude = E2M1[codes & 7]
    elif bits == 3:
        magnitude = np.array([.5, 1.5, 3., 6.])[(codes >> 1) & 3]
    else:
        magnitude = np.where(codes & 4, 4., 1.)
    block_scales = np.exp2(scales.astype(float) - 127).repeat(32)[:codes.size]
    return np.copysign(magnitude, np.where(codes & 8, -1, 1)) * block_scales


def warp_precision(lanes):
    """None marks an inactive lane. Empty materialization requires no fetch."""
    active = [bits for bits in lanes if bits is not None]
    for bits in active:
        required_planes(bits)
    return max(active, default=None)


def transfer_bytes(weights, bits):
    payload = dict(zip((*PLANES, "scales"),
                       (math.ceil(weights / 4), math.ceil(weights / 8),
                        math.ceil(weights / 8), math.ceil(weights / 32)), strict=True))
    return sum(align(payload[name], LINE) for name in required_planes(bits))


def roofline(weights, lanes, *, h2d_gbps=24., launch_us=8., exposed_fraction=1.):
    """Serial exposed H2D versus one incremental launch per C=1 request."""
    if (weights <= 0 or not math.isfinite(h2d_gbps) or h2d_gbps <= 0
            or not math.isfinite(launch_us) or launch_us < 0
            or not 0 <= exposed_fraction <= 1):
        raise ValueError("invalid roofline input")
    bits = warp_precision(lanes)
    full = transfer_bytes(weights, 4) if bits is not None else 0
    progressive = transfer_bytes(weights, bits) if bits is not None else 0
    saved = full - progressive
    exposed_us = saved * exposed_fraction / (h2d_gbps * 1000)
    extra_launch = launch_us if bits in (2, 3) else 0.
    return {
        "effective_bits": bits, "full_bytes": full, "progressive_bytes": progressive,
        "saved_bytes": saved, "full_h2d_us": full / (h2d_gbps * 1000),
        "progressive_h2d_us": progressive / (h2d_gbps * 1000),
        "exposed_saved_us_per_expert": exposed_us,
        "extra_launch_us": extra_launch, "net_saved_us_one_expert": exposed_us - extra_launch,
        "break_even_saved_bytes": extra_launch * h2d_gbps * 1000 / exposed_fraction
        if exposed_fraction else None,
        "min_cold_experts_for_strict_win": math.floor(extra_launch / exposed_us) + 1
        if exposed_us else None,
    }


def quality(reference, candidate):
    def log_softmax(logits):
        centered = logits - logits.max(axis=1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))

    ref, cand = log_softmax(reference), log_softmax(candidate)
    probs = np.exp(ref)
    metrics = score_positions(probs.tolist(), np.exp(cand).tolist(), margin_threshold=.05)
    del metrics["tv_by_position"]
    metrics["mean_full_vocab_kl_nats"] = max(0., float(np.mean(np.sum(probs * (ref - cand), axis=1))))
    return metrics


def hadamard(values, block=256):
    values = np.asarray(values, dtype=float)
    if block < 1 or block & (block - 1) or values.shape[-1] % block:
        raise ValueError("expected complete power-of-two Hadamard blocks")
    work = values.copy().reshape(-1, block)
    stride = 1
    while stride < block:
        pairs = work.reshape(-1, 2, stride)
        left, right = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = left + right, left - right
        stride *= 2
    return work.reshape(values.shape) / math.sqrt(block)


def eq_table():
    """Seeded synthetic four-byte entries. Each low nibble holds four planes."""
    return np.random.default_rng(36448).integers(0, 16, (1024, 4), dtype=np.uint8)


def eq_windows(stream):
    """Synthetic wire with a 10-bit initial state, followed by 4-bit steps."""
    if len(stream) < 14 or (len(stream) - 10) % 4 or set(stream) - {"0", "1"}:
        raise ValueError("expected a 10-bit prefix and complete 4-bit steps")
    return np.array([int(stream[i:i + 14], 2) for i in range(0, len(stream) - 13, 4)])


def eq_lookup(windows, table, planes):
    if table.shape != (1024, 4) or table.dtype != np.uint8 or not 1 <= planes <= 4:
        raise ValueError("expected a 4 KiB table and one to four planes per bank")
    entries = table[windows & 1023]
    signs = 1 - 2 * ((windows[..., None] >> np.arange(10, 14)) & 1)
    bits = (entries[..., None] >> np.arange(4)) & 1
    weights = np.array([1., .5, .25, .125])[:planes]
    return signs * (.25 + bits[..., :planes] @ weights)


def trellis_fit(row, lookup, window_bits, step_bits, beam=24):
    """Bounded beam encoder for the open-window synthetic comparison."""
    group = lookup.shape[1]
    states = np.array([0])
    costs = np.zeros(1)
    history = np.empty((1, 0), dtype=int)
    symbols = np.arange(1 << step_bits)
    mask = (1 << window_bits) - 1
    for target in row.reshape(-1, group):
        windows = ((states[:, None] << step_bits) | symbols) & mask
        errors = costs[:, None] + np.square(lookup[windows] - target).sum(axis=-1)
        # Keep the cheapest predecessor per distinct outgoing window.
        order = np.argsort(errors.ravel(), kind="stable")
        _, first = np.unique(windows.ravel()[order], return_index=True)
        best = order[np.sort(first)[:beam]]
        states, costs = windows.ravel()[best], errors.ravel()[best]
        history = np.column_stack((history[best // len(symbols)], states))
    return history[0]


def learned_indices(calibration, values, rate):
    """Shared synthetic learned scalar table for the FROST comparison arm."""
    levels = 1 << rate
    centers = np.quantile(calibration, (np.arange(levels) + .5) / levels)
    for _ in range(12):
        indices = np.abs(calibration[:, None] - centers).argmin(axis=1)
        counts = np.bincount(indices, minlength=levels)
        sums = np.bincount(indices, weights=calibration, minlength=levels)
        np.divide(sums, counts, out=centers, where=counts > 0)
    return centers[np.abs(values[..., None] - centers).argmin(axis=-1)]


def eq_comparison(rng, inputs):
    positions, width = inputs.shape
    vocab = 16
    weights = rng.normal(0, 1 / math.sqrt(width), (vocab, width))
    calibration = rng.normal(0, 1 / math.sqrt(width), (64, width))
    target = inputs @ weights.T
    eq_weights, eq_inputs = hadamard(weights), hadamard(inputs)
    ex_weights, ex_inputs = hadamard(weights, 128), hadamard(inputs, 128)
    table = eq_table()
    windows = np.arange(1 << 14)
    base_scale = float(np.sqrt(np.mean(calibration ** 2)))
    residual_scale = base_scale / 2
    eq_lookups = [eq_lookup(windows, table, tier) for tier in range(1, 5)]
    bank = np.stack([trellis_fit(row / base_scale, eq_lookups[-1], 14, 4) for row in eq_weights])
    wire = ["0" * 10 + "".join(f"{word & 15:04b}" for word in row) for row in bank]
    bank = np.stack([eq_windows(stream) for stream in wire])
    residual = eq_weights - base_scale * eq_lookups[-1][bank].reshape(vocab, width)
    refinement = np.stack([
        trellis_fit(row / residual_scale, eq_lookups[-1], 14, 4) for row in residual
    ])
    exl3 = np.array([exl3_decode(state, "mul1") for state in range(1 << 16)])[:, None]
    exl3 *= base_scale / exl3.std()
    rows = []
    for rate in range(1, 9):
        eq = base_scale * eq_lookups[min(4, rate) - 1][bank].reshape(vocab, width)
        if rate > 4:
            eq += residual_scale * eq_lookups[rate - 5][refinement].reshape(vocab, width)
        banks = math.ceil(rate / 4)
        eq_bytes = vocab * (math.ceil((rate * width + banks * 10) / 8) + 2 * banks)
        ex = np.stack([exl3[trellis_fit(row, exl3, 16, rate), 0] for row in ex_weights])
        frost = learned_indices(calibration.ravel(), weights, rate)
        rows.extend([
            frontier_row("Magnitude EQ", rate, target, eq_inputs @ eq.T, eq_bytes, 4096,
                         banks * width // 4, 0, width * 8 // 2, positions),
            frontier_row("INF-80 EXL3 mul1", rate, target, ex_inputs @ ex.T,
                         vocab * (math.ceil((rate * width + 16) / 8) + 2),
                         0, 0, width, width * 7 // 2, positions),
            frontier_row("FROST learned-index proxy", rate, target, inputs @ frost.T,
                         vocab * rate * width // 8 + 2 * (1 << rate),
                         0, width, 0, 0, positions),
        ])
    # Keep work in its original units. A lookup and arithmetic decode have
    # different unknown costs, so neither is converted to latency here.
    for row in rows:
        row["pareto_frontier"] = not any(dominates(other, row) for other in rows)
    return rows


def matched_budgets(rows):
    comparisons = []
    for eq in (row for row in rows if row["codec"] == "Magnitude EQ"):
        budget = eq["modeled_tensor_bytes"]
        best = {}
        for codec in ("INF-80 EXL3 mul1", "FROST learned-index proxy"):
            eligible = [row for row in rows if row["codec"] == codec
                        and row["modeled_tensor_bytes"] <= budget]
            best[codec] = min(eligible, key=lambda row: row["mean_full_vocab_kl_nats"], default=None)
        comparisons.append({"eq_tier": eq["tier"], "tensor_budget_bytes": budget,
                            "lowest_kl_baselines_under_budget": best})
    return comparisons


def frontier_row(codec, rate, target, output, storage, lds, lookups, arithmetic, butterflies, positions):
    return {
        "codec": codec, "tier": rate, "modeled_tensor_bytes": storage,
        "lds_bytes_per_workgroup": lds,
        "mean_full_vocab_kl_nats": quality(target, output)["mean_full_vocab_kl_nats"],
        "table_lookups_per_output": lookups,
        "arithmetic_decodes_per_output": arithmetic,
        "hadamard_butterflies_per_position": butterflies,
        "positions": positions,
    }


def dominates(a, b):
    keys = ("modeled_tensor_bytes", "lds_bytes_per_workgroup", "mean_full_vocab_kl_nats",
            "table_lookups_per_output", "arithmetic_decodes_per_output",
            "hadamard_butterflies_per_position")
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def m2_verdict(*, invariants_pass, useful_candidate, matched_target_evidence):
    if not invariants_pass:
        return "DROP"
    if not matched_target_evidence:
        return "HOLD"
    return "GO" if useful_candidate else "DROP"


def screen():
    rng = np.random.default_rng(211)
    vocab, width, positions = 16, 256, 128
    inputs = rng.normal(0, .24, (positions, width))
    codes = rng.integers(0, 16, vocab * width, dtype=np.uint8)
    scales = rng.integers(125, 128, codes.size // 32, dtype=np.uint8)
    expert = pack_expert(codes, scales)
    exact = reconstruct(codes, scales, 4)
    calibration_codes = rng.integers(0, 16, 64 * width, dtype=np.uint8)
    calibration_scales = rng.integers(125, 128, calibration_codes.size // 32, dtype=np.uint8)
    calibration_exact = reconstruct(calibration_codes, calibration_scales, 4)
    target = inputs @ exact.reshape(vocab, width).T
    scores = {}
    for bits in (2, 3, 4):
        recovered, _ = recover_expert(expert, bits)
        approx = reconstruct(recovered, scales, bits)
        calibration_approx = reconstruct(calibration_codes, calibration_scales, bits)
        alpha = float(np.linalg.norm(calibration_exact) / np.linalg.norm(calibration_approx))
        scores[str(bits)] = quality(target, inputs @ (alpha * approx.reshape(vocab, width)).T)
        scores[str(bits)]["calibration_alpha"] = alpha
    shelf = ("hi2", "scales")
    _, cold = recover_expert(expert, 2, shelf)
    promoted_codes, promotion = recover_expert(expert, 2, shelf, promote=True)
    _, warm = recover_expert(expert, 4, promotion["resident_after"])
    exact_recovery = bool(np.array_equal(promoted_codes, codes))
    monotone_kl = all(
        scores[str(a)]["mean_full_vocab_kl_nats"] >= scores[str(b)]["mean_full_vocab_kl_nats"]
        for a, b in ((2, 3), (3, 4))
    )
    roof = {name: roofline(32 * 1024 * 1024, lanes) for name, lanes in {
        "fast": [2], "balanced": [3], "mixed_wave64": [2] * 62 + [4, None],
        "high": [4],
    }.items()}
    roof["small_fast"] = roofline(65536, [2])
    frontier = eq_comparison(rng, inputs)
    return {
        "schema": "quant_bp211_derpk_eq_offline_screen.v1",
        "inputs": {
            "quality": "synthetic held-out full-vocab logits with disjoint synthetic calibration",
            "seed": 211, "vocab": vocab, "width": width, "positions": positions,
            "target_model_evidence": False,
        },
        "bp211_derpk": {
            "alignment_bytes": {"page": PAGE, "cache_line": LINE},
            "regions_offset_and_payload_bytes": expert.regions,
            "allocated_plane_bytes": expert.backing.size,
            "exact_nibble_recovery": exact_recovery, "monotone_mean_kl": monotone_kl,
            "precision": scores,
            "residency": {"initial": shelf, "cold_fast": cold, "promotion": promotion, "warm": warm},
        },
        "pcie_gen4_roofline": {
            "kind": "analytical", "effective_h2d_gbps": 24., "incremental_c1_launch_us": 8.,
            "exposed_fraction": 1., "default_expert_weights": 32 * 1024 * 1024,
            "small_expert_weights": 65536, "cases": roof,
            "limits": "Serial H2D estimate excludes unpack, copy setup, HBM and speculative yield.",
        },
        "magnitude_eq": {
            "kind": "matched synthetic quality with analytical bytes and decode work",
            "window_bits": 14, "step_bits": 4, "lds_entries": 1024, "lds_bytes": 4096,
            "decode_cost_units": "Operation counts; decode latency and occupancy are unmeasured.",
            "storage_scope": "Open-window streams, modeled scale bytes and FROST FP16 centers; EQ fixed LDS table counted separately.",
            "limitations": [
                "EQ uses shared synthetic bank windows and masks decoded binary planes; nominal tier bytes model plane slicing.",
                "EXL3 uses the INF-80 mul1 value oracle with synthetic open-window encoding.",
                "FROST is a calibrated scalar learned-index proxy; published checkpoint quality is outside this cohort.",
            ],
            "frontier": frontier,
            "matched_tensor_budgets": matched_budgets(frontier),
        },
        "m2_verdicts": {
            "bp211_derpk": m2_verdict(
                invariants_pass=exact_recovery and monotone_kl and warm["h2d_bytes"] == 0,
                useful_candidate=roof["fast"]["net_saved_us_one_expert"] > 0,
                matched_target_evidence=False,
            ),
            "magnitude_eq": m2_verdict(
                invariants_pass=len(frontier) == 24,
                useful_candidate=any(row["pareto_frontier"] for row in frontier
                                     if row["codec"] == "Magnitude EQ"),
                matched_target_evidence=False,
            ),
        },
        "m2_verdict_basis": {
            "bp211_derpk": "Synthetic recovery and quality plus analytical movement; matched target cold-route evidence pending.",
            "magnitude_eq": "Matched target checkpoints and measured decode costs pending.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = screen()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
