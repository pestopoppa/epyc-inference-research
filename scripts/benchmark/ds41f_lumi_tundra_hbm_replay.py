#!/usr/bin/env python3
"""Offline DS41F inclusive expert residency replay. Run with python -m scripts.benchmark.ds41f_lumi_tundra_hbm_replay."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scripts.analysis.moe_cache_strata_heat_replay import calibration_order
from scripts.benchmark.ds41f_prefetch_bypass_replay import (
    EXPERT_BYTES,
    FF,
    HIDDEN,
    N_EXPERTS,
    N_LAYERS,
    TOP_K,
    TRACE_ROOT,
)
from scripts.benchmark.moe_cache_keep_eldr import (
    EPYC_DDR5_BUDGET_BYTES,
    HybridCriticalPathModel,
    generate_calibrated_ds41_sessions,
)
from scripts.benchmark.moe_routing.trace_io import DECODE, load_shard, sha256_file

ROOT = Path(__file__).resolve().parents[2]
TASK = "DS41F-LUMI-TUNDRA-HBM-REPLAY-1"
STATIC = "static_hot_cpu_cold"
DYNAMIC = "espa_anchor_tundra_clock"
LIVE_TPS = 18.53
LIVE_GPU_LAYERS = 6
SLOTS_PER_LAYER = LIVE_GPU_LAYERS * N_EXPERTS // N_LAYERS
PERMANENT_PER_LAYER = SLOTS_PER_LAYER // 2
MODEL_BYTES = 433_006_057_216
CPU_EVIDENCE = "data/c26-campaign-20261130/KV-EVICT-COST-2.json"
PCIE_EVIDENCE = "data/mi210-h2d-d2h/20260803T131500Z/receipt.json"
HBM_EVIDENCE = "data/mi210-achievable-bandwidth/20260803T124401Z/receipt.json"
LIVE_EVIDENCE = "data/2026-12-25/DS41F-CORESIDENT-50G-HYBRID-48T-1.json"
# Historical measured bandwidth prices the modeled byte service floors.
PRICING = HybridCriticalPathModel(ddr5_bw_gb_s=248.8, pcie_bw_gb_s=28.866, gpu_hbm_bw_gb_s=1412.52)
ACTIVATION_BYTES = 4 * HIDDEN  # one FP32 weighted CPU partial per layer
RT10R_HASHES = {
    "code": "4d284edc47f33d78482afdff10861dc1e685184db2a10b2572919d151a0dfa4f",
    "prose": "d927da46b046a14b28d533af070e06b934502810ed0f436fe88e0b9b152d6ea6",
}
RT10R_ROWS_HASH = "3edd4b736adcb0c008fb4da6cf40cb33fb0fcfca2878f18d224d08a3bd52e6ab"


def geometry() -> dict:
    reference_bytes = round(765.6 * 2**30)
    ssd_tier_enabled = max(reference_bytes, MODEL_BYTES) > EPYC_DDR5_BUDGET_BYTES
    ssd_bytes = max(0, MODEL_BYTES - EPYC_DDR5_BUDGET_BYTES)
    assert ssd_tier_enabled == False and ssd_bytes == 0  # noqa: E712
    return {
        "model": "DeepSeek-V4.1-Flash-1214-AD-MXFP4",
        "model_shard_bytes": MODEL_BYTES,
        "routed_expert_bytes": N_LAYERS * N_EXPERTS * EXPERT_BYTES,
        "layers": N_LAYERS, "experts_per_layer": N_EXPERTS, "top_k": TOP_K,
        "gguf_tensor_shapes": {
            "gate_up_each": [HIDDEN, FF, N_EXPERTS],
            "down": [FF, HIDDEN, N_EXPERTS],
        },
        "gguf_type": 39, "mxfp4_block_elements": 32, "mxfp4_block_bytes": 17,
        "expert_bytes": EXPERT_BYTES,
        "ddr5_budget_bytes": EPYC_DDR5_BUDGET_BYTES,
        "espa_v4_pro_reference_routed_gib": 765.6,
        "ssd_tier_enabled": ssd_tier_enabled, "ssd_bytes": ssd_bytes,
        "geometry_source": "All ten registered 1214 AD-MXFP4 GGUF shard headers and file sizes",
    }


@dataclass(frozen=True)
class Lease:
    gpu: int
    layer: int
    slot: int
    generation: int
    ticket: int


@dataclass
class Slot:
    expert: int | None = None
    permanent: bool = False
    anchor: bool = False
    generation: int = 0
    readers: int = 0
    referenced: bool = False


class LayerSlots:
    """Fixed slot indices scoped to one helper. A held reader blocks replacement."""

    def __init__(self, layer: int, hot: list[int], capacity: int):
        assert len(set(hot)) == len(hot) <= capacity
        assert all(0 <= expert < N_EXPERTS for expert in hot)
        self.layer = layer
        self.gpu = layer % 2
        self.slots = [Slot() for _ in range(capacity)]
        self.index: dict[int, int] = {}
        self.host_refs: Counter[int] = Counter()
        self.active: set[Lease] = set()
        self.ticket = 0
        self.lease_faults = 0
        self.lifetime_faults = 0
        self.ring_start = self.cursor = len(hot)
        for index, expert in enumerate(hot):
            self.fill(index, expert)
            self.slots[index].permanent = True
            self.slots[index].anchor = index == 0

    def fill(self, index: int, expert: int) -> None:
        slot = self.slots[index]
        if slot.permanent or slot.readers or expert in self.index or not 0 <= expert < N_EXPERTS:
            self.lifetime_faults += 1
            raise ValueError("invalid slot replacement")
        # Synchronous DMA completion in replay. The inclusive DDR5 row remains
        # addressable throughout, and the slot map publishes only after DMA.
        self.host_refs[expert] += 1
        if slot.expert is not None:
            del self.index[slot.expert]
        slot.expert = expert
        slot.generation += 1
        slot.referenced = True
        self.host_refs[expert] -= 1
        self.index[expert] = index

    def acquire(self, expert: int) -> Lease:
        index = self.index[expert]
        slot = self.slots[index]
        slot.readers += 1
        slot.referenced = True
        self.ticket += 1
        lease = Lease(self.gpu, self.layer, index, slot.generation, self.ticket)
        self.active.add(lease)
        return lease

    def validate(self, lease: Lease) -> None:
        if lease not in self.active or self.slots[lease.slot].generation != lease.generation:
            self.lease_faults += 1
            raise ValueError("stale or foreign generation lease")

    def release(self, lease: Lease) -> None:
        self.validate(lease)
        self.active.remove(lease)
        self.slots[lease.slot].readers -= 1

    def promote(self, expert: int) -> bool:
        if expert in self.index:
            return False
        for _ in range(2 * (len(self.slots) - self.ring_start)):
            index = self.cursor
            self.cursor += 1
            if self.cursor == len(self.slots):
                self.cursor = self.ring_start
            slot = self.slots[index]
            if slot.readers:
                continue
            if slot.referenced:
                slot.referenced = False
                continue
            self.fill(index, expert)
            return True
        return False

    def audit(self) -> None:
        assert not self.active and not any(self.host_refs.values())
        assert not any(slot.readers for slot in self.slots)
        assert self.index == {slot.expert: i for i, slot in enumerate(self.slots) if slot.expert is not None}
        assert self.lifetime_faults == self.lease_faults == 0


def layer_us(cpu_misses: int, gpu_hits: int, promotions: int, pricing: HybridCriticalPathModel) -> float:
    cpu = cpu_misses * pricing.cpu_expert_us(EXPERT_BYTES)
    gpu = gpu_hits * pricing.gpu_expert_us(EXPERT_BYTES)
    copy = pricing.pcie_copy_us(promotions * EXPERT_BYTES)
    # Shared DDR5 must service cold CPU reads and promotion DMA. CPU result
    # follows CPU execution and shares the H2D lane with weight DMA.
    host = promotions * pricing.cpu_expert_us(EXPERT_BYTES)
    partial = pricing.pcie_copy_us(ACTIVATION_BYTES if cpu_misses else 0)
    return max(cpu + partial, copy + gpu, cpu + host, copy + partial)


def replay(windows: list[np.ndarray], profile: list[list[int]], dynamic: bool,
           pricing: HybridCriticalPathModel = PRICING) -> dict:
    permanent = PERMANENT_PER_LAYER if dynamic else SLOTS_PER_LAYER
    pools = [LayerSlots(layer, order[:permanent], SLOTS_PER_LAYER) for layer, order in enumerate(profile)]
    counts: Counter[str] = Counter()
    owners = [set(), set()]
    elapsed_us = 0.0
    for window in windows:
        # Keep HBM across windows. Admission counts are request-local and causal.
        seen = [Counter() for _ in pools]
        for token in window:
            counts["tokens"] += 1
            for pool, routes, heat in zip(pools, token, seen, strict=True):
                experts = [int(expert) for expert in routes]
                leases = [pool.acquire(expert) for expert in experts if expert in pool.index]
                misses = [expert for expert in experts if expert not in pool.index]
                counts["demand_misses"] += len(misses)
                promotions = 0
                for expert in misses:
                    heat[expert] += 1
                    if dynamic and heat[expert] == 2 and pool.promote(expert):
                        promotions += 1
                        leases.append(pool.acquire(expert))
                cold = len(misses) - promotions
                counts["cpu_experts"] += cold
                counts["promotions"] += promotions
                counts["gpu_experts"] += len(leases)
                counts["cpu_partial_bytes"] += ACTIVATION_BYTES if cold else 0
                elapsed_us += layer_us(cold, len(leases), promotions, pricing)
                for lease in leases:
                    pool.release(lease)
        for pool in pools:
            pool.audit()
            owners[pool.gpu].update((pool.layer, expert) for expert in pool.index)
    duplication = len(owners[0] & owners[1])
    lease_faults = sum(pool.lease_faults for pool in pools)
    lifetime_faults = sum(pool.lifetime_faults for pool in pools)
    assert duplication == lease_faults == lifetime_faults == 0
    promotion_bytes = counts["promotions"] * EXPERT_BYTES
    cpu_bytes = counts["cpu_experts"] * EXPERT_BYTES
    pcie_bytes = promotion_bytes + counts["cpu_partial_bytes"]
    live_routed_us = (
        (N_LAYERS - LIVE_GPU_LAYERS) * layer_us(TOP_K, 0, 0, pricing)
        + LIVE_GPU_LAYERS * layer_us(0, TOP_K, 0, pricing)
    )
    fixed_us = max(0.0, 1_000_000 / LIVE_TPS - live_routed_us)
    ms = (fixed_us + elapsed_us / counts["tokens"]) / 1000
    return {
        **counts, "promotion_bytes": promotion_bytes, "promotions": counts["promotions"],
        "ddr5_read_bytes": cpu_bytes + promotion_bytes, "pcie_h2d_bytes": pcie_bytes,
        "total_transfer_bytes": cpu_bytes + promotion_bytes + pcie_bytes,
        "initial_weight_h2d_bytes": permanent * len(pools) * EXPERT_BYTES,
        "modeled_fixed_ms_per_token": fixed_us / 1000,
        "modeled_decode_ms_per_token": ms, "modeled_decode_tok_s": 1000 / ms,
        "critical_path_reduction_vs_live_pct": 100 * (1 - ms * LIVE_TPS / 1000),
        "owner_duplication_faults": duplication, "lifetime_faults": lifetime_faults,
        "stale_lease_faults": lease_faults, "ssd_bytes": 0,
    }


def gate(static: dict, dynamic: dict) -> str:
    if any(dynamic[key] for key in ("owner_duplication_faults", "lifetime_faults", "stale_lease_faults")):
        return "STOP_CLEANLY"
    if (
        static["total_transfer_bytes"] > 0
        and dynamic["total_transfer_bytes"] * 10 <= static["total_transfer_bytes"] * 9
        and dynamic["modeled_decode_ms_per_token"] <= 0.95 * static["modeled_decode_ms_per_token"]
    ):
        return "ADVANCE_DYNAMIC"
    return "NO_ADVANCE_KEEP_STATIC"


def score(train: list[np.ndarray], heldout: list[np.ndarray]) -> dict:
    calibration = np.concatenate(train)
    profile = [calibration_order(calibration, layer) for layer in range(N_LAYERS)]
    splits = {
        name: {STATIC: replay(windows, profile, False), DYNAMIC: replay(windows, profile, True)}
        for name, windows in (("train", train), ("heldout", heldout))
    }
    for split in splits.values():
        static, dynamic = split[STATIC], split[DYNAMIC]
        for field in ("total_transfer_bytes", "modeled_decode_ms_per_token"):
            split[f"{field}_reduction_pct"] = 100 * (1 - dynamic[field] / static[field])
    return {**splits, "verdict": gate(splits["heldout"][STATIC], splits["heldout"][DYNAMIC])}


def frozen_windows(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    train, heldout, sources = [], [], []
    for domain, digest in RT10R_HASHES.items():
        shard = path / domain / "shard-000000"
        actual = sha256_file(shard / "routing_trace.ids.i16")
        rows_digest = sha256_file(shard / "routing_trace.rows.bin")
        if actual != digest or rows_digest != RT10R_ROWS_HASH:
            raise ValueError(f"{domain} differs from the frozen RT10R manifest")
        trace = load_shard(shard, verify=True)
        if trace.L != N_LAYERS or not (trace.n_experts == N_EXPERTS).all() or not (trace.top_k == TOP_K).all():
            raise ValueError(f"{domain}: incompatible routing geometry")
        windows = [trace.ids[(trace.win == sample) & (trace.phase == DECODE)] for sample in sorted(set(trace.win))]
        if len(windows) != 2 or any(len(window) != 32 for window in windows):
            raise ValueError(f"{domain}: unexpected frozen decode split")
        for window in windows:
            if (window < 0).any() or (window >= N_EXPERTS).any() or (np.diff(np.sort(window, axis=2)) == 0).any():
                raise ValueError(f"{domain}: invalid expert IDs")
        train.append(windows[0])
        heldout.append(windows[1])
        sources.append({
            "domain": domain, "directory": str(shard),
            "ids_sha256": actual, "rows_sha256": rows_digest,
            "train_sample": 0, "heldout_sample": 1, "decode_tokens_per_sample": 32,
        })
    return train, heldout, sources


def build_receipt(trace_root: Path) -> dict:
    train, heldout, sources = frozen_windows(trace_root)
    real = score(train, heldout)
    synthetic_train, synthetic_heldout, synthetic_info = generate_calibrated_ds41_sessions(
        n_train=6, n_heldout=6, prefill_len=16, decode_len=64, seed=20261228,
        n_layers=N_LAYERS, n_experts=N_EXPERTS, top_k=TOP_K,
    )
    # Each synthetic session contributes two decode turns. Reuse its working set
    # across turns, resetting admission counts at the turn boundary.
    synthetic = score(
        [turn for session in synthetic_train for turn in np.split(session.decode_ids, 2)],
        [turn for session in synthetic_heldout for turn in np.split(session.decode_ids, 2)],
    )
    return {
        "schema": "epyc.ds41f_lumi_tundra_hbm_replay.v1", "task": TASK, "pii_fields": 0,
        "geometry": geometry(),
        "capacity": {
            "slots_per_layer": SLOTS_PER_LAYER, "slots_per_gpu": 20 * SLOTS_PER_LAYER,
            "expert_hbm_bytes_per_gpu": 20 * SLOTS_PER_LAYER * EXPERT_BYTES,
            "dynamic_permanent_per_layer": PERMANENT_PER_LAYER, "anchors_per_layer": 1,
            "ownership": "GPU = layer modulo 2. CPU retains all backing rows.",
            "budget_basis": "Two equal helper budgets from six whole expert layers in aggregate.",
            "admission": "On each second missing reference per window. Protect all batch hits before promotions.",
        },
        "pricing": {
            **asdict(PRICING),
            "ddr5_basis": "248.8 GB/s measured E22 48T half-socket bandwidth, interleave23 placement",
            "ddr5_source": CPU_EVIDENCE, "pcie_source": PCIE_EVIDENCE, "hbm_source": HBM_EVIDENCE,
            "pcie_basis": "Lower historical peak H2D of host nodes 2 and 3. No simultaneous dual-link claim.",
            "activation_bytes_per_cpu_layer": ACTIVATION_BYTES,
            "critical_path": "Serial layer barriers. Each layer joins CPU and GPU lanes with DDR5/H2D service floors. Fixed residual from the live six-layer placement absorbs non-routed work.",
            "byte_scope": "Decode DDR5 reads plus H2D bytes. Promotions traverse both links. Initial seed uploads are reported separately and excluded equally from decode. HBM reads and GPU peer communication are excluded.",
        },
        "live_baseline": {"tok_s": LIVE_TPS, "ms_per_token": 1000 / LIVE_TPS, "source": LIVE_EVIDENCE},
        "real": {"checkpoint": "1017 MXFP4 routing proxy for 1214 AD-MXFP4", "sources": sources, **real},
        "synthetic": {
            "seed": synthetic_info["seed"], "train_sessions": len(synthetic_train),
            "heldout_sessions": len(synthetic_heldout), "turns_per_session": 2,
            "decode_tokens_per_turn": 32,
            "basis": "1214 geometry with ELDR domain Zipf 1.12, request-specific hot boosts, and shared working set across turns.",
            **synthetic,
        },
        "gate": {
            "population": "Frozen RT10R held-out decode windows",
            "min_transfer_reduction_pct": 10.0, "min_critical_path_reduction_pct": 5.0,
            "max_faults": 0, "verdict": real["verdict"],
        },
    }


def receipt_json(receipt: dict) -> str:
    # Preserve six digits in JSON numeric tokens, including trailing zeros.
    tokens = re.compile(r'"(?:[^"\\]|\\.)*"|(-?\d+\.\d+(?:[eE][+-]?\d+)?|-?\d+[eE][+-]?\d+)')
    return tokens.sub(
        lambda match: f"{float(match[1]):.6f}" if match[1] else match[0],
        json.dumps(receipt, indent=2, allow_nan=False),
    ) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    local_trace_root = ROOT / "data/ds41-verify-20261204/traces"
    parser.add_argument("--trace-root", type=Path, default=local_trace_root if local_trace_root.exists() else TRACE_ROOT)
    args = parser.parse_args()
    receipt = build_receipt(args.trace_root)
    payload = receipt_json(receipt)
    for path in (ROOT / "data/2026-12-28" / f"{TASK}.json",
                 Path("/mnt/raid0/llm/tmp/ds41f_lumi_tundra_hbm_replay_receipt.json")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)
    print(receipt["gate"]["verdict"])


if __name__ == "__main__":
    main()
