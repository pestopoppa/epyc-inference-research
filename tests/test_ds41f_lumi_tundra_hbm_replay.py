import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark import ds41f_lumi_tundra_hbm_replay as sim  # noqa: E402


def test_zero_ssd_and_exact_geometry():
    geometry = sim.geometry()
    assert geometry["ssd_tier_enabled"] is False
    assert geometry["ssd_bytes"] == 0
    assert geometry["expert_bytes"] == 18_800_640
    assert geometry["gguf_tensor_shapes"]["down"] == [2304, 5120, 384]
    assert geometry["routed_expert_bytes"] == 18_800_640 * 40 * 384
    assert geometry["model_shard_bytes"] < geometry["ddr5_budget_bytes"]


def test_anchor_is_fixed_inclusive_and_refcounted():
    pool = sim.LayerSlots(0, [8, 7], 3)
    first, second = pool.acquire(8), pool.acquire(8)
    anchor = pool.slots[first.slot]
    assert anchor.anchor and anchor.permanent and anchor.readers == 2
    assert pool.host_refs[8] == 0  # seed DMA completed
    pool.release(first)
    assert anchor.readers == 1
    assert pool.promote(10)
    assert pool.promote(11)
    assert pool.slots[first.slot] is anchor
    assert anchor.expert == 8
    pool.release(second)
    pool.audit()
    with pytest.raises(ValueError, match="replacement"):
        pool.fill(first.slot, 12)


def test_second_chance_skips_reader_and_preserves_permanent_hot():
    pool = sim.LayerSlots(1, [9, 8], 4)
    assert pool.promote(1)
    assert pool.promote(2)
    reader = pool.acquire(1)
    assert pool.promote(3)
    assert set(pool.index) == {9, 8, 1, 3}
    pool.release(reader)
    # The next scan clears the two reference bits, then evicts its first slot.
    assert pool.promote(4)
    assert set(pool.index) == {9, 8, 3, 4}
    pool.audit()


def test_no_victim_while_readers_hold_ring():
    pool = sim.LayerSlots(0, [0], 2)
    assert pool.promote(1)
    lease = pool.acquire(1)
    assert not pool.promote(2)
    pool.release(lease)
    assert pool.promote(2)
    pool.audit()


def test_disjoint_helper_and_stale_generation_lease():
    gpu0 = sim.LayerSlots(0, [0], 2)
    gpu1 = sim.LayerSlots(1, [0], 2)
    assert gpu0.promote(1) and gpu1.promote(1)
    old, foreign = gpu0.acquire(1), gpu1.acquire(1)
    assert old.gpu == 0 and foreign.gpu == 1
    with pytest.raises(ValueError, match="foreign"):
        gpu0.release(foreign)
    gpu0.release(old)
    assert gpu0.promote(2) and gpu0.promote(1)
    current = gpu0.acquire(1)
    assert current.slot == old.slot and current.generation == old.generation + 2
    with pytest.raises(ValueError, match="stale"):
        gpu0.release(old)
    with pytest.raises(ValueError, match="stale"):
        gpu0.validate(replace(current, generation=old.generation))
    assert gpu0.slots[current.slot].readers == 1
    gpu0.release(current)
    gpu1.release(foreign)
    assert gpu0.lease_faults == 3
    gpu1.audit()


def test_bandwidth_pricing():
    pricing = sim.HybridCriticalPathModel(ddr5_bw_gb_s=200, pcie_bw_gb_s=25, gpu_hbm_bw_gb_s=1000)
    expert = sim.EXPERT_BYTES
    assert sim.layer_us(2, 0, 0, pricing) == pytest.approx(2 * expert / 200_000 + sim.ACTIVATION_BYTES / 25_000)
    assert sim.layer_us(1, 2, 1, pricing) == pytest.approx(expert / 25_000 + 2 * expert / 1_000_000)
    fast_link = replace(pricing, pcie_bw_gb_s=50)
    assert sim.layer_us(5, 1, 1, fast_link) == pytest.approx(6 * expert / 200_000)


@pytest.mark.parametrize(("bytes_", "ms", "faults", "expected"), [
    (90, 95, {}, "ADVANCE_DYNAMIC"),
    (91, 94, {}, "NO_ADVANCE_KEEP_STATIC"),
    (89, 95.0000001, {}, "NO_ADVANCE_KEEP_STATIC"),
    (89, 94, {"owner_duplication_faults": 1}, "STOP_CLEANLY"),
    (89, 94, {"lifetime_faults": 1}, "STOP_CLEANLY"),
    (89, 94, {"stale_lease_faults": 1}, "STOP_CLEANLY"),
])
def test_gate(bytes_, ms, faults, expected):
    static = {"total_transfer_bytes": 100, "modeled_decode_ms_per_token": 100}
    dynamic = {
        "total_transfer_bytes": bytes_, "modeled_decode_ms_per_token": ms,
        "owner_duplication_faults": 0, "lifetime_faults": 0, "stale_lease_faults": 0,
        **faults,
    }
    assert sim.gate(static, dynamic) == expected


def test_replay_charges_promotions_and_protects_batch_hits():
    rank = [list(range(sim.N_EXPERTS)) for _ in range(sim.N_LAYERS)]
    routes = np.tile(np.arange(100, 106), (3, sim.N_LAYERS, 1))
    static = sim.replay([routes], rank, False)
    dynamic = sim.replay([routes], rank, True)
    lookups = 3 * sim.N_LAYERS * sim.TOP_K
    assert static["demand_misses"] == lookups
    assert dynamic["demand_misses"] == 2 * lookups // 3
    assert dynamic["cpu_experts"] == dynamic["promotions"] == lookups // 3
    assert dynamic["gpu_experts"] + dynamic["cpu_experts"] == lookups
    assert dynamic["promotion_bytes"] == dynamic["promotions"] * sim.EXPERT_BYTES
    assert dynamic["pcie_h2d_bytes"] == dynamic["promotion_bytes"] + dynamic["cpu_partial_bytes"]
    assert dynamic["total_transfer_bytes"] == dynamic["ddr5_read_bytes"] + dynamic["pcie_h2d_bytes"]
    assert dynamic["modeled_decode_tok_s"] * dynamic["modeled_decode_ms_per_token"] == pytest.approx(1000)
    assert dynamic["owner_duplication_faults"] == dynamic["stale_lease_faults"] == dynamic["lifetime_faults"] == 0


def test_frozen_real_replay():
    if not sim.TRACE_ROOT.is_dir():
        pytest.skip("Retained RT10R shard data unavailable")
    train, heldout, sources = sim.frozen_windows(sim.TRACE_ROOT)
    results = sim.score(train, heldout)
    assert len(sources) == 2
    assert results["heldout"][sim.DYNAMIC]["tokens"] == 64
    assert results["verdict"] == "NO_ADVANCE_KEEP_STATIC"


def test_receipt_serialization():
    payload = sim.receipt_json({"rate": 1.0, "count": 2, "path": "v1.2", "tiny": 1e-10})
    assert "1.000000" in payload and "0.000000" in payload
    assert json.loads(payload) == {"rate": 1.0, "count": 2, "path": "v1.2", "tiny": 0.0}
