#!/usr/bin/env python3
"""Tests for MOE-CACHE-KEEP-ELDR-1: GCV ridge r_p T, ELDR int8 block cache, ClassLRU, and h3-ncnn memory budget."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "scripts" / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import moe_cache_keep_eldr as mcke  # noqa: E402


def test_gcv_ridge_fit_latency_and_zero_router_masking() -> None:
    # Enforce single-threaded BLAS for deterministic <15 ms/layer timing without thread contention.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    train, heldout, info = mcke.generate_calibrated_ds41_sessions(
        n_train=24,
        n_heldout=8,
        prefill_len=128,
        decode_len=32,
        n_layers=8,
        n_experts=384,
        top_k=6,
        seed=42,
    )
    assert info["trace_source_kind"] == "calibrated_synthetic_mct1"
    predictor = mcke.GCVRidgePredictor(n_layers=8, n_experts=384)
    metrics = predictor.fit_all_layers(train)

    assert metrics.mean_fit_ms_per_layer < 15.0
    assert metrics.max_fit_ms_per_layer < 15.0
    assert metrics.router_masked_experts == 0
    assert metrics.kld == 0.0

    # Verify prediction returns non-negative scores for all experts (zero masking)
    p = heldout[0].prefill_ids[:, 0, :].ravel()
    rp = np.bincount(p[p >= 0], minlength=384).astype(np.float64)
    rp /= rp.sum()
    y_hat = predictor.predict_layer(0, rp)
    assert y_hat.shape == (384,)
    assert np.all(np.isfinite(y_hat)) and np.all(y_hat >= 0.0)


def test_eldr_signature_cache_under_6kib_and_additive_reconstruction() -> None:
    # Q38FN (48L x 512E -> 48 x 128 int8 = 6144 B == 6 KiB exact cap)
    eldr_q38 = mcke.ELDRSignatureCache(max_blocks=16, n_layers=48, n_experts=512)
    assert eldr_q38.bytes_per_block <= mcke.ELDR_MAX_BYTES_PER_BLOCK
    assert eldr_q38.table.dtype == np.int8
    assert eldr_q38.bytes_per_block == 6144

    # DS41 (40L x 384E -> 40 x 153 int8 = 6120 B <= 6 KiB)
    eldr_ds41 = mcke.ELDRSignatureCache(max_blocks=16, n_layers=40, n_experts=384)
    assert eldr_ds41.bytes_per_block <= mcke.ELDR_MAX_BYTES_PER_BLOCK
    assert eldr_ds41.bytes_per_block == 6120

    # Small model exact per-expert int8 (e.g. 16L x 64E = 1024 B)
    eldr_exact = mcke.ELDRSignatureCache(max_blocks=4, n_layers=16, n_experts=64)
    assert eldr_exact.n_bins == 64
    assert eldr_exact.bytes_per_block == 1024

    blk0 = np.zeros((32, 16, 4), dtype=np.int32)
    blk0[:, 0, :] = [1, 2, 3, 4]
    blk1 = np.zeros((32, 16, 4), dtype=np.int32)
    blk1[:, 0, :] = [1, 5, 6, 7]
    suffix = np.zeros((16, 16, 4), dtype=np.int32)
    suffix[:, 0, :] = [1, 8, 9, 10]

    eldr_exact.record_block(0, blk0)
    eldr_exact.record_block(1, blk1)
    rp_reconstructed = eldr_exact.reconstruct_rp([0, 1], suffix, layer_idx=0)
    assert rp_reconstructed.sum() == pytest.approx(1.0, abs=1e-6)
    # Expert 1 appeared in every token across blk0+blk1+suffix -> highest reconstructed mass!
    assert int(np.argmax(rp_reconstructed)) == 1
    assert rp_reconstructed[1] > rp_reconstructed[2]


def test_mct1_binary_roundtrip_and_class_lru_replay() -> None:
    train, heldout, _ = mcke.generate_calibrated_ds41_sessions(
        n_train=18,
        n_heldout=9,
        prefill_len=128,
        decode_len=48,
        n_layers=4,
        n_experts=128,
        top_k=4,
        seed=7,
    )
    small_spec = mcke.MoEModelSpec(
        name="test-small-moe",
        n_layers=4,
        n_experts=128,
        top_k=4,
        n_embd=1024,
        n_kv_heads=2,
        head_dim_kv=128,
        kv_bytes_per_elem=2,
        routed_expert_bytes_total=4 * 128 * (1 << 20),
        dense_and_attn_bytes=1 << 29,
    )
    trace = mcke.sessions_to_mct1_trace(heldout, small_spec, ubatch_tokens=4)
    raw = mcke.serialize_mct1_trace(trace)
    assert raw[:4] == b"MCT1"
    parsed = mcke.parse_mct1_bytes(raw)
    assert parsed.n_layer == trace.n_layer
    assert parsed.n_expert_used == trace.n_expert_used
    assert len(parsed.records) == len(trace.records)
    assert parsed.records[0] == trace.records[0]

    predictor = mcke.GCVRidgePredictor(n_layers=4, n_experts=128)
    predictor.fit_all_layers(train)
    idf = mcke._compute_idf_weights(train, 4, 128)

    comp = mcke.replay_class_lru_comparison(
        small_spec,
        heldout,
        predictor,
        idf,
        hbm_budget_frac=0.20,
        cpu_share=0.0,
        ubatch_tokens=4,
        cache_reuse_prefix_frac=0.75,
        block_tokens=32,
    )
    policies = {p["policy"]: p for p in comp["policies"]}
    assert set(policies) == {
        "cold_class_lru",
        "rp_T_warm_seeded_class_lru",
        "rp_T_plus_eldr_cache_reuse",
    }
    for pol in policies.values():
        assert pol["router_masked_experts"] == 0
        assert pol["kld"] == 0.0
        assert pol["hbm_hits"] + pol["pcie_uploads"] + pol["cpu_offload_execs"] == pol["total_expert_requests"]
    assert policies["rp_T_plus_eldr_cache_reuse"]["hbm_hit_rate"] >= policies["cold_class_lru"]["hbm_hit_rate"]


def test_h3_ncnn_lifetime_allocation_pool_and_memory_budget() -> None:
    # Disjoint tensor lifetimes reuse offsets cleanly while overlapping ones do not.
    pool = mcke.AllocationPool(alignment=256)
    lifetimes = [
        mcke.TensorLifetime("persistent", 0, 10, 1024),
        mcke.TensorLifetime("temp_a", 1, 3, 2048),
        mcke.TensorLifetime("temp_b", 4, 6, 2048),  # reuses temp_a's slot!
        mcke.TensorLifetime("overlap_c", 5, 7, 1024),  # overlaps temp_b, stacks above!
    ]
    peak, naive, offsets = pool.plan(lifetimes)
    assert naive == 1024 + 2048 + 2048 + 1024
    assert peak == 1024 + 2048 + 1024
    assert offsets["temp_a"] == offsets["temp_b"]
    assert offsets["overlap_c"] >= offsets["temp_b"] + 2048

    # Two-fence bound >= single layer and equals adjacent pair sum
    assert mcke.two_fence_streaming_pool_bytes([1024, 2048, 512], alignment=256) == 1024 + 2048

    # DS41 -ncmoe 37 fits inside MI210 64 GiB HBM + EPYC 1.13 TB DDR5
    ds41_est = mcke.estimate_hybrid_memory_budget(
        mcke.DS41_SPEC, ncmoe=37, ctx_len=32768, batch_size=1
    )
    assert ds41_est["fits_hbm"] is True
    assert ds41_est["fits_ddr5"] is True
    assert ds41_est["recommended_cascaded_ncmoe"] <= 37
    assert ds41_est["workspace_aliasing_saving_pct"] > 90.0

    # Q38FN -ncmoe 6 fits inside MI210 64 GiB HBM + EPYC 1.13 TB DDR5
    q38_est = mcke.estimate_hybrid_memory_budget(
        mcke.Q38FN_SPEC, ncmoe=6, ctx_len=32768, batch_size=1
    )
    assert q38_est["fits_hbm"] is True
    assert q38_est["fits_ddr5"] is True
    assert q38_est["fully_resident_hbm_gib"] > q38_est["hbm_budget_gib"]


def test_rankserve_miss_path_crossover() -> None:
    hw = mcke.RankServeHardwareModel()
    eb = 16 << 20
    path_lo, lat_lo = hw.miss_path_time_us(eb, 1)
    path_hi, lat_hi = hw.miss_path_time_us(eb, 512)
    assert path_lo == "cpu_exec"
    assert path_hi == "temp_gpu_fetch"
    assert lat_lo == pytest.approx(hw.cpu_exec_time_us(eb, 1))
    assert lat_hi == pytest.approx(hw.pcie_fetch_and_gpu_time_us(eb, 512))
    assert hw.cpu_exec_time_us(eb, 8) < 8 * hw.cpu_exec_time_us(eb, 1)  # sublinear
    assert hw.gpu_resident_time_us(eb, 1) < hw.cpu_exec_time_us(eb, 1)
    assert hw.residency_savings_us(eb, 512) > hw.residency_savings_us(eb, 1) > 0.0
    # Explicit calibration overrides bandwidth
    slow = mcke.RankServeHardwareModel(cpu_exec_us_per_mb=100.0)
    assert slow.cpu_exec_time_us(eb, 1) > hw.cpu_exec_time_us(eb, 1)


def test_rankserve_admission_free_temp_gpu_execution() -> None:
    eb = 16 << 20
    cache = mcke.RankServeCache(capacity_slots=2, expert_bytes=eb, admission_margin=1.25)
    cache.access(0, 1, 1)
    cache.access(0, 2, 1)
    for _ in range(50):
        assert cache.access(0, 1, 1)[0] == "hit"
        assert cache.access(0, 2, 1)[0] == "hit"
    hot = cache.score(0, 1)
    assert hot == pytest.approx(
        mcke.rankserve_savings_per_byte(
            cache._hist[(0, 1)][0], 1.0, eb, cache.hw
        ), rel=0.05,
    )
    before = cache.pcie_bytes
    outcome, lat = cache.access(0, 99, 512)  # transient high-token miss
    assert outcome == "temp_gpu_fetch"
    assert lat == pytest.approx(cache.hw.pcie_fetch_and_gpu_time_us(eb, 512))
    assert cache.temp_gpu_fetches == 1
    assert cache.evictions == 0
    assert cache.resident(0, 1) and cache.resident(0, 2) and not cache.resident(0, 99)
    assert cache.pcie_bytes == before + eb
    # A genuinely hotter expert does get admitted and evicts the colder resident.
    for _ in range(2000):
        cache.access(0, 99, 512)
    assert cache.resident(0, 99)
    assert cache.evictions >= 1


def test_rankserve_equal_budget_replay_and_gate() -> None:
    assert mcke.rankserve_gate_verdict(5.0) == "GO"
    assert mcke.rankserve_gate_verdict(4.99) == "STOP_ON_FUTILITY"
    train, heldout, _ = mcke.generate_calibrated_ds41_sessions(
        n_train=18, n_heldout=9, prefill_len=128, decode_len=48, n_layers=4, n_experts=128, top_k=4, seed=7
    )
    spec = mcke.MoEModelSpec(
        name="test-small-moe", n_layers=4, n_experts=128, top_k=4, n_embd=1024, n_kv_heads=2,
        head_dim_kv=128, kv_bytes_per_elem=2, routed_expert_bytes_total=4 * 128 * (1 << 20),
        dense_and_attn_bytes=1 << 29,
    )
    pred = mcke.GCVRidgePredictor(n_layers=4, n_experts=128)
    pred.fit_all_layers(train)
    idf = mcke._compute_idf_weights(train, 4, 128)
    rep = mcke.replay_rankserve_comparison(spec, heldout, pred, idf, hbm_budget_mib=96)
    assert rep["kld_delta"] == 0.0
    assert rep["n_sessions"] == 9
    assert rep["n_tokens"] == 9 * 48
    assert rep["n_expert_activations"] > 0
    assert rep["hbm_budget_mib"] == 96
    assert set(rep["policies"]) == {"class_lru", "keep_warm", "rankserve"}
    for st in rep["policies"].values():
        for k in ("hit_rate", "pcie_bytes", "temp_gpu_fetches", "cpu_exec_misses", "projected_tpot_ms",
                  "tpot_speedup_vs_class_lru_pct", "tpot_speedup_vs_keep_warm_pct"):
            assert k in st
    assert rep["policies"]["class_lru"]["tpot_speedup_vs_class_lru_pct"] == 0.0
    assert rep["gate_verdict"] in {"GO", "STOP_ON_FUTILITY"}
    assert rep["gate"]["verdict"] == mcke.rankserve_gate_verdict(rep["gate"]["projected_tpot_gain_pct"])

    c24 = mcke.build_c24_cpushare_collapse_diagnosis_spec()
    assert c24["task_id"] == "C24-MOE-CACHE-CPUSHARE-SMOKE"
    assert c24["observed"]["tpot_delta_pct"] == -86.6
    assert c24["bounded_checks"]["cpu_share_sweep"] == [0.0, 0.1, 0.25, 0.5]
    assert {"barrier_time_us", "pcie_bytes"} <= set(c24["bounded_checks"]["counters"])


def test_real_inf72_q38fn_replay_smoke() -> None:
    if not mcke.INF72_RT1_Q38FN_ROOT.is_dir():
        pytest.skip("INF-72-RT1 archive not present")
    report = mcke.run_full_offline_evaluation(
        q38fn_root=mcke.INF72_RT1_Q38FN_ROOT,
        verify_sha256=False,
        max_layers_q38fn=4,
    )
    assert report["invariants"]["router_masked_experts"] == 0
    assert report["invariants"]["kld"] == 0.0
    assert report["models"]["q38fn"]["trace_provenance"]["trace_source_kind"] == "real_retained_inf72_rt1_shards"
    assert "/tmp/" not in json.dumps(report)


# ---------------------------------------------------------------------------
# DS41-VERIFY-3-HYBRID-STATIC-PARITY-1 (P4): critical-path hybrid static scorer
# ---------------------------------------------------------------------------

DS41_EB = mcke.DS41_SPEC.bytes_per_expert


def _rec(layer: int, ids: tuple[int, ...], n_used: int = 1) -> "mcke.MCT1Record":
    return mcke.MCT1Record(layer=layer, n_used=n_used, ids=ids)


def test_hybrid_pcie_vs_ddr5_break_even_21_uses() -> None:
    hw = mcke.HybridCriticalPathModel()
    assert DS41_EB == 18_800_640  # 18.8 MB DS41 MXFP4 expert
    assert hw.pcie_copy_us(DS41_EB) == pytest.approx(783.36, abs=0.01)
    cpu = hw.cpu_expert_us(DS41_EB, 1)
    assert 35.0 <= cpu <= 39.0
    assert 20.0 <= hw.pcie_vs_ddr5_ratio(DS41_EB) <= 22.0
    assert hw.break_even_uses(DS41_EB) == 21
    # Across the 35-39 us DDR5 band: 20-22x ratio, 21-23 uses to break even.
    for cpu_us in (35.0, 39.0):
        m = mcke.HybridCriticalPathModel(ddr5_bw_gb_s=DS41_EB / (cpu_us * 1e3))
        assert 20.0 <= m.pcie_vs_ddr5_ratio(DS41_EB) <= 22.5
        assert 21 <= m.break_even_uses(DS41_EB) <= 23
    # Net of resident-GPU time the bar is even higher.
    assert hw.net_break_even_uses(DS41_EB) > hw.break_even_uses(DS41_EB)
    assert math.isinf(mcke.HybridCriticalPathModel(gpu_hbm_bw_gb_s=1.0).net_break_even_uses(DS41_EB))
    assert hw.pcie_copy_us(0) == 0.0


def test_hybrid_ddr5_contention_and_sublinear_cpu_scaling() -> None:
    hw = mcke.HybridCriticalPathModel()
    base = hw.cpu_expert_us(DS41_EB, 1)
    contended = hw.cpu_expert_us(DS41_EB, 1, concurrent_pcie_gb_s=24.0)
    assert contended == pytest.approx(base * 500.0 / 476.0)
    # Bandwidth floor: contention never drives DDR5 to zero.
    assert hw.effective_ddr5_bw_gb_s(1e9) == pytest.approx(500.0 * hw.min_ddr5_fraction)
    rows = hw.sublinear_cpu_scaling(DS41_EB)
    assert rows[0]["efficiency"] == pytest.approx(1.0)
    effs = [r["efficiency"] for r in rows]
    assert all(b > a for a, b in zip(effs, effs[1:]))  # weight-once => sublinear
    lin = mcke.HybridCriticalPathModel(cpu_token_exponent=1.0).sublinear_cpu_scaling(DS41_EB)
    assert all(r["efficiency"] == pytest.approx(1.0) for r in lin)


def test_cox_moe_micro_batch_reread_guard() -> None:
    ids = (5, 7, 5, 9, 5, 7, -1)
    assert mcke.group_micro_batch(ids, True) == [(5, 3), (7, 2), (9, 1)]
    assert sorted(mcke.group_micro_batch(ids, False)) == [(5, 1)] * 3 + [(7, 1)] * 2 + [(9, 1)]
    recs = [_rec(0, ids[:6], n_used=2)]
    g = mcke.HybridStaticPlacementScorer(recs, 1000, reread_guard=True)
    u = mcke.HybridStaticPlacementScorer(recs, 1000, reread_guard=False)
    assert g.reread_bytes_avoided == 3000 and u.reread_bytes_avoided == 0
    assert g.hit_rates(set())["bytes_read"] == 3000
    assert u.hit_rates(set())["bytes_read"] == 6000  # double-counted re-reads without guard
    assert g.step_tokens == [3]
    assert g.set_placement(set()) < u.set_placement(set())
    # key->step index never duplicates a step for repeated ids.
    assert u.key_steps[(0, 5)] == [0]


def test_cox_guard_prevents_on_demand_intra_batch_thrash() -> None:
    hw = mcke.HybridCriticalPathModel()
    recs = [_rec(0, (1, 2, 1, 2), n_used=1)]
    guarded = mcke.replay_on_demand_pcie_lru(recs, 100, 100, hw, reread_guard=True)
    thrash = mcke.replay_on_demand_pcie_lru(recs, 100, 100, hw, reread_guard=False)
    assert guarded["pcie_bytes"] == 200
    assert thrash["pcie_bytes"] == 400  # 1-slot LRU thrashes between siblings of one micro-batch
    assert thrash["count_weighted_hit_rate"] == 0.0


def test_byte_weighted_vs_count_weighted_rt7_hit_rates() -> None:
    # Layer 0 experts are 10x larger than layer 1 experts (mixed-quant RT-7 style).
    recs = [_rec(0, (0,)), _rec(1, (0,)), _rec(1, (1,)), _rec(1, (2,))]
    sc = mcke.HybridStaticPlacementScorer(recs, [1000, 100])
    hr = sc.hit_rates({(0, 0)})
    assert hr["count_weighted_hit_rate"] == pytest.approx(0.25)
    assert hr["byte_weighted_hit_rate"] == pytest.approx(1000 / 1300, abs=1e-6)
    hr2 = sc.hit_rates({(1, 0), (1, 1), (1, 2)})
    assert hr2["count_weighted_hit_rate"] == pytest.approx(0.75)
    assert hr2["byte_weighted_hit_rate"] == pytest.approx(300 / 1300, abs=1e-6)
    assert sc.hit_rates(set())["byte_weighted_hit_rate"] == 0.0
    assert mcke.HybridStaticPlacementScorer([], 100).hit_rates(set())["count_weighted_hit_rate"] == 0.0


def test_critical_path_is_max_cpu_gpu_plus_activation() -> None:
    hw = mcke.HybridCriticalPathModel(activation_bytes_per_token=24_000)  # 1 us/token over PCIe
    sc = mcke.HybridStaticPlacementScorer([_rec(0, (0, 1, 2), n_used=3)], DS41_EB, hw)
    cpu1, gpu1 = hw.cpu_expert_us(DS41_EB), hw.gpu_expert_us(DS41_EB)
    assert sc.set_placement(set()) == pytest.approx(3 * cpu1)
    assert sc.set_placement({(0, 0)}) == pytest.approx(max(2 * cpu1, gpu1 + 1.0))
    assert sc.set_placement({(0, 0), (0, 1), (0, 2)}) == pytest.approx(3 * gpu1)  # no split => no act
    assert hw.activation_us(0) == 0.0


def test_greedy_respects_byte_budget_and_whole_layer_baseline() -> None:
    recs = [_rec(il, (e,)) for il in range(4) for e in range(4) for _ in range(e + 1)]
    sc = mcke.HybridStaticPlacementScorer(recs, 100)
    res = sc.greedy_placement(250)
    assert len(res) == 2 and sc.placement_bytes(res) <= 250
    assert all(k[1] == 3 for k in res)  # hottest experts first
    wl = mcke.whole_layer_placement(4, 4, 100, 850)
    assert wl == {(il, e) for il in (2, 3) for e in range(4)}  # last layers, full banks
    assert mcke.whole_layer_placement(4, 4, 100, 399) == set()
    assert mcke.whole_layer_placement(2, 2, [100, 10], 25) == {(1, 0), (1, 1)}


def test_moepic_local_exchange_improves_over_first_order_greedy() -> None:
    # X steps use {x1, x2} jointly (split => activation cost), Y steps use {y} alone.
    hw = mcke.HybridCriticalPathModel(activation_bytes_per_token=24_000 * 100)  # 100 us act penalty
    recs = [_rec(0, (1, 2), n_used=2) for _ in range(3)] + [_rec(1, (7,)) for _ in range(2)]
    sc = mcke.HybridStaticPlacementScorer(recs, DS41_EB, hw)
    greedy = sc.greedy_placement(DS41_EB)
    assert greedy & {(0, 1), (0, 2)}  # first-order picks a hot X expert
    g_us = sc.set_placement(greedy)
    log = sc.moepic_local_exchange(DS41_EB, max_rounds=8)
    assert log["accepted_swaps"] >= 1
    assert sc.resident == {(1, 7)}
    assert sc.total_us < g_us
    assert sc.total_us == pytest.approx(sc.set_placement(set(sc.resident)))  # incremental == full recompute
    assert sc.placement_bytes(sc.resident) <= DS41_EB


def test_moepic_rollback_restores_exact_state() -> None:
    hw = mcke.HybridCriticalPathModel()
    recs = [_rec(0, (1,)) for _ in range(5)] + [_rec(0, (2,))]
    sc = mcke.HybridStaticPlacementScorer(recs, DS41_EB, hw)
    sc.set_placement({(0, 1)})
    before = (sc.total_us, list(sc._cpu), list(sc._gpu), list(sc._step_us), set(sc.resident))
    ok, delta = sc.try_exchange((0, 1), (0, 2))  # worse: evicts the hotter expert
    assert not ok and delta > 0
    assert (sc.total_us, sc._cpu, sc._gpu, sc._step_us, sc.resident) == before
    log = sc.moepic_local_exchange(DS41_EB, max_rounds=4)
    assert log["accepted_swaps"] == 0 and log["rolled_back_swaps"] >= 1
    assert sc.resident == {(0, 1)} and log["improvement_us"] == 0.0


def test_slow_epoch_migration_charges_contention() -> None:
    hw = mcke.HybridCriticalPathModel()
    recs = [_rec(0, (1,)) for _ in range(4)] + [_rec(0, (2,)) for _ in range(40)]
    out = mcke.replay_slow_epoch_placement(recs, DS41_EB, DS41_EB, {(0, 1)}, hw, epoch_steps=4)
    assert out["migrated_bytes"] == DS41_EB  # hot set moved 1 -> 2 once
    static = mcke.HybridStaticPlacementScorer(recs, DS41_EB, hw)
    static_us = static.set_placement({(0, 1)})
    assert out["total_us"] < static_us  # adapting beats a stale static set over a long epoch
    contended = hw.cpu_expert_us(DS41_EB, 1, hw.pcie_bw_gb_s)
    # first 4 steps resident GPU; then contended CPU while copy in flight
    assert out["total_us"] > 4 * hw.gpu_expert_us(DS41_EB) + contended


def test_hybrid_static_equal_hbm_rankings_on_heldout_ds41() -> None:
    train, heldout, _info = mcke.generate_calibrated_ds41_sessions(
        n_train=6, n_heldout=3, prefill_len=16, decode_len=16, n_layers=4, n_experts=384, top_k=6, seed=7,
    )
    rep = mcke.replay_hybrid_static_comparison(
        mcke.DS41_SPEC, train, heldout, residual_hbm_gib=(4.0, 24.0), moepic_rounds=4, epoch_steps=64,
    )
    assert rep["task_id"] == "DS41-VERIFY-3-HYBRID-STATIC-PARITY-1"
    assert rep["pcie_break_even"]["break_even_uses"] == 21
    assert len(rep["budgets"]) == 2
    for b in rep["budgets"]:
        arms = b["arms"]
        assert set(b["ranking"]) == set(arms) == {
            "all_cpu", "whole_layer_ncmoe", "static_hot_greedy", "static_hot_moepic",
            "slow_epoch_hot", "on_demand_pcie_lru_closed",
        }
        for a in arms.values():
            assert a["hbm_bytes"] <= b["effective_budget_bytes"] + 1
        ex = arms["static_hot_moepic"]["moepic"]
        assert ex["final_us"] <= ex["start_us"]  # exchange never worsens the fit-trace critical path
        # On-demand PCIe paging (~21-use break-even) loses to exact CPU cold execution.
        assert arms["on_demand_pcie_lru_closed"]["total_us"] > arms["static_hot_greedy"]["total_us"]
        assert arms["static_hot_greedy"]["total_us"] <= arms["all_cpu"]["total_us"]
        assert 0.0 <= arms["static_hot_greedy"]["byte_weighted_hit_rate"] <= 1.0
    assert rep["gate"]["verdict"] == mcke.hybrid_static_verdict(rep["gate"]["best_static_speedup"])
    assert mcke.hybrid_static_verdict(1.05) == "PROMOTE_STATIC_HOT_HBM"
    assert mcke.hybrid_static_verdict(1.049) == "RETAIN_WHOLE_LAYER_NCMOE"
    json.dumps(rep)


def test_hybrid_static_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(residual, reread_guard=True):
        return {"task_id": mcke.HYBRID_STATIC_TASK_ID, "residual": list(residual), "guard": reread_guard}

    monkeypatch.setattr(mcke, "run_hybrid_static_offline_evaluation", fake)
    out = tmp_path / "h.json"
    assert mcke.main(["--hybrid-static-output", str(out), "--residual-hbm-gib", "8", "--no-reread-guard"]) == 0
    data = json.loads(out.read_text())
    assert data == {"task_id": mcke.HYBRID_STATIC_TASK_ID, "residual": [8.0], "guard": False}
