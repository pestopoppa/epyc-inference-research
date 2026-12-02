#!/usr/bin/env python3
"""Tests for MOE-CACHE-KEEP-ELDR-1: GCV ridge r_p T, ELDR int8 block cache, ClassLRU, and h3-ncnn memory budget."""
from __future__ import annotations

import json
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
