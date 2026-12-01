"""Unit tests for INF70-TWOLINE offline CPU decode two-line roofline analyzer."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from scripts.benchmark.inf70_twoline_fit import (
    ERA_E21_NOV_PRE_RESET,
    ERA_E21_PREBIOS_DDR5_4800,
    ERA_E22,
    DecodePoint,
    EraFenceError,
    HygieneError,
    ModelByteProfile,
    build_inf70_twoline_receipt,
    classify_fit_residual,
    compute_kv_bytes_read,
    decide_ak_priority,
    fit_linear_twoline,
    parse_gguf_active_weights,
    validate_receipt_hygiene,
)


def _mk_point(
    label: str,
    x_gb: float,
    ms_per_tok: float,
    *,
    era: str = ERA_E22,
    threads: int = 48,
    numa_policy: str = "half_01_interleave01",
    is_moe: bool = False,
    is_serving_model: bool = True,
    ctx_tokens: int = 0,
) -> DecodePoint:
    return DecodePoint(
        label=label,
        model_id=label,
        era=era,
        threads=threads,
        numa_policy=numa_policy,
        x_gb=x_gb,
        tps=1000.0 / ms_per_tok,
        ms_per_tok=ms_per_tok,
        is_moe=is_moe,
        is_serving_model=is_serving_model,
        serving_role="test_role",
        quant_family="Q8_0",
        ctx_tokens=ctx_tokens,
        source_ref="unit_test",
    )


def _write_gguf_str(buf: bytearray, s: str) -> None:
    enc = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(enc)))
    buf.extend(enc)


def _build_synthetic_gguf(path: Path) -> None:
    """Create a minimal valid GGUF v3 header with trunk, MTP, MoE, and gather tables."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, b""),  # handled specially below
        ("testmoe.expert_count", 4, struct.pack("<I", 8)),
        ("testmoe.expert_used_count", 4, struct.pack("<I", 2)),
        ("testmoe.full_attention_interval", 4, struct.pack("<I", 2)),
        ("testmoe.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("testmoe.attention.key_length", 4, struct.pack("<I", 128)),
    ]
    # Tensors: (name, dims, ggml_type_id)
    # Type 0 = F32 (4 B/elem), Type 8 = Q8_0 (34 B / 32 elems)
    tensors: list[tuple[str, list[int], int]] = [
        ("token_embd.weight", [32, 100], 8),  # gather-only, untied -> excluded
        ("output.weight", [32, 100], 8),  # 100 * 34 = 3,400 B -> lm_head
        ("blk.0.attn_q.weight", [64, 10], 0),  # 640 * 4 = 2,560 B -> dense
        ("blk.0.ffn_gate_shexp.weight", [32, 10], 8),  # 10 * 34 = 340 B -> dense (shexp!)
        ("blk.0.ffn_gate_exps.weight", [32, 16, 8], 8),  # 128 * 34 = 4,352 B -> routed (2/8 = 1,088 B)
        ("blk.1.attn_q.weight", [64, 10], 0),  # 2,560 B -> dense
        ("blk.1.engram_embd.weight", [32, 1000], 8),  # gather-only -> excluded
        ("blk.1.engram_kv.weight", [32, 20], 8),  # 20 * 34 = 680 B -> dense linear proj!
        ("blk.2.nextn.eh_proj.weight", [64, 100], 0),  # MTP block -> entire blk.2 excluded!
        ("blk.2.attn_q.weight", [64, 100], 0),  # MTP block -> excluded!
    ]

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version
    buf.extend(struct.pack("<Q", len(tensors)))
    buf.extend(struct.pack("<Q", len(kvs)))

    for k, vtype, raw in kvs:
        _write_gguf_str(buf, k)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:
            _write_gguf_str(buf, "testmoe")
        else:
            buf.extend(raw)

    offset = 0
    for name, dims, tt in tensors:
        _write_gguf_str(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<I", tt))
        buf.extend(struct.pack("<Q", offset))
        offset += 64

    path.write_bytes(bytes(buf))


class TestSyntheticLinearRecovery:
    def test_exact_line1_recovery(self) -> None:
        # True law: ms/tok = 6.5 + 5.0 * active_weight_GB  -> BW = 200 GB/s (80% of 250 GB/s)
        true_a = 6.5
        true_b = 5.0
        xs = [1.0, 3.0, 6.0, 15.0]
        pts = [
            _mk_point(f"M{i}", x, true_a + true_b * x, is_moe=(x < 8.0))
            for i, x in enumerate(xs)
        ]
        res = fit_linear_twoline(
            fit_id="SYNTH_LINE1",
            line_kind="line1_model_sweep",
            points=pts,
            stream_ceiling_gbs=250.0,
        )
        assert res.n_points == 4
        assert res.intercept_ms == pytest.approx(6.5, abs=1e-4)
        assert res.slope_ms_per_gb == pytest.approx(5.0, abs=1e-4)
        assert res.implied_bw_gbs == pytest.approx(200.0, abs=1e-2)
        assert res.pct_of_stream == pytest.approx(80.0, abs=1e-2)
        assert res.r2 == pytest.approx(1.0, abs=1e-6)
        assert res.max_abs_rel_resid_pct == pytest.approx(0.0, abs=1e-6)
        assert res.residual_status == "STOP_ON_ANSWER_LE_5PCT"
        # M0 (1 GB -> 11.5 ms, a_share=56.5%) and M1 (3 GB -> 21.5 ms, a_share=30.2%) > 15%
        assert res.decision_verdict == "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"

    def test_exact_line2_ctx_sweep_recovery(self) -> None:
        # True law: ms/tok = 40.0 + 12.5 * kv_gb -> KV BW = 80 GB/s (64% of 125 GB/s)
        kv_gbs = [0.0, 0.08, 0.24, 0.40]
        pts = [
            _mk_point(f"d{i}", kv, 40.0 + 12.5 * kv, threads=24, ctx_tokens=i * 8192)
            for i, kv in enumerate(kv_gbs)
        ]
        res = fit_linear_twoline(
            fit_id="SYNTH_LINE2",
            line_kind="line2_ctx_sweep",
            points=pts,
            stream_ceiling_gbs=125.0,
        )
        assert res.intercept_ms == pytest.approx(40.0, abs=1e-4)
        assert res.slope_ms_per_gb == pytest.approx(12.5, abs=1e-4)
        assert res.implied_bw_gbs == pytest.approx(80.0, abs=1e-2)
        assert res.pct_of_stream == pytest.approx(64.0, abs=1e-2)
        assert res.residual_status == "STOP_ON_ANSWER_LE_5PCT"
        assert res.decision_verdict == "STOP_ON_ANSWER_LE_5PCT"


class TestResidualClassificationAndDecisionRule:
    @pytest.mark.parametrize(
        ("n_points", "max_resid", "expected"),
        [
            (2, 0.0, "PARTIAL_NEED_MISSING_POINTS"),
            (3, 0.0, "STOP_ON_ANSWER_LE_5PCT"),
            (3, 5.0, "STOP_ON_ANSWER_LE_5PCT"),
            (3, 5.001, "MODERATE_LINEAR_5_TO_15PCT"),
            (4, 15.0, "MODERATE_LINEAR_5_TO_15PCT"),
            (4, 15.001, "NONLINEAR_FUTILITY_GT_15PCT"),
        ],
    )
    def test_residual_threshold_boundaries(
        self, n_points: int, max_resid: float, expected: str
    ) -> None:
        assert classify_fit_residual(n_points, max_resid) == expected

    def test_two_points_yields_partial(self) -> None:
        pts = [_mk_point("M1", 2.0, 20.0), _mk_point("M2", 10.0, 60.0)]
        res = fit_linear_twoline("TWO_PTS", "line1_model_sweep", pts, 250.0)
        assert res.residual_status == "PARTIAL_NEED_MISSING_POINTS"
        assert res.decision_verdict == "PARTIAL_NEED_MISSING_POINTS"

    def test_nonlinear_futility_gt_15pct_overrides_decision(self) -> None:
        # Strong curvature: small model has huge dequant spike -> residual > 15%
        pts = [
            _mk_point("M1", 1.0, 10.0),
            _mk_point("M2", 3.0, 42.0),
            _mk_point("M3", 6.0, 38.0),
            _mk_point("M4", 12.0, 70.0),
        ]
        res = fit_linear_twoline("NONLINEAR", "line1_model_sweep", pts, 250.0)
        assert res.max_abs_rel_resid_pct > 15.0
        assert res.residual_status == "NONLINEAR_FUTILITY_GT_15PCT"
        assert res.decision_verdict == "NONLINEAR_FUTILITY_GT_15PCT"

    def test_bytes_first_when_all_serving_models_le_15pct(self) -> None:
        # a = 3.0 ms, b = 10.0 ms/GB on 3.0 GB (33 ms -> 9.09%), 8.0 GB (83 ms -> 3.61%), 16.0 GB (163 ms -> 1.84%)
        pts = [
            _mk_point("S1", 3.0, 33.0, is_serving_model=True),
            _mk_point("S2", 8.0, 83.0, is_serving_model=True),
            _mk_point("S3", 16.0, 163.0, is_serving_model=True),
        ]
        res = fit_linear_twoline("BYTES_FIRST", "line1_model_sweep", pts, 125.0)
        assert res.residual_status == "STOP_ON_ANSWER_LE_5PCT"
        assert res.decision_verdict == "CONFIRM_BYTES_FIRST"
        for share in res.serving_model_shares.values():
            assert share["intercept_share_pct"] <= 15.0
            assert share["model_verdict"] == "CONFIRM_BYTES_FIRST"

    def test_barrier_priority_when_serving_model_gt_15pct_and_projected_eval(self) -> None:
        # a = 8.0 ms, b = 10.0 ms/GB; exact boundary check + projected model eval (measured=None)
        pts = [
            _mk_point("C1", 2.0, 28.0, is_serving_model=False),
            _mk_point("C2", 5.0, 58.0, is_serving_model=False),
            _mk_point("C3", 15.0, 158.0, is_serving_model=False),
        ]
        res = fit_linear_twoline(
            "BARRIER_PRIO",
            "line1_model_sweep",
            pts,
            125.0,
            serving_eval_models={
                "SmallMoE_projected": (3.2, None),  # 8 / 40 = 20.0% > 15%
                "BigDense_projected": (27.2, None),  # 8 / 280 = 2.86% <= 15%
            },
        )
        assert res.residual_status == "STOP_ON_ANSWER_LE_5PCT"
        assert res.decision_verdict == "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
        s_moe = res.serving_model_shares["SmallMoE_projected"]
        s_dense = res.serving_model_shares["BigDense_projected"]
        assert s_moe["ms_source"] == "fitted_projection"
        assert s_moe["intercept_share_pct"] == pytest.approx(20.0, abs=0.05)
        assert s_moe["model_verdict"] == "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
        assert s_dense["intercept_share_pct"] == pytest.approx(2.86, abs=0.05)
        assert s_dense["model_verdict"] == "CONFIRM_BYTES_FIRST"

    def test_decision_exact_15pct_boundary(self) -> None:
        assert (
            decide_ak_priority("STOP_ON_ANSWER_LE_5PCT", {"M": {"intercept_share_pct": 15.0}})
            == "CONFIRM_BYTES_FIRST"
        )
        assert (
            decide_ak_priority("STOP_ON_ANSWER_LE_5PCT", {"M": {"intercept_share_pct": 15.01}})
            == "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
        )


class TestEraFenceAndTopologyGuard:
    def test_rejects_mixing_e21_prebios_and_e22(self) -> None:
        pts = [
            _mk_point("E22_A", 2.0, 20.0, era=ERA_E22, threads=48),
            _mk_point("E22_B", 6.0, 40.0, era=ERA_E22, threads=48),
            _mk_point("E21_C", 12.0, 120.0, era=ERA_E21_PREBIOS_DDR5_4800, threads=48),
        ]
        with pytest.raises(EraFenceError, match="ERA_FENCE_VIOLATION"):
            fit_linear_twoline("MIXED_ERA", "line1_model_sweep", pts, 248.8)

    def test_rejects_mixing_e21_nov_prereset_and_e22(self) -> None:
        pts = [
            _mk_point("E22_A", 2.0, 20.0, era=ERA_E22, threads=48),
            _mk_point("E21_B", 6.0, 50.0, era=ERA_E21_NOV_PRE_RESET, threads=48),
            _mk_point("E22_C", 12.0, 70.0, era=ERA_E22, threads=48),
        ]
        with pytest.raises(EraFenceError, match="ERA_FENCE_VIOLATION"):
            fit_linear_twoline("MIXED_ERA_NOV", "line1_model_sweep", pts, 248.8)

    def test_rejects_mixing_thread_counts(self) -> None:
        pts = [
            _mk_point("T24", 3.0, 39.0, era=ERA_E22, threads=24),
            _mk_point("T48_A", 6.0, 43.0, era=ERA_E22, threads=48),
            _mk_point("T48_B", 13.0, 73.0, era=ERA_E22, threads=48),
        ]
        with pytest.raises(EraFenceError, match="TOPOLOGY_MISMATCH"):
            fit_linear_twoline("MIXED_THREADS", "line1_model_sweep", pts, 248.8)


class TestKvAndGgufByteCalculations:
    def test_a3b_hybrid_gdn_kv_bytes(self) -> None:
        a3b = ModelByteProfile(
            model_id="A3B",
            arch="qwen35moe",
            is_moe=True,
            n_trunk_layers=40,
            n_full_attn_layers=10,
            n_kv_heads=2,
            head_dim=256,
            indexer_key_length=0,
            indexer_top_k=0,
            n_experts=256,
            n_expert_used=8,
            dense_gb=1.586,
            active_routed_gb=1.070,
            lm_head_gb=0.540,
            active_decode_gb=3.196,
            tied_lm_head=False,
            quant_family="Q8_0",
            source_verification="test",
        )
        # 10 * 2 * 256 * (34/32 * 2) = 10,880 B/tok
        assert compute_kv_bytes_read(a3b, 1, "q8_0", "q8_0") == pytest.approx(10880.0)
        # 10 * 2 * 256 * 4 = 20,480 B/tok
        assert compute_kv_bytes_read(a3b, 1, "f16", "f16") == pytest.approx(20480.0)
        assert compute_kv_bytes_read(a3b, 0, "q8_0", "q8_0") == 0.0

    def test_q38fn_dense_vs_sparse_topk_kv_plus_indexer(self) -> None:
        q38 = ModelByteProfile(
            model_id="Q38FN",
            arch="qwen4exp",
            is_moe=True,
            n_trunk_layers=48,
            n_full_attn_layers=12,
            n_kv_heads=2,
            head_dim=256,
            indexer_key_length=128,
            indexer_top_k=2048,
            n_experts=512,
            n_expert_used=10,
            dense_gb=4.155,
            active_routed_gb=1.163,
            lm_head_gb=0.521,
            active_decode_gb=5.839,
            tied_lm_head=False,
            quant_family="UD-IQ4_XS",
            source_verification="test",
        )
        # Dense FA: 12 * (2*2*256 + 128) * (34/32) = 13,056 + 1,632 = 14,688 B/tok
        assert compute_kv_bytes_read(q38, 1, "q8_0", "q8_0", False) == pytest.approx(14688.0)
        assert compute_kv_bytes_read(q38, 1, "f16", "f16", False) == pytest.approx(27648.0)
        # Sparse top-k at L=16384: main KV capped at 2048, indexer scans full 16384
        expected_sparse = 13056.0 * 2048 + 1632.0 * 16384
        assert compute_kv_bytes_read(q38, 16384, "q8_0", "q8_0", True) == pytest.approx(
            expected_sparse
        )
        with pytest.raises(ValueError, match="non-negative"):
            compute_kv_bytes_read(q38, -1)

    def test_parse_gguf_active_weights_excludes_mtp_and_gather_tables(self, tmp_path: Path) -> None:
        gguf = tmp_path / "synthetic.gguf"
        _build_synthetic_gguf(gguf)
        prof = parse_gguf_active_weights([gguf], model_id="synth", quant_family="Q8_0")
        assert prof.arch == "testmoe"
        assert prof.is_moe is True
        assert prof.n_trunk_layers == 2  # blk.2 MTP excluded
        assert prof.n_full_attn_layers == 1  # 2 // 2
        assert prof.tied_lm_head is False
        # dense = 2560 + 340 (shexp) + 2560 + 680 (engram_kv) = 6,140 B
        # active_routed = 4352 * (2/8) = 1,088 B
        # lm_head = 3,400 B (output.weight; token_embd & engram_embd excluded)
        # total = 10,628 B = 0.000010628 GB -> rounds to 0.000011 GB
        assert prof.dense_gb == pytest.approx(round(6140 / 1e9, 6))
        assert prof.active_routed_gb == pytest.approx(round(1088 / 1e9, 6))
        assert prof.lm_head_gb == pytest.approx(round(3400 / 1e9, 6))
        assert prof.active_decode_gb == pytest.approx(round(10628 / 1e9, 6))


class TestReceiptHygieneAndLiveArtifact:
    def test_hygiene_rejects_tmp_and_huge_int_and_nan(self) -> None:
        validate_receipt_hygiene({"ok": True, "val": 99_999_999_999, "path": "data/foo.json"})
        with pytest.raises(HygieneError, match="/tmp/"):
            validate_receipt_hygiene({"bad_path": "/tmp/scratch.json"})
        with pytest.raises(HygieneError, match="10\\^11"):
            validate_receipt_hygiene({"nested": [{"raw_bytes": 100_000_000_000}]})
        with pytest.raises(HygieneError, match="non-finite"):
            validate_receipt_hygiene({"bad_float": float("inf")})

    def test_live_offline_receipt_passes_era_fence_and_hygiene(self) -> None:
        research_root = Path(__file__).resolve().parents[3]
        receipt = build_inf70_twoline_receipt(research_root=research_root)
        validate_receipt_hygiene(receipt)

        # Verify every E22 fit is strictly E22, and every E21 fit is strictly E21
        for k, fit in receipt["e22_primary_fits"].items():
            if isinstance(fit, dict) and "era" in fit:
                assert fit["era"] == ERA_E22, f"Non-E22 era in e22_primary_fits[{k}]"
        for k, fit in receipt["e21_historical_comparison_separate_era"].items():
            if isinstance(fit, dict) and "era" in fit:
                assert fit["era"] != ERA_E22, f"E22 leaked into E21 table[{k}]"

        # Verify primary E22 stop-on-answer fits and predeclared decision
        f24 = receipt["e22_primary_fits"]["line1_24t_node1_pooled_5models"]
        f48 = receipt["e22_primary_fits"]["line1_48t_half_bw_bound_3models"]
        fl2 = receipt["e22_primary_fits"]["line2_24t_node1_a3b_strict_server_3depths"]
        assert f24["residual_status"] == "STOP_ON_ANSWER_LE_5PCT"
        assert f48["residual_status"] == "STOP_ON_ANSWER_LE_5PCT"
        assert fl2["residual_status"] == "STOP_ON_ANSWER_LE_5PCT"
        assert receipt["verdict"]["overall_ak_seed_decision"] == (
            "PRIORITIZE_BARRIER_THREADPOOL_OVER_BYTES"
        )

        # Verify durable receipt on disk matches hygiene rules if already written
        disk_receipt = research_root / "data/c26-campaign-20261130/INF70-TWOLINE.json"
        if disk_receipt.is_file():
            raw_text = disk_receipt.read_text()
            assert "/tmp/" not in raw_text
            validate_receipt_hygiene(json.loads(raw_text))
