import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.runbook import g0_classifier as g0  # noqa: E402
from scripts.kernel_rnd.runbook import gap_budget as gb  # noqa: E402
from scripts.kernel_rnd.runbook import m_step as ms  # noqa: E402
from scripts.kernel_rnd.runbook import self_hash  # noqa: E402


def test_moe_union_scaling_and_asymmetric_kv():
    spec = {"n_experts": 256, "active_experts_per_tok": 8, "expert_params": 3200,
            "n_moe_layers": 2, "n_attn_layers": 3, "n_head_kv": 4, "head_dim": 64,
            "kv_quant_k": "Q8_0", "kv_quant_v": "Q4_0"}
    one = ms.compute_m_step(spec, 1, 100)
    eight = ms.compute_m_step(spec, 8, 100)
    assert one["moe_weight_bytes"] == pytest.approx(8 * 3200 * 2 * 34 / 32)
    union = 256 * (1 - (1 - 8 / 256) ** 8)
    assert eight["moe_weight_bytes"] == pytest.approx(union * 3200 * 2 * 34 / 32)
    assert one["kv_bytes"] == pytest.approx(3 * 100 * 4 * 64 * (34 + 18) / 32)
    capped = ms.compute_m_step({**spec, "sparse_kv_topk": 10}, 1, 100)
    assert capped["kv_bytes"] == pytest.approx(one["kv_bytes"] / 10)


def test_roofline_three_ceilings_and_impossible():
    r = ms.compute_roofline(1e9, 625, "mi210")
    assert r["eff_conservative"] == pytest.approx(0.5)
    assert r["eff_achievable"] == pytest.approx(625 / 1433)
    assert r["eff_sheet"] == pytest.approx(625 / 1638)
    assert r["bw_floor_us"] == pytest.approx(800)
    assert not r["impossible_flag"]
    assert ms.compute_roofline(1e9, 1800, "mi210")["impossible_flag"]


def test_targets():
    assert ms.compute_target_efficiency("moe", "decode", 0.5)["target_eff"] == pytest.approx(.45)
    for arch, pair in ms.ALPHA_MI210.items():
        for regime, alpha in pair.items():
            prior = ms.compute_target_efficiency(arch, regime)
            assert prior["rough_prior_never_overrides_skip_rule"]
            if alpha is None:
                assert (arch, regime) == ("longctx_fa_op", "R1") and prior["target_eff"] is None
            else:
                band = [x * alpha for x in ms.CUDA_REF_BANDS[arch]]
                assert prior["target_eff"] == pytest.approx(band)
    custom = ms.compute_target_efficiency("moe", "R2", cuda_ref_band=(1.0, 2.0))
    assert custom["target_eff"] == pytest.approx([0.5, 1.0])


def test_m_step_cli(tmp_path, capsys):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"dense_weight_bytes": 1e9}))
    assert ms.main(["--spec", str(spec), "--steps-per-s", "10"]) == 0
    assert json.loads(capsys.readouterr().out)["roofline"]["achieved_gbps"] == 10


TIMING = {"t_wall_us": 1000, "gpu_busy_us": 800, "host_bubble_us": 150,
          "launch_us": 50, "bw_floor_us": 400, "graph_breaks": 1}


def test_gpu_dual_capture_normalizes(tmp_path):
    csv = tmp_path / "t.csv"
    # Instrumented time (10 us total) is far from Graph-ON busy time: only shares matter.
    csv.write_text("Kernel_Name,Start_Timestamp,End_Timestamp\n"
                   "mul_mat,0,7500\ncpy_f32,8000,10500\n")
    out = gb.reduce_gpu(TIMING, gb.load_attribution(csv))
    assert out["valid"] and out["t_copy_recomp_us"] == pytest.approx(200)
    assert out["t_bw_ineff_us"] == pytest.approx(200)
    assert sum(out[b] for b in gb.BUCKETS) == pytest.approx(1000)
    assert self_hash(out)["self_sha256"] == out["self_sha256"]


def test_gpu_reconciliation_fails_closed():
    fam = [{"family": "mul_mat", "device_duration_ns_total": 1, "dispatches": 1}]
    out = gb.reduce_gpu({**TIMING, "launch_us": 0}, fam)
    assert not out["valid"] and out["reconciliation_err_pct"] == pytest.approx(5)


def test_gpu_omitted_launch_is_derived():
    fam = [{"family": "mul_mat", "device_duration_ns_total": 1, "dispatches": 1}]
    timing = {k: v for k, v in TIMING.items() if k != "launch_us"}
    out = gb.reduce_gpu(timing, fam)
    assert out["valid"] and out["launch_derived"] and out["t_launch_us"] == pytest.approx(50)
    synced = gb.reduce_gpu({**timing, "sync_barrier_us": 40}, fam)
    assert synced["valid"] and synced["t_launch_us"] == pytest.approx(10)
    over = gb.reduce_gpu({**timing, "host_bubble_us": 300}, fam)
    assert not over["valid"] and over["t_launch_us"] == 0


@pytest.mark.parametrize("temp,valid", [(79.9, True), (80.0, False), (None, False)])
def test_cpu_dimm_gate(temp, valid):
    prof = {"t_wall_us": 100, "nodes": [{"name": "m", "op": "MUL_MAT", "time_us": 100,
                                         "bytes": 1e6}]}
    assert gb.reduce_cpu(prof, 124.0, temp)["valid"] is valid


BUDGET = {"valid": True, "t_wall_us": 10000.0, "kernels": []}


def score(**kw):
    cand = {"id": "x", "target_effect_pct": 3.0, "basis": "model", **kw}
    return gb.score_candidates(BUDGET, [cand])[0]


@pytest.mark.parametrize("wave", ["10C", "15C"])
def test_wave_10c_15c_occupancy_drop_not_pruned(wave):
    out = score(id=wave, lever="G2", chain_time_us=500,
                resources_before={"max_waves_per_simd_gfx90a": 8},
                resources_after={"max_waves_per_simd_gfx90a": 4})
    assert not out["hard_pruned"] and "ADVISORY_WARN_OCC_DROP" in out["notes"]
    assert out["advisory_status"] == "ADVISORY_ONLY"


@pytest.mark.parametrize("bad", [{"vgpr_spill": 1}, {"sgpr_spill": 2},
                                 {"uses_dynamic_stack": True}, {"compile_error": "x"}])
def test_g2_hard_rejects(bad):
    assert gb.check_g2_resources({}, bad)["hard"]


def test_wave_31j_dead_copy_at_88pct_not_pruned():
    assert not score(lever="G1", achieved_gbps=0.88 * 1250, chain_time_us=500)["hard_pruned"]


def test_wave_31i_mandatory_gemv_at_99pct_pruned():
    out = score(lever="G2", achieved_gbps=0.99 * 1250, chain_time_us=500)
    assert out["status"] == "HARD_PRUNE_HBM_SATURATED"


def test_wave_31d_small_gpu_share_plus_bubble_not_pruned():
    out = score(lever="G6", chain_time_us=178, host_bubble_us=100)
    assert out["status"] == "PASS"
    assert score(lever="G6", chain_time_us=178)["status"] == "LOW_PRIORITY_STACK_ONLY"


def test_wave_21c_below_floor_pruned_unless_exempt():
    assert score(lever="G2", chain_time_us=80)["status"] == "HARD_PRUNE_SHARE_FLOOR"
    assert score(lever="G5", graph_unblock=True, chain_time_us=80)["status"] == "PASS"
    assert score(lever="G3", is_bugfix=True, chain_time_us=80)["status"] == "PASS"
    assert score(lever="G3")["status"] == "PASS_NO_PROFILE"


def test_missing_target_effect_and_elided():
    for cand in ({"basis": "m"}, {"target_effect_pct": 1.0}):
        out = gb.score_candidates(BUDGET, [cand])[0]
        assert out["status"] == "HARD_REJECT_MISSING_TARGET_EFFECT"
    assert score(lever="G1", copy_bytes=0)["status"] == "HARD_PRUNE_G1_ALREADY_ELIDED"
    assert score(lever="G1", dispatch_count=0)["hard_pruned"]


QWEN38 = {"name": "Qwen3.8-27B", "layer_types": ["gqa", "gdn", "dense_ffn"],
          "shape": {"D": 5120, "H": 24, "H_kv": 4, "head_dim": 256}, "quants": ["Q8_0"]}


def test_g0_known_peer():
    out = g0.classify(QWEN38)
    assert out["best_peer"] == "Qwen3.8-27B" and out["target_tier"] == "PRIMARY_PEER"
    assert out["g4a_depth_policy"] == {"depths": ["d32k"], "max_fit_mandatory": False}
    assert {r["status"] for r in out["motifs"]} == {"COVERED_GENERIC"}
    other = g0.classify({**QWEN38, "quants": ["Q4_0"]})
    assert {r["status"] for r in other["motifs"]} == {"COVERED_SHAPE_MISMATCH"}


@pytest.mark.parametrize("name", list(g0.DEFAULT_PEERS))
def test_g0_default_peers_cover_themselves(name):
    peer = g0.DEFAULT_PEERS[name]
    out = g0.classify({"name": name, "layer_types": peer["motifs"],
                       "shape": peer["shape"], "quants": peer["quants"]})
    assert {r["status"] for r in out["motifs"]} == {"COVERED_GENERIC"}
    assert out["best_peer"] == name


def test_g0_qwen4_hc_novel_against_pre_hc_peers():
    peers = {k: v for k, v in g0.DEFAULT_PEERS.items()
             if "hyper_connections" not in v["motifs"]}
    model = {"name": "Qwen4-35B-A3B", "layer_types": ["gqa", "moe", "hyper_connections"]}
    out = g0.classify(model, ops=["MUL_MAT_ID", "ADD"], peers=peers, targeted_levers=["G7"])
    status = {r["motif"]: r["status"] for r in out["motifs"]}
    assert status["hyper_connections"] == "NOVEL_LAYER"
    assert out["target_tier"] == "NOVEL_CUDA_PRIOR" and out["best_peer"] is None
    assert out["g4a_depth_policy"] == {"depths": ["d32k", "d128k"], "max_fit_mandatory": True}
    assert out["unmapped_ops"] == ["ADD"]
