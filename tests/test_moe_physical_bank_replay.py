"""Unit and artifact-validation tests for moe_physical_bank_replay.py."""

from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import moe_physical_bank_replay as mpb  # noqa: E402


def _make_synthetic_layer_tensors(
    n_virtual_layers: int,
    n_experts: int,
    *,
    loop_physical_layers: int | None = None,
    expert_stride_bytes: tuple[int, int, int] = (704_000, 704_000, 921_600),
    hetero_layer: int | None = None,
) -> dict[int, dict[str, mpb.GgufTensorMeta]]:
    """Build synthetic GgufTensorMeta dict supporting both distinct and looped physical layers."""
    n_phys = loop_physical_layers or n_virtual_layers
    phys_specs: dict[int, dict[str, mpb.GgufTensorMeta]] = {}
    offset = 4096
    for pid in range(n_phys):
        if hetero_layer is not None and pid == hetero_layer:
            strides = (870_400, 870_400, 1_740_800)
            types = ("IQ4_XS", "IQ4_XS", "Q8_0")
        else:
            strides = expert_stride_bytes
            types = ("IQ3_S", "IQ3_S", "IQ4_NL")
        subs: dict[str, mpb.GgufTensorMeta] = {}
        for s, st, tp in zip(mpb.SUBTENSORS, strides, types):
            nbytes = st * n_experts
            subs[s] = mpb.GgufTensorMeta(
                name=f"blk.{pid}.ffn_{s}_exps.weight",
                dims=(640, 2560, n_experts),
                ggml_type=tp,
                shard_path="/models/synthetic-00001-of-00001.gguf",
                byte_offset=offset,
                n_bytes=nbytes,
            )
            offset += nbytes + 4096
        phys_specs[pid] = subs

    active: dict[int, dict[str, mpb.GgufTensorMeta]] = {}
    for vl in range(n_virtual_layers):
        active[vl] = phys_specs[vl % n_phys]
    return active


def _make_synthetic_corpus(
    n_layers: int,
    n_experts: int,
    top_k: int,
    *,
    n_cal_prefill_wins: int = 2,
    n_cal_decode_tokens: int = 8,
    n_hold_prefill_wins: int = 2,
    n_hold_decode_tokens: int = 24,
    shift_hot_set_on_holdout: bool = False,
) -> mpb.TraceCorpus:
    """Build deterministic multi-window synthetic trace matching epyc.moe.routing_trace.v1."""
    rows_win: list[int] = []
    rows_pos: list[int] = []
    rows_phase: list[int] = []
    rows_ids: list[np.ndarray] = []

    def _emit_token(win: int, pos: int, phase: int, base_expert: int) -> None:
        rows_win.append(win)
        rows_pos.append(pos)
        rows_phase.append(phase)
        arr = np.zeros((n_layers, top_k), dtype=np.int16)
        for layer_idx in range(n_layers):
            for k in range(top_k):
                arr[layer_idx, k] = (base_expert + k) % n_experts
        rows_ids.append(arr)

    # Calibration windows win < 12 (hot experts 0..top_k-1)
    for w in range(n_cal_prefill_wins):
        for p in range(16):
            _emit_token(w, p, mpb.PHASE_PREFILL, 0)
        for d in range(n_cal_decode_tokens):
            _emit_token(w, 16 + d, mpb.PHASE_DECODE, 0)

    # Held-out windows win >= 12
    for idx in range(n_hold_prefill_wins):
        w = 12 + idx
        base = (top_k if shift_hot_set_on_holdout else 0)
        for p in range(16):
            _emit_token(w, p, mpb.PHASE_PREFILL, base + (p % 2))
        for d in range(n_hold_decode_tokens):
            # Repeatedly touch shifted hot experts so LRU hits after compulsory fill
            _emit_token(w, 16 + d, mpb.PHASE_DECODE, base + (d % 2))

    ids = np.stack(rows_ids, axis=0)
    sh = mpb.TraceShard(
        domain="code",
        part="decode",
        shard_dir="/synthetic/code/decode/shard-000000",
        arch="synthetic_moe",
        n_layers=n_layers,
        n_experts=n_experts,
        top_k=top_k,
        win=np.array(rows_win, dtype=np.int64),
        pos=np.array(rows_pos, dtype=np.int64),
        phase=np.array(rows_phase, dtype=np.int8),
        ids=ids,
        rows_sha256="0" * 64,
        ids_sha256="1" * 64,
        hashes_verified=True,
    )
    return mpb.TraceCorpus(
        model_name="synthetic_moe",
        trace_root="/synthetic",
        shards=[sh],
        retained_shards_count=1,
        pruned_bulk_shards_count=0,
        retained_token_rows=int(ids.shape[0]),
        pruned_token_rows=0,
        n_layers=n_layers,
        n_experts=n_experts,
        top_k=top_k,
    )


def test_physical_bank_identity_distinct_vs_looped_dedup() -> None:
    """Verify distinct physical layers trigger STOP #2 while looped layers deduplicate cleanly."""
    # Case A: 4 distinct virtual layers with heterogeneous layer 2
    active_distinct = _make_synthetic_layer_tensors(4, 16, hetero_layer=2)
    reg_d = mpb.build_physical_bank_registry_from_layer_tensors(
        arch="qwen4exp",
        backend="ROCm0:MI210",
        n_experts=16,
        top_k=4,
        n_embd=2560,
        active_layer_tensors=active_distinct,
        epoch=0,
    )
    assert reg_d.n_virtual_layers == 4
    assert reg_d.n_physical_layers == 4
    assert reg_d.total_virtual_expert_tensors == 4 * 16 * 3
    assert reg_d.unique_physical_expert_tensors == 4 * 16 * 3
    assert reg_d.identities_all_distinct_for_dedup is True
    assert reg_d.dedup_ratio == 1.0
    assert reg_d.dedup_bytes_saved == 0
    assert len(reg_d.layout_groups) == 2  # layer 2 has distinct quant layout

    # Check exact byte offset stride arithmetic
    id0 = reg_d.identities[(0, 0, "gate")]
    id1 = reg_d.identities[(0, 1, "gate")]
    assert id1.byte_offset - id0.byte_offset == id0.n_bytes == 704_000
    assert id0.backend == "ROCm0:MI210"
    assert id0.epoch == 0

    # Case B: Looped MoE (6 virtual layers aliasing 2 physical layers -> 3x dedup!)
    active_looped = _make_synthetic_layer_tensors(6, 16, loop_physical_layers=2)
    reg_l = mpb.build_physical_bank_registry_from_layer_tensors(
        arch="inkling2_loop",
        backend="ROCm0:MI210",
        n_experts=16,
        top_k=4,
        n_embd=2048,
        active_layer_tensors=active_looped,
        epoch=0,
    )
    assert reg_l.n_virtual_layers == 6
    assert reg_l.n_physical_layers == 2
    assert reg_l.identities_all_distinct_for_dedup is False
    assert reg_l.dedup_ratio == 3.0
    assert reg_l.dedup_bytes_saved == 2 * reg_l.unique_physical_routed_expert_bytes
    assert reg_l.identities[(0, 3, "down")].storage_key() == reg_l.identities[(2, 3, "down")].storage_key()
    assert reg_l.identities[(0, 3, "down")].phys_layer_id == reg_l.identities[(4, 3, "down")].phys_layer_id

    # Verify deduped bank fits 100% of physical slots where un-deduped fits only ~1/3 of virtual slots
    budget_exact_phys = reg_l.unique_physical_routed_expert_bytes + 8_000_000
    slots_dedup, _, _ = mpb.compute_group_slots(reg_l, budget_exact_phys, n_zero=0, deduplicate_physical=True)
    slots_undedup, _, _ = mpb.compute_group_slots(reg_l, budget_exact_phys, n_zero=0, deduplicate_physical=False)
    assert slots_dedup[0] == 2 * 16  # 100% of 2 physical layers
    assert slots_undedup[0] < 6 * 16  # Unpatched thinks 6 layers need 96 slots!


def test_reservations_before_pool_sizing_and_stop_case_1() -> None:
    """Verify VRAM reservations are charged BEFORE pool sizing and Q36 solo triggers STOP #1."""
    b_q38_primary = mpb.VramReservationBudget(
        scenario_id="q38fn_primary",
        model_label="Q38FN",
        mi210_vram_total_bytes=mpb.MI210_VRAM_TOTAL_BYTES,
        non_expert_trunk_bytes=5_351_626_240,
        drafter_or_mtp_bytes=641_152_000,
        cpu_offloaded_weights_bytes=28_800_138_240,
        kv_cache_bytes=805_306_368,
        gdn_state_bytes=117_669_888,
        compute_scratch_bytes=1_864_634_138,
        rocm_ctx_overhead_bytes=mpb.ROCM_CTX_OVERHEAD_BYTES,
        allocator_margin_bytes=7_466_772_198,
        external_coresident_cap_bytes=None,
    )
    assert b_q38_primary.total_reservations_bytes == 16_339_435_520
    assert b_q38_primary.available_expert_pool_bytes == 52_363_264_000
    d38 = b_q38_primary.to_dict(59_519_795_200)
    assert d38["experts_fit_100pct"] is False
    assert d38["pool_fits_after_reservations"] is True

    b_q36_solo = mpb.VramReservationBudget(
        scenario_id="q36_solo",
        model_label="Q36",
        mi210_vram_total_bytes=mpb.MI210_VRAM_TOTAL_BYTES,
        non_expert_trunk_bytes=2_666_629_632,
        drafter_or_mtp_bytes=897_955_840,
        cpu_offloaded_weights_bytes=0,
        kv_cache_bytes=671_088_640,
        gdn_state_bytes=65_863_680,
        compute_scratch_bytes=566_632_448,
        rocm_ctx_overhead_bytes=mpb.ROCM_CTX_OVERHEAD_BYTES,
        allocator_margin_bytes=mpb.ONE_GIB_BYTES,
        external_coresident_cap_bytes=None,
    )
    d36 = b_q36_solo.to_dict(34_225_520_640)
    assert d36["experts_fit_100pct"] is True
    assert d36["headroom_or_deficit_bytes"] > 28_000_000_000


def test_lru_non_self_eviction_epoch_and_dma_coalescing() -> None:
    """Verify exact LRU never evicts protected same-step keys, advances epoch, and coalesces DMA."""
    g = mpb.PhysicalBankLruGroup(n_slots=4, initial_epoch=0)
    fills1, ev1 = g.insert_fills(0, [0, 1, 2, 3], {(0, 0), (0, 1), (0, 2), (0, 3)})
    assert ev1 == 0
    assert g.epoch == 4
    assert len(fills1) == 4
    # Contiguous slots 0..3 for experts 0..3 -> 1 coalesced DMA run
    assert mpb.count_coalesced_runs(fills1) == 1

    # Protect (0, 0) (oldest!) and (0, 1), insert (0, 4) -> must evict (0, 2), NOT (0, 0)
    fills2, ev2 = g.insert_fills(0, [4], {(0, 0), (0, 1), (0, 4)})
    assert ev2 == 1
    assert g.epoch == 5
    assert g.contains((0, 0))
    assert g.contains((0, 1))
    assert not g.contains((0, 2))
    assert g.contains((0, 4))
    assert fills2[0][0] == 4
    assert g.slot_epoch[fills2[0][1]] == 5


def test_tiny_budget_uncovered_bank_and_strict_holdout_no_leakage() -> None:
    """Verify uncovered banks when group slots < top_k and zero leakage from win >= 12."""
    active = _make_synthetic_layer_tensors(3, 16, hetero_layer=2)
    reg = mpb.build_physical_bank_registry_from_layer_tensors(
        arch="synthetic_moe",
        backend="ROCm0:MI210",
        n_experts=16,
        top_k=4,
        n_embd=2560,
        active_layer_tensors=active,
        epoch=0,
    )
    corpus = _make_synthetic_corpus(
        3, 16, 4, shift_hot_set_on_holdout=True, n_hold_decode_tokens=20
    )
    hw = mpb.HardwareProfile()

    # Budget big enough for ~18 experts (~42 MB): fits g0 (2 layers, ~12 slots >= 4),
    # let's pick an even tighter budget where hetero group (1 layer) gets < 4 slots -> uncovered!
    tiny_budget = 25_000_000  # ~25 MB -> group 1 gets ~30% (~7.5 MB < 5 * 3.48 MB) -> 0 slots!
    slots_g, _, _ = mpb.compute_group_slots(reg, tiny_budget, n_zero=0)
    assert slots_g[1] == 0  # Layer 2 bank is fully uncovered!

    arm_lru = mpb.simulate_lru_policy("capacity_matched_lru", corpus, reg, tiny_budget, hw, cpu_share=0.0)
    assert arm_lru["uncovered_banks"]["fully_uncovered_banks_count"] == 1
    assert arm_lru["heldout_decode"]["reconciles_exact"] is True
    assert arm_lru["heldout_prefill"]["reconciles_exact"] is True

    # Strict holdout check: static_pool calibrated on win < 12 (experts 0..3) MUST NOT leak win >= 12 (experts 4..7)
    mid_budget = 55_000_000  # fits ~20 experts (enough for all 12 cal experts 0..3 across 3 layers, not 4..7)
    arm_static = mpb.simulate_static_pool(corpus, reg, mid_budget, hw)
    arm_lru_mid = mpb.simulate_lru_policy("capacity_matched_lru", corpus, reg, mid_budget, hw, cpu_share=0.0)
    assert arm_static["evictions"] == 0
    assert arm_static["heldout_decode"]["pcie_upload_bytes"] == 0
    # Because holdout shifts to experts 4..7, static_pool misses them while LRU adapts and beats hit rate
    assert arm_lru_mid["heldout_decode"]["selection_hit_rate"] > arm_static["heldout_decode"]["selection_hit_rate"]


def test_four_arm_reconciliation_overlap_and_stop_case_3() -> None:
    """Run full scenario on synthetic corpus and verify 4-arm invariants, overlap, ClassLRU, and STOP #3."""
    active = _make_synthetic_layer_tensors(4, 16)
    reg = mpb.build_physical_bank_registry_from_layer_tensors(
        arch="synthetic_moe",
        backend="ROCm0:MI210",
        n_experts=16,
        top_k=4,
        n_embd=2560,
        active_layer_tensors=active,
        epoch=0,
    )
    corpus = _make_synthetic_corpus(4, 16, 4, shift_hot_set_on_holdout=True, n_hold_decode_tokens=12)
    hw = mpb.HardwareProfile()
    # Cap pool to ~50% of experts so all policies experience misses
    cap_bytes = reg.unique_physical_routed_expert_bytes // 2
    budget = mpb.VramReservationBudget(
        scenario_id="synthetic_half",
        model_label="Synthetic 50%",
        mi210_vram_total_bytes=mpb.MI210_VRAM_TOTAL_BYTES,
        non_expert_trunk_bytes=1_000_000_000,
        drafter_or_mtp_bytes=0,
        cpu_offloaded_weights_bytes=0,
        kv_cache_bytes=100_000_000,
        gdn_state_bytes=0,
        compute_scratch_bytes=100_000_000,
        rocm_ctx_overhead_bytes=mpb.ROCM_CTX_OVERHEAD_BYTES,
        allocator_margin_bytes=mpb.ONE_GIB_BYTES,
        external_coresident_cap_bytes=cap_bytes,
    )
    sc = mpb.run_scenario(budget, corpus, reg, hw, include_class_lru_check=True)
    assert len(sc["four_arm_comparison_table"]) == 4
    assert set(sc["arms"].keys()) == {
        "static_pool",
        "capacity_matched_lru",
        "cpu_share_hybrid",
        "unpatched_cache",
    }

    for name, arm in sc["arms"].items():
        dec = arm["heldout_decode"]
        pre = arm["heldout_prefill"]
        comb = arm["heldout_combined"]
        assert dec["reconciles_exact"] is True, f"{name} decode failed reconcile"
        assert pre["reconciles_exact"] is True, f"{name} prefill failed reconcile"
        assert comb["reconciles_exact"] is True, f"{name} combined failed reconcile"
        assert dec["hit_selections"] + dec["pcie_upload_misses"] + dec["cpu_executed_misses"] == dec["total_selections"]
        ov = arm["pcie_overlap"]
        assert ov["decode_serial_48t_plateau_ms_per_tok"] >= ov["decode_overlapped_48t_plateau_ms_per_tok"] - 1e-6
        assert 0.0 <= ov["decode_pcie_overlap_fraction_48t"] <= 1.0001

    assert sc["stop_conditions"]["experts_fit_solo"]["triggered"] is False
    assert sc["stop_conditions"]["identities_all_distinct_for_dedup"]["triggered"] is True
    assert "share_00" in sc["upstream_class_lru_sensitivity"]


def test_pii_safe_json_hygiene() -> None:
    """Verify scientific formatting removes >=11-digit integer runs and blocks /tmp/ paths."""
    doc = {
        "mi210_vram_total_bytes": 68_702_699_520,
        "big_upload_bytes": 1_523_093_939_200,
        "big_float": 162_024_217_600.0,
        "small_int": 21655,
    }
    text = mpb.dump_pii_safe_json(doc)
    assert re.findall(r"\b[0-9]{11,}\b", text) == []
    assert re.findall(r"\b[0-9]{12,19}\b", text) == []
    parsed = json.loads(text)
    assert parsed["small_int"] == 21655
    assert parsed["mi210_vram_total_bytes"] == pytest.approx(68_702_699_520.0, rel=1e-9)

    with pytest.raises(ValueError, match="/tmp/"):
        mpb.dump_pii_safe_json({"bad_path": "/mnt/raid0/llm/tmp/foo.log"})


def test_generated_replay_artifact_if_present() -> None:
    """Validate the real INF-72-RT1 output JSON schema, hygiene, reconciliation, and stop reports."""
    out_path = mpb.DEFAULT_OUT_PATH
    if not out_path.exists():
        pytest.skip(f"{out_path} not yet generated")

    raw = out_path.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert re.findall(r"\b[0-9]{11,}\b", raw) == []
    assert re.findall(r"\b[0-9]{12,19}\b", raw) == []

    doc = json.loads(raw)
    assert doc["schema"] == mpb.SCHEMA_VERSION
    assert doc["task_id"] == "MOE-PHYSICAL-BANK-REPLAY"
    assert doc["trace_manifests"]["q38fn"]["all_retained_shards_sha256_verified"] is True
    assert doc["trace_manifests"]["q36"]["all_retained_shards_sha256_verified"] is True

    # Stop #1: Q36 solo experts fit 100%
    sc_report = doc["stop_cases_separate_report"]
    assert "q36_solo_mi210" in sc_report["stop_case_1_experts_fit_solo"]["triggered_scenarios"]
    # Stop #2: Both Q38FN and Q36 have 100% distinct physical identities
    assert set(sc_report["stop_case_2_identities_all_distinct_for_dedup"]["triggered_models"]) == {
        "q38fn",
        "q36",
    }
    # Stop #3: Capacity-matched LRU erased by PCIe transfer across all partial-offload scenarios
    for sid in ("q38fn_primary_52_36gb", "q38fn_tight_58_76gb", "q38fn_coresident_32gib", "q36_coresident_20gib"):
        sc = doc["scenarios"][sid]
        assert sc["reservations_and_pool"]["pool_fits_after_reservations"] is True
        assert sc["stop_conditions"]["cold_transfer_erases_margin"]["triggered_for_capacity_matched_lru"] is True
        for arm in sc["arms"].values():
            assert arm["heldout_decode"]["reconciles_exact"] is True
            assert arm["heldout_prefill"]["reconciles_exact"] is True
            assert arm["heldout_combined"]["reconciles_exact"] is True
