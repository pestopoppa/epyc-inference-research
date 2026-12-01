"""Unit and gate harness tests for scripts/benchmark/kvq_causal_leak_gate.py (P8)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import kvq_causal_leak_gate as gate  # noqa: E402


def test_coprime_cuts_formula_and_c27_r3_immunity_metadata() -> None:
    cuts = gate.coprime_cuts(1024, block_size=32)
    assert len(cuts) == 32
    assert cuts[0] == 1  # 32*0 + ((7*0 + 1) % 32)
    assert cuts[1] == 32 + 8  # 40
    assert cuts[18] == 32 * 18 + 31  # exact block-18 end boundary
    interior = [c for c in cuts if (c % 32) < 31]
    assert len(interior) == 31

    ev = gate.C27_R3_KV_IMMUNITY_EVIDENCE
    assert ev["commit"] == "dc7f6eb49"
    assert ev["v_trans_when_fa_on"] is False
    assert ev["status"] == "structurally_immune"
    anchors = {a["file"] for a in ev["source_anchors"]}
    assert "src/llama-model.cpp" in anchors
    assert "src/llama-kv-cache.cpp" in anchors


def test_fp16_bf16_diagonal_policy_enforcement() -> None:
    # C27-r3 -fa on head-dim-local layout is structurally immune at any bit width
    for bits in (8, 4):
        res = gate.validate_kv_quant_policy(
            gate.KVQuantPolicy(
                name=f"c27_q{bits}",
                bits=bits,
                v_trans=False,
                diagonal_dtype="quantized",
                causal_boundary_mode="head_dim_local",
            )
        )
        assert res.passed is True
        assert res.structurally_immune is True

    # <=4-bit token-axis V REQUIRES unquantized FP16 or BF16 diagonal tile
    for dtype in ("fp16", "bf16"):
        gate.enforce_fp16_bf16_diagonal(
            gate.KVQuantPolicy(
                name=f"mxfp4_{dtype}_diag",
                bits=4,
                v_trans=True,
                diagonal_dtype=dtype,
                causal_boundary_mode="unquantized_diagonal",
            )
        )

    # Reject <=4-bit token-axis V with quantized diagonal, shared block, or scale folding
    bad_policies = [
        gate.KVQuantPolicy(
            name="mxfp4_quant_diag",
            bits=4,
            v_trans=True,
            diagonal_dtype="quantized",
            causal_boundary_mode="unquantized_diagonal",
        ),
        gate.KVQuantPolicy(
            name="mxfp4_shared_block",
            bits=4,
            v_trans=True,
            diagonal_dtype="quantized",
            causal_boundary_mode="shared_token_block",
        ),
        gate.KVQuantPolicy(
            name="mxfp4_scale_fold_forbidden",
            bits=4,
            v_trans=True,
            diagonal_dtype="quantized",
            causal_boundary_mode="token_local_scale_fold",
        ),
    ]
    for pol in bad_policies:
        with pytest.raises(ValueError):
            gate.enforce_fp16_bf16_diagonal(pol)

    # >=8-bit token-axis V permits Sarvam token-local scale folding as well as FP16/BF16 diag
    res_i8 = gate.validate_kv_quant_policy(
        gate.KVQuantPolicy(
            name="int8_scale_fold",
            bits=8,
            v_trans=True,
            diagonal_dtype="quantized",
            causal_boundary_mode="token_local_scale_fold",
        )
    )
    assert res_i8.passed is True


def test_head_dim_blocked_passes_all_three_gates_zero_leak() -> None:
    f16_ref = gate.SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=1024, num_sequences=2
    )
    for bits in (8, 4):
        hd = gate.SyntheticCausalAttentionHarness(
            mode="head_dim_blocked", bits=bits, seq_len=1024, num_sequences=2
        )
        res = gate.run_kvq_causal_leak_gate(
            hd, f16_reference=f16_ref, seq_len=1024, num_sequences=2
        )
        assert res["passed"] is True
        assert res["policy_check"]["passed"] is True
        assert res["tests"]["A"]["passed"] is True
        assert res["tests"]["A"]["leaked_cuts_count"] == 0
        assert res["tests"]["A"]["max_abs_bleed"] == 0.0
        assert res["tests"]["B"]["passed"] is True
        assert res["tests"]["B"]["top1_flips"] == 0
        assert res["tests"]["B"]["mean_kl"] < 1e-12
        assert res["tests"]["C"]["passed"] is True
        assert res["tests"]["C"]["abs_dnll"] == 0.0


def test_planted_one_block_future_scale_leak_100pct_detected() -> None:
    f16_ref = gate.SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=1024, num_sequences=2
    )
    # Plant a single leaky token-axis block at block 3 (coprime cut c_3 = 32*3 + 22 = 118)
    planted_block = 3
    planted_cut = 32 * planted_block + ((7 * planted_block + 1) % 32)
    leaky_1blk = gate.SyntheticCausalAttentionHarness(
        mode="leaky_token_axis",
        bits=4,
        seq_len=1024,
        num_sequences=2,
        planted_leak_block=planted_block,
    )
    res_ab = gate.run_kvq_causal_leak_gate(
        leaky_1blk, f16_reference=f16_ref, seq_len=1024, num_sequences=2
    )
    assert res_ab["passed"] is False
    assert res_ab["policy_check"]["passed"] is False
    # Test A catches the exact planted block cut with 100% detection of the planted block
    test_a = res_ab["tests"]["A"]
    assert test_a["passed"] is False
    assert test_a["leaked_cuts_count"] == 1
    assert test_a["sample_leaked_cuts"] == [planted_cut]
    assert test_a["max_abs_bleed"] > 1e-2

    # Full token-axis leaky MXFP4 catches 100% of at-risk interior cuts (31/31)
    leaky_full = gate.SyntheticCausalAttentionHarness(
        mode="leaky_token_axis", bits=4, seq_len=1024, num_sequences=2
    )
    test_a_full = gate.run_test_a_suffix_v_intervention(leaky_full, seq_len=1024)
    assert test_a_full["passed"] is False
    assert test_a_full["interior_leak_detection_rate"] == 1.0
    assert test_a_full["leaked_interior_cuts_count"] == test_a_full["at_risk_interior_cuts"]

    # Test B & Test C catch planted 1-block leak on a 128-token sequence as well
    f16_128 = gate.SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=128, num_sequences=4
    )
    leaky_1blk_128 = gate.SyntheticCausalAttentionHarness(
        mode="leaky_token_axis",
        bits=4,
        seq_len=128,
        num_sequences=4,
        planted_leak_block=1,
    )
    f16_b = gate.run_test_b_full_vs_prefix(f16_128, num_sequences=4, seq_len=128)
    test_b = gate.run_test_b_full_vs_prefix(
        leaky_1blk_128, num_sequences=4, seq_len=128, f16_baseline=f16_b
    )
    assert test_b["passed"] is False
    assert test_b["mean_kl"] > test_b["max_allowed_mean_kl"]

    test_c = gate.run_test_c_parallel_vs_ar_nll(leaky_1blk_128, num_sequences=4)
    assert test_c["passed"] is False
    assert test_c["abs_dnll"] > gate.GATE_MAX_ABS_DNLL


@pytest.mark.parametrize("diagonal_dtype", ["fp16", "bf16"])
def test_causal_token_axis_with_fp16_or_bf16_diagonal_passes(diagonal_dtype: str) -> None:
    f16_ref = gate.SyntheticCausalAttentionHarness(
        mode="f16_reference", bits=16, seq_len=256, num_sequences=2
    )
    causal_tok = gate.SyntheticCausalAttentionHarness(
        mode="causal_diagonal_token_axis",
        bits=4,
        diagonal_dtype=diagonal_dtype,
        seq_len=256,
        num_sequences=2,
    )
    res = gate.run_kvq_causal_leak_gate(
        causal_tok, f16_reference=f16_ref, seq_len=256, num_sequences=2
    )
    assert res["passed"] is True
    assert res["policy_check"]["passed"] is True
    assert res["tests"]["A"]["passed"] is True
    assert res["tests"]["A"]["max_abs_bleed"] == 0.0
    assert res["tests"]["B"]["passed"] is True
    assert res["tests"]["B"]["top1_flips"] == 0
    assert res["tests"]["B"]["mean_kl"] < 1e-12
    assert res["tests"]["C"]["passed"] is True
    assert res["tests"]["C"]["abs_dnll"] == 0.0


def test_cli_receipt_generation_has_no_tmp_paths(tmp_path: Path) -> None:
    out_json = tmp_path / "receipt.json"
    rc = gate.main(["--json-out", str(out_json)])
    assert rc == 0
    raw = out_json.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    payload = json.loads(raw)
    assert payload["task_id"] == gate.TASK_ID
    by_id = {f["fixture_id"]: f for f in payload["fixtures"]}
    assert by_id["c27_r3_head_dim_blocked_q4"]["passed"] is True
    assert by_id["planted_1block_leaky_q4"]["passed"] is False
    assert by_id["full_leaky_token_axis_q4"]["passed"] is False
    assert by_id["full_leaky_token_axis_q4"]["tests"]["A"]["interior_leak_detection_rate"] == 1.0
    assert by_id["causal_diag_fp16_token_axis_q4"]["passed"] is True
    assert by_id["causal_diag_bf16_token_axis_q4"]["passed"] is True
