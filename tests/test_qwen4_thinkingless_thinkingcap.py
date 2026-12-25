"""Unit tests for MODEL-QWEN4-THINKINGLESS-AND-THINKINGCAP-1 receipt, gates, and adapter invariants."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest


def compute_token_delta(base_tokens: int, cand_tokens: int) -> float:
    assert base_tokens > 0
    return (cand_tokens - base_tokens) / base_tokens


def compute_reasoning_reduction(base_rchars: int, cand_rchars: int) -> float:
    assert base_rchars > 0
    return (base_rchars - cand_rchars) / base_rchars


def is_non_placebo_compression(
    base_tokens: int,
    cand_tokens: int,
    placebo_tokens: int,
    min_gain_vs_placebo: float = 0.05,
) -> bool:
    """Candidate must reduce tokens strictly more than the norm-matched orthogonal placebo."""
    cand_red = (base_tokens - cand_tokens) / base_tokens
    plac_red = (base_tokens - placebo_tokens) / base_tokens
    return (cand_red - plac_red) >= min_gain_vs_placebo


def lora_overhead_pct(base_tps: float, lora_tps: float) -> float:
    assert base_tps > 0
    return (lora_tps - base_tps) / base_tps * 100.0


def check_adapter_size_bytes(n_layers: int = 7, hidden: int = 2048, inter: int = 512, elem_bytes: int = 4) -> int:
    """Rank-1 F32 LoRA payload size for shared expert down_proj (512 -> 2048) across 7 layers."""
    return n_layers * (hidden + inter) * elem_bytes


def validate_receipt(rec: dict) -> list[str]:
    errs: list[str] = []
    for k in ("schema", "date_utc", "binary", "hardware", "verdict", "t23_screen12", "t34_hard10", "kld_20chunk", "ssu_f16"):
        if k not in rec:
            errs.append(f"missing top-level key {k}")
    for suite_k in ("t23_screen12", "t34_hard10"):
        suite = rec.get(suite_k, {})
        for req_arm in ("base_q4", "thinkingless_2p0", "thinkingcap_q4"):
            if req_arm not in suite:
                errs.append(f"{suite_k} missing arm {req_arm}")
            else:
                a = suite[req_arm]
                if not (0.0 <= a.get("accuracy", -1.0) <= 1.0):
                    errs.append(f"{suite_k}.{req_arm} invalid accuracy")
                if a.get("total_completion_tokens", 0) <= 0:
                    errs.append(f"{suite_k}.{req_arm} invalid tokens")
                if a.get("mean_pred_tps", 0) <= 0:
                    errs.append(f"{suite_k}.{req_arm} invalid tps")
    kld = rec.get("kld_20chunk", {})
    for k_arm in ("tl_1p0", "tl_2p0", "ctrl_2p0"):
        if k_arm not in kld or not math.isfinite(kld[k_arm].get("mean_kld", float("nan"))):
            errs.append(f"kld_20chunk missing/nonfinite {k_arm}")
    return errs


def test_rank1_shared_expert_lora_payload_math():
    payload = check_adapter_size_bytes()
    assert payload == 71680
    # GGUF header + metadata brings total file to ~72.9 KB
    gguf_file_bytes = 72928
    assert payload < gguf_file_bytes < 80000


def test_non_placebo_compression_detects_real_vs_placebo():
    assert is_non_placebo_compression(base_tokens=4011, cand_tokens=3396, placebo_tokens=4170)
    assert is_non_placebo_compression(base_tokens=4536, cand_tokens=4117, placebo_tokens=4405)
    assert not is_non_placebo_compression(base_tokens=4000, cand_tokens=3950, placebo_tokens=3920)


def test_reasoning_reduction_and_lora_overhead():
    red = compute_reasoning_reduction(4485, 2097)
    assert pytest.approx(red, abs=1e-3) == 0.5324
    ovh = lora_overhead_pct(268.97, 255.71)
    assert -6.0 < ovh < 0.0
    assert compute_token_delta(5159, 4206) < -0.18


def test_receipt_validator_rejects_incomplete():
    errs = validate_receipt({"schema": "x"})
    assert len(errs) >= 5


def test_receipt_validator_accepts_complete_sample():
    arm = {"accuracy": 1.0, "total_completion_tokens": 4000, "mean_pred_tps": 140.0}
    sample = {
        "schema": "epyc.model.qwen4_thinkingless_thinkingcap.mi210.v1",
        "date_utc": "2026-12-25T13:20:00Z",
        "binary": "v14@3be46ad2a",
        "hardware": "MI210",
        "verdict": "GO_THINKINGLESS_OPT_IN",
        "t23_screen12": {"base_q4": arm, "thinkingless_2p0": arm, "thinkingcap_q4": arm},
        "t34_hard10": {"base_q4": arm, "thinkingless_2p0": arm, "thinkingcap_q4": arm},
        "kld_20chunk": {
            "tl_1p0": {"mean_kld": 0.004015},
            "tl_2p0": {"mean_kld": 0.006294},
            "ctrl_2p0": {"mean_kld": 0.005463},
        },
        "ssu_f16": {},
    }
    assert validate_receipt(sample) == []


def test_committed_receipt_if_present():
    repo_rec = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "MODEL-QWEN4-THINKINGLESS-AND-THINKINGCAP-1-MI210.json"
    if not repo_rec.exists():
        pytest.skip("committed receipt not present yet")
    rec = json.loads(repo_rec.read_text())
    assert validate_receipt(rec) == []
