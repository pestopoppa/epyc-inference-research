"""Regression tests for QSA-NKV-BOUNDARY-PARITY-SWEEP-1 (Qwen4 QSA width=2051 boundary)."""

from __future__ import annotations

import json
from pathlib import Path

EXPECTED_NKV = [2047, 2048, 2050, 2051, 2052, 2053, 2054, 2055, 4099, 8195, 12288, 12291]
BOUNDARY_NKV = {2050, 2051, 2052, 2053, 2054, 2055}
RECEIPT = Path(__file__).resolve().parents[1] / "data" / "2026-12-24" / "QSA-NKV-BOUNDARY-PARITY-SWEEP-1.json"


def _load_receipt() -> dict:
    assert RECEIPT.is_file(), f"Missing parity receipt: {RECEIPT}"
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def test_qsa_boundary_receipt_covers_all_12_lengths_and_both_np_regimes() -> None:
    data = _load_receipt()
    assert data["task_id"] == "QSA-NKV-BOUNDARY-PARITY-SWEEP-1"
    assert data["n_kv_lengths"] == EXPECTED_NKV
    regimes = data["regimes"]
    assert "np1_ub512_chunked_and_decode" in regimes
    assert "np4_ub512_chunked_and_decode" in regimes
    for name, expected_np in [("np1_ub512_chunked_and_decode", 1), ("np4_ub512_chunked_and_decode", 4)]:
        rows = regimes[name]
        assert [r["n_kv"] for r in rows] == EXPECTED_NKV
        assert all(r["np"] == expected_np for r in rows)


def test_qsa_boundary_greedy_token_identity_100_percent() -> None:
    data = _load_receipt()
    total_steps = 0
    for rows in data["regimes"].values():
        for row in rows:
            nkv = row["n_kv"]
            assert row["greedy_step0_all_match"] is True, f"step0 mismatch at n_kv={nkv}"
            assert row["greedy_all4_match"] is True, f"decode mismatch at n_kv={nkv}"
            for slot in row["slots"]:
                assert slot["prompt_n_gpu"] == nkv
                assert slot["prompt_n_cpu"] == nkv
                assert slot["exact_text_match"] is True
                for step in slot["steps"]:
                    assert step["greedy_match"] is True
                    total_steps += 1
    assert total_steps == 240


def test_qsa_dense_to_sparse_width_2051_boundary_kld_tight() -> None:
    data = _load_receipt()
    for reg_name, rows in data["regimes"].items():
        for row in rows:
            if row["n_kv"] in BOUNDARY_NKV:
                nkv = row["n_kv"]
                assert row["max_kld_step0"] <= 1e-3, f"{reg_name} n_kv={nkv} kld_s0={row['max_kld_step0']}"
                assert row["max_kld_decode"] <= 1e-3, f"{reg_name} n_kv={nkv} kld_dec={row['max_kld_decode']}"
    for row in data["regimes"]["np1_ub512_chunked_and_decode"]:
        assert row["max_kld_step0"] <= 1e-3
        assert row["max_kld_decode"] <= 1e-3
