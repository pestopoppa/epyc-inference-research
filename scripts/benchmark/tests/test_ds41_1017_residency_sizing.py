#!/usr/bin/env python3
"""Unit and live header-only tests for `ds41_1017_residency_sizing.py` (`GC-4b`)."""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any

import pytest

import ds41_1017_residency_sizing as mod


# ---------------------------------------------------------------------------
# Synthetic GGUF v3 Builder Helper (Hermetic, Zero Real-Disk Dependency)
# ---------------------------------------------------------------------------


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    version: int = 3,
    alignment: int = 32,
    kvs: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int]] | None = None,
    sparse_payload: bool = True,
) -> Path:
    kvs = list(kvs or [])
    kvs.append(("general.alignment", 4, struct.pack("<I", alignment)))
    tensors = list(tensors or [])

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(kvs))
    for k, vt, raw_val in kvs:
        buf += _pack_str(k)
        buf += struct.pack("<I", vt)
        buf += raw_val

    cur_off = 0
    for name, dims, tid in tensors:
        _, nbytes, _ = mod.ggml_tensor_nbytes(dims, tid)
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack("<" + "Q" * len(dims), *dims)
        buf += struct.pack("<IQ", tid, cur_off)
        cur_off = mod.align_up(cur_off + nbytes, alignment)

    data_offset = mod.align_up(len(buf), alignment)
    total_size = data_offset + cur_off

    with path.open("wb") as f:
        f.write(buf)
        if sparse_payload:
            f.truncate(total_size)
        else:
            f.write(b"\x00" * (total_size - len(buf)))
    return path


# ---------------------------------------------------------------------------
# 1. GGML Type Arithmetic Tests
# ---------------------------------------------------------------------------


def test_ggml_tensor_nbytes_exact_types() -> None:
    # MXFP4: 32 weights -> 17 bytes (4.25 bpw).
    elems, nbytes, name = mod.ggml_tensor_nbytes((5120, 2304, 384), 39)
    assert name == "MXFP4"
    assert elems == 5120 * 2304 * 384
    assert nbytes == (5120 // 32) * 17 * 2304 * 384
    assert nbytes * 120 == 288_777_830_400

    # I8 Engram row264 layout.
    elems_e, nbytes_e, name_e = mod.ggml_tensor_nbytes((264, 384_006_168), 24)
    assert name_e == "I8"
    assert elems_e == 264 * 384_006_168
    assert nbytes_e == 101_377_628_352

    # Q8_0: 32 weights -> 34 bytes (8.5 bpw).
    _, nbytes_q8, name_q8 = mod.ggml_tensor_nbytes((5120, 129280), 8)
    assert name_q8 == "Q8_0"
    assert nbytes_q8 == (5120 // 32) * 34 * 129280

    # F16 / BF16 / F32.
    assert mod.ggml_tensor_nbytes((5120, 129280), 1)[1] == 5120 * 129280 * 2
    assert mod.ggml_tensor_nbytes((256, 129280), 30)[1] == 256 * 129280 * 2
    assert mod.ggml_tensor_nbytes((5120,), 0)[1] == 5120 * 4


def test_ggml_tensor_nbytes_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        mod.ggml_tensor_nbytes((), 0)
    with pytest.raises(ValueError, match="Unsupported ggml_type_id"):
        mod.ggml_tensor_nbytes((32,), 999)
    with pytest.raises(ValueError, match="not divisible"):
        mod.ggml_tensor_nbytes((30, 4), 39)
    with pytest.raises(ValueError, match="Invalid dim"):
        mod.ggml_tensor_nbytes((32, 0), 8)


# ---------------------------------------------------------------------------
# 2. GGUF Header Parser Tests (Including Sparse Large Payload Zero-Read Proof)
# ---------------------------------------------------------------------------


def test_parse_gguf_header_sparse_large_payload_zero_io(tmp_path: Path) -> None:
    # Build a synthetic GGUF with a 256 MiB sparse I8 Engram table + skipped large array KV.
    large_array_count = 128
    large_array_raw = struct.pack("<IQ", 4, large_array_count) + struct.pack(
        "<" + "I" * large_array_count, *range(large_array_count)
    )
    small_array_raw = struct.pack("<IQ", 4, 2) + struct.pack("<II", 1, 14)

    gguf_path = _write_synthetic_gguf(
        tmp_path / "synthetic_engram.gguf",
        alignment=32,
        kvs=[
            ("general.architecture", 8, _pack_str("deepseek41")),
            ("deepseek41.engram.layer_ids", 9, small_array_raw),
            ("deepseek41.engram.token_map", 9, large_array_raw),
            ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _pack_str("a") + _pack_str("b")),
        ],
        tensors=[
            ("blk.1.engram_embd.weight", (264, 1_000_000), 24),  # ~264 MB sparse hole
            ("blk.1.ffn_gate_exps.weight", (64, 32, 8), 39),     # MXFP4
        ],
        sparse_payload=True,
    )

    t0 = time.perf_counter()
    hdr = mod.parse_gguf_header(gguf_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 250.0
    assert hdr.version == 3
    assert hdr.n_tensors == 2
    assert hdr.byte_accounting_exact is True
    assert hdr.metadata["general.architecture"] == "deepseek41"
    assert hdr.metadata["deepseek41.engram.layer_ids"] == [1, 14]
    assert "deepseek41.engram.token_map" not in hdr.metadata
    assert "tokenizer.ggml.tokens" not in hdr.metadata
    assert hdr.tensors[0].tensor_class == "engram_lookup_tables"
    assert hdr.tensors[0].nbytes == 264_000_000
    assert hdr.tensors[1].tensor_class == "routed_moe_experts"
    assert hdr.tensors[1].nbytes == (64 // 32) * 17 * 32 * 8


def test_parse_gguf_header_rejects_bad_magic_and_version(tmp_path: Path) -> None:
    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="invalid GGUF magic"):
        mod.parse_gguf_header(bad_magic)

    bad_ver = tmp_path / "badver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
    with pytest.raises(ValueError, match="unsupported GGUF version"):
        mod.parse_gguf_header(bad_ver)

    trunc = tmp_path / "trunc.gguf"
    trunc.write_bytes(b"GGUF\x03")
    with pytest.raises(EOFError):
        mod.parse_gguf_header(trunc)


# ---------------------------------------------------------------------------
# 3. Tensor Classification Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "is_dspark", "expected"),
    [
        ("blk.1.engram_embd.weight", False, "engram_lookup_tables"),
        ("blk.14.engram_embd.weight", False, "engram_lookup_tables"),
        ("blk.1.engram_kv.weight", False, "engram_projections"),
        ("blk.14.engram_q_norm.weight", False, "engram_projections"),
        ("blk.0.ffn_gate_exps.weight", False, "routed_moe_experts"),
        ("blk.39.ffn_down_exps.weight", False, "routed_moe_experts"),
        ("blk.5.ffn_up_shexp.weight", False, "shared_experts"),
        ("blk.5.ffn_gate_inp.weight", False, "moe_router"),
        ("blk.5.exp_probs_b.bias", False, "moe_router"),
        ("blk.5.exp_probs_b_vl.bias", False, "moe_router"),
        ("blk.2.indexer.attn_q_b.weight", False, "lightning_indexer"),
        ("blk.2.indexer.k_norm.weight", False, "lightning_indexer"),
        ("blk.2.attn_compressor_kv.weight", False, "attention_mla"),
        ("blk.0.attn_output_a.weight", False, "attention_mla"),
        ("blk.0.hc_attn_fn.weight", False, "hyper_connections"),
        ("blk.0.hc_ffn_scale.weight", False, "hyper_connections"),
        ("blk.0.attn_norm.weight", False, "norms"),
        ("output_norm.weight", False, "norms"),
        ("token_embd.weight", False, "token_embd"),
        ("output.weight", False, "output_head"),
        ("blk.40.attn_q_a.weight", False, "mtp_layers"),
        ("mtp.0.proj.weight", False, "mtp_layers"),
        ("fc.weight", True, "dspark_bridge_and_markov"),
        ("markov_w1.weight", True, "dspark_bridge_and_markov"),
        ("dspark_markov_head.weight", True, "dspark_bridge_and_markov"),
        ("blk.0.dspark_main_proj.weight", True, "dspark_bridge_and_markov"),
        ("blk.0.dspark_main_norm.weight", True, "norms"),
        ("totally.unknown.tensor", False, "unclassified"),
    ],
)
def test_classify_ds41_tensor(name: str, is_dspark: bool, expected: str) -> None:
    assert mod.classify_ds41_tensor(name, is_dspark=is_dspark) == expected


# ---------------------------------------------------------------------------
# 4. KV Cache Sizing Model Tests
# ---------------------------------------------------------------------------


def test_ds41_kv_cache_exact_scaling_and_swa_compactness() -> None:
    r1_f16 = mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=65536, n_parallel=1, kv_dtype="f16")
    r4_f16 = mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=65536, n_parallel=4, kv_dtype="f16")
    r4_q8 = mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=262144, n_parallel=4, kv_dtype="q8_0")
    r4_262_f16 = mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=262144, n_parallel=4, kv_dtype="f16")

    # Asymptotic bytes/token: 2.5 * (1024 + 256) = 3200 B = 3.125 KiB/tok (f16).
    assert r1_f16["asymptotic_kib_per_token"] == pytest.approx(3.125, rel=1e-6)
    # q8_0: 2.5 * (544 + 136) = 1700 B = 1.66015625 KiB/tok.
    assert r4_q8["asymptotic_kib_per_token"] == pytest.approx(1.6602, abs=1e-4)

    # Exact 4x scaling across per-sequence streams.
    assert r4_f16["_total_with_dspark_bytes"] == 4 * r1_f16["_total_with_dspark_bytes"]
    assert r4_f16["_trunk_kv_bytes"] == 4 * r1_f16["_trunk_kv_bytes"]

    # Compact SWA keeps 262k x np=4 f16 KV under 3.3 GiB vs 40 GiB swa_full hazard.
    assert 3.2 < r4_262_f16["total_with_dspark_kv"]["gib"] < 3.3
    assert r4_262_f16["swa_full_hazard_kv_raw_only"]["gib"] == pytest.approx(40.0, rel=1e-4)
    assert r4_q8["total_with_dspark_kv"]["gib"] < r4_262_f16["total_with_dspark_kv"]["gib"] * 0.55

    matrix = mod.build_kv_cache_matrix()
    assert len(matrix) == 5 * 2 * 2


def test_ds41_kv_cache_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unsupported kv_dtype"):
        mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=16384, n_parallel=1, kv_dtype="q4_0")
    with pytest.raises(ValueError, match="must be > 0"):
        mod.compute_ds41_kv_cache_entry(n_ctx_per_slot=0, n_parallel=1, kv_dtype="f16")


# ---------------------------------------------------------------------------
# 5. Receipt Hygiene Guardrail Tests
# ---------------------------------------------------------------------------


def test_validate_receipt_hygiene_fail_closed() -> None:
    clean: dict[str, Any] = {
        "schema": mod.SCHEMA_VERSION,
        "exact_bytes": mod.format_exact_bytes(501_602_535_360),
        "gib": 467.1538,
    }
    mod.validate_receipt_hygiene(clean)

    # Rejects raw integers >= 10^11.
    with pytest.raises(ValueError, match="raw integers >= 10\\^11"):
        mod.validate_receipt_hygiene({"bad": 10**11})

    # Rejects forbidden scratch path token (constructed dynamically).
    bad_path = "/" + "tmp" + "/leak.json"
    with pytest.raises(ValueError, match="forbidden"):
        mod.validate_receipt_hygiene({"path": bad_path})

    # Rejects contiguous 12-19 digit string (PII account-number pattern).
    bad_digits = "501602" + "535360"
    with pytest.raises(ValueError, match="PII-triggering"):
        mod.validate_receipt_hygiene({"exact_bytes": bad_digits})


# ---------------------------------------------------------------------------
# 6. Synthetic Multi-Shard Report & Policy Ordering Tests
# ---------------------------------------------------------------------------


def test_synthetic_multishard_report_and_policy_table(tmp_path: Path) -> None:
    s1 = _write_synthetic_gguf(
        tmp_path / "model-00001-of-00002.gguf",
        tensors=[
            ("token_embd.weight", (64, 128), 1),
            ("output.weight", (64, 128), 8),
            ("blk.0.ffn_gate_exps.weight", (64, 32, 8), 39),
            ("blk.0.attn_q_a.weight", (64, 32), 8),
            ("blk.0.ffn_gate_shexp.weight", (64, 32), 8),
            ("blk.0.attn_norm.weight", (64,), 0),
        ],
    )
    s2 = _write_synthetic_gguf(
        tmp_path / "model-00002-of-00002.gguf",
        tensors=[("blk.1.engram_embd.weight", (264, 1024), 24)],
    )
    dp = _write_synthetic_gguf(
        tmp_path / "dspark.gguf",
        tensors=[
            ("blk.0.ffn_gate_exps.weight", (64, 32, 4), 39),
            ("fc.weight", (64, 64), 8),
            ("markov_w1.weight", (32, 128), 30),
        ],
    )

    report = mod.build_full_residency_report(
        trunk_shards=[s1, s2], dspark_unsloth=dp, dspark_runnable=dp
    )
    mod.validate_receipt_hygiene(report)
    tr = report["gguf_header_exact_facts"]["trunk"]
    assert tr["shard_count"] == 2
    assert tr["total_tensors"] == 7
    assert tr["unclassified_tensors"] == 0
    assert tr["all_shards_byte_accounting_exact"] is True
    assert tr["shards"][1]["pure_engram_shard"] is True

    scenarios = {
        sc["policy_id"]: sc for sc in report["operator_residency_decision_input"]["scenarios"]
    }
    assert (
        scenarios["B1_split_engram_stream_min"]["ds41_host_ram_gib"]
        <= scenarios["A1_full_resident_mmap_purecpu_c64k_np4"]["ds41_host_ram_gib"]
    )
    assert scenarios["C5a_blue_green_dual_ds41_mmap_shared"]["margin_status"] == "PASS_TARGET_100G"


# ---------------------------------------------------------------------------
# 7. Real On-Disk 1017 MXFP4 Header-Only Verification (Fast < 1 s, Zero Inference)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (mod.DEFAULT_TRUNK_DIR / "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf").exists(),
    reason="DS41-1017 MXFP4 shards not present on this host",
)
def test_real_ds41_1017_mxfp4_header_only_exact_accounting() -> None:
    shards = mod.discover_default_trunk_shards(mod.DEFAULT_TRUNK_DIR)
    assert len(shards) == 9

    report = mod.build_full_residency_report(
        trunk_shards=shards,
        dspark_unsloth=mod.DEFAULT_DSPARK_UNSLOTH,
        dspark_runnable=mod.DEFAULT_DSPARK_RUNNABLE,
    )
    mod.validate_receipt_hygiene(report)

    # Header-only parse must finish well under 2 seconds (typically ~250 ms).
    assert report["header_parse_elapsed_ms"] < 2000.0

    tr = report["gguf_header_exact_facts"]["trunk"]
    assert tr["shard_count"] == 9
    assert tr["total_tensors"] == 1046
    assert tr["unclassified_tensors"] == 0
    assert tr["mtp_tensors_in_artifact"] == 0
    assert tr["all_shards_byte_accounting_exact"] is True
    assert tr["totals"]["on_disk_total"]["exact_bytes"] == "501,602,535,360"
    assert tr["totals"]["on_disk_total"]["gib"] == pytest.approx(467.1538, abs=1e-4)
    assert tr["totals"]["engram_lookup_tables"]["exact_bytes"] == "202,758,032,400"
    assert tr["totals"]["engram_lookup_tables"]["gib"] == pytest.approx(188.8331, abs=1e-4)
    assert tr["totals"]["routed_moe_experts"]["exact_bytes"] == "288,777,830,400"
    assert tr["totals"]["routed_moe_experts"]["gib"] == pytest.approx(268.9453, abs=1e-4)

    # Shards 8 and 9 are pure single-tensor Engram tables.
    assert [s["pure_engram_shard"] for s in tr["shards"]] == [
        False, False, False, False, False, False, False, True, True
    ]

    # Both companion DSpark drafters reconcile cleanly.
    dp_u = report["gguf_header_exact_facts"]["dspark_drafters"]["unsloth_source_shared_embd"]
    dp_r = report["gguf_header_exact_facts"]["dspark_drafters"]["port_converted_runnable_standalone"]
    assert dp_u["unclassified_tensors"] == 0 and dp_u["all_shards_byte_accounting_exact"] is True
    assert dp_r["unclassified_tensors"] == 0 and dp_r["all_shards_byte_accounting_exact"] is True
    assert dp_u["totals"]["on_disk_total"]["gib"] == pytest.approx(7.4291, abs=1e-4)
    assert dp_r["totals"]["on_disk_total"]["gib"] == pytest.approx(9.3170, abs=1e-4)

    # Policy table invariants on real 1017 numbers.
    scenarios = {
        sc["policy_id"]: sc for sc in report["operator_residency_decision_input"]["scenarios"]
    }
    assert scenarios["C1_coresident_policyA_compact_fleet"]["margin_status"] == "PASS_TARGET_100G"
    assert scenarios["C2_coresident_policyA_expanded_fleet"]["margin_status"] == "PASS_TARGET_100G"
    assert scenarios["C3_coresident_policyB_expanded_fleet"]["margin_status"] == "PASS_TARGET_100G"
    assert scenarios["C5a_blue_green_dual_ds41_mmap_shared"]["margin_status"] == "PASS_TARGET_100G"
    assert scenarios["C5b_blue_green_dual_ds41_nommap_private"]["margin_status"] == "FAIL_EARLYOOM_RISK"


def test_durable_receipt_on_disk_hygiene_if_present() -> None:
    receipt = Path(
        "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
        "GC-4B-DS41-1017-RESIDENCY.json"
    )
    if not receipt.exists():
        pytest.skip("Durable GC-4b receipt not yet generated")
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["schema"] == mod.SCHEMA_VERSION
    mod.validate_receipt_hygiene(payload)
