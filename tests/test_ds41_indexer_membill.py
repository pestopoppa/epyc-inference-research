#!/usr/bin/env python3
"""Unit tests for DS41-INDEXER-MEMBILL-1 (`scripts/benchmark/ds41_indexer_membill.py`).

Verifies:
  - Fail-closed `MemoryBill` budget overflow rejection & atomic state preservation
  - Exact `int32[512]` + 1-bit/8-tok candidate-block compact CSA2 selection math
  - Strictly `<= 2 GiB` chunked CSA2 indexer transient cap across `32K..256K` (and up to `1M`)
  - Explicit prefill transient `munmap` accounting & fail-closed prefill->decode leak detection
  - DDR5-5600 RAM single-token decode lock-in (rejecting SSD/PCIe miss-copying)
  - Prefill-only next-layer router prefetch gating (rejecting decode, small batch, eviction, >b=4)
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _REPO_ROOT / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import ds41_indexer_membill as dm  # noqa: E402


class TestMemoryBillFailClosedAndMunmap(unittest.TestCase):
    def test_fail_closed_overflow_rejection_and_atomic_rollback(self) -> None:
        bill = dm.MemoryBill(
            host_ram_budget_bytes=10 * dm.GIB,
            gpu_hbm_budget_bytes=4 * dm.GIB,
        )
        bill.reserve("weights_host", 6 * dm.GIB, domain="host_ram", phase="persistent")
        bill.reserve("trunk_gpu", 3 * dm.GIB, domain="gpu_hbm", phase="persistent")

        # Overflow on host_ram MUST raise MemoryBillOverflowError and leave live/peak untouched.
        with self.assertRaises(dm.MemoryBillOverflowError):
            bill.reserve("too_big_host", 5 * dm.GIB, domain="host_ram", phase="prefill")
        self.assertEqual(bill.live_bytes("host_ram"), 6 * dm.GIB)
        self.assertEqual(bill.peak_bytes("host_ram"), 6 * dm.GIB)
        self.assertEqual(bill.headroom_bytes("host_ram"), 4 * dm.GIB)

        # Overflow on gpu_hbm MUST raise MemoryBillOverflowError atomically.
        with self.assertRaises(dm.MemoryBillOverflowError):
            bill.reserve("too_big_gpu", 2 * dm.GIB, domain="gpu_hbm", phase="prefill")
        self.assertEqual(bill.live_bytes("gpu_hbm"), 3 * dm.GIB)
        self.assertEqual(bill.peak_bytes("gpu_hbm"), 3 * dm.GIB)

        # Transient cap violation MUST fail closed even when domain budget has room.
        with self.assertRaises(dm.MemoryBillOverflowError):
            bill.reserve(
                "over_cap_indexer",
                dm.INDEX_TRANSIENT_CAP_BYTES + 1,
                domain="host_ram",
                phase="prefill",
                reclaim_policy="munmap_transient",
                transient_cap_bytes=dm.INDEX_TRANSIENT_CAP_BYTES,
            )
        self.assertEqual(bill.live_bytes("host_ram"), 6 * dm.GIB)

        # Duplicate active name and negative/bool sizes fail closed.
        with self.assertRaises(ValueError):
            bill.reserve("weights_host", 1024, domain="host_ram", phase="persistent")
        with self.assertRaises(ValueError):
            bill.reserve("neg", -1, domain="host_ram", phase="persistent")
        with self.assertRaises(ValueError):
            bill.reserve("bool_sz", True, domain="host_ram", phase="persistent")  # type: ignore[arg-type]

    def test_explicit_prefill_transient_munmap_accounting(self) -> None:
        bill = dm.MemoryBill(
            host_ram_budget_bytes=20 * dm.GIB,
            gpu_hbm_budget_bytes=8 * dm.GIB,
        )
        bill.reserve("resident_weights", 10 * dm.GIB, domain="host_ram", phase="persistent")

        # Large host prefill transient (>= 4 MiB) MUST use munmap_transient policy.
        with self.assertRaises(dm.MemoryBillOverflowError):
            bill.reserve(
                "bad_glibc_arena_scratch",
                512 * dm.MIB,
                domain="host_ram",
                phase="prefill",
                reclaim_policy="resident",
            )

        bill.reserve(
            "prefill_wave_scratch",
            1536 * dm.MIB,
            domain="host_ram",
            phase="prefill",
            reclaim_policy="munmap_transient",
        )
        self.assertEqual(bill.live_bytes("host_ram"), 10 * dm.GIB + 1536 * dm.MIB)
        self.assertEqual(len(bill.unreleased_prefill_transients()), 1)

        # Transitioning to decode without munmap MUST fail closed!
        with self.assertRaises(dm.MemoryBillOverflowError):
            bill.assert_prefill_transients_munmapped()

        # Explicit munmap releases pages back to OS while preserving peak accounting.
        rep = bill.release_prefill_transients()
        self.assertEqual(rep["munmapped_count"], 1)
        self.assertEqual(rep["munmapped_bytes"], 1536 * dm.MIB)
        self.assertEqual(rep["remaining_unreleased_prefill_transients"], 0)
        self.assertEqual(bill.live_bytes("host_ram"), 10 * dm.GIB)
        self.assertEqual(bill.peak_bytes("host_ram"), 10 * dm.GIB + 1536 * dm.MIB)
        self.assertEqual(bill.total_munmapped_bytes, 1536 * dm.MIB)
        self.assertTrue(bill.munmap_events[0].reclaimed_to_os)
        self.assertTrue(bill.munmap_events[0].avoided_glibc_arena_retention)
        bill.assert_prefill_transients_munmapped()


class TestChunkedCSA2IndexerModel(unittest.TestCase):
    def test_chunked_indexer_stays_within_2gib_across_32k_to_256k_and_1m(self) -> None:
        geom = dm.DS41Geometry()
        self.assertEqual(geom.selected_keys, 640)
        self.assertEqual(geom.index_id_bytes_per_row, 512 * 4)

        # Verify across 32K..256K (plus 512K & 1M) for both served span (953) and wide 16,384-row calls.
        for ctx in (32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576):
            for span in (geom.served_span_rows, 4096, 16_384):
                plan = dm.plan_chunked_csa2_indexer(
                    context_positions=ctx,
                    span_rows=span,
                    geometry=geom,
                    transient_cap_bytes=dm.INDEX_TRANSIENT_CAP_BYTES,
                )
                self.assertTrue(plan.within_transient_cap)
                self.assertLessEqual(
                    plan.peak_transient_bytes,
                    dm.INDEX_TRANSIENT_CAP_BYTES,
                    msg=f"ctx={ctx}, span={span} breached 2 GiB cap",
                )
                self.assertGreaterEqual(plan.block_rows, 1)
                self.assertLessEqual(plan.block_rows, span)
                self.assertEqual(plan.selected_ids_bytes, span * 512 * 4)
                expected_bitset_row = (ctx + 63) // 64  # 1 bit per 8-tok block = 1 byte per 64 pos
                self.assertEqual(plan.candidate_bitset_bytes, span * expected_bitset_row)
                self.assertEqual(
                    plan.compact_kept_selection_bytes,
                    plan.selected_ids_bytes + plan.candidate_bitset_bytes,
                )
                self.assertGreater(plan.compact_vs_dense_ratio, 10.0)

        # Wide 16,384-row call at 256K MUST chunk into multiple <= 2 GiB scoring blocks.
        wide_256k = dm.plan_chunked_csa2_indexer(context_positions=262_144, span_rows=16_384)
        self.assertGreater(wide_256k.n_scoring_blocks, 1)
        self.assertLess(wide_256k.block_rows, 16_384)
        self.assertLessEqual(wide_256k.peak_transient_bytes, dm.INDEX_TRANSIENT_CAP_BYTES)

        # At 256K with 953 served span rows, single block fits strictly under 2 GiB (~1.17 GiB).
        served_256k = dm.plan_chunked_csa2_indexer(context_positions=262_144, span_rows=953)
        self.assertEqual(served_256k.n_scoring_blocks, 1)
        self.assertEqual(served_256k.block_rows, 953)
        self.assertLessEqual(served_256k.peak_transient_bytes, dm.INDEX_TRANSIENT_CAP_BYTES)

        # Context beyond DS41 1M limit or impossibly small cap MUST fail closed.
        with self.assertRaises(dm.MemoryBillOverflowError):
            dm.plan_chunked_csa2_indexer(context_positions=2_000_000)
        with self.assertRaises(dm.MemoryBillOverflowError):
            dm.plan_chunked_csa2_indexer(
                context_positions=262_144,
                span_rows=953,
                transient_cap_bytes=1024,
            )


class TestDDR5DecodeLockinAndPrefillOnlyPrefetch(unittest.TestCase):
    def test_ddr5_5600_single_token_decode_lockin(self) -> None:
        # Allowed DDR5-5600 RAM decode mode passes and quantifies speedup vs PCIe/SSD.
        ok = dm.enforce_ddr5_decode_lockin(
            phase="decode",
            expert_execution_mode="ddr5_ram_cpu_share",
            n_tokens=1,
            quant_format="mxfp4",
        )
        self.assertTrue(ok["ddr5_lockin_enforced"])
        self.assertTrue(ok["locked_to_ddr5_ram"])
        self.assertGreater(ok["ddr5_vs_pcie_speedup"], 15.0)
        self.assertGreater(ok["ddr5_vs_ssd_speedup"], 30.0)

        # SSD streaming & PCIe H2D miss-copying MUST fail closed in single-token decode!
        for bad_mode in ("ssd_stream", "pcie_h2d_miss_copy", "gpu_lru_offload_pcie", "pcie_offload"):
            with self.assertRaises(dm.PolicyViolationError):
                dm.enforce_ddr5_decode_lockin(
                    phase="decode",
                    expert_execution_mode=bad_mode,
                    n_tokens=1,
                    quant_format="mxfp4",
                )
            with self.assertRaises(dm.PolicyViolationError):
                dm.enforce_ddr5_decode_lockin(
                    phase="prefill",
                    expert_execution_mode=bad_mode,
                    n_tokens=1,  # single-token is locked to DDR5 RAM even if mislabeled prefill!
                    quant_format="exl3_3bpw",
                )

    def test_prefill_only_next_layer_router_prefetch_guard(self) -> None:
        guard = dm.RouterPrefetchGuard(min_prefill_tokens=64, quant_format="mxfp4")
        bill = dm.MemoryBill(
            host_ram_budget_bytes=100 * dm.GIB,
            gpu_hbm_budget_bytes=10 * dm.GIB,
        )

        # Batched prefill (n_tokens >= 64, empty slots only, b <= 4) is AUTHORIZED and billed!
        dec = guard.authorize(
            phase="prefill",
            n_tokens=256,
            staging_buffers=4,
            evict_resident_slots=False,
            bill=bill,
        )
        self.assertTrue(dec.authorized)
        self.assertEqual(dec.staging_buffers, 4)
        self.assertEqual(dec.staging_bytes, 4 * dm.EXPERT_RECORD_BYTES_BY_QUANT["mxfp4"])
        self.assertEqual(bill.live_bytes("gpu_hbm"), dec.staging_bytes)

        # Decode phase (single-token OR batched) MUST be rejected!
        for bad_phase in ("decode", "verify", "generation"):
            with self.assertRaises(dm.PolicyViolationError):
                guard.authorize(phase=bad_phase, n_tokens=1)
            with self.assertRaises(dm.PolicyViolationError):
                guard.authorize(phase=bad_phase, n_tokens=128)

        # Sub-threshold prefill token count MUST be rejected.
        with self.assertRaises(dm.PolicyViolationError):
            guard.authorize(phase="prefill", n_tokens=1)
        with self.assertRaises(dm.PolicyViolationError):
            guard.authorize(phase="prefill", n_tokens=32)

        # Evicting resident slots MUST be rejected (empty-slots-only guarantee).
        with self.assertRaises(dm.PolicyViolationError):
            guard.authorize(phase="prefill", n_tokens=256, evict_resident_slots=True)

        # Exceeding b=4 pinned DMA staging pool MUST be rejected.
        with self.assertRaises(dm.PolicyViolationError):
            guard.authorize(phase="prefill", n_tokens=256, staging_buffers=5)

    def test_end_to_end_ds41_memory_bill_planner_and_cli(self) -> None:
        for ctx in (32_768, 65_536, 131_072, 262_144):
            rep = dm.plan_ds41_memory_bill(
                context_positions=ctx,
                quant_format="mxfp4",
                prefill_batch_tokens=512,
                enable_router_prefetch=True,
                decode_expert_mode="ddr5_ram_cpu_share",
            )
            self.assertEqual(rep["schema_version"], dm.SCHEMA_VERSION)
            self.assertTrue(rep["indexer_plan"]["within_transient_cap"])
            self.assertLessEqual(
                rep["indexer_plan"]["peak_transient_bytes"],
                dm.INDEX_TRANSIENT_CAP_BYTES,
            )
            self.assertEqual(rep["prefill_munmap"]["remaining_unreleased_prefill_transients"], 0)
            self.assertGreater(rep["memory_bill"]["total_munmapped_bytes"], 0)
            self.assertTrue(rep["router_prefetch"]["authorized"])
            self.assertTrue(rep["decode_lockin"]["locked_to_ddr5_ram"])

        # Tight host budget MUST fail closed with MemoryBillOverflowError.
        with self.assertRaises(dm.MemoryBillOverflowError):
            dm.plan_ds41_memory_bill(
                context_positions=131_072,
                quant_format="mxfp4",
                host_ram_budget_bytes=256 * dm.GIB,  # insufficient for 288.8 GB experts + 195 GiB Engram
            )

        # Failing to release prefill transients before decode MUST fail closed.
        with self.assertRaises(dm.MemoryBillOverflowError):
            dm.plan_ds41_memory_bill(
                context_positions=131_072,
                release_prefill_before_decode=False,
            )

        # CLI JSON smoke test.
        proc = subprocess.run(
            [
                sys.executable,
                str(_BENCH_DIR / "ds41_indexer_membill.py"),
                "--ctx-tokens",
                "262144",
                "--quant",
                "exl3_3bpw",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["context_positions"], 262_144)
        self.assertLessEqual(
            payload["indexer_plan"]["peak_transient_bytes"],
            dm.INDEX_TRANSIENT_CAP_BYTES,
        )


if __name__ == "__main__":
    unittest.main()
