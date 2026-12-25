"""Acceptance tests for NUMA-MI210-SDMA-LATTE-AND-CHIPLETS-1 receipt."""
from __future__ import annotations

import json
from pathlib import Path

RECEIPT = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "NUMA-MI210-SDMA-LATTE-2XMI210.json"


def _load() -> dict:
    assert RECEIPT.exists(), f"missing receipt: {RECEIPT}"
    return json.loads(RECEIPT.read_text())


def test_schema_and_identities():
    d = _load()
    assert d["schema"] == "epyc.numa_mi210_sdma_latte.v1"
    assert d["row"] == "NUMA-MI210-SDMA-LATTE-AND-CHIPLETS-1"
    assert d["amd_dma_latte_commit"] == "893db061cdbd7d2f0465c3e203e1ad3776abca8c"
    hw = d["hardware"]
    assert "Weight between two GPUs" in hw["pcie_topo_rocm_smi"]
    assert "Numa Node: 1" in hw["pcie_topo_rocm_smi"]
    assert "Numa Node: 2" in hw["pcie_topo_rocm_smi"]
    assert "NUMA node: 1" in hw["lspci_link_caps"]
    assert "NUMA node: 2" in hw["lspci_link_caps"]


def test_amd_dma_latte_all_runs_passed_and_monotonic():
    d = _load()
    runs = d["amd_dma_latte_runs"]
    required = [
        "p2p_0to1_sync0_prelaunch0",
        "p2p_0to1_sync0_prelaunch1",
        "p2p_0to1_sync1_prelaunch0",
        "p2p_0to1_sync2_atomic",
        "p2p_0to1_qsize4k",
        "ag_pcpy_2gpu",
        "ag_bcst_2gpu",
        "aa_pcpy_2gpu",
    ]
    for name in required:
        r = runs[name]
        assert r["rc"] == 0, f"{name} failed with rc={r['rc']}"
        assert len(r["parsed_rows"]) >= 10, f"{name} missing size sweep rows"

    # P2P phase breakdown (size, control, schedule, copy, sync): copy time must grow monotonically
    p2p_rows = runs["p2p_0to1_sync0_prelaunch0"]["parsed_rows"]
    copies = [row["vals"][3] for row in p2p_rows]
    assert copies == sorted(copies) and copies[-1] > 500_000.0
    # 16 MiB raw SDMA wire BW > 25 GB/s
    sz_last, _, _, copy_ns, _ = p2p_rows[-1]["vals"]
    assert sz_last == 16777216.0
    assert (sz_last / copy_ns) > 25.0


def test_hip_sdma_vs_cu_overlap_and_serialization():
    d = _load()
    mat = d["hip_push_pull_cu_overlap_matrix"]
    assert mat["can_p2p_01"] == 1 and mat["can_p2p_10"] == 1
    assert mat["bg_solo_ms"] > 1.0
    rows = mat["rows"]

    def find(mode: str, sz: int, batch: int = 1, streams: int = 1, overlap: int = 0) -> dict:
        hits = [
            r for r in rows
            if r["mode"] == mode and r["bytes"] == sz and r["batch"] == batch
            and r["streams"] == streams and r["overlap"] == overlap
        ]
        assert len(hits) == 1, f"expected 1 row for {(mode, sz, batch, streams, overlap)}, got {len(hits)}"
        return hits[0]

    # Hardware SDMA (>=4 MiB) beats CU gather decisively under active compute overlap
    sdma_4m_ov = find("p2p_push_0to1", 4194304, overlap=1)
    cu_4m_ov = find("cu_p2p_push_0to1", 4194304, overlap=1)
    assert sdma_4m_ov["med_us"] < cu_4m_ov["med_us"] * 0.3

    sdma_16m_ov = find("p2p_push_0to1", 16777216, overlap=1)
    cu_16m_ov = find("cu_p2p_push_0to1", 16777216, overlap=1)
    assert sdma_16m_ov["med_us"] < cu_16m_ov["med_us"] * 0.5
    assert sdma_16m_ov["bw_gbs"] > 25.0

    # Disjoint B2B batching amortizes fixed overhead at 16 KiB without exceeding PCIe Gen4x16 ceiling
    b1 = find("p2p_b2b_disjoint", 16384, batch=4)
    b16 = find("p2p_b2b_disjoint", 16384, batch=16)
    s1 = find("p2p_push_0to1", 16384, batch=1)
    assert b16["per_copy_us"] < b1["per_copy_us"] < s1["per_copy_us"]
    assert all(r["bw_gbs"] < 32.0 for r in rows if r["mode"] == "p2p_b2b_disjoint")

    # Queue serialization: 1/2/4/8 concurrent 4 MiB streams serialize near ~26-27 GB/s aggregate
    q1 = find("sdma_queue_serialization_4m", 4194304, batch=1, streams=1)
    q8 = find("sdma_queue_serialization_4m", 4194304, batch=8, streams=8)
    assert q8["med_us"] > q1["med_us"] * 6.5
    assert 24.0 < q8["bw_gbs"] < 30.0
