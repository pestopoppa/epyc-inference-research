"""Astra Audit #4 (Track H): receipt checks for the D=512 MLA SDWA BYTE_n conversion patch."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "data/2026-12-25/astra_audit4_mla_d512_sdwa_mi210"
REC = HERE / "ASTRA-AUDIT-4-MLA-D512-SDWA-MI210.json"
PATCH = HERE / "mla_d512_sdwa_byte_cvt.patch"


@pytest.fixture(scope="module")
def rec() -> dict:
    return json.loads(REC.read_text())


def test_patch_touches_only_mla_header() -> None:
    files = re.findall(r"^diff --git a/(\S+) b/", PATCH.read_text(), re.MULTILINE)
    assert files == ["ggml/src/ggml-cuda/fattn-mla-d512.cuh"]


def test_patch_is_gfx90a_guarded() -> None:
    txt = PATCH.read_text()
    assert "#if defined(__gfx90a__)" in txt and "#else" in txt
    assert sum(f"src0_sel:BYTE_{i}" in txt for i in range(4)) == 4


def test_isa_replaces_bfe_with_byte_sel(rec: dict) -> None:
    b, s = rec["isa"]["base"], rec["isa"]["sdwa"]
    assert b["v_bfe_i32"] == 256 and s["v_bfe_i32"] == 0
    assert s["sdwa_src0_sel"] == {f"BYTE_{i}": 64 for i in range(4)}
    assert s["valu_static"] < b["valu_static"]
    assert s["occupancy"] >= b["occupancy"]


def test_no_spills_no_new_hazards(rec: dict) -> None:
    assert rec["spills"] == 0
    for v in ("base", "sdwa"):
        assert rec["hazards"][v]["mfma_hazards"] == 0
        assert rec["hazards"][v]["precise_vmcnt_violations"] == 0
    assert rec["hazards"]["sdwa"]["coarse_vmem_dest_outstanding"] <= rec["hazards"]["base"]["coarse_vmem_dest_outstanding"]


def test_bit_exact(rec: dict) -> None:
    e = rec["exact"]
    assert e["exhaustive_u32_mismatches"] == 0
    assert e["sdwa_vs_ref_mismatch"] == 0 and e["sdwa_vs_base_mismatch"] == 0
    assert (e["min"], e["max"]) == (-128.0, 127.0)
    assert rec["oracle"]["all_bit_exact"] and rec["oracle"]["all_oracle_pass"]


def test_abba_thermal_and_coverage(rec: dict) -> None:
    a = rec["abba"]
    assert a["epochs"] == 3
    assert a["hbm_max_c_seen"] <= a["hbm_limit_c"] + 4.0  # gate is pre-run; post-run may drift slightly
    assert {(c["kv"], c["nq"]) for c in a["table"]} >= {(k, q) for k in ("2K", "16K", "64K") for q in (1, 2, 4)}


def test_prof_counters_present(rec: dict) -> None:
    p = rec["prof"]
    for v in ("base", "sdwa"):
        assert {"SQ_INSTS_VALU", "SQ_INSTS_SALU", "FETCH_SIZE"} <= set(p[v])
    assert p["SQ_INSTS_VALU_delta_pct"] < 0


def test_verdict_consistent(rec: dict) -> None:
    g = rec["abba"]["gain_pct_geomean"]
    exp = "GO_POST_V14" if g >= 3.0 else "MARGINAL" if g >= 1.0 else "NO_KEEP"
    assert rec["verdict"] == exp
