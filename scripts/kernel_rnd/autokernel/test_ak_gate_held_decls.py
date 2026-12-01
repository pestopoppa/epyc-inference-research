"""Unit tests for AK-GATE-HELD-DECLS-1 offline resolution audit & ak_gate v2 generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.kernel_rnd.autokernel.ak_gate_held_decls import (
    AK_GATE_PATH,
    C27R5_CPU_STORE,
    C27R5_GPU_STORE,
    HELD_DECLARATIONS,
    MK_AK_ROW_PATH,
    SCHEMA_VERSION,
    VATTN_RF7_DECL_STORE,
    audit_held_declarations,
    build_fused_decode_negctl_scaffold_cmd,
    build_vattn_rf7_cmd,
    load_ak_gate_module,
    probe_ak_gate_validate_spec,
    validate_generated_row,
)

RECEIPT_PATH = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
    "AK-GATE-HELD-DECLS-1.json"
)


def test_five_held_declarations_exist_and_named() -> None:
    expected_ids = [
        "q38fn-hostdepth-gate",
        "q8ip-ctxfix-gate",
        "vattn-rf7-gate",
        "ak-cpu-aa-calibration-q-a3b",
        "ak-fused-decode-negctl-cpu",
    ]
    assert [d["id"] for d in HELD_DECLARATIONS] == expected_ids
    for decl in HELD_DECLARATIONS:
        assert Path(decl["decl_path"]).is_file(), f"Missing decl: {decl['decl_path']}"


def test_ak_gate_v2_capabilities_and_missing_feature_probes() -> None:
    assert AK_GATE_PATH.is_file()
    assert MK_AK_ROW_PATH.is_file()
    ak_gate = load_ak_gate_module()
    assert int(ak_gate.GATE_VERSION) >= 2
    assert int(ak_gate.UNIT_SEMANTICS_VERSION) >= 10

    # Zero-knob A/A calibration refusal
    aa_errs = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-aa",
            "knobs": {},
            "arms": {"OFF": {}, "OFF2": {}},
            "expect": {"OFF": {}, "OFF2": {}},
            "baseline": ["OFF", "OFF2"],
            "metric": {"name": "ms_per_round", "higher_is_better": False},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
        },
    )
    assert any("no knobs declared" in e for e in aa_errs)
    assert any("no candidate arm" in e for e in aa_errs)

    # Empty log-line marker refusal (/proc environ witness)
    hd_errs = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-hd",
            "knobs": {"LLAMA_KV_PREV_FAST": {"kind": "env", "marker": ""}},
            "arms": {"OFF": {}, "OFF2": {}, "ON": {"LLAMA_KV_PREV_FAST": "1"}},
            "expect": {
                "OFF": {"LLAMA_KV_PREV_FAST": "absent"},
                "OFF2": {"LLAMA_KV_PREV_FAST": "absent"},
                "ON": {"LLAMA_KV_PREV_FAST": "present"},
            },
            "baseline": ["OFF", "OFF2"],
            "metric": {"name": "tok_s", "higher_is_better": True},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
        },
    )
    assert any("empty witness marker" in e for e in hd_errs)

    # Single-arm + crash_scan correctness kind refusal
    neg_errs = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-negctl",
            "knobs": {"GGML_FUSED_DECODE_ON": {"kind": "env", "marker": "fused_embd row40"}},
            "arms": {"ON": {"GGML_FUSED_DECODE_ON": "1"}},
            "expect": {"ON": {"GGML_FUSED_DECODE_ON": "present"}},
            "baseline": [],
            "metric": {"name": "wall_s", "higher_is_better": False},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
            "correctness": [{"kind": "crash_scan", "arms": ["ON"]}],
        },
    )
    assert any("need >= 2 arms" in e for e in neg_errs)
    assert any("crash_scan" in e for e in neg_errs)


@pytest.mark.skipif(
    not VATTN_RF7_DECL_STORE.is_dir(),
    reason="vattn-rf7 store not mounted",
)
def test_vattn_rf7_regenerates_and_passes_selftest(tmp_path: Path) -> None:
    row_id = "ak-c22-vattn-rf7-op-gpu-20261201-test"
    cmd = build_vattn_rf7_cmd(root=str(tmp_path), row_id=row_id, no_rehearse=True)
    res = validate_generated_row(cmd, row_id, tmp_path)
    assert res["gen_rc"] == 0, res
    assert res["spec_written"] is True
    assert res["job_written"] is True
    assert res["schema"] == "epyc.row.v3"
    assert res["generator_profile"] == "gate"
    assert res["selftest_rc"] == 0, res
    assert res["selftest_ok"] is True


@pytest.mark.skipif(
    not C27R5_CPU_STORE.is_dir(),
    reason="C27-r5 CPU store not mounted",
)
def test_fused_decode_negctl_fallback_scaffold_passes_selftest(tmp_path: Path) -> None:
    row_id = "ak-fused-decode-negctl-cpu-20261201-test"
    cmd = build_fused_decode_negctl_scaffold_cmd(
        root=str(tmp_path), row_id=row_id, no_rehearse=True
    )
    res = validate_generated_row(cmd, row_id, tmp_path)
    assert res["gen_rc"] == 0, res
    assert res["spec_written"] is True
    assert res["selftest_rc"] == 0, res
    assert res["selftest_ok"] is True


def test_full_audit_resolves_all_five_declarations() -> None:
    receipt = audit_held_declarations(run_live_generation=False)
    assert receipt["schema"] == SCHEMA_VERSION
    assert receipt["box_id"] == "AK-GATE-HELD-DECLS-1"
    assert receipt["summary"]["total_declarations"] == 5
    assert receipt["summary"]["resolved_count"] == 5
    assert receipt["summary"]["all_five_resolved"] is True

    by_id = {d["id"]: d for d in receipt["declarations"]}
    assert by_id["q38fn-hostdepth-gate"]["evidence"]["verdict"] == "KEEP"
    assert by_id["q8ip-ctxfix-gate"]["evidence"]["verdict"] == "FAIL_PERF_REGRESS"
    assert by_id["vattn-rf7-gate"]["needed_feature_landed_in_ak_gate"] is True
    assert len(by_id["ak-cpu-aa-calibration-q-a3b"]["missing_ak_gate_features"]) == 3
    assert len(by_id["ak-fused-decode-negctl-cpu"]["missing_ak_gate_features"]) == 3

    if C27R5_CPU_STORE.is_dir() and C27R5_GPU_STORE.is_dir():
        syms = receipt["c27r5_symbols"]
        assert syms["LLAMA_KV_PREV_FAST_in_cpu_libllama"] is True
        assert syms["GGML_FUSED_DECODE_ON_in_cpu_libllama"] is True
        assert syms["GGML_HIP_Q8_MF6_DET_in_gpu_libhip"] is False
        assert syms["GGML_HIP_VATTN_RF_in_gpu_libhip"] is True
        assert syms["GGML_HIP_VATTN_RF7_PREC_in_gpu_libhip"] is True


def test_committed_receipt_json_matches_schema() -> None:
    if not RECEIPT_PATH.is_file():
        pytest.skip("Receipt JSON not yet generated")
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == SCHEMA_VERSION
    assert data["summary"]["all_five_resolved"] is True
    by_id = {d["id"]: d for d in data["declarations"]}
    assert by_id["vattn-rf7-gate"]["evidence"]["regeneration_validation"]["selftest_ok"] is True
    assert (
        by_id["ak-fused-decode-negctl-cpu"]["evidence"][
            "structural_fallback_scaffold_validation"
        ]["selftest_ok"]
        is True
    )
