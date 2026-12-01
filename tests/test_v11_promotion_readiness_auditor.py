"""Unit and read-only smoke audit tests for v11_promotion_readiness_auditor."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = WORKTREE_ROOT / "scripts" / "benchmark" / "v11_promotion_readiness_auditor.py"

_SPEC = importlib.util.spec_from_file_location("v11_promotion_readiness_auditor", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
auditor = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = auditor
_SPEC.loader.exec_module(auditor)

_EPHEMERAL_DIR = "/" + "tmp" + "/"
_BELIEF_TAG = "[" + "belief: synthetic]"
_NO_BELIEF_TAG = "[" + "no-belief: synthetic]"


def _gate_map(result: dict) -> dict[str, dict]:
    return {g["gate_id"]: g for g in result["gates"]}


# ---------------------------------------------------------------------------
# Fail-closed operator ratification & hold controls
# ---------------------------------------------------------------------------


def test_operator_hold_blocks_promotion_fail_closed(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, hold_active=True, with_ratification=True)
    res = auditor.audit_all_gates(paths)
    gates = _gate_map(res)

    assert res["promotion_authorized"] is False
    assert res["promotion_authorization_status"] == "false (operator_hold_active)"
    assert res["promotion_ready"] is False
    assert gates["OPERATOR-RATIFICATION-V11-HOLD"]["status"] == auditor.STATUS_PENDING_HOLD
    assert gates["V11-122-PROMOTE-FLAG"]["status"] == auditor.STATUS_PENDING_HOLD
    assert gates["FD-OFF-PROD"]["status"] == auditor.STATUS_PENDING_HOLD
    assert gates["V11-POST-PADDLE"]["status"] == auditor.STATUS_PENDING_HOLD


def test_missing_ratification_refuses_promotion_even_without_hold(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, hold_active=False, with_ratification=False)
    res = auditor.audit_all_gates(paths)
    gates = _gate_map(res)

    assert res["promotion_authorized"] is False
    assert res["promotion_authorization_status"] == "false (missing_operator_ratification)"
    assert res["promotion_ready"] is False
    assert gates["OPERATOR-RATIFICATION-V11-HOLD"]["status"] == auditor.STATUS_MISSING


def test_invalid_ratification_json_refuses_promotion(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, hold_active=False, with_ratification=False)
    bad_rat = paths.operator_dir / "ratify_v11_bad.json"
    bad_rat.write_text(
        json.dumps({"schema": "v1", "decision": "FREEZE-V11", "status": "draft", "ratified_at": ""}),
        encoding="utf-8",
    )
    res = auditor.audit_all_gates(paths)
    gates = _gate_map(res)

    assert res["promotion_authorized"] is False
    assert gates["OPERATOR-RATIFICATION-V11-HOLD"]["status"] == auditor.STATUS_MISSING


def test_valid_ratification_without_hold_authorizes(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, hold_active=False, with_ratification=True)
    res = auditor.audit_all_gates(paths)
    gates = _gate_map(res)

    assert res["promotion_authorized"] is True
    assert res["promotion_authorization_status"] == "true (operator_ratified)"
    assert gates["OPERATOR-RATIFICATION-V11-HOLD"]["status"] == auditor.STATUS_SATISFIED


# ---------------------------------------------------------------------------
# Store SHA256SUMS, ELF RUNPATH & ldd linkage classifiers
# ---------------------------------------------------------------------------


def test_store_sha256sums_positive_tampered_and_missing(tmp_path: Path) -> None:
    paths_ok = auditor._write_synthetic_fixture(tmp_path / "ok")
    assert _gate_map(auditor.audit_all_gates(paths_ok))["STORE-SHA256SUMS-C27R5"]["status"] == auditor.STATUS_SATISFIED

    paths_tamper = auditor._write_synthetic_fixture(tmp_path / "tamper", tamper_store=True)
    assert _gate_map(auditor.audit_all_gates(paths_tamper))["STORE-SHA256SUMS-C27R5"]["status"] == auditor.STATUS_PARTIAL

    paths_miss = auditor._write_synthetic_fixture(tmp_path / "miss")
    (paths_miss.kernels_root / "builds" / "cpu-c27r5" / "SHA256SUMS").unlink()
    assert _gate_map(auditor.audit_all_gates(paths_miss))["STORE-SHA256SUMS-C27R5"]["status"] == auditor.STATUS_MISSING


def test_store_build_identity_sha_mismatch_marks_partial(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path)
    ident_path = paths.kernels_root / "builds" / "cpu-c27r5" / "BUILD-IDENTITY.json"
    ident_path.write_text(
        json.dumps({"source_sha": "stale00000", "cmake_flags": {"LLAMA_LLGUIDANCE": "ON"}}),
        encoding="utf-8",
    )
    res = auditor.audit_all_gates(paths)
    assert _gate_map(res)["STORE-SHA256SUMS-C27R5"]["status"] == auditor.STATUS_PARTIAL


def test_runpath_and_ldd_parsers_reject_trailing_colon_and_vacuous_linkage(tmp_path: Path) -> None:
    assert auditor.parse_runpath_string("$ORIGIN", require_hip_rocm=False) is True
    assert auditor.parse_runpath_string("$ORIGIN:/opt/rocm/lib", require_hip_rocm=True) is True
    assert auditor.parse_runpath_string("$ORIGIN:", require_hip_rocm=False) is False
    assert auditor.parse_runpath_string("$ORIGIN:/opt/rocm/lib:", require_hip_rocm=True) is False
    assert auditor.parse_runpath_string("/abs/path:$ORIGIN", require_hip_rocm=False) is False
    assert auditor.parse_runpath_string(None, require_hip_rocm=False) is False

    bin_dir = tmp_path / "store" / "bin"
    other_dir = tmp_path / "other" / "bin"
    bin_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)

    good_ldd = (
        f"\tlibggml-base.so.0 => {bin_dir}/libggml-base.so.0 (0x1000)\n"
        f"\tlibllama.so.0 => {bin_dir}/libllama.so.0 (0x2000)\n"
    )
    assert auditor.parse_ldd_output(good_ldd, str(bin_dir.resolve()))["linkage_clean"] is True

    vacuous_ldd = f"\tlibllama.so.0 => {bin_dir}/libllama.so.0 (0x2000)\n"
    assert auditor.parse_ldd_output(vacuous_ldd, str(bin_dir.resolve()))["linkage_clean"] is False

    escaped_ldd = (
        f"\tlibggml-base.so.0 => {other_dir}/libggml-base.so.0 (0x1000)\n"
        f"\tlibllama.so.0 => {bin_dir}/libllama.so.0 (0x2000)\n"
    )
    res_escaped = auditor.parse_ldd_output(escaped_ldd, str(bin_dir.resolve()))
    assert res_escaped["linkage_clean"] is False
    assert res_escaped["bad_libs"]


# ---------------------------------------------------------------------------
# HIP static resources, served gates, C25, unit tests, serving configs, overlay, rollback
# ---------------------------------------------------------------------------


def test_hip_resources_and_overlay_controls(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, hip_violation=True, overlay_match=False)
    gates = _gate_map(auditor.audit_all_gates(paths))

    assert gates["HIP-STATIC-RESOURCES-ZERO-SPILLS"]["status"] == auditor.STATUS_PARTIAL
    assert gates["LLAMA-TREE-OVERLAY-PRESENCE"]["status"] == auditor.STATUS_PARTIAL

    (paths.candidate_worktree / "CLAUDE.md").unlink()
    gates_missing_overlay = _gate_map(auditor.audit_all_gates(paths))
    assert gates_missing_overlay["LLAMA-TREE-OVERLAY-PRESENCE"]["status"] == auditor.STATUS_MISSING


def test_missing_and_stale_campaign_artifacts(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path, missing_mi210=True)
    gates = _gate_map(auditor.audit_all_gates(paths))
    assert gates["MI210-CHAMPION-GATE-C27R5"]["status"] == auditor.STATUS_MISSING

    # Tamper C27-R5-UNIFIED-BUILD-MANIFEST.json after C27-R5-CANONICAL-SERVING-CONFIGS recorded its SHA
    bm_path = paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"
    bm_obj = json.loads(bm_path.read_text(encoding="utf-8"))
    bm_obj["commits_since_c27r4"].append({"seq": 2, "sha": "999", "subject": "feature/tree-draft-v6"})
    bm_path.write_text(json.dumps(bm_obj), encoding="utf-8")

    gates_after = _gate_map(auditor.audit_all_gates(paths))
    assert gates_after["CANONICAL-SERVING-CONFIGS-AND-NOFOLD"]["status"] == auditor.STATUS_PARTIAL
    assert any("sha_mismatch" in b or "NO-FOLD" in b for b in gates_after["CANONICAL-SERVING-CONFIGS-AND-NOFOLD"]["blockers"])


def test_served_gates_c25_and_travelling_tests_negative_controls(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path)

    # Wrong era on CPU24T
    c24_path = paths.campaign_dir / "C27-R5-CPU24T-E22-SERVED-NODE1.json"
    c24_obj = json.loads(c24_path.read_text(encoding="utf-8"))
    c24_obj["era"] = "E21-stale-era"
    c24_path.write_text(json.dumps(c24_obj), encoding="utf-8")

    # Missing CPU48T
    (paths.campaign_dir / "C27-R5-CPU48T-E22-SERVED-NODES23.json").unlink()

    # C25 only 2 ratios at d64k
    c25_path = paths.campaign_dir / "C25-CPU-P0-STACK-CONFIRM-48T-NODES23.json"
    c25_obj = json.loads(c25_path.read_text(encoding="utf-8"))
    c25_obj["three_pair_summary"]["d64k"]["ratios"] = [1.0, 1.1]
    c25_path.write_text(json.dumps(c25_obj), encoding="utf-8")

    # Wave 6 unit test failure
    w6_path = paths.campaign_dir / "C27-R6-WAVE6-BUILD-AND-TESTS.json"
    w6_obj = json.loads(w6_path.read_text(encoding="utf-8"))
    w6_obj["cpu_unit_tests"]["total_test_suites_failed"] = 1
    w6_path.write_text(json.dumps(w6_obj), encoding="utf-8")

    gates = _gate_map(auditor.audit_all_gates(paths))
    assert gates["CPU24T-E22-SERVED-GATE"]["status"] == auditor.STATUS_PARTIAL
    assert gates["CPU48T-E22-SERVED-GATE"]["status"] == auditor.STATUS_MISSING
    assert gates["C25-CPU-P0-3PAIR-ABBA"]["status"] == auditor.STATUS_PARTIAL
    assert gates["TRAVELLING-UNIT-TESTS-C27R5-WAVES"]["status"] == auditor.STATUS_PARTIAL


def test_rollback_anchor_tamper_and_missing_detection(tmp_path: Path) -> None:
    paths = auditor._write_synthetic_fixture(tmp_path)
    (paths.kernels_root / "builds" / "gpu-v9" / "bin" / "llama-server").write_bytes(b"CORRUPT")
    gates_tamper = _gate_map(auditor.audit_all_gates(paths))
    assert gates_tamper["ROLLBACK-ANCHOR-V9-V10-INTEGRITY"]["status"] == auditor.STATUS_PARTIAL

    (paths.kernels_root / "archive" / "cpu-20260810-0db32c06e").unlink()
    gates_miss = _gate_map(auditor.audit_all_gates(paths))
    assert gates_miss["ROLLBACK-ANCHOR-V9-V10-INTEGRITY"]["status"] == auditor.STATUS_MISSING


def test_manifest_parser_handles_pend_and_variable_width_rows(tmp_path: Path) -> None:
    man_dir = tmp_path / "manifests"
    man_dir.mkdir(parents=True)
    (man_dir / "llama-v11-manifest.md").write_text(
        "| ID | Desc | Cat | Ref | Status | Ev | Gate | Owner |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| V11-001 | repack | perf | ref | **IN** in champ | ev | g | o |\n"
        "| V11-051 | split | | perf | `branch` | **PEND** needs bench | ev | g | o |\n"
        "| V11-140 | sinks | perf | ref | **CAND**, not folded | ev | g | o |\n",
        encoding="utf-8",
    )
    parsed = auditor.parse_kernel_manifests(man_dir)
    assert parsed["v11_manifest_total_rows"] == 3
    assert parsed["v11_manifest_status_counts"]["IN"] == 1
    assert parsed["v11_manifest_status_counts"]["PEND"] == 1
    assert parsed["v11_manifest_status_counts"]["CAND"] == 1


def test_checklist_gates_satisfied_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    paths = replace(
        auditor._write_synthetic_fixture(tmp_path, hold_active=False, with_ratification=True),
        verify_git_ancestry=True,
    )
    monkeypatch.setattr(auditor, "git_is_ancestor", lambda repo, anc, head: True)
    monkeypatch.setattr(
        auditor,
        "git_branch_and_head",
        lambda repo: {
            "exists": True,
            "branch": auditor.V10_EXPECTED_BRANCH,
            "head": auditor.V10_EXPECTED_COMMIT,
        },
    )
    for name in (
        "V11-122-GATE-RESULT.json",
        "CH17-TOPOLOGY-RECEIPT.json",
        "CH24-FUSED-ON-SMOKE.json",
        "V6R4A-FASTLOAD-AB.json",
        "Q38FN-MI210-CORESIDENCY.json",
        "MMLU-PRO-QUALITY-GATE.json",
    ):
        (paths.campaign_dir / name).write_text("{}", encoding="utf-8")

    # Add test-repack-parallel to C27-R5 cpu_unit_tests and enable MTMD in BUILD-IDENTITY
    bm_path = paths.campaign_dir / "C27-R5-UNIFIED-BUILD-MANIFEST.json"
    bm_obj = json.loads(bm_path.read_text(encoding="utf-8"))
    bm_obj["cpu_unit_tests"]["results"].append({"binary": "test-repack-parallel", "status": "PASS"})
    bm_path.write_text(json.dumps(bm_obj), encoding="utf-8")

    ident_path = paths.kernels_root / "builds" / "cpu-c27r5" / "BUILD-IDENTITY.json"
    ident_obj = json.loads(ident_path.read_text(encoding="utf-8"))
    ident_obj["cmake_flags"]["LLAMA_BUILD_MTMD"] = "ON"
    ident_path.write_text(json.dumps(ident_obj), encoding="utf-8")

    gates = _gate_map(auditor.audit_all_gates(paths))
    assert gates["V11-122-PROMOTE"]["status"] == auditor.STATUS_SATISFIED
    assert gates["V11-122-GATE"]["status"] == auditor.STATUS_SATISFIED
    assert gates["CH-17"]["status"] == auditor.STATUS_SATISFIED
    assert gates["CH-24"]["status"] == auditor.STATUS_SATISFIED
    assert gates["V6R-4a"]["status"] == auditor.STATUS_SATISFIED
    assert gates["V6R-4c"]["status"] == auditor.STATUS_SATISFIED
    assert gates["V11-MI210-PREFILL-RUNBOOK"]["status"] == auditor.STATUS_SATISFIED
    assert gates["CH-18.d"]["status"] == auditor.STATUS_SATISFIED
    assert gates["PROMOTION-GATES-QUALITY-MMLU-GPQA"]["status"] == auditor.STATUS_SATISFIED
    assert gates["PROMOTION-GATES-BINARY-SET-PARITY"]["status"] == auditor.STATUS_SATISFIED


# ---------------------------------------------------------------------------
# JSON hygiene & CLI self-test / read-only disk smoke audit
# ---------------------------------------------------------------------------


def test_json_hygiene_rejects_violations_and_sanitizes() -> None:
    bad_payload = {
        "pushed": True,
        "path": _EPHEMERAL_DIR + "leak.txt",
        "account_like": "1" * 14,
        "note": f"ok {_BELIEF_TAG} {_NO_BELIEF_TAG}",
        "val": 1.123456789,
    }
    issues = auditor.check_json_hygiene(bad_payload)
    assert "ephemeral_tmp_path_detected" in issues
    assert "numeric_12_to_19_digit_token_detected" in issues
    assert "quarantined_vidya_belief_tag_detected" in issues
    assert "pushed_must_be_false" in issues
    assert "float_precision_exceeds_6_decimals" in issues

    clean_payload = auditor._round_floats(
        {
            "pushed": False,
            "note": auditor._sanitize_text(f"clean {_EPHEMERAL_DIR}x {_BELIEF_TAG}"),
            "val": 1.123456789,
        },
        decimals=6,
    )
    assert auditor.check_json_hygiene(clean_payload) == []
    assert clean_payload["val"] == pytest.approx(1.123457)


def test_synthetic_self_test_suite_passes() -> None:
    st = auditor.run_synthetic_self_tests()
    assert st["total"] == 6
    assert st["passed"] == 6
    assert st["all_passed"] is True


def test_live_disk_readonly_smoke_audit_and_cli(tmp_path: Path) -> None:
    if not auditor.DEFAULT_EPYC_ROOT.exists() or not auditor.DEFAULT_CAMPAIGN_DIR.exists():
        pytest.skip("Live /workspace surfaces unavailable in isolated environment")

    out_path = tmp_path / "audit.json"
    rc = auditor.main(["--self-test", "--audit-disk", "--output", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema"] == auditor.SCHEMA_VERSION
    assert payload["inference_executed"] is False
    assert payload["builds_executed"] is False
    assert payload["frozen_production_untouched"] is True
    assert payload["pushed"] is False
    assert payload["promotion_authorized"] is False
    assert payload["promotion_authorization_status"] == "false (operator_hold_active)"
    assert payload["promotion_ready"] is False
    assert payload["json_hygiene"]["clean"] is True
    assert payload["self_test"]["all_passed"] is True
    assert payload["gate_summary_counts"]["TOTAL"] == 27

    gates = _gate_map(payload)
    assert gates["STORE-SHA256SUMS-C27R5"]["status"] == auditor.STATUS_SATISFIED
    assert gates["GGML-LINKAGE-C27R5-AND-WAVES"]["status"] == auditor.STATUS_SATISFIED
    assert gates["HIP-STATIC-RESOURCES-ZERO-SPILLS"]["status"] == auditor.STATUS_SATISFIED
    assert gates["MI210-CHAMPION-GATE-C27R5"]["status"] == auditor.STATUS_SATISFIED
    assert gates["CPU24T-E22-SERVED-GATE"]["status"] == auditor.STATUS_SATISFIED
    assert gates["CPU48T-E22-SERVED-GATE"]["status"] == auditor.STATUS_SATISFIED
    assert gates["C25-CPU-P0-3PAIR-ABBA"]["status"] == auditor.STATUS_SATISFIED
    assert gates["TRAVELLING-UNIT-TESTS-C27R5-WAVES"]["status"] == auditor.STATUS_SATISFIED
    assert gates["ROLLBACK-ANCHOR-V9-V10-INTEGRITY"]["status"] == auditor.STATUS_SATISFIED
    assert gates["OPERATOR-RATIFICATION-V11-HOLD"]["status"] == auditor.STATUS_PENDING_HOLD

    # --strict must fail closed while operator hold is active
    rc_strict = auditor.main(["--audit-disk", "--strict", "--output", str(tmp_path / "strict.json")])
    assert rc_strict == 1
