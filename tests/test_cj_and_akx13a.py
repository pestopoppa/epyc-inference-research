#!/usr/bin/env python3
"""Tests for CJ-1e/2e/3e fleet discrimination audit and AKX-ALL-13a -tb runtime arm."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from scripts.analysis.cj_fleet_discrimination_audit import (  # noqa: E402
    DEFAULT_OUTPUT_JSON,
    RetainedArmRun,
    STATUS_DISCRIMINATED,
    STATUS_INSUFFICIENT,
    build_combined_receipt,
    cohens_kappa,
    compute_pairwise_metrics,
    exact_mcnemar_p_two_sided,
    mcnemar_chi2_cc,
    round_floats,
    run_cj_audit,
)
from scripts.benchmark.akx_all_13a_threads_batch_arm import (  # noqa: E402
    ArmInvariantError,
    ThreadsBatchRuntimeArm,
    build_q38fn_abba_manifest,
    cpu_spanned_numa_nodes,
    parse_cpu_list,
    parse_numa_policy,
    validate_cli_argv,
)


def _assert_clean_receipt_text(text: str) -> None:
    assert "/tmp/" not in text
    assert re.findall(r"\b\d{12,19}\b", text) == []


def _assert_floats_rounded_6(obj: object) -> None:
    if isinstance(obj, float):
        assert round(obj, 6) == obj
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_floats_rounded_6(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_floats_rounded_6(v)


# ---------------------------------------------------------------------------
# PART 1: CJ-1e / CJ-2e / CJ-3e discrimination audit tests
# ---------------------------------------------------------------------------


def test_pairwise_metrics_match_cj1e_known_contingency() -> None:
    # 198 items: both=137, only_a=15 (total_a=152), only_b=21 (total_b=158), neither=25
    items_a: dict[str, bool] = {}
    items_b: dict[str, bool] = {}
    idx = 0
    for ca, cb, count in ((True, True, 137), (True, False, 15), (False, True, 21), (False, False, 25)):
        for _ in range(count):
            qid = f"q_{idx:03d}"
            items_a[qid] = ca
            items_b[qid] = cb
            idx += 1

    arm_a = RetainedArmRun(
        arm_id="arm_a",
        model_name="ModelA",
        suite_key="gpqa_diamond_cot",
        instrument_key="gpqa_diamond_cot_n198",
        era="test",
        enable_thinking=False,
        artifact_label="a.json",
        n_reported=198,
        correct_reported=152,
        accuracy_reported=152 / 198.0,
        truncated=28,
        per_item_correct=items_a,
    )
    arm_b = RetainedArmRun(
        arm_id="arm_b",
        model_name="ModelB",
        suite_key="gpqa_diamond_cot",
        instrument_key="gpqa_diamond_cot_n198",
        era="test",
        enable_thinking=False,
        artifact_label="b.json",
        n_reported=198,
        correct_reported=158,
        accuracy_reported=158 / 198.0,
        truncated=8,
        per_item_correct=items_b,
    )

    m = compute_pairwise_metrics(arm_a, arm_b)
    assert m is not None
    assert m["n_paired"] == 198
    assert m["both_correct"] == 137
    assert m["only_a"] == 15
    assert m["only_b"] == 21
    assert m["neither_correct"] == 25
    assert m["mcnemar_exact_p_two_sided"] == pytest.approx(0.40503224614, rel=1e-6)
    assert m["paired_disagreement_rate"] == pytest.approx(36 / 198.0, rel=1e-6)
    assert m["ceiling_item_share"] == pytest.approx(137 / 198.0, rel=1e-6)
    assert m["floor_item_share"] == pytest.approx(25 / 198.0, rel=1e-6)
    assert m["statistically_discriminated_p05"] is False
    assert m["cohens_kappa"] is not None
    assert 0.4 < m["cohens_kappa"] < 0.6


def test_pairwise_edge_cases_and_kappa_zero_variance() -> None:
    assert exact_mcnemar_p_two_sided(0, 0) == 1.0
    assert mcnemar_chi2_cc(0, 0) == 0.0
    assert cohens_kappa(10, 0, 0, 0) is None

    arm_a = RetainedArmRun("a", "M1", "s", "k", "e", False, "a", 2, 2, 1.0, 0, {"q1": True, "q2": True})
    arm_b = RetainedArmRun("b", "M2", "s", "k", "e", False, "b", 2, 2, 1.0, 0, {"q3": True, "q4": True})
    assert compute_pairwise_metrics(arm_a, arm_b) is None


def test_synthetic_audit_insufficient_vs_discriminated(tmp_path: Path) -> None:
    orch_root = tmp_path / "orch"
    (orch_root / "orchestration").mkdir(parents=True)
    (orch_root / "orchestration" / "public_benchmarks.yaml").write_text(
        """
schema_version: 1
retrieved: 2026-08-02
axes:
  gpqa_diamond: science
  livecodebench_v6: coding
  bfcl_v3: tool_use
  bfcl_v4: tool_use
universal_keys: [gpqa_diamond, livecodebench_v6]
models:
  m1:
    benchmarks: {gpqa_diamond: 0.85, livecodebench_v6: 0.80, bfcl_v3: 0.70}
    local_benchmarks: {tool_compliance_local: 0.75}
    absent_from_card: [bfcl_v4]
  m2:
    benchmarks: {gpqa_diamond: 0.72, livecodebench_v6: 0.60, bfcl_v4: 0.72}
    local_benchmarks: {tool_compliance_local: 0.82}
    absent_from_card: [bfcl_v3]
""",
        encoding="utf-8",
    )
    research_root = tmp_path / "research"
    ws_root = tmp_path / "ws"
    scratch_root = tmp_path / "scratch"
    research_root.mkdir()
    ws_root.mkdir()
    scratch_root.mkdir()

    # No retained runs at all -> CJ-1e, CJ-2e, CJ-3e all insufficient
    report_empty = run_cj_audit(
        research_root=research_root,
        orch_root=orch_root,
        workspace_root=ws_root,
        scratch_cj_root=scratch_root,
    )
    assert report_empty["verdicts"] == {
        "CJ-1e": STATUS_INSUFFICIENT,
        "CJ-2e": STATUS_INSUFFICIENT,
        "CJ-3e": STATUS_INSUFFICIENT,
    }


def test_live_workspace_cj_audit_verdicts_and_receipt_hygiene() -> None:
    receipt = build_combined_receipt()
    _assert_floats_rounded_6(receipt)
    serialized = json.dumps(receipt, indent=2)
    _assert_clean_receipt_text(serialized)

    audit = receipt["cj_discrimination_audit"]
    assert audit["verdicts"]["CJ-1e"] == STATUS_DISCRIMINATED
    assert audit["verdicts"]["CJ-2e"] == STATUS_INSUFFICIENT
    assert audit["verdicts"]["CJ-3e"] == STATUS_INSUFFICIENT

    cj1 = audit["suites"]["CJ-1e"]
    assert cj1["corpus_item_counts"]["gpqa_diamond_cot_pinned"] == 198
    assert cj1["cj1e_champion_pair_statistically_resolved"] is False
    assert cj1["any_cot_n198_pair_statistically_resolved"] is True
    assert len(cj1["retained_fleet_models_cot_n198"]) >= 2

    cj2 = audit["suites"]["CJ-2e"]
    assert cj2["corpus_item_counts"]["livecodebench_v6_post_cutoff"] == 0
    assert cj2["corpus_item_counts"]["livecodebench_hard_cached_2023_05_2024_03"] == 53
    assert cj2["historical_window_status"] == STATUS_DISCRIMINATED
    assert len(cj2["retained_arms_livecodebench_hard_historical"]) == 7
    assert len(cj2["missing_model_launch_recipes"]) >= 2

    cj3 = audit["suites"]["CJ-3e"]
    assert cj3["complete_fleet_arms_count"] == 0
    assert cj3["corpus_item_counts"]["bfcl_v3_total_rows"] == 5251
    assert len(cj3["missing_model_launch_recipes"]) >= 2

    if DEFAULT_OUTPUT_JSON.is_file():
        disk_text = DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8")
        _assert_clean_receipt_text(disk_text)
        _assert_floats_rounded_6(json.loads(disk_text))
        assert round_floats(json.loads(disk_text)) == json.loads(disk_text)


# ---------------------------------------------------------------------------
# PART 2: AKX-ALL-13a decoupled -tb runtime arm & CLI validator tests
# ---------------------------------------------------------------------------


def test_parse_cpu_list_and_numa_nodes() -> None:
    assert len(parse_cpu_list("0-95")) == 96
    assert cpu_spanned_numa_nodes(parse_cpu_list("0-23")) == (0,)
    assert cpu_spanned_numa_nodes(parse_cpu_list("0-47")) == (0, 1)
    assert cpu_spanned_numa_nodes(parse_cpu_list("0-95")) == (0, 1, 2, 3)

    # Reject SMT siblings, duplicates, descending or malformed ranges
    for bad in ("96-143", "0-23,96-119", "0-23,20-30", "47-0", "0-200", "", "abc"):
        with pytest.raises(ArmInvariantError):
            parse_cpu_list(bad)

    assert parse_numa_policy("--interleave=all") == ("interleave", (0, 1, 2, 3))
    assert parse_numa_policy("--membind=0,1") == ("membind", (0, 1))
    for bad_numa in ("--membind=4", "--interleave=2-1", "--preferred=0", ""):
        with pytest.raises(ArmInvariantError):
            parse_numa_policy(bad_numa)


def test_threads_batch_arm_valid_and_invariant_rejections() -> None:
    arm_96 = ThreadsBatchRuntimeArm(
        t_decode=48,
        tb_prefill=96,
        ubatch=2048,
        ctk="f16",
        ctv="f16",
        iqk_fa=False,
        no_mmap=True,
        numa_policy="--interleave=all",
        cpu_list="0-95",
    )
    assert arm_96.is_decoupled_tb is True
    assert arm_96.allocated_cores == 96
    assert arm_96.spanned_numa_nodes == (0, 1, 2, 3)

    # Valid --membind + --no-mmap on half-node 48T
    arm_membind = ThreadsBatchRuntimeArm(
        t_decode=48,
        tb_prefill=48,
        ubatch=2048,
        ctk="q8_0",
        ctv="q8_0",
        iqk_fa="on",
        no_mmap=True,
        numa_policy="--membind=0,1",
        cpu_list="0-47",
    )
    assert arm_membind.is_decoupled_tb is False
    assert arm_membind.iqk_fa is True

    # Reject tb_prefill < t_decode
    with pytest.raises(ArmInvariantError, match="tb_prefill"):
        ThreadsBatchRuntimeArm(
            t_decode=64,
            tb_prefill=48,
            ubatch=2048,
            ctk="f16",
            ctv="f16",
            iqk_fa=False,
            no_mmap=True,
            numa_policy="--interleave=all",
            cpu_list="0-95",
        )

    # Reject tb_prefill > allocated_cores
    with pytest.raises(ArmInvariantError, match="allocated_cores"):
        ThreadsBatchRuntimeArm(
            t_decode=48,
            tb_prefill=96,
            ubatch=2048,
            ctk="f16",
            ctv="f16",
            iqk_fa=True,
            no_mmap=True,
            numa_policy="--membind=0,1",
            cpu_list="0-47",
        )

    # Reject multi-NUMA cpu_list without explicit numa_policy
    with pytest.raises(ArmInvariantError, match="explicit numa_policy"):
        ThreadsBatchRuntimeArm(
            t_decode=48,
            tb_prefill=48,
            ubatch=2048,
            ctk="f16",
            ctv="f16",
            iqk_fa=True,
            no_mmap=True,
            numa_policy=None,
            cpu_list="0-47",
        )

    # Reject NUMA boundary violation (--membind=0 on 0-47 spanning nodes 0,1)
    with pytest.raises(ArmInvariantError, match="NUMA boundary violation"):
        ThreadsBatchRuntimeArm(
            t_decode=24,
            tb_prefill=48,
            ubatch=2048,
            ctk="f16",
            ctv="f16",
            iqk_fa=True,
            no_mmap=True,
            numa_policy="--membind=0",
            cpu_list="0-47",
        )

    # Reject E22 mmap (no_mmap=False) + --interleave without explicit override
    with pytest.raises(ArmInvariantError, match="E22 --no-mmap"):
        ThreadsBatchRuntimeArm(
            t_decode=48,
            tb_prefill=96,
            ubatch=2048,
            ctk="f16",
            ctv="f16",
            iqk_fa=False,
            no_mmap=False,
            numa_policy="--interleave=all",
            cpu_list="0-95",
        )

    # Override permits explicit buffered-mmap + interleave after cache reclaim
    arm_override = ThreadsBatchRuntimeArm(
        t_decode=48,
        tb_prefill=96,
        ubatch=2048,
        ctk="f16",
        ctv="f16",
        iqk_fa=False,
        no_mmap=False,
        numa_policy="--interleave=all",
        cpu_list="0-95",
        allow_interleave_no_mmap_override=True,
    )
    assert "--no-mmap" not in arm_override.to_llama_server_argv()


def test_cli_emission_and_validator_roundtrip() -> None:
    arm = ThreadsBatchRuntimeArm(
        t_decode=48,
        tb_prefill=96,
        ubatch=2048,
        ctk="f16",
        ctv="f16",
        iqk_fa=False,
        no_mmap=True,
        numa_policy="--interleave=all",
        cpu_list="0-95",
    )
    server_argv = arm.to_llama_server_argv(port=18074)
    assert "-t" in server_argv and server_argv[server_argv.index("-t") + 1] == "48"
    assert "-tb" in server_argv and server_argv[server_argv.index("-tb") + 1] == "96"
    assert "--no-mmap" in server_argv
    assert "--cpu-iqk-fa" in server_argv

    parsed = validate_cli_argv(server_argv)
    assert parsed.t_decode == 48
    assert parsed.tb_prefill == 96
    assert parsed.numa_policy == "--interleave=all"
    assert parsed.no_mmap is True

    # llama-bench lacks -tb, so decoupled arm refuses single-invocation emission
    with pytest.raises(ArmInvariantError, match="llama-bench has no -tb"):
        arm.to_llama_bench_argv()

    split = arm.to_llama_bench_phase_split_argvs()
    assert split["mode"] == "phase_split_no_tb_flag"
    assert split["prefill_argv"][split["prefill_argv"].index("-t") + 1] == "96"
    assert split["decode_argv"][split["decode_argv"].index("-t") + 1] == "48"
    validate_cli_argv(split["prefill_argv"])
    validate_cli_argv(split["decode_argv"])

    # Raw invalid CLI argvs rejected (interleave without --no-mmap)
    with pytest.raises(ArmInvariantError):
        validate_cli_argv(["numactl", "--interleave=all", "--", "taskset", "-c", "0-95", "llama-server", "-t", "48", "-tb", "96"])
    with pytest.raises(ArmInvariantError):
        validate_cli_argv(["taskset", "-c", "0-47", "llama-bench", "-t", "48", "-tb", "96"])
    with pytest.raises(ArmInvariantError):
        validate_cli_argv(["llama-server", "-t", "48", "-tb", "48"])


def test_q38fn_abba_manifest_structure() -> None:
    manifest = build_q38fn_abba_manifest()
    assert manifest["task_id"] == "AKX-ALL-13a"
    assert manifest["arms"]["A"]["spec"]["t_decode"] == 48
    assert manifest["arms"]["A"]["spec"]["tb_prefill"] == 48
    assert manifest["arms"]["B"]["spec"]["t_decode"] == 48
    assert manifest["arms"]["B"]["spec"]["tb_prefill"] == 96
    assert manifest["abba_design"]["pattern"] == "ABBA"
    assert manifest["abba_design"]["total_cells"] == 36
    assert manifest["decision_rule"]["gate_class"] == "futility-only"
    validate_cli_argv(manifest["arms"]["A"]["llama_server_argv"])
    validate_cli_argv(manifest["arms"]["B"]["llama_server_argv"])
