#!/usr/bin/env python3
"""Unit tests for AKPL-P2: row_chain_scaffolder.py (offline, zero inference, D9-safe)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from . import row_chain_scaffolder as rcs
from .history_replay import akpl_p0_estimate_from_history as akpl_p0


def _sample_candidate_dict(**overrides) -> dict:
    base = rcs.build_c27_r3_candidate_record().to_dict()
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Full 4-Stage Chain Scaffolding & Estimate Table Consumption
# ---------------------------------------------------------------------------


def test_full_4_stage_chain_scaffolding_and_p0_estimate_table(tmp_path: Path) -> None:
    cand = rcs.build_c27_r3_candidate_record(target_surface="mi210_gpu", date="20261201")
    out_dir = tmp_path / "c27-chain-gpu"
    res = rcs.scaffold_candidate_chain(
        cand,
        estimate_table=rcs.DEFAULT_ESTIMATE_TABLE_PATH,
        out_dir=out_dir,
    )

    manifest = res["manifest"]
    manifest_path = Path(res["manifest_path"])
    assert manifest_path == out_dir / "owner_publish_manifest.json"
    assert manifest_path.is_file()
    assert manifest["schema"] == rcs.OWNER_PUBLISH_MANIFEST_SCHEMA
    assert manifest["publish_approved"] is False
    assert manifest["auto_published"] is False
    assert manifest["estimate_table_schema"] == akpl_p0.ESTIMATE_TABLE_SCHEMA

    rows = manifest["rows"]
    assert [r["stage"] for r in rows] == ["build", "oracle", "timing", "fold_check"]

    # Verify shared lineage_id and strict sequential gate: dependency edges
    lineages = {r["lineage_id"] for r in rows}
    assert lineages == {cand.lineage_id}

    assert rows[0]["gate"] == []
    assert rows[0]["depends_on"] == []
    assert rows[0]["lane"] == "cpu"
    assert rows[0]["regions"] == rcs.BUILD_REGIONS

    for idx in range(1, 4):
        assert rows[idx]["gate"] == [f"gate:{rows[idx - 1]['box_id']}"]
        assert rows[idx]["depends_on"] == [rows[idx - 1]["row_id"]]

    # Verify DAG acyclicity and zero dangling deps
    dag = manifest["dag"]
    assert dag["is_acyclic"] is True
    assert dag["dangling_deps"] == []
    assert dag["node_count"] == 4
    assert dag["topological_order"] == [r["row_id"] for r in rows]

    # Verify all 4 stages consumed real AKPL-P0 estimate table entries
    for r in rows:
        assert r["estimate_source"].startswith("estimate_table:")
        assert r["estimate_s"] >= rcs.MIN_ESTIMATE_S
        assert r["overrun_threshold_s"] == math.ceil(r["estimate_s"] * akpl_p0.OVERRUN_FACTOR)
        spec_path = Path(r["spec_path"])
        assert spec_path.is_file()
        assert Path(r["seal_path"]).is_file()
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert spec["schema"] == rcs.ROW_SPEC_SCHEMA
        assert spec["lineage_id"] == cand.lineage_id
        assert spec["estimate_s"] == r["estimate_s"]
        assert spec["overrun_threshold_s"] == r["overrun_threshold_s"]
        assert spec["published"] is False

    # Verify manifest integrity check passes
    ver = rcs.verify_publish_manifest(manifest_path)
    assert ver["ok"] is True
    assert ver["digest_mismatches"] == []


def test_cpu_48t_surface_and_supersedes_regeneration(tmp_path: Path) -> None:
    prior_timing_same_date = "akc-c27-r3-ink2-300tps-timing-20261201"
    prior_fold_prev_date = "akc-c27-r3-ink2-300tps-fold-check-20261130"
    cand_dict = _sample_candidate_dict(
        target_surface="cpu_48t",
        kernel_store="/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3",
        prior_row_ids={
            "timing": prior_timing_same_date,
            "fold_check": prior_fold_prev_date,
        },
    )
    res = rcs.scaffold_candidate_chain(
        cand_dict,
        estimate_table=rcs.DEFAULT_ESTIMATE_TABLE_PATH,
        out_dir=tmp_path / "c27-cpu48t",
    )
    specs = {s["stage"]: s for s in res["specs"]}

    # CPU-48T surface uses half-cpu q2,q3 and empirical CPU reference families
    assert specs["oracle"]["lane"] == "cpu"
    assert specs["timing"]["regions"] == "q2,q3"
    assert specs["timing"]["declared_threads"] == 48
    assert specs["fold_check"]["estimate_source"] == "estimate_table:family:c15-fold-cpu"
    assert specs["fold_check"]["estimate_s"] == 15063
    assert specs["fold_check"]["overrun_threshold_s"] == 22595

    # Same-date regeneration auto-bumps to -r2 so a row never self-supersedes
    assert specs["timing"]["id"] == f"{prior_timing_same_date}-r2"
    assert specs["timing"]["revision"] == 2
    assert specs["timing"]["supersedes"] == prior_timing_same_date
    assert specs["timing"]["supersedes_chain"] == [prior_timing_same_date]

    # Different-date regeneration keeps r1 and binds supersedes pointer
    assert specs["fold_check"]["id"] == "akc-c27-r3-ink2-300tps-fold-check-20261201"
    assert specs["fold_check"]["supersedes"] == prior_fold_prev_date
    assert specs["fold_check"]["depends_on"] == [specs["timing"]["id"]]


def test_deterministic_scaffolding_and_publish_approval_gate(tmp_path: Path) -> None:
    cand = rcs.build_c27_r3_candidate_record()
    # Refuses auto-publish fail-closed
    with pytest.raises(rcs.PublishApprovalRequiredError):
        rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "bad", publish_approved=True)

    r1 = rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "run1")
    r2 = rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "run2")
    assert [x["row_id"] for x in r1["manifest"]["rows"]] == [x["row_id"] for x in r2["manifest"]["rows"]]
    assert [x["estimate_s"] for x in r1["manifest"]["rows"]] == [x["estimate_s"] for x in r2["manifest"]["rows"]]

    mpath = Path(r1["manifest_path"])
    # Refuses execution before explicit owner approval
    with pytest.raises(rcs.PublishApprovalRequiredError):
        rcs.execute_publish_manifest(mpath, publish_approved=False, owner_id="autokernel")
    with pytest.raises(rcs.PublishApprovalRequiredError):
        rcs.execute_publish_manifest(mpath, publish_approved=True, owner_id="autokernel")

    # Owner approves explicitly
    approved = rcs.record_owner_approval(mpath, owner_id="autokernel", approval_note="checked digests")
    assert approved["publish_approved"] is True
    assert approved["approval"]["owner_id"] == "autokernel"

    # Wrong owner ID still refused
    with pytest.raises(rcs.PublishApprovalRequiredError):
        rcs.execute_publish_manifest(mpath, publish_approved=True, owner_id="other-session")

    # Tampering with any spec file after manifest creation fails digest verification before publish
    tampered_spec = Path(r1["manifest"]["rows"][0]["spec_path"])
    tampered_spec.write_text(tampered_spec.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ver = rcs.verify_publish_manifest(mpath)
    assert ver["ok"] is False
    assert ver["digest_mismatches"] == [f"sha_mismatch:{r1['manifest']['rows'][0]['row_id']}"]
    with pytest.raises(rcs.DagValidationError):
        rcs.execute_publish_manifest(mpath, publish_approved=True, owner_id="autokernel")


# ---------------------------------------------------------------------------
# 2. Fail-Closed Refusals: Feature Tests & Frozen Production Targets
# ---------------------------------------------------------------------------


def test_refuses_missing_feature_test_and_bundled_commits() -> None:
    # Empty features list refused
    with pytest.raises(rcs.FeatureGateError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(features=[]))

    # Feature missing test target refused
    no_test = [
        {
            "feature_id": "FEAT-NO-TEST",
            "commit_sha": "124c3db2ace9d9e8c9a45b8f843ded07059ccd08",
            "test_targets": [],
        }
    ]
    with pytest.raises(rcs.FeatureGateError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(features=no_test))

    # Placeholder test target refused
    placeholder_test = [
        {
            "feature_id": "FEAT-PLACEHOLDER",
            "commit_sha": "124c3db2ace9d9e8c9a45b8f843ded07059ccd08",
            "test_targets": ["TBD"],
        }
    ]
    with pytest.raises(rcs.FeatureGateError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(features=placeholder_test))

    # Two features sharing one commit_sha refused (V6R-4b one-feature-per-commit)
    bundled = [
        {
            "feature_id": "FEAT-A",
            "commit_sha": "124c3db2ace9d9e8c9a45b8f843ded07059ccd08",
            "test_targets": ["test-a"],
        },
        {
            "feature_id": "FEAT-B",
            "commit_sha": "124c3db2ace9d9e8c9a45b8f843ded07059ccd08",
            "test_targets": ["test-b"],
        },
    ]
    with pytest.raises(rcs.FeatureGateError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(features=bundled))


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("target_tree", "/mnt/raid0/llm/llama.cpp"),
        ("target_tree", "/mnt/raid0/llm/llama.cpp/build-hip"),
        ("target_tree", "/workspace/repos/epyc-llama"),
        ("target_tree", "/mnt/raid0/llm/whisper.cpp"),
        ("target_tree", "/mnt/raid0/llm/qwentts.cpp"),
        ("kernel_store", "/mnt/raid0/llm/kernels/production/gpu"),
        ("kernel_store", "/mnt/raid0/llm/kernels/production/cpu"),
        ("target_branch", "production-consolidated-v10"),
        ("target_branch", "production-consolidated-v9"),
        ("target_branch", "production-consolidated-v11"),
        ("target_branch", "production-speech-v1"),
    ],
)
def test_refuses_frozen_production_targets(field_name: str, bad_value: str) -> None:
    with pytest.raises(rcs.FrozenProductionTargetError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(**{field_name: bad_value}))


def test_allows_experimental_llama_tree_prefix() -> None:
    assert rcs.is_frozen_production_path("/mnt/raid0/llm/llama.cpp") is True
    assert rcs.is_frozen_production_path("/mnt/raid0/llm/llama.cpp/build") is True
    assert rcs.is_frozen_production_path("/mnt/raid0/llm/llama.cpp-experimental") is False
    cand = rcs.CandidateRecord.from_dict(
        _sample_candidate_dict(
            target_tree="/mnt/raid0/llm/llama.cpp-experimental",
            target_branch="c27-r3-ink2-300tps",
        )
    )
    assert cand.target_tree == "/mnt/raid0/llm/llama.cpp-experimental"


def test_dag_rejects_cycles_and_dangling_deps() -> None:
    cyclic_specs = [
        {"id": "row-a", "box_id": "BOX-A", "gate": ["gate:BOX-B"], "depends_on": ["row-b"]},
        {"id": "row-b", "box_id": "BOX-B", "gate": ["gate:BOX-A"], "depends_on": ["row-a"]},
    ]
    with pytest.raises(rcs.DagValidationError):
        rcs.verify_chain_dag(cyclic_specs, strict=True)

    dangling_specs = [
        {"id": "row-a", "box_id": "BOX-A", "gate": ["gate:BOX-MISSING"], "depends_on": ["row-missing"]},
    ]
    with pytest.raises(rcs.DanglingDependencyError):
        rcs.verify_chain_dag(dangling_specs, strict=True)


# ---------------------------------------------------------------------------
# 3. Successor Emitter: cap_change & rule_change
# ---------------------------------------------------------------------------


def test_successor_emitter_cap_change_and_monotonic_revisions(tmp_path: Path) -> None:
    cand = rcs.build_c27_r3_candidate_record()
    sc = rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "chain")
    manifest = sc["manifest"]
    timing_spec = next(s for s in sc["specs"] if s["stage"] == "timing")
    orig_id = timing_spec["id"]

    # First cap bump: r1 -> r2
    r2 = rcs.emit_successor_row(
        timing_spec,
        "expanded quiet A/B pair count from 5 to 10",
        new_cap_s=3600,
        chain_manifest=manifest,
        out_dir=tmp_path / "chain",
    )
    assert r2["successor_row_id"] == f"{orig_id}-r2"
    assert r2["revision"] == 2
    assert r2["supersedes"] == orig_id
    assert r2["supersedes_chain"] == [orig_id]
    assert r2["lineage_id"] == cand.lineage_id
    assert r2["gate"] == timing_spec["gate"]
    assert r2["depends_on"] == timing_spec["depends_on"]
    assert r2["change_kind"] == "cap_change"
    assert r2["supersede_reason"] == "expanded quiet A/B pair count from 5 to 10"
    assert r2["estimate_s"] == 3600
    assert r2["overrun_threshold_s"] == 5400
    assert r2["rule_diff"]["estimate_s"] == {"from": timing_spec["estimate_s"], "to": 3600}
    assert r2["rule_diff"]["overrun_threshold_s"] == {
        "from": timing_spec["overrun_threshold_s"],
        "to": 5400,
    }
    assert r2["dangling_deps"] == []
    assert r2["dag_verified"] is True
    assert r2["published"] is False
    assert Path(r2["spec_path"]).is_file()
    assert Path(r2["seal_path"]).is_file()

    # Second cap bump: r2 -> r3 preserves full transitive supersedes_chain
    r3 = rcs.emit_successor_row(
        Path(r2["spec_path"]),
        "further cap bump after thermal headroom guard",
        new_cap_s=4800,
        chain_manifest=manifest,
    )
    assert r3["successor_row_id"] == f"{orig_id}-r3"
    assert r3["revision"] == 3
    assert r3["supersedes"] == f"{orig_id}-r2"
    assert r3["supersedes_chain"] == [orig_id, f"{orig_id}-r2"]
    assert r3["lineage_id"] == cand.lineage_id
    assert r3["overrun_threshold_s"] == 7200
    assert r3["dag_verified"] is True


def test_successor_emitter_rule_change_and_fail_closed_guards(tmp_path: Path) -> None:
    cand = rcs.build_c27_r3_candidate_record()
    sc = rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "chain")
    manifest = sc["manifest"]
    fold_spec = next(s for s in sc["specs"] if s["stage"] == "fold_check")

    r2 = rcs.emit_successor_row(
        fold_spec,
        "tightened composite fold geomean floor to 0.998",
        rule_change={
            "policy_thresholds": {"geomean_min": 0.998, "cell_min": 0.985},
            "keep_rule": "geomean>=0.998,cell_min>=0.985",
        },
        prior_evidence=["data/c26-campaign-20261130/C27-R3-UNIFIED-BUILD.json"],
        chain_manifest=manifest,
    )
    assert r2["change_kind"] == "rule_change"
    assert r2["supersedes"] == fold_spec["id"]
    assert r2["lineage_id"] == cand.lineage_id
    assert r2["gate"] == fold_spec["gate"]
    assert r2["depends_on"] == fold_spec["depends_on"]
    assert r2["estimate_s"] == fold_spec["estimate_s"]
    assert r2["overrun_threshold_s"] == fold_spec["overrun_threshold_s"]
    assert r2["rule_diff"]["policy_thresholds"]["geomean_min"] == {"from": 0.995, "to": 0.998}
    assert r2["rule_diff"]["policy_thresholds"]["cell_min"] == {"from": 0.98, "to": 0.985}
    assert r2["rule_diff"]["keep_rule"] == {
        "from": "geomean>=0.995,cell_min>=0.98",
        "to": "geomean>=0.998,cell_min>=0.985",
    }
    assert "data/c26-campaign-20261130/C27-R3-UNIFIED-BUILD.json" in r2["spec"]["prior_evidence"]
    assert r2["dangling_deps"] == []

    # Disallowed key mutation (lineage_id / gate) refused fail-closed
    with pytest.raises(ValueError, match="disallowed keys"):
        rcs.emit_successor_row(fold_spec, "bad mutate", rule_change={"lineage_id": "hijacked"})

    # No-op change refused fail-closed
    with pytest.raises(ValueError, match="empty rule_diff"):
        rcs.emit_successor_row(fold_spec, "noop", new_cap_s=fold_spec["estimate_s"])

    # Below publish_row minimum cap refused
    with pytest.raises(ValueError, match=">="):
        rcs.emit_successor_row(fold_spec, "too short", new_cap_s=60)

    # Dangling dependency caught when verifying against incomplete known_row_ids
    with pytest.raises(rcs.DanglingDependencyError):
        rcs.emit_successor_row(
            fold_spec,
            "cap bump with missing upstream",
            new_cap_s=6000,
            known_row_ids=["unrelated-row-id"],
            known_box_ids=["UNRELATED-BOX"],
        )


# ---------------------------------------------------------------------------
# 4. End-to-End Management-Session C27 Fold-Check Dry-Run & CLI
# ---------------------------------------------------------------------------


def test_c27_end_to_end_dry_run_and_akpl_p1_compatibility(tmp_path: Path) -> None:
    out_dir = tmp_path / "c27-dry-run"
    before_parent_entries = set(tmp_path.iterdir())

    summary = rcs.run_dry_run_chain_demo(
        estimate_table=rcs.DEFAULT_ESTIMATE_TABLE_PATH,
        out_dir=out_dir,
    )

    # Zero side-effect writes outside out_dir
    after_parent_entries = set(tmp_path.iterdir())
    assert after_parent_entries - before_parent_entries == {out_dir}
    assert (out_dir / "owner_publish_manifest.json").is_file()
    assert (out_dir / "candidate_record.json").is_file()

    assert summary["schema"] == rcs.DRY_RUN_SUMMARY_SCHEMA
    assert summary["candidate_id"] == "c27-r3-ink2-300tps"
    assert summary["feature_count"] == 5
    assert summary["initial_publish_approved"] is False
    assert summary["auto_published"] is False
    assert summary["unapproved_publish_refused"] is True
    assert summary["owner_approval_recorded"] is True
    assert summary["dag"]["is_acyclic"] is True
    assert summary["dag"]["dangling_deps"] == []
    assert len(summary["dry_run_published_order"]) == 4

    # AKPL-P1 compatibility verified across all 4 stages + negative KLD breach control
    p1 = summary["akpl_p1_compatibility"]
    assert p1["compatible"] is True
    assert set(p1["stage_verdicts"].keys()) == {"build", "oracle", "timing", "fold_check"}
    for st, v in p1["stage_verdicts"].items():
        assert v["verdict"] == "PASS", st
        assert v["llm_turns"] == 0, st
        assert v["schema_valid"] is True, st
    assert p1["stage_verdicts"]["oracle"]["gate_id"] == "all_gates_pass"
    assert p1["stage_verdicts"]["timing"]["gate_id"] == "all_gates_pass"
    assert p1["stage_verdicts"]["fold_check"]["gate_id"] == "all_gates_pass"
    assert p1["negative_kld_breach_control"]["passed_control"] is True
    assert p1["negative_kld_breach_control"]["verdict"] == "FAIL"
    assert p1["negative_kld_breach_control"]["gate_id"] == "kld.27b.max"

    # Both successor paths verified cleanly
    assert summary["successor_cap_change"]["dag_verified"] is True
    assert summary["successor_cap_change"]["revision"] == 2
    assert summary["successor_rule_change"]["dag_verified"] is True
    assert summary["successor_rule_change"]["revision"] == 2

    # AKPL-P0 overrun classifier agrees at exact boundary
    for st, ov in summary["akpl_p0_overrun_checks"].items():
        assert ov["at_exact_threshold_flag"] is False, st
        assert ov["above_threshold_flag"] is True, st


def test_cap_and_rule_change_combined_and_validation_edges(tmp_path: Path) -> None:
    cand = rcs.build_c27_r3_candidate_record()
    sc = rcs.scaffold_candidate_chain(cand, out_dir=tmp_path / "chain")
    oracle_spec = next(s for s in sc["specs"] if s["stage"] == "oracle")

    succ = rcs.emit_successor_row(
        oracle_spec,
        "raised oracle cap and tightened 27B KLD bar to 0.002",
        new_cap_s=2400,
        rule_change={"policy_thresholds": {"max_mean_kld": 0.002}},
        chain_manifest=sc["manifest"],
    )
    assert succ["change_kind"] == "cap_and_rule_change"
    assert succ["estimate_s"] == 2400
    assert succ["overrun_threshold_s"] == 3600
    assert succ["rule_diff"]["policy_thresholds"]["max_mean_kld"] == {"from": 0.003, "to": 0.002}
    assert succ["dag_verified"] is True

    # Invalid patch_sha256, NaN cap override, and unknown surface refused fail-closed
    with pytest.raises(rcs.CandidateValidationError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(patch_sha256="not-a-sha256"))
    with pytest.raises(rcs.CandidateValidationError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(target_surface="unknown_gpu"))
    with pytest.raises(rcs.CandidateValidationError):
        rcs.CandidateRecord.from_dict(_sample_candidate_dict(cap_overrides={"timing": {"estimate_s": float("nan")}}))


def test_cli_demo_and_verify_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "cli-demo"
    rc = rcs.main(["demo-c27", "--out-dir", str(out_dir)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dag"]["is_acyclic"] is True
    assert payload["akpl_p1_compatibility"]["compatible"] is True

    rc2 = rcs.main(["verify-manifest", "--manifest", str(out_dir / "owner_publish_manifest.json")])
    assert rc2 == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["ok"] is True
