"""Unit tests for EV-SKILL-NULL-REPLAY offline skill-gating replay & null control."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_RESEARCH_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARK_DIR = _RESEARCH_ROOT / "scripts" / "benchmark"
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

import ev_skill_null_replay as R  # noqa: E402

_REQUIRED_TOP_KEYS = {
    "paired_cells",
    "effective_manifest_by_arm",
    "scorer_requirements",
    "heldout_delta",
    "shuffled_delta",
    "missing_arm_count",
}


def _make_resolved_cell(
    cell_id: str,
    task: str,
    wo_rewards: list[float],
    w_rewards: list[float],
    *,
    without_skills: list[str] | None = None,
    with_skills: list[str] | None = None,
    policy_load: dict[str, bool] | None = None,
) -> dict:
    return {
        "cell_id": cell_id,
        "version": "epyc-synthetic-v1",
        "harness": "synthetic-harness",
        "model": "qwen3.8-27b-q8",
        "task": task,
        "without_trials": [
            {"trial_id": f"{cell_id}:wo:{i}", "reward": r, "timeout": False}
            for i, r in enumerate(wo_rewards)
        ],
        "with_trials": [
            {"trial_id": f"{cell_id}:w:{i}", "reward": r, "timeout": False}
            for i, r in enumerate(w_rewards)
        ],
        "effective_manifest_without": [] if without_skills is None else without_skills,
        "effective_manifest_with": ["skill_a", "skill_b"] if with_skills is None else with_skills,
        "policy_load": policy_load,
        "scorer_requirements": {
            "status": "resolved",
            "scoring_method": "f1",
            "threshold": 0.5,
            "verifier_sha256": R.canonical_sha256({"task": task, "method": "f1"}),
            "has_oracle_conflict_flag": False,
            "has_undisclosed_verifier_flag": False,
        },
    }


def test_synthetic_positive_lift_with_resolved_manifests_and_zero_overlap():
    cells = [
        _make_resolved_cell(
            f"c{i}",
            f"task_{i}",
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            without_skills=[],
            with_skills=["structured_extraction", "error_diagnosis"],
        )
        for i in range(10)
    ]
    unpaired = [
        {
            "cell_id": "u1",
            "missing_arm": "with",
            "present_trial_ids": ["u1:wo:0"],
            "exclusion": "missing with arm",
        },
        {
            "cell_id": "u2",
            "missing_arm": "without",
            "present_trial_ids": ["u2:w:0", "u2:w:1"],
            "exclusion": "missing without arm",
        },
    ]

    report = R.build_generic_replay_report(
        cells,
        unpaired_cells=unpaired,
        n_permutations=199,
        seed=42,
        n_bootstrap=200,
        unseen_task_families={
            "train_tasks": [f"task_{i}" for i in range(10)],
            "heldout_tasks": ["unseen_task_a", "unseen_task_b"],
        },
    )

    assert _REQUIRED_TOP_KEYS.issubset(report.keys())
    assert report["gpu_or_cpu_inference_executed"] is False
    assert report["paired_cells"]["count"] == 10
    assert report["paired_cells"]["split_0_eligible"] == 10
    assert report["paired_cells"]["traceable_effective_manifest_count"] == 10
    assert report["paired_cells"]["excluded_from_promotion_count"] == 0
    assert report["paired_cells"]["zero_overlap_verified"] is True

    # Effective manifests & SHA-256 digests
    em = report["effective_manifest_by_arm"]
    assert em["without"]["status"] == "resolved"
    assert em["without"]["skills"] == []
    assert em["without"]["sha256"] == R.canonical_sha256([])
    assert em["with"]["status"] == "resolved"
    assert em["with"]["skills"] == ["error_diagnosis", "structured_extraction"]
    assert em["with"]["sha256"] == R.canonical_sha256(
        ["error_diagnosis", "structured_extraction"]
    )

    # Scorer requirements resolved
    assert report["scorer_requirements"]["status"] == "resolved"
    assert report["scorer_requirements"]["resolved_cells"] == 10

    # Held-out delta: +100 pp with - without, and level_cutoff_080 matches always_with (0.0 pp)
    hd = report["heldout_delta"]
    assert hd["overlap_check"]["zero_overlap_verified"] is True
    assert hd["overlap_check"]["unseen_task_family_check"]["zero_task_overlap_verified"] is True
    assert hd["raw_paired_arm_delta_pp"]["mean_pp"] == pytest.approx(100.0)
    assert hd["raw_paired_arm_delta_pp"]["mcnemar_exact_p"] < 0.01
    assert hd["policies_vs_always_with_pp"]["level_cutoff_080"]["mean_pp"] == pytest.approx(0.0)
    assert hd["policies_vs_always_with_pp"]["always_without"]["mean_pp"] == pytest.approx(-100.0)

    # Shuffled null control rejects null on real 100pp signal
    sd = report["shuffled_delta"]["raw_paired_delta_pp"]
    assert sd["observed_mean_pp"] == pytest.approx(100.0)
    assert sd["two_sided_p_value"] < 0.01

    # Missing arms counted explicitly
    ma = report["missing_arm_count"]
    assert ma["cells"] == 2
    assert ma["with"] == 1
    assert ma["without"] == 1


def test_null_fixture_exposes_insample_cutoff_gating_illusion():
    # Exchangeable i.i.d. Bernoulli(0.75) draws in both arms -> zero true skill effect.
    # In-sample threshold gating (wo_mean >= 0.80 -> pick wo) shows positive apparent
    # gain purely from conditioning on noisy baseline, which the within-cell permutation
    # null reproduces (p > 0.05, heldout CI straddles 0).
    import numpy as np

    rng = np.random.default_rng(20261130)
    cells = [
        _make_resolved_cell(
            f"null_{i}",
            f"null_task_{i}",
            [float(x) for x in rng.binomial(1, 0.75, size=5)],
            [float(x) for x in rng.binomial(1, 0.75, size=5)],
        )
        for i in range(40)
    ]

    report = R.build_generic_replay_report(
        cells, n_permutations=200, seed=123, n_bootstrap=200
    )
    gate_null = report["shuffled_delta"]["insample_cutoff_gate_vs_always_with_pp"]
    assert gate_null["observed_apparent_gain_pp"] > 0.0
    assert gate_null["null_distribution"]["mean"] > 0.0
    assert gate_null["one_sided_ge_p_value"] > 0.05
    raw_ci = report["heldout_delta"]["raw_paired_arm_delta_pp"]["ci95_task_bootstrap"]
    assert raw_ci[0] <= 0.0 <= raw_ci[1]


def test_overlap_checks_fail_closed():
    bad_cell = _make_resolved_cell("dup", "t1", [0.0, 1.0], [1.0, 1.0])
    bad_cell["decision_without_ids"] = ["dup:wo:0"]
    bad_cell["heldout_without_ids"] = ["dup:wo:0"]
    bad_cell["decision_with_ids"] = ["dup:w:0"]
    bad_cell["heldout_with_ids"] = ["dup:w:1"]

    with pytest.raises(R.OverlapError, match="overlap"):
        R.build_generic_replay_report([bad_cell], n_permutations=10, n_bootstrap=20)

    # Unexhausted arm trials must also fail closed
    unexhausted = _make_resolved_cell("unex", "t2", [0.0, 1.0, 1.0], [1.0, 1.0])
    unexhausted["decision_without_ids"] = ["unex:wo:0"]
    unexhausted["heldout_without_ids"] = ["unex:wo:1"]  # missing unex:wo:2
    unexhausted["decision_with_ids"] = ["unex:w:0"]
    unexhausted["heldout_with_ids"] = ["unex:w:1"]

    with pytest.raises(R.OverlapError, match="exhaust"):
        R.build_generic_replay_report([unexhausted], n_permutations=10, n_bootstrap=20)

    # Task-family overlap must fail closed
    with pytest.raises(R.OverlapError, match="task families overlap"):
        R.verify_task_family_disjointness(["t1", "t2"], ["t2", "t3"], strict=True)


def test_unresolved_manifests_and_missing_arms_force_exclusion():
    cell = {
        "cell_id": "unres_1",
        "task": "t_unres",
        "without_trials": [{"trial_id": "a0", "reward": 0.0}],
        "with_trials": [{"trial_id": "b0", "reward": 1.0}],
        "effective_manifest_without": None,
        "effective_manifest_with": None,
        "scorer_requirements": {
            "status": "unresolved",
            "has_oracle_conflict_flag": True,
            "has_undisclosed_verifier_flag": True,
        },
    }
    report = R.build_generic_replay_report(
        [cell],
        unpaired_cells=[{"cell_id": "miss_1", "missing_arm": "with"}],
        n_permutations=20,
        n_bootstrap=20,
    )
    assert report["paired_cells"]["excluded_from_promotion_count"] == 1
    assert report["paired_cells"]["split_0_ineligible"] == 1
    assert report["effective_manifest_by_arm"]["with"]["status"] == "unresolved"
    assert report["effective_manifest_by_arm"]["without"]["status"] == "unresolved"
    assert report["scorer_requirements"]["status"] == "unresolved"
    assert report["scorer_requirements"]["audit_flag_counts"]["has_oracle_conflict_flag"] == 1
    assert report["missing_arm_count"]["cells"] == 1
    assert report["missing_arm_count"]["with"] == 1


def test_deterministic_replay_output():
    cells = [
        _make_resolved_cell(f"d{i}", f"dt_{i}", [0.0, 1.0], [1.0, 1.0])
        for i in range(6)
    ]
    r1 = R.build_generic_replay_report(cells, n_permutations=50, seed=999, n_bootstrap=100)
    r2 = R.build_generic_replay_report(cells, n_permutations=50, seed=999, n_bootstrap=100)
    assert r1 == r2


def test_campaign_artifact_and_audit_replay():
    artifact_path = _RESEARCH_ROOT / "data/c26-campaign-20261130/EV-SKILL-NULL-REPLAY.json"
    if not R.DEFAULT_AUDIT_ROOT.is_dir():
        pytest.skip(f"audit snapshot not present at {R.DEFAULT_AUDIT_ROOT}")

    report = R.replay_audit_tree(
        R.DEFAULT_AUDIT_ROOT,
        orch_root=R.DEFAULT_ORCH_ROOT,
        research_root=_RESEARCH_ROOT,
        n_permutations=50,
        seed=R.DEFAULT_SEED,
        n_bootstrap=100,
    )
    assert _REQUIRED_TOP_KEYS.issubset(report.keys())
    assert report["gpu_or_cpu_inference_executed"] is False
    assert report["paired_cells"]["count"] == 1421
    assert report["paired_cells"]["split_0_eligible"] == 1202
    assert report["paired_cells"]["split_0_ineligible"] == 219
    assert report["paired_cells"]["zero_overlap_verified"] is True
    assert report["paired_cells"]["splits_verified"] == 60
    assert report["paired_cells"]["split_rows_verified"] == 72120
    assert report["missing_arm_count"]["cells"] == 474
    assert report["missing_arm_count"]["with"] == 58
    assert report["missing_arm_count"]["without"] == 416
    assert report["missing_arm_count"]["epyc_local_paired_arms_present"] == 0
    assert report["heldout_delta"]["overlap_check"]["overlapping_rows"] == 0
    assert report["heldout_delta"]["forest_60_splits"]["level_cutoff_080"]["mean_pp"] == pytest.approx(
        0.08926788685524126, abs=1e-9
    )
    assert report["shuffled_delta"]["refit_policy_within_cell_null_60_splits"]["policies"][
        "level_cutoff_080"
    ]["apparent_exceeds_null_mean"] is False

    if artifact_path.is_file():
        disk = json.loads(artifact_path.read_text(encoding="utf-8"))
        assert _REQUIRED_TOP_KEYS.issubset(disk.keys())
        assert disk["paired_cells"]["count"] == 1421
        assert disk["paired_cells"]["zero_overlap_verified"] is True
        assert disk["missing_arm_count"]["cells"] == 474
