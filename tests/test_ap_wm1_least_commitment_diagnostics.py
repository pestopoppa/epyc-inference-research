"""Tests for scripts/analysis/ap_wm1_least_commitment_diagnostics.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pytest

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
if str(RESEARCH_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT / "scripts" / "analysis"))

import ap_wm1_least_commitment_diagnostics as ap_wm1  # noqa: E402


def _trial(
    trial_id: int,
    *,
    parent_trial: int | None = None,
    species: str = "seeder",
    action_type: str = "seed_batch",
    surface: str | None = None,
    tier: int = 1,
    quality: float = 1.8,
    speed: float = 40.0,
    cost: float = 0.5,
    reliability: float = 0.9,
    decision: str = "keep",
    pareto_status: str = "frontier",
    bug_corrupted_by: str = "",
    per_suite_quality: dict[str, float] | None = None,
) -> dict[str, Any]:
    config_diff: dict[str, Any] = {}
    if surface is not None:
        config_diff["surface"] = {"old": None, "new": surface}
    return {
        "trial_id": trial_id,
        "parent_trial": parent_trial,
        "timestamp": f"2026-07-01T00:{trial_id // 60:02d}:{trial_id % 60:02d}+00:00",
        "species": species,
        "action_type": action_type,
        "tier": tier,
        "quality": quality,
        "speed": speed,
        "cost": cost,
        "reliability": reliability,
        "keep_revert_decision": decision,
        "pareto_status": pareto_status,
        "bug_corrupted_by": bug_corrupted_by,
        "config_diff": config_diff,
        "eval_details": {
            "per_suite_quality": per_suite_quality
            or {"general": quality, "math": quality},
        },
        "harness_metrics": {"summary": {"missingness": 0.2}},
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )


def _dir_digests(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_multi_shard_supersession_folding_and_numerical_order(tmp_path: Path) -> None:
    shard0 = [
        _trial(0, parent_trial=3, species="seeder", decision="keep"),
        _trial(1, parent_trial=0, species="numeric_swarm", action_type="numeric_trial", decision="keep"),
    ]
    shard1 = [
        _trial(2, parent_trial=1, species="structural_lab", action_type="structural_experiment", decision="revert"),
        {
            "type": "supersession",
            "target_trial_ids": [1],
            "fields": {
                "bug_corrupted_by": "test_corruption_fix",
                "keep_revert_decision": "excluded",
            },
        },
    ]
    shard10 = [
        _trial(3, parent_trial=2, species="seeder", decision="keep"),
        _trial(4, parent_trial=999, species="seeder", decision="keep"),
        {"type": "journal_snapshot", "trial_count": 5},
    ]

    _write_jsonl(tmp_path / "autopilot_journal.jsonl", shard0)
    _write_jsonl(tmp_path / "autopilot_journal_1.jsonl", shard1)
    with (tmp_path / "autopilot_journal_10.jsonl").open("w", encoding="utf-8") as handle:
        for row in shard10:
            handle.write(json.dumps(row) + "\n")
        handle.write("{broken-json-tail\n")

    shards = ap_wm1.discover_journal_shards(tmp_path)
    assert [p.name for p in shards] == [
        "autopilot_journal.jsonl",
        "autopilot_journal_1.jsonl",
        "autopilot_journal_10.jsonl",
    ]

    loaded = ap_wm1.load_journal_read_only(tmp_path)
    assert loaded["shard_count"] == 3
    assert loaded["raw_trial_count"] == 5
    assert loaded["supersession_event_count"] == 1
    assert loaded["superseded_unique_trial_count"] == 1
    assert loaded["shard_summaries"][2]["malformed_line_count"] == 1

    by_id = {r["trial_id"]: r for r in loaded["folded_trials"]}
    assert by_id[1]["bug_corrupted_by"] == "test_corruption_fix"
    assert by_id[1]["keep_revert_decision"] == "excluded"
    assert ap_wm1.is_clean_trial(by_id[1]) is False

    # Trial 0 -> 3 back-edge must be broken cleanly without cycles; 4 -> 999 is missing parent.
    graph = ap_wm1.build_lineage_graph(loaded["folded_trials"])
    assert graph["summary"]["back_edge_cycle_breaks"] == 1
    assert graph["summary"]["missing_parent_count"] == 1


def test_collapsing_vs_diverse_trees_entropy_and_regret(tmp_path: Path) -> None:
    collapsing_dir = tmp_path / "collapsing"
    diverse_dir = tmp_path / "diverse"
    collapsing_dir.mkdir()
    diverse_dir.mkdir()

    # Collapsing tree: root 0 branches to kept 1 (high quality, low speed) and
    # reverted non-dominated sibling 2 (lower quality, much higher speed).
    # Later, search collapses onto seeder::seed_batch while abandoned family
    # numeric_swarm::numeric_trial::think_harder later strictly dominates 1!
    collapsing_rows = [
        _trial(0, parent_trial=None, species="seeder", quality=1.5, speed=20.0, decision="keep"),
        _trial(
            1,
            parent_trial=0,
            species="seeder",
            action_type="seed_batch",
            quality=2.0,
            speed=25.0,
            reliability=0.85,
            decision="keep",
        ),
        _trial(
            2,
            parent_trial=0,
            species="numeric_swarm",
            action_type="numeric_trial",
            surface="think_harder",
            quality=1.8,
            speed=60.0,
            reliability=0.90,
            decision="revert",
        ),
        _trial(3, parent_trial=1, species="seeder", quality=1.9, speed=24.0, decision="keep"),
        _trial(4, parent_trial=3, species="seeder", quality=1.95, speed=24.5, decision="keep"),
        _trial(5, parent_trial=4, species="seeder", quality=1.96, speed=25.0, decision="keep"),
        _trial(6, parent_trial=5, species="seeder", quality=1.97, speed=25.5, decision="keep"),
        _trial(
            7,
            parent_trial=2,
            species="numeric_swarm",
            action_type="numeric_trial",
            surface="think_harder",
            quality=2.3,
            speed=75.0,
            reliability=0.95,
            decision="keep",
        ),
    ]
    _write_jsonl(collapsing_dir / "autopilot_journal.jsonl", collapsing_rows)

    # Diverse tree: preserves Pareto-nondominated siblings across 4 families
    # without reverting non-dominated options or collapsing species entropy.
    diverse_rows = [
        _trial(0, parent_trial=None, species="seeder", quality=1.5, speed=20.0, decision="keep"),
        _trial(
            1,
            parent_trial=0,
            species="seeder",
            action_type="seed_batch",
            quality=2.2,
            speed=25.0,
            reliability=0.90,
            decision="keep",
        ),
        _trial(
            2,
            parent_trial=0,
            species="numeric_swarm",
            action_type="numeric_trial",
            surface="think_harder",
            quality=1.9,
            speed=65.0,
            reliability=0.92,
            decision="keep",
        ),
        _trial(
            3,
            parent_trial=1,
            species="structural_lab",
            action_type="structural_experiment",
            surface="escalation",
            quality=2.0,
            speed=55.0,
            reliability=0.95,
            decision="keep",
        ),
        _trial(
            4,
            parent_trial=2,
            species="prompt_forge",
            action_type="prompt_mutation",
            surface="frontdoor.md",
            quality=2.4,
            speed=45.0,
            reliability=0.91,
            decision="keep",
        ),
        _trial(
            5,
            parent_trial=3,
            species="seeder",
            action_type="deep_eval",
            quality=2.1,
            speed=70.0,
            reliability=0.94,
            decision="keep",
        ),
        _trial(
            6,
            parent_trial=4,
            species="numeric_swarm",
            action_type="numeric_trial",
            surface="memrl_retrieval",
            quality=1.8,
            speed=85.0,
            reliability=0.90,
            decision="keep",
        ),
        _trial(
            7,
            parent_trial=5,
            species="structural_lab",
            action_type="structural_prune",
            surface="monitor",
            quality=2.5,
            speed=35.0,
            reliability=0.96,
            decision="keep",
        ),
    ]
    _write_jsonl(diverse_dir / "autopilot_journal.jsonl", diverse_rows)

    col_rep = ap_wm1.run_shadow_diagnostics(
        journal_dir=collapsing_dir, window_size=4, window_stride=2
    )
    div_rep = ap_wm1.run_shadow_diagnostics(
        journal_dir=diverse_dir, window_size=4, window_stride=2
    )

    # Diverse tree has strictly higher species & family Shannon entropy and effective counts.
    col_div = col_rep["lineage_entropy_and_operator_diversity"]["global_all_trials"]
    div_div = div_rep["lineage_entropy_and_operator_diversity"]["global_all_trials"]
    assert div_div["species"]["shannon_entropy"] > col_div["species"]["shannon_entropy"]
    assert div_div["family"]["effective_count"] > col_div["family"]["effective_count"]

    # Branch point 0 in collapsing tree collapsed; in diverse tree preserved >=2 nondom siblings.
    col_tree = col_rep["option_preservation_and_branching"]["parent_tree_branch_points"]
    div_tree = div_rep["option_preservation_and_branching"]["parent_tree_branch_points"]
    assert col_tree["branch_points_collapsed_to_single_kept_branch"] == 1
    assert col_tree["tree_sibling_preservation_rate"] == 0.0
    assert div_tree["branch_points_keeping_ge2_nondominated_siblings"] == 1
    assert div_tree["tree_sibling_preservation_rate"] == 1.0

    # Collapsing tree detects premature-commitment regret on both family and tree metrics.
    col_reg = col_rep["premature_commitment_regret"]
    div_reg = div_rep["premature_commitment_regret"]
    assert col_reg["family_lineage_regret"]["premature_commitment_regret_count"] == 1
    assert col_reg["family_lineage_regret"]["premature_commitment_regret_rate"] == 1.0
    assert col_reg["tree_branch_regret"]["tree_regret_count"] == 1
    assert col_reg["tree_branch_regret"]["tree_premature_commitment_regret_rate"] == 1.0
    assert div_reg["family_lineage_regret"]["premature_commitment_regret_count"] == 0


def test_read_only_immutability_and_non_authority_contract(tmp_path: Path) -> None:
    jdir = tmp_path / "journal"
    jdir.mkdir()
    rows = [
        _trial(0, parent_trial=None, species="seeder", quality=1.6, speed=30.0, decision="keep"),
        _trial(1, parent_trial=0, species="numeric_swarm", action_type="numeric_trial", quality=1.9, speed=45.0, decision="revert"),
        _trial(2, parent_trial=1, species="numeric_swarm", action_type="numeric_trial", quality=2.1, speed=50.0, decision="keep"),
    ]
    _write_jsonl(jdir / "autopilot_journal.jsonl", rows)
    archive_file = tmp_path / "ak_archive.jsonl"
    _write_jsonl(archive_file, [{"proposal_id": "p1", "family": "iqk"}])

    before_journal = _dir_digests(jdir)
    before_archive = hashlib.sha256(archive_file.read_bytes()).hexdigest()

    report = ap_wm1.run_shadow_diagnostics(journal_dir=jdir, archive_jsonl=archive_file)

    assert _dir_digests(jdir) == before_journal
    assert hashlib.sha256(archive_file.read_bytes()).hexdigest() == before_archive

    assert report["authority"] == "observe_only"
    assert report["live_selector_modified"] is False
    assert report["authority_granted"] is False
    assert report["live_authority"] is False
    assert report["read_only"] is True
    assert report["inference_executed"] is False
    assert report["gpu_touches"] == 0
    assert report["inputs"]["autokernel_archive"]["present"] is True
    assert report["inputs"]["autokernel_archive"]["row_count"] == 1


def test_cli_dry_run_outputs_and_hygiene_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jdir = tmp_path / "journal"
    jdir.mkdir()
    _write_jsonl(
        jdir / "autopilot_journal.jsonl",
        [
            _trial(0, parent_trial=None, species="seeder", quality=1.7, speed=30.0, decision="keep"),
            _trial(1, parent_trial=0, species="structural_lab", action_type="structural_experiment", quality=1.8, speed=35.0, decision="revert"),
        ],
    )
    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"

    rc_dry = ap_wm1.main(
        ["--journal-dir", str(jdir), "--out-json", str(out_json), "--out-md", str(out_md), "--dry-run"]
    )
    assert rc_dry == 0
    assert not out_json.exists()
    assert not out_md.exists()
    dry_stdout = json.loads(capsys.readouterr().out)
    assert dry_stdout["live_selector_modified"] is False
    assert dry_stdout["authority_granted"] is False

    rc_live = ap_wm1.main(
        ["--journal-dir", str(jdir), "--out-json", str(out_json), "--out-md", str(out_md)]
    )
    assert rc_live == 0
    assert out_json.is_file()
    assert out_md.is_file()

    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert ap_wm1.check_hygiene(written) == []
    assert "AP-WM-1 Loop-Native Least-Commitment Shadow Diagnostics" in out_md.read_text(
        encoding="utf-8"
    )

    # Hygiene detector catches /tmp/, 12-19 digit tokens, [belief:] tags, and >6 decimal floats.
    dirty = {
        "path": "/tmp/leak.json",
        "ts_ns": "1733000000123456",
        "tag": "[belief: clm_123]",
        "val": 0.123456789,
    }
    violations = ap_wm1.check_hygiene(dirty)
    assert "standalone_/tmp/_path_present" in violations
    assert "long_12_to_19_digit_token_present" in violations
    assert "belief_tag_present" in violations
    assert "float_exceeds_6_decimals" in violations
    with pytest.raises(ValueError, match="receipt hygiene violation"):
        ap_wm1.assert_hygiene(dirty)
