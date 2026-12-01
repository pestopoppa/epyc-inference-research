"""Unit tests for AP-DGM-SEL offline parent-selection algorithm & journal replay."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

_WORKTREE_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _WORKTREE_ROOT / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import ap_dgm_sel_replay as DGM  # noqa: E402


def test_exact_dgm_formula_and_monotonic_score_preference():
    candidates = [
        DGM.Candidate("c_low", score=0.40, n_children=1, branch_id="b1"),
        DGM.Candidate("c_mid", score=0.60, n_children=1, branch_id="b2"),
        DGM.Candidate("c_high", score=0.80, n_children=1, branch_id="b3"),
    ]
    cfg = DGM.DGMConfig(lam=5.0, alpha=2.0, kappa=1.0, center_mode="fixed", fixed_center=0.5)
    weights = DGM.compute_dgm_weights(candidates, cfg)

    for c in candidates:
        expected = (1.0 / (1.0 + math.exp(-cfg.lam * (c.score - cfg.fixed_center)))) / (
            1.0 + cfg.alpha * c.n_children
        )
        assert weights[c.candidate_id] == pytest.approx(expected, rel=1e-12, abs=1e-12)

    assert weights["c_low"] < weights["c_mid"] < weights["c_high"]
    probs = DGM.weights_to_probabilities(weights)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)
    assert probs["c_low"] < probs["c_mid"] < probs["c_high"]


def test_inverse_child_count_penalty_prevents_single_parent_collapse():
    # Equal score: more children must strictly reduce weight; n_children=0 is cold-start 1.0x.
    equal_score = [
        DGM.Candidate("fresh_0", score=0.80, n_children=0, branch_id="b0"),
        DGM.Candidate("used_2", score=0.80, n_children=2, branch_id="b1"),
        DGM.Candidate("saturated_9", score=0.80, n_children=9, branch_id="b2"),
    ]
    w = DGM.compute_dgm_weights(equal_score, DGM.DGMConfig(lam=8.0, alpha=1.0, kappa=1.0))
    assert w["fresh_0"] == pytest.approx(0.5, abs=1e-12)
    assert w["used_2"] == pytest.approx(0.5 / 3.0, abs=1e-12)
    assert w["saturated_9"] == pytest.approx(0.5 / 10.0, abs=1e-12)
    assert w["fresh_0"] > w["used_2"] > w["saturated_9"]

    # Four-basin snapshot: saturated peak (0.90, 12 children) vs fresh peak (0.88, 0 children).
    snap = DGM.build_four_basin_snapshot()
    _, dgm_probs = DGM.select_parent(snap, policy="dgm_sigmoid_inv_child", seed=7)
    greedy_id, greedy_probs = DGM.select_parent(snap, policy="greedy_best", seed=7)

    assert greedy_id == "peakA_saturated"
    assert dgm_probs["peakB_fresh"] > dgm_probs["peakA_saturated"]
    # Invalid and abstention candidates must receive zero probability mass.
    assert dgm_probs["invalid_fail"] == 0.0
    assert dgm_probs["abstain_row"] == 0.0
    assert greedy_probs["invalid_fail"] == 0.0

    dgm_div = DGM.compute_distribution_diversity(dgm_probs, snap)
    greedy_div = DGM.compute_distribution_diversity(greedy_probs, snap)
    assert greedy_div["effective_sample_size"] == pytest.approx(1.0)
    assert greedy_div["shannon_entropy"] == pytest.approx(0.0)
    assert dgm_div["effective_sample_size"] > 2.5
    assert dgm_div["shannon_entropy"] > 1.0


def test_multimodal_landscape_escapes_trap_and_beats_baselines():
    suite = DGM.evaluate_multimodal_suite(seeds=tuple(range(200, 212)), steps=24)
    dgm = suite["dgm_sigmoid_inv_child"]
    greedy = suite["greedy_best"]
    uniform = suite["uniform_archive"]
    hgm = suite["hgm_clade_cmp"]

    assert greedy["trap_collapse_rate"] == 1.0
    assert greedy["global_optimum_discovery_rate"] == 0.0
    assert greedy["mean_empirical_ess"] < 1.5

    assert dgm["trap_collapse_rate"] == 0.0
    assert dgm["global_optimum_discovery_rate"] > greedy["global_optimum_discovery_rate"]
    assert dgm["mean_best_score"] > greedy["mean_best_score"]
    assert dgm["mean_empirical_ess"] > greedy["mean_empirical_ess"]
    assert dgm["mean_branch_coverage"] > greedy["mean_branch_coverage"]
    assert dgm["mean_archive_score"] > uniform["mean_archive_score"]
    assert hgm["global_optimum_discovery_rate"] > greedy["global_optimum_discovery_rate"]


def test_deterministic_seeded_selection_and_lexical_tie_breaks():
    candidates = [
        DGM.Candidate("b_cand", score=0.75, n_children=0, branch_id="b", descendant_outcomes=()),
        DGM.Candidate("a_cand", score=0.75, n_children=0, branch_id="a", descendant_outcomes=()),
        DGM.Candidate("c_cand", score=0.60, n_children=0, branch_id="c", descendant_outcomes=(0.9, 0.9)),
    ]
    # Greedy ties break lexically -> a_cand
    g1, _ = DGM.select_parent(candidates, policy="greedy_best", seed=1)
    assert g1 == "a_cand"

    # DGM and HGM are strictly deterministic given (seed, step_key)
    for pol in ("dgm_sigmoid_inv_child", "dgm_mad", "dgm_power", "hgm_clade_cmp", "uniform_archive"):
        c1, p1 = DGM.select_parent(candidates, policy=pol, seed=123, step_key="k_9")
        c2, p2 = DGM.select_parent(candidates, policy=pol, seed=123, step_key="k_9")
        assert c1 == c2
        assert p1 == p2

    # HGM posterior mean prefers clade with stronger descendant outcomes over cold-start prior
    _, hgm_probs = DGM.select_parent(candidates, policy="hgm_clade_cmp", seed=123, step_key="k_9")
    assert hgm_probs["c_cand"] > hgm_probs["a_cand"]


def test_fail_closed_degenerate_and_invalid_archives():
    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([])

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights(
            [
                DGM.Candidate("bad1", score=0.9, valid=False, status="invalid"),
                DGM.Candidate("bad2", score=0.8, valid=True, status="failure"),
                DGM.Candidate("bad3", score=0.7, valid=True, status="abstention"),
            ]
        )

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("nan_c", score=float("nan"))])

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("inf_c", score=float("inf"))])

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("neg_ch", score=0.5, n_children=-1)])

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("dup", score=0.5), DGM.Candidate("dup", score=0.6)])

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("a", score=0.5)], DGM.DGMConfig(lam=0.0))

    with pytest.raises(DGM.SelectionError):
        DGM.compute_dgm_weights([DGM.Candidate("a", score=0.5)], DGM.DGMConfig(alpha=-0.1))

    with pytest.raises(DGM.SelectionError):
        DGM.select_parent(
            [DGM.Candidate("a", score=0.5, descendant_outcomes=(1.2,))],
            policy="hgm_clade_cmp",
        )


def test_paired_replay_stop_rules_and_denominator_retention():
    conformance = DGM.run_paired_replay_decisions(DGM.build_conformance_paired_decisions())
    arms = conformance["arms"]
    assert arms["current"]["stop_rule"] == "baseline"
    assert arms["score_only"]["stop_rule"] == "choice_agreement_at_least_95pct"
    assert arms["dgm_sigmoid_inv_child"]["stop_rule"] == "bounded_followup_eligible"
    assert arms["uniform_archive"]["stop_rule"] == "holdout_reversal"

    # Verify non-scored outcomes (failure / abstention / invalid) stay in the denominator
    # and yield missing_scored_paired_continuation rather than dropping rows.
    degraded = DGM.build_conformance_paired_decisions()
    degraded[-1]["paired_continuations"]["p_explore"] = {
        "status": "failure",
        "value": 0.0,
        "lineage_value": 0.0,
    }
    degraded[-2]["paired_continuations"]["p_mid"] = {
        "status": "abstention",
        "value": 0.0,
        "lineage_value": 0.0,
    }
    res_deg = DGM.run_paired_replay_decisions(degraded)
    assert res_deg["denominator_counts"]["total_arm_decisions"] == 30
    assert res_deg["denominator_counts"]["failure"] >= 1
    assert res_deg["arms"]["dgm_sigmoid_inv_child"]["stop_rule"] == "missing_scored_paired_continuation"


def test_readonly_journal_replay_stats_and_prospective_detection(tmp_path: Path):
    # 1. Historical-style journal without selection_menu or paired_continuations
    hist_path = tmp_path / "hist_journal.jsonl"
    rows = [
        {"trial_id": 1, "parent_trial": None, "species": "seeder", "quality": 0.5, "reliability": 0.8, "outcome_status": "ok", "keep_revert_decision": "keep"},
        {"trial_id": 2, "parent_trial": 1, "species": "seeder", "quality": 0.7, "reliability": 0.9, "outcome_status": "ok", "keep_revert_decision": "keep"},
        {"trial_id": 3, "parent_trial": 1, "species": "numeric_swarm", "quality": 0.6, "reliability": 0.7, "outcome_status": "ok", "keep_revert_decision": "revert"},
        {"trial_id": 4, "parent_trial": 999, "species": "seeder", "quality": 0.4, "reliability": 0.5, "outcome_status": "invalid", "keep_revert_decision": "excluded"},
        {"trial_id": None, "parent_trial": None, "species": "(killed)", "quality": 0.0, "reliability": 0.0, "outcome_status": "skipped", "keep_revert_decision": ""},
    ]
    raw = "\n".join(json.dumps(r) for r in rows) + "\n"
    hist_path.write_text(raw, encoding="utf-8")
    before_sha = hashlib.sha256(hist_path.read_bytes()).hexdigest()

    rep = DGM.replay_journal_files([hist_path])
    after_sha = hashlib.sha256(hist_path.read_bytes()).hexdigest()
    assert before_sha == after_sha  # Strictly read-only
    assert rep["total_rows"] == 5
    assert rep["distinct_non_null_trial_ids"] == 4
    assert rep["rows_without_trial_id"] == 1
    assert rep["resolved_parent_edges"] == 2
    assert rep["unresolved_parent_pointers_count"] == 1
    assert rep["max_children_on_single_parent"] == 2
    assert rep["causal_replay_disposition"] == "not_evaluable"
    assert "eligible_candidates_or_lineage_selection_menu" in rep["missing_prospective_fields"]
    assert "paired_continuations" in rep["missing_prospective_fields"]
    assert DGM.check_json_hygiene(rep) == []

    # 2. Prospective replay JSONL with explicit menus + paired_continuations + decoding_id + holdout
    prosp_path = tmp_path / "prosp_journal.jsonl"
    prosp_rows = [
        {
            **d,
            "trial_id": idx + 1,
            "parent_trial": None if idx == 0 else idx,
            "outcome_status": "ok",
            "species": "numeric_swarm",
            "quality": 0.8,
            "reliability": 0.9,
            "decoding_id": "dec_sha_fixed",
            "lineage": {"parent_trial_id": None if idx == 0 else idx, "holdout": {"declared": True, "id": "h1"}, "decoding_id": "dec_sha_fixed"},
        }
        for idx, d in enumerate(DGM.build_conformance_paired_decisions())
    ]
    prosp_path.write_text("\n".join(json.dumps(r) for r in prosp_rows) + "\n", encoding="utf-8")
    rep_p = DGM.replay_journal_files([prosp_path])
    assert rep_p["causal_replay_disposition"] == "evaluable"
    assert rep_p["missing_prospective_fields"] == []
    assert rep_p["paired_replay_result"]["arms"]["dgm_sigmoid_inv_child"]["stop_rule"] == "bounded_followup_eligible"

    # 3. Missing journal path fails closed
    with pytest.raises(DGM.SelectionError):
        DGM.replay_journal_files([tmp_path / "does_not_exist.jsonl"])


def test_cli_self_test_and_hygiene_guards(tmp_path: Path):
    out_path = tmp_path / "selftest_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_BENCH_DIR / "ap_dgm_sel_replay.py"),
            "--self-test",
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["self_test_passed"] is True
    assert payload["hygiene_violations"] == []
    assert DGM.check_json_hygiene(payload) == []

    # Verify --replay-journal CLI mode works and emits hygiene-clean JSON
    replay_out = tmp_path / "replay_cli_out.json"
    replay_jsonl = tmp_path / "cli_hist.jsonl"
    replay_jsonl.write_text(
        json.dumps({"trial_id": 1, "parent_trial": None, "species": "seeder", "quality": 0.6, "reliability": 0.9, "outcome_status": "ok"})
        + "\n"
        + json.dumps({"trial_id": 2, "parent_trial": 1, "species": "seeder", "quality": 0.7, "reliability": 0.9, "outcome_status": "ok"})
        + "\n",
        encoding="utf-8",
    )
    proc_r = subprocess.run(
        [
            sys.executable,
            str(_BENCH_DIR / "ap_dgm_sel_replay.py"),
            "--replay-journal",
            "--journal",
            str(replay_jsonl),
            "--out",
            str(replay_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_r.returncode == 0, proc_r.stderr
    rep_cli = json.loads(replay_out.read_text(encoding="utf-8"))
    assert rep_cli["causal_replay_disposition"] == "not_evaluable"
    assert DGM.check_json_hygiene(rep_cli) == []

    # Verify check_json_hygiene catches every forbidden pattern
    bad_tmp = {"path": "/tm" + "p/forbidden"}
    assert "forbidden_tmp_path" in DGM.check_json_hygiene(bad_tmp)
    bad_digits = {"token": "1" * 13}
    assert "contains_12_to_19_digit_token" in DGM.check_json_hygiene(bad_digits)
    bad_float = {"val": 0.123456789}
    assert any("exceeds_6_decimals" in v for v in DGM.check_json_hygiene(bad_float))
    bad_belief = {"note": "[bel" + "ief: clm_1]"}
    assert "forbidden_vidya_belief_tag" in DGM.check_json_hygiene(bad_belief)
