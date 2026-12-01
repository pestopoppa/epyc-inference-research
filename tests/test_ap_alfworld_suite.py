"""Unit and CLI tests for AP-ALFWORLD-SUITE rotating EvalTower suite & offline runner."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import ap_alfworld_suite as mod  # noqa: E402

_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_STANDALONE_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)
_TMP_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/tmp/")


def _assert_json_hygiene(raw_text: str) -> Any:
    parsed = json.loads(raw_text)
    assert not _TMP_PATH_RE.search(raw_text), "Found /tmp/ in JSON output"
    assert not _LONG_DIGIT_RE.search(raw_text), "Found 12-19 digit sequence in JSON output"
    assert not _STANDALONE_DIGIT_RE.search(raw_text), "Found 12-19 digit token in JSON output"
    assert not _BELIEF_TAG_RE.search(raw_text), "Found belief tag in JSON output"

    def _walk(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, float):
            text = f"{node:.10f}".rstrip("0").rstrip(".")
            if "." in text:
                assert len(text.split(".")[1]) <= 6, f"Float exceeds 6 decimals: {node}"
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(parsed)
    return parsed


def test_all_six_task_families_and_disjoint_splits() -> None:
    train_tasks, test_tasks, pool_sha = mod.build_task_pool()

    assert len(pool_sha) == 64
    assert len(train_tasks) == 24
    assert len(test_tasks) == 12
    assert set(mod.TASK_TYPES) == {
        "pick_and_place",
        "pick_clean_then_place",
        "pick_heat_then_place",
        "pick_cool_then_place",
        "look_at_obj_in_light",
        "pick_two_obj_and_place",
    }

    train_kinds = {t.kind for t in train_tasks}
    test_kinds = {t.kind for t in test_tasks}
    assert train_kinds == set(mod.TASK_TYPES)
    assert test_kinds == set(mod.TASK_TYPES)

    for kind in mod.TASK_TYPES:
        assert sum(1 for t in train_tasks if t.kind == kind) == 4
        assert sum(1 for t in test_tasks if t.kind == kind) == 2

    train_paths = {t.rel_path for t in train_tasks}
    test_paths = {t.rel_path for t in test_tasks}
    assert train_paths.isdisjoint(test_paths)

    sealed = mod.sealed_qids(test_tasks)
    assert len(sealed) == 12
    assert all(mod.split_of(q) == mod.TEST_SPLIT for q in sealed)
    assert all(mod.split_of(t.qid) == mod.TRAIN_SPLIT for t in train_tasks)


def test_gold_oracle_passes_100_pct_across_all_families_and_splits() -> None:
    train_tasks, test_tasks, _ = mod.build_task_pool()

    train_rows = [mod.run_episode(t, mod.gold_oracle_policy) for t in train_tasks]
    test_rows = [mod.run_episode(t, mod.gold_oracle_policy) for t in test_tasks]

    for row, task in zip(train_rows + test_rows, train_tasks + test_tasks):
        assert row["success"] == 1, f"Oracle failed on {task.qid} ({task.kind}): {row}"
        assert row["won"] is True
        assert row["status"] == "completed"
        assert row["detail"] == "won"
        assert row["steps"] == task.optimal_steps
        assert row["step_efficiency"] == 1.0
        assert row["admissible_action_rate"] == 1.0
        assert row["invalid_actions"] == 0

    summary = mod.summarize_runs(train_rows)
    assert summary["n"] == 24
    assert summary["scored_n"] == 24
    assert summary["successes"] == 24
    assert summary["success_rate"] == 1.0
    assert summary["step_efficiency"] == 1.0
    assert summary["admissible_action_rate"] == 1.0
    assert summary["status_split"] == {
        "completed": 24,
        "solver_limit": 0,
        "infra_error": 0,
        "candidate_error": 0,
    }
    assert set(summary["per_family"]) == set(mod.TASK_TYPES)
    for kind in mod.TASK_TYPES:
        assert summary["per_family"][kind]["n"] == 4
        assert summary["per_family"][kind]["successes"] == 4
        assert summary["per_family"][kind]["success_rate"] == 1.0


def test_physical_preconditions_block_shortcuts() -> None:
    train_tasks, _, _ = mod.build_task_pool()
    by_kind = {}
    for task in train_tasks:
        by_kind.setdefault(task.kind, task)

    # pick_clean_then_place: placing apple without cleaning at sinkbasin must NOT win
    clean_task = by_kind["pick_clean_then_place"]
    shortcut_clean = mod.verify_trajectory(
        clean_task,
        [
            "go to countertop 1",
            "take apple 1 from countertop 1",
            "go to cabinet 1",
            "open cabinet 1",
            "put apple 1 in/on cabinet 1",
        ],
        max_steps=6,
    )
    assert shortcut_clean["success"] == 0
    assert shortcut_clean["status"] == "solver_limit"

    # pick_heat_then_place: placing potato without heating at microwave must NOT win
    heat_task = by_kind["pick_heat_then_place"]
    shortcut_heat = mod.verify_trajectory(
        heat_task,
        [
            "go to countertop 1",
            "take potato 1 from countertop 1",
            "go to diningtable 1",
            "put potato 1 in/on diningtable 1",
        ],
        max_steps=5,
    )
    assert shortcut_heat["success"] == 0

    # pick_cool_then_place: placing lettuce without cooling at fridge must NOT win
    cool_task = by_kind["pick_cool_then_place"]
    shortcut_cool = mod.verify_trajectory(
        cool_task,
        [
            "go to countertop 1",
            "take lettuce 1 from countertop 1",
            "go to diningtable 1",
            "put lettuce 1 in/on diningtable 1",
        ],
        max_steps=5,
    )
    assert shortcut_cool["success"] == 0

    # look_at_obj_in_light: going to desklamp without 'use desklamp 1' must NOT win
    light_task = by_kind["look_at_obj_in_light"]
    shortcut_light = mod.verify_trajectory(
        light_task,
        [
            "go to shelf 1",
            "take book 1 from shelf 1",
            "go to desklamp 1",
            "examine book 1",
        ],
        max_steps=5,
    )
    assert shortcut_light["success"] == 0

    # pick_two_obj_and_place: placing only 1 pillow must NOT win; inventory cap = 1
    two_task = by_kind["pick_two_obj_and_place"]
    shortcut_one = mod.verify_trajectory(
        two_task,
        [
            "go to shelf 1",
            "take pillow 1 from shelf 1",
            "go to sofa 1",
            "put pillow 1 in/on sofa 1",
        ],
        max_steps=5,
    )
    assert shortcut_one["success"] == 0


def test_deterministic_rotation_stability_and_eval_tower_contract() -> None:
    train_tasks, test_tasks, pool_sha = mod.build_task_pool()
    sealed = mod.sealed_qids(test_tasks)

    seed0_a = mod.slice_seed(42, 0)
    seed0_b = mod.slice_seed(42, 0)
    seed1 = mod.slice_seed(42, 1)
    assert seed0_a == seed0_b
    assert seed0_a != seed1
    assert seed0_a <= 0xFFFFFFFF

    slice0_a = mod.draw_slice(train_tasks, n=5, seed=seed0_a, exclude_qids=sealed)
    slice0_b = mod.draw_slice(train_tasks, n=5, seed=seed0_b, exclude_qids=sealed)
    slice1 = mod.draw_slice(train_tasks, n=5, seed=seed1, exclude_qids=sealed)

    assert [t.qid for t in slice0_a] == [t.qid for t in slice0_b]
    assert [t.qid for t in slice0_a] != [t.qid for t in slice1]
    assert len({t.kind for t in slice0_a}) == 5  # stratified round-robin hits 5 distinct families

    slice_six = mod.draw_slice(train_tasks, n=6, seed=seed0_a, exclude_qids=sealed)
    assert {t.kind for t in slice_six} == set(mod.TASK_TYPES)

    # Disjoint exclusion (R1) skips excluded qids
    excluded_qids = [t.qid for t in slice0_a]
    disjoint = mod.draw_slice(train_tasks, n=5, seed=seed0_a, exclude_qids=excluded_qids)
    assert {t.qid for t in disjoint}.isdisjoint(excluded_qids)

    # Core suffix & EvalTower question projection
    suffix_a = mod.core_id_suffix(slice0_a, pool_sha)
    suffix_b = mod.core_id_suffix(slice0_b, pool_sha)
    suffix_1 = mod.core_id_suffix(slice1, pool_sha)
    assert suffix_a == suffix_b
    assert suffix_a != suffix_1
    assert suffix_a.startswith("_alfw5_")

    qs = mod.slice_questions(slice0_a, max_steps=30, data_sha=pool_sha)
    assert len(qs) == 5
    assert all(q["suite"] == "alfworld" and q["scoring_method"] == "episode_success" for q in qs)

    rows = [mod.run_episode(t, mod.gold_oracle_policy) for t in slice0_a]
    et_results = [mod.to_eval_tower_question_result(r, t) for r, t in zip(rows, slice0_a)]
    for res in et_results:
        assert res["suite"] == "alfworld"
        assert res["eval_partition"] == "alfworld"
        assert res["disposition"] == "scored"
        assert res["correct"] is True
        assert res["details"]["rigor_status"] == "completed"
        assert res["details"]["alfworld"]["step_efficiency"] == 1.0

    # R3: sealed new_std split cannot be drawn
    with pytest.raises(ValueError, match="R3:"):
        mod.draw_slice(test_tasks, n=3, seed=seed0_a)
    with pytest.raises(ValueError, match="positive"):
        mod.draw_slice(train_tasks, n=0, seed=seed0_a)


def test_invalid_action_repeat_and_step_cap_fail_closed() -> None:
    train_tasks, _, _ = mod.build_task_pool()
    task = train_tasks[0]

    # 1. Strict invalid action fails closed immediately
    res_invalid = mod.verify_trajectory(task, ["fly to kitchen"], strict_admissibility=True)
    assert res_invalid["success"] == 0
    assert res_invalid["won"] is False
    assert res_invalid["status"] == "candidate_error"
    assert res_invalid["detail"] == "inadmissible_action:fly to kitchen"
    assert res_invalid["steps"] == 1
    assert res_invalid["invalid_actions"] == 1
    assert res_invalid["admissible_action_rate"] == 0.0

    et_invalid = mod.to_eval_tower_question_result(res_invalid, task)
    assert et_invalid["disposition"] == "task_failed"
    assert et_invalid["correct"] is False
    assert et_invalid["details"]["rigor_status"] == "candidate_error"

    # 2. Empty / whitespace action fails closed immediately
    res_empty = mod.verify_trajectory(task, ["   "], strict_admissibility=True)
    assert res_empty["success"] == 0
    assert res_empty["status"] == "candidate_error"
    assert res_empty["detail"] == "inadmissible_action:empty"

    # 3. Non-strict mode still tracks invalid actions and trips repeat guard at 3
    res_nonstrict = mod.verify_trajectory(
        task, ["fly", "fly", "fly", "look"], strict_admissibility=False
    )
    assert res_nonstrict["success"] == 0
    assert res_nonstrict["status"] == "candidate_error"
    assert res_nonstrict["detail"] == "repeated_action"
    assert res_nonstrict["invalid_actions"] == 3

    # 4. Admissible repeat guard (3x same valid action)
    res_repeat = mod.verify_trajectory(task, ["look", "look", "look", "inventory"])
    assert res_repeat["success"] == 0
    assert res_repeat["status"] == "candidate_error"
    assert res_repeat["detail"] == "repeated_action"
    assert res_repeat["steps"] == 3

    # 5. Step-cap fail-closed behavior
    res_cap = mod.verify_trajectory(
        task, ["look", "inventory", "look", "inventory", "look"], max_steps=4
    )
    assert res_cap["success"] == 0
    assert res_cap["status"] == "solver_limit"
    assert res_cap["detail"] == "step_cap"
    assert res_cap["steps"] == 4

    et_cap = mod.to_eval_tower_question_result(res_cap, task)
    assert et_cap["disposition"] == "scored"
    assert et_cap["correct"] is False
    assert et_cap["details"]["rigor_status"] == "solver_limit"

    # 6. Invalid max_steps fails closed
    with pytest.raises(ValueError, match="max_steps"):
        mod.run_episode(task, mod.gold_oracle_policy, max_steps=0)


def test_json_hygiene_validator_and_cli_modes(tmp_path: Path) -> None:
    # Hygiene validator rejects forbidden patterns
    with pytest.raises(ValueError, match="forbidden_tmp_path"):
        mod.assert_json_hygiene({"path": "/tmp/bad.json"})
    with pytest.raises(ValueError, match="forbidden_12_to_19_digit_token"):
        mod.assert_json_hygiene({"id": "9" * 13})
    with pytest.raises(ValueError, match="forbidden_belief_tag"):
        mod.assert_json_hygiene({"note": "[no-belief: test]"})
    with pytest.raises(ValueError, match="float_gt_6_decimals"):
        mod.assert_json_hygiene({"val": 0.1234567})

    script = WORKTREE_ROOT / "scripts/benchmark/ap_alfworld_suite.py"
    env = dict(os.environ, PYTHONPATH=str(WORKTREE_ROOT))

    # --dry-run CLI
    dry_proc = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--seed", "42", "--rotation", "0", "--n", "6"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    dry_json = _assert_json_hygiene(dry_proc.stdout)
    assert dry_json["mode"] == "dry_run"
    assert dry_json["hygiene_passed"] is True
    assert dry_json["slice_summary"]["success_rate"] == 1.0
    assert dry_json["slice_summary"]["n"] == 6
    assert len(dry_json["rotations_preview"]) == 3

    # --oracle-check CLI + --output
    out_file = tmp_path / "oracle_report.json"
    oracle_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--oracle-check",
            "--seed",
            "42",
            "--rotation",
            "0",
            "--n",
            "5",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    oracle_json = _assert_json_hygiene(oracle_proc.stdout)
    assert oracle_json["mode"] == "oracle_check"
    assert oracle_json["oracle_score"] == 1.0
    assert oracle_json["oracle_passed"] == 24
    assert oracle_json["oracle_total"] == 24
    assert oracle_json["negative_guards"]["all_passed"] is True
    assert oracle_json["hygiene_passed"] is True
    assert out_file.is_file()
    _assert_json_hygiene(out_file.read_text(encoding="utf-8"))
