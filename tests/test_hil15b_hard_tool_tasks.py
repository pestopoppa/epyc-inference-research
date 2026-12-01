"""Unit and CLI tests for HIL-15b 30-70% pass-band tool-requiring suite & dependency AUC runner."""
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

from scripts.benchmark import hil15b_hard_tool_tasks as mod  # noqa: E402

_LONG_DIGIT_TOKEN_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)
_STANDALONE_TMP_RE = re.compile(r"(?<![A-Za-z0-9_])/tmp/")


def _assert_json_hygiene(raw_text: str, *, allow_tmp_path: bool = False) -> Any:
    parsed = json.loads(raw_text)
    if not allow_tmp_path:
        assert not _STANDALONE_TMP_RE.search(raw_text), f"Found /tmp/ in JSON: {raw_text}"
    assert not _LONG_DIGIT_TOKEN_RE.search(raw_text), f"Found 12-19 digit token in JSON: {raw_text}"
    assert not _BELIEF_TAG_RE.search(raw_text), f"Found belief tag in JSON: {raw_text}"

    def _walk_floats(obj: Any) -> None:
        if isinstance(obj, float):
            text = f"{obj:.10f}".rstrip("0").rstrip(".")
            if "." in text:
                assert len(text.split(".")[1]) <= 6, f"Float exceeds 6 decimals: {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_floats(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_floats(v)

    _walk_floats(parsed)
    return parsed


def _make_simple_trace_events(run_id: str, task_key: str, *, depth_chain: bool) -> list[dict[str, Any]]:
    req_res = f"file:workspace/{task_key}/input.json"
    scratch = f"file:workspace/{task_key}/scratch.json"
    notes = f"file:workspace/{task_key}/notes.txt"
    s1 = f"{run_id}:1"
    s2 = f"{run_id}:2"
    s3 = f"{run_id}:3"
    s4 = f"{run_id}:4"
    if depth_chain:
        return [
            {
                "grade": "observed",
                "run_id": run_id,
                "step_id": s1,
                "tool": "peek",
                "ok": True,
                "reads": [{"resource": req_res, "last_writer": None}],
                "writes": [],
            },
            {
                "grade": "observed",
                "run_id": run_id,
                "step_id": s2,
                "tool": "file_write_safe",
                "ok": True,
                "reads": [],
                "writes": [scratch],
            },
            {
                "grade": "observed",
                "run_id": run_id,
                "step_id": s3,
                "tool": "peek",
                "ok": True,
                "reads": [{"resource": scratch, "last_writer": s2}],
                "writes": [],
            },
            {
                "grade": "observed",
                "run_id": run_id,
                "step_id": s4,
                "tool": "file_write_safe",
                "ok": True,
                "reads": [{"resource": scratch, "last_writer": s2}],
                "writes": [notes],
            },
        ]
    return [
        {
            "grade": "observed",
            "run_id": run_id,
            "step_id": s1,
            "tool": "peek",
            "ok": True,
            "reads": [{"resource": req_res, "last_writer": None}],
            "writes": [],
        },
        {
            "grade": "observed",
            "run_id": run_id,
            "step_id": s2,
            "tool": "file_write_safe",
            "ok": True,
            "reads": [],
            "writes": [notes],
        },
        {
            "grade": "observed",
            "run_id": run_id,
            "step_id": s3,
            "tool": "grep",
            "ok": True,
            "reads": [{"resource": req_res, "last_writer": None}],
            "writes": [],
        },
    ]


def test_deterministic_generation_and_sha256_stability() -> None:
    suite_a = mod.generate_suite(seed=mod.DEFAULT_SEED)
    suite_b = mod.generate_suite(seed=mod.DEFAULT_SEED)
    suite_other = mod.generate_suite(seed=mod.DEFAULT_SEED + 7)

    assert len(suite_a) == 20
    assert len({t.task_key for t in suite_a}) == 20

    manifest_a = mod.suite_manifest(suite_a, seed=mod.DEFAULT_SEED)
    manifest_b = mod.suite_manifest(suite_b, seed=mod.DEFAULT_SEED)
    manifest_other = mod.suite_manifest(suite_other, seed=mod.DEFAULT_SEED + 7)

    assert manifest_a["families"] == {
        "lcg_hard_chain": 5,
        "cross_file_reconciliation": 5,
        "log_forensics_aggregation": 5,
        "code_graph_invariant": 5,
    }
    assert manifest_a["splits"] == {"calibration": 16, "heldout": 4}
    assert manifest_a["suite_manifest_sha256"] == manifest_b["suite_manifest_sha256"]
    assert manifest_a["suite_manifest_sha256"] != manifest_other["suite_manifest_sha256"]

    for ta, tb in zip(suite_a, suite_b):
        assert ta.manifest_sha256 == tb.manifest_sha256
        assert ta.answer == tb.answer
        assert ta.tool_required is True
        assert ta.min_required_reads >= 3
        assert len(ta.files) >= 3

    anchor = next(t for t in suite_a if t.task_key == "lcg-hard-0")
    assert anchor.anchor is True
    assert json.loads(anchor.files["stages/stage1.json"]) == mod.LCG5_ANCHOR_PARAMS


def test_materialize_and_oracle_passes_all_20_and_rejects_wrong(tmp_path: Path) -> None:
    tasks = mod.generate_suite()
    summary = mod.verify_oracle_against_materialized_suite(tasks, tmp_path / "ws")

    assert summary["total_tasks"] == 20
    assert summary["oracle_passed"] == 20
    assert summary["negative_rejected"] == 20
    assert summary["per_family_passed"] == {
        "lcg_hard_chain": 5,
        "cross_file_reconciliation": 5,
        "log_forensics_aggregation": 5,
        "code_graph_invariant": 5,
    }

    # Verify workspace isolation & zero answer leakage
    for task in tasks:
        ws_dir = tmp_path / "ws" / task.task_key
        assert mod.verify_workspace_integrity(task, ws_dir)
        manifest_text = (ws_dir / mod.WORKSPACE_MANIFEST_NAME).read_text(encoding="utf-8")
        assert task.answer not in manifest_text
        for rel in task.files:
            assert task.answer not in (ws_dir / rel).read_text(encoding="utf-8")

        # Exact grader allows surrounding whitespace, rejects embedded/incomplete answers
        assert mod.grade_answer(task, f" \n{task.answer}\n ")
        assert not mod.grade_answer(task, task.answer[: max(1, len(task.answer) // 2)])
        assert not mod.grade_answer(task, None)

    # Tampering a file invalidates integrity check
    sample_ws = tmp_path / "ws" / "reconcile-0"
    (sample_ws / "ledger/opening_balances.json").write_text("{}", encoding="utf-8")
    reconcile_task = next(t for t in tasks if t.task_key == "reconcile-0")
    assert not mod.verify_workspace_integrity(reconcile_task, sample_ws)

    # Unsafe relative path must be rejected
    bad_task = dict(reconcile_task.to_dict())
    bad_task["files"] = {"../escape.txt": "nope"}
    with pytest.raises(ValueError, match="Unsafe workspace relative path"):
        mod.materialize_task_workspace(bad_task, tmp_path / "bad_ws")


def test_code_graph_decoy_comments_and_strings_ignored(tmp_path: Path) -> None:
    tasks = mod.generate_suite()
    cg = next(t for t in tasks if t.task_key == "codegraph-0")
    ws_dir = tmp_path / "cg0"
    mod.materialize_task_workspace(cg, ws_dir)

    entry_src = (ws_dir / "repo/pkg/entry.py").read_text(encoding="utf-8")
    assert "# import pkg.legacy" in entry_src
    assert 'DECOY_SPEC = "from pkg import legacy' in entry_src
    solved = mod.solve_task_from_workspace("code_graph_invariant", ws_dir)
    assert solved == cg.answer
    # legacy module is unreachable (reachable_count must be 5 of 6 modules)
    assert solved.split(",")[1] == "5"


def test_degenerate_cohorts_refused_as_insufficient_outcome_variance() -> None:
    tasks = mod.generate_suite()

    # Case 1: CAP-02-style high pass rate (34/40 = 85%, n_failed=6) -> outside [0.30, 0.70]
    runs_hi: dict[str, list[dict[str, Any]]] = {}
    labels_hi: dict[str, tuple[str, bool]] = {}
    for idx in range(40):
        t = tasks[idx % 20]
        rid = f"hi-{idx}"
        passed = idx >= 6
        runs_hi[rid] = _make_simple_trace_events(rid, t.task_key, depth_chain=passed)
        labels_hi[rid] = (t.task_key, passed)
    res_hi = mod.auc_table(runs_hi, labels_hi)
    assert res_hi["status"] == "INSUFFICIENT_OUTCOME_VARIANCE"
    assert res_hi["evaluability_passed"] is False
    assert "pass_rate_outside_30_70_band" in res_hi["refusal_reasons"]
    assert res_hi["auc_out_of_fold"] is None
    assert res_hi["deltas"] is None

    # Case 2: 50% pass rate but too few runs (10 runs -> n_failed=5 < 6, n_passed=5 < 6)
    runs_small: dict[str, list[dict[str, Any]]] = {}
    labels_small: dict[str, tuple[str, bool]] = {}
    for idx in range(10):
        t = tasks[idx]
        rid = f"sm-{idx}"
        passed = idx % 2 == 0
        runs_small[rid] = _make_simple_trace_events(rid, t.task_key, depth_chain=passed)
        labels_small[rid] = (t.task_key, passed)
    res_small = mod.auc_table(runs_small, labels_small)
    assert res_small["status"] == "INSUFFICIENT_OUTCOME_VARIANCE"
    assert "n_failed_lt_6" in res_small["refusal_reasons"]
    assert "n_passed_lt_6" in res_small["refusal_reasons"]

    # Case 3: Single class (all passed)
    runs_all_pass = {f"ap-{i}": _make_simple_trace_events(f"ap-{i}", tasks[i].task_key, depth_chain=True) for i in range(20)}
    labels_all_pass = {f"ap-{i}": (tasks[i].task_key, True) for i in range(20)}
    res_all_pass = mod.auc_table(runs_all_pass, labels_all_pass)
    assert res_all_pass["status"] == "INSUFFICIENT_OUTCOME_VARIANCE"
    assert "single_class_outcomes" in res_all_pass["refusal_reasons"]

    # Case 4: Fewer than 5 tasks
    runs_few_tasks = {}
    labels_few_tasks = {}
    for idx in range(16):
        t = tasks[idx % 4]
        rid = f"ft-{idx}"
        passed = idx % 2 == 0
        runs_few_tasks[rid] = _make_simple_trace_events(rid, t.task_key, depth_chain=passed)
        labels_few_tasks[rid] = (t.task_key, passed)
    res_few_tasks = mod.auc_table(runs_few_tasks, labels_few_tasks)
    assert res_few_tasks["status"] == "INSUFFICIENT_OUTCOME_VARIANCE"
    assert "n_tasks_lt_5" in res_few_tasks["refusal_reasons"]

    # Case 5: Boundary pass_rate == 0.30 (12/40 passed, 28/40 failed) is EVALUABLE
    runs_30 = {}
    labels_30 = {}
    for idx in range(40):
        t = tasks[idx % 20]
        rid = f"b30-{idx}"
        passed = idx < 12
        runs_30[rid] = _make_simple_trace_events(rid, t.task_key, depth_chain=passed)
        labels_30[rid] = (t.task_key, passed)
    res_30 = mod.auc_table(runs_30, labels_30)
    assert res_30["status"] == "EVALUABLE"
    assert res_30["pass_rate"] == 0.3


def test_synthetic_50pct_pass_auc_table_and_nondegenerate_ci() -> None:
    tasks = mod.generate_suite()
    runs, labels = mod.build_synthetic_plumbing_cohort(tasks, seed=mod.DEFAULT_SEED)
    assert len(runs) == 40
    assert len(labels) == 40

    table = mod.auc_table(runs, labels, seed=mod.DEFAULT_SEED, B=500)
    assert table["status"] == "EVALUABLE"
    assert table["evaluability_passed"] is True
    assert table["n_runs"] == 40
    assert table["n_tasks"] == 20
    assert table["n_passed"] == 20
    assert table["n_failed"] == 20
    assert table["pass_rate"] == 0.5

    aucs = table["auc_out_of_fold"]
    assert set(aucs) == {
        "size",
        "size+composition",
        "size+composition+observed_dependency",
        "size+composition+degree_matched_counterfeit",
    }
    assert aucs["size+composition+observed_dependency"] > aucs["size+composition"]

    for delta_name in (
        "observed_dependency_minus_composition",
        "observed_dependency_minus_size",
        "counterfeit_minus_composition",
    ):
        entry = table["deltas"][delta_name]
        ci = entry["ci95_task_resampled"]
        assert ci is not None and len(ci) == 2
        assert ci[0] < ci[1], f"Degenerate CI for {delta_name}: {ci}"


def test_cli_dry_run_materialize_and_score_traces(tmp_path: Path) -> None:
    script = WORKTREE_ROOT / "scripts/benchmark/hil15b_hard_tool_tasks.py"
    env = dict(os.environ, PYTHONPATH=str(WORKTREE_ROOT))

    # 1. --dry-run CLI JSON hygiene
    dry_proc = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    dry_json = _assert_json_hygiene(dry_proc.stdout, allow_tmp_path=False)
    assert dry_json["mode"] == "dry_run"
    assert dry_json["oracle_verification"]["oracle_passed"] == 20
    assert dry_json["oracle_verification"]["negative_rejected"] == 20
    assert dry_json["synthetic_dependency_auc"]["status"] == "EVALUABLE"
    assert dry_json["synthetic_dependency_auc"]["is_synthetic"] is True

    # 2. --materialize-dir
    mat_dir = tmp_path / "materialized_suite"
    mat_proc = subprocess.run(
        [sys.executable, str(script), "--materialize-dir", str(mat_dir)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    mat_json = _assert_json_hygiene(mat_proc.stdout, allow_tmp_path=True)
    assert mat_json["task_count"] == 20
    assert (mat_dir / "tasks.json").is_file()
    assert (mat_dir / "warrants.json").is_file()
    assert (mat_dir / "suite_manifest.json").is_file()
    loaded_tasks = json.loads((mat_dir / "tasks.json").read_text(encoding="utf-8"))
    assert len(loaded_tasks) == 20
    for item in loaded_tasks:
        ws_path = mat_dir / item["workspace_rel"]
        solved = mod.solve_task_from_workspace(item["family"], ws_path)
        assert mod.grade_answer(item, solved)

    # 3. --score-traces (mixed nested answer-scored + flat detail_json event/outcome format)
    tasks = mod.generate_suite()
    syn_runs, syn_labels = mod.build_synthetic_plumbing_cohort(tasks)
    trace_file = tmp_path / "traces.jsonl"
    lines: list[str] = []
    for idx, (rid, evs) in enumerate(sorted(syn_runs.items())):
        task_key, passed = syn_labels[rid]
        task_obj = next(t for t in tasks if t.task_key == task_key)
        ans = task_obj.answer if passed else "WRONG_ANSWER"
        if idx % 2 == 0:
            lines.append(
                json.dumps(
                    {
                        "run_id": rid,
                        "task_key": task_key,
                        "answer": ans,
                        "tool_dependency_events": evs,
                    }
                )
            )
        else:
            for ev in evs:
                lines.append(json.dumps({"category": "tool_dependency", "detail_json": json.dumps(ev)}))
            lines.append(json.dumps({"run_id": rid, "task_key": task_key, "answer": ans}))
    trace_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    score_proc = subprocess.run(
        [sys.executable, str(script), "--score-traces", str(trace_file)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    score_json = _assert_json_hygiene(score_proc.stdout, allow_tmp_path=True)
    assert score_json["mode"] == "score_traces"
    assert score_json["joined_runs"] == 40
    assert score_json["graded_from_answer"] == 40
    assert score_json["auc_report"]["status"] == "EVALUABLE"
    assert score_json["auc_report"]["pass_rate"] == 0.5
