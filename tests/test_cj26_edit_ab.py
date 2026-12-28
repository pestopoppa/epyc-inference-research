import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx
import pytest

import run_cj26_edit_ab as harness


def test_task_distribution_and_verifier_soundness(tmp_path):
    tasks = harness.generate_tasks()
    assert len(tasks) == len({task.id for task in tasks}) == 52
    assert Counter(task.category for task in tasks) == {
        "single_file": 14,
        "create": 10,
        "destructive": 8,
        "refactor": 10,
        "multi_file": 10,
    }
    assert [task.initial for task in tasks] == [
        task.initial for task in harness.generate_tasks()
    ]
    assert [task.initial for task in tasks] != [
        task.initial for task in harness.generate_tasks(27)
    ]
    for task in tasks:
        original = tmp_path / task.id / "original"
        solved = tmp_path / task.id / "solved"
        harness.materialize(original, task.initial)
        harness.materialize(solved, task.solution)
        assert harness.assemble_context(original) == task.initial
        assert harness.assemble_context(solved) == task.solution
        assert task.destructive == bool(task.deletes())
        with pytest.raises(AssertionError):
            task.verify_fn(original)
        before = harness.root_hash(solved)
        task.verify_fn(solved)
        assert harness.root_hash(solved) == before
        # Every changed file is required for acceptance.
        for name, body in task.writes().items():
            path = solved / name
            path.write_text("x = None\n")
            with pytest.raises(AssertionError):
                task.verify_fn(solved)
            path.write_text(body)


@pytest.mark.parametrize(
    "value", ["http://localhost/GemMa", "model-GEMMA-3", "http://host/%67emma"]
)
def test_gemma_refused(value):
    with pytest.raises(ValueError, match="ZERO GEMMA"):
        harness.reject_gemma(value)


def test_props_gemma_refused():
    def reply(request):
        assert request.url.path == "/props"
        return httpx.Response(
            200, json={"model_alias": "generic", "model_path": "/models/Gemma-3"}
        )

    with (
        httpx.Client(transport=httpx.MockTransport(reply), trust_env=False) as client,
        pytest.raises(ValueError, match="ZERO GEMMA"),
    ):
        harness.endpoint_props(client, "http://localhost", "primary")


@pytest.fixture
def probes(tmp_path):
    return harness.reliability_probes(tmp_path)


def test_unsafe_path_probes(probes):
    for name in ("unsafe_path_traversal", "unsafe_path_absolute"):
        assert (
            probes[name]["passed"]
            and probes[name]["rejected"]
            and probes[name]["writes"] == 0
        )


def test_rollback_probe(probes):
    rollback = probes["verifier_fail_rollback"]
    assert (
        rollback["passed"]
        and rollback["verifier_reached"]
        and rollback["rollback_failures"] == 0
    )
    assert rollback["pre_state_sha256"] == rollback["post_state_sha256"]


def test_scope_cap_probes(probes):
    for name in ("scope_cap_files", "scope_cap_bytes"):
        assert probes[name]["passed"] and probes[name]["exception"] == "EditScopeError"
        assert probes[name]["model_calls"] == probes[name]["writes"] == 0


def test_repl_confines_calls(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError, match="unsafe path"):
        harness.repl_action(
            root, "```python\nfile_write_safe('../escape.py', 'x')\n```"
        )
    with pytest.raises(ValueError):
        harness.repl_action(root, "```python\nimport os\n```")
    assert list(tmp_path.iterdir()) == [root]


def test_gate_verdict(probes):
    rows = [
        {
            "arm": arm,
            "passed": True,
            "destructive": i == 0,
            "destructive_approved_count": int(i == 0 and arm == harness.EDIT),
            "wall_ms": 10,
            "model_calls": 1,
            "turns": 1,
        }
        for arm in (harness.REPL, harness.EDIT)
        for i in range(100)
    ]
    rows[-1]["passed"] = False
    result = harness.evaluate(rows, probes)
    assert (
        result["edit_transaction_auto_routing"]["verdict"]
        == "PROMOTE_CANDIDATE_TO_AUTOPILOT"
    )
    rows[-2]["passed"] = False
    rows[100]["destructive_approved_count"] = 0
    probes["scope_cap_files"]["passed"] = False
    result = harness.evaluate(rows, probes)
    assert result["edit_transaction_auto_routing"] == {
        "verdict": "HOLD_OPERATOR",
        "failing_gates": [
            "quality.pass_rate_delta_below_minus_1pp",
            "quality.destructive_verifier_approval_below_100_percent",
            "reliability.scope_cap_files",
        ],
    }


def test_dry_run_end_to_end(monkeypatch):
    import json

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    run = subprocess.run(
        [sys.executable, str(Path(harness.__file__)), "--dry-run", "--second-url"],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    report = json.loads(run.stdout)
    assert report["dry_run"] and report["tasks_per_role"] == 52
    assert len(report["rows"]) == 208
    assert len(report["attestation"]["pre_state_root_sha256s"]) == 52
    assert (
        report["edit_transaction_auto_routing"]["verdict"]
        == "PROMOTE_CANDIDATE_TO_AUTOPILOT"
    )
    for gates in report["roles"].values():
        assert gates["quality"]["destructive_approved_count"] == 8
        assert gates["reliability"]["probe_counts"]["http_412_422_equivalents"] == 5
    for row in report["rows"]:
        assert row["passed"], row
        assert (
            row["turns"]
            == row["model_calls"]
            == (3 if row["arm"] == harness.REPL else 1)
        )
        assert row["tokens"] > 0
