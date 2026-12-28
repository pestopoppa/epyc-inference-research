import json

import pytest

import run_mf_vbs2_bep_sandbox as runner


def test_pristine_git_fixture_and_rename(tmp_path):
    task = runner.load_tasks()[3]
    root = tmp_path / "scratch"
    runner.init_scratch(root, task["files"])
    assert (root / ".git/HEAD").exists()
    assert runner.touched_files(root, task["files"]) == []
    result = runner.execute(root, ["/bin/bash", "-c", "mv helpers.py utils.py"])
    assert result["returncode"] == 0, result
    assert runner.touched_files(root, task["files"]) == ["helpers.py", "utils.py"]


def test_execution_is_scratch_local(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("protected")
    root = tmp_path / "scratch"
    root.mkdir()
    result = runner.execute(root, ["/bin/bash", "-c", "cat ../outside"])
    assert result["returncode"] != 0
    with pytest.raises(ValueError):
        runner.safe_path(root, "../outside")
    with pytest.raises(ValueError):
        runner.safe_path(root, ".git/config")


def test_repl_verifies_on_separate_turn(tmp_path):
    responses = iter([
        '```python\nfile_write_safe("mathutil.py", "def add(a, b): return a + b\\n")\n```',
        '```python\nrun_python_code("from mathutil import add; assert add(2, 3) == 5")\n```',
        '```python\nFINAL("Passed")\n```',
    ])

    def chat(messages, seed):
        assert seed == 20261229
        if len(messages) == 6:
            assert '"returncode": 0' in messages[-1]["content"]
        return next(responses)

    row = runner.run_trajectory(runner.load_tasks()[0], 1, tmp_path / "scratch", tmp_path, chat)
    assert row["verifier_pass"]
    assert row["turns"] == 3
    assert row["touched_files"] == ["mathutil.py"]
    trace = [json.loads(line) for line in (tmp_path / row["trace_path"]).read_text().splitlines()]
    assert trace[0]["calls_file_write_safe"]
    assert trace[1]["calls_run_python_code"]
    assert trace[2]["has_final"]
    assert runner.measure(tmp_path, [row])["class_counts"] == {"a": 0, "b": 1, "c": 0, "d": 0}


def test_combined_write_and_final_does_not_apply(tmp_path):
    def chat(messages, seed):
        return '```python\nfile_write_safe("mathutil.py", "oops")\nFINAL("done")\n```'

    row = runner.run_trajectory(runner.load_tasks()[0], 0, tmp_path / "scratch", tmp_path, chat)
    assert row["turns"] == 8
    assert row["answer_preview"] == "[Max turns (8) reached]"
    assert not row["touched_files"]
    assert not row["verifier_pass"]
