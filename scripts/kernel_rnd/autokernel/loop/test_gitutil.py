"""C1-12: one git wrapper; ambient GIT_DIR must not redirect it."""
from __future__ import annotations

import subprocess

import pytest

from . import gitutil


def _repo(path, msg):
    path.mkdir()
    for cmd in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                                  "--allow-empty", "-m", msg]):
        subprocess.run(["git", "-C", str(path), *cmd], check=True, capture_output=True)
    return gitutil.git_out(path, "rev-parse", "HEAD")


def test_ambient_git_dir_is_scrubbed(tmp_path, monkeypatch):
    mine = _repo(tmp_path / "mine", "a")
    other = _repo(tmp_path / "other", "b")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    assert gitutil.git_out(tmp_path / "mine", "rev-parse", "HEAD") == mine != other


def test_check_raises_with_stderr_and_check_false_returns(tmp_path):
    _repo(tmp_path / "r", "a")
    with pytest.raises(RuntimeError, match="rev-parse"):
        gitutil.git(tmp_path / "r", "rev-parse", "--verify", "nope")
    assert gitutil.git(tmp_path / "r", "rev-parse", "--verify", "nope", check=False).returncode != 0


def test_env_override_does_not_mutate_os_environ(monkeypatch):
    monkeypatch.setenv("GIT_INDEX_FILE", "x")
    env = gitutil.git_env({"FOO": "1"})
    assert "GIT_INDEX_FILE" not in env and env["FOO"] == "1"
    import os
    assert os.environ["GIT_INDEX_FILE"] == "x"


def test_wrappers_delegate_to_gitutil(tmp_path, monkeypatch):
    from . import champion, run, seed_bundle
    mine = _repo(tmp_path / "mine", "a")
    _repo(tmp_path / "other", "b")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    assert run._git(tmp_path / "mine", "rev-parse", "HEAD") == mine
    assert seed_bundle._git(tmp_path / "mine", "rev-parse", "HEAD") == mine
    assert champion._git(tmp_path / "mine", "rev-parse", "HEAD").stdout.strip() == mine
    with pytest.raises(subprocess.CalledProcessError):
        seed_bundle._git(tmp_path / "mine", "rev-parse", "--verify", "nope")


def test_tests_do_not_grow_run_py_source_reads():
    """C1-03: new tests must call run behaviourally, not grep run.py's source."""
    from pathlib import Path
    here = Path(__file__).parent
    baseline = 56  # measured at HEAD 2026-12-01 (audit said 41); ratchet DOWN as closures become methods
    n = sum(p.read_text(encoding="utf-8").count('"run.py").read_text')
            for p in here.glob("test_*.py") if p.name != Path(__file__).name)
    assert n <= baseline, f"{n} run.py source reads in tests (baseline {baseline}); write a behavioural test"
