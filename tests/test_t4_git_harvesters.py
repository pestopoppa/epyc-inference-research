"""Tests for scripts/benchmark/t4_live_work/git_harvesters.py on a synthetic repo."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark.t4_live_work import git_harvesters as gh  # noqa: E402
from scripts.benchmark.t4_live_work.oracles import evaluate_task, validate_gold_3x  # noqa: E402
from scripts.benchmark.t4_live_work.schema import CUTOFF_DATE, validate_task  # noqa: E402

NEW = "2026-12-01T12:00:00+00:00"
OLD = "2026-10-01T12:00:00+00:00"


def _run(repo, date, *args):
    env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date, "GIT_AUTHOR_NAME": "t",
           "GIT_AUTHOR_EMAIL": "t@x.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin"}
    subprocess.run(["git", "-C", str(repo), *args], check=True, env=env, capture_output=True)


def _commit(repo, date, msg, files):
    for p, body in files.items():
        f = repo / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
    _run(repo, date, "add", "-A")
    _run(repo, date, "commit", "-q", "-m", msg)


def _mod(n, guard=True):
    g = "    if x is None:\n        return 0\n" if guard else ""
    return f"def f{n}(x):\n{g}    return x + {n}\n\n\nclass K{n}:\n    pass\n"


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "epyc-inference-research"
    r.mkdir()
    _run(r, OLD, "init", "-q")
    base = {f"scripts/pkg/m{i}.py": _mod(i, guard=False) for i in range(1, 6)}
    _commit(r, OLD, "chore: base", base)
    # old fix (pre-cutoff, must be excluded)
    _commit(r, OLD, "fix(old): early guard", {"scripts/pkg/m1.py": _mod(1)})
    _commit(r, NEW, "fix(m2): add none guard to f2",
            {"scripts/pkg/m2.py": _mod(2),
             "tests/test_m2.py": '"""m2 tests."""\nfrom scripts.pkg.m2 import f2\n\n\n'
             "def test_none():\n    assert f2(None) == 0\n"})
    _commit(r, NEW, "fix(m3): guard f3", {"scripts/pkg/m3.py": _mod(3)})
    _commit(r, NEW, "fix(m4): guard f4", {"scripts/pkg/m4.py": _mod(4)})
    _commit(r, NEW, "feat(m5): guard f5", {"scripts/pkg/m5.py": _mod(5)})
    _commit(r, NEW, "refactor: tweak m1 and m5",
            {"scripts/pkg/m1.py": _mod(1) + "\n\nX = 1\n",
             "scripts/pkg/m5.py": _mod(5) + "\n\nY = 2\n"})
    _commit(r, NEW, "docs: m1 note", {"scripts/pkg/m1.py": _mod(1) + "\n\nX = 1\n# note\n"})
    return r


def _all_ok(tasks):
    assert tasks
    for t in tasks:
        assert validate_task(t) == []
        assert t["provenance"]["source_date"] >= CUTOFF_DATE
        assert evaluate_task(t, t["gold_answer"])["passed"] is True


def test_pinned_bugfix(repo):
    tasks = gh.harvest_pinned_bugfix([repo])
    assert len(tasks) == 1
    t = tasks[0]
    _all_ok(tasks)
    assert t["requires_worktree"] and t["difficulty"] == "frontdoor"
    assert t["provenance"]["fix_sha"] not in t["prompt"]
    assert "+    if x is None" not in t["prompt"]
    assert validate_gold_3x(t)["valid"] is True


def test_diff_review_mix(repo):
    tasks = gh.harvest_diff_review([repo], limit=5)
    _all_ok(tasks)
    verdicts = [t["oracle"]["expected_verdict"] for t in tasks]
    assert verdicts.count("DEFECT") == 3 and verdicts.count("CLEAN") == 2
    defect = next(t for t in tasks if t["oracle"]["expected_verdict"] == "DEFECT")
    assert "-    if x is None" in defect["prompt"]  # reversed diff removes the guard


def test_codebase_audit(repo):
    tasks = gh.harvest_codebase_audit([repo])
    _all_ok(tasks)
    items = tasks[0]["oracle"]["expected_items"]
    assert "scripts/pkg/m1.py" in items and "scripts/pkg/m5.py" in items
    assert len(tasks[0]["context"]["files"]) >= 5


def test_cutoff_excludes_old(repo):
    old = _git_sha(repo, "fix(old)")
    for fn in (gh.harvest_pinned_bugfix, gh.harvest_diff_review, gh.harvest_codebase_audit):
        for t in fn([repo]):
            assert t["provenance"]["fix_sha"] != old
    shas = {s for _, s, *_ in gh._commits([repo], "2000-01-01")}
    assert old not in shas  # cutoff is clamped to CUTOFF_DATE


def _git_sha(repo, prefix):
    out = subprocess.run(["git", "-C", str(repo), "log", "--format=%H %s"], check=True,
                         capture_output=True, text=True).stdout
    return next(ln.split()[0] for ln in out.splitlines() if prefix in ln)


def test_scope_guard(repo, tmp_path):
    bad = tmp_path / "other-repo"
    repo.rename(bad)
    assert not gh.is_epyc_repo(bad)
    assert gh.harvest_diff_review([bad]) == []
    assert gh.harvest_codebase_audit([bad]) == []
    assert gh.harvest_pinned_bugfix([bad]) == []
    assert gh.is_epyc_repo(Path("/mnt/raid0/llm/epyc-orchestrator"))


def test_audit_prompt_parent_path_clarified(repo):
    t = gh.harvest_codebase_audit([repo])
    if t:
        assert "automatically includes its parent 'path'" in t[0]["prompt"]


def test_audit_body_chars_uniform():
    assert gh._AUDIT_BODY_CHARS == 12_000
