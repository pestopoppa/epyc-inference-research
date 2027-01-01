"""Tests for the T4 live-work evaluation engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark.t4_live_work import runner  # noqa: E402
from scripts.benchmark.t4_live_work.oracles import evaluate_task, validate_gold_3x  # noqa: E402
from scripts.benchmark.t4_live_work.schema import (  # noqa: E402
    ARCHETYPES,
    compute_manifest,
    has_pii,
    scrub_pii,
    validate_task,
)


def mk(arch, oracle, gold, **kw):
    t = {
        "schema": "t4.live_work.v1", "task_id": f"t4_{arch}_0123abcd", "archetype": arch,
        "difficulty": "coder", "requires_worktree": arch == "pinned_bugfix",
        "provenance": {"source_kind": "git", "source_date": "2026-12-01", "repo": "r",
                       "parent_sha": None, "fix_sha": None, "session_ref": None},
        "prompt": "do the thing", "context": {}, "oracle": oracle, "gold_answer": gold,
    }
    t.update(kw)
    return t


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "a@b.c")
    git(r, "config", "user.name", "t")
    (r / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (r / "check.py").write_text(
        "import sys, os\nfrom calc import add\n"
        "sys.exit(0 if add(2, 3) == 5 and not os.path.exists('.git') else 1)\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "parent")
    parent = subprocess.check_output(["git", "-C", str(r), "rev-parse", "HEAD"], text=True).strip()
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (r / "new_test.py").write_text("import calc\nassert calc.add(1, 1) == 2\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "fix")
    fix = subprocess.check_output(["git", "-C", str(r), "rev-parse", "HEAD"], text=True).strip()
    return r, parent, fix


PATCH = ("--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n"
         "-    return a - b\n+    return a + b\n")


def bugfix_task(repo, **over):
    r, parent, fix = repo
    o = {"repo_path": str(r), "parent_sha": parent, "fix_sha": fix,
         "test_cmd": [sys.executable, "check.py"], "target_files": ["calc.py"], "timeout_s": 30}
    o.update(over)
    return mk("pinned_bugfix", o, PATCH)


# ---- pinned_bugfix
def test_bugfix_gold_3x_and_sandbox_has_no_git(repo):
    t = bugfix_task(repo)
    v = validate_gold_3x(t)
    assert v["valid"] and v["passes"] == 3 and v["details"]["parent_fails"]


def test_bugfix_markdown_wrapped_and_bad_patch(repo):
    t = bugfix_task(repo)
    assert evaluate_task(t, f"Here:\n```diff\n{PATCH}```\n")["passed"]
    bad = PATCH.replace("a + b", "a * b")
    assert not evaluate_task(t, bad)["passed"]
    r = evaluate_task(t, "garbage not a patch")
    assert not r["passed"] and r["details"]["stage"] == "apply"


def test_bugfix_python_fallback_applier(tmp_path):
    from scripts.benchmark.t4_live_work.oracles import _py_apply
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    ok, _ = _py_apply(PATCH, tmp_path)
    assert ok and "a + b" in (tmp_path / "calc.py").read_text()


def test_bugfix_extra_test_from_fix_and_parent_pass_invalid(repo):
    r, parent, fix = repo
    t = bugfix_task(repo, test_cmd=[sys.executable, "new_test.py"],
                    extra_test_files_from_fix=["new_test.py"])
    assert validate_gold_3x(t)["valid"]
    # test that already passes at parent -> invalid regression
    t2 = bugfix_task(repo, test_cmd=[sys.executable, "-c", "pass"])
    v = validate_gold_3x(t2)
    assert not v["valid"] and "parent" in v["details"]["reason"]


# ---- log_forensics
def test_log_forensics():
    o = {"required_files": ["src/server.py"], "required_symbols": ["handle_req"],
         "required_keywords_any_groups": [["timeout", "deadlock"]], "forbidden_keywords": ["rm -rf"]}
    t = mk("log_forensics", o, "x")
    assert evaluate_task(t, "Server.py handle_req hit a TIMEOUT")["passed"]
    assert not evaluate_task(t, "server.py handle_req timeout; run rm -rf /")["passed"]
    r = evaluate_task(t, "server.py handle_req")
    assert not r["passed"] and 0 < r["score"] < 1


# ---- diff_review
DR = {"expected_verdict": "DEFECT", "defect_files": ["a.py"],
      "defect_keywords_any_groups": [["off-by-one", "boundary"]]}


def test_diff_review():
    t = mk("diff_review", DR, "x")
    assert evaluate_task(t, json.dumps({"verdict": "DEFECT", "notes": "a.py off-by-one"}))["passed"]
    assert not evaluate_task(t, "DEFECT in a.py but no detail")["passed"]
    assert not evaluate_task(t, "CLEAN")["passed"]
    assert not evaluate_task(t, "maybe DEFECT or CLEAN")["passed"]


def test_diff_review_negative_control():
    t = mk("diff_review", {"expected_verdict": "CLEAN", "defect_files": [],
                           "defect_keywords_any_groups": []}, "CLEAN")
    assert evaluate_task(t, "Verdict: CLEAN")["passed"]
    assert not evaluate_task(t, '{"verdict": "DEFECT", "files": ["a.py"]}')["passed"]


# ---- dispatch_scoping
DS = {"expected_tasks": ["A", "B"], "forbidden_paths": ["secrets/**"], "require_disjoint": True,
      "expected_tiers": {"A": "non-inference", "B": "inference"}}


def disp(workers):
    return "```json\n" + json.dumps({"workers": workers}) + "\n```"


def test_dispatch_scoping():
    t = mk("dispatch_scoping", DS, "x")
    good = [{"task_id": "A", "files": ["src/a/**"], "tier": "non-inference", "verify_cmd": "pytest a"},
            {"task_id": "B", "files": ["src/b.py"], "tier": "inference", "verify_cmd": "pytest b"}]
    assert evaluate_task(t, disp(good))["passed"]
    assert evaluate_task(t, json.dumps({"assignments": good}))["passed"]
    overlap = [dict(good[0]), dict(good[1], files=["src/a/x.py"])]
    assert not evaluate_task(t, disp(overlap))["passed"]
    glob2 = [dict(good[0], files=["src/*.py"]), dict(good[1], files=["src/b.py"])]
    assert not evaluate_task(t, disp(glob2))["passed"]
    assert not evaluate_task(t, disp([good[0], dict(good[1], files=["secrets/k.txt"])]))["passed"]
    assert not evaluate_task(t, disp([good[0], dict(good[1], tier="non-inference")]))["passed"]
    assert not evaluate_task(t, disp([good[0], dict(good[1], verify_cmd=" ")]))["passed"]
    assert not evaluate_task(t, disp(good[:1]))["passed"]
    assert not evaluate_task(t, "no json")["passed"]


# ---- codebase_audit
def test_codebase_audit():
    o = {"expected_items": ["a.py", "b.py:foo", "c.py", "d.py"], "min_f1": 0.8, "min_recall": 0.75}
    t = mk("codebase_audit", o, "x")
    assert evaluate_task(t, json.dumps({"items": ["./a.py", "b.py:foo", "c.py", "d.py"]}))["passed"]
    assert evaluate_task(t, "- `a.py`\n- `./b.py:foo`\n* c.py\n1. d.py\n")["passed"]
    r = evaluate_task(t, json.dumps({"items": ["a.py", "z.py"]}))
    assert not r["passed"] and r["details"]["extra"] == ["z.py"]
    assert not evaluate_task(t, "nothing")["passed"]


# ---- tool_compaction
def test_tool_compaction():
    o = {"max_tokens": 20, "required_substrings": ["deadbeef", "exit code 2"]}
    t = mk("tool_compaction", o, "x")
    assert evaluate_task(t, "commit deadbeef failed: exit code 2")["passed"]
    assert not evaluate_task(t, "commit DEADBEEF failed: exit code 2")["passed"]
    assert not evaluate_task(t, "deadbeef exit code 2 " + "word " * 50)["passed"]
    t["oracle"]["case_insensitive"] = True
    assert evaluate_task(t, "commit DEADBEEF failed: Exit Code 2")["passed"]


def test_tool_compaction_counts_protected_objects_as_single_units():
    # Mirrors Jan-1 t4_tool_compaction_17233905 (20 words, ~946 chars of verbatim paths/UUIDs/SHAs,
    # miss=0/4, max_tokens=220) plus URL/UUID/SHA protection and verbose prose rejection.
    paths = [
        "/workspace/progress/2026-09/2026-09-15-research-intake-agk.md",
        "/workspace/progress/2026-09/2026-09-07-research-intake-wave.md",
        "/workspace/progress/2026-09/2026-09-14-research-intake.md",
        "/mnt/raid0/llm/views/epyc-root-main/research/deep-dives/intake-20260915/very_long_extra_path_artifact_summary_report.json",
        "/mnt/raid0/llm/views/epyc-root-main/research/deep-dives/intake-20260914/another_very_long_verbatim_path_artifact_report_20260914.json",
        "/mnt/raid0/llm/views/epyc-root-main/research/deep-dives/intake-20260907/third_very_long_verbatim_path_artifact_report_20260907.json",
        "https://github.com/pestopoppa/epyc-inference-research/blob/main/scripts/benchmark/t4_live_work/oracles.py",
        "file:///mnt/raid0/llm/epyc-root/progress/2026-09/2026-09-15-research-intake-agk.md",
        "123e4567-e89b-12d3-a456-426614174000",
        "c5a6242c3dc629621775047dd844ef0b2d8029fb0ef9e99479f0f44986d510b9",
    ]
    concise_answer = "Command exited with code 1 across files: " + " ".join(paths)
    assert len(concise_answer) > 900
    assert len(concise_answer.split()) <= 25

    task = mk(
        "tool_compaction",
        {
            "max_tokens": 220,
            "required_substrings": [
                "exited with code 1",
                "/workspace/progress/2026-09/2026-09-15-research-intake-agk.md",
                "/workspace/progress/2026-09/2026-09-07-research-intake-wave.md",
                "/workspace/progress/2026-09/2026-09-14-research-intake.md",
            ],
        },
        concise_answer,
    )
    res = evaluate_task(task, concise_answer)
    assert res["passed"] is True, res
    assert res["details"]["tokens"] <= 25
    assert res["details"]["raw_tokens"] > 220

    # Exact required_substrings matching must still run on unmodified original text
    missing_path_answer = concise_answer.replace("2026-09-14-research-intake.md", "other.md")
    res_miss = evaluate_task(task, missing_path_answer)
    assert res_miss["passed"] is False
    assert "/workspace/progress/2026-09/2026-09-14-research-intake.md" in res_miss["details"]["missing"]

    # Genuinely verbose prose (> max_tokens) must STILL fail
    verbose_answer = concise_answer + " " + " ".join(f"explanation{i}" for i in range(250))
    res_verbose = evaluate_task(task, verbose_answer)
    assert res_verbose["passed"] is False
    assert res_verbose["details"]["tokens"] > 220


# ---- schema / PII
def test_pii():
    bad = [
        "sk-" + "abcdefgh12345678",
        "ghp_" + "abcdefgh1234",
        "AIza" + "SyABCDEFGH1234",
        "ya29." + "abcdefgh1234",
        "Authorization: " + "Bearer abcdefgh12345",
        "x@" + "example.com",
        "acct " + "1234567" + "890123 here",
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "see /home/alice/x",
    ]
    for s in bad:
        assert has_pii(s), s
        assert not has_pii(scrub_pii(s)), s
    assert not has_pii("/home/node/x sha 3a25f2f3c8efb070c2 12345 ok")


def test_validate_task_and_cutoff():
    t = mk("tool_compaction", {"max_tokens": 5, "required_substrings": []}, "x")
    assert validate_task(t) == []
    t["provenance"]["source_date"] = "2026-11-24"
    assert any("cutoff" in e for e in validate_task(t))
    t["provenance"]["source_date"] = "2026-11-25"
    assert validate_task(t) == []
    t["prompt"] = "mail me@x.org"
    assert any("PII" in e for e in validate_task(t))
    t2 = mk("diff_review", {}, "x", requires_worktree=True)
    assert any("worktree" in e for e in validate_task(t2))
    assert any("missing" in e for e in validate_task({"schema": "t4.live_work.v1"}))
    assert len(ARCHETYPES) == 6


def test_manifest_no_prompt_text(tmp_path):
    t = mk("tool_compaction", {"max_tokens": 5, "required_substrings": []}, "x", prompt="SECRETPROMPT")
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(t) + "\n")
    m = compute_manifest([t], p)
    assert m["n_tasks"] == 1 and m["by_archetype"] == {"tool_compaction": 1}
    assert m["date_range"] == ["2026-12-01", "2026-12-01"] and len(m["jsonl_sha256"]) == 64
    assert "SECRETPROMPT" not in json.dumps(m)


# ---- runner
def test_runner_gold_check(repo, tmp_path):
    tasks = [bugfix_task(repo),
             mk("tool_compaction", {"max_tokens": 20, "required_substrings": ["abc"]}, "abc ok")]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    out = tmp_path / "r.json"
    assert runner.main(["--dataset", str(p), "--gold-check", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["n_ok"] == 2 and rec["all_ok"]
    tasks[1]["gold_answer"] = "nope"
    p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    assert runner.main(["--dataset", str(p), "--gold-check", "--limit", "2"]) == 1


def test_pinned_bugfix_blocks_non_hermetic_test(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    _g("init", "-q")
    _g("config", "user.email", "t@e.local")
    _g("config", "user.name", "t")
    (repo / "tests").mkdir()
    (repo / "tests/test_bad.py").write_text("import os\ndef test_kill():\n    os.kill(1, 0)\n")
    _g("add", ".")
    _g("commit", "-qm", "init")
    sha = _g("rev-parse", "HEAD").stdout.decode().strip()
    oracle = {"repo_path": str(repo), "parent_sha": sha, "test_cmd": ["pytest", "tests/test_bad.py"],
              "target_files": [], "extra_test_files_from_fix": []}
    res = evaluate_task({"archetype": "pinned_bugfix", "oracle": oracle}, "")
    assert res["passed"] is False and res["details"]["stage"] == "safety"


def test_pinning_and_sandbox_environment(monkeypatch):
    from scripts.benchmark.t4_live_work import oracles

    monkeypatch.setattr(oracles.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.delenv("T4_SANDBOX_CORES", raising=False)
    cmd = ["python3", "check.py"]
    assert oracles._wrap_pinned_cmd(cmd) == ["nice", "-n", "19", "taskset", "-c", "20-23", *cmd]
    monkeypatch.setenv("T4_SANDBOX_CORES", "16-19")
    assert oracles._wrap_pinned_cmd(cmd)[5:] == ["16-19", *cmd]
    monkeypatch.setenv("T4_SANDBOX_CORES", "off")
    assert oracles._wrap_pinned_cmd(cmd) == cmd
    monkeypatch.setenv("T4_SANDBOX_CORES", "20-23")
    monkeypatch.setattr(oracles.shutil, "which", lambda name: None)
    assert oracles._wrap_pinned_cmd(cmd) == cmd
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert oracles._sandbox_env()["HIP_VISIBLE_DEVICES"] == "-1"
    assert oracles._sandbox_env()["CUDA_VISIBLE_DEVICES"] == ""


def synthetic_tasks():
    return [mk(arch, {}, "x", task_id=f"t4_{arch}_{i:08x}", prompt=str(i))
            for arch in ARCHETYPES for i in range(30)]


def test_stratified_splits():
    from scripts.benchmark.t4_live_work.schema import assign_split, filter_by_split

    tasks = synthetic_tasks()
    assignments = assign_split(tasks)
    assert assignments == assign_split(list(reversed(tasks)))
    dev = filter_by_split(tasks, "dev")
    holdout = filter_by_split(tasks, "holdout")
    assert len(dev) == 120 and len(holdout) == 60
    assert {t["task_id"] for t in dev}.isdisjoint(t["task_id"] for t in holdout)
    assert {t["task_id"] for t in dev + holdout} == {t["task_id"] for t in tasks}
    for arch in ARCHETYPES:
        assert sum(t["archetype"] == arch for t in dev) == 20
        assert sum(t["archetype"] == arch for t in holdout) == 10
    assert filter_by_split(tasks) == tasks
    with pytest.raises(ValueError):
        filter_by_split(tasks, "invalid")


@pytest.mark.parametrize("split,count", [("dev", 20), ("holdout", 10), ("all", 30)])
def test_runner_split_concurrent_summaries(tmp_path, monkeypatch, split, count):
    from scripts.benchmark.t4_live_work.schema import filter_by_split

    tasks = synthetic_tasks()
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    monkeypatch.setattr(runner, "query_endpoint", lambda endpoint, prompt: prompt)
    monkeypatch.setattr(runner, "evaluate_task", lambda task, answer: {
        "passed": True, "score": 0.5, "reason": "ok"})
    receipt = runner.run(path, gold_check=False, endpoint="mock", limit=None,
                         split=split, concurrency=4)
    selected = filter_by_split(tasks, split)
    assert [row["task_id"] for row in receipt["results"]] == [t["task_id"] for t in selected]
    assert receipt["split"] == split
    assert receipt["per_archetype"] == {
        arch: {"n": count, "passed": count, "mean_score": 0.5, "pass_rate": 1.0}
        for arch in ARCHETYPES}
    assert receipt["split_breakdown"] == {
        name: {"n": n, "passed": n, "mean_score": 0.5 if n else 0.0,
               "pass_rate": 1.0 if n else 0.0}
        for name, n in (("dev", 120 if split in ("dev", "all") else 0),
                        ("holdout", 60 if split in ("holdout", "all") else 0))}


# ---- v1.1 visibility / applier fixes
def test_py_apply_bare_hunk_and_end_patch(tmp_path):
    from scripts.benchmark.t4_live_work.oracles import _extract_patch, _py_apply
    (tmp_path / "m.py").write_text("def foo(x):\n    return x - 1\n\ndef bar():\n    return 0\n")
    raw = ("--- a/m.py\n+++ b/m.py\n@@ -def foo(x):\n def foo(x):\n-    return x - 1\n"
           "+    return x + 1\n*** End Patch\n")
    patch = _extract_patch(raw)
    assert "End Patch" not in patch
    ok, msg = _py_apply(patch, tmp_path)
    assert ok, msg
    assert "x + 1" in (tmp_path / "m.py").read_text()


def test_py_apply_bare_hunk_fails_closed(tmp_path):
    from scripts.benchmark.t4_live_work.oracles import _py_apply
    (tmp_path / "m.py").write_text("a = 1\na = 1\n")
    amb = "--- a/m.py\n+++ b/m.py\n@@\n-a = 1\n+a = 2\n"
    ok, _ = _py_apply(amb, tmp_path)
    assert not ok and (tmp_path / "m.py").read_text() == "a = 1\na = 1\n"
    miss = "--- a/m.py\n+++ b/m.py\n@@\n-zzz\n+a = 2\n"
    assert not _py_apply(miss, tmp_path)[0]


def test_codebase_audit_outline_keeps_late_symbols():
    from scripts.benchmark.t4_live_work.git_harvesters import _outline, hidden_audit_symbols
    body = "".join(f"# pad {i}\n" for i in range(3000)) + "def late_fn(a):\n    '''Doc.'''\n    return a\n"
    assert len(body) > 12_000
    out = _outline("pkg/m.py", body)
    task = {"context": {"files": {"pkg/m.py": out}},
            "oracle": {"expected_items": ["pkg/m.py", "pkg/m.py:late_fn"]}}
    assert hidden_audit_symbols(task) == []
    assert "def late_fn(a)" in out and "# Doc." in out


def test_pinned_bugfix_window_keeps_late_hunk():
    from scripts.benchmark.t4_live_work.git_harvesters import _parent_view, hidden_hunk_lines
    body = "".join(f"x{i} = {i}\n" for i in range(5000))
    assert len(body) > 36_000
    view = _parent_view(body, [(900, 905)])
    assert hidden_hunk_lines(view, [(900, 905)]) == 0
    assert "1: x0 = 0" in view and "905: x904" in view and "4000: " not in view
    assert hidden_hunk_lines(_parent_view(body, []), [(900, 905)]) == 6  # sanity: detector works


def test_pinned_bugfix_skips_greenfield_and_includes_tests(tmp_path, monkeypatch):
    from scripts.benchmark.t4_live_work import git_harvesters as gh
    r = tmp_path / "epyc-x"
    r.mkdir()

    def git(repo, *a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True,
                              capture_output=True, text=True).stdout

    git(r, "init", "-q")
    git(r, "config", "user.email", "a@b.c")
    git(r, "config", "user.name", "t")
    (r / "src").mkdir()
    (r / "tests").mkdir()
    (r / "src" / "old.py").write_text("def f():\n    return 1\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "base")
    base = git(r, "rev-parse", "HEAD").strip()

    def commit(msg, files):
        for p, c in files.items():
            (r / p).write_text(c)
        git(r, "add", "-A")
        git(r, "commit", "-qm", msg)
        return git(r, "rev-parse", "HEAD").strip()

    fix = commit("fix f", {"src/old.py": "def f():\n    return 2\n",
                           "tests/test_old.py": "def test_f():\n    '''f is two.'''\n    pass\n"})
    green = commit("new", {"src/new.py": "def g():\n    return 1\n",
                           "tests/test_new.py": "def test_g():\n    pass\n"})
    monkeypatch.setattr(gh, "_commits", lambda repos, cutoff: iter(
        [(r, fix, base, "2026-12-01", "fix f"), (r, green, fix, "2026-12-02", "new")]))
    monkeypatch.setattr(gh, "_python", lambda repo: sys.executable)
    tasks = gh.harvest_pinned_bugfix([r], limit=10)
    assert [t["provenance"]["fix_sha"] for t in tasks] == [fix]
    ctx = tasks[0]["context"]
    assert ctx["files_at_parent"]["src/old.py"].startswith("1: def f():")
    assert "def test_f" in ctx["targeted_tests"]["tests/test_old.py"]
    assert gh.audit_pinned_bugfix_hunks(tasks[0], r) == 0


# ---- v1.2 fixes
def test_audit_parent_path_symmetric():
    from scripts.benchmark.t4_live_work.oracles import oracle_codebase_audit
    orc = {"expected_items": ["a.py:f", "a.py"], "min_f1": 0.8, "min_recall": 0.75}
    clean = oracle_codebase_audit(orc, {"items": ["a.py:f"]})
    assert clean["passed"] and clean["reason"].startswith("p=1.00 r=1.00")
    halluc = oracle_codebase_audit(orc, {"items": ["a.py:f", "distractor.py:foo"]})
    assert halluc["details"]["precision"] < 1.0 and "distractor.py" in halluc["details"]["extra"]
    two = oracle_codebase_audit({"expected_items": ["a.py:f"]}, {"items": ["a.py:f", "distractor.py:foo"]})
    assert two["details"]["precision"] < 1.0


def test_unclosed_diff_fence_extracts():
    from scripts.benchmark.t4_live_work.oracles import _extract_patch
    p = _extract_patch("fix:\n```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-a\n+b\n")
    assert p.startswith("--- a/x.py") and "+b" in p and "```" not in p
    p2 = _extract_patch("```diff\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n``")
    assert "`" not in p2


def test_py_apply_zero_hunks_fails(tmp_path):
    from scripts.benchmark.t4_live_work.oracles import _py_apply
    (tmp_path / "x.py").write_text("a\n")
    ok, msg = _py_apply("--- a/x.py\n+++ b/x.py\n", tmp_path)
    assert not ok and "no hunks" in msg
    ok, _ = _py_apply("--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-a\n+b\n", tmp_path)
    assert ok and (tmp_path / "x.py").read_text() == "b\n"
