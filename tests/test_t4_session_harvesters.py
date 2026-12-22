import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark.t4_live_work import session_harvesters as sh  # noqa: E402
from scripts.benchmark.t4_live_work.oracles import evaluate_task  # noqa: E402
from scripts.benchmark.t4_live_work.schema import validate_task  # noqa: E402


def _check(tasks):
    assert tasks
    for t in tasks:
        assert validate_task(t) == []
        assert evaluate_task(t, t["gold_answer"])["passed"] is True
        assert t["provenance"]["source_date"] >= "2026-11-25"


def _tb(extra=""):
    lines = [f"collecting line {i}" for i in range(15)]
    lines += ["Traceback (most recent call last):",
              '  File "src/router/plan.py", line 42, in build_plan',
              "    assert x", "AssertionError: plan must be non-empty " + extra]
    lines += [f"trailing line {i}" for i in range(15)]
    return "\n".join(lines)


def _verbose():
    body = [f"tests/test_mod_{i}.py::test_case_{i} PASSED [{i}%] 0.{i:02d}s" for i in range(120)]
    body.append("== 118 passed, 2 failed in 31.5s ==")
    body.append("commit 3a25f2f3c touched scripts/benchmark/run_all.py exit code 1")
    body.append("throughput: 12.75 tokens")
    return "\n".join(body)


def _jsonl(path, texts, date="2026-12-10"):
    path.write_text("\n".join(json.dumps({"timestamp": f"{date}T01:00:00Z", "output": t})
                              for t in texts))


def test_log_forensics(tmp_path):
    p = tmp_path / "s.jsonl"
    _jsonl(p, [_tb(), _tb(), _tb("twyne leak").replace("plan.py", "x.py")])
    tasks = sh.harvest_log_forensics([str(p)])
    _check(tasks)
    assert len(tasks) == 1  # dedup on (basename, signature); twyne skipped


def test_tool_compaction(tmp_path):
    p = tmp_path / "s.jsonl"
    _jsonl(p, [_verbose()])
    tasks = sh.harvest_tool_compaction([str(p)])
    _check(tasks)
    assert 100 <= tasks[0]["oracle"]["max_tokens"] <= 220


def test_dispatch_scoping(tmp_path):
    p = tmp_path / "2026-12-05-handoff.md"
    p.write_text(
        "# Handoff\n"
        "- ALPHA-TRACK-1 [non-inference] edit `docs/a/*.md` verify `pytest -q tests/test_a.py`\n"
        "- BETA-TRACK-2 [inference] edit `src/b/kernel.py` and `src/b/util.py`\n"
        "- GAMMA-TRACK-3 [non-inference] edit `src/c/**`\n"
        "  Do not touch dirty `src/live_runtime/server.py`\n")
    tasks = sh.harvest_dispatch_scoping([str(p)])
    _check(tasks)
    assert len(tasks[0]["oracle"]["expected_tasks"]) == 3


def test_exclusions(tmp_path):
    p = tmp_path / "old.jsonl"
    _jsonl(p, [_tb(), _verbose()], date="2026-10-01")
    os.utime(p, (time.mktime((2026, 10, 1, 0, 0, 0, 0, 0, 0)),) * 2)
    assert sh.harvest_log_forensics([str(p)]) == []
    assert sh.harvest_tool_compaction([str(p)]) == []
    q = tmp_path / "2026-12-05-h.md"
    q.write_text("- AA-BB-1 [inference] `a/x.py` twyne\n- CC-DD-2 [inference] `b/y.py`\n")
    assert sh.harvest_dispatch_scoping([str(q)]) == []
    r = tmp_path / "2026-10-05-h.md"
    r.write_text("- AA-BB-1 [inference] `a/x.py`\n- CC-DD-2 [inference] `b/y.py`\n")
    assert sh.harvest_dispatch_scoping([str(r)]) == []


def test_dispatch_scoping_prompt_literal_enum(tmp_path):
    p = tmp_path / "2026-12-05-handoff.md"
    p.write_text(
        "# Handoff\n"
        "- ALPHA-TRACK-1 [non-inference] edit `docs/a/*.md` verify `pytest -q tests/test_a.py`\n"
        "- BETA-TRACK-2 [inference] edit `src/b/kernel.py` and `src/b/util.py`\n"
        "- GAMMA-TRACK-3 [non-inference] edit `src/c/**`\n"
        "  Do not touch dirty `src/live_runtime/server.py`\n")
    pr = sh.harvest_dispatch_scoping([str(p)])[0]["prompt"]
    assert '"inference"' in pr and '"non-inference"' in pr and "do NOT use model or role names" in pr
