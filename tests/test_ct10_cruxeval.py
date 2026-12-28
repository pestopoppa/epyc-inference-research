import json
import sys

import pytest

sys.path.insert(0, "/mnt/raid0/llm/tmp/wave7_ct10")
import run_ct10_cruxeval as m

OUT = {"task_type": "output", "code": "def f(x):\n    return x + 1", "input": "2", "output": "3"}
INP = {"task_type": "input", "code": "def f(x, y):\n    return x + y", "input": "", "output": "5"}


@pytest.mark.parametrize("arm", list(m.ARMS))
def test_templates_render(arm):
    path, ctx = m.ARMS[arm]
    s = m.render(path, "hello", **ctx)
    assert "hello" in s and "<|im_start|>" in s


def test_extract_after_think():
    t = "<think>Answer: 99</think>\n```python\nAnswer: 3\n```"
    assert m.extract_for("output", t) == "3"
    assert m.extract_for("output", "x</think>assert f(2) == 3") == "3"
    assert m.extract_for("input", "</think>Answer: f(2, 3)") == "2, 3"


def test_score_output():
    assert m.score(OUT, "3")
    assert not m.score(OUT, "4")
    assert not m.score(OUT, "")


def test_score_input_and_timeout():
    assert m.score(INP, "2, 3")
    assert not m.score(INP, "1, 1")
    loop = {"task_type": "input", "code": "def f(x):\n    while True: pass", "input": "", "output": "1"}
    assert not m.score(loop, "1", timeout=1)


def test_mcnemar():
    assert m.mcnemar([1, 1, 0, 0], [1, 1, 0, 0]) == (0, 0, 1.0)
    a, b, p = m.mcnemar([1] * 10 + [0], [0] * 10 + [0])
    assert (a, b) == (10, 0) and abs(p - 2 / 1024) < 1e-12


def test_gemma_guard():
    with pytest.raises(SystemExit):
        m.guard_gemma("http://x/Gemma-4")
    with pytest.raises(SystemExit):
        m.main(["--url", "http://gemma:8083", "--dry-run"])


def test_dry_run(tmp_path):
    out = tmp_path / "o.json"
    r = m.main(["--dry-run", "--limit", "4", "--out", str(out), "--skip-audit"])
    assert set(r["arms"]) == set(m.ARMS) and r["verdict"].startswith("CT-10 re-check")
    assert json.loads(out.read_text())["n"] == 4


def test_audit_runs():
    a = m.audit()
    assert "trigger_ge30_met" in a
