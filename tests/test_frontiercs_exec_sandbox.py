"""Tests for the EV-9 FrontierCS execution and receipt protocol."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import frontiercs_exec_sandbox as sandbox  # noqa: E402

SCRIPT = REPO_ROOT / "scripts/benchmark/frontiercs_exec_sandbox.py"
PROBLEM = {
    "problem_id": "increment",
    "test_cases": [{"args": [1], "expected": 2}, {"args": [3], "expected": 4}],
}


def statuses(receipt):
    return [case["status"] for case in receipt["case_details"]]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def solve(n): return n + 1", sandbox.PASS),
        ("def solve(n): return n", sandbox.WRONG_ANSWER),
        ("def solve(n): raise ValueError(n)", sandbox.MLE_OR_RUNTIME_ERROR),
        ("def solve(n): return bytearray(1024**3)", sandbox.MLE_OR_RUNTIME_ERROR),
        ("def solve(", sandbox.COMPILE_ERROR),
        ("return 2", sandbox.COMPILE_ERROR),
        ("", sandbox.COMPILE_ERROR),
    ],
)
def test_function_verdicts(source, expected):
    receipt = sandbox.evaluate_candidate_in_sandbox(PROBLEM, source)
    assert statuses(receipt) == [expected, expected]
    assert receipt["score"] == (1.0 if expected == sandbox.PASS else 0.0)
    assert not receipt["infra_error"]


def test_stdout_file_size_cap():
    problem = {"problem_id": "output_limit", "test_cases": [{"input": "", "expected": ""}]}
    result = sandbox.evaluate_candidate_in_sandbox(problem, "print('x' * (2 * 1024**2))")
    assert statuses(result) == [sandbox.MLE_OR_RUNTIME_ERROR]
    assert not result["infra_error"]


def test_timeout_continues_to_next_case(monkeypatch):
    killpg = sandbox.os.killpg
    killed = []

    def record_kill(pgid, sig):
        killpg(pgid, sig)
        killed.append((pgid, sig))

    monkeypatch.setattr(sandbox.os, "killpg", record_kill)
    source = "def solve(n):\n while n == 1: pass\n return n + 1"
    result = sandbox.evaluate_candidate_in_sandbox(PROBLEM, source, timeout_sec=0.5)
    assert statuses(result) == [sandbox.TLE, sandbox.PASS]
    assert result["score"] == 0.5
    assert 400 <= result["case_details"][0]["elapsed_ms"] < 3000
    assert not result["infra_error"]
    assert len(killed) == 1
    pgid, sig = killed[0]
    assert sig == sandbox.signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        killpg(pgid, 0)


@pytest.mark.parametrize(
    "statement",
    [
        "import socket as s",
        "from urllib import request",
        "from http import client as c",
        "import http.client",
        "from http import *",
        "import requests",
        "if False: import subprocess",
    ],
)
def test_restricted_imports_fail_closed(statement):
    result = sandbox.evaluate_candidate_in_sandbox(
        PROBLEM, f"{statement}\ndef solve(n): return n + 1",
    )
    assert statuses(result) == [sandbox.SANDBOX_VIOLATION] * 2
    assert result["elapsed_ms"] == 0


def test_import_exemption_keeps_os_network_guard():
    problem = {**PROBLEM, "allowed_imports": ["socket"]}
    result = sandbox.evaluate_candidate_in_sandbox(
        problem, "import socket\ndef solve(n): return n + 1",
    )
    assert statuses(result) == [sandbox.PASS] * 2
    result = sandbox.evaluate_candidate_in_sandbox(
        problem, "import socket\ndef solve(n): socket.socket(); return n + 1",
    )
    assert statuses(result) == [sandbox.SANDBOX_VIOLATION] * 2
    assert not result["infra_error"]


def test_worker_environment_and_filesystem(monkeypatch, tmp_path):
    monkeypatch.setenv("FRONTIERCS_TEST_SECRET", "secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://example.invalid")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    source = f"""
import os

def solve(n):
    assert "FRONTIERCS_TEST_SECRET" not in os.environ
    assert "HTTPS_PROXY" not in os.environ
    assert os.environ["no_proxy"] == "*"
    try:
        open({str(outside)!r}).read()
    except PermissionError:
        return n + 1
    raise AssertionError("read outside sandbox")
"""
    assert statuses(sandbox.evaluate_candidate_in_sandbox(PROBLEM, source)) == [sandbox.PASS] * 2


@pytest.mark.parametrize(
    ("comparator", "expected_output", "verdict"),
    [
        ("exact", "1.001  2\n", sandbox.WRONG_ANSWER),
        ("whitespace", "1.001  \t2", sandbox.PASS),
        ("float", "1 2.001\n", sandbox.PASS),
        ("float", "1 2.01\n", sandbox.WRONG_ANSWER),
        ("float", "1 inf\n", sandbox.WRONG_ANSWER),
        ("float", "1\n", sandbox.WRONG_ANSWER),
    ],
)
def test_stdin_comparators(comparator, expected_output, verdict):
    problem = {
        "problem_id": "stdin", "comparator": comparator, "abs_tol": 0.002, "rel_tol": 0,
        "test_cases": [{"input": "1.001 2\n", "expected": expected_output}],
    }
    result = sandbox.evaluate_candidate_in_sandbox(problem, "print(input())")
    assert statuses(result) == [verdict]


def test_full_denominator_receipts_and_sha256(monkeypatch):
    partial = "def solve(n): return 2"
    source = "def solve(n): return n + 1"
    first = sandbox.evaluate_candidate_in_sandbox(PROBLEM, partial)
    reordered = dict(reversed(list(PROBLEM.items())))
    repeated = sandbox.evaluate_candidate_in_sandbox(reordered, partial)
    full = sandbox.evaluate_candidate_in_sandbox(PROBLEM, source)
    rejected = sandbox.evaluate_candidate_in_sandbox(PROBLEM, "import subprocess")
    assert first["score"] == 0.5
    assert first["submission_sha256"] == hashlib.sha256(partial.encode()).hexdigest()
    assert first["manifest_sha256"] == repeated["manifest_sha256"]
    assert full["manifest_sha256"] == first["manifest_sha256"]
    assert [
        case["input_sha256"] for case in first["case_details"]
    ] == [hashlib.sha256(raw).hexdigest() for raw in (b"[1]", b"[3]")]

    def unavailable(*args, **kwargs):
        raise OSError("worker unavailable")

    monkeypatch.setattr(sandbox.subprocess, "Popen", unavailable)
    infra = sandbox.evaluate_candidate_in_sandbox(PROBLEM, source)
    receipts = [first, full, rejected, infra]
    report = {**sandbox.aggregate_results(receipts), "results": receipts}
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["protocol_id"] == "epyc.ev9.frontiercs_exec_sandbox.v1"
    assert report["total_submissions"] == 4
    assert report["mean_score"] == 0.375
    assert report["pass_at_1"] == 0.25
    assert report["infra_error_rate"] == 0.25
    assert report["error_class_breakdown"] == {
        "WRONG_ANSWER": 1, "TLE": 0, "MLE_OR_RUNTIME_ERROR": 2,
        "COMPILE_ERROR": 0, "SANDBOX_VIOLATION": 2,
    }


def test_cli_self_test():
    proc = subprocess.run([str(SCRIPT), "--self-test"], capture_output=True, check=True, timeout=10)
    report = json.loads(proc.stdout)
    assert report["ok"]
    assert set(report["observed"]) == set(sandbox.VERDICTS)
    assert report["infra_error_rate"] == 0.0


def test_cli_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    raw = json.dumps({
        "submissions": [{"problem": PROBLEM, "source": "def solve(n): return n + 1"}],
    }).encode()
    path.write_bytes(raw)
    proc = subprocess.run(
        [str(SCRIPT), "--manifest", str(path)], capture_output=True, check=True, timeout=10,
    )
    report = json.loads(proc.stdout)
    assert report["manifest_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["mean_score"] == report["pass_at_1"] == 1.0
