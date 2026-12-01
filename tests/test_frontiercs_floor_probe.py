"""Unit tests for EV-9 FrontierCS 10-Problem Floor Probe Harness."""

from __future__ import annotations

import ast
import http.server
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import frontiercs_floor_probe as fcs  # noqa: E402


def test_protocol_contract_and_builtin_suite_pins() -> None:
    assert fcs.PROTOCOL_ID == "epyc.ev9.frontiercs_floor_probe.v1"
    assert fcs.DEFAULT_SEED == 42
    assert fcs.DEFAULT_TEMPERATURE == 0.0
    assert fcs.DEFAULT_REPEATS == 1
    assert fcs.RANKING_PERMITTED is False

    problems = fcs.build_builtin_floor_probe_problems()
    assert len(problems) == 10
    assert len({p.problem_id for p in problems}) == 10
    for prob in problems:
        assert prob.reference_solution is not None
        res = fcs.evaluate_candidate_in_sandbox(prob, prob.reference_solution, timeout_sec=5.0)
        assert res.score == 1.0, (prob.problem_id, res)
        assert res.status == "ok", (prob.problem_id, res)


def test_coordinator_contains_no_unsafe_eval_or_exec() -> None:
    source_path = REPO_ROOT / "scripts" / "benchmark" / "frontiercs_floor_probe.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    bad_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                bad_calls.append(f"{node.func.id}:{node.lineno}")
    assert bad_calls == []


def test_extract_python_code_from_markdown_fences() -> None:
    raw = (
        "Here is an explanation.\n"
        "```python\n"
        "def helper():\n"
        "    return 1\n"
        "```\n"
        "Final solution:\n"
        "```python\n"
        "def solve(x):\n"
        "    return x + 1\n"
        "```\n"
    )
    assert fcs.extract_python_code(raw) == "def solve(x):\n    return x + 1"


def test_sandbox_timeout_partial_error_and_env_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPYC_SECRET_CANARY", "must_not_leak")
    prob = fcs.FloorProbeProblem(
        problem_id="sandbox_probe",
        title="Sandbox Probe",
        category="test",
        prompt="return x * 2",
        test_cases=(
            {"args": [2], "expected": 4, "label": "c1"},
            {"args": [5], "expected": 10, "label": "c2"},
            {"args": [7], "expected": 14, "label": "c3"},
            {"args": [9], "expected": 18, "label": "c4"},
        ),
    )

    # 1. Timeout enforcement
    res_timeout = fcs.evaluate_candidate_in_sandbox(
        prob,
        "def solve(x):\n    while True:\n        pass\n",
        timeout_sec=0.35,
    )
    assert res_timeout.status == "timeout"
    assert res_timeout.score == 0.0

    # 2. Partial credit (2/4)
    res_partial = fcs.evaluate_candidate_in_sandbox(
        prob,
        "def solve(x):\n    return x * 2 if x <= 5 else 0\n",
        timeout_sec=2.0,
    )
    assert res_partial.passed_cases == 2
    assert res_partial.total_cases == 4
    assert res_partial.score == 0.5
    assert res_partial.status == "partial"

    # 3. Syntax error
    res_syn = fcs.evaluate_candidate_in_sandbox(prob, "def solve(x):\n    return (\n", timeout_sec=2.0)
    assert res_syn.status == "syntax_error"
    assert res_syn.score == 0.0

    # 4. Env isolation: candidate fails if it tries to read parent secret env var
    res_iso = fcs.evaluate_candidate_in_sandbox(
        prob,
        "import os\ndef solve(x):\n    assert 'EPYC_SECRET_CANARY' not in os.environ\n    return x * 2\n",
        timeout_sec=2.0,
    )
    assert res_iso.score == 1.0
    assert res_iso.status == "ok"


def test_floor_decision_thresholds_and_edge_cases() -> None:
    # >= 0.10 and >= 2 nonzero problems -> FLOOR_PASS_DISCRIMINATIVE
    dec, _ = fcs.classify_floor_decision(
        0.10, 2, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec == fcs.DECISION_PASS_DISCRIMINATIVE

    dec_hi, _ = fcs.classify_floor_decision(
        0.35, 4, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec_hi == fcs.DECISION_PASS_DISCRIMINATIVE

    # <= 0.05 clean -> FLOOR_FAIL_NEAR_ZERO
    dec_zero, _ = fcs.classify_floor_decision(
        0.0, 0, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec_zero == fcs.DECISION_FAIL_NEAR_ZERO

    dec_floor, _ = fcs.classify_floor_decision(
        0.05, 1, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec_floor == fcs.DECISION_FAIL_NEAR_ZERO

    # Intermediate band (0.05, 0.10) -> INCONCLUSIVE
    dec_mid, _ = fcs.classify_floor_decision(
        0.08, 2, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec_mid == fcs.DECISION_INCONCLUSIVE

    # >= 0.10 concentrated in only 1 problem -> INCONCLUSIVE
    dec_single, _ = fcs.classify_floor_decision(
        0.10, 1, evaluated_problems=10, expected_problems=10, infra_errors=0
    )
    assert dec_single == fcs.DECISION_INCONCLUSIVE

    # Infra errors degrading run -> INCONCLUSIVE (never mislabeled FLOOR_FAIL_NEAR_ZERO)
    dec_infra, reason_infra = fcs.classify_floor_decision(
        0.0, 0, evaluated_problems=10, expected_problems=10, infra_errors=10
    )
    assert dec_infra == fcs.DECISION_INCONCLUSIVE
    assert reason_infra == "infra_errors_degraded_run"


def test_wilson_ci_histogram_and_repeat_variance() -> None:
    ci = fcs.wilson_ci_95(2.0, 10)
    assert ci.n == 10
    assert ci.estimate == 0.2
    assert 0.0 < ci.lower < ci.estimate < ci.upper < 1.0

    hist = fcs.compute_score_histogram([0.0, 0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    assert hist["total_problems"] == 7
    assert sum(hist["bins"].values()) == 7
    assert hist["bins"]["0.0"] == 2
    assert hist["bins"]["1.0"] == 1

    problems = fcs.build_builtin_floor_probe_problems()[:4]
    records: list[fcs.ProblemRepeatRecord] = []
    # Repeat 0: 2 solved (mean 0.5), Repeat 1: 1 solved (mean 0.25)
    for rep, scores in [(0, [1.0, 1.0, 0.0, 0.0]), (1, [1.0, 0.0, 0.0, 0.0])]:
        for prob, sc in zip(problems, scores):
            records.append(
                fcs.ProblemRepeatRecord(
                    protocol_id=fcs.PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=42 + rep,
                    temperature=0.0,
                    model="test-arm",
                    source_mode="replay_jsonl",
                    score=sc,
                    passed_cases=int(sc * 4),
                    total_cases=4,
                    status="ok" if sc == 1.0 else "wrong_answer",
                    infra_error=False,
                    inference_wall_ms=10.0,
                    eval_wall_ms=5.0,
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    extracted_code_sha256="abc",
                )
            )
    summary = fcs.summarize_probe_run(
        problems,
        records,
        seed=42,
        temperature=0.0,
        repeats=2,
        model="test-arm",
        mode="replay_jsonl",
        suite_source="test",
        probe_wall_ms=100.0,
    )
    rv = summary["repeat_variance"]
    assert rv["repeats"] == 2
    assert rv["per_repeat_mean_scores"] == [0.5, 0.25]
    assert rv["repeat_spread"] == 0.25
    assert rv["repeat_std"] > 0.0
    assert rv["within_problem_variance_mean"] > 0.0


def test_load_dataset_dir_jsonl_and_subdirs_and_fail_closed(tmp_path: Path) -> None:
    # 1. Fail-closed on missing directory
    with pytest.raises(fcs.DatasetLoadError):
        fcs.load_dataset_dir(tmp_path / "nonexistent")

    # 2. JSONL directory with >10 items deterministically capped to 10
    ds_jsonl = tmp_path / "ds_jsonl"
    ds_jsonl.mkdir()
    lines = []
    for i in range(15):
        lines.append(
            json.dumps(
                {
                    "problem_id": f"p_{i:02d}",
                    "prompt": f"Return x + {i}",
                    "test_cases": [{"args": [1], "expected": 1 + i}],
                }
            )
        )
    (ds_jsonl / "problems.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded_a = fcs.load_dataset_dir(ds_jsonl, seed=42, max_problems=10)
    loaded_b = fcs.load_dataset_dir(ds_jsonl, seed=42, max_problems=10)
    assert len(loaded_a) == 10
    assert [p.problem_id for p in loaded_a] == [p.problem_id for p in loaded_b]

    # 3. Subdirectory layout with custom evaluator.py
    ds_sub = tmp_path / "ds_sub"
    pdir = ds_sub / "custom_01"
    pdir.mkdir(parents=True)
    (pdir / "statement.md").write_text("Return 7.", encoding="utf-8")
    (pdir / "evaluator.py").write_text(
        "import importlib.util, json, sys\n"
        "spec = importlib.util.spec_from_file_location('c', sys.argv[1])\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "ok = (m.solve() == 7)\n"
        "print(json.dumps({'score': 1.0 if ok else 0.0, 'passed': int(ok), 'total': 1}))\n",
        encoding="utf-8",
    )
    sub_probs = fcs.load_dataset_dir(ds_sub, seed=42, max_problems=10)
    assert len(sub_probs) == 1
    eval_res = fcs.evaluate_candidate_in_sandbox(sub_probs[0], "def solve():\n    return 7\n")
    assert eval_res.score == 1.0
    assert eval_res.status == "ok"


def test_live_endpoint_loopback_and_checkpoint_resume(tmp_path: Path) -> None:
    problems = fcs.build_builtin_floor_probe_problems()
    seen_requests: list[dict[str, Any]] = []
    lock = threading.Lock()
    fail_once = {"done": False}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                seen_requests.append(payload)
                user_prompt = payload["messages"][1]["content"]
                # Simulate transient HTTP 500 on first hit for problem 05
                if user_prompt == problems[4].prompt and not fail_once["done"]:
                    fail_once["done"] = True
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error": "transient"}')
                    return

            matched = next(p for p in problems if p.prompt == user_prompt)
            # Only solve first 3 problems cleanly; return wrong stub for the rest
            if matched.problem_id in {
                problems[0].problem_id,
                problems[1].problem_id,
                problems[2].problem_id,
            }:
                code = f"```python\n{matched.reference_solution}\n```"
            else:
                code = "```python\ndef solve(*args):\n    return -999999\n```"

            resp = {
                "id": "chatcmpl-test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": code}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    ckpt = tmp_path / "live_ckpt.jsonl"
    try:
        # First run: 1 transient HTTP 500 on problem 05 -> 9 clean + 1 infra_error
        first = fcs.run_live_endpoint(
            problems,
            f"http://127.0.0.1:{port}",
            seed=42,
            temperature=0.0,
            repeats=1,
            model="qwen3-test-arm",
            suite_source="builtin_floor_probe_10",
            eval_timeout_sec=5.0,
            request_timeout_sec=5.0,
            max_tokens=512,
            checkpoint_jsonl=ckpt,
            resume=True,
        )
        assert len(seen_requests) == 10
        assert all(req["seed"] == 42 and req["temperature"] == 0.0 for req in seen_requests)
        assert first["cost_accounting"]["infra_errors"] == 1
        assert first["cost_accounting"]["resumed_records"] == 0
        assert ckpt.is_file()

        # Second run with resume=True: only the 1 infra-failed problem should be re-queried!
        seen_requests.clear()
        second = fcs.run_live_endpoint(
            problems,
            f"http://127.0.0.1:{port}",
            seed=42,
            temperature=0.0,
            repeats=1,
            model="qwen3-test-arm",
            suite_source="builtin_floor_probe_10",
            eval_timeout_sec=5.0,
            request_timeout_sec=5.0,
            max_tokens=512,
            checkpoint_jsonl=ckpt,
            resume=True,
        )
        assert len(seen_requests) == 1
        assert second["cost_accounting"]["infra_errors"] == 0
        assert second["cost_accounting"]["resumed_records"] == 9
        assert second["nonzero_problems"] == 3
        assert second["mean_score"] == 0.3
        assert second["floor_decision"]["decision"] == fcs.DECISION_PASS_DISCRIMINATIVE
        assert second["floor_decision"]["recommend_exec_sandbox_spend"] is True
        assert second["cost_accounting"]["total_tokens"] == 165 * 10
        assert second["cost_accounting"]["tokens_per_solved_problem"] == 550.0
    finally:
        server.shutdown()
        server.server_close()

    # Incompatible model fails closed on resume
    with pytest.raises(fcs.CheckpointCompatibilityError):
        fcs.load_checkpoint_records(
            ckpt,
            expected_protocol_id=fcs.PROTOCOL_ID,
            expected_model="different-model",
        )


def test_cli_dry_run_and_replay_json_hygiene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_dry = fcs.main(["--dry-run", "--model", "dry-arm"])
    assert rc_dry == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["protocol_id"] == fcs.PROTOCOL_ID
    assert out_dry["dry_run"] is True
    assert out_dry["gpu_or_cpu_inference_executed"] is False
    assert out_dry["n_problems"] == 10
    assert out_dry["seed"] == 42
    assert out_dry["temperature"] == 0.0
    assert out_dry["sandbox_self_check"]["passed"] is True

    # Replay JSONL with all wrong answers -> FLOOR_FAIL_NEAR_ZERO
    problems = fcs.build_builtin_floor_probe_problems()
    replay_path = tmp_path / "replay_zero.jsonl"
    out_path = tmp_path / "summary.json"
    rows = [
        {
            "problem_id": p.problem_id,
            "repeat_index": 0,
            "code": "def solve(*args):\n    return -123456\n",
            "prompt_tokens": 50,
            "completion_tokens": 20,
        }
        for p in problems
    ]
    replay_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc_rep = fcs.main(
        [
            "--replay-jsonl",
            str(replay_path),
            "--model",
            "weak-arm",
            "--output-json",
            str(out_path),
        ]
    )
    assert rc_rep == 0
    stdout_json = json.loads(capsys.readouterr().out)
    file_json = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_json == file_json
    assert stdout_json["protocol_id"] == fcs.PROTOCOL_ID
    assert stdout_json["ranking_permitted"] is False
    assert stdout_json["mean_score"] == 0.0
    assert stdout_json["floor_decision"]["decision"] == fcs.DECISION_FAIL_NEAR_ZERO
    assert stdout_json["floor_decision"]["recommend_exec_sandbox_spend"] is False
    assert stdout_json["cost_accounting"]["tokens_per_solved_problem"] is None
    assert sum(stdout_json["score_histogram"]["bins"].values()) == 10
    assert os.fspath(out_path)
