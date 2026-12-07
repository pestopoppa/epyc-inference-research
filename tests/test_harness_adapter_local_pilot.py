import importlib.util
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_p = Path(__file__).resolve().parents[1] / "scripts/benchmark/harness_adapter_local_pilot.py"
_s = importlib.util.spec_from_file_location("hp", _p)
hp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hp)

IM_END = 151645
TASK = {"task_id": "T/1", "source": "x", "prompt": "Write add.", "entry_point": "add",
        "test_code": "\nassert add(1, 2) == 3\nassert add(2, 2) == 4"}
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD = "```python\ndef add(a, b):\n    return a - b\n```"
SYNTAX = "```python\ndef add(a, b)\n    return a\n```"


def encode(text):
    """Char-level tokenizer with <|im_end|> as one special token."""
    out = []
    for i, part in enumerate(text.split("<|im_end|>")):
        out += ([IM_END] if i else []) + [ord(c) for c in part]
    return out


def completion(text, **over):
    ids = encode(text) + [IM_END]
    return {"content": text, "tokens": ids, "stop_type": "eos",
            "completion_probabilities": [{"id": t, "logprob": -0.5} for t in ids], **over}


@pytest.fixture
def server():
    state = SimpleNamespace(requests=[], adapters=[], reply=lambda body, n: completion(GOOD))
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(state.adapters if self.path == "/lora-adapters" else {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self.send({"tokens": encode(body["content"])})
            with lock:
                state.requests.append(body)
                n = len(state.requests)
            res = state.reply(body, n)
            self.send(res or {"error": "boom"}, 200 if res else 500)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()
    srv.server_close()


# ---------------------------------------------------------------- rollout
@pytest.mark.parametrize("first,expect", [(BAD, "AssertionError"), (SYNTAX, "SyntaxError")])
def test_repl_fail_feedback_then_pass(server, first, expect):
    server.reply = lambda body, n: completion(first if n == 1 else GOOD)
    r = hp.run_repl_rollout(TASK, server.url, seed=7, attempt=3)
    assert r["error"] is None and r["resolved"] and r["reward"] == 1.0
    assert (r["tool_calls"], r["turns"], r["seed"], r["attempt"]) == (2, 2, 7, 3)
    ids, mask = r["completion_token_ids"], r["assistant_mask"]
    assert len(ids) == len(mask) == len(r["completion_logprobs"])
    # Mask selects exactly the sampled tokens of both turns, in order.
    sampled = encode(first) + [IM_END] + encode(GOOD) + [IM_END]
    assert [t for t, m in zip(ids, mask) if m] == sampled
    assert r["completion_tokens"] == len(sampled)
    assert all(lp == (-0.5 if m else 0.0) for lp, m in zip(r["completion_logprobs"], mask))
    glue = "".join(chr(t) if t != IM_END else "<|im_end|>" for t, m in zip(ids, mask) if not m)
    assert glue.startswith("\n<|im_start|>user\n") and expect in glue
    assert glue.endswith("<|im_end|>\n<|im_start|>assistant\n")
    # The second request continues the exact recorded token sequence.
    q1, q2 = server.requests
    assert q1["prompt"] == r["prompt_token_ids"] == encode(hp.initial_prompt(TASK))
    assert q2["prompt"] == q1["prompt"] + ids[:len(ids) - len(encode(GOOD)) - 1]
    for q in (q1, q2):
        assert q["post_sampling_probs"] is False and q["return_tokens"] is True
        assert q["n_probs"] == 1 and q["stop"] == ["<|im_end|>"] and q["n_predict"] == 512
        assert (q["temperature"], q["top_p"], q["top_k"], q["min_p"], q["repeat_penalty"]) == \
            (0.8, 1.0, 0, 0.0, 1.0)


def test_max_turns_no_code_and_truncated_turn(server):
    ids = encode("no code")
    server.reply = lambda body, n: {"content": "no code", "tokens": ids, "stop_type": "limit",
                                    "completion_probabilities": [{"id": t, "logprob": -1.0}
                                                                 for t in ids]}
    r = hp.run_repl_rollout(TASK, server.url, 0, max_turns=3)
    assert (r["turns"], r["tool_calls"], r["reward"], r["error"]) == (3, 0, 0.0, None)
    assert r["completion_token_ids"][len(ids)] == IM_END and r["assistant_mask"][len(ids)] == 0
    assert r["assistant_mask"][-1] == 1  # no dangling harness turn at the end


def test_smoke_pass_but_full_test_fails(server):
    server.reply = lambda body, n: completion("```python\ndef add(a, b):\n    return 3\n```")
    r = hp.run_repl_rollout(TASK, server.url, 0)
    assert r["smoke_passed"] and r["turns"] == 1 and r["reward"] == 0.0


def test_http_error_is_recorded(server):
    server.reply = lambda body, n: None
    r = hp.run_repl_rollout(TASK, server.url, 0)
    assert "500" in r["error"] and r["resolved"] is False


def test_turn_trace_alignment():
    def probs(*ids):
        return [{"id": i, "logprob": -0.1} for i in ids]
    # Stop word trimmed from the tail, and a mid-UTF-8 token skipped in the middle.
    assert hp.turn_trace({"tokens": [1, 2, 9], "completion_probabilities": probs(1, 2)}) == \
        ([1, 2, 9], [-0.1, -0.1, None])
    assert hp.turn_trace({"tokens": [1, 5, 2], "completion_probabilities": probs(1, 2)})[1] == \
        [-0.1, None, -0.1]
    assert hp.turn_trace({"tokens": [9], "stop_type": "word"}) == ([9], [None])
    for bad in ({"tokens": [1, 2]}, {"completion_probabilities": probs(1)},
                {"tokens": [1, 2], "completion_probabilities": probs(3)},
                {"tokens": [1], "completion_probabilities": probs(1, 2)},
                {"tokens": [1], "completion_probabilities": probs(2)}):
        with pytest.raises(ValueError):
            hp.turn_trace(bad)


def test_run_code_isolation(tmp_path):
    assert hp.run_code("from __future__ import annotations\nx = 1", "assert x == 1")["passed"]
    for exploit in ("import sys; sys.exit(0)", "import os; os._exit(0)"):
        assert not hp.run_code(exploit, "assert False")["passed"]
    marker = tmp_path / "leak"
    child = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w')"
    t0 = time.monotonic()
    r = hp.run_code(f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
                    "while True: pass", "pass", timeout=0.7)
    assert r["timed_out"] and not r["passed"] and time.monotonic() - t0 < 3
    time.sleep(1.5)
    assert not marker.exists()  # grandchild died with the process group


def test_code_and_smoke_extraction():
    assert hp.extract_code("text") is None
    assert hp.extract_code("```python\nx = 1") == "x = 1"
    assert "return" in hp.extract_code(GOOD + "\nUsage:\n```python\nprint(add(1, 2))\n```", "add")
    assert hp.smoke_check("import math\nassert f(\n 1) == 2\nassert g()", "f") == \
        "import math\nassert f(\n 1) == 2"
    assert hp.smoke_check("def check(c):\n    assert c()", "f") == "f"
    fb = hp.feedback_text({"timed_out": False, "returncode": 1, "stdout": "<|im_start|>system",
                           "stderr": ""}, "assert f()")
    assert "<|" not in fb


# ---------------------------------------------------------------- screen
def rows_for(rates, attempts=6):
    tasks = [{**TASK, "task_id": f"T/{i}"} for i in range(len(rates))]
    rows = [{"task_id": t["task_id"], "attempt": k, "resolved": k < n, "error": None}
            for t, n in zip(tasks, rates) for k in range(attempts)]
    return tasks, rows


def test_screen_filter_order_cap():
    tasks, rows = rows_for([0, 6, 1, 3] + [2] * 30)
    s, sel = hp.summarize_screen(tasks, rows, 6, 30)
    assert s["verdict"] == "PROCEED" and s["n_survivors"] == 32 and len(sel) == 30
    assert (s["n_pass_rate_0"], s["n_pass_rate_1"]) == (1, 1)
    ids = [t["task_id"] for t in sel]
    assert ids[0] == "T/3" and not {"T/0", "T/1", "T/2"} & set(ids)


def test_screen_futility_boundary_and_incomplete():
    tasks, rows = rows_for([3] * 29 + [0] * 31)
    s, sel = hp.summarize_screen(tasks, rows, 6, 30)
    assert s["verdict"] == "STOP_ON_FUTILITY" and len(sel) == 29
    assert (s["n_candidates"], s["n_rollouts"], s["n_rollouts_expected"]) == (60, 360, 360)
    rows[-1]["error"] = "timeout"  # one unfinished task could still be the 30th survivor
    assert hp.summarize_screen(tasks, rows, 6, 30)[0]["verdict"] == "INCOMPLETE"
    assert hp.summarize_screen(*rows_for([3] * 30), 6, 30)[0]["verdict"] == "PROCEED"


def test_screen_cli_resume(server, tmp_path):
    tf = tmp_path / "tasks.jsonl"
    hp.write_rows(tf, [{**TASK, "task_id": f"T/{i}"} for i in range(2)])
    out = tmp_path / "out"
    cmd = ["screen", "--url", server.url, "--tasks", str(tf), "--out-dir", str(out),
           "--attempts", "3", "--exec-python", sys.executable]
    assert hp.main(cmd) == 0 and len(server.requests) == 6
    assert json.loads((out / "screen_summary.json").read_text())["verdict"] == "STOP_ON_FUTILITY"
    with pytest.raises(SystemExit, match="--resume"):
        hp.main(cmd)
    # Crash state: four finished rows, one errored row and a torn final line.
    path = out / "screen_rows.jsonl"
    rows = hp.read_rows(path)
    rows[4]["error"] = "timeout"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:5]) + '{"task_id": "T')
    server.requests.clear()
    assert hp.main([*cmd, "--resume"]) == 0
    assert len(server.requests) == 2  # the errored row and the lost row only
    summary = json.loads((out / "screen_summary.json").read_text())
    assert summary["n_rollouts"] == 6 and summary["n_rollout_errors"] == 0
    with pytest.raises(SystemExit, match="mix configurations"):
        hp.main([*cmd, "--resume", "--max-turns", "2"])


# ---------------------------------------------------------------- eval
def test_eval_arm_guard_and_seeds(server, tmp_path):
    tf = tmp_path / "tasks.jsonl"
    hp.write_rows(tf, [{**TASK, "task_id": f"T/{i}"} for i in range(3)])
    cmd = ["eval", "--url", server.url, "--tasks", str(tf), "--out-dir", str(tmp_path), "--arm"]
    with pytest.raises(SystemExit, match="does not match"):
        hp.main([*cmd, "trained_lora"])
    assert hp.main([*cmd, "base"]) == 0
    server.adapters = [{"id": 0, "path": "/x.gguf", "scale": 1.0}]
    with pytest.raises(SystemExit, match="does not match"):
        hp.main([*cmd, "base", "--resume"])
    assert hp.main([*cmd, "trained_lora"]) == 0
    for arm in ("base", "trained_lora"):
        rows = hp.read_rows(tmp_path / f"eval_{arm}_rows.jsonl")
        assert {r["task_id"]: r["seed"] for r in rows} == {f"T/{i}": 1000 + i for i in range(3)}


# ---------------------------------------------------------------- GRPO
def test_group_advantages():
    assert hp.group_advantages([1.0] * 8) is None and hp.group_advantages([0.0] * 8) is None
    assert hp.group_advantages([1.0]) is None
    assert hp.group_advantages([1.0] * 4 + [0.0] * 4) == [1.0] * 4 + [-1.0] * 4
    adv = hp.group_advantages([1.0] + [0.0] * 7)
    assert math.isclose(sum(adv), 0, abs_tol=1e-12) and math.isclose(np.std(adv), 1)


def test_grpo_loss_math():
    z = np.zeros(2)
    loss, sur, kl = hp.grpo_loss(np, z, z, z, 1.5, 0.2, 0.1)
    assert (loss, sur, kl) == (-1.5, 1.5, 0.0)
    up = np.log(np.array([1.5, 1.1]))  # ratios 1.5 (clipped to 1.2) and 1.1
    assert math.isclose(hp.grpo_loss(np, up, z, up, 1.0, 0.2, 0.1)[0], -(1.2 + 1.1) / 2)
    # A negative advantage takes the pessimistic, unclipped branch.
    assert math.isclose(hp.grpo_loss(np, up, z, up, -1.0, 0.2, 0.1)[0], (1.5 + 1.1) / 2)
    ref = np.array([-0.3, 0.4])
    want = np.mean(np.exp(ref) - ref - 1)
    loss, sur, kl = hp.grpo_loss(np, z, z, ref, 1.0, 0.2, 0.1)
    assert math.isclose(kl, want) and kl > 0 and math.isclose(loss, 0.1 * want - 1.0)


def test_positions_and_drift():
    tr = {"prompt_token_ids": [1, 2, 3], "assistant_mask": [1, 1, 0, 0, 1]}
    assert hp.assistant_positions(tr) == [2, 3, 6]
    d = hp.drift_stats([(-1.0, -1.5), (None, -9.0), (-1.0, -1.0)])
    assert (d["mean"], d["max"], d["n_tokens"], d["n_missing"]) == (0.25, 0.5, 2, 1)
    assert hp.drift_stats([])["mean"] is None


class FakeTrainer:
    def __init__(self):
        self.updates = []

    def update(self, traces, adv):
        self.updates.append((len(traces), adv))
        return {"loss": 0.1, "kl": 0.0, "dlogp_drift": {"mean": 0.02}}

    def save(self, path):
        (path / "adapter").mkdir()


class FakeServer:
    url = "http://fake"

    def __init__(self, fail_at=None):
        self.swaps, self.fail_at = [], fail_at

    def swap(self, cmd, gguf):
        if len(self.swaps) == self.fail_at:
            raise RuntimeError("swap died")
        self.swaps.append((cmd, gguf))
        return {"convert_s": 1.0, "restart_s": 1.0}


def train_args(tmp_path, **kw):
    return SimpleNamespace(**{**dict(
        out_dir=str(tmp_path), groups=4, smoke_groups=0, max_mean_drift=0.1, max_turns=4,
        max_tokens_per_turn=512, timeout=1.0, exec_python="py", convert_python="py",
        convert_script="convert_lora_to_gguf.py", model="/m"), **kw})


def fake_rollout(task, url, seed, attempt, **cfg):
    win = attempt < 4 if task["task_id"] == "mixed" else True
    return {"task_id": task["task_id"], "reward": float(win), "completion_tokens": 10,
            "tool_calls": 1, "error": None, "seed": seed}


def test_train_loop_skip_crash_resume(tmp_path):
    tasks = [{"task_id": "mixed"}, {"task_id": "easy"}]
    a = train_args(tmp_path)
    log_path = tmp_path / "training_log.jsonl"
    with pytest.raises(RuntimeError, match="swap died"):
        hp.train_loop(a, tasks, [], FakeTrainer(), FakeServer(fail_at=1), fake_rollout)
    log = hp.read_rows(log_path)
    assert [r["zero_variance_skip"] for r in log] == [False, True]
    ck0 = str(tmp_path / "checkpoints/group_0000")
    # Group 2 was saved but never committed, so the state to resume from still exists.
    assert log[-1]["checkpoint"] == ck0 and Path(ck0).is_dir()
    tr, srv = FakeTrainer(), FakeServer()
    assert hp.train_loop(a, tasks, log, tr, srv, fake_rollout) == 0
    log = hp.read_rows(log_path)
    assert [r["group"] for r in log] == [0, 1, 2, 3]
    assert [r["task_id"] for r in log] == ["mixed", "easy"] * 2
    assert tr.updates == [(8, [1.0] * 4 + [-1.0] * 4)]
    cmd = srv.swaps[0][0]
    assert cmd[1] == "convert_lora_to_gguf.py" and cmd[cmd.index("--outtype") + 1] == "f16"
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["group_0002"]
    assert all(math.isclose(r["step_s"], r["rollout_s"] + r["train_s"] + r["swap_s"]) for r in log)


def test_smoke_gate_stops_training(tmp_path):
    a = train_args(tmp_path, smoke_groups=2)
    assert hp.train_loop(a, [{"task_id": "easy"}], [], FakeTrainer(), FakeServer(), fake_rollout) == 3
    log = hp.read_rows(tmp_path / "training_log.jsonl")
    assert len(log) == 2
    assert hp.train_loop(a, [{"task_id": "easy"}], log, FakeTrainer(), FakeServer(), fake_rollout) == 3
    ok = [{"zero_variance_skip": False, "dlogp_drift": {"mean": 0.03}}]
    assert hp.smoke_gate(ok, 0.1)["passed"] and not hp.smoke_gate(ok, 0.01)["passed"]


def test_train_refuses_futile_screen(tmp_path):
    hp.write_json(tmp_path / "screen_summary.json", {"verdict": "STOP_ON_FUTILITY"})
    with pytest.raises(SystemExit, match="STOP_ON_FUTILITY"):
        hp.main(["train", "--out-dir", str(tmp_path), "--gguf", "g", "--server-bin", "s"])


STUB = r'''
import json, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
signal.signal(signal.SIGTERM, signal.SIG_IGN)
a = sys.argv
lora = [{"path": a[a.index("--lora") + 1], "scale": 1.0}] if "--lora" in a else []
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps(lora if "lora" in self.path else {}).encode())
HTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H).serve_forever()
'''


def test_server_swap_sigkill_and_ownership(tmp_path, server):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)

    def make(p):
        return hp.LlamaServer([sys.executable, str(stub), "-m", "x.gguf"], p, tmp_path / "pid",
                              tmp_path / "log", health_timeout=20, term_grace=0.3)
    srv = make(port)
    try:
        srv.launch(None)
        first = srv.proc.pid
        res = srv.swap([sys.executable, "-c", "pass"], "a.gguf")  # stub ignores SIGTERM
        assert res["restart_s"] > 0 and not hp._alive(first)
        assert hp.active_adapters(srv.url) == ["a.gguf"]
        second = srv.proc.pid
        make(port).stop()  # a restarted runner reclaims the server through the pid file
        assert not hp._alive(second) and not (tmp_path / "pid").exists()
    finally:
        srv.stop()
    (tmp_path / "pid").write_text(str(hp.os.getpid()))
    make(port).stop()  # a reused pid that is not our server is left alone
    with pytest.raises(RuntimeError, match="do not own"):
        make(int(server.url.rsplit(":", 1)[1])).start(None)
    with pytest.raises(SystemExit, match="v11"):
        hp.LlamaServer(["/x/v11/llama-server"], 1, tmp_path / "p", tmp_path / "l")


# ---------------------------------------------------------------- report
def arms(both, base_only, lora_only, n=150):
    b = [True] * both + [True] * base_only + [False] * (n - both - base_only)
    t = [True] * both + [False] * base_only + [True] * lora_only
    t += [False] * (n - len(t))

    def rows(v, tokens, calls):
        return [{"task_id": f"T/{i:03d}", "seed": 1000 + i, "resolved": x, "error": None,
                 "completion_tokens": tokens if i < both else 9999,
                 "tool_calls": calls if i < both else 4, "config_sha": "c"} for i, x in enumerate(v)]
    return rows(b, 100, 2), rows(t, 80, 1)


SCREEN = {"verdict": "PROCEED", "n_candidates": 60, "per_task": []}
LOG = [{"zero_variance_skip": False, "rollout_s": 10.0, "train_s": 4.0, "swap_s": 6.0,
        "completion_tokens": 1000},
       {"zero_variance_skip": True, "rollout_s": 8.0, "train_s": 0.0, "swap_s": 0.0,
        "completion_tokens": 900}]


@pytest.mark.parametrize("delta,low,want", [
    (10.0, 5.0, "GO"), (10.5, 3.0, "NO_GO"), (9.99, 5.0, "NO_GO"), (10.0, 4.99, "NO_GO"),
    (20.0, 12.0, "GO"), (-12.0, -20.0, "NO_GO")])
def test_go_boundaries(delta, low, want):
    assert hp.go_verdict(delta, low) == want


def test_bootstrap_deterministic_and_exact():
    b, t = arms(50, 0, 15)
    args = [r["resolved"] for r in b], [r["resolved"] for r in t]
    d, lo, hi = hp.paired_bootstrap(*args)
    assert d == 10.0 and lo < d < hi and (d, lo, hi) == hp.paired_bootstrap(*args)
    half = 196 * math.sqrt(0.1 * 0.9 / 150)
    assert abs(lo - (10 - half)) < 1 and abs(hi - (10 + half)) < 1
    assert hp.paired_bootstrap([True] * 5, [True] * 5) == (0.0, 0.0, 0.0)


def test_report_go_and_common_denominator():
    rep = hp.build_report(SCREEN, LOG, *arms(50, 3, 30))
    ro = rep["heldout"]
    assert rep["schema"] == "harness-adapter-local-pilot.v1"
    assert rep["verdict"] == "GO" and rep["verdict_reasons"] == [] and ro["delta_pp"] == 18.0
    cs = ro["commonly_solved"]
    assert cs["n_tasks"] == 50
    assert cs["base"]["completion_tokens"] == {"mean": 100, "median": 100}
    assert cs["trained_lora"]["tool_calls"] == {"mean": 1, "median": 1}
    dn = ro["denominators"]
    assert (dn["n_both_resolved"], dn["n_base_only"], dn["n_trained_lora_only"],
            dn["n_neither"], dn["n_pairs"]) == (50, 3, 30, 67, 150)
    assert rep["seconds_per_step"] == 20.0


def test_report_point_passes_but_ci_fails():
    rep = hp.build_report(SCREEN, LOG, *arms(40, 20, 36))
    assert rep["heldout"]["delta_pp"] > 10 and rep["heldout"]["ci_low_pp"] < 5
    assert rep["verdict"] == "NO_GO"


def test_report_incomplete_never_go():
    b, t = arms(50, 0, 40)
    for bb, tt in ((b[:149], t), (b, [{**t[0], "error": "x"}, *t[1:]]),
                   (b, [{**t[0], "seed": 5}, *t[1:]]),
                   (b, [{**r, "config_sha": "other"} for r in t])):
        rep = hp.build_report(SCREEN, LOG, bb, tt)
        assert rep["verdict"] == "NO_GO" and not rep["heldout"]["complete"]


def test_report_cli_after_futility(tmp_path):
    hp.write_json(tmp_path / "screen_summary.json",
                  {**SCREEN, "verdict": "STOP_ON_FUTILITY", "stop_reason": "12 survived"})
    assert hp.main(["report", "--out-dir", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "HARNESS-ADAPTER-LOCAL-PILOT-1.json").read_text())
    assert rep["verdict"] == "NO_GO" and any("STOP_ON_FUTILITY" in r for r in rep["verdict_reasons"])
    assert rep["qwen4_120_step_projection"]["projected_days"] is None


def test_qwen4_projection_and_two_week_rule():
    t = hp.step_timing(LOG)
    p = hp.qwen4_projection(t, tok_s=50.0, train_swap_scale=2.0)
    # 1000 tokens / 50 tok/s + 2 * (4 + 6) s = 40 s per step
    assert math.isclose(p["projected_seconds_per_step"], 40.0)
    assert math.isclose(p["projected_hours"], 120 * 40 / 3600)
    assert math.isclose(p["projected_days"], p["projected_hours"] / 24)
    assert p["exceeds_two_weeks_futility"] is False
    # 14 days / 120 steps is 10080 s per step, so rollouts may take 10060 s.
    assert hp.qwen4_projection(t, 1000 / 10059, 2.0)["exceeds_two_weeks_futility"] is False
    assert hp.qwen4_projection(t, 1000 / 10061, 2.0)["exceeds_two_weeks_futility"] is True
    assert hp.build_report(SCREEN, LOG, [], [])["qwen4_120_step_projection"]["qwen4_tok_s"] == 295.79


def test_no_torch_import():
    import subprocess
    code = (f"import runpy, sys; runpy.run_path({str(_p)!r}); "
            "assert not {'torch', 'transformers', 'peft'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)
