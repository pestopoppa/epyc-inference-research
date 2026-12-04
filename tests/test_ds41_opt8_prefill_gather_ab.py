import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "ds41_opt8_prefill_gather_ab.py"
_spec = importlib.util.spec_from_file_location("ds41_opt8_prefill_gather_ab", _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_arms():
    assert all(arm[m.MXFP4] == "1" for arm in m.ARMS)
    assert m.ARMS[0] == {m.MXFP4: "1", m.GATHER: "0", m.SKIP: "0", m.SPLIT: "0"}
    assert m.ARMS[1][m.SKIP] == "1" and m.ARMS[1][m.SPLIT] == "1" and m.ARMS[1][m.GATHER] == "0"
    assert m.ARMS[2][m.GATHER] == "1" and m.ARMS[2][m.SPLIT] == "1" and m.ARMS[2][m.SKIP] == "0"


def test_make_env_strips_inherited_knobs():
    env = m.make_env({m.GATHER: "1", m.SKIP: "1", "PATH": "/x"}, 0)
    assert env[m.GATHER] == "0" and env[m.SKIP] == "0" and env["HIP_VISIBLE_DEVICES"] == "-1"
    assert env["PATH"] == "/x"


def test_prefix_pinning():
    assert m.prefix() == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95"]


@pytest.mark.parametrize("bad", ["/mnt/raid0/llm/llama-worktrees/cpu-v11-frozen/bin/llama-bench",
                                 "/x/v11/llama-server", "/mnt/raid0/llm/kernels/production/cpu/llama-bench"])
def test_refuses_frozen_binary(bad):
    with pytest.raises(ValueError):
        m.check_binary(bad)
    with pytest.raises(SystemExit):
        m.main(["--dry-run", "--bench", bad])


def test_accepts_opt8_binary_and_port_band():
    assert m.check_binary(str(m.BENCH)) == str(m.BENCH)
    assert m.check_port(18400) == 18400 and m.check_port(18499) == 18499
    for bad in (18399, 18500, 8080):
        with pytest.raises(ValueError):
            m.check_port(bad)


def test_schedule_rotates_and_balances():
    s = m.schedule(3, 3)
    assert [x for _, x in s] == [0, 1, 2, 1, 2, 0, 2, 0, 1]


def test_parse_bench_depth_filter():
    rows = [{"n_prompt": 512, "n_gen": 0, "n_depth": 16384, "avg_ts": 50.0},
            {"n_prompt": 0, "n_gen": 128, "n_depth": 16384, "avg_ts": 9.0}]
    assert m.parse_bench(json.dumps(rows), 16384) == {"pp": 50.0, "tg": 9.0}
    with pytest.raises(ValueError):
        m.parse_bench(json.dumps(rows), 32768)


def test_summarize_delta_and_cv_gate():
    s = {"0": {"16384": {"pp": [100.0, 100.0], "tg": [10.0, 10.0]}},
         "1": {"16384": {"pp": [110.0, 110.0], "tg": [10.0, 10.0]}},
         "2": {"16384": {"pp": [120.0, 120.0], "tg": [9.0, 9.0]}}}
    r = m.summarize(s)
    assert r["arms"]["2"]["16384"]["pp"]["delta_pct"] == pytest.approx(20.0)
    assert r["arms"]["2"]["16384"]["tg"]["delta_pct"] == pytest.approx(-10.0)
    assert "delta_pct" not in r["arms"]["0"]["16384"]["pp"]
    assert r["cv_gate_pass"] is True
    s["1"]["16384"]["pp"] = [80.0, 120.0]
    assert m.summarize(s)["cv_gate_pass"] is False


def test_parity_request_pins_date_and_greedy():
    body = m.parity_request("hi", 8, 5)
    assert body["chat_template_kwargs"] == {"date_string": "2026-12-04"}
    assert body["temperature"] == 0.0 and body["top_k"] == 1 and body["top_logprobs"] == 5


def _toks(seq, lp=-0.1):
    return [{"token": t, "top": [t], "logprob": lp} for t in seq]


def test_compare_parity():
    r = m.compare_parity({"0": _toks("abc"), "1": _toks("abc"), "2": _toks("abx")}, 1e-3)
    assert r["1"]["pass"] and r["1"]["first_divergence"] is None
    assert not r["2"]["pass"] and r["2"]["first_divergence"] == 2
    r = m.compare_parity({"0": _toks("ab"), "1": _toks("abc")}, 1e-3)
    assert r["1"]["first_divergence"] == 2
    r = m.compare_parity({"0": _toks("ab"), "1": _toks("ab", -0.2)}, 1e-3)
    assert r["1"]["exact_tokens"] and not r["1"]["pass"]


def test_extract_tokens():
    resp = {"choices": [{"logprobs": {"content": [
        {"token": "a", "logprob": -0.5, "top_logprobs": [{"token": "a"}, {"token": "b"}]}]}}]}
    assert m.extract_tokens(resp) == [{"token": "a", "top": ["a", "b"], "logprob": -0.5}]


def test_dry_run_bench_and_parity(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: pytest.fail("dry-run executed"))
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **k: pytest.fail("dry-run executed"))
    out = tmp_path / "r.json"
    assert m.main(["--dry-run", "--trials", "2", "--depths", "16384", "32768", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.count("+ HIP_VISIBLE_DEVICES=-1") == 12 and "-d 32768" in text
    assert json.loads(out.read_text())["dry_run"] is True
    assert m.main(["--dry-run", "--parity", "--port", "18410"]) == 0
    assert capsys.readouterr().out.count("--port 18410") == 3
    with pytest.raises(SystemExit):
        m.main(["--dry-run", "--parity", "--port", "8080"])
