import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest

import run_wave4a_qwen4 as R


@pytest.fixture(scope="module")
def mock():
    srv, ep = R.start_mock()
    yield ep
    srv.shutdown()


def ctx_for(mock, tmp_path, n=None, **kw):
    args = R.parse_args(["--out", str(tmp_path), "--degen-max-tokens", "256", "--dry-run"])
    n = n or {"ufh14_b1h": 30, "ufh14_b4b": 30, "degen_guard": 40, "toc_cmp15": 24}
    return {"llm": R.LLM(mock, "m"), "args": args, "n": n, "concurrency": 6, "dry_run": True, "limit": 0,
            "ckpt": lambda name: R.Checkpoint(tmp_path / f"{name}.ckpt.jsonl"), **kw}


def test_stop_rule_math():
    assert R.b1h_stop_rule(0.5, 0.0)[0] == "DROP"
    assert R.b1h_stop_rule(10, -1.01)[0] == "DROP"
    assert R.b1h_stop_rule(10, -1.0)[0] == "STAGE1_PASS"
    assert R.b1h_stop_rule(1.0, 2.0) == ("STAGE1_PASS", [])
    d = R.paired_delta([1, 1, 0, 1], [1, 0, 0, 0])
    assert d["delta_pp"] == 50.0 and d["a_only"] == 2 and d["b_only"] == 0


def test_degeneration_detector():
    assert R.detect_degeneration("x = x + 1\n" * 40)["period"] == 5
    assert R.detect_degeneration("a " * 60)["period"] == 1
    assert R.detect_degeneration("def f(x):\n    return x + 1\n" * 2) is None
    assert R.detect_degeneration(" ".join(f"w{i}" for i in range(200))) is None


def test_compaction_transforms():
    ms = [{"role": "user", "content": "head"}]
    for i in range(4):
        ms += [{"role": "assistant", "content": f"think {i}\n```python\nprint({i})\n```"},
               {"role": "user", "content": f"Observation:\nout{i}"}]
    assert R.compact(ms, "A0") == ms
    a1 = R.compact(ms, "A1", k=2)
    assert "stub" in a1[2]["content"] and "stub" in a1[4]["content"] and a1[6]["content"] == ms[6]["content"]
    a2 = R.compact(ms, "A2")
    assert [m["content"] for m in a2 if "masked" in m["content"]] and a2[-1]["content"] == ms[-1]["content"]
    assert sum("masked" in m["content"] for m in a2) == 3
    a3 = R.compact(ms, "A3", k=2)
    assert "think 0" not in a3[1]["content"] and "print(0)" in a3[1]["content"]
    assert a3[-2]["content"] == ms[-2]["content"] and a3[2] == ms[2]
    assert ms[1]["content"].startswith("think 0")  # input not mutated


def test_checkpoint_resume_and_truncated_tail(tmp_path):
    p = tmp_path / "c.jsonl"
    ck = R.Checkpoint(p)
    calls = []

    def fn(x):
        calls.append(x)
        if x == "bad":
            raise R.InfraError("down")
        return {"v": x}

    units = [("a", "a"), ("b", "b"), ("c", "bad")]
    R.run_units(units, fn, ck, 2)
    assert sorted(calls) == ["a", "b", "bad"]
    with open(p, "a") as f:
        f.write('{"key": "trunc')  # crash mid-write
    ck2 = R.Checkpoint(p)
    assert ck2.done("a") and ck2.done("b") and not ck2.done("c")
    calls.clear()
    R.run_units(units, fn, ck2, 2)
    assert calls == ["bad"]


def test_parse_answer():
    assert R.parse_answer('{"answer": 5}', True) == (True, 5)
    assert R.parse_answer("5", True)[0] is False
    assert R.parse_answer("7", False) == (True, 7)
    assert R.parse_answer("bad", False)[0] is False


def test_b1h(mock, tmp_path):
    res = R.run_b1h(ctx_for(mock, tmp_path))
    a1, a0 = res["arms"]["prov1"], res["arms"]["prov0"]
    assert a1["n"] == a0["n"] == 30 and a1["n_schema"] == 15
    assert a1["provisional_rescued"] == 6 and a0["provisional_rescued"] == 0  # ids %5==0
    assert a1["provisional_rejected_count"] == 5  # ids %7==0 in 0..29
    assert a1["accuracy"] > a0["accuracy"] and res["verdict"] == "STAGE1_PASS"


def test_b4b(mock, tmp_path):
    res = R.run_b4b(ctx_for(mock, tmp_path))
    assert res["arms"]["split_on"]["n"] == 30
    assert 0 < res["arms"]["split_on"]["shared_prefix_overlap_within_task"] <= 1
    assert res["verdict"] in ("STAGE1_PASS", "DROP") and res["paired_accuracy_delta"]["n"] == 30


def test_degen(mock, tmp_path):
    res = R.run_degen(ctx_for(mock, tmp_path))
    cls = {a["task_id"]: a["classification"] for a in res["aborted_outputs"]}
    assert cls["SYN/7"] == cls["SYN/21"] == "true_degeneration"
    assert cls["SYN/13"] == cls["SYN/29"] == "false_abort"
    assert res["abort_count"] == 4 and res["total_tokens_saved"] > 0
    assert res["verdict"] == "DROP_FALSE_ABORTS"


def test_toc(mock, tmp_path):
    res = R.run_toc(ctx_for(mock, tmp_path))
    a = res["arms"]
    assert a["A0"]["accuracy"] == pytest.approx(21 / 24) and a["A0"]["na_nontermination"] == 3
    assert a["A2"]["accuracy"] < a["A0"]["accuracy"]
    assert a["A1"]["tokens_per_task"] < a["A0"]["tokens_per_task"]


def test_servelearn(mock, tmp_path):
    args = R.parse_args(["--out", str(tmp_path), "--dry-run"])
    ctx = {"llm": R.LLM(mock, "m"), "args": args, "n": {}, "concurrency": 8, "dry_run": True, "limit": 0,
           "ckpt": lambda name: R.Checkpoint(tmp_path / f"{name}.ckpt.jsonl")}
    res = R.run_servelearn(ctx)
    assert res["gate"]["counts"] == {"serving": 336, "test": 178}
    o = res["arms"]["oracle"]
    assert o["n_hidden"] == 84 and o["hidden_acc"] == 1.0 and res["verdict"] == "PILOT_PASS"
    assert res["arms"]["blind"]["hidden_acc"] == 0.0 and res["arms"]["blind"]["fully_specified_acc"] == 1.0
    assert res["shape"]["workers"] == 8 and "smart_novice_arms" in res["t4_v11_protocol"]


def test_servelearn_preflight_blocks_without_lib(tmp_path):
    args = R.parse_args(["--out", str(tmp_path), "--servelearn-path", str(tmp_path / "nope")])
    w, pre = R.load_servelearn(args, False)
    assert w is None and pre["preflight"] == "FAIL"


def test_end_to_end_cli_resume(tmp_path):
    out = tmp_path / "o"
    R.main(["--out", str(out), "--dry-run", "--tasks", "toc_cmp15,ufh14_b1h", "--limit", "4"])
    r = json.loads((out / "TOC-CMP-15.stage1_qwen4.json").read_text())
    assert r["dry_run"] and r["n_requirement_met"] is False
    before = (out / "ufh14_b1h.ckpt.jsonl").read_text()
    R.main(["--out", str(out), "--dry-run", "--tasks", "ufh14_b1h", "--limit", "4"])
    assert (out / "ufh14_b1h.ckpt.jsonl").read_text() == before  # nothing re-run
