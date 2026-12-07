import importlib.util
import json
import math
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts/benchmark/harness_adapter_pilot_preflight.py"
_s = importlib.util.spec_from_file_location("pf", _p)
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)


def payload(n=3, key="logprob"):
    return {"tokens": list(range(10, 10 + n)),
            "completion_probabilities": [{"id": 10 + i, "token": "x", key: -0.1 * (i + 1),
                                          "top_logprobs": []} for i in range(n)]}


def mk_traces(n=20, ok=True, lp=-1.0, ntok=5):
    return [{"prompt_id": f"p{i}", "prompt_token_ids": [1, 2], "completion_token_ids": list(range(ntok)),
             "per_token_logprobs": [lp] * ntok, "loss_mask": [1] * ntok, "wall_s": 1.0,
             "ok": ok, "error": None if ok else "boom"} for i in range(n)]


def mk_gpu(traces, delta=0.1):
    return [{"_header": True, "load_success": True, "dtype": "bfloat16"}] + [
        {"prompt_id": t["prompt_id"], "ok": True,
         "logprobs_mi210": [x + delta for x in t["per_token_logprobs"]]} for t in traces if t["ok"]]


SWAP = {"path": "restart_lora", "n_trials": 2, "convert_s": 1.0, "restart_s": 2.0, "total_s": 3.0}


def test_builtin_prompts():
    ps = pf.BUILTIN_PROMPTS
    assert len(ps) >= 20 and len({p["prompt_id"] for p in ps}) == len(ps)
    assert ps == pf.BUILTIN_PROMPTS and all(p["prompt"] for p in ps)


def test_extract_ok():
    t = pf.extract_trace("a", [1], payload(), 2.0)
    assert t["ok"] and t["completion_token_ids"] == [10, 11, 12]
    assert t["loss_mask"] == [1, 1, 1] and t["per_token_logprobs"][0] == -0.1


def test_extract_post_sampling_prob_positive():
    pl = payload()
    for e in pl["completion_probabilities"]:
        e.pop("logprob")
        e["prob"] = 0.5
    t = pf.extract_trace("a", [1], pl)
    assert t["ok"] and math.isclose(t["per_token_logprobs"][0], math.log(0.5))


def test_extract_fail_closed():
    a = payload()
    del a["tokens"]
    b = payload()
    del b["completion_probabilities"]
    for pl in (a, b):
        t = pf.extract_trace("a", [1], pl)
        assert not t["ok"] and t["error"]


def test_rollout_all_missing_stops():
    def post(url, body, timeout):
        return {"tokens": [1, 2]} if url.endswith("/tokenize") else {"content": "x"}
    r = pf.run_cpu_rollout(pf.BUILTIN_PROMPTS, "http://x", post=post)
    assert r["stop_reason"].startswith("stop_on_futility") and r["denominator"] == len(pf.BUILTIN_PROMPTS)


def test_rollout_failures_stay_in_denominator():
    calls = {"n": 0}

    def post(url, body, timeout):
        if url.endswith("/tokenize"):
            return {"tokens": [1, 2]}
        calls["n"] += 1
        if calls["n"] % 2:
            raise TimeoutError("slow")
        assert body["n_probs"] and body["return_tokens"] and body["post_sampling_probs"] is False
        return payload()
    r = pf.run_cpu_rollout(pf.BUILTIN_PROMPTS[:4], "http://x", post=post)
    assert r["denominator"] == 4 and r["n_ok"] == 2 and r["stop_reason"] is None
    assert sum(1 for t in r["traces"] if t["error"]) == 2


def test_dlogp_stats_exact():
    cpu = [{"prompt_id": "a", "ok": True, "per_token_logprobs": [0.0, 0.0, 0.0, 0.0]},
           {"prompt_id": "b", "ok": False, "per_token_logprobs": []}]
    gpu = [{"prompt_id": "a", "ok": True, "logprobs_mi210": [0.1, -0.2, 0.3, -0.4]}]
    s = pf.dlogp_stats(cpu, gpu)
    assert math.isclose(s["mean"], 0.25) and math.isclose(s["max"], 0.4)
    assert math.isclose(s["p99"], 0.3 + (0.4 - 0.3) * (0.99 * 3 - 2))
    assert s["n_tokens"] == 4 and s["n_prompts_scored"] == 1 and s["denominator"] == 2


def test_receipt_go():
    cpu = mk_traces()
    r = pf.score_receipt(cpu, mk_gpu(cpu), SWAP)
    assert r["verdict"] == "GO" and r["stop_reason"] is None and r["schema"] == pf.SCHEMA
    assert math.isclose(r["dlogp_drift"]["mean"], 0.1) and r["dlogp_drift"]["denominator"] == 20
    assert r["training_trace_sample"]["prompt_id"] == "p0"


def test_receipt_stops():
    cpu = mk_traces()
    g = mk_gpu(cpu)
    assert "CPU" in pf.score_receipt(mk_traces(ok=False), g, SWAP)["stop_reason"]
    bad = [{"_header": True, "load_success": False}]
    r = pf.score_receipt(cpu, bad, SWAP)
    assert r["verdict"] == "STOP_ON_FUTILITY" and not r["load_success_mi210"]
    assert "MI210" in r["stop_reason"]
    small = mk_traces(19)
    assert "fewer than 20" in pf.score_receipt(small, mk_gpu(small), SWAP)["stop_reason"]
    assert pf.score_receipt(cpu, g, None)["verdict"] == "STOP_ON_FUTILITY"
    # failed prompts keep denominator and reduce scored below 20
    mixed = mk_traces(20)
    mixed[0]["ok"] = False
    r = pf.score_receipt(mixed, mk_gpu(mixed), SWAP)
    assert r["dlogp_drift"]["denominator"] == 20 and r["verdict"] == "STOP_ON_FUTILITY"


def test_score_receipt_cli(tmp_path):
    cpu = mk_traces()
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(x) + "\n" for x in cpu))
    (tmp_path / "g.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mk_gpu(cpu)))
    (tmp_path / "s.json").write_text(json.dumps(SWAP))
    rc = pf.main(["score-receipt", "--cpu-trace", str(tmp_path / "c.jsonl"), "--gpu-rescore",
                  str(tmp_path / "g.jsonl"), "--swap-json", str(tmp_path / "s.json"),
                  "--out", str(tmp_path / "r.json")])
    assert rc == 0 and json.loads((tmp_path / "r.json").read_text())["verdict"] == "GO"


def test_time_swap_mocked():
    ticks = iter([0, 1, 3, 10, 12, 16, 20])
    ran = []
    r = pf.time_swap("restart_lora", 2, ["convert"], ["restart"], "http://x",
                     runner=lambda cmd, check: ran.append(cmd),
                     health=lambda u, t: True, clock=lambda: next(ticks))
    assert ran == [["convert"], ["restart"]] * 2
    assert r["trials"][0] == {"convert_s": 1, "restart_s": 2, "total_s": 3, "healthy": True}
    assert r["total_s"] == 4.5 and r["n_trials"] == 2


def test_time_swap_refuses_frozen():
    import pytest
    with pytest.raises(ValueError):
        pf.time_swap("offline_merge", 1, None, ["/opt/llama-v11/server"])


def test_degenerate_all_zero_logprobs_rejected():
    cpu = mk_traces(20, ok=True, lp=0.0)
    gpu = [{"_header": True, "load_success": True}] + [
        {"prompt_id": f"p{i}", "ok": True, "logprobs_mi210": [-0.5] * 5} for i in range(20)
    ]
    swap = {"path": "restart_lora", "n_trials": 3, "convert_s": 1.0, "restart_s": 1.0, "total_s": 2.0}
    rec = pf.score_receipt(cpu, gpu, swap)
    assert rec["verdict"] == "STOP_ON_FUTILITY"
    assert "all-zero" in rec["stop_reason"]
