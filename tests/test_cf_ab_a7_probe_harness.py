import importlib.util
import json
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "scripts/benchmark/cf_ab_a7_probe_harness.py"
spec = importlib.util.spec_from_file_location("h", P)
h = importlib.util.module_from_spec(spec)
sys.modules["h"] = h
spec.loader.exec_module(h)

LOG = h.fixture_log().encode()


def recs(arm, correct, n=10, tok=100):
    return [{"arm": arm, "class": "exact_kv_lookup" if i % 2 else "exact_count",
             "correct": i < correct, "tokens": tok} for i in range(n)]


def metrics(base_ok, arm_ok, tok):
    return h.score_arms(recs("summary_only", base_ok) + recs("pointer_only", arm_ok, tok=tok))


def test_mining_and_offsets():
    items = h.mine_probes(LOG)
    assert {i["class"] for i in items} == {"exact_kv_lookup", "exact_count"}
    assert not h.verify_offsets(items, LOG)
    kv = next(i for i in items if i["id"] == "kv:BUILD_ID_2")
    assert LOG[kv["offset"]:kv["offset"] + kv["length"]] == b"abc002x" == kv["answer"].encode()
    assert next(i for i in items if i["id"] == "count:role=coder")["answer"] == "4"
    assert h.mine_probes(LOG) == items


def test_ambiguous_key_skipped():
    dup = LOG + b"\n[Turn 9 role=coder]\nCode:\nx\nOutput:\nBUILD_ID_1 = zzz\nError:\n\n"
    assert "kv:BUILD_ID_1" not in {i["id"] for i in h.mine_probes(dup)}


def test_manifest_stable_and_tamper():
    m = h.build_manifest(h.mine_probes(LOG))
    assert m["schema"] == "epyc.cf_ab_a7_probe.v1" and h.verify_manifest(m)
    assert m["sha256"] == h.build_manifest(h.mine_probes(LOG))["sha256"]
    m["items"][0]["answer"] = "x"
    assert not h.verify_manifest(m)


def test_arms_declared_and_prompts():
    assert h.ARMS == ("summary_only", "pointer_only", "summary_pointer", "full_history",
                      "forced_first_search")
    it = h.mine_probes(LOG)[0]
    ls = h.fixture_log()
    for arm in (*h.ARMS, h.CONTROL_ARM):
        assert it["question"] in h.build_prompt(arm, it, ls)
    assert ls in h.build_prompt("full_history", it, ls)
    assert ls not in h.build_prompt("pointer_only", it, ls)
    assert "MUST call grep_history" in h.build_prompt("forced_first_search", it, ls)
    assert "context_lines=0" in h.build_prompt(h.CONTROL_ARM, it, ls)
    assert "file_path=" in h.build_prompt("summary_pointer", it, ls)
    assert "file_path=" not in h.build_prompt("summary_only", it, ls)


def test_inline_leak_detection():
    it = next(i for i in h.mine_probes(LOG) if i["id"] == "kv:BUILD_ID_1")
    clean = h.build_prompt("pointer_only", it, h.fixture_log())
    assert not h.leaks_inline("pointer_only", it, clean, LOG)
    assert h.leaks_inline("pointer_only", it, clean + "\nBUILD_ID_1 = abc001x", LOG)
    assert not h.leaks_inline("full_history", it, h.fixture_log(), LOG)


def test_call_validation():
    ok = h.parse_calls("grep_history('BUILD', context_lines=1, page_size=5) peek('a.md', 10, 7)")
    assert [c["valid"] for c in ok] == [True, True]
    bad = h.parse_calls("grep_history('(', page_size=5) grep_history('x', page_size=99) "
                        "grep_history('x', context_lines=4) peek('a', 1, 0)")
    assert not any(c["valid"] for c in bad)


def test_precondition_failure_stops():
    good = {a: "grep_history('x')" for a in h.TOOL_ARMS}
    assert h.a7_precondition(good)["ok"]
    bad = dict(good, forced_first_search="I think the answer is 5")
    pre = h.a7_precondition(bad)
    assert not pre["ok"]
    assert h.decide(metrics(0, 10, 100), pre["ok"])["verdict"] == "STOP_FUTILITY"


def test_keep_drop_boundaries():
    assert h.decide(metrics(5, 6, 100), True)["verdict"] == "KEEP"       # exactly +10pp, 1.0x
    assert h.decide(metrics(5, 6, 150), True)["verdict"] == "KEEP"       # exactly 1.5x
    assert h.decide(metrics(5, 6, 151), True)["verdict"] == "DROP"       # over token cap
    assert h.decide(metrics(5, 5, 100), True)["verdict"] == "DROP"       # +0pp
    assert h.decide(metrics(5, 6, 100), True)["winner"] == "pointer_only"
    assert h.decide(h.score_arms(recs("pointer_only", 9)), True)["verdict"] == "DROP"


def test_scoring():
    kv, ct = h.mine_probes(LOG)[0], h.mine_probes(LOG)[-1]
    assert h.score_answer(kv, f" `{kv['answer']}` ")
    assert not h.score_answer(kv, "nope")
    assert h.score_answer(ct, f"There are {ct['answer']}")
    m = h.score_arms(recs("summary_only", 5))["summary_only"]
    assert m["combined_accuracy"] == 50.0


def test_self_test_cli(tmp_path):
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(P), "--self-test", "--out", str(out)], check=False)
    assert r.returncode == 0
    d = json.loads(out.read_text())
    assert d["schema"] == h.SCHEMA and d["decision"]["verdict"] == "KEEP" and not d["inline_leaks"]
    assert len(d["manifest_sha256"]) == 64 and h.CONTROL_ARM in d["arms"]
