import importlib.util
import json
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[1] / "scripts/eval/eval_occ4b_qwen4_dsh_local.py"
_s = importlib.util.spec_from_file_location("ev", _p)
ev = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ev)

GOOD = {"id": "call_abc123XY", "type": "function",
        "function": {"name": "ms.search", "arguments": json.dumps({"query": "q"})}}


def test_suite_disjoint_24_24():
    s = ev.build_suite()
    assert len(s["dev"]) == len(s["heldout"]) == 24
    assert ev.suite_disjoint(s)
    assert ev.build_suite() == s


def test_suite_overlap_detected():
    s = ev.build_suite()
    s["heldout"][0] = dict(s["dev"][0])
    assert not ev.suite_disjoint(s)


def test_tool_call_valid():
    assert ev.validate_tool_call(GOOD) == (True, "ok")
    assert ev.validate_tool_call(json.dumps(GOOD))[0]
    e = {"id": "call_zzz999", "type": "function", "function": {"name": "ms.expand", "arguments": {"doc_id": "d"}}}
    assert ev.validate_tool_call(e)[0]


@pytest.mark.parametrize("mut,reason", [
    (lambda o: o.update(id="bad id"), "bad_tool_id"),
    (lambda o: o["function"].update(name="ms.delete"), "unknown_tool_name"),
    (lambda o: o["function"].update(arguments="{nope"), "arguments_not_json"),
    (lambda o: o["function"].update(arguments="[]"), "arguments_not_object"),
    (lambda o: o["function"].update(arguments="{}"), "missing_query"),
    (lambda o: o.update(type="x"), "bad_type"),
    (lambda o: o.update(extra=1), "bad_envelope"),
])
def test_tool_call_rejects(mut, reason):
    o = json.loads(json.dumps(GOOD))
    mut(o)
    assert ev.validate_tool_call(o) == (False, reason)


def test_tool_call_malformed_json_and_ids():
    assert ev.validate_tool_call("{{") == (False, "invalid_json")
    assert ev.validate_tool_call(GOOD, known_ids={"call_other1"}) == (False, "unknown_tool_id")
    seen = set()
    assert ev.validate_tool_call(GOOD, seen_ids=seen)[0]
    assert ev.validate_tool_call(GOOD, seen_ids=seen) == (False, "duplicate_tool_id")


def test_denominators():
    a = [{"ok": True, "tokens": 100}, {"ok": False, "tokens": 300}, {"ok": True, "tokens": 200}, {"ok": False, "tokens": 400}]
    b = [{"ok": True, "tokens": 50}, {"ok": True, "tokens": 50}, {"ok": False, "tokens": 500}, {"ok": False, "tokens": 100}]
    ea = ev.token_efficiency(a)
    assert ea["all_attempt_tokens_per_success"] == 500.0  # 1000/2
    assert ea["success_only_tokens_per_success"] == 150.0
    cs = ev.common_success(a, b)
    assert cs["n_common"] == 1 and cs["a_tokens_per_common"] == 100 and cs["b_tokens_per_common"] == 50
    assert ev.token_efficiency([{"ok": False, "tokens": 5}])["all_attempt_tokens_per_success"] is None


def test_paired():
    p = ev.paired_stats([True, False, True, False], [True, True, False, False])
    assert (p["rescue"], p["harm"], p["delta_pp"]) == (1, 1, 0.0)


def test_guardrails():
    with pytest.raises(ev.GuardrailError):
        ev.guard_model_id("google/Gemma-3-4b")
    assert ev.guard_model_id("occ-ai/OCC-4B-GGUF")
    for f in ("--grpo", "--train", "--rl", "--training-steps=5"):
        with pytest.raises(ev.GuardrailError):
            ev.guard_flags([f])
    assert ev.main(["--mode", "offline", "--grpo"]) == 2
    assert ev.main(["--mode", "run", "--dry-run", "--arm", "gemma-2b"]) == 2
    assert ev.main(["--mode", "run"]) == 2


def test_occ_gate():
    ok = [True] * 20 + [False] * 4
    ref = {"heldout_ok": ok, "conformance": 1.0, "toks": 100}
    assert ev.promote_occ(ref, dict(ref), 5, 5)["verdict"] == "PROMOTE_TO_LARGER_EVAL"
    bad = dict(ref, heldout_ok=[True] * 17 + [False] * 7)
    assert "heldout_loss_gt_1" in ev.promote_occ(ref, bad, 5, 5)["reasons"]
    assert "ms_search_usage_below_reference" in ev.promote_occ(ref, ref, 5, 3)["reasons"]
    assert ev.promote_occ(ref, dict(ref, conformance=0.9), 5, 5)["verdict"] == "HOLD"


def _cells(ok_p, tok, timeouts=0):
    return {(e, b): {"ok": [i < ok_p for i in range(10)], "tokens": [tok] * 10, "timeouts": timeouts, "tps": 30.0}
            for e in ev.EFFORTS for b in ev.BUDGETS[e]}


def test_dsh_gate():
    base = _cells(6, 1000)
    assert all(v["verdict"] == "ROLE_CANDIDATE_E4_DEFAULT" for v in ev.promote_dsh(base, _cells(6, 600)).values())
    assert all(v["verdict"] == "HOLD" for v in ev.promote_dsh(base, _cells(3, 600)).values())
    assert all(v["verdict"] == "HOLD" for v in ev.promote_dsh(base, _cells(6, 1500)).values())
    assert all(v["verdict"] == "HOLD" for v in ev.promote_dsh(base, _cells(6, 600, timeouts=5)).values())


def test_manifest_fallback_and_hf_parse():
    m = ev.hf_meta("occ-ai/OCC-4B-GGUF", fetch=lambda u: (_ for _ in ()).throw(OSError("offline")))
    assert m["source"] == "deep_dive_recorded_fallback" and m["apache_2_0"]
    j = {"tags": ["license:apache-2.0"], "siblings": [{"rfilename": "a.gguf", "size": 5, "lfs": {"sha256": "ab"}}, {"rfilename": "r.md"}]}
    m = ev.hf_meta("occ-ai/OCC-4B-GGUF", fetch=lambda u: j)
    assert m["files"] == {"a.gguf": {"bytes": 5, "lfs_sha256": "ab"}} and m["apache_2_0"]


def test_cli_offline_and_dry_run(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert ev.main(["--mode", "offline", "--no-network", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["status"] == ev.STATUS and out.stat().st_size < 100_000
    assert r["suite"]["disjoint"] and r["dry_run"]["synthetic"]
    assert ev.main(["--mode", "run", "--dry-run"]) == 0
    o = capsys.readouterr().out
    assert "GS-OFF" in o and "Cool-48T" in o and "xhigh" in o
