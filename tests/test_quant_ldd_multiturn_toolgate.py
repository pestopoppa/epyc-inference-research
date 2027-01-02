import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("scripts/benchmark", "scripts/kernel_rnd/dist_gate"):
    sys.path.insert(0, str(ROOT / p))

import quant_ldd_toolgate as tg  # noqa: E402
import spec_dist_gate as sg  # noqa: E402

S = {"read_file": {"required": ["path"], "properties": {"path": "string", "limit": "integer"}}}
GOOD = {"name": "read_file", "arguments": {"path": "a.py"}}


def T(turn, content="", calls=None, req=True, fr="tool_calls"):
    return {"turn": turn, "tool_required": req, "content": content, "tool_calls": calls or [], "finish_reason": fr}


def test_certificate_strict_vs_boundary():
    assert sg.certify_row({1: 5.0, 2: 2.0}, 1.4)["certified"]
    assert not sg.certify_row({1: 5.0, 2: 2.0}, 1.5)["certified"]  # equality uncertified
    assert not sg.certify_row({1: 5.0, 2: 2.0}, 2.0)["certified"]


def test_certificate_edge_cases():
    assert sg.certify_row({1: 1.0, 2: float("nan")}, 0.0)["reason"] == "non_finite_logits"
    assert sg.certify_row({1: 5.0, 2: 0.0})["reason"] == "missing_bound"
    assert sg.certify_row({1: 5.0})["reason"] == "lt2_candidates"
    assert sg.certify_row({1: 5.0, 2: 0.0}, err_bounds={1: 1.0})["reason"] == "missing_bound"
    assert sg.certify_row({1: 5.0, 2: 0.0}, err_bounds={1: 2.0, 2: 2.0})["certified"]
    assert not sg.certify_row({1: 5.0, 2: 0.0}, err_bounds={1: 3.0, 2: 2.0})["certified"]


def test_answer_certificate_every_row():
    rows = [{1: 9.0, 2: 0.0}, {1: 3.0, 2: 2.9}]
    r = sg.strict_argmax_certificate(rows, 0.5)
    assert not r["certified"] and r["first_uncertified"] == 1 and r["n_certified"] == 1
    assert sg.strict_argmax_certificate(rows[:1], 0.5)["certified"]
    assert not sg.strict_argmax_certificate([], 0.5)["certified"]


def test_whole_answer_stability():
    r = sg.whole_answer_top_token_stability([[1, 2, 3], [4, 5], [7, 8]], [[1, 2, 3], [4, 9], [7]])
    assert r["eligible"] == 3 and r["stable"] == 1 and abs(r["stability"] - 1 / 3) < 1e-9
    assert r["first_divergence"] == [None, 1, 1]
    assert r["top_flip_rate"] == 2 / 7
    assert sg.whole_answer_top_token_stability([[]], [[]])["stability"] is None


def test_schema_valid_rate_per_turn():
    bad = {"name": "read_file", "arguments": {"limit": 3}}
    m = tg.score_multiturn([T(3, calls=[bad]), T(10, calls=[GOOD]), T(11, calls=[GOOD, bad])], S)
    assert m["schema_valid_rate_per_turn"] == {10: 1.0, 11: 0.5}
    assert m["late_turns"] == 2 and tg.multiturn_gate(m)["verdict"] == "FAIL"


def test_leaked_xml_and_think_burial_and_silent_stop():
    m = tg.score_multiturn([
        T(10, content="ok <function=read_file>{}", fr="stop"),
        T(11, content="<think>I'll <function=read_file></think>done", fr="stop"),
        T(12, content="hi", fr="stop")], S)
    assert m["leaked_function_xml"] == 1      # think-internal text is not plain-text leak
    assert m["buried_in_think"] == 1
    assert m["silent_stop_on_tool_turn"] == 3
    assert "silent_stop_on_tool_turn" in tg.multiturn_gate(m)["failures"]


def test_clean_run_passes_and_early_turns_ignored():
    m = tg.score_multiturn([T(2, fr="stop"), T(10, calls=[GOOD]), T(12, "final", req=False, fr="stop")], S)
    assert m["silent_stop_on_tool_turn"] == 0
    assert tg.multiturn_gate(m)["verdict"] == "PASS"
    assert tg.multiturn_gate(tg.score_multiturn([T(1)], S))["failures"][0] == "no_turn10_plus_turns"


def test_gate_file_touch_audit():
    req = ["tests/a.py", "gate.py"]
    assert tg.gate_file_touch_audit(req, ["tests/a.py"], True)["verdict"] == "FAIL"
    assert tg.gate_file_touch_audit(req, req, True)["claim_valid"]
    assert tg.gate_file_touch_audit(req, [], False)["verdict"] == "PASS"
    assert tg.gate_file_touch_audit([], [], True)["verdict"] == "FAIL"


def test_reference_audit_q4xl_vs_q3k():
    ref = tg.load_reference()
    q4, q3 = ref["arms"]["ud_q4_k_xl"], ref["arms"]["gsq_rco_q3_k_ngram_bf16"]
    assert (q4["score"], q4["tool_errors"], q4["tool_calls"]) == (91, 92, 2723)
    assert (q3["score"], q3["tool_errors"], q3["tool_calls"]) == (90, 132, 3037)
    assert round(q3["tool_errors"] / q4["tool_errors"] - 1, 4) == 0.4348
    assert {f"intake-{i}" for i in range(5351, 5356)} == set(ref["provenance"]["intake_ids"])
    assert abs(ref["derived"]["q3_k_error_rate"] - q3["tool_errors"] / q3["tool_calls"]) < 1e-4


def test_baseline_comparison_gate():
    assert tg.baseline_comparison_gate({"score": 91, "tool_errors": 90, "tool_calls": 2723})["verdict"] == "PASS"
    r = tg.baseline_comparison_gate({"score": 90, "tool_errors": 132, "tool_calls": 3037})
    assert r["verdict"] == "FAIL" and "tool_error_rate_above_reference" in r["failures"]
    assert tg.baseline_comparison_gate({"score": 80, "tool_errors": 0, "tool_calls": 10})["failures"] == ["score_below_reference"]
    assert tg.baseline_comparison_gate({"score": 91, "tool_errors": 0, "tool_calls": 0})["verdict"] == "INCONCLUSIVE"
