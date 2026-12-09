import importlib.util
import json
import pathlib

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmark/harness_lowbit_trace_census.py"
_s = importlib.util.spec_from_file_location("census", _p)
c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c)


def test_real_think_close_vs_im_end():
    r, a = c.real_boundary("abc</think>final")
    assert r == "abc" and a == "final"
    r, a = c.real_boundary("abc<|im_end|>tail")
    assert r is None


def test_non_termination_capped_no_close():
    a = c.analyze_trace("thinking forever " * 5, capped=True)
    assert a["non_termination"] and not a["has_real_think_close"]


def test_im_end_is_not_termination():
    a = c.analyze_trace("thinking<|im_end|>", capped=True)
    assert a["non_termination"] and a["im_end_without_think_close"]


def test_terminated_with_close_and_answer():
    a = c.analyze_trace("think 42 more</think>The answer is 42", answer="42", capped=True)
    assert not a["non_termination"] and a["final_answer_present"]


def test_close_without_answer_still_nonterm_when_capped():
    assert c.analyze_trace("think</think>", capped=True)["non_termination"]


def test_not_capped_not_nonterm():
    assert not c.analyze_trace("simple reasoning. answer 7", answer="7", capped=False)["non_termination"]


def test_ctir():
    assert c.ctir(300, 100) == 3.0
    assert c.ctir(None, 100) is None and c.ctir(5, 0) is None


def test_first_answer_commit_gap_and_spiral():
    pre = "a b c d e f g h i j "  # 10 tokens
    txt = pre + "so 42 is it " + "wait let me double check. " + "wait re-verify. " + "wait again " + "z " * 10 + "</think>42"
    a = c.analyze_trace(txt, answer="42", capped=False)
    assert a["first_answer_arrival_tokens"] == 11  # 10 tokens + 'so'
    assert a["commit_gap_tokens"] == a["reasoning_proxy_tokens"] - 11
    assert a["verification_spiral_hits"] >= 3 and a["verification_spiral"]


def test_no_spiral_before_answer():
    a = c.analyze_trace("wait wait wait. then 9 </think>9", answer="9")
    assert not a["verification_spiral"]


def test_single_letter_answer_needs_context():
    assert c.first_answer_char("A is a letter. nothing", "A") is None
    assert c.first_answer_char("so the answer is C ok", "C") is not None


def test_loop_onset_exact():
    unit = [f"t{i}" for i in range(20)]
    toks = unit + ["x"] * 5 + unit
    assert c.find_loop_onset(toks) == 20 + 5 + 20


def test_loop_outside_window_not_detected():
    unit = [f"t{i}" for i in range(20)]
    filler = [f"f{i}" for i in range(1100)]
    assert c.find_loop_onset(unit + filler + unit) is None
    filler2 = [f"f{i}" for i in range(1000)]
    assert c.find_loop_onset(unit + filler2 + unit) == 20 + 1000 + 20


def test_rescue_replay():
    rows = [
        dict(loop_onset_tokens=100, non_termination=True, first_answer_arrival_tokens=40, reasoning_proxy_tokens=1000),
        dict(loop_onset_tokens=100, non_termination=True, first_answer_arrival_tokens=None, reasoning_proxy_tokens=900),
        dict(loop_onset_tokens=50, non_termination=False, first_answer_arrival_tokens=None, reasoning_proxy_tokens=300),
        dict(loop_onset_tokens=None, non_termination=True, first_answer_arrival_tokens=5, reasoning_proxy_tokens=800),
    ]
    r = c.commit_on_loop_replay(rows)
    assert r["forced_token"] == "</think>"
    assert r["recoverable_nonterminated"] == 1 and r["tokens_saved_proxy"] == 900
    assert r["recoverable_fraction_of_looped_nonterminated"] == 0.5
    assert r["terminated_premature_cut_risk"] == 1


def test_verdict_thresholds():
    assert c.decide_verdict(5) == "INSUFFICIENT_ARCHIVED_TRACES"
    assert c.decide_verdict(40, None, None, None) == "INSUFFICIENT_ARCHIVED_TRACES"
    assert c.decide_verdict(40, 0.06, 1.0, 0.6) == "GO"
    assert c.decide_verdict(40, 0.0, 1.3, 0.6) == "GO"
    assert c.decide_verdict(40, 0.06, 1.0, 0.4) == "STOP"
    assert c.decide_verdict(40, 0.01, 1.0, 0.9) == "STOP"


def test_quant_family_detection():
    assert c.detect_quant("flashnext_ud_iq4xs_mtp") == "IQ4_XS"
    assert c.detect_quant("A4_qwen36_35b_a3b_q8") == "Q8_0"
    assert c.detect_quant("qwen3.8-27b") == "UNKNOWN"
    assert c.detect_family("A1_qwen35_122b_iq2m") == "122b"


def test_census_no_fabrication_and_unknown_excluded(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    rows = [{"arm": "foo_q8", "suite": "s", "id": "1", "response": "x 5 y</think>5", "extracted": "5", "completion_tokens": 10}]
    (d / "per_question.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "run2").mkdir()
    (tmp_path / "run2" / "per_question.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = c.run_census([str(tmp_path)])
    assert out["unique_files"] == 1 and len(out["duplicate_files_skipped"]) == 1
    assert out["total_traces_with_raw_text"] == 1
    assert out["verdict"] == "INSUFFICIENT_ARCHIVED_TRACES"
    q4 = [p for p in out["pair_census"] if p["lowbit_quant"] == "Q4_K_M"][0]
    assert q4["missing_raw_traces"]["lowbit_raw_text"] is True
