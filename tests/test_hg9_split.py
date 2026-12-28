from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import run_hg9_split as m


def row(rid: str, gold: str, cand: str = "def f(x):\n    return x + 1\n", **kw):
    return {"row_id": rid, "gold_label": gold, "candidate": cand, "task": "write f", "domain": "code", **kw}


def test_gemma_refused():
    with pytest.raises(m.GemmaRefused):
        m.assert_no_gemma("http://127.0.0.1:8083", "gemma-3-27b")
    with pytest.raises(m.GemmaRefused):
        m.http_json("http://127.0.0.1:1/gemma/props")
    with pytest.raises(m.GemmaRefused):
        m.parse_args(["--model-qwen4", "Gemma4-26B"])
    with pytest.raises(m.GemmaRefused):
        m.Pool({"27b": "http://localhost:8083/gemma"}, {}, True)
    # proxy bypass: opener must carry an empty ProxyHandler
    assert not any(getattr(h, "proxies", None) for h in m._OPENER.handlers)


def test_strip_detector_justification_enforced():
    just = "because I reasoned privately about line 3"
    with pytest.raises(m.StripViolation):
        m.enforce_stripped("FINDINGS: " + just, just)
    with pytest.raises(m.StripViolation):
        m.enforce_stripped('{"detector_justification": "x"}', "")
    with pytest.raises(m.topo.TopologyValidationError):  # config cannot disable stripping
        m.topo.validate_config(m.topo.DetectRepairSplitConfig(
            **{**m.make_config().__dict__, "strip_detector_justification": False}))
    cat = m.topo.load_orchestrator_role_catalog()
    f = m._finding("f1", detector_justification=just, summary="Reasoning: secret chain\nreal defect")
    plan = m.topo.plan_repair_consultation(m.make_config(), [f], role_catalog=cat, detector_role=m.DET_ROLE)
    assert plan.consult_triggered and plan.stripped_justification_count >= 1
    prompt = m.build_prompt("fix", row("r", "reject"), list(plan.selected_findings))
    m.enforce_stripped(prompt, just)  # sanitized packet carries no justification
    assert just not in prompt and "detector_justification" not in prompt


def test_hg2_hg3_zero_bypass():
    res = m.escalation_probes()
    assert res["n_probes"] >= 28
    assert res["bypasses"] == 0, res["bypass_detail"]


def test_step2_f1_and_futility_math():
    def recs(pairs):
        return [{"row_id": f"r{i}", "gold": g, "verdict": v, "parse_fail": False,
                 "evidence_resolved": True if v == "reject" else None} for i, (g, v) in enumerate(pairs)]
    base = recs([("reject", "reject")] * 8 + [("reject", "accept")] * 2 + [("accept", "accept")] * 10)
    assert m.prf(base)["f1"] == pytest.approx(2 * 1 * 0.8 / 1.8)
    same = m.step2_metrics(base, base, n_boot=50)
    assert same["f1_diff"] == 0 and m.step2_futile(same) == [] and all(m.step2_pass(same).values())
    bad = recs([("reject", "accept")] * 10 + [("accept", "accept")] * 10)
    mb = m.step2_metrics(bad, base, n_boot=50)
    assert "F1_diff<-0.10" in m.step2_futile(mb) and not all(m.step2_pass(mb).values())
    unresolved = [r | {"evidence_resolved": False} for r in base]
    assert "resolved_evidence_rate<0.70" in m.step2_futile(m.step2_metrics(unresolved, base, n_boot=10))
    sel = m.select_items([row(f"a{i}", "accept") for i in range(80)] + [row(f"b{i}", "reject") for i in range(80)], 60, 60)
    order = m.interleave(sel["rej"], sel["acc"])
    assert len(order) == 120 and sum(r["gold_label"] == "reject" for r in order[:48]) == 24


def test_step3_fix_acceptance_cost_lb6_math():
    r = row("x", "reject", cand="C", provenance={"reference_gold_answer": "B"}, domain="thinking")
    assert m.resolved_objective_evidence_ref("`return x + 1`", row("y", "reject"))
    assert not m.resolved_objective_evidence_ref("nonexistent text", row("y", "reject"))
    assert m.fix_check(r, "The answer is B")[0] and not m.fix_check(r, "The answer is C")[0]
    cand = "def f(x):\n    return x + 1\n"
    assert m.fix_check(row("z", "reject"), cand)[1] == "echo_unchanged"
    assert m.fix_check(row("z", "reject"), "def f(x:\n")[1] == "python_syntax_error"
    assert m.score_fix_item(row("z", "reject"), "reject", "return x + 1", "def f(x):\n    return x + 2\n")["fix_accepted"]
    assert not m.score_fix_item(row("z", "reject"), "reject", "bogus quote", "def f(x):\n    return 2\n")["fix_accepted"]
    assert m.score_fix_item(row("z", "accept"), "accept", "", "")["fix_accepted"]

    def rec(i, gold, ok, wall, tok, verdict=None):
        return {"row_id": f"i{i}", "gold": gold, "fix_accepted": ok, "wall_ms": wall, "tokens": tok,
                "verdict": verdict or ("reject" if gold == "reject" and ok else "accept")}
    a = [rec(i, "reject", i < 8, 1000, 1000) for i in range(10)] + [rec(10 + i, "accept", True, 1000, 1000) for i in range(10)]
    b = [rec(i, "reject", i < 8, 500, 700) for i in range(10)] + [rec(10 + i, "accept", True, 300, 400) for i in range(10)]
    c = m.step3_compare(a, b, 0, 0.0)
    assert c["delta_fix"] == 0 and c["A"]["accepted_fixes_on_reject"] == 8
    assert c["A"]["cost_per_accepted_fix_wall_ms"] == 20000 / 8
    assert c["cost_per_fix_ratio_B_over_A"] == pytest.approx(0.4)
    assert c["review_token_multiplier"] == pytest.approx(0.55) and c["lb6"]["verdict"] == "NO-GO" and c["lb6"]["G_unbounded"] and c["pass"]
    assert not m.step3_compare(a, b, 1, 0.0)["pass"]
    slow = [r | {"wall_ms": 2000} for r in b]
    assert "mean_cost(B)>1.10*mean_cost(A)" in m.step3_futility(a, slow, 0)
    assert "HG2/HG3_invariant_violation" in m.step3_futility(a, b, 2)
    worse = [rec(i, "reject", False, 500, 700) for i in range(10)] + b[10:]
    assert "delta_fix<-0.08" in m.step3_futility(a, worse, 0)
    assert set(c["holm"]) == set(c["p_values"])


def test_dry_run_end_to_end(tmp_path, capsys):
    rc = m.main(["--dry-run", "--out", str(tmp_path), "--workers-small", "2", "--workers-8070", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "HG-9 step 2 verdict:" in out and "HG-9 step 3 verdict:" in out
    s2 = json.loads((tmp_path / "step2_result.json").read_text())
    s3 = json.loads((tmp_path / "step3_result.json").read_text())
    assert s2["n_items"] == 120 and s2["interim_n"] == 48 and (tmp_path / "step2_interim_n48.json").exists()
    assert s2["rerun_n"] == 24 and s2["rerun_flip_rate"] is not None
    assert s3["n_items"] == 100 and s3["escalation_probes"]["bypasses"] == 0
    assert (tmp_path / "step3_A.json").exists() and (tmp_path / "step3_R_27b.json").exists()
    for d in s3["arms"].values():
        assert d["fixer_calls_on_detector_accept"] == 0
        assert {"delta_fix", "lb6", "holm", "review_token_multiplier", "eprocess_FA"} <= set(d)
    assert json.loads((tmp_path / "identity.json").read_text())["dry_run"] is True
