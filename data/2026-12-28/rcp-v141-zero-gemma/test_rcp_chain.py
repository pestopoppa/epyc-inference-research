"""Targeted tests for run_rcp_chain (offline; dry-run mock only)."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rcp_chain as rc

PY = "/mnt/raid0/llm/epyc-orchestrator/.venv/bin/python"


@pytest.fixture(scope="module")
def corpus():
    return rc.load_corpus()


def test_disjoint_split_and_calibration(corpus):
    calib = rc.discover_calibration_ids()
    ev, pr = rc.split_disjoint(corpus, calib, 120, 60)
    ids_e, ids_p = {r["row_id"] for r in ev}, {r["row_id"] for r in pr}
    assert len(ev) == 120 and len(pr) == 60
    assert not ids_e & ids_p and not (ids_e | ids_p) & calib
    assert all(r["gold_label"] in ("accept", "reject") for r in ev + pr)
    assert len({r["domain"] for r in ev}) >= 4


def test_probe_set_refuses_overlap(corpus):
    _ev, pr = rc.split_disjoint(corpus, set(), 10, 10)
    with pytest.raises(rc.bp.ProbeSetError):
        rc.bp.build_probe_set(pr, seed=1, held_out_from={pr[0]["row_id"]})
    ps = rc.bp.build_probe_set(pr, seed=1)
    assert len(ps.probes) == 10 and set(ps.kind_counts()) <= set(rc.bp.KINDS)


def test_holm():
    out = rc.holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.5})
    assert out["a"]["p_holm"] == pytest.approx(0.03)
    assert out["b"]["p_holm"] == pytest.approx(0.04)
    assert out["c"]["p_holm"] == pytest.approx(0.5)
    assert out["a"]["reject"] and not out["c"]["reject"]


def test_mcnemar_and_quality_trial_statistic():
    assert rc.mcnemar_exact(0, 0) == 1.0
    assert rc.mcnemar_exact(0, 8) == pytest.approx(2 / 256)
    ref = [{"row_id": "x", "verdict": "accept", "gold": "accept"}, {"row_id": "y", "verdict": "accept", "gold": "reject"}]
    oth = [{"row_id": "x", "verdict": "reject", "gold": "accept"}, {"row_id": "y", "verdict": "reject", "gold": "reject"}]
    pr = rc.paired_vs(ref, oth)
    assert pr["acc_ref_only_right"] == 1 and pr["acc_other_only_right"] == 1
    assert pr["quality_trial_statistic"]["r_eff"] == 2 and pr["quality_trial_statistic"]["s"] == 0.0


def test_lb6_t_conservative():
    assert rc.lb6_gate(3.0, 0.10)["verdict"] == "GO"  # G=3
    assert rc.lb6_gate(1.9, 0.01)["verdict"] == "NO-GO"  # net < 2pp
    assert rc.lb6_gate(5.0, 0.26)["verdict"] == "NO-GO"  # >25% reduction
    assert not rc.lb6_gate(2.0, 0.10)["checks"]["G_ge_0.5pp_per_10pct"] is False  # G=2.0 passes
    assert not rc.lb6_gate(0.4, 0.10)["checks"]["G_ge_0.5pp_per_10pct"]  # G=0.4 fails
    assert rc.lb6_gate(2.0, 0.0)["G_unbounded"]


def test_lb6_boundary_go():
    g = rc.lb6_gate(2.0, 0.25)
    assert g["verdict"] == "GO" and g["G"] == pytest.approx(0.8)


def test_field_order_parity():
    p = rc.grammar_parity()
    assert p["same_fields_and_required"] and p["same_value_schemas"] and p["order_differs"]
    ef, vf = rc.field_order_gbnf(rc.EVIDENCE_FIRST), rc.field_order_gbnf(rc.VERDICT_FIRST)
    assert ef != vf
    root_e = next(ln for ln in ef.splitlines() if ln.startswith("root ::="))
    root_v = next(ln for ln in vf.splitlines() if ln.startswith("root ::="))
    assert root_e.index("decision") > root_e.index("blocking")
    assert root_v.index("decision") < root_v.index("blocking")


def _rec(verdict, gold, **kw):
    return dict(row_id=kw.pop("row_id", "r"), verdict=verdict, gold=gold, parse_fail=False, **kw)


def test_audit_flags_broken_grader():
    recs = [_rec("accept", "reject", row_id="a", confidence=0.97, raw="{}"),
            _rec("reject", "accept", row_id="b", confidence=0.6, ambiguous_tail=True)]
    m = rc.fa_fr_cr(recs)
    a = rc.audit_transcripts(recs, m, rerun_flips=2)
    assert a["trust"] == "REVIEW-TRANSCRIPTS-FIRST"
    assert any("re-run flips" in f for f in a["run_flags"])
    whys = {f["row_id"]: f["why"] for f in a["flagged"]}
    assert "high-confidence false_accept" in whys["a"] and any("ambiguous-tail" in w for w in whys["b"])


def test_fa_fr_abstention_denominator():
    recs = [_rec("accept", "reject"), _rec(None, "reject"), _rec("accept", "accept"), _rec("reject", "accept")]
    m = rc.fa_fr_cr(recs)
    assert m["FA_k_n"] == [1, 1] and m["FR_k_n"] == [1, 2] and m["n_abstained"] == 1


def test_a0_gates_deterministic():
    assert rc.gates_verdict({"candidate": "  ", "domain": "general"}) == "reject"
    assert rc.gates_verdict({"candidate": "def f(:\n  pass", "domain": "code"}) == "reject"
    assert rc.gates_verdict({"candidate": "42", "domain": "general"}) is None


def test_dry_run_all_exit0(tmp_path):
    p = subprocess.run([PY, "-I", str(Path(rc.__file__)), "--dry-run", "--box", "all", "--out-dir", str(tmp_path)],
                       check=False, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    for b in rc.BOXES:
        assert (tmp_path / f"{b}.json").exists()
    s = (tmp_path / "summary.json").read_text()
    assert '"zero_gemma": true' in s and "A4" not in s.split('"arms"')[1].split("]")[0]
