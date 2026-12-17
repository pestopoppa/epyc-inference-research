import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "probe", Path(__file__).resolve().parents[1] / "scripts/analysis/spec_retree_and_ocyroe_probe.py")
P = importlib.util.module_from_spec(spec)
sys.modules["probe"] = P
spec.loader.exec_module(P)

HIST = P.build_history("t")
PROMPT = (7, 5, 4)


def run(arm, **kw):
    h = P.PairHistory("t", frozen=True)
    h.load(HIST.snapshot())
    return P.generate(arm, PROMPT, h, 12, 48, **kw)


def test_four_arm_equal_nodes():
    r = P.evaluate_arms(n_prompts=6)
    assert set(r["arms"]) == set(P.ARMS)
    for a in r["arms"].values():
        assert a["nodes_per_round_set"] == [12]
    assert r["arms"]["recovery_only"]["recoveries"] > 0


def test_default_off_recovery_exact_parity():
    base = run("exact_ak_dtree")["out"]
    assert run("recovery_only", recovery_override=False)["out"] == base
    assert run("guidance_only")["out"] == base
    r = P.evaluate_arms(n_prompts=6)["arms"]
    assert r["exact_ak_dtree"]["target_equivalent"] and r["guidance_only"]["target_equivalent"]
    assert not r["recovery_only"]["target_equivalent"]
    assert r["recovery_only"]["token_mismatch_vs_exact"] > 0


def _mini_tree(argmax_tok, sib):
    nodes = [P.Node(0, -1, -1, (5, 6))]
    nodes[0].tprobs = [0.0] * P.VOCAB
    nodes[0].tprobs[argmax_tok] = 0.6
    nodes[0].tprobs[sib] = 0.3
    nodes[0].children[sib] = 1
    nodes.append(P.Node(1, 0, sib, (5, 6, sib), state=P.gdn_step(0, sib)))
    nodes[1].tprobs = P.target_probs(nodes[1].path)
    return nodes


def _verify(nodes, **kw):
    cfg = P.Cfg(recovery=True, **kw)
    return P.verify_round(nodes, cfg, {(6, nodes[1].tok): 10}, 0)


def test_baseline_recovers_then_guards():
    assert _verify(_mini_tree(4, 3))[2]["recoveries"] == 1


def test_stop_and_syntax_guards():
    assert _verify(_mini_tree(0, 3))[2]["recoveries"] == 0  # target wants stop
    assert _verify(_mini_tree(4, 0))[2]["recoveries"] == 0  # candidate is stop
    assert _verify(_mini_tree(1, 3))[2]["recoveries"] == 0  # target wants syntax closer
    assert _verify(_mini_tree(4, 2))[2]["recoveries"] == 0  # candidate is syntax
    assert _verify(_mini_tree(0, 3))[2]["blocked"]["stop"] > 0


def test_prob_floor():
    assert _verify(_mini_tree(4, 3), prob_floor=0.5)[2]["recoveries"] == 0
    assert _verify(_mini_tree(4, 3), prob_floor=0.5)[2]["blocked"]["floor"] == 1
    assert _verify(_mini_tree(4, 3), prob_floor=0.2)[2]["recoveries"] == 1


def test_max_one_recovery_per_round():
    for arm in ("recovery_only", "combined"):
        g = run(arm)
        assert all(rd["recoveries"] <= 1 for rd in g["rounds"])
    g = run("recovery_only", max_rec=3)
    assert max(rd["recoveries"] for rd in g["rounds"]) <= 3


def test_gdn_rollback_parity():
    for arm in P.ARMS:
        assert run(arm)["gdn_parity"]
    g = run("combined")
    assert any(rd["recoveries"] for rd in g["rounds"])  # recovered branches covered


def test_pre_update_snapshot_no_leakage():
    h = P.PairHistory("t", frozen=False)
    h.observe(1, 2)
    snap = h.snapshot()
    h.observe(1, 2)
    assert snap[(1, 2)] == 1 and h.snapshot()[(1, 2)] == 2
    fr = P.PairHistory("t", frozen=True)
    fr.observe(1, 2)
    assert fr.snapshot() == {}
    # frozen history is unchanged by a full generation
    h2 = P.PairHistory("t", frozen=True)
    h2.load(HIST.snapshot())
    before = h2.snapshot()
    P.generate("combined", PROMPT, h2, 12, 24)
    assert h2.snapshot() == before
    # online: first-round decisions see no events from that round
    o = P.PairHistory("t", frozen=False)
    P.generate("recovery_only", PROMPT, o, 12, 1)
    assert sum(o.snapshot().values()) >= 1  # updated only after the round


def test_ocyroe_lse_parity():
    r = P.ocyroe_probe()
    assert r["n_cases"] == 45
    assert r["worst_max_abs_err"] < 1e-12 and r["worst_max_rel_err"] < 1e-8
    assert {c["topology"] for c in r["cases"]} == {"chain", "binary", "wide", "forest", "skewed"}
    pv = r["provenance"]
    assert pv["pdf_speedups_used"] is False and pv["anchored_html_substantive"] is False
    assert pv["pdf_text_truncated_at_chars"] == 60000


def test_receipt_deterministic():
    assert P.build_receipt() == P.build_receipt()
