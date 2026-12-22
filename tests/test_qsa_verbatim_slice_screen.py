import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import qsa_verbatim_slice_screen as m  # noqa: E402


def _task(n=100, req=((40, 60),), mand=((8, 12),), qsa=None):
    texts = ["filler"] * n
    texts[10] = "def target_symbol"
    return {"block_texts": texts, "query": "target_symbol", "required_spans": [list(r) for r in req],
            "mandatory_spans": [list(x) for x in mand], "qsa_block_scores": qsa}


def test_causal_block_indexing():
    assert m.n_eligible_blocks(2) == 0
    assert m.n_eligible_blocks(3) == 1
    assert m.n_eligible_blocks(6) == 1
    assert m.n_eligible_blocks(7) == 2
    assert m.n_eligible_blocks(100, nb=5) == 5
    for t in range(0, 40):
        for b in range(12):
            assert m.is_eligible(b, t) == (4 * b + 3 <= t)
        assert sum(m.is_eligible(b, t) for b in range(12)) == min(12, m.n_eligible_blocks(t))


def test_parity_tolerance():
    assert m.parity_ok(1.0, 1.0009)
    assert not m.parity_ok(1.0, 1.01)
    assert m.parity_ok(0.0, 1e-3)
    assert not m.parity_ok(0.0, 1.1e-3)
    assert not m.parity_ok(1.0, float("nan"))
    assert m.parity_ok(1000.0, 1000.05)  # relative term


def test_grouping_4_vs_64():
    sc = [0.0] * 32
    sc[17] = 5.0
    assert len(m.group_spans(sc, 1)) == 32
    g = m.group_spans(sc, m.GROUP)
    assert [(s, e) for s, e, _ in g] == [(0, 16), (16, 32)]
    assert g[1][2] == 5.0 and g[0][2] == 0.0
    assert m.group_spans(sc, m.GROUP, "mean")[1][2] == 5.0 / 16
    assert m.GROUP * m.RATIO == 64


def test_mandatory_pins_survive_and_budget():
    sc = [float(i) for i in range(100)]  # prefers the tail
    kept = m.select_spans(m.group_spans(sc, 1), {8, 9, 10, 11}, 20, 100)
    assert {8, 9, 10, 11} <= kept and len(kept) == 20
    assert m.span_blocks([(33, 41)]) == {8, 9, 10}
    t = _task(qsa=sc)
    assert m.span_blocks(t["mandatory_spans"]) <= m.keep_set("pure_qsa", t, 0.1, 1)
    assert m.keep_set("pure_qsa", _task(qsa=None), 0.2, 1) is None  # NA, not zero


def test_baselines():
    t = _task(qsa=[0.0] * 100)
    bm = m.bm25_scores(t["block_texts"], t["query"])
    assert max(range(100), key=lambda i: bm[i]) == 10
    rec = m.keep_set("recency", t, 0.2, 1)
    assert rec == set(range(80, 100))
    dcp = m.keep_set("dcp6", t, 0.2, 1)
    assert 2 in dcp and 99 in dcp
    orc = m.keep_set("oracle", t, 0.2, 1)
    assert m.task_metrics(t, orc)["all_spans"] == 1.0
    assert m.task_metrics(t, rec)["all_spans"] == 0.0
    assert m.method_ranking("eg2", t) is None


def test_bootstrap_lb():
    assert m.cluster_bootstrap_lb95([0.1] * 20, [str(i) for i in range(20)], reps=200) > 0
    assert m.cluster_bootstrap_lb95([0.0, 0.2] * 10, [str(i) for i in range(20)], reps=200) < 0.1


def test_fail_closed_verdicts():
    full = dict(token_recall=0.97, all_span=0.92, delta_pp=6.0, lb95=0.01)
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=True, tasks_ok=True, **full)[0] == "GO"
    assert m.verdict_logic(provenance_ok=False, parity_ok_flag=True, tasks_ok=True, **full)[0] == "BLOCKED_PROVENANCE"
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=False, tasks_ok=True, **full)[0] == "BLOCKED_PARITY"
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=True, tasks_ok=False, **full)[0] == "BLOCKED_NO_EVIDENCE_TASKS"
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=True, tasks_ok=True)[0] == "BLOCKED_INCOMPLETE_METRICS"
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=True, tasks_ok=True, **{**full, "lb95": 0.0})[0] == "DROP"
    assert m.verdict_logic(provenance_ok=True, parity_ok_flag=True, tasks_ok=True, **{**full, "delta_pp": 4.9})[0] == "DROP"


def test_tasks_missing_blocks(tmp_path):
    ok, _, msg = m.a2_tasks(str(tmp_path / "none.json"))
    assert not ok and "fabricated" in msg


def test_signature_stable():
    assert m.sign({"a": 1, "b": 2}) == m.sign({"b": 2, "a": 1})
