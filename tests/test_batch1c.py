import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_batch1c as r

OPTS = [("a", "alpha desc"), ("b", "beta desc"), ("c", "gamma desc")]


def test_g5_one_option_per_prompt():
    seen = []

    def scorer(p):
        seen.append(p)
        return 1.0 if "Candidate answer: b" in p else 0.0
    s = r.score_options_separately(scorer, {"x": 1}, "Q?", OPTS)
    assert len(seen) == 3 and len(set(seen)) == 3
    for p, (lbl, d) in zip(seen, OPTS):
        assert d in p
        assert all(o[1] not in p for o in OPTS if o[0] != lbl)  # no sibling leakage
    assert max(s, key=s.get) == "b"


def test_order_invariance_zero_flip():
    row = r.audit_item(lambda p: 2.0 if "beta" in p else 0.0, "s", "Q?", OPTS, "b")
    assert row["pred_fwd"] == row["pred_rev"] == "b" and row["n_prompts"] == 6
    assert row["tvd"] < 1e-12 and row["correct"] == 1


def test_flip_rate_math():
    assert r.flip_rate(["a", "b", "c", "d"], ["a", "x", "c", "y"]) == 0.5
    assert r.flip_rate([], []) == 0.0


def test_metrics():
    assert r.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert r.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert r.auroc([0.5], [1]) is None
    assert r.compute_ece([1.0, 1.0], [1, 0]) == 0.5
    assert math.isclose(r.abstention_f1([0.3, 0.9, 0.4], [0, 1, 1]), 2 / 3, abs_tol=1e-6)


def test_gate_verdicts():
    assert r.gpu_plt1_verdict(81.0, 33.0, 200, 100)["verdict"] == "STAGE1_PASS"
    assert r.gpu_plt1_verdict(79.9, 35.4, 200, 100)["verdict"] == "NO-GO"
    assert r.gpu_plt1_verdict(85, 40.5, 200, 100)["verdict"] == "NO-GO"      # >5 pts away
    assert r.gpu_plt1_verdict(85, 40.4, 200, 100)["verdict"] == "STAGE1_PASS"
    assert r.gpu_plt1_verdict(85, 35.4, 150, 100)["verdict"] == "NO-GO"      # n too small
    assert r.gpu_plt1_verdict(None, None, 0)["verdict"] == "NO-GO"           # fail-closed
    assert r.gpu_plt1_verdict(85, 35.4, 200, 50)["verdict"] == "NO-GO"       # BCB n


def test_receipt_schema_and_suites(tmp_path):
    rows = [r.audit_item(lambda p: 0.0, "s", "Q?", OPTS, "a") for _ in range(3)]
    s = r.summarize(rows)
    for k in ("accuracy", "order_flip_rate", "abstention_f1", "ece", "auroc", "latency_ms"):
        assert k in s
    assert s["scoring_mode"] == "separate_option_independent_forward_pass"
    json.dumps(s)
    t16 = r.td16_items([{"context": {"o": 1}, "check": {"question": "q", "yes_if": "y", "no_if": "n"},
                         "label": 1}])
    assert t16[0]["gold"] == "yes" and [o[0] for o in t16[0]["options"]] == ["yes", "no"]
    t17 = r.td17_items([{"type": "choice", "state": {}, "question": "q", "options": {"a": "A", "b": "B"},
                         "label": "b"}, {"type": "other"}])
    assert len(t17) == 1 and t17[0]["gold"] == "b"
    f = tmp_path / "x.jsonl"
    f.write_text("hi")
    try:
        r.verify_fixture(f, r.TD16_SHA256)
        raise AssertionError("expected SystemExit")
    except SystemExit:
        pass
