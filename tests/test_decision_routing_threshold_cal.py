import ast
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/decision_routing_threshold_cal.py"
OUT = ROOT / "data/s2-dec19-pack3-20261219"
spec = importlib.util.spec_from_file_location("drtc", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SUITES = ["gpqa", "mmlu_pro", "livecodebench", "aime", "simpleqa", "usaco", "humaneval", "cruxeval", "hotpotqa"]


def test_no_suite_name_hardcoding():
    tree = ast.parse(SCRIPT.read_text())
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    for c in consts:
        assert c != "suite"
        for s in SUITES:
            assert s not in c.lower().split()
            assert c.lower() != s


def _q(i, suite):
    return {"correct": i % 3 != 0, "latency_ms": 1000 + i, "confidence": 0.5 + (i % 10) / 20,
            "confidence_source": m.CONF_SOURCE, "route": "frontdoor", "suite": suite}


def _trial(tid, ts, n, suite):
    return {"trial_id": tid, "timestamp": ts, "eval_details": {"question_results": [_q(i, suite) for i in range(n)]}}


def test_suite_name_invariance():
    a = [_trial(1706, "2026-12-18T18:00:00", 30, "gpqa"), _trial(1707, "2026-12-18T19:00:00", 30, "gpqa")]
    b = [_trial(1706, "2026-12-18T18:00:00", 30, "zzz"), _trial(1707, "2026-12-18T19:00:00", 30, "mmlu_pro")]
    reg = {1706: "post_BP_clean", 1707: "post_BP_clean"}
    assert m.extract_questions(a, reg) == m.extract_questions(b, reg)


def test_regime_separation():
    ts = [{"trial_id": 1, "timestamp": "2026-12-18T17:20:00"}, {"trial_id": 2, "timestamp": "2026-12-18T17:30:00"},
          {"trial_id": 3, "timestamp": "2026-12-18T17:50:00"}, {"trial_id": 4, "timestamp": "2026-12-18T18:10:00"}]
    r = m.classify_regime(ts, "2026-12-18T17:35:00")
    assert r == {1: "pre_BP_cache_poisoned", 2: "pre_BP_cache_poisoned", 3: "pre_BP_cache_poisoned", 4: "post_BP_clean"}
    assert set(m.classify_regime(ts, None).values()) == {"unknown"}


def test_sweep_monotone_and_override():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.3, 1, 400)
    cor = rng.random(400) < conf
    wall = rng.uniform(1, 10, 400)
    pts = m.sweep(conf, cor, wall)
    cov = [p["coverage"] for p in pts]
    assert all(a >= b for a, b in zip(cov, cov[1:]))
    assert pts[0]["tau"] == 0.40 and pts[-1]["tau"] == 0.95
    dis = rng.uniform(0, 1, 400)
    off = m.sweep(conf, cor, wall, disagree=dis, override=False)
    on = m.sweep(conf, cor, wall, disagree=dis, override=True, margin=0.3)
    tight = m.sweep(conf, cor, wall, disagree=dis, override=True, margin=0.1)
    for a, b, c in zip(off, on, tight):
        assert b["escalation_rate"] >= a["escalation_rate"] and c["escalation_rate"] >= b["escalation_rate"]
    assert m.escalate_mask([0.9], None, 0.5, override=True).tolist() == [False]


def test_pareto_and_select():
    pts = [{"tau": 1, "coverage": .9, "n_accepted": 200, "pass_rate_accepted": .6, "wall_mean_accepted_s": 10},
           {"tau": 2, "coverage": .8, "n_accepted": 200, "pass_rate_accepted": .7, "wall_mean_accepted_s": 8},
           {"tau": 3, "coverage": .7, "n_accepted": 200, "pass_rate_accepted": .65, "wall_mean_accepted_s": 12},
           {"tau": 4, "coverage": .2, "n_accepted": 200, "pass_rate_accepted": .99, "wall_mean_accepted_s": 1}]
    assert [p["tau"] for p in m.pareto_front(pts)] == [4]
    assert m.select_tau(pts)["tau"] == 2  # tau 4 violates coverage floor


def test_time_split_and_bootstrap():
    rows = [{"order": (t, i), "trial_id": t} for t in range(1, 11) for i in range(10)]
    cal, held, _ = m.time_split(rows)
    assert max(r["trial_id"] for r in cal) < min(r["trial_id"] for r in held)
    x = np.array([1.0] * 80 + [0.0] * 20)

    def f(idx):
        return x[idx].mean()

    a = m.paired_bootstrap(f, 100)
    b = m.paired_bootstrap(f, 100)
    assert a == b and a["n_boot"] >= 500 and a["lo"] < 0.8 < a["hi"]


def test_receipts():
    j = json.loads((OUT / "DECISION-ROUTING-THRESHOLD-CALIBRATION.json").read_text())
    md = (OUT / "DECISION-ROUTING-THRESHOLD-CALIBRATION.md").read_text()
    for k in ("schema", "regime_table", "schema_audit", "knowline_sweep_calibration", "pareto_calibration",
              "split", "elephant_override", "recommendations", "field_availability"):
        assert k in j
    assert j["n_boot"] >= 500 and j["split"]["leakage_free"] is True
    assert {"pre_BP_cache_poisoned", "post_BP_clean"} <= set(j["regime_table"])
    for txt in (json.dumps(j), md, SCRIPT.read_text()):
        assert not re.search(r"\d{12,19}", txt)
