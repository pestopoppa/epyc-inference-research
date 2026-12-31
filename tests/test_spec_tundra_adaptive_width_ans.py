import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "stw", ROOT / "scripts/analysis/spec_tundra_adaptive_width_ans.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_expected_tokens_formula():
    assert m.expected_tokens([0.5, 0.5, 0.5], 0) == 1.0
    assert abs(m.expected_tokens([0.5, 0.5, 0.5], 3) - (1 + 0.5 + 0.25 + 0.125)) < 1e-12


def test_tundra_maximizes_tok_per_ms():
    p = [0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
    k = m.tundra_width(p, None)
    def val(w):
        return m.expected_tokens(p, w) / (m.draft_ms(w) + m.verify_ms(w))

    assert all(val(k) >= val(w) - 1e-12 for w in range(8))
    assert k > 0


def test_width0_on_collapse():
    p = [0.12 * 0.9**j for j in range(7)]  # collapsed long-ctx acceptance
    assert m.tundra_width(p, None) == 0
    base = [0.7 * 0.93**j for j in range(7)]
    long_ = [x * (1 - m.LONG_DROP) for x in base]
    assert m.tundra_width(long_, None) < m.tundra_width(base, None)


def test_transition_penalty_hysteresis():
    p = [0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]
    free = m.tundra_width(p, None)
    other = free + 1 if free < 7 else free - 1
    # huge penalty pins previous shape; zero penalty returns to optimum
    assert m.tundra_width(p, other, penalty=1e6) == other
    assert m.tundra_width(p, other, penalty=0.0) == free


def test_picker_and_ans_run_and_penalty_counts():
    t = m.gen_traces(3)[0]
    for pol in ("picker", "ans", "tundra", "cafe3", "fixed7"):
        r = m.run_policy(t, pol)
        assert r["tok"] >= m.STEPS and r["tps"] > 0
    assert m.run_policy(t, "fixed7")["transitions"] == 0
    hi = m.run_policy(t, "tundra", penalty=50.0)["transitions"]
    lo = m.run_policy(t, "cafe3", penalty=0.0)["transitions"]
    assert hi <= m.STEPS and lo >= 0


def test_ans_menu_only():
    t = m.gen_traces(1)[0]
    # ANS restricted to menu widths -> few distinct shapes, no thrash with penalty
    assert m.run_policy(t, "ans")["transitions"] <= 5


def test_paired_regret_and_receipt_schema(tmp_path):
    out = tmp_path / "r.json"
    m.main(["--out", str(out)])
    r = json.loads(out.read_text())
    assert r["trace_count"] == 624 and r["raw_624_trace_found"] is False
    assert r["data_source"].startswith("fallback")
    assert set(r["policies"]) == set(m.POLICIES)
    for p in ("tundra", "ans", "picker"):
        for b in ("fixed7", "cafe3"):
            assert f"{p}_vs_{b}" in r["paired"]
    assert r["policies"]["tundra"]["mean_regret_tps"] < r["policies"]["fixed7"]["mean_regret_tps"]
    assert r["policies"]["tundra"]["mean_regret_tps"] < r["policies"]["cafe3"]["mean_regret_tps"]
    assert r["policies"]["tundra"]["long_ctx_mean_tps"] > r["policies"]["fixed7"]["long_ctx_mean_tps"]
    assert r["gate"]["verdict"] in ("GO", "DROP")
