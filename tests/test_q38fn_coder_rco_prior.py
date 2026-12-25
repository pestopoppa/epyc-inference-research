import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/benchmark"))
import q38fn_coder_rco_prior as m

DS = Path(m.DS41F_PATH)
needs_ds = pytest.mark.skipif(not DS.exists(), reason="DS41F dump absent")
SYN = """# Tensor count: 4
blk.0.ffn_gate_exps.weight: IQ1_S
blk.0.ffn_up_exps.weight: IQ1_S
blk.0.ffn_down_exps.weight: IQ1_S
blk.1.ffn_gate_exps.weight: IQ1_S
blk.1.ffn_up_exps.weight: IQ1_M
blk.1.ffn_down_exps.weight: IQ2_XXS
blk.1.ffn_gate_exps.weight[3]: IQ3_S
blk.1.ffn_gate_exps.weight[4]: 
"""


def test_parser_synthetic():
    p = m.parse_allocation(SYN)
    assert len(p["tensors"]) == 6 and p["experts"]["blk.1.ffn_gate_exps.weight"] == {3: "IQ3_S", 4: ""}
    assert not m.check_gate_up_tied(p["tensors"])["invariant_holds"]
    with pytest.raises(ValueError):
        m.parse_allocation("garbage line")


@needs_ds
def test_ds41f_invariants():
    s = m.summarize_ds41f(m.parse_file(DS))
    assert s["tensor_count"] == 1043
    assert s["gate_up_tied"]["fraction"] == 1.0
    assert s["down_vs_gate_up"]["invariant_holds"]
    assert s["final_block"]["final_block"] == 39 and s["final_block"]["invariant_holds"]
    assert s["dense_floor"]["invariant_holds"]


def test_glm_schedules():
    g = m.summarize_glm()
    for r in g.values():
        assert r["invariant_down_more_high"] and r["sums_match_routed_blocks"]
    assert g["IQ1_M"]["gate_up"] == [53, 22] and g["IQ1_M"]["down"] == [44, 31]
    assert g["IQ2_XXS"]["gate_up"] == [54, 21] and g["IQ2_XXS"]["down"] == [42, 33]


@needs_ds
def test_json_schema_and_q38fn():
    t = m.build_table()
    assert t["schema"] == "epyc.rco_prior_table.v1" and t["compatible_with"] == "epyc.gguf_recipe_scorer.v1"
    q = t["models"]["q38fn_coder"]
    if q["allocation_present"]:
        assert q["kept_experts_per_layer_min"] == q["kept_experts_per_layer_max"] == 256
        assert q["gate_up_tied"]["invariant_holds"]
    f = ROOT / "data/2026-12-25/rco_tensor_allocation_priors.json"
    assert json.loads(f.read_text())["schema"] == m.SCHEMA_VERSION


def test_metadata_validator_and_fit():
    r = m.validate_q38fn_coder_metadata(256, int(29.6e9), int(28.8e9))
    assert r["ok"] and r["shard2_placement"] == "host_ram" and r["gpu_headroom_bytes"] > 0
    with pytest.raises(ValueError):
        m.validate_q38fn_coder_metadata(512, int(29.6e9), int(28.8e9))
    with pytest.raises(ValueError):
        m.validate_q38fn_coder_metadata(255, int(29.6e9), int(28.8e9))
    with pytest.raises(ValueError):  # shard1 alone too big for 64 GiB
        m.validate_q38fn_coder_metadata(256, 66 * m.GIB, int(28.8e9))
    with pytest.raises(ValueError):
        m.validate_q38fn_coder_metadata(256, 0, 1)


def _res(c=1.0, g=1.0, v=1.0, kc=0.0, kg=0.0, kv=0.0, floor=0.001):
    return {"scores": {"coding": {"swe": c}, "general": {"gen": g}, "vision": {"img": v}},
            "kld": {"coding": kc, "general": kg, "vision": kv}, "aa_floor": floor}


def test_ab_role_gated():
    base = _res(80, 70, 60)
    ok = m.evaluate_q38fn_coder_ab(base, _res(79.2, 70, 60, 0.005, 0.005, 0.005))
    assert ok["general_purpose_admissible"]
    gen_bad = m.evaluate_q38fn_coder_ab(base, _res(79.2, 50, 60, 0.005, 0.005, 0.005))
    assert gen_bad["admitted_roles"] == ["coding", "vision"] and not gen_bad["general_purpose_admissible"]
    assert gen_bad["roles"]["general"]["verdict"] == "FAIL"
    vis = m.evaluate_q38fn_coder_ab(base, _res(80, 70, 20, 0.0, 0.0, 0.0))
    assert vis["roles"]["coding"]["verdict"] == "PASS" and vis["roles"]["vision"]["verdict"] == "FAIL"


def test_ab_fail_closed():
    base = _res(80, 70, 60)
    bad = _res(80, 70, 60, 0.5, 0.0, 0.0)
    assert m.evaluate_q38fn_coder_ab(base, bad)["roles"]["coding"]["verdict"] == "FAIL"
    missing = _res(80, 70, 60)
    del missing["scores"]["vision"]
    r = m.evaluate_q38fn_coder_ab(base, missing)
    assert r["roles"]["vision"]["measured"] is False and not r["general_purpose_admissible"]
    nan = _res(80, 70, 60, kc=float("nan"))
    assert m.evaluate_q38fn_coder_ab(base, nan)["roles"]["coding"]["verdict"] == "FAIL"
    assert m.evaluate_q38fn_coder_ab({}, {})["admitted_roles"] == []
