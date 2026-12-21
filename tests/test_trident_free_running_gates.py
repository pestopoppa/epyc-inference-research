"""Tests for TRIDENT free-running gates (T1-T6)."""
import copy
import importlib.util
import json
import pathlib

_P = pathlib.Path(__file__).resolve().parents[1] / "scripts/kernel_rnd/dist_gate/trident_free_running_gates.py"
_spec = importlib.util.spec_from_file_location("trident_gates", _P)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def arm(tokens, accl, step, think=True, ieos=False):
    return {"enable_thinking": think, "ignore_eos": ieos, "tokens": tokens, "accl": accl, "step_ms": step}


def payload():
    boots = []
    for i in range(3):
        boots.append({"boot": f"b{i}",
                      "natural": {"baseline": arm(1000, 1.0, 10.0), "candidate": arm(1000, 1.3, 10.5)},
                      "forced": {"baseline": arm(1000, 1.0, 10.0, ieos=True),
                                 "candidate": arm(1000, 1.35, 10.5, ieos=True)}})
    paired = [{"id": f"p{i}", "baseline": i % 2 == 0, "candidate": i % 2 == 0} for i in range(40)]
    return {
        "boots": boots,
        "hygiene": {"baseline": {"n": 100, "unclosed_think": 1, "cap_hits": 2, "stutter_loops": 1},
                    "candidate": {"n": 100, "unclosed_think": 1, "cap_hits": 2, "stutter_loops": 1}},
        "paired": paired,
        "batch_sweep": {str(B): {"baseline_step_ms": 10.0, "candidate_step_ms": 10.2,
                                 "baseline_accl": 1.0, "candidate_accl": 1.3} for B in (1, 2, 4)},
        "d2h": {"syncs_per_round": 1.0, "host_sync_latency_share": 0.02},
        "dpo": {"beta": 0.5, "lambda": 1.0},
    }


def test_clean_pass():
    r = g.evaluate_trident_gates(payload())
    assert r["verdict"] == "PASS", r["reasons"]
    assert set(r["gates"]) == {f"T{i}" for i in range(1, 7)}


def test_forced_decode_false_positive():
    p = payload()
    for b in p["boots"]:
        b["natural"]["candidate"] = arm(1000, 1.0, 10.0)
        b["forced"]["candidate"] = arm(1000, 1.2, 10.0, ieos=True)
    r = g.evaluate_trident_gates(p)
    assert r["gates"]["T1"]["verdict"] == "FAIL"
    assert r["gates"]["T1"]["forced_decode_false_positive"] is True
    assert r["verdict"] == "FAIL"


def test_t1_flags():
    p = payload()
    p["boots"][0]["natural"]["candidate"]["ignore_eos"] = True
    assert g.gate_t1_natural_eos_accl(p["boots"])["verdict"] == "FAIL"
    p = payload()
    p["boots"][0]["natural"]["baseline"]["enable_thinking"] = False
    assert g.gate_t1_natural_eos_accl(p["boots"])["verdict"] == "FAIL"
    p = payload()
    del p["boots"][0]["natural"]["candidate"]["ignore_eos"]
    assert g.gate_t1_natural_eos_accl(p["boots"])["verdict"] == "INCONCLUSIVE"


def test_t2_few_boots_and_illusory():
    p = payload()
    assert g.gate_t2_decomposed_wall_time(p["boots"][:2])["verdict"] == "INCONCLUSIVE"
    for b in p["boots"]:  # shorter tokens only; accL/step flat
        b["natural"]["candidate"] = arm(800, 1.0, 10.0)
    r = g.gate_t2_decomposed_wall_time(p["boots"])
    assert r["verdict"] == "FAIL" and "illusory" in r["reasons"][0]


def test_t2_step_overhead_cancels():
    p = payload()
    for b in p["boots"]:
        b["natural"]["candidate"] = arm(900, 1.3, 13.0)
    assert g.gate_t2_decomposed_wall_time(p["boots"])["verdict"] == "FAIL"


def test_t3_regressions():
    for key in ("unclosed_think", "cap_hits", "stutter_loops"):
        p = payload()
        p["hygiene"]["candidate"][key] = 20
        assert g.gate_t3_hygiene_counters(p["hygiene"])["verdict"] == "FAIL", key


def test_t3_text_stutter():
    assert g.count_2gram_stutter("a b " * 5 + "end") == 1
    assert g.count_2gram_stutter("a b c d e f") == 0
    p = payload()
    p["hygiene"] = {"baseline": {"texts": ["fine text"] * 10},
                    "candidate": {"texts": ["x y " * 6, "<think> open"] + ["ok"] * 8}}
    r = g.gate_t3_hygiene_counters(p["hygiene"])
    assert r["verdict"] == "FAIL"
    assert r["rates"]["stutter_loops"]["candidate_count"] == 1


def test_t4_mcnemar():
    assert abs(g.mcnemar_exact_p(0, 10) - 2 * 0.5 ** 10) < 1e-12
    paired = [{"id": f"p{i}", "baseline": True, "candidate": False} for i in range(15)]
    paired += [{"id": f"q{i}", "baseline": True, "candidate": True} for i in range(25)]
    r = g.gate_t4_paired_mcnemar_power(paired)
    assert r["verdict"] == "FAIL" and r["discordant_b"] == 15 and r["delta_pp"] < 0
    assert "MDE" in r["power_statement"] and r["mde_pp"] > 0
    assert g.gate_t4_paired_mcnemar_power(paired[:5])["verdict"] == "INCONCLUSIVE"
    # improvement is not a fail
    flip = [{"id": x["id"], "baseline": x["candidate"], "candidate": x["baseline"]} for x in paired]
    assert g.gate_t4_paired_mcnemar_power(flip)["verdict"] == "PASS"


def test_t4_strict_power():
    p = [{"id": f"p{i}", "baseline": i < 15, "candidate": i < 15 or i % 5 == 0} for i in range(30)]
    assert g.gate_t4_paired_mcnemar_power(p)["verdict"] == "PASS"
    r = g.gate_t4_paired_mcnemar_power(p, {"strict_power": True, "max_mde_pp": 1.0})
    assert r["verdict"] == "INCONCLUSIVE"


def test_t5_batches():
    p = payload()
    del p["batch_sweep"]["4"]
    assert g.gate_t5_batch_step_ms_sweep(p["batch_sweep"])["verdict"] == "INCONCLUSIVE"
    p = payload()
    p["batch_sweep"]["2"]["candidate_step_ms"] = 14.0
    assert g.gate_t5_batch_step_ms_sweep(p["batch_sweep"])["verdict"] == "FAIL"
    p = payload()
    p["batch_sweep"]["4"]["candidate_accl"] = 1.0
    p["batch_sweep"]["4"]["candidate_step_ms"] = 10.0
    assert g.gate_t5_batch_step_ms_sweep(p["batch_sweep"])["verdict"] == "FAIL"


def test_t6():
    assert g.gate_t6_d2h_sync_budget({"syncs_per_round": 2.0})["verdict"] == "FAIL"
    assert g.gate_t6_d2h_sync_budget({"syncs_per_round": 1.0, "host_sync_latency_share": 0.5})["verdict"] == "FAIL"
    assert g.gate_t6_d2h_sync_budget({})["verdict"] == "INCONCLUSIVE"


def test_dpo_guard():
    assert g.dpo_beta_lambda_guard(0.20, 0.80)["verdict"] == "FAIL"
    assert g.dpo_beta_lambda_guard(0.5, 1.0)["verdict"] == "PASS"
    p = payload()
    del p["d2h"]
    p["dpo"] = {"beta": 0.20, "lambda": 0.80}
    r = g.evaluate_trident_gates(p)
    assert r["verdict"] == "FAIL"
    assert any(x.startswith("DPO:") for x in r["reasons"])


def test_mcnemar_large_n_no_overflow():
    p_val = g.mcnemar_exact_p(600, 600)
    assert abs(p_val - 1.0) < 1e-6
    assert g.mcnemar_exact_p(700, 500) < 1e-8


def test_overall_inconclusive():
    p = payload()
    del p["d2h"]
    assert g.evaluate_trident_gates(p)["verdict"] == "INCONCLUSIVE"


def test_cli_roundtrip(tmp_path, capsys):
    f = tmp_path / "t.json"
    f.write_text(json.dumps(payload()))
    assert g.main([str(f)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"
    bad = copy.deepcopy(payload())
    bad["d2h"]["syncs_per_round"] = 3
    f.write_text(json.dumps(bad))
    assert g.main([str(f)]) == 1
    assert g.main([]) == 2
