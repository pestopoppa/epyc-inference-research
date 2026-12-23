import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts/colab_prep"))
"""Torch-free unit tests for run_prl_jolt_pilot.py."""
import math
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_TR = os.environ.get("PRL_TRAINER_DIR", "/tmp/prl_trainer346")
if (Path(_TR) / "distill_dwc_cdopd_trainer.py").exists() and not (HERE / "distill_dwc_cdopd_trainer.py").exists():
    sys.path.append(_TR)

import run_prl_jolt_pilot as R

needs_trainer = pytest.mark.skipif(
    __import__("importlib").util.find_spec("distill_dwc_cdopd_trainer") is None, reason="trainer module not on path")


# ---------------------------------------------------------------- advantages / rewards
def test_group_adv_centered_and_scaled():
    a = R.group_centered_advantage([1.0, 0.0, 0.0, 0.0])
    assert abs(sum(a)) < 1e-9 and a[0] > 0 > a[1]
    assert abs(a[0] - 0.75 / (math.sqrt(0.1875) + 1e-6)) < 1e-9


def test_group_adv_zero_std_and_empty():
    assert R.group_centered_advantage([0, 0, 0, 0]) == [0.0] * 4
    assert R.group_centered_advantage([1, 1]) == [0.0, 0.0]
    assert R.group_centered_advantage([]) == []


def test_prl_reward_product_and_leak_zero():
    assert R.prl_pedagogical_reward(1, 0.6, False) == pytest.approx(0.6)
    assert R.prl_pedagogical_reward(1, 0.6, True) == 0.0
    assert R.prl_pedagogical_reward(0, 0.9, False) == 0.0


def test_jolt_teacher_advantage_sign_and_beta_T():
    # student finds teacher tokens LESS likely (-3 vs teacher -1) -> penalty beta_T * -2
    a = R.jolt_teacher_token_advantages(1.0, [-3.0, -1.0], [-1.0, -1.0])
    assert a[0] == pytest.approx(1.0 - 0.002) and a[1] == pytest.approx(1.0)
    assert R.BETA_T == 0.001 and R.BETA_S == 0.1


def test_jolt_student_advantage_sign_and_beta_S():
    # teacher more likely than student on student's tokens -> positive dense bonus
    a = R.jolt_student_token_advantages(0.5, [-1.0, -2.0], [-2.0, -2.0])
    assert a[0] == pytest.approx(0.5 + 0.1 * 1.0) and a[1] == pytest.approx(0.5)
    b = R.jolt_student_token_advantages(0.5, [-4.0], [-1.0])
    assert b[0] == pytest.approx(0.5 - 0.3)


def test_jolt_advantage_clipping_and_pairing():
    a = R.jolt_student_token_advantages(1.0, [100.0, -100.0], [0.0, 0.0])
    assert a == [5.0, -5.0]
    t, s = R.jolt_plus_token_advantages(0.2, [0.0], [0.0], -0.2, [0.0, 0.0], [0.0, 0.0])
    assert t == [0.2] and s == [-0.2, -0.2]


def test_jolt_step_kl_mean():
    assert R.jolt_step_kl([[-1.0, -1.0], [-2.0]], [[-2.0, -2.0], [-2.0]]) == pytest.approx(2 / 3)
    assert R.jolt_step_kl([], []) == 0.0


# ---------------------------------------------------------------- split
def test_split_zero_overlap_deterministic():
    ids = [f"t{i}" for i in range(250)]
    tr, ho = R.deterministic_train_holdout_split(ids, 200)
    assert len(tr) == 200 and len(ho) == 50 and not set(tr) & set(ho)
    tr2, ho2 = R.deterministic_train_holdout_split(list(reversed(ids)), 200)
    assert tr == tr2 and ho == ho2


# ---------------------------------------------------------------- stats
def test_mcnemar_exact():
    assert R.mcnemar_exact_p(0, 0) == 1.0
    assert R.mcnemar_exact_p(5, 5) == 1.0
    assert R.mcnemar_exact_p(0, 10) == pytest.approx(2 / 1024)
    assert R.mcnemar_exact_p(3, 1) == pytest.approx(2 * (1 + 4) / 16)


def test_paired_stats_and_bootstrap_ci():
    base = [False] * 40
    cand = [True] * 12 + [False] * 28
    s = R.compute_paired_stats(base, cand)
    assert s["delta_pp"] == pytest.approx(30.0) and s["cand_only"] == 12 and s["base_only"] == 0
    assert s["ci_low_pp"] > 10 and s["ci_high_pp"] < 50 and s["mcnemar_p"] < 0.001
    assert R.compute_paired_stats(base, cand) == s  # seeded determinism
    z = R.compute_paired_stats(base, base)
    assert z["delta_pp"] == 0 and z["ci_low_pp"] == 0 == z["ci_high_pp"] and z["mcnemar_p"] == 1.0
    with pytest.raises(ValueError):
        R.compute_paired_stats([True], [True, False])


# ---------------------------------------------------------------- verdict / G1-A
def _stats(lift, ci_lo, easy=0.0):
    def mk(d, lo):
        return {"delta_pp": d, "ci_low_pp": lo, "ci_high_pp": d + 5}
    return {"holdout_pass1": mk(lift, ci_lo), "holdout_pass4": mk(lift, ci_lo), "easy_pass1": mk(easy, easy - 5)}


def _m(lift, ci_lo, easy=0.0, kld=0.01, leak=0.0, killed=False):
    return {"killed": killed, "stats": _stats(lift, ci_lo, easy), "kld_mean_nats": kld, "holdout_leak_rate": leak}


def test_verdict_go_conditional_drop():
    assert R.arm_verdict(_m(12, 6))["verdict"] == "GO"
    assert R.arm_verdict(_m(12, 4))["verdict"] == "CONDITIONAL"
    assert R.arm_verdict(_m(3, 0.5))["verdict"] == "CONDITIONAL"
    assert R.arm_verdict(_m(3, -1))["verdict"] == "DROP"


def test_verdict_safety_gates_force_drop():
    assert R.arm_verdict(_m(20, 10, easy=-5.1))["verdict"] == "DROP"
    assert R.arm_verdict(_m(20, 10, easy=-5.0))["verdict"] == "GO"
    assert R.arm_verdict(_m(20, 10, kld=0.0501))["verdict"] == "DROP"
    assert R.arm_verdict(_m(20, 10, leak=0.06))["verdict"] == "DROP"
    assert R.arm_verdict(_m(20, 10, killed=True))["verdict"] == "DROP"


def test_overall_verdict_ignores_control():
    v = R.evaluate_pilot_verdict({"sft_priv": _m(30, 20), "prl": _m(2, -1), "jolt_plus": _m(6, 1)})
    assert v["best_arm"] == "jolt_plus" and v["verdict"] == "CONDITIONAL"
    v = R.evaluate_pilot_verdict({"sft_priv": _m(30, 20), "prl": _m(12, 6), "jolt_plus": _m(15, 6)})
    assert v["best_arm"] == "jolt_plus" and v["verdict"] == "GO"


def test_g1a_prl_waives_raw_floor_with_three_part_guard():
    g = R.evaluate_g1a_guard(self_teacher=True, all_train_base_fail=True, demo_leak_rate=0.02, kl_killed=False,
                             row_mean_median_nll_bits=0.1, kld_mean_nats=0.01, easy_delta_pp=-1.0)
    assert g["passed"] and not g["floor_applied"]  # 0.1 bits would fail the raw floor but is waived
    for kw, reason in [({"all_train_base_fail": False}, "part1_base_pass8_nonzero"), ({"kl_killed": True}, "part2_kl_drift_kill"),
                       ({"demo_leak_rate": 0.06}, "part2_leak_gt_5pct"), ({"kld_mean_nats": 0.2}, "part3_kld_or_easy_retention"),
                       ({"easy_delta_pp": -6.0}, "part3_kld_or_easy_retention")]:
        args = {"self_teacher": True, "all_train_base_fail": True, "demo_leak_rate": 0.0, "kl_killed": False, "kld_mean_nats": 0.01, "easy_delta_pp": 0.0}
        args.update(kw)
        g = R.evaluate_g1a_guard(**args)
        assert not g["passed"] and reason in g["reasons"]


def test_g1a_external_distillation_keeps_raw_floor():
    assert R.evaluate_g1a_guard(self_teacher=False, all_train_base_fail=True, row_mean_median_nll_bits=0.5)["passed"]
    g = R.evaluate_g1a_guard(self_teacher=False, all_train_base_fail=True, row_mean_median_nll_bits=0.49)
    assert not g["passed"] and g["floor_applied"]


def test_g1a_part3_pending_before_eval():
    g = R.evaluate_g1a_guard(self_teacher=True, all_train_base_fail=True, demo_leak_rate=0.0)
    assert g["part3_pending"] and g["passed"]


# ---------------------------------------------------------------- misc math
def test_kld_and_nll_summaries():
    s = R.kld_stats_from_positions([0.0, 0.01, 0.02, 0.03])
    assert s["mean_nats"] == pytest.approx(0.015) and s["mean_bits"] == pytest.approx(0.015 / math.log(2)) and s["n_positions"] == 4
    assert R.kld_stats_from_positions([])["mean_nats"] == 0.0
    n = R.nll_bits_summary([[math.log(2)] * 2, [3 * math.log(2)]])
    assert n["token_median_bits"] == pytest.approx(1.0) and n["row_mean_median_bits"] == pytest.approx(2.0)


@needs_trainer
def test_trainer_leak_and_surprisal_gate_integration():
    assert R.is_leaked("Using the provided solution, ...") and not R.is_leaked("def f(x): return x")
    w = R._T().prl_surprisal_weights([0.1, 5.0], kappa=1.0, logp_threshold=-2.0)
    assert w[0] > w[1] and sum(w) / 2 == pytest.approx(1.0)


# ---------------------------------------------------------------- phase 0 / checkpoints / wall clock
def _tasks(n, journal=0):
    return [{"id": f"q{i}", "prompt": f"p{i}", "journal_all_fail": i < journal} for i in range(n)]


def test_screen_orders_journal_first_stops_at_target_and_resumes(tmp_path):
    cands = _tasks(20)
    cands[15]["journal_all_fail"] = True
    seen_order = []

    def gen_fn(tasks):
        seen_order.extend(t["id"] for t in tasks)
        return [["x"] * 8 for _ in tasks]

    def eval_fn(pairs):  # q5.. fail all; others have one pass
        return [{"passed": (t["id"] in ("q0", "q1") and i % 8 == 0), "feedback": "fb"} for i, (_, t) in enumerate(pairs)]

    saved = []
    st = R.screen_candidates(cands, gen_fn, eval_fn, lambda t, fb: "C:" + "|".join(fb), {}, target=5, chunk=4, save_fn=lambda s: saved.append(len(s["screened_ids"])))
    assert seen_order[0] == "q15"
    assert len(st["all_fail_tasks"]) == 5 and all(t["base_pass_count"] == 0 for t in st["all_fail_tasks"])
    assert st["all_fail_tasks"][0]["privileged_context"] == "C:fb|fb"
    assert saved and len(st["screened_ids"]) < 20
    n0 = len(st["screened_ids"])
    st2 = R.screen_candidates(cands, gen_fn, eval_fn, lambda t, fb: "", st, target=7, chunk=4)
    assert len(st2["all_fail_tasks"]) == 7 and len(set(st2["screened_ids"])) == len(st2["screened_ids"]) >= n0


def test_screen_exhausts_candidates():
    st = R.screen_candidates(_tasks(3), lambda ts: [["x"] * 8 for _ in ts], lambda ps: [{"passed": False} for _ in ps], lambda t, f: "c", {}, target=240)
    assert len(st["all_fail_tasks"]) == 3


def test_build_dataset_gates():
    tasks = [{"id": f"q{i}", "prompt": "p", "privileged_context": "c", "base_pass_count": 0} for i in range(245)]
    ds = R.build_dataset({"all_fail_tasks": tasks, "n_screened": 400}, {"easy_retention": [{"qid": f"e{i}"} for i in range(50)], "general_kld_prompts": ["a", {"prompt": "b"}]}, 200, 42)
    assert len(ds["train_tasks"]) == 200 and len(ds["holdout_tasks"]) == 45 and len(ds["easy_tasks"]) == 40
    assert ds["general_prompts"] == ["a", "b"]
    assert not {t["id"] for t in ds["train_tasks"]} & {t["id"] for t in ds["holdout_tasks"]}
    with pytest.raises(R.PilotGateError, match="INSUFFICIENT"):
        R.build_dataset({"all_fail_tasks": tasks[:230]}, {}, 200, 42)
    bad = [dict(t) for t in tasks]
    for t in bad:
        t["base_pass_count"] = 1
    with pytest.raises(R.PilotGateError, match="part 1"):
        R.build_dataset({"all_fail_tasks": bad}, {}, 200, 42)


def test_checkpoint_skip_when_done_and_rerun_when_not(tmp_path):
    wall = R.WallClock(1.0)
    calls = []

    def fn():
        calls.append(1)
        return {"x": 1}
    rec, skipped = R.run_phase_if_needed(tmp_path, "a.json", fn, wall, "a")
    assert not skipped and rec["done"] and len(calls) == 1
    rec, skipped = R.run_phase_if_needed(tmp_path, "a.json", fn, wall, "a")
    assert skipped and len(calls) == 1
    R.write_json(tmp_path / "b.json", {"done": False, "partial": 1})
    _, skipped = R.run_phase_if_needed(tmp_path, "b.json", fn, wall, "b")
    assert not skipped and len(calls) == 2
    (tmp_path / "c.json").write_text("{corrupt")
    assert R.load_done(tmp_path, "c.json") is None


def test_wall_clock_guard_blocks_new_phase_but_not_skipped(tmp_path):
    t = [0.0]
    wall = R.WallClock(6.5, clock=lambda: t[0])
    wall.check("ok")
    t[0] = 6.5 * 3600
    with pytest.raises(R.WallClockExceeded):
        wall.check("arm")
    R.write_json(tmp_path / "a.json", {"done": True})
    _, skipped = R.run_phase_if_needed(tmp_path, "a.json", dict, wall, "a")
    assert skipped
    with pytest.raises(R.WallClockExceeded):
        R.run_phase_if_needed(tmp_path, "z.json", dict, wall, "z")
    assert not (tmp_path / "z.json").exists()


def test_constants_match_rulings():
    assert (R.STUDENT_LORA, R.TEACHER_LORA, R.LR, R.EPOCHS) == ((32, 64), (16, 32), 2e-5, 3)
    assert R.ROLLOUTS_PER_PROBLEM * 200 == 1600 and 25 * R.B_PROBLEMS * 8 == 1600 and 800 + 800 == 1600
    assert R.LEAK_MAX == 0.05 and R.KLD_MAX_NATS == 0.05 and R.EASY_MAX_REGRESSION_PP == -5.0
    assert R.ARM_ORDER == ("sft_priv", "prl", "jolt_plus")


def test_phase3_with_synthetic_arms(tmp_path):
    ds = {"holdout_tasks": [{"id": f"h{i}"} for i in range(40)], "easy_tasks": [{"id": f"e{i}"} for i in range(40)]}
    base = {"holdout_pass1": {f"h{i}": False for i in range(40)}, "holdout_pass4": {f"h{i}": False for i in range(40)},
            "easy_pass1": {f"e{i}": i < 30 for i in range(40)}}

    def ev(k):
        return {"holdout_pass1": {f"h{i}": i < k for i in range(40)}, "holdout_pass4": {f"h{i}": i < k for i in range(40)},
                "easy_pass1": base["easy_pass1"], "kld_mean_nats": 0.01, "holdout_leak_rate": 0.0}
    R.write_json(tmp_path / "arm_sft_priv.json", {"done": True, "killed": False, "eval": ev(2), "demo_leak_rate": 0.5})
    R.write_json(tmp_path / "arm_prl.json", {"done": True, "killed": False, "eval": ev(12), "demo_leak_rate": 0.0, "train": {"kl_drift": {"killed": False}}})
    R.write_json(tmp_path / "arm_jolt_plus.json", {"done": True, "killed": True})
    out = R.phase3(tmp_path, ds, base)
    assert out["verdict"]["verdict"] == "GO" and out["verdict"]["best_arm"] == "prl"
    assert out["verdict"]["per_arm"]["jolt_plus"]["verdict"] == "DROP"
    assert "prl_vs_sft_priv" in out["pairwise"] and out["arms"]["prl"]["g1a"]["passed"]
