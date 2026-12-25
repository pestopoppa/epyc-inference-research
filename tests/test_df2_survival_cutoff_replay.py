import copy
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "benchmark"))
import itertools

import df2_survival_cutoff_replay as m

LLAMA = "/mnt/raid0/llm/llama.cpp"
TV = [1.0 + 0.3 * k for k in range(9)]
CONCAVE = [1, 0.95, 0.9, 0.84, 0.77, 0.69, 0.6, 0.5, 0.39]
CONVEX = [1, 0.5, 0.3, 0.22, 0.18, 0.16, 0.15, 0.145, 0.14]


# ---------------- citations ----------------
def _show(path):
    return subprocess.run(["git", "-C", LLAMA, "show", f"{m.LLAMA_REV}:{path}"],
                          capture_output=True, text=True, check=True).stdout.splitlines()


@pytest.mark.skipif(not os.path.isdir(LLAMA), reason="llama.cpp checkout absent")
@pytest.mark.parametrize("path,line,needle", m.CITATIONS)
def test_citation_exact_line(path, line, needle):
    assert needle in _show(path)[line - 1]


def test_audit_json_citations_match_module():
    with open(os.path.join(ROOT, "data/s2-dec25-df2-survival-litetree-20261225/survival_cutoff_replay_audit.json")) as f:
        j = json.load(f)
    assert j["llama_rev"] == m.LLAMA_REV
    got = {(c["path"], c["line"]) for c in j["citations"]}
    assert got == {(p, ln) for p, ln, _ in m.CITATIONS}


# ---------------- 1. survival calibrator ----------------
def _rounds():
    import random
    rng = random.Random(7)
    out = []
    for g in range(200):
        for c, a in ((1, 0.9), (8, 0.75)):
            for _ in range(5):
                depth = rng.choice([4, 6, 8])
                acc = 0
                while acc < depth and rng.random() < a:
                    acc += 1
                out.append(m.Round(f"g{g}", c, depth, acc))
    return out


def test_split_disjoint_and_deterministic():
    r = _rounds()
    tr, ho = m.split_rounds(r, "salt")
    assert not ({x.group for x in tr} & {x.group for x in ho})
    assert m.split_rounds(r, "salt") == (tr, ho)


def test_leakage_rejected():
    r = _rounds()
    tr, ho = m.split_rounds(r, "salt")
    with pytest.raises(m.LeakageError):
        m.assert_no_leakage(tr, ho + [tr[0]])
    cal = m.SurvivalCalibrator(8).fit(tr)
    with pytest.raises(m.LeakageError):
        cal.evaluate(ho + [tr[0]])
    with pytest.raises(m.LeakageError):
        m.assert_no_leakage(tr, [])


def test_calibrator_monotone_and_heldout_accurate():
    tr, ho = m.split_rounds(_rounds(), "salt")
    cal = m.SurvivalCalibrator(8).fit(tr)
    for c in (1, 8):
        s = cal.survival(c)
        assert s[0] == 1.0 and all(a >= b for a, b in itertools.pairwise(s))
    assert cal.survival(1)[4] > cal.survival(8)[4]  # higher concurrency here = worse acceptance
    err = cal.evaluate(ho)
    assert all(e < 0.05 for e in err.values()), err
    # geometric truth check S(d)=a^d
    assert abs(cal.survival(1)[3] - 0.9 ** 3) < 0.05


def test_km_handles_censoring():
    rs = [m.Round("a", 1, 2, 2), m.Round("b", 1, 4, 1), m.Round("c", 1, 4, 4)]
    s, n = m.kaplan_meier(rs, 4)
    assert s[1] == 1.0 and n[3] == 1 and s[2] == pytest.approx(2 / 3)  # "a" censored at depth 2


def test_pava():
    assert m.pava_nonincreasing([1, 0.5, 0.7, 0.2], [1, 1, 1, 1]) == [1, 0.6, 0.6, 0.2]


def test_round_validation():
    with pytest.raises(ValueError):
        m.Round("x", 1, 3, 4)


# ---------------- 2. SpecFit ----------------
def test_reference_port_matches_cpp_unit_cases():
    # mirrors tests/test-p6-df2-single-sync.cpp:327-337 shapes
    costs = [1.0, 1.38, 1.72, 2.04, 2.34]
    assert m.reference_select_depth([0.99] * 4, 0, costs) == 4
    assert m.reference_select_depth([0.01] * 4, 0, costs) == 0
    assert m.reference_select_depth([0.01] * 4, 1, costs) == 1
    assert m.reference_select_depth([0.5] * 4, 0, costs[:4]) == -1  # fail-closed short table


def test_no_sunk_concave_marginal_agrees():
    assert m.sunk_cost_stop(CONCAVE, TV, 0.0, 8) == m.marginal_only_stop(CONCAVE, TV, 8) == 5


@pytest.mark.parametrize("surv,ts,ks,km", [(CONCAVE, 0.5, 6, 5), (CONCAVE, 2.0, 8, 5),
                                           (CONVEX, 0.5, 2, 1), (CONVEX, 2.0, 5, 1)])
def test_exact_divergence(surv, ts, ks, km):
    r = m.divergence_report(surv, TV, ts, 8)
    assert (r["k_sunk"], r["k_marginal"]) == (ks, km)
    assert r["rate_sunk"] > r["rate_marginal"]


def test_sunk_policy_is_global_optimum():
    for surv in (CONCAVE, CONVEX):
        for ts in (0, 0.3, 1, 3):
            k = m.sunk_cost_stop(surv, TV, ts, 8)
            best = max(m.throughput(surv, j, ts, TV) for j in range(9))
            assert m.throughput(surv, k, ts, TV) == pytest.approx(best)


def test_dflash2_table_mapping_equals_sunk_policy():
    for surv in (CONCAVE, CONVEX):
        probs = [surv[d] / surv[d - 1] for d in range(1, 9)]
        for ts in (0.0, 0.5, 2.0):
            tab, d0 = m.dflash2_costs_as_specfit_table(TV, ts)
            assert m.reference_select_depth(probs, 0, tab, True, d0) == m.sunk_cost_stop(surv, TV, ts, 8)
        # verify-only table (sunk dropped) reproduces the sunk-blind choice, not the optimum
        assert m.reference_select_depth(probs, 0, TV, True, 0.0) == m.sunk_cost_stop(surv, TV, 0.0, 8)


def test_specfit_fail_closed():
    with pytest.raises(ValueError):
        m.sunk_cost_stop(CONCAVE, TV[:5], 0.1, 8)
    with pytest.raises(ValueError):
        m.sunk_cost_stop(CONCAVE, TV, float("nan"), 8)
    with pytest.raises(ValueError):
        m.sunk_cost_stop(CONCAVE, [0.0] + TV[1:], 0.1, 8)


def test_n_min_respected():
    assert m.sunk_cost_stop(CONVEX, TV, 0.0, 8, n_min=3) >= 3
    assert m.marginal_only_stop(CONVEX, TV, 8, n_min=3) >= 3


# ---------------- 3. rs_replay guard ----------------
U = m.UbatchSeq


def test_chain_allowed():
    m.validate_rs_replay("qwen35", [U((10, 11, 12)), U((13,))], n_rs_seq=8)
    m.validate_rs_replay("qwen35moe", [U((5, 6), (-1, 0))], 8, allow_parent_ptr_chain=True)


@pytest.mark.parametrize("u", [
    U((10, 11, 11), (-1, 0, 0)),     # two children of node 0
    U((10, 11, 12), (-1, 0, 0)),     # parent != prev
    U((10, 12)),                     # skipped position
    U((10, 11, 12), (-1, -1, 1)),    # second root
    U(()),
])
def test_tree_rejected(u):
    with pytest.raises(m.GuardReject):
        m.validate_rs_replay("qwen35", [U((1,)), u], 8, allow_parent_ptr_chain=True)


def test_any_parent_pointer_rejected_by_default():
    with pytest.raises(m.GuardReject, match="1248"):
        m.validate_rs_replay("qwen35", [U((5, 6), (-1, 0))], 8)


def test_width_and_arch():
    with pytest.raises(m.GuardReject):
        m.validate_rs_replay("qwen35", [U(tuple(range(10)))], 8)
    with pytest.raises(m.GuardReject):
        m.validate_rs_replay("llama", [U((1,))], 8)
    with pytest.raises(m.GuardReject):
        m.validate_rs_replay("qwen4exp", [U((1,))], 8)


def _ple(**kw):
    base = {"n_embd_r": 3 * 1024, "ssm_d_conv": 4, "ple_conv_state": 2 * 4 * 512, "ple_conv_kernel": 3,
                "ple_ngram_size": 4, "n_rs_seq": 8, "replay_row_r": 1024 * 12, "replay_row_p": 512 * 17,
                "logits_on_sha": "ab", "logits_off_sha": "ab"}
    base.update(kw)
    return m.PleParityEvidence(**base)


def test_qwen4exp_ple_parity():
    ev = _ple()
    assert ev.expected_rows() == (1024 * 12, 512 * 17)
    m.validate_rs_replay("qwen4exp", [U((1, 2))], 8, ple_parity=ev)
    for bad in (_ple(logits_off_sha="cd"), _ple(replay_row_p=512 * 16), _ple(logits_on_sha="", logits_off_sha="")):
        with pytest.raises(m.GuardReject):
            m.validate_rs_replay("qwen4exp", [U((1, 2))], 8, ple_parity=bad)
    with pytest.raises(m.GuardReject):  # parity never overrides the tree guard
        m.validate_rs_replay("qwen4exp", [U((1, 1), (-1, -1))], 8, ple_parity=ev)


# ---------------- 4. LiteTree fixture ----------------
def _fx():
    stop = {"max_tokens": 4, "stop": ["</s>"], "eos_ids": [2], "ignore_eos": False}
    runs = [{"p0": [5, 6, 7], "p1": [8, 2]} for _ in range(2)]
    return {"prompts": ["p0", "p1"], "arms": [
        {"name": "litetree", "role": "treatment", "seed": 42, "sampling": {"temperature": 0},
         "stop": dict(stop), "runs": copy.deepcopy(runs)},
        {"name": "dflash2", "role": "control", "seed": 42, "sampling": {"temperature": 0},
         "stop": dict(stop), "runs": copy.deepcopy(runs)}]}


def test_fixture_ok():
    assert m.validate_litetree_fixture(_fx()) == []


@pytest.mark.parametrize("mut,needle", [
    (lambda f: f["arms"].pop(1), "no control"),
    (lambda f: f["arms"][1].update(seed=43), "no paired control"),
    (lambda f: f["arms"][0]["stop"].update(max_tokens=5), "stop-condition"),
    (lambda f: f["arms"][0]["runs"][1].update(p0=[5, 6, 9]), "seed reproduction"),
    (lambda f: f["arms"][0].update(runs=f["arms"][0]["runs"][:1]), ">=2 runs"),
    (lambda f: [r.update(p0=[5, 6, 9]) for r in f["arms"][0]["runs"]], "not lossless"),
    (lambda f: f["arms"][0].update(seed=None), "seed not an explicit int"),
    (lambda f: [r.update(p1=[1, 1, 1, 1, 1]) for a in f["arms"] for r in a["runs"]], "exceeds max_tokens"),
    (lambda f: [r.pop("p1") for r in f["arms"][1]["runs"]], "prompt set"),
])
def test_fixture_violations(mut, needle):
    f = _fx()
    mut(f)
    errs = m.validate_litetree_fixture(f)
    assert any(needle in e for e in errs), errs
