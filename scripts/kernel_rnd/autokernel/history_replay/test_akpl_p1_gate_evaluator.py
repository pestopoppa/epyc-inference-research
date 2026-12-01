"""Tests for AKPL-P1 pure-function gate evaluator, zero-LLM verdict filer, coordination patch, and replay."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autokernel.history_replay import akpl_p1_gate_evaluator as ev

POLICY = ev.load_kld_policy()
BENCH_FLOORS = ev.default_bench_floors()
PPL_CONTRACT = ev.default_ppl_contract()
FUTILITY_CFG = ev.default_futility_cfg()
OK_END = {"rc": "0", "reason": "complete"}

REPO_ROOT = Path(__file__).resolve().parents[4]
PATCH_PATH = REPO_ROOT / "data" / "c26-campaign-20261130" / "akpl_p1_coordination_d9_pending.patch"
RECEIPT_PATH = REPO_ROOT / "data" / "c26-campaign-20261130" / "AKPL-P1.json"
EPYC_ROOT = Path("/workspace")


def _eval(result, **kw):
    kw.setdefault("kld_policy", POLICY)
    kw.setdefault("bench_floors", BENCH_FLOORS)
    kw.setdefault("ppl_contract", PPL_CONTRACT)
    kw.setdefault("futility_cfg", FUTILITY_CFG)
    kw.setdefault("ended", OK_END)
    return ev.evaluate_result(result, **kw)


# ---------------------------------------------------------------------------
# 1. Purity, determinism, and schema contract
# ---------------------------------------------------------------------------

def test_evaluate_is_pure_deterministic_and_schema_valid():
    raw = {
        "at": "2026-11-23T12:00:00Z",
        "verdict": "PASS",
        "kld": {
            "q27b": {"mean_kld": 0.0005, "ppl_rel": 0.0002},
            "q38fn_info_only": {"same_top1_pct": 95.1},
        },
    }
    snap = copy.deepcopy(raw)
    v1 = _eval(raw, row="c18-fold-gpu-20261123")
    v2 = _eval(raw, row="c18-fold-gpu-20261123")
    assert raw == snap
    assert v1 == v2
    assert ev.validate_verdict(v1) == []
    assert v1["schema"] == "epyc.akpl.verdict.v1"
    assert v1["llm_turns"] == 0
    assert v1["verdict"] == "PASS"
    assert v1["filed_verdict"] == "pass"
    assert v1["gate_id"] == "all_gates_pass"
    assert v1["policy_decided"] is True
    assert v1["thresholds"]["kld.27b.max"] == 0.003
    assert v1["thresholds"]["dppl.27b.max"] == 0.5
    assert v1["thresholds"]["top1.q38fn.min"] == 93.0
    assert v1["observed"]["q38_27b.mean_kld"] == 0.0005
    assert v1["observed"]["q38fn.same_top_pct"] == 95.1
    assert len(v1["checks"]) == 3
    json.dumps(v1, allow_nan=False)


def test_validate_verdict_catches_contract_violations():
    good = _eval({"verdict": "PASS"}, row="x-gpu-20261123")
    assert ev.validate_verdict(good) == []
    bad_turns = dict(good, llm_turns=1)
    assert any("llm_turns" in e for e in ev.validate_verdict(bad_turns))
    bad_verdict = dict(good, verdict="MAYBE")
    assert any("verdict" in e for e in ev.validate_verdict(bad_verdict))
    bad_nan = dict(good, observed={"x": float("nan")})
    assert any("non-finite" in e for e in ev.validate_verdict(bad_nan))


# ---------------------------------------------------------------------------
# 2. Per-gate FAIL tests (KLD, dPPL, top-1, PPL contract, bench, serving)
# ---------------------------------------------------------------------------

def test_fail_kld_27b_max_overrides_declared_pass():
    r = {"at": "2026-11-23", "verdict": "PASS", "gates": {"27B": {"mean_kld": 0.0041, "ppl_rel": 0.001}}}
    v = _eval(r, row="c18-fold-cpu-20261123")
    assert v["verdict"] == "FAIL" and v["filed_verdict"] == "fail"
    assert v["gate_id"] == "kld.27b.max"
    assert v["thresholds"]["kld.27b.max"] == 0.003
    assert v["observed"]["q38_27b.mean_kld"] == 0.0041
    assert v["policy_decided"] is True and v["llm_turns"] == 0


def test_fail_dppl_27b_max():
    r = {"at": "2026-11-23", "verdict": "PASS", "gates": {"27B": {"mean_kld": 0.0001, "ppl_rel": 0.008}}}
    v = _eval(r, row="c18-fold-gpu-20261123")
    assert v["verdict"] == "FAIL" and v["gate_id"] == "dppl.27b.max"
    assert v["thresholds"]["dppl.27b.max"] == 0.5
    assert v["observed"]["q38_27b.abs_dppl_pct"] == 0.8


def test_fail_top1_q38fn_min_fraction_normalized():
    r = {"at": "2026-11-23", "verdict": "KEEP", "gates": {"Q38FN": {"top1_agree": 0.92}}}
    v = _eval(r, row="y-gpu-20261123")
    assert v["verdict"] == "FAIL" and v["gate_id"] == "top1.q38fn.min"
    assert v["thresholds"]["top1.q38fn.min"] == 93.0
    assert v["observed"]["q38fn.same_top_pct"] == 92.0


def test_fail_dppl_q38fn_cpu_max():
    r = {"at": "2026-11-23", "verdict": "PASS", "gates": {"Q38FN": {"dppl_pct": 0.75, "same_top1_pct": 96.0}}}
    v = _eval(r, row="y-cpu-20261123")
    assert v["verdict"] == "FAIL" and v["gate_id"] == "dppl.q38fn.max"
    assert v["thresholds"]["dppl.q38fn.max"] == 0.5


def test_fail_ppl_contract_floor_098_and_rel_bar():
    r1 = {"at": "2026-11-23", "verdict": "PASS", "ppl_contract": {"agreement": 0.96, "ppl_rel": 0.001}}
    v1 = _eval(r1, row="p-cpu-20261123")
    assert v1["verdict"] == "FAIL" and v1["gate_id"] == "ppl.contract.floor_098"
    assert v1["thresholds"]["ppl.contract.floor_098"] == 0.98
    assert v1["observed"]["ppl_contract.agreement"] == 0.96

    r2 = {"at": "2026-11-23", "verdict": "PASS", "ppl_contract": {"agreement": 0.99, "ppl_rel": 0.007}}
    v2 = _eval(r2, row="p-cpu-20261123")
    assert v2["verdict"] == "FAIL" and v2["gate_id"] == "ppl.contract.rel_bar"
    assert v2["thresholds"]["ppl.contract.rel_bar"] == 0.005

    r3 = {"at": "2026-11-23", "verdict": "PASS", "ppl_contract": {"agreement": 0.99, "ppl_rel": 0.002}}
    v3 = _eval(r3, row="p-cpu-20261123")
    assert v3["verdict"] == "PASS" and v3["gate_id"] == "all_gates_pass"


def test_serving_row_geomean_and_per_cell_floor_c20_shape():
    # Exact c20-fold-cpu-20261123-r2 shape: geomean passes, P2/P3 cell_min fails
    r = {
        "at": "2026-11-23",
        "verdict": "PASS",
        "geomean": 1.0343,
        "cells": {"P2": {"ratio": 0.9655}, "P3": {"ratio": 0.9591}, "D1": {"ratio": 1.10}},
        "rule": {"geomean_min": 0.995, "cell_min": 0.98},
    }
    v = _eval(r, row="c20-fold-cpu-20261123-r2")
    assert v["verdict"] == "FAIL" and v["gate_id"] == "serving.speed_floor"
    assert v["thresholds"]["serving.speed_floor.cell_min"] == 0.98
    assert v["observed"]["serving.cell.P2.ratio"] == 0.9655

    r_gm = {"at": "2026-11-23", "verdict": "PASS", "geomean": 0.990, "rule": {"geomean_min": 0.995}}
    v_gm = _eval(r_gm, row="c15-fold-cpu-20261123")
    assert v_gm["verdict"] == "FAIL" and v_gm["gate_id"] == "serving.speed_floor"


# ---------------------------------------------------------------------------
# 3. Bench & serving speed floors: PASS / NOISE / FAIL
# ---------------------------------------------------------------------------

def test_bench_speed_floor_pass_noise_fail_and_model_scoping():
    floors = BENCH_FLOORS["floors"]
    assert ev.speed_floor_pct(floors, "tg128", 5) == 2.422
    assert ev.speed_floor_pct(floors, "pp512", 9) == round(2.175 / 3.0, 4)

    base_sp = {"surface": "tg128", "pairs": 5, "model": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"}

    v_pass = _eval({"verdict": "KEEP", "speed": {**base_sp, "effect_pct": 3.5}}, row="b-gpu")
    assert v_pass["verdict"] == "PASS" and v_pass["gate_id"] == "all_gates_pass"

    v_noise_pos = _eval({"verdict": "KEEP", "speed": {**base_sp, "effect_pct": 1.0}}, row="b-gpu")
    assert v_noise_pos["verdict"] == "NOISE" and v_noise_pos["filed_verdict"] == "fail"
    assert v_noise_pos["gate_id"] == "bench.speed_floor"

    v_noise_neg = _eval({"verdict": "KEEP", "speed": {**base_sp, "effect_pct": -1.0}}, row="b-gpu")
    assert v_noise_neg["verdict"] == "NOISE" and v_noise_neg["gate_id"] == "bench.speed_floor"

    v_fail = _eval({"verdict": "KEEP", "speed": {**base_sp, "effect_pct": -3.5}}, row="b-gpu")
    assert v_fail["verdict"] == "FAIL" and v_fail["gate_id"] == "bench.speed_floor"

    # Unmatched model must NOT borrow the 1.5B calibration
    v_other = _eval({"verdict": "KEEP", "speed": {**base_sp, "model": "other.gguf", "effect_pct": 1.0}}, row="b-gpu")
    assert v_other["verdict"] == "PASS" and v_other["checks"] == []


def test_serving_speed_floor_pass_noise_fail_and_uncalibrated():
    v_pass = _eval({"serving": {"calibrated": True, "effect_pct": 3.2, "floor_pct": 1.5}}, row="s-cpu")
    assert v_pass["verdict"] == "PASS" and v_pass["gate_id"] == "all_gates_pass"

    v_noise = _eval({"serving": {"calibrated": True, "effect_pct": 0.9, "floor_pct": 1.5}}, row="s-cpu")
    assert v_noise["verdict"] == "NOISE" and v_noise["gate_id"] == "serving.speed_floor"

    v_fail = _eval({"serving": {"calibrated": True, "effect_pct": -2.5, "floor_pct": 1.5}}, row="s-cpu")
    assert v_fail["verdict"] == "FAIL" and v_fail["gate_id"] == "serving.speed_floor"

    v_uncal = _eval({"serving": {"calibrated": False, "effect_pct": 5.0, "floor_pct": 1.5}}, row="s-cpu")
    assert v_uncal["verdict"] == "FUTILITY" and v_uncal["gate_id"] == "serving.uncalibrated_floor"


# ---------------------------------------------------------------------------
# 4. Futility stops (declared stop_reason, futility block, and live look)
# ---------------------------------------------------------------------------

def test_futility_stop_declared_and_live_paired_look():
    v1 = _eval({"stop_reason": "futility", "futility": {"decision": "futile", "bound_pct": -0.8, "bar_pct": 1.2}})
    assert v1["verdict"] == "FUTILITY" and v1["filed_verdict"] == "inconclusive"
    assert v1["gate_id"] == "futility.stop"
    assert v1["observed"]["futility.bound_pct"] == -0.8
    assert v1["thresholds"]["futility.bar_pct"] == 1.2

    # Live paired look: candidate ~2% slower than anchor, bar +1.5%, sigma 0.4%, z 3.5 -> bound < 1.5 -> FUTILITY
    v2 = _eval(
        {"anchor_samples": [100.0, 100.0, 100.0, 100.0], "candidate_samples": [98.0, 98.1, 97.9, 98.0]},
        futility_cfg={"sigma_pair_pct": 0.4, "bar_pct": 1.5, "z": 3.5, "min_pairs": 2},
    )
    assert v2["verdict"] == "FUTILITY" and v2["gate_id"] == "futility.stop"
    assert v2["observed"]["futility.k"] == 4
    assert v2["observed"]["futility.bound_pct"] < 1.5

    # Strong positive candidate -> does not trigger futility
    v3 = _eval(
        {"verdict": "KEEP", "anchor_samples": [100.0, 100.0, 100.0], "candidate_samples": [105.0, 105.2, 104.8]},
        futility_cfg={"sigma_pair_pct": 0.4, "bar_pct": 1.5, "z": 3.5, "min_pairs": 2},
    )
    assert v3["verdict"] == "PASS" and v3["gate_id"] != "futility.stop"


# ---------------------------------------------------------------------------
# 5. Fail-closed on missing / NaN / Inf / invalid thresholds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_result",
    [
        {"at": "2026-11-23", "verdict": "PASS", "gates": {"27B": {"mean_kld": float("nan")}}},
        {"at": "2026-11-23", "verdict": "PASS", "gates": {"27B": {"mean_kld": "NaN"}}},
        {"at": "2026-11-23", "verdict": "PASS", "ppl_contract": {"agreement": float("inf")}},
        {"at": "2026-11-23", "verdict": "PASS", "speed": {"surface": "tg128", "pairs": 5, "effect_pct": float("-inf"),
                                                           "model": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M"}},
        {"at": "2026-11-23", "verdict": "PASS", "geomean": float("nan"), "rule": {"geomean_min": 0.995}},
    ],
)
def test_fail_closed_on_nan_or_inf_metrics(bad_result):
    v = _eval(bad_result, row="x-gpu-20261123")
    assert v["verdict"] == "FAIL" and v["gate_id"] == "fail_closed.non_finite_metric"
    assert ev.validate_verdict(v) == []
    json.dumps(v, allow_nan=False)


def test_fail_closed_on_invalid_threshold_and_missing_metric():
    v_bad_t = ev.evaluate_result(
        {"verdict": "PASS"},
        kld_policy=POLICY,
        bench_floors=BENCH_FLOORS,
        ppl_contract={"agreement_floor": float("nan"), "ppl_rel_bar": 0.005},
    )
    assert v_bad_t["verdict"] == "FAIL" and v_bad_t["gate_id"] == "fail_closed.invalid_threshold"

    v_missing_m = _eval({"at": "2026-11-23", "ppl_contract": {"agreement": None}}, row="m-cpu-20261123")
    assert v_missing_m["verdict"] == "FUTILITY" and v_missing_m["gate_id"] == "fail_closed.missing_metric"

    v_none = _eval(None)
    assert v_none["verdict"] == "FUTILITY" and v_none["filed_verdict"] == "WITHDRAWN"
    assert v_none["gate_id"] == ev.NO_CLAIM_GATE

    v_none_succ = _eval(None, lifecycle={"successor": "x-r2"})
    assert v_none_succ["verdict"] == "FUTILITY" and v_none_succ["filed_verdict"] == "SUPERSEDED"


# ---------------------------------------------------------------------------
# 6. Regression tests for bugs fixed relative to loop/gate_eval.py
# ---------------------------------------------------------------------------

def test_polar_never_overrides_harness_futility_but_preserves_candidate_negatives():
    # Bug fix: polar=FAIL on FUTILITY_WRONG_GRANT / FUTILITY_WITNESS / FUTILITY_BASELINE stays FUTILITY
    for tok in ("FUTILITY_WRONG_GRANT", "FUTILITY_WITNESS", "FUTILITY_BASELINE", "FUTILITY_ATTRIBUTION"):
        v = _eval({"complete": True, "verdict": tok, "polar": "FAIL"})
        assert v["verdict"] == "FUTILITY" and v["filed_verdict"] == "inconclusive", tok

    # Candidate negatives + FAIL_CORRECTNESS_TBO with polar=FAIL stay FAIL
    for tok in ("FUTILITY_OP_BELOW_1_05", "FUTILITY_BELOW_FLOOR", "FUTILITY_E2E_AT_HALF", "FAIL_CORRECTNESS_TBO"):
        v = _eval({"complete": True, "verdict": tok, "polar": "FAIL"})
        assert v["verdict"] == "FAIL" and v["filed_verdict"] == "fail", tok


def test_vocabulary_and_run_end_fixes():
    # Compound gate:<TOK>|...
    v_comp = _eval({"complete": True, "verdict": "gate:INCONCLUSIVE|mtp:UNATTRIBUTED|np4mtp:NO_LOSS"})
    assert v_comp["verdict"] == "FUTILITY" and v_comp["filed_verdict"] == "inconclusive"

    # LOSS_LOCALISED vs LOSS
    assert _eval({"complete": True, "verdict": "LOSS_LOCALISED"})["verdict"] == "PASS"
    assert _eval({"complete": True, "verdict": "LOSS"})["verdict"] == "FAIL"

    # Non-empty failed/errored list with complete=True and no verdict -> FAIL
    v_fl = _eval({"complete": True, "passed": ["i8gemm"], "failed": ["bf16gemm"], "errored": ["fmoe"]})
    assert v_fl["verdict"] == "FAIL" and v_fl["gate_id"] == "declared.failed_list"

    # Resumable window-end (rc=75 reason=exited) -> FUTILITY, never FAIL
    v_res = _eval(
        {"complete": True, "verdict": "DROP_QUALITY"},
        ended={"rc": "75", "reason": "exited"},
        manifest={"resumable": True},
    )
    assert v_res["verdict"] == "FUTILITY" and v_res["gate_id"] == "run_end.resumable_window_end"

    # Complete RESULT beats stale rc=75 partial-native-incomplete (commit 40db70505)
    v_40db = _eval(
        {"complete": True, "verdict": "PASS", "polar": "PASS"},
        ended={"rc": "75", "reason": "partial-native-incomplete"},
    )
    assert v_40db["verdict"] == "PASS" and v_40db["filed_verdict"] == "pass"

    # Diagnostic-only manifest downgrades PASS to FUTILITY, never overrides FAIL
    man_diag = {"decision_rule": "DIAGNOSTIC (no keep decision): classify kernels"}
    assert _eval({"complete": True, "verdict": "SIGNATURE_CLASSIFIED", "polar": "PASS"}, manifest=man_diag)["verdict"] == "FUTILITY"
    assert _eval({"complete": True, "verdict": "NEXT_PLATEAU", "polar": "FAIL"}, manifest=man_diag)["verdict"] == "FAIL"


# ---------------------------------------------------------------------------
# 7. Zero-LLM verdict filer & CLI tests
# ---------------------------------------------------------------------------

def test_file_verdict_and_cli_zero_llm(tmp_path, capsys):
    res_p = tmp_path / "RESULT.json"
    res_p.write_text(json.dumps({
        "at": "2026-11-23",
        "verdict": "PASS",
        "gates": {"27B": {"mean_kld": 0.0002, "ppl_rel": 0.0001}},
    }))
    end_p = tmp_path / "row.ended"
    end_p.write_text("rc=0 time=2026-11-23T12:00:00Z reason=complete\n")
    out_p = tmp_path / "verdict.json"

    # --dry-run writes nothing
    rc_dry = ev.main(["--result", str(res_p), "--ended", str(end_p), "--row", "c18-fold-gpu-20261123",
                      "--out", str(out_p), "--dry-run"])
    assert rc_dry == 0 and not out_p.exists()
    parsed_dry = json.loads(capsys.readouterr().out)
    assert parsed_dry["verdict"] == "PASS" and parsed_dry["llm_turns"] == 0

    # Real run writes atomic schema-valid verdict.json with 0 LLM turns
    rc_real = ev.main(["--result", str(res_p), "--ended", str(end_p), "--row", "c18-fold-gpu-20261123",
                       "--out", str(out_p)])
    assert rc_real == 0 and out_p.is_file()
    written = json.loads(out_p.read_text(encoding="utf-8"))
    assert ev.validate_verdict(written) == []
    assert written["verdict"] == "PASS" and written["gate_id"] == "all_gates_pass" and written["llm_turns"] == 0

    # .jsonl support (last record)
    jl_p = tmp_path / "results.jsonl"
    jl_p.write_text('{"unit": 1, "ok": false}\n{"unit": 2, "ok": true}\n')
    v_jl = ev.file_verdict(jl_p, ended_path=end_p, dry_run=True)
    assert v_jl["verdict"] == "PASS" and v_jl["llm_turns"] == 0


# ---------------------------------------------------------------------------
# 8. Coordination D9-pending patch verification (isolated temp copy only)
# ---------------------------------------------------------------------------

def test_coordination_d9_pending_patch_applies_and_works_in_temp_copy(tmp_path, monkeypatch):
    assert PATCH_PATH.is_file(), f"missing D9 patch at {PATCH_PATH}"
    # Verify patch applies cleanly to live epyc-root without modifying it
    chk = subprocess.run(
        ["git", "-C", str(EPYC_ROOT), "apply", "--check", str(PATCH_PATH)],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, f"git apply --check failed: {chk.stderr}"

    # Build isolated temp mirror of the 3 patched files and apply patch there
    rel_files = (
        ".claude/skills/row-owner-loop/scripts/runend.py",
        ".claude/skills/row-owner-loop/scripts/watch_rows.sh",
        "scripts/coordination/akloop/ak_runend.py",
    )
    for rel in rel_files:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EPYC_ROOT / rel, dst)

    ap = subprocess.run(
        ["patch", "-p1", "-d", str(tmp_path), "-i", str(PATCH_PATH)],
        capture_output=True,
        text=True,
    )
    assert ap.returncode == 0, f"patch apply in tmp_path failed: {ap.stdout}\n{ap.stderr}"

    # Verify bash syntax of patched watch_rows.sh
    watch_patched = tmp_path / ".claude/skills/row-owner-loop/scripts/watch_rows.sh"
    bn = subprocess.run(["bash", "-n", str(watch_patched)], capture_output=True, text=True)
    assert bn.returncode == 0, bn.stderr
    assert "--auto-file" in watch_patched.read_text(encoding="utf-8")

    # Verify patched runend.py trips no destructive-scratch hook and invokes akpl_p1_gate_evaluator with 0 LLM turns
    runend_patched = tmp_path / ".claude/skills/row-owner-loop/scripts/runend.py"
    sys.path.insert(0, str(EPYC_ROOT / "scripts" / "hooks"))
    import destructive_scratch_scan as dss
    assert not dss.PRIMITIVE.search(runend_patched.read_text(encoding="utf-8"))

    spec = importlib.util.spec_from_file_location("patched_runend", runend_patched)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    work = tmp_path / "work"
    flags = tmp_path / "flags"
    (work / "c18-fold-gpu-20261123" / "out").mkdir(parents=True)
    (work / "c18-fold-gpu-20261123" / "out" / "RESULT.json").write_text(json.dumps({
        "at": "2026-11-23",
        "verdict": "PASS",
        "gates": {"27B": {"mean_kld": 0.0001, "ppl_rel": 0.0001}, "Q38FN": {"same_top1_pct": 95.0}},
    }))
    (flags / "ready").mkdir(parents=True)
    (flags / "ready" / "c18-fold-gpu-20261123.json").write_text(json.dumps({"id": "c18-fold-gpu-20261123"}))
    monkeypatch.setattr(mod, "TMP", str(work))
    monkeypatch.setattr(mod, "FLAGS", str(flags))

    kr = str(REPO_ROOT / "scripts" / "kernel_rnd")
    draft = mod.gate_eval_draft("c18-fold-gpu-20261123", kernel_rnd=kr)
    assert draft["verdict"] == "pass"
    assert draft["policy_decided"] is True
    assert draft["llm_turns"] == 0
    assert draft["gate_eval"]["schema"] == "epyc.akpl.verdict.v1"
    assert draft["gate_eval"]["gate_id"] == "all_gates_pass"

    # Verify patched ak_runend.py compiles cleanly and supports auto_file_gated
    ak_runend_patched = tmp_path / "scripts/coordination/akloop/ak_runend.py"
    spec2 = importlib.util.spec_from_file_location("patched_ak_runend", ak_runend_patched)
    assert spec2 and spec2.loader
    mod2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod2)
    assert "auto_file_gated" in ak_runend_patched.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 9. Historical replay agreement (>= 95% on policy-decided & L2 gated) + hygiene
# ---------------------------------------------------------------------------

def test_historical_replay_agreement_and_disagreement_accounting():
    if not (ev.DEFAULT_FLAGS / "filing-done").is_dir():
        pytest.skip("live compute-flags/filing-done not mounted")
    rep = ev.replay_filed_ak_verdicts(since="2026-11-06")
    assert rep["llm_turns_total"] == 0
    all_c = rep["cohorts"]["all_filed_since_20261106"]
    pd_c = rep["cohorts"]["policy_decided_zero_llm"]
    pd_ho = rep["cohorts"]["policy_decided_holdout_since_20261122"]
    l2_c = rep["cohorts"]["l2_policy_gated"]

    assert all_c["n"] >= 900
    assert pd_c["ratified_rules_rate"] >= 0.95, f"policy_decided below 95%: {pd_c}"
    assert pd_ho["ratified_rules_rate"] >= 0.95, f"policy_decided holdout below 95%: {pd_ho}"
    assert l2_c["ratified_rules_rate"] == 1.0, f"L2 policy-gated below 100%: {l2_c}"
    assert pd_c["polarity_flips_pass_fail"] == 0
    assert l2_c["polarity_flips_pass_fail"] == 0

    # Strictly beats loop/gate_eval.py baseline on every cohort
    base = rep["baseline_loop_gate_eval"]
    assert base is not None
    assert all_c["strict_rate"] > base["strict_rate"]
    assert all_c["ruled_20261121_rate"] > base["ruled_20261121_rate"]

    # Every single disagreement is explicitly classified with a non-empty rule_ref and reason
    assert len(rep["disagreements"]) == all_c["n"] - all_c["ruled_20261121_agree"]
    for d in rep["disagreements"]:
        assert d["classification"] in ("recorded_rule_change", "row_template_bug", "critic_tier_judgment")
        assert d["rule_ref"] and d["reason"]


def test_durable_receipt_hygiene():
    if not RECEIPT_PATH.is_file():
        pytest.skip("AKPL-P1.json receipt not generated yet")
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    assert "/tmp/" not in raw, "durable receipt must contain zero /tmp/ paths"
    doc = json.loads(raw)

    def _check_ints(obj, path=""):
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            assert abs(obj) < 10**11, f"raw integer >= 10^11 at {path}: {obj}"
        elif isinstance(obj, float):
            assert math.isfinite(obj), f"non-finite float at {path}: {obj}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_ints(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _check_ints(v, f"{path}[{i}]")

    _check_ints(doc)
    assert doc["task_id"] == "AKPL-P1"
    assert doc["inference_executed"] is False
    assert doc["llm_turns"] == 0
