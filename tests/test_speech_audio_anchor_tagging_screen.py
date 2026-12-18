import copy
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[1] / "scripts/analysis/speech_audio_anchor_tagging_screen.py"
_s = importlib.util.spec_from_file_location("j4", _p)
j4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(j4)

FX = j4.make_synthetic(0)
C, R = FX["classes"], FX["rare"]
LAT = j4.latency_gate(cpu_s=0.1)


def _preds(y, err_pm, err_base, seed=1, protect_unknown=True):
    rng = np.random.default_rng(seed)
    k = len(C)
    u = C.index(j4.UNKNOWN)

    def mk(e):
        p = y.copy()
        m = rng.random(len(y)) < e
        if protect_unknown:
            m &= y != u
        p[m] = (p[m] + 1) % k
        return p
    return {"platonic_map": mk(err_pm), **{a: mk(err_base) for a in j4.BASELINES}}


def test_manifest_valid_and_disjoint():
    assert j4.validate_audio_manifest(FX["manifest"], R)["valid"]


def test_manifest_overlap_digest_counts_strata():
    m = copy.deepcopy(FX["manifest"])
    m["test"][0]["source_id"] = m["calibration"][0]["source_id"]
    v = j4.validate_audio_manifest(m, R)
    assert not v["valid"] and not v["sources_disjoint"]
    m2 = copy.deepcopy(FX["manifest"])
    m2["test"].pop()
    v2 = j4.validate_audio_manifest(m2, R)
    assert any("test_count" in e for e in v2["errors"])
    assert any("sha256" in e for e in v2["errors"])
    m3 = j4.make_synthetic(0, rare_in_test=False)["manifest"]
    assert any("missing_test_stratum_rare" in e for e in j4.validate_audio_manifest(m3, R)["errors"])


def test_all_arms_across_ladder():
    k = len(C)
    for n in j4.LADDER:
        res, meta = j4.run_arms(FX, n)
        assert set(res) == set(j4.ARMS)
        assert meta["rank"] <= min(n - 1, FX["xc"].shape[1], FX["text"].shape[1])
        for a, r in res.items():
            assert r["n_total"] == len(FX["yt"])
            assert r["n_valid"] + r["n_invalid_or_abstain"] == r["n_total"]
            assert len(r["pred"]) == len(r["score"]) == r["n_total"]
            assert 0 <= j4.macro_f1(FX["yt"], r["pred"], k) <= 1
    res, _ = j4.run_arms(FX, 300)
    assert j4.macro_f1(FX["yt"], res["linear_probe"]["pred"], k) > j4.macro_f1(FX["yt"], res["vad_baseline"]["pred"], k)


def test_invalid_denominator_retained():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.array([0, 1, 2, -1, -1, -1])
    assert j4.macro_f1(y, p, 3) < 1.0
    x = FX["xt"].copy()
    x[:10] = np.nan
    r = j4.arm_prototype(j4.fit_prototype(FX["xc"], FX["yc"], len(C)), x)
    assert r["n_invalid_or_abstain"] == 10 and r["n_total"] == len(x) and r["n_valid"] == len(x) - 10
    assert (r["pred"][:10] == -1).all()


def test_paired_gate_plus_002():
    y = FX["yt"]
    g = j4.evaluate_tagging_screen(y, _preds(y, 0.05, 0.4), C, R, LAT, n_boot=200)
    assert g["decision"] == "GO" and g["paired"]["lb95"] >= 0.02
    d = j4.evaluate_tagging_screen(y, _preds(y, 0.4, 0.4, seed=2), C, R, LAT, n_boot=200)
    assert d["decision"] == "DROP" and "paired_95_lb_macro_f1_delta_below_0.02" in d["reasons"]


def test_rare_recall_loss_fail_closed():
    y = FX["yt"]
    p = _preds(y, 0.05, 0.4)
    ra = C.index("rare_a")
    m = p["platonic_map"]
    m[y == ra] = 0
    for a in j4.BASELINES:
        p[a][y == ra] = ra
    r = j4.evaluate_tagging_screen(y, p, C, R, LAT, n_boot=200)
    assert r["decision"] == "DROP" and "rare_class_recall_loss_gt_5pp" in r["reasons"]


def test_unknown_fp_fail_closed():
    y = FX["yt"]
    p = _preds(y, 0.05, 0.4)
    u = C.index(j4.UNKNOWN)
    idx = np.where(y == u)[0]
    p["platonic_map"][idx[: max(2, int(0.2 * len(idx)))]] = 0
    r = j4.evaluate_tagging_screen(y, p, C, R, LAT, n_boot=200)
    assert r["decision"] == "DROP" and "unknown_fp_rate_gt_5pct" in r["reasons"]
    assert j4.unknown_fp_rate(y, np.full_like(y, -1), u) == 0.0


def test_n_half_early_stop_gain_and_coverage():
    y = FX["yt"]
    p = _preds(y, 0.05, 0.4)
    bad = p["platonic_map"].copy()
    bad[:500] = 0
    p["platonic_map"] = bad
    r = j4.evaluate_tagging_screen(y, p, C, R, LAT, n_boot=200)
    assert r["decision"] == "DROP" and r["early_stop"]["triggered"]
    assert "n_half_gain_upper_ci_le_0" in r["early_stop"]["reasons"]
    y2 = y.copy()
    y2[:500][np.isin(y2[:500], [C.index(c) for c in R])] = 0
    r2 = j4.evaluate_tagging_screen(y2, _preds(y2, 0.05, 0.4), C, R, LAT, n_boot=200)
    assert "n_half_rare_class_coverage_invalid" in r2["early_stop"]["reasons"]


def test_latency_gate():
    assert j4.latency_gate(cpu_s=1.0)["pass"]
    assert not j4.latency_gate(cpu_s=1.01)["pass"]
    assert j4.latency_gate(gpu_ms=100, gpu_vram_gb=2.0)["pass"]
    assert not j4.latency_gate(gpu_ms=100, gpu_vram_gb=2.1)["pass"]
    assert not j4.latency_gate(gpu_ms=120, gpu_vram_gb=1.0)["pass"]
    y = FX["yt"]
    r = j4.evaluate_tagging_screen(y, _preds(y, 0.05, 0.4), C, R, j4.latency_gate(cpu_s=3.0), n_boot=200)
    assert r["decision"] == "DROP" and "latency_budget_fail" in r["reasons"]


def test_missing_arm_fail_closed():
    assert j4.evaluate_tagging_screen(FX["yt"], {}, C, R, LAT)["decision"] == "DROP"


def test_honest_readiness_and_report(tmp_path):
    rd = j4.audit_local_audio_readiness(roots=(str(tmp_path) + "/",))
    assert rd["status"] == j4.BLOCKED and rd["read_only"]
    (tmp_path / "esc-50").mkdir()
    (tmp_path / "wavlm-large").mkdir()
    (tmp_path / "fast-model").mkdir()
    ok = j4.audit_local_audio_readiness(roots=(str(tmp_path) + "/",))
    assert ok["status"] == "READY_FOR_REAL_SCREEN"
    assert len(ok["environmental_anchor_candidates"]) == 1  # 'fast' is not 'ast'
    rep = j4.build_report()
    assert rep["status"] == "BLOCKED_MISSING_M18_CORPUS_AND_AUDIO_ANCHOR"
    assert rep["does_not_replace_whisper_or_tts"] is True
    assert rep["colab_g4h_spent"] == 0.0 and rep["real_audio_scores"] is None
    sv = rep["synthetic_harness_validation"]
    assert sv["label"] == "synthetic_harness_validation" and sv["all_paths_ok"]
    assert sv["paths"]["GO"]["decision"] == "GO"
    assert sv["paths"]["DROP_n_half_early_stop"]["early_stop_triggered"]


def test_no_pii_digit_runs_and_float_rounding():
    txt = json.dumps(j4.build_report()) + j4.to_markdown(j4.build_report()) + _p.read_text()
    assert not re.search(r"\d{12,19}", txt)
    assert j4.round_floats({"a": 0.123456789}) == {"a": 0.123457}
