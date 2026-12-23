"""PRL surprisal gating + JOLT+ KL drift monitor tests (stdlib only; no torch/GPU)."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parent.parent / "scripts" / "colab_prep" / "distill_dwc_cdopd_trainer.py"
_spec = importlib.util.spec_from_file_location("dwc_trainer_prl", _P)
T = importlib.util.module_from_spec(_spec)
sys.modules["dwc_trainer_prl"] = T
_spec.loader.exec_module(T)


def test_prl_weights_mean1_and_empty():
    w = T.prl_surprisal_weights([0.1, 0.5, 1.0, 3.0, 10.0])
    assert abs(sum(w) / len(w) - 1.0) < 1e-9
    assert T.prl_surprisal_weights([]) == []


def test_prl_opposite_ordering_vs_dwc():
    nlls = [0.2, 0.3, 0.25, 10.0, 0.2]
    p = T.prl_surprisal_weights(nlls)
    d = T.dwc_token_weights(nlls)
    assert p.index(min(p)) == 3
    assert d.index(max(d)) == 3
    assert p[3] < 0.01 * max(p)


def test_prl_validation():
    with pytest.raises(ValueError):
        T.prl_surprisal_weights([1.0], kappa=0)
    with pytest.raises(ValueError):
        T.prl_surprisal_weights([1.0], min_weight=-0.1)


def test_g_jump_beta0_and_large_beta():
    gaps = [0.0, 1.0, 2.0, 5.0]
    r0 = T.prl_g_jump_score(gaps, beta=0.0)
    assert abs(r0["smooth_max_nats"] - 2.0) < 1e-12
    assert abs(r0["g_jump"] - math.exp(-2.0)) < 1e-12
    big = T.prl_g_jump_score(gaps, beta=200.0)
    assert abs(big["smooth_max_nats"] - (5.0 - math.log(4) / 200.0)) < 1e-6
    assert big["max_gap_nats"] == 5.0 and big["n_tokens"] == 4


def test_g_jump_padding_dilution():
    base = [4.0]
    padded = base + [0.0] * 1000
    loss = {b: T.prl_g_jump_score(base, beta=b)["smooth_max_nats"] - T.prl_g_jump_score(padded, beta=b)["smooth_max_nats"]
            for b in (0.5, 1.0, 5.0)}
    assert loss[0.5] > loss[5.0] and loss[1.0] > loss[5.0]


def test_g_jump_empty():
    r = T.prl_g_jump_score([])
    assert r["n_tokens"] == 0 and r["g_jump"] == 1.0


def test_g_leak_window_clip_negative_empty():
    with_c = [0.0] * 5 + [2.0] * 10 + [0.0] * 5
    r = T.prl_g_leak_score(with_c, [0.0] * 20, window_k=10)
    assert abs(r["max_window_nats"] - 2.0) < 1e-12
    assert abs(r["g_leak"] - math.exp(-0.6)) < 1e-12
    assert T.prl_g_leak_score([50.0] * 5, [0.0] * 5)["clipped_nats"] == 10.0
    neg = T.prl_g_leak_score([-1.0] * 5, [0.0] * 5)
    assert neg["clipped_nats"] == 0.0 and neg["g_leak"] == 1.0
    assert T.prl_g_leak_score([], [])["n_tokens"] == 0


def test_leak_detector():
    assert T.detect_prl_shortcut_leak("Using the provided solution, we get")["leaked"]
    r = T.detect_prl_shortcut_leak("Per the Reference Solution here")
    assert r["leaked"] and r["matches"] == ["Reference Solution"]
    assert not T.detect_prl_shortcut_leak("def f(x):\n    return x + 1  # step by step")["leaked"]


def test_kl_stats():
    s = T.compute_teacher_student_kl_stats([-1.0, -2.0], [-1.5, -1.0])
    assert abs(s["mean_rev_kl_nats"] - (-0.25)) < 1e-12
    assert abs(s["mean_abs_logratio_nats"] - 0.75) < 1e-12
    assert s["max_abs_logratio_nats"] == 1.0 and s["n_tokens"] == 2
    with pytest.raises(ValueError):
        T.compute_teacher_student_kl_stats([0.0], [0.0, 1.0])


def test_monitor_jolt_like_passes():
    m = T.JoltKlDriftMonitor()
    for i, kl in enumerate([0.8, 0.7, 0.6, 0.5, 0.5, 0.4]):
        assert m.record_step(i, kl)["status"] == "OK"
    assert m.summary()["status"] == "OK" and len(m.history) == 6


def test_monitor_opsd_like_rising_kills():
    kls = [0.1, 0.1, 0.15, 0.25, 0.4, 0.7]
    m = T.JoltKlDriftMonitor(max_abs_kl_nats=5.0)
    with pytest.raises(T.GateError, match="sustained_upward_drift"):
        for i, kl in enumerate(kls):
            m.record_step(i, kl)
    m2 = T.JoltKlDriftMonitor(max_abs_kl_nats=5.0, fail_closed=False)
    recs = [m2.record_step(i, kl) for i, kl in enumerate(kls)]
    assert recs[-1]["status"] == "KILL" and "sustained_upward_drift" in recs[-1]["reasons"]
    assert m2.summary()["killed"]


def test_monitor_abs_spike():
    m = T.JoltKlDriftMonitor(fail_closed=False)
    m.record_step(0, 0.5)
    m.record_step(1, 0.5)
    r = m.record_step(2, 3.0)
    assert r["status"] == "KILL" and "abs_kl_exceeded" in r["reasons"]


def test_arm_dispatch():
    v = [0.1, 0.2, 8.0]
    assert T._arm_weights("prl", v, 0.5, 1.0) == T.prl_surprisal_weights(v)
    assert T._arm_weights("dwc", v, 0.5, 1.0) == T.dwc_token_weights(v)
    assert T._arm_weights("cd_opd", v, 0.5, 1.0) == T.cd_opd_causal_mask(v)


def test_train_arm_rejects_unknown_and_accepts_prl(monkeypatch):
    with pytest.raises(ValueError):
        T.train_arm_lora(None, None, [], "bogus", 0, 1)
    calls = {}
    monkeypatch.setattr(T, "_attach_lora", lambda m, r, s: types.SimpleNamespace())
    monkeypatch.setattr(T, "_make_opt", lambda pm, lr: None)

    def fake_run(pm, tok, rows, arm, *a, **k):
        calls["arm"] = arm
        k_mon = a[-2]
        k_mon.record_step(0, 0.3)
    monkeypatch.setattr(T, "_run_steps", fake_run)
    mon = T.JoltKlDriftMonitor()
    _, rec = T.train_arm_lora(None, None, [], "prl", 0, 1, kl_drift_monitor=mon, teacher_logprobs_fn=lambda r, s: s)
    assert calls["arm"] == "prl"
    assert rec["kl_drift_summary"]["n_steps"] == 1 and len(rec["kl_drift_history"]) == 1


def test_kl_step_mean():
    a = T.compute_teacher_student_kl_stats([-1.0, -1.0], [-2.0, -2.0])
    b = T.compute_teacher_student_kl_stats([-1.0], [-4.0])
    assert abs(T._kl_step_mean([a, b]) - (1 + 1 + 3) / 3) < 1e-12
    assert T._kl_step_mean([]) is None
