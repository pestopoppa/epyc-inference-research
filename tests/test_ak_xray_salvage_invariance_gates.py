"""AK-XRAY-SALVAGE-AND-INVARIANCE-GATES-1: every failure path halts promotion."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

_KR = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
sys.path.insert(0, str(_KR))
from autokernel.loop import xray_salvage_invariance as x  # noqa: E402
from autokernel.loop import gate_graph_kld_policy as gp  # noqa: E402

ORACLE = "a" * 64
PROV = {"product_digest": "p1", "engine_digest": "e1", "binary_digest": "b1"}
RECEIPT = {"window_start_ns": 10, "window_end_ns": 99, "telemetry_samples_in_window": 8,
           "telemetry_samples_total": 8, "app_wall_seconds": 12.5, "oracle_sha256": ORACLE,
           "provenance": PROV}
CONTROL = [100.0, 100.5, 99.8, 100.2, 99.9]
FAST = [115.0, 114.8, 115.2]


def run(**kw):
    base = dict(receipt=copy.deepcopy(RECEIPT), int_ref=[1, 2, 3], int_cand=[1, 2, 3], kl=0.0004,
                fp_outputs=[0.1, 0.2], fp_tail=[0.3], poison=-999.0, control=CONTROL,
                candidate=FAST, oracle_sha256=ORACLE, expected_provenance=PROV)
    base.update(kw)
    return x.decide(**base)


def test_clean_pass():
    d = run()
    assert d["state"] == x.PROMOTE and x.may_auto_promote(d)


@pytest.mark.parametrize("kw,reason", [
    (dict(kl=0.002), "kl_exceeds"), (dict(kl=float("nan")), "kl_invalid"),
    (dict(fp_outputs=[0.1, float("nan")]), "nonfinite_output"),
    (dict(fp_outputs=[float("inf")]), "nonfinite_output"),
    (dict(fp_tail=[float("inf")]), "nonfinite_tail"),
    (dict(fp_outputs=[0.1, -999.0]), "poison_survived"),
])
def test_fp_failures_salvage_not_promote(kw, reason):
    d = run(**kw)
    assert reason in d["reasons"] and d["state"] == x.SALVAGE
    assert not x.may_auto_promote(d)


def test_fp_failure_slow_is_plain_reject():
    d = run(kl=0.5, candidate=[100.1, 100.0, 100.2])
    assert d["state"] == x.REJECT and not x.may_auto_promote(d)


def test_integer_drift_is_not_tolerated_by_kl():
    d = run(int_cand=[1, 2, 4], kl=0.0)
    assert d["state"] == x.SALVAGE and "integer_drift" in d["reasons"]
    assert x.evaluate_integer_parity([1], [1.0])["reason"] == "non_integer_values"
    assert x.evaluate_integer_parity([1], [1, 2])["reason"] == "length_mismatch"
    assert not x.may_auto_promote(d)


@pytest.mark.parametrize("ctrl", [[100, 110, 90, 105, 95], [100, 100, 100, 108, 100], [100, 100], [100, 0, 100]])
def test_noisy_or_drifting_control_aborts_before_speedup(ctrl):
    d = run(control=ctrl)
    assert d["state"] == x.CONTROL_ABORT and "speedup" not in d and not x.may_auto_promote(d)


def test_control_abort_precedes_numeric_salvage():
    d = run(control=[100, 120, 80], kl=0.9)
    assert d["state"] == x.CONTROL_ABORT


@pytest.mark.parametrize("text", ['{"a": 1', '', '[1,2]', '{"a": NaN}', '{"a": 1}}garbage', None])
def test_malformed_truncated_json_fails_closed(text):
    obj, err = x.parse_json_log(text)
    assert obj is None and err
    assert x.validate_receipt(obj)


def test_valid_json_log_parses():
    assert x.parse_json_log(json.dumps(RECEIPT))[1] is None


def test_receipt_defects():
    def bad(**ch):
        r = copy.deepcopy(RECEIPT)
        r.update(ch)
        return run(receipt=r)
    for ch, e in [(dict(telemetry_samples_in_window=7), "telemetry_outside_window"),
                  (dict(window_end_ns=5), "window_inverted"),
                  (dict(app_wall_seconds=None), "app_wall_missing_or_invalid"),
                  (dict(oracle_sha256="b" * 64), "oracle_hash_mismatch"),
                  (dict(oracle_sha256=None), "oracle_hash_missing"),
                  (dict(provenance={**PROV, "binary_digest": "zzz"}), "provenance_mismatch"),
                  (dict(provenance={**PROV, "binary_digest": "p1"}), "provenance_digests_not_distinct"),
                  (dict(provenance={"product_digest": "p1"}), "provenance_missing")]:
        d = bad(**ch)
        assert d["state"] == x.RECEIPT_INVALID and e in d["reasons"], (ch, d)
        assert not x.may_auto_promote(d)
    d = run(receipt={k: v for k, v in RECEIPT.items() if k != "window_start_ns"})
    assert d["state"] == x.RECEIPT_INVALID


def test_salvage_cannot_be_promoted_even_if_flag_forged():
    d = run(kl=0.01)
    assert d["state"] == x.SALVAGE
    d["auto_promote"] = True
    assert not x.may_auto_promote(d)


def test_below_threshold_not_promoted():
    assert run(candidate=[100.5, 100.4, 100.6])["state"] == x.NO_GAIN


def _mutant(split_t):
    def contract(row, t):
        if t != split_t:
            return x.reference_contract(row, t)
        half = len(row) // 2  # planted summation-order change at one T
        return x.reference_contract(row[half:], t) + x.reference_contract(row[:half], t)
    return contract


def test_sweep_clean():
    r = x.batch_invariance_sweep(x.reference_contract)
    assert r["ok"] and r["swept_t"] == [2, 3, 4, 6, 7, 8, 15, 16]


@pytest.mark.parametrize("t", [2, 3, 4, 6, 7, 8, 15, 16])
def test_planted_contraction_order_canary(t):
    r = x.batch_invariance_sweep(_mutant(t))
    assert not r["ok"] and r["failed_t"] == [t]


def test_hooks_in_existing_modules():
    assert gp.xray_salvage_invariance().SALVAGE == "SALVAGE_CANDIDATE"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
    import autokernel_aa_noise_floor as aa
    assert aa.control_variance_precedes_speedup([100, 130, 80])["stable"] is False
    assert aa.control_variance_precedes_speedup(CONTROL)["stable"] is True
