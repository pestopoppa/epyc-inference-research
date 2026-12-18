"""Tests for noisy_incumbent_receipt_check (AKX-NOISY-INCUMBENT-RECEIPT-CHECK-1)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.kernel_rnd.autokernel import noisy_incumbent_receipt_check as m

REPO = Path(__file__).resolve().parents[1]
MOD = REPO / "scripts/kernel_rnd/autokernel/noisy_incumbent_receipt_check.py"

PARAMS = {"nomination_threshold": 1.0, "ci_level": 0.95, "terminal_rule": "stop_after_3"}


def good() -> dict:
    return {
        "loop": {"autonomous_loop_enabled": False},
        "trial_started_at": "2026-12-18T10:00:00+00:00",
        "aa_noise_floor": {"unit": "tok/s", "n_pairs": 8, "floor_pct": 0.5, "same_window": True,
                           "alternating": True, "raw_spread_pct": 0.7},
        "gate": {"gate_params": dict(PARAMS), "gate_params_sha256": m.gate_params_hash(PARAMS),
                 "frozen_at": "2026-12-18T09:00:00+00:00", "commit_sha": "abc123"},
        "incumbent": {"n_confirm": 3, "baseline": 100.0, "remeasured": 100.2},
        "candidate": {"delta_pct": 3.0, "ci_low": 2.0, "ci_high": 4.0},
    }


def codes(r: dict) -> set[str]:
    return {f["code"] for f in m.review_receipt(r)["flags"]}


def test_clean_pass():
    res = m.review_receipt(good())
    assert res["verdict"] == m.PASS_REVIEW and res["exit_code"] == 0 and res["flags"] == []
    assert "OK" in res["checklist"][0]


def test_hash_is_order_independent():
    assert m.gate_params_hash({"a": 1, "b": 2}) == m.gate_params_hash({"b": 2, "a": 1})


@pytest.mark.parametrize("n", [None, 0, 1])
def test_unreplicated_incumbent_warns(n):
    r = good()
    r["incumbent"]["n_confirm"] = n
    res = m.review_receipt(r)
    assert res["verdict"] == m.WARN and "INCUMBENT_UNREPLICATED" in codes(r)


def test_missing_incumbent_block_warns():
    r = good()
    del r["incumbent"]
    assert "INCUMBENT_UNREPLICATED" in codes(r)


def test_missing_aa_floor_warns():
    r = good()
    del r["aa_noise_floor"]
    res = m.review_receipt(r)
    assert res["verdict"] == m.WARN and "AA_FLOOR_MISSING" in codes(r)
    assert "INCUMBENT_NO_AA_FLOOR" in codes(r)


@pytest.mark.parametrize("field", list(m.AA_REQUIRED))
def test_missing_aa_field(field):
    r = good()
    del r["aa_noise_floor"][field]
    assert "AA_FIELD_MISSING" in codes(r)


def test_aa_not_alternating_and_window_and_pairs():
    r = good()
    r["aa_noise_floor"].update(alternating=False, same_window=False, n_pairs=1)
    assert {"AA_NOT_ALTERNATING", "AA_NOT_SAME_WINDOW", "AA_TOO_FEW_PAIRS"} <= codes(r)


def test_negative_floor_invalid():
    r = good()
    r["aa_noise_floor"]["floor_pct"] = -1
    assert "AA_FLOOR_INVALID" in codes(r)


def test_delta_within_floor_including_boundary():
    for d in (0.5, -0.3, 0.0):
        r = good()
        r["candidate"] = {"delta_pct": d}
        assert "DELTA_WITHIN_AA_FLOOR" in codes(r)


def test_delta_just_above_floor_ok():
    r = good()
    r["candidate"] = {"delta_pct": 0.51}
    assert "DELTA_WITHIN_AA_FLOOR" not in codes(r)


def test_ci_overlaps_zero_and_floor():
    r = good()
    r["candidate"].update(ci_low=-0.5, ci_high=4.0)
    assert "CI_OVERLAPS_ZERO" in codes(r)
    r["candidate"].update(ci_low=0.4, ci_high=4.0)
    assert "CI_OVERLAPS_FLOOR" in codes(r)


def test_candidate_delta_missing():
    r = good()
    r["candidate"] = {}
    assert "CANDIDATE_DELTA_MISSING" in codes(r)


def test_regression_to_mean():
    r = good()
    r["incumbent"].update(baseline=100.0, remeasured=97.0)
    res = m.review_receipt(r)
    assert res["verdict"] == m.WARN and "INCUMBENT_REGRESSION_TO_MEAN" in codes(r)


def test_drift_tolerance_respected():
    r = good()
    r["incumbent"].update(baseline=100.0, remeasured=99.0, drift_tolerance_pct=2.0)
    assert "INCUMBENT_REGRESSION_TO_MEAN" not in codes(r)


def test_remeasured_higher_no_drift_flag():
    r = good()
    r["incumbent"]["remeasured"] = 110.0
    assert "INCUMBENT_REGRESSION_TO_MEAN" not in codes(r)


def test_missing_gate_snapshot_rejects():
    r = good()
    del r["gate"]
    res = m.review_receipt(r)
    assert res["verdict"] == m.REJECT_GATE and res["exit_code"] == 2


@pytest.mark.parametrize("field", list(m.GATE_REQUIRED) + ["gate_params"])
def test_missing_gate_field_rejects(field):
    r = good()
    del r["gate"][field]
    assert m.review_receipt(r)["verdict"] == m.REJECT_GATE


@pytest.mark.parametrize("group,keys", list(m.GATE_PARAM_GROUPS.items()))
def test_missing_param_group_rejects(group, keys):
    r = good()
    p = {k: v for k, v in PARAMS.items() if k not in keys}
    r["gate"]["gate_params"] = p
    r["gate"]["gate_params_sha256"] = m.gate_params_hash(p)
    assert m.review_receipt(r)["verdict"] == m.REJECT_GATE
    assert "GATE_PARAM_GROUP_MISSING" in codes(r)


def test_tampered_hash_rejects():
    r = good()
    r["gate"]["gate_params"]["nomination_threshold"] = 0.1
    res = m.review_receipt(r)
    assert res["verdict"] == m.REJECT_GATE and "GATE_HASH_MISMATCH" in codes(r)


def test_frozen_after_trial_rejects():
    r = good()
    r["gate"]["frozen_at"] = "2026-12-18T11:00:00+00:00"
    assert m.review_receipt(r)["verdict"] == m.REJECT_GATE
    assert "GATE_FROZEN_AFTER_TRIAL" in codes(r)


def test_frozen_equal_to_trial_ok():
    r = good()
    r["gate"]["frozen_at"] = r["trial_started_at"]
    assert "GATE_FROZEN_AFTER_TRIAL" not in codes(r)


def test_frozen_at_unparseable():
    r = good()
    r["gate"]["frozen_at"] = "yesterday"
    assert "GATE_FROZEN_AT_UNPARSEABLE" in codes(r)


@pytest.mark.parametrize("val", [True, None, "yes"])
def test_loop_not_held_rejects(val):
    r = good()
    r["loop"]["autonomous_loop_enabled"] = val
    res = m.review_receipt(r)
    assert res["verdict"] == m.REJECT_LOOP and res["exit_code"] == 2


def test_loop_missing_rejects():
    r = good()
    del r["loop"]
    assert m.review_receipt(r)["verdict"] == m.REJECT_LOOP


def test_loop_precedence_over_gate_and_warn():
    r = good()
    r["loop"]["autonomous_loop_enabled"] = True
    del r["gate"]
    del r["aa_noise_floor"]
    assert m.review_receipt(r)["verdict"] == m.REJECT_LOOP


def test_gate_precedence_over_warn():
    r = good()
    del r["gate"]
    r["incumbent"]["n_confirm"] = 1
    assert m.review_receipt(r)["verdict"] == m.REJECT_GATE


def test_review_does_not_mutate_input():
    r = good()
    before = copy.deepcopy(r)
    m.review_receipt(r)
    assert r == before


def test_empty_receipt_rejects_not_crashes():
    assert m.review_receipt({})["verdict"] == m.REJECT_LOOP


def _run(*args: str):
    return subprocess.run([sys.executable, str(MOD), *args], capture_output=True, text=True,
                          cwd=REPO, check=False)


@pytest.mark.parametrize("mutate,rc,verdict", [
    (lambda r: None, 0, m.PASS_REVIEW),
    (lambda r: r["incumbent"].update(n_confirm=1), 1, m.WARN),
    (lambda r: r.pop("gate"), 2, m.REJECT_GATE),
    (lambda r: r["loop"].update(autonomous_loop_enabled=True), 2, m.REJECT_LOOP),
])
def test_cli_exit_codes(tmp_path, mutate, rc, verdict):
    r = good()
    mutate(r)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(r))
    out = _run(str(p))
    assert out.returncode == rc
    assert json.loads(out.stdout)["verdict"] == verdict
    assert verdict in out.stderr


def test_cli_unreadable_and_non_object(tmp_path):
    assert _run(str(tmp_path / "nope.json")).returncode == 3
    p = tmp_path / "l.json"
    p.write_text("[1]")
    assert _run(str(p)).returncode == 3


def test_cli_multi_file_worst_exit(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(good()))
    bad = good()
    bad.pop("gate")
    b.write_text(json.dumps(bad))
    out = _run(str(a), str(b), "--quiet")
    assert out.returncode == 2 and len(json.loads(out.stdout)) == 2 and out.stderr == ""


def test_real_existing_receipt_fixture_fails_closed():
    """Real legacy receipts predate this schema: must be rejected, never PASS."""
    cands = sorted((REPO / "tests").glob("**/*receipt*.json")) + sorted(REPO.glob("artifacts/**/*receipt*.json"))
    cands = [c for c in cands if c.is_file() and c.stat().st_size < 1_000_000][:1]
    if not cands:
        pytest.skip("no receipt fixture present")
    try:
        res = m.review_file(cands[0])
    except ValueError:
        pytest.skip("fixture is not a JSON object")
    assert res["verdict"] != m.PASS_REVIEW
