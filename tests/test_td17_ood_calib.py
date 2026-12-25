"""Offline tests for run_td17_ood_calib (stub sidecar; no model, no network)."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

for _p in (Path(__file__).parent, Path(__file__).resolve().parent.parent / "scripts" / "benchmark" / "td17_ood_calib"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import run_td17_ood_calib as R  # noqa: E402

BUNDLE = R.DEFAULT_BUNDLE


@pytest.fixture(scope="module")
def stub():
    return R.stub_run_fn_simple(BUNDLE)


@pytest.fixture(scope="module")
def full_units(stub, tmp_path_factory):
    p = tmp_path_factory.mktemp("r") / "r.jsonl"
    R.run_all(BUNDLE, p, object(), stub, "worker_general", False, None)
    return p, R.read_units(p, False)


def test_bundle_verifies():
    assert len(R.verify_bundle(BUNDLE)["files"]) == 10


def test_bundle_tamper_detected(tmp_path):
    b = tmp_path / "b"
    shutil.copytree(BUNDLE, b)
    with (b / "known.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit):
        R.verify_bundle(b)


def test_full_run_units_and_arms(full_units):
    _, u = full_units
    assert len(u) == 5 * 2 * 300
    assert {x["arm"] for x in u.values()} == {"native", "json"}


def test_scoring_td18_metrics(full_units):
    _, u = full_units
    rep = R.score(BUNDLE, u, {"stub": 1}, n_boot=30, variants=("known",))
    blk = rep["variants"]["known"]["native"]["calibration"]["per_kind"]["all"]
    for k in ("ece_noise_floor", "clustered_bootstrap", "selective", "floor_clamp_sensitivity", "endpoints",
              "temperature_oof", "basic", "temperature_search_bound_flag", "group_disjoint_oof_checked"):
        assert k in blk
    for k in ("accuracy", "mean_max_probability", "brier", "nll"):
        assert blk["basic"][k] is not None
    assert blk["group_disjoint_oof_checked"]
    assert rep["variants"]["known"]["paired_native_vs_json"]["n_clusters"] > 0


def test_unknown_metrics(full_units):
    _, u = full_units
    _, truth = R.load_variant(BUNDLE, "priority_with_unknown")
    us = [x for x in u.values() if x["variant"] == "priority_with_unknown" and x["arm"] == "native"]
    m = R.unknown_metrics(us, truth, "priority_with_unknown")
    for k in ("forced_choice_error", "abstain_precision", "abstain_recall", "candidate_eligibility",
              "probability_mass_over_eligible_candidates", "invalid_responses"):
        assert k in m
    assert m["abstain_expected"] > 0 and m["abstain_precision"] is not None
    _, tf = R.load_variant(BUNDLE, "priority_forced_choice")
    uf = [x for x in u.values() if x["variant"] == "priority_forced_choice" and x["arm"] == "json"]
    assert R.unknown_metrics(uf, tf, "priority_forced_choice")["abstain_rate"] == 0


def test_invalid_response_counted():
    _, truth = R.load_variant(BUNDLE, "priority_with_unknown")
    fid = next(iter(truth))
    m = R.unknown_metrics([{"fixture_id": fid, "decisions": []}], truth, "priority_with_unknown")
    assert m["invalid_responses"] == 1


def test_resume_and_stop_and_smoke(stub, tmp_path):
    p = tmp_path / "r.jsonl"
    s = tmp_path / "stop"
    calls = []

    def counting(*a, **k):
        calls.append(1)
        if len(calls) == 5:
            s.write_text("x")
        return stub(*a, **k)

    assert R.run_all(BUNDLE, p, object(), counting, "r", True, str(s)) == "stop-file"
    n1 = len(p.read_text().splitlines())
    s.unlink()
    assert R.run_all(BUNDLE, p, object(), stub, "r", True, None) is None
    units = R.read_units(p, True)
    assert len(units) == 5 * 2 * 4 and n1 < len(units)
    # live read quarantines smoke units
    assert R.read_units(p, False) == {}
    assert list(tmp_path.glob("r.jsonl.smoke-*"))


def test_preflight():
    ok = {"choices": [{"message": {"content": "ok"}}]}
    bad = {"choices": [{"message": {"content": "ok", "reasoning_content": "hmm"}}]}
    assert R.reasoning_preflight("u", post=lambda u, b: ok)["ok"]
    assert not R.reasoning_preflight("u", post=lambda u, b: bad)["ok"]


def test_main_refusals_and_run(stub, tmp_path, monkeypatch):
    assert R.main(["--run", "--server-url", "worker_general=http://127.0.0.1:1"]) == 2
    out, res = tmp_path / "o.json", tmp_path / "r.jsonl"
    args = ["--run", "--reasoning", "off", "--server-url", "worker_general=http://127.0.0.1:1",
            "--results", str(res), "--out", str(out), "--smoke", "--n-boot", "10"]
    pf_bad = lambda u: {"ok": False}  # noqa: E731
    assert R.main(args, primitives=object(), run_fn=stub, preflight=pf_bad) == 3
    rc = R.main(args, primitives=object(), run_fn=stub, preflight=lambda u: {"ok": True})
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["jev_reference"]["temperatures"] == [1.30, 1.92]


def test_pii_and_rounding():
    rep = R.finalize({"x": 1 / 3, "nested": [2 / 3]}, {})
    assert rep["x"] == 0.333333
    with pytest.raises(SystemExit):
        R.finalize({"s": "id 12345678" + "90123456"}, {})
    assert not R.PII_RE.search("order #3527 abc1234567890123 x")


def test_wrong_jev_temps_absent(full_units):
    _, u = full_units
    text = json.dumps(R.finalize(R.score(BUNDLE, u, None, n_boot=10, variants=("known",)), {}))
    for bad in ("3.29", "3.40", "2.74"):
        assert not re.search(rf"(?<![\d.]){re.escape(bad)}(?![\d])", json.dumps(R.JEV_REFERENCE))
    assert "1.92" in text


def test_dry_run():
    assert R.dry_run(BUNDLE) == 0
