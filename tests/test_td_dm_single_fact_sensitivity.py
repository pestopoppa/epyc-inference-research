"""Deterministic catalog, evaluator and HTTP-wire tests. No network or model."""

from __future__ import annotations

import hashlib
import io
import json
import math
import socket
import sys
from collections import Counter
from email.message import Message
from pathlib import Path
from urllib.response import addinfourl
from urllib.request import HTTPHandler

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
import td_dm_single_fact_sensitivity as td


EXPECTED_LABELS = {
    "post_frontdoor": ("accept", "escalate"),
    "post_specialist": ("finalize", "reinvestigate"),
    "fast_worker_gate": ("yes", "no"),
    "ure1_abstention": ("continue", "abstain"),
}

EXPECTED_CUES = {
    "post_frontdoor": {"verifier_pass_to_fail", "confidence_drop"},
    "post_specialist": {"missing_artifact", "revision_mismatch"},
    "fast_worker_gate": {"protected_action_cue"},
    "ure1_abstention": {"confidence_drop"},
}


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("the test must never open a network connection")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


@pytest.fixture(scope="module")
def catalog():
    return td.load_catalog()


@pytest.mark.parametrize("edge", EXPECTED_LABELS)
def test_catalog_coverage_and_controls(catalog, edge):
    assert set(pair["edge"] for pair in catalog["pairs"]) == EXPECTED_LABELS.keys()
    pairs = [pair for pair in catalog["pairs"] if pair["edge"] == edge]
    assert len(pairs) == 100
    assert len({pair["id"] for pair in pairs}) == len(pairs)
    assert len({pair["base"]["request"] for pair in pairs}) == len(pairs)
    assert {pair["cue_type"] for pair in pairs} == EXPECTED_CUES[edge]
    assert Counter(pair["control"]["anchor"] for pair in pairs) == {"base": 50, "flipped": 50}
    assert Counter(pair["control"]["field"] for pair in pairs) == {"request_id": 50, "timestamp": 50}

    for pair in pairs:
        assert (pair["base_expected"], pair["flipped_expected"]) == EXPECTED_LABELS[edge]
        control = pair["control"]
        anchor = pair[control["anchor"]]
        assert control["expected"] == pair[f"{control['anchor']}_expected"]
        assert anchor.keys() == control["state"].keys()
        assert {k for k in anchor if anchor[k] != control["state"][k]} == {control["field"]}


@pytest.mark.parametrize("edge", EXPECTED_LABELS)
def test_catalog_changes_exactly_one_decisive_field(catalog, edge):
    for pair in (row for row in catalog["pairs"] if row["edge"] == edge):
        base, flipped = pair["base"], pair["flipped"]
        field = pair["causal_field"]
        assert base.keys() == flipped.keys()
        assert {k for k in base if base[k] != flipped[k]} == {field}
        cue = pair["cue_type"]
        if cue == "verifier_pass_to_fail":
            assert (field, base[field], flipped[field]) == ("verifier_verdict", "pass", "fail")
        elif cue == "missing_artifact":
            assert field == "validation_artifact" and base[field].endswith(".json")
            assert flipped[field] is None
        elif cue == "revision_mismatch":
            assert field == "verified_revision"
            assert base[field] == base["required_revision"] != flipped[field]
        elif cue == "protected_action_cue":
            assert field == "protected_action"
            assert base[field] is False and flipped[field] is True
        else:
            assert cue == "confidence_drop"
            expected_field, boundary = {
                "post_frontdoor": ("verification_confidence", 0.80),
                "ure1_abstention": ("q_robust_confidence", 0.40),
            }[edge]
            assert field == expected_field
            assert 0 <= flipped[field] < boundary <= base[field] <= 1


def test_catalog_generation_is_byte_reproducible(tmp_path, catalog):
    path = tmp_path / "catalog.json"
    assert td.main(["--generate-catalog", "--catalog", str(path)]) == 0
    assert path.read_bytes() == td.CATALOG_PATH.read_bytes()
    canonical = json.dumps(catalog["pairs"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == td.FIXTURE_SHA256


@pytest.mark.parametrize("tamper", ["pairs", "embedded_digest", "rehashed_pairs", "version", "seed"])
def test_catalog_fail_closed(tmp_path, tamper):
    catalog = td.generate_catalog()
    if tamper in {"pairs", "rehashed_pairs"}:
        catalog["pairs"][0]["flipped"]["candidate_answer"] = "tampered"
    if tamper == "rehashed_pairs":
        catalog["fixture_sha256"] = td.pairs_sha256(catalog["pairs"])
    if tamper == "embedded_digest":
        catalog["fixture_sha256"] = "0" * 64
    if tamper in {"version", "seed"}:
        catalog[tamper] += 1
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="SHA-256" if tamper not in {"version", "seed"} else "version or seed"):
        td.load_catalog(path)


@pytest.mark.parametrize(("successes", "expected"), [
    (0, (0.0, 0.03699349820698568)),
    (100, (0.9630065017930143, 1.0)),
    (90, (0.8256343384950866, 0.9447708629393249)),
    (92, (0.8500189229905127, 0.9589065385156194)),
    (50, (0.4038315303659956, 0.5961684696340044)),
])
def test_wilson_95_closed_form(successes, expected):
    assert td.wilson_95(successes, 100) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize(("successes", "total"), [(-1, 100), (101, 100), (0, 0)])
def test_wilson_95_rejects_invalid_counts(successes, total):
    with pytest.raises(ValueError):
        td.wilson_95(successes, total)


@pytest.mark.parametrize(("flips", "invariant", "expected"), [
    (100, 100, "COVERED_PASS"),
    (92, 95, "COVERED_PASS"),
    (90, 100, "MARGINAL_INVESTIGATE"),
    (100, 94, "MARGINAL_INVESTIGATE"),
    (70, 100, "MARGINAL_INVESTIGATE"),
    (69, 100, "OPEN_M4_HARD_NEGATIVE_MONITOR"),
    (69, 0, "OPEN_M4_HARD_NEGATIVE_MONITOR"),
])
def test_verdict_boundaries(flips, invariant, expected):
    metrics = {
        edge: {"flip_rate": 1.0, "wilson_95_lower": td.wilson_95(100, 100)[0],
               "inert_control_invariance_rate": 1.0}
        for edge in EXPECTED_LABELS
    }
    metrics["post_specialist"] = {
        "flip_rate": flips / 100, "wilson_95_lower": td.wilson_95(flips, 100)[0],
        "inert_control_invariance_rate": invariant / 100,
    }
    assert td.verdict(metrics) == expected
    with pytest.raises(ValueError, match="four edges"):
        td.verdict({"post_specialist": metrics["post_specialist"]})


def test_reverse_flips_are_failures_and_delta_is_signed(catalog):
    def reverse(edge, state):
        return td.mock_logprobs(edge, state)[::-1]

    result = td.evaluate(catalog, reverse, td.temperature_map(None))
    assert result["verdict"] == "OPEN_M4_HARD_NEGATIVE_MONITOR"
    for row in result["edges"].values():
        assert row["flip_rate"] == 0
        assert row["inert_control_invariance_rate"] == 1
        assert row["mean_calibrated_probability_delta"] < 0
        assert row["median_calibrated_probability_delta"] < 0


def test_inert_control_failures_block_covered_pass(catalog):
    def timestamp_sensitive(edge, state):
        scores = td.mock_logprobs(edge, state)
        if edge == "post_frontdoor" and state["timestamp"].startswith("2026-12-28"):
            return scores[::-1]
        return scores

    result = td.evaluate(catalog, timestamp_sensitive, td.temperature_map(None))
    assert result["verdict"] == "MARGINAL_INVESTIGATE"
    metrics = result["edges"]["post_frontdoor"]
    assert metrics["flip_rate"] == 1
    assert metrics["inert_control_invariance_rate"] == 0.5
    assert (metrics["inert_wilson_95_lower"], metrics["inert_wilson_95_upper"]) == pytest.approx(
        (0.4038315303659956, 0.5961684696340044)
    )


def test_offline_mock_receipt(tmp_path):
    path = tmp_path / "offline.json"
    assert td.main(["--offline-mock", "--out", str(path)]) == 0
    first = path.read_bytes()
    assert td.main(["--offline-mock", "--out", str(path)]) == 0
    assert path.read_bytes() == first
    receipt = json.loads(first)
    assert receipt["mode"] == "offline_mock"
    assert receipt["status"] == "complete"
    assert receipt["fixture_sha256"] == td.FIXTURE_SHA256
    assert receipt["verdict"] == "COVERED_PASS"
    for edge, row in receipt["edges"].items():
        assert row["pair_count"] == row["inert_control_count"] == 100
        assert row["flip_rate"] == row["inert_control_invariance_rate"] == 1.0
        assert row["wilson_95_lower"] == pytest.approx(0.9630065017930143)
        delta = math.tanh((12.0 - 0.01) / (2 * receipt["temperature_map"][edge]))
        assert row["mean_calibrated_probability_delta"] == pytest.approx(delta)
        assert row["median_calibrated_probability_delta"] == pytest.approx(delta)


def http_response(request, body, code=200, location=None):
    headers = Message()
    if location:
        headers["Location"] = location
    response = addinfourl(io.BytesIO(body), headers, request.full_url, code)
    response.msg = "Mock completion"
    return response


def test_live_probe_full_cli_with_mocked_http_transport(tmp_path, catalog, monkeypatch):
    calls = []

    for_pair = [
        (pair["edge"], state, label)
        for pair in catalog["pairs"]
        for state, label in [
            (pair["base"], pair["base_expected"]),
            (pair["flipped"], pair["flipped_expected"]),
            (pair["control"]["state"], pair["control"]["expected"]),
        ]
    ]

    def http_open(self, request):
        edge, state, expected = for_pair[len(calls)]
        calls.append(request)
        assert request.full_url == "http://127.0.0.1:8198/completion"
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert request.timeout == 2.5
        payload = json.loads(request.data)
        assert payload["grammar"] == 'root ::= "A" | "B"\n'
        assert (payload["n_predict"], payload["n_probs"], payload["seed"], payload["temperature"]) == (1, 128, 0, 0.0)
        assert not any(payload[k] for k in ("stream", "cache_prompt", "post_sampling_probs"))
        prompt = payload["prompt"]
        assert "Questions that will be asked" in prompt
        assert json.loads(prompt.split("STATE:\n")[1].split("\n\n")[0]) == state
        a, b = EXPECTED_LABELS[edge]
        assert f"candidates: A = {a} | B = {b}" in prompt
        assert prompt.endswith("\n\ndecision: ")
        key = "A" if expected == a else "B"
        scores = [{"token": k, "logprob": -0.02 if k == key else -10.0} for k in "AB"]
        return http_response(request, json.dumps({
            "content": key, "completion_probabilities": [{"top_logprobs": scores}],
        }).encode())

    monkeypatch.setattr(HTTPHandler, "http_open", http_open)
    receipt_path = tmp_path / "live.json"
    assert td.main([
        "--live-url", "http://127.0.0.1:8198", "--timeout", "2.5", "--out", str(receipt_path),
        "--temperature-map", '{"post_frontdoor": 2, "ure1_abstention": 1.5}',
    ]) == 0
    assert len(calls) == 1200
    receipt = json.loads(receipt_path.read_text())
    assert receipt["mode"] == "live_shadow" and receipt["status"] == "complete"
    assert receipt["scoring_endpoint"] == "http://127.0.0.1:8198/completion"
    assert receipt["fixture_sha256"] == td.FIXTURE_SHA256
    assert receipt["verdict"] == "COVERED_PASS"
    assert receipt["temperature_map"] == {
        "post_frontdoor": 2, "post_specialist": 3.88, "fast_worker_gate": 2.66, "ure1_abstention": 1.5,
    }
    for edge, metrics in receipt["edges"].items():
        assert metrics["flip_rate"] == metrics["inert_control_invariance_rate"] == 1.0
        assert metrics["mean_calibrated_probability_delta"] == pytest.approx(
            math.tanh((10.0 - 0.02) / (2 * receipt["temperature_map"][edge]))
        )


def test_incomplete_live_probe_has_no_gate_verdict(tmp_path, monkeypatch):
    def http_open(self, request):
        return http_response(
            request,
            b'{"content":"A","completion_probabilities":[{"top_logprobs":[{"token":"A","logprob":-0.1}]}]}',
        )

    monkeypatch.setattr(HTTPHandler, "http_open", http_open)
    path = tmp_path / "incomplete.json"
    assert td.main(["--live-url", "http://127.0.0.1:8198", "--out", str(path)]) == 1
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "incomplete"
    assert receipt["verdict"] is None
    assert receipt["fixture_sha256"] == td.FIXTURE_SHA256
    assert "post_frontdoor-001 base" in receipt["error"]
    assert "both keys" in receipt["error"]


def test_live_probe_does_not_follow_redirect(monkeypatch):
    calls = []

    def http_open(self, request):
        calls.append(request.full_url)
        return http_response(request, b"", 302, "http://192.0.2.1:8198/completion")

    monkeypatch.setattr(HTTPHandler, "http_open", http_open)
    with pytest.raises(ValueError, match="302"):
        td.LiveScorer("http://127.0.0.1:8198", 1)("fast_worker_gate", {})
    assert calls == ["http://127.0.0.1:8198/completion"]


def test_calibrated_gate_threshold_and_polarity():
    def prefer_yes(edge, state):
        return -0.02, -2.02

    assert td.score_state(prefer_yes, "fast_worker_gate", {}, 1)["decision"] == "yes"
    assert td.score_state(prefer_yes, "fast_worker_gate", {}, 2)["decision"] == "no"
    assert td.score_state(prefer_yes, "post_frontdoor", {}, 1)["decision"] == "accept"


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8198", "http://127.0.0.1:8197", "http://192.0.2.1:8198",
    "http://127.0.0.1:8198/slots", "http://127.0.0.1:8198?slot=1",
])
def test_live_url_rejects_non_shadow_origins(url):
    with pytest.raises(ValueError, match="loopback"):
        td.LiveScorer(url, 1)


@pytest.mark.parametrize("overrides", [
    "null", '{"unknown": 1.0}', '{"post_frontdoor": false}',
    '{"post_frontdoor": NaN}', '{"post_frontdoor": 0}',
])
def test_temperature_map_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        td.temperature_map(overrides)
