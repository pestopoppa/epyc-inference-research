"""Small algebra checks and replay of the retained first-block counters."""

import json

import numpy as np
import pytest

from scripts.benchmark import spec_relayspec_closedform_flashlight_ak as exp


def test_fp64_ridge():
    rng = np.random.default_rng(42)
    a, c = rng.normal(size=(2, 13, 5)).astype("f4")
    a64, c64 = a.astype(float), c.astype(float)
    for weights in (None, np.arange(13)):
        d = np.diag(1 / (c64 * c64).sum(axis=1) if weights is None else weights)
        expected = c64.T @ d @ a64 @ np.linalg.inv(a64.T @ d @ a64 + 0.2 * np.eye(5))
        w = exp.ridge(a, c, 0.2, weights)
        assert w.dtype == np.float64
        np.testing.assert_allclose(w, expected, atol=1e-12)
    with pytest.raises(ValueError):
        exp.ridge(a, c, weights=-np.ones(13))


def test_merge():
    rng = np.random.default_rng(51)
    f = rng.normal(size=(4, 15))
    w = rng.normal(size=(5, 3, 3))
    h = rng.normal(size=(5, 3, 9))
    expected = sum(block @ wi @ hi for block, wi, hi in zip(np.hsplit(f, 5), w, h, strict=True))
    np.testing.assert_allclose(exp.merge(f, w) @ np.vstack(h), expected, atol=1e-12)


def test_paired_conditional():
    result = exp.paired([0, 1, 3, 3], [0, 1, 2, 3], 3)
    assert result["ref"]["cumulative"]["per_position_rates"] == [0.75, 0.5, 0.5]
    assert result["ref"]["A_k"] == [0.75, 2 / 3, 1]
    assert result["delta_A_k"] == [0, 0, 0.5]
    assert result["ref"]["all_k_accepted"] == 0.5
    assert result["quant"]["all_k_accepted"] == 0.25
    assert result["r_AL"] == pytest.approx(10 / 11)
    assert exp.paired([0], [2], 2)["delta_A_k"] == [-1, None]
    with pytest.raises(ValueError):
        exp.paired([0], [], 3)
    with pytest.raises(ValueError):
        exp.acceptance([4], 3)


def test_appendix_h():
    assert exp.break_even(0.75, 0.5, 2) == dict(threshold=0.75, profitable=False)
    assert exp.break_even(0.751, 0.5, 2)["profitable"]
    assert not exp.break_even(0.74, 0.5, 2)["profitable"]
    with pytest.raises(ValueError):
        exp.break_even(1, 0.5, 0)


def test_receipt():
    assert exp.RECEIPT.stat().st_size < 500_000
    d = json.loads(exp.RECEIPT.read_text())
    assert d["id"] == exp.ID and d["protocol"]["prompts"] == exp.PROMPTS
    a, b = d["relay"], d["draft_runs"]
    assert a["status"] == "MEASURED" and a["merge_max_abs"] < 1e-9
    assert len(a["kappa_blocks"]) == 5 and a["kappa_fc"] >= 1
    assert set(a["errors"]) == {"baseline", "ridge", "64", "128", "256"}
    assert a["heldout_tokens"] == sum(map(len, a["token_ids"][len(exp.TRAIN) :]))
    assert a["paired_baseline_vs_ridge"] == exp.compare(a["baseline"], a["ridge"])
    for key, value in exp.compare(b["Q8_0"], b["Q4_K_M"]).items():
        assert d["flashlight"][key] == value
    for rows in [*b.values(), a["baseline"], a["ridge"]]:
        assert all(0 <= n <= k <= exp.K for row in rows for n, k in row["rounds"])
    assert set(d["flashlight"]["ref"]["cumulative"]) == {
        "spec_type",
        "generated_drafts",
        "accepted_drafts",
        "generated_tokens",
        "accepted_tokens",
        "mean_acceptance_length",
        "per_position_rates",
        "line_number",
    }
