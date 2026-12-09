import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import inf59_calkv_control_eval as ev  # noqa: E402


def test_key_tokens_and_strata():
    full = torch.tensor([[5., 0.], [0., 5.], [1., 1.], [2., 2.]])
    short = full.clone()
    short[1] = torch.tensor([5., 0.])
    mask = ev.key_token_mask(full, short)
    assert mask.tolist() == [False, True, False, False]
    assert ev.key_token_mask(full, short, top_p=.25).tolist() == mask.tolist()
    row = ev.stratify_kld(full, short, mask)
    assert row["key_kld"] > 4 and row["non_key_kld"] == 0
    assert row["full_kld"] == pytest.approx(row["key_kld"] / 4)
    json.dumps(row, allow_nan=False)


def test_cluster_control_progression():
    # Full cluster scores [-1, +1] have mean zero, but mass 2*cosh(1).
    # log-count underestimates that mass; C2 learns its residual per head.
    full_scores = torch.tensor([[[0., -1., 1.]]] * 2)
    full_values = torch.tensor([[[1., 0.], [0., 1.], [0., 1.]]] * 2)
    target = torch.einsum("hqc,hcd->hqd", full_scores.softmax(-1), full_values)
    scores = torch.zeros(2, 1, 2)
    values = torch.eye(2).repeat(2, 1, 1)
    sizes = [1, 2]
    teacher = target.transpose(0, 1).flatten(1) * 5

    def logits(bias):
        return ev.merged_attention(scores, values, sizes, rung="C2", constant_bias=bias).transpose(
            0, 1).flatten(1) * 5

    bias = ev.calibrate_constant_bias(lambda b: ev.token_kld(teacher, logits(b)).mean(), (2,), steps=120)
    losses = [ev.token_kld(teacher, ev.merged_attention(scores, values, sizes, rung=r).transpose(
        0, 1).flatten(1) * 5).mean().item() for r in ("C0", "C1")]
    losses.append(ev.token_kld(teacher, logits(bias)).mean().item())
    assert losses[0] > losses[1] > losses[2]
    assert losses[2] < 1e-6
    assert bias.tolist() == pytest.approx([0.4338, 0.4338], abs=.01)


def rows(c3=.1):
    return {name: {"token_ids": list(range(8)), "unit_ids": list(range(8)),
                   "key_mask": [True] * 4 + [False] * 4,
                   "per_token_kld": [value] * 8}
            for name, value in zip(ev.RUNGS, [.8, .6, .2, c3])}


def test_go_and_stop():
    good = ev.evaluate_calkv_ladder_gate(rows())
    assert good["decision"] == "GO" and good["key_delta_ci"][1] < 0
    json.dumps(good, allow_nan=False)
    for value in (.2, .3):
        assert ev.evaluate_calkv_ladder_gate(rows(value))["decision"] == "STOP_C2_NOT_BEATEN"
    assert ev.evaluate_calkv_ladder_gate(rows(), margin=.11)["decision"] == "STOP_C2_NOT_BEATEN"


def test_ci_and_full_regression_stop():
    r = rows()
    r["C3"]["per_token_kld"][:4] = [0., 0., 0., .7]
    result = ev.evaluate_calkv_ladder_gate(r)
    assert result["key_delta_c3_minus_c2"] < 0
    assert result["key_delta_ci"][1] > 0
    assert result["decision"] == "STOP_C2_NOT_BEATEN"
    r = rows()
    r["C3"]["per_token_kld"][4:] = [1.] * 4
    assert ev.evaluate_calkv_ladder_gate(r)["decision"] == "STOP_C2_NOT_BEATEN"


@pytest.mark.parametrize("rung", ev.RUNGS)
def test_missing_rung(rung):
    r = rows()
    del r[rung]
    assert ev.evaluate_calkv_ladder_gate(r)["decision"] == "INVALID_MISSING_RUNG"


@pytest.mark.parametrize("defect", ["ids", "mask", "empty", "nan", "length", "negative"])
def test_invalid_measurements(defect):
    r = rows()
    if defect == "ids":
        r["C3"]["token_ids"].reverse()
    elif defect == "mask":
        r["C3"]["key_mask"][0] = False
    elif defect == "empty":
        for row in r.values():
            row["key_mask"] = [False] * 8
    elif defect == "length":
        r["C3"]["per_token_kld"].pop()
    else:
        r["C3"]["per_token_kld"][0] = float("nan") if defect == "nan" else -1.
    assert ev.evaluate_calkv_ladder_gate(r)["decision"] == "INVALID_MISSING_RUNG"


def test_validation_and_empty_strata():
    x = torch.zeros(3, 2)
    row = ev.stratify_kld(x, x, [False] * 3)
    assert row["key_kld"] is None
    for p in (0, 1.1, float("nan")):
        with pytest.raises(ValueError):
            ev.key_token_mask(x, x, top_p=p)
    with pytest.raises(ValueError):
        ev.token_kld(x, torch.zeros(2, 2))
    with pytest.raises(ValueError):
        ev.token_kld(x, x + float("nan"))


def test_request_bootstrap_and_determinism():
    r = rows()
    for row in r.values():
        row["unit_ids"] = ["a"] * 2 + ["b"] * 6
    a = ev.evaluate_calkv_ladder_gate(r)
    assert a == ev.evaluate_calkv_ladder_gate(r)
    assert a["bootstrap_units"] == 2


def test_insufficient_request_units_fail_closed():
    r = rows()
    for row in r.values():
        row["unit_ids"] = ["one-request"] * 8
    assert ev.evaluate_calkv_ladder_gate(r)["decision"] == "INVALID_MISSING_RUNG"


@pytest.mark.parametrize("options", [{"margin": "bad"}, {"confidence": None},
                                     {"bootstrap_samples": 0}, {"margin": float("nan")}])
def test_bad_gate_configuration(options):
    assert ev.evaluate_calkv_ladder_gate(rows(), **options)["decision"] == "INVALID_MISSING_RUNG"


def test_top_tail_does_not_invent_dependency():
    logits = torch.zeros(8, 3)
    assert not ev.key_token_mask(logits, logits, top_p=.25).any()
