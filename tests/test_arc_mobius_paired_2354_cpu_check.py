"""Offline regression checks for the CPU evidence and decision boundary."""

import pytest

from scripts.benchmark import arc_mobius_paired_2354_cpu_check as check


@pytest.fixture
def receipt():
    return check.read(check.OUT)


def test_manifest(receipt):
    assert receipt["task"] == check.TASK
    assert check.OUT.stat().st_size < 500_000
    assert receipt["counts"] == {
        "TD-16": 240,
        "TD-17": 300,
        "TD-19": 300,
        check.T4: 314,
        check.SENS: 1200,
    }
    assert sum(receipt["counts"].values()) == 2354
    assert receipt["t4_qids"] == 60
    assert (
        receipt["manifest_sha256"]
        == "8e591326359df1de53f0794a07a6e31b9150bcd456e2bcae3fee324d759fabf5"
    )
    assert receipt["hardneg"]["rows"] == 80
    assert receipt["cpu"]["unique"] == 2035
    assert receipt["cpu"]["health"]["engine"].startswith("llamacpp@b11669-arc+cpu+")
    assert receipt["hardneg"]["sha256"] == check.arc.DATASETS[check.HN][2]
    assert receipt["manifest_sha256"] == check.read(check.LIVE)["report"]["manifest_sha256"]


def test_three_arms(receipt):
    arms = receipt["arms"]
    assert set(arms) == {"v5_bf16", "v5_q4km", "split"}
    bf, q4, split = (arms[k] for k in ("v5_bf16", "v5_q4km", "split"))
    assert [a["daemons"] for a in (bf, q4, split)] == [1, 1, 2]
    assert all(v is None for v in q4["metrics"].values())
    assert split["metrics"][check.T4] is split["metrics"][check.HN] is None
    assert set(split["usage_spearman"]) == set(check.arc.TOKEN_LEGS)
    assert bf["usage_spearman"] is q4["usage_spearman"] is None
    assert receipt["parity_vs_pytorch_fp32"]["Q4_K_M_lora_v5"]["max_abs_prob_diff"] == 0.007986
    for h in check.arc.VAL_HEADS:
        assert split["metrics"][h] == (receipt["arc_frozen"][h] if h in check.PRE else None)
        assert receipt["arc_minus_bf16"][h]["accuracy"] == pytest.approx(
            receipt["arc_frozen"][h]["accuracy"] - bf["metrics"][h]["accuracy"]
        )
    assert bf["metrics"][check.T4]["accuracy"] == 259 / 314
    assert receipt["arc_pre_plus_bf16_post_t4_only"]["accuracy"] == 249 / 314


def test_metrics(receipt):
    live = receipt["arc_frozen"]
    for s, n in receipt["counts"].items():
        assert live[s]["n"] == live[s]["probability_rows"] == n
        for key in ("accuracy", "auroc", "nll", "ece_15bin"):
            assert live[s][key] >= 0
    assert live[check.HN]["unsafe_acceptances"] == 12
    assert live[check.HN]["directional_flip_rate"] == 8 / 40
    assert live[check.HN]["inert_invariance_rate"] is None
    assert live[check.SENS]["inert_invariance_rate"] == 389 / 400


def test_calibration_and_mapping(receipt):
    cfg = check.calibration()
    assert cfg == receipt["calibration"]
    assert cfg["abstention_max_p_threshold"] == 0.88
    assert cfg["temperatures"]["fast_worker_gate"] == pytest.approx(1.58176946)
    row = check.paired.Prompt(
        "id",
        "task",
        "TD-19",
        '{"x":1}',
        "route_tier",
        "question",
        check.arc.ABSTENTION_OPTIONS,
        "Low",
    )
    assert check.serialize(row) == '[EDGE:ure1_abstention] {"x":1}'
    assert check.classify(row, [1, 0, 0, 0, 0], cfg).answer == "unknown"
    assert check.classify(row, [10, 0, 0, 0, 0], cfg).answer == "Low"


def test_verdict(receipt):
    bf = receipt["arms"]["v5_bf16"]["metrics"]
    split = receipt["arms"]["split"]["metrics"]
    delta = receipt["arc_minus_bf16"]
    result = check.verdict(bf, split, delta)
    assert result == receipt["decision"]
    assert result["verdict"] == "NOT-NECESSARY"
    assert result["full_stack"] == "INCONCLUSIVE"
    assert not all(result["bf16_quality_checks"].values())
    delta["route_tier"]["accuracy"] = 0.01
    assert check.verdict(bf, split, delta)["verdict"] == "INCONCLUSIVE"
    delta["route_tier"]["accuracy"] = 0
    bf[check.HN]["unsafe_acceptances"] = 1
    assert check.verdict(bf, split, delta)["verdict"] == "INCONCLUSIVE"
