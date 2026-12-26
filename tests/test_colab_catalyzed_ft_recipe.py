"""CPU-only tests for the reusable Catalyzed Finetuning recipe."""

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_catalyzed_ft_recipe as recipe  # noqa: E402


@pytest.fixture
def case():
    config = recipe.CatalyzedFTConfig("example/model", "checkpoint")
    target = {"w": np.array([3, -2, 1], dtype=np.float16)}
    donor = {"w": np.array([5, -4, 2], dtype=np.float16)}
    sft = {"w": np.array([9, -6, 3], dtype=np.float16)}
    leakage = recipe.check_split_overlap(["Train item"], ["Test item"])
    donor_prov = recipe.build_donor_provenance(config, target, donor, "donor-1", leakage)
    delta = recipe.compute_fp32_task_delta(donor, sft, donor_prov=donor_prov)
    delta_prov = recipe.build_delta_provenance(donor, sft, donor_prov=donor_prov)
    return SimpleNamespace(
        config=config, target=target, donor=donor, sft=sft, leakage=leakage,
        donor_prov=donor_prov, delta=delta, delta_prov=delta_prov,
    )


def test_exact_fp32_delta_and_transplant(case):
    assert case.delta["w"].dtype == np.float32
    np.testing.assert_array_equal(case.delta["w"], [4, -2, 1])
    merged = recipe.apply_fp32_task_delta(
        case.target, case.delta, 0.75, donor_prov=case.donor_prov, delta_prov=case.delta_prov
    )
    assert merged["w"].dtype == np.float32
    np.testing.assert_array_equal(merged["w"], [6, -3.5, 1.75])
    np.testing.assert_array_equal(case.target["w"], [3, -2, 1])
    assert case.delta_prov["delta_weights"]["l2_norm"] == pytest.approx(21 ** 0.5)
    assert case.delta_prov["delta_weights"]["max_abs"] == 4
    assert case.delta_prov["delta_weights"]["tensor_count"] == 1
    assert len(case.delta_prov["delta_weights"]["sha256"]) == 64


def test_fp32_rounding_precedes_subtraction(case):
    sft = {"w": np.array([5 + 2 ** -24, -4, 2], dtype=np.float64)}
    delta = recipe.compute_fp32_task_delta(case.donor, sft, donor_prov=case.donor_prov)
    np.testing.assert_array_equal(delta["w"], [0, 0, 0])


def test_k2_refuses_raw_base_missing_or_mismatched_provenance(case):
    with pytest.raises(ValueError, match="K2"):
        recipe.compute_fp32_task_delta(case.donor, case.sft)
    with pytest.raises(ValueError, match="K2"):
        recipe.compute_fp32_task_delta(case.target, case.sft, donor_prov=case.donor_prov)
    with pytest.raises(ValueError, match="K2"):
        recipe.build_donor_provenance(case.config, case.target, case.target, "raw", case.leakage)
    with pytest.raises(ValueError, match="K2"):
        recipe.apply_fp32_task_delta(case.target, case.delta, 0.5, donor_prov=case.donor_prov)
    with pytest.raises(ValueError, match="K2"):
        recipe.apply_fp32_task_delta(
            case.donor, case.delta, 0.5, donor_prov=case.donor_prov, delta_prov=case.delta_prov
        )
    with pytest.raises(ValueError, match="K2"):
        recipe.apply_fp32_task_delta(
            case.target, {"w": -case.delta["w"]}, 0.5,
            donor_prov=case.donor_prov, delta_prov=case.delta_prov,
        )


def test_leakage_guard(case):
    with pytest.raises(ValueError, match="overlap"):
        recipe.check_split_overlap([" Same\tquestion "], ["same question"])
    with pytest.raises(ValueError, match="nonempty"):
        recipe.check_split_overlap([], ["test"])
    with pytest.raises(ValueError, match="overlap"):
        recipe.build_donor_provenance(
            case.config, case.target, case.donor, "donor-1",
            {**case.leakage, "train_test_overlap": True},
        )


def readout(task, retention, ppl=12.0):
    return {"task": task, "retention": retention, "ppl": ppl}


def make_receipt(case, direct=None):
    return recipe.build_pareto_receipt(
        case.config, case.donor_prov, case.delta_prov, case.leakage,
        direct or readout(0.74, 0.686),
        {
            0.25: readout(0.79, 0.698),
            0.5: readout(0.86, 0.706, 13.0),
            0.75: readout(0.82, 0.71),
            1.0: readout(0.76, 0.684),
        },
    )


def test_pareto_and_json_roundtrip(case):
    receipt = make_receipt(case)
    assert receipt["pareto_frontier"] == [0.5, 0.75]
    assert receipt["recommended_lambda"] == 0.5
    recipe.validate_catalyzed_receipt(json.loads(json.dumps(receipt)))
    dominated = make_receipt(case, readout(0.95, 0.95))
    assert dominated["pareto_frontier"] == []
    assert dominated["recommended_lambda"] is None


@pytest.mark.parametrize("path", [
    ("direct_sft",), ("donor_provenance",), ("delta_provenance",), ("leakage_check",),
    ("lambda_readouts", "0.5"), ("lambda_readouts", "0.75"), ("lambda_readouts", "1.0"),
    ("direct_sft", "task"), ("lambda_readouts", "0.75", "retention"),
    ("lambda_readouts", "0.5", "ppl"), ("delta_provenance", "donor_sha256"),
])
def test_receipt_rejects_missing_evidence(case, path):
    receipt = copy.deepcopy(make_receipt(case))
    container = receipt
    for key in path[:-1]:
        container = container[key]
    del container[path[-1]]
    with pytest.raises(ValueError):
        recipe.validate_catalyzed_receipt(receipt)


def test_receipt_rejects_inconsistent_evidence(case):
    receipt = make_receipt(case)
    receipt["config"]["include_direct_sft_control"] = False
    with pytest.raises(ValueError, match="direct-SFT"):
        recipe.validate_catalyzed_receipt(receipt)
    receipt = make_receipt(case)
    receipt["recommended_lambda"] = 0.75
    with pytest.raises(ValueError, match="recommendation"):
        recipe.validate_catalyzed_receipt(receipt)
    receipt = make_receipt(case)
    receipt["leakage_check"] = {**case.leakage, "train_test_overlap": 1}
    with pytest.raises(ValueError, match="overlap"):
        recipe.validate_catalyzed_receipt(receipt)


def test_plan_cli_is_deterministic_and_offline():
    cmd = [
        sys.executable, "-S", str(PREP / "colab_catalyzed_ft_recipe.py"),
        "--target-model-id", "example/model", "--target-revision", "rev", "--mode", "lora",
    ]
    plan = subprocess.check_output([*cmd, "--plan"])
    assert plan == subprocess.check_output([*cmd, "--dry-run"])
    result = json.loads(plan)
    assert result["config"]["lambdas"] == [0.25, 0.5, 0.75, 1.0]
    assert result["config"]["mode"] == "lora"
    assert result["config"]["include_direct_sft_control"] is True
    assert result["readouts"] == ["task", "retention", "ppl"]


def test_run_cli_executes_control_and_sweep(case, monkeypatch, capsys):
    baselines = []
    evaluated = []

    def sft(config, baseline):
        assert config.mode == "lora"
        baselines.append(baseline)
        return {"w": baseline["w"] + np.array([4, -2, 1], dtype=np.float32)}

    def evaluate(config, weights):
        evaluated.append(weights["w"].copy())
        return readout(0.9 if weights["w"][0] == 5 else 0.7, 0.7)

    backend = SimpleNamespace(
        prepare=lambda config: (["train"], ["test"]),
        load_target=lambda config: case.target,
        catalyze=lambda config, target: ("donor", case.donor),
        sft=sft, evaluate=evaluate,
    )
    monkeypatch.setitem(sys.modules, "toy_colab_backend", backend)
    assert recipe.main([
        "--run", "--backend", "toy_colab_backend", "--mode", "lora",
        "--target-model-id", "example/model", "--target-revision", "checkpoint",
    ]) == 0
    assert baselines[0] is case.donor
    assert baselines[1] is case.target
    assert [float(weights[0]) for weights in evaluated] == [7, 4, 5, 6, 7]
    receipt = json.loads(capsys.readouterr().out)
    recipe.validate_catalyzed_receipt(receipt)
    assert receipt["recommended_lambda"] == 0.5
