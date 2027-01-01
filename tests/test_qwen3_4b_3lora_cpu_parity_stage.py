"""Validate the CPU staging receipt and the shape and trace comparisons."""

import json
from pathlib import Path

import pytest

from scripts.benchmark import qwen3_4b_3lora_cpu_parity_stage as stage

TRAINING_BASES = {
    "sdpo_lam1": "Qwen/Qwen3-4B-Thinking-2507",
    "autoclimb_sdpo_lora": "Qwen/Qwen3-4B",
    "learner1_memory_writer": "Qwen/Qwen3-4B",
}


@pytest.fixture(scope="module")
def receipt():
    raw = stage.RECEIPT.read_bytes()
    assert len(raw) < 200_000
    return json.loads(raw)


def test_receipt_schema_and_base_provenance(receipt):
    assert receipt["schema"] == stage.SCHEMA
    assert receipt["runtime_pass"] is True
    assert receipt["exact_training_base_ready"] is False
    assert set(receipt["adapters"]) == set(TRAINING_BASES)
    base = receipt["base"]
    assert base["path"] in base["discovered_ggufs"]
    assert base["source_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert base["plain_qwen3_4b_ggufs"] == []
    execution = receipt["execution"]
    assert execution["numa_node"] == 1
    assert execution["cpus"] == [24, 25, 26, 27]
    assert execution["nice"] == 19
    assert execution["HIP_VISIBLE_DEVICES"] == "-1"
    assert execution["sampling"] == stage.SAMPLING
    assert len(execution["prompts"]) == 3


@pytest.mark.parametrize("name", TRAINING_BASES)
def test_adapter_integrity_and_compatibility(receipt, name):
    adapter = receipt["adapters"][name]
    path = Path(adapter["path"])
    assert adapter["sha256_matches"] is True
    assert adapter["sha256"] == stage.verified_sha256(path)
    assert adapter["training_receipt_sha256"] == stage.verified_sha256(Path(adapter["training_receipt"]))
    assert adapter["security"]["exit_code"] == 0
    assert adapter["security"]["status"] == stage.security_scan(path)["status"] == "[CLEAN]"
    assert adapter["security"]["detail"].startswith(f"[CLEAN] {path} ")
    assert (adapter["version"], adapter["architecture"]) == (3, "qwen3")
    assert (adapter["tensor_count"], adapter["rank"], adapter["alpha"]) == (288, 16, 32.0)
    assert set(adapter["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    assert adapter["compatible_target_pairs"] == 144
    assert adapter["shape_match_fraction"] == 1.0
    assert adapter["training_base"] == TRAINING_BASES[name]
    assert adapter["training_base_repo_matches"] is False


@pytest.mark.parametrize("arm", ["bypass", "restored_bypass"])
def test_adapter_bypass(receipt, arm):
    comparison = stage.compare(receipt["traces"]["base"], receipt["traces"][arm])
    assert receipt[arm] == comparison
    assert comparison["parity_pass"]
    assert comparison["max_abs"] <= receipt["tolerance"] == 1e-5
    assert all(row["top1_equal"] for row in comparison["by_prompt"].values())
    assert [row["scale"] for row in receipt["execution"]["scales"][arm]] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("name", TRAINING_BASES)
def test_active_adapter_shift_and_isolation(receipt, name):
    traces = receipt["traces"]
    active = traces["active"][name]
    shift = stage.compare(traces["base"], active)
    assert receipt["adapters"][name]["active_shift"] == shift["max_abs"] > 1e-5
    assert all(row["shared_logprobs"] > 0 for row in shift["by_prompt"].values())

    isolated = stage.compare(traces["standalone"][name], active)
    assert receipt["adapters"][name]["standalone_vs_multi"] == isolated
    assert isolated["parity_pass"]
    assert isolated["max_abs"] <= 1e-5

    states = receipt["execution"]["scales"]
    assert {Path(row["path"]).stem: row["scale"] for row in states[name]} == {
        adapter: float(adapter == name) for adapter in TRAINING_BASES
    }
    assert len(states[f"standalone_{name}"]) == 1
    assert Path(states[f"standalone_{name}"][0]["path"]).stem == name
    assert states[f"standalone_{name}"][0]["scale"] == 1.0


def test_shape_comparison_rejects_transposed_base_target():
    base = {f"blk.0.{target}.weight": (16, 24) for target in stage.TARGETS}
    adapter = {}
    for target in base:
        adapter[f"{target}.lora_a"] = (16, 4)
        adapter[f"{target}.lora_b"] = (4, 24)
    assert stage.check_shapes(adapter, base, layers=1) == (4, 4)
    base["blk.0.attn_q.weight"] = (24, 16)
    with pytest.raises(ValueError, match=r"blk\.0\.attn_q\.weight: incompatible shapes"):
        stage.check_shapes(adapter, base, layers=1)


def test_shift_excludes_different_autoregressive_prefixes():
    base = {"p": [[[1, -0.5], [2, -1.0]], [[3, -0.5]]]}
    active = {"p": [[[2, -0.5], [1, -1.0]], [[3, -20.0]]]}
    result = stage.compare(base, active)
    assert result["max_abs"] == 0.5
    assert result["by_prompt"]["p"]["shared_logprobs"] == 2
    assert not result["parity_pass"]


def test_completion_trace_rejects_nonfinite_logprobs():
    row = {
        "id": 0, "logprob": 0.0,
        "top_logprobs": [{"id": i, "logprob": -float(i)} for i in range(5)],
    }
    result = {"tokens": [0], "tokens_predicted": 1, "completion_probabilities": [row]}
    assert stage.completion_trace(result) == [[[i, -float(i)] for i in range(5)]]
    row["top_logprobs"][-1]["logprob"] = float("-inf")
    with pytest.raises(ValueError, match="Invalid greedy"):
        stage.completion_trace(result)
