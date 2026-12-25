"""Static tests for the Stage 3 harness. No server or hardware access."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/benchmark/run_ds41f_dflash2_stage3.py"
SPEC = importlib.util.spec_from_file_location("stage3", SCRIPT)
stage3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage3)


@pytest.mark.parametrize(
    ("free0", "free1", "expected"),
    [(34, 33, (3, 3)), (36, 33, (3, 3)),
        (38, 33, (4, 3)), (4, 10, (0, 0)), (9, 12, (0, 0))],
)
def test_choose_layers_dflash2(free0, free1, expected):
    assert stage3.choose_layers_dflash2({"hip0_free_gib": free0, "hip1_free_gib": free1}) == expected


def test_choose_layers_reserve_threshold():
    snapshot = {"hip0_free_gib": 9 + 3 * stage3.LAYER_EXP_GIB, "hip1_free_gib": 33}
    assert stage3.choose_layers_dflash2(snapshot) == (2, 3)
    assert stage3.choose_layers_dflash2(snapshot, reserve_gib=4.5) == (2, 2)
    assert stage3.selected_layers(snapshot, 2, None) == (2, 3)
    with pytest.raises(ValueError, match="safe limits"):
        stage3.selected_layers(snapshot, 4, None)


@pytest.mark.parametrize(("n0", "n1"), [(0, 0), (0, 3), (3, 3), (4, 3), (40, 0)])
def test_build_ds41f_ot_args(n0, n1):
    flag, overrides = stage3.build_ds41f_ot_args(n0, n1)
    assert flag == "-ot"
    rules = [item.split("=") for item in overrides.split(",")]
    assert rules[0] == [r"per_layer_token_embd\.weight", "CPU"]
    for index in range(40):
        matching = [
            device for pattern, device in rules
            if re.fullmatch(pattern, f"blk.{index}.ffn_gate_exps.weight")
        ]
        expected = "ROCm0" if index < n0 else "ROCm1" if index < n0 + n1 else "CPU"
        assert matching == [expected]


def test_compute_spec_metrics():
    assert stage3.compute_spec_metrics(20, 12, 5) == {
        "draft_n": 20, "draft_acc": 12, "draft_accept_rate": 0.6,
        "mean_accept_len": 3.0, "tokens_per_verify": 4.0,
    }
    assert stage3.compute_spec_metrics(0, 0, None) == {
        "draft_n": 0, "draft_acc": 0, "draft_accept_rate": None,
        "mean_accept_len": None, "tokens_per_verify": None,
    }
    assert stage3.compute_spec_metrics(6, 0, 3)["tokens_per_verify"] == 1
    with pytest.raises(ValueError):
        stage3.compute_spec_metrics(6, 7, 3)


DRAFT_LOG = """llama_model_load_from_file_impl: using device ROCm0 (AMD Instinct MI210) - 32000 MiB free
llama_model_load_from_file_impl: using device ROCm1 (AMD Instinct MI210) - 32000 MiB free
load_tensors: ROCm1 model buffer size = 24000.00 MiB
llama_model_load_from_file_impl: using device ROCm1 (AMD Instinct MI210) - 8000 MiB free
load_arch_hparams: DFlash extract_layers = [4, 13, 21, 30, 39]
load_tensors: ROCm1 model buffer size = 2025.63 MiB
common_speculative_state_dflash_impl: - block_size=8, mask_token_id=128799, n_extract=5
"""


def test_parse_dflash_log():
    result = stage3.parse_dflash_log(DRAFT_LOG)
    assert result["load_error_count"] == 0
    assert result["extract_layers"] == [4, 13, 21, 30, 39]
    assert result["block_size"] == 8
    assert result["mask_token_id"] == 128799
    assert result["draft_on_rocm1"]
    assert result["draft_devices"] == ["ROCm1"]
    assert result["draft_model_buffer_devices"] == ["ROCm1"]


def test_parse_dflash_log_rejects_bad_placement_and_counts_errors():
    log = DRAFT_LOG.replace("ROCm1 model buffer size = 2025.63", "ROCm0 model buffer size = 2025.63")
    log += "llama_model_load: error loading model\nload_tensors: failed to load tensor foo\n"
    result = stage3.parse_dflash_log(log)
    assert result["load_error_count"] == 2
    assert not result["draft_on_rocm1"]
    assert not stage3.parse_dflash_log(DRAFT_LOG.split("load_arch_hparams")[0])["draft_on_rocm1"]


def check_batch(batch, slots, tokens, keys, n_max, depth=None):
    assert batch["np"] == slots
    assert batch["n_predict"] == tokens
    assert batch["rows"].keys() == keys
    assert batch["wall_s"] > 0
    rates = []
    for row in batch["rows"].values():
        assert isinstance(row["content"], str)
        assert row["sha256"] == hashlib.sha256(row["content"].encode()).hexdigest()
        timings = row["timings"]
        assert timings["predicted_n"] == tokens
        assert timings["prompt_n"] == depth if depth else timings["prompt_n"] > 0
        assert row["pred_tps"] == timings["predicted_per_second"] > 0
        rates.append(row["pred_tps"])
        expected = stage3.compute_spec_metrics(timings["draft_n"], timings["draft_acc"], n_max)
        assert {key: timings[key] for key in expected} == expected
    assert batch["mean_pred_tps"] == pytest.approx(sum(rates) / len(rates))
    assert batch["wall_agg_pred_tps"] == pytest.approx(len(rates) * tokens / batch["wall_s"])
    assert bool(sum(row["timings"]["draft_n"] for row in batch["rows"].values())) == bool(n_max)


def check_arm(arm, slots, n_max, depths, holdouts=True):
    assert arm["status"] == "complete"
    assert (arm["ctx"], arm["b"], arm["ub"], arm["np"], arm["n_max"]) == (
        40960 if slots == 1 else 32768, 36864, 512, slots, n_max,
    )
    assert arm["load_s"] >= 0
    assert arm["vram_delta"] == stage3.vram_delta(arm["vram_loaded"], arm["vram_before"])
    assert set(arm["vram_delta"]) == {
        f"{device}_used_{unit}" for device in ("hip0", "hip1", "total") for unit in ("bytes", "gib")
    }
    load = arm["server"]["load_report"]
    assert load["load_error_count"] == len(load["load_error_lines"])
    if n_max:
        assert load["draft_on_rocm1"] is True
        assert load["extract_layers"] == [4, 13, 21, 30, 39]
        assert load["block_size"] == 8
        assert load["mask_token_id"] == 128799
    if holdouts:
        check_batch(arm["holdouts"], slots, 128, stage3.PARITY_PROMPTS.keys(), n_max)
    assert set(arm["depths"]) == {f"d{depth}" for depth in depths}
    for depth in depths:
        check_batch(
            arm["depths"][f"d{depth}"], slots, 64 if depth == 16384 else 128,
            {f"slot_{i}" for i in range(slots)}, n_max, depth,
        )


def test_receipt_schema():
    if not (REPO / "data/2026-12-25/ds41f_dflash2_stage3_mi210/COLAB-DS41F-1214-DFLASH2-DRAFTER-1-STAGE3-MI210.json").exists():
        pytest.skip("Stage 3 receipt is generated by a live run")
    receipt = json.loads((REPO / "data/2026-12-25/ds41f_dflash2_stage3_mi210/COLAB-DS41F-1214-DFLASH2-DRAFTER-1-STAGE3-MI210.json").read_text())
    assert receipt["schema"] == stage3.SCHEMA
    assert receipt["stage"] in {"all", "ds41f-arms"}
    assert receipt["binary"] == str(stage3.V14_BIN)
    assert receipt["binary_revision"] == stage3.V14_REV
    assert receipt["timestamp_utc"].endswith("Z")
    assert receipt["drafter"]["path"] == str(stage3.DRAFT_MODEL)
    assert receipt["prior_ced_pred_tps"] == 18.31
    assert receipt["load_error_count"] == len(receipt["load_errors"])
    assert receipt["oom_count"] == len(receipt["oom_events"])
    assert receipt["verdict"] in {"GO", "NO_GO"}
    expected = dict(receipt)
    stage3.apply_verdict(expected)
    assert receipt["checks"] == expected["checks"]
    assert receipt["verdict"] == expected["verdict"]
    if receipt["status"] == "error":
        assert receipt["verdict"] == "NO_GO"
        assert receipt["errors"] or receipt["thermal_failure"]
        assert isinstance(receipt["arms"], dict)
        digest = receipt["drafter"]["sha256"]
        assert digest is None or re.fullmatch(r"[a-f0-9]{64}", digest)
        return
    assert receipt["status"] == "complete"
    assert not receipt["errors"]
    assert re.fullmatch(r"[a-f0-9]{64}", receipt["drafter"]["sha256"])
    layers = receipt["gpu_moe_layers"]
    assert 0 <= layers["total"] == layers["rocm0"] + layers["rocm1"] <= 40
    state = receipt["resident_state"]
    assert state["vram_delta"] == stage3.vram_delta(state["vram_resident_loaded"], state["vram_empty"])
    assert set(state["resident_baselines"]) == set(receipt["coresident_live_probes"]) == set(stage3.RESIDENTS)
    for name in stage3.RESIDENTS:
        baseline = state["resident_baselines"][name]["mean_pred_tps"]
        live = receipt["coresident_live_probes"][name]
        assert live["baseline_pred_tps"] == baseline > 0
        assert live["delta_pred_tps"] == pytest.approx(live["mean_pred_tps"] - baseline)
        assert live["regression_pct"] == pytest.approx(-100 * live["delta_pred_tps"] / baseline)
        assert len(live["runs"]) == len(state["resident_baselines"][name]["runs"]) == 2

    arms = receipt["arms"]
    base = arms["base_ced_np1"]
    check_arm(base, 1, None, (512, 4096, 16384))
    sweep = arms["dflash2_sweep_np1"]
    table = receipt["n_max_sweep"]
    parity = receipt["greedy_parity"]
    assert sweep.keys() == table.keys() == parity.keys() == {str(n) for n in stage3.N_MAX_VALUES}
    for key, arm in sweep.items():
        check_arm(arm, 1, int(key), (512, 4096))
        assert parity[key] == stage3.compare_parity(base, arm)
        assert table[key]["parity_exact_count"] == parity[key]["parity_exact_count"]
        assert table[key]["mean_parity_pred_tps"] == arm["holdouts"]["mean_pred_tps"]
        assert table[key]["speedup_vs_arm1"] == pytest.approx(
            arm["holdouts"]["mean_pred_tps"] / base["holdouts"]["mean_pred_tps"]
        )
    best = receipt["best_n_max"]
    assert best == int(max(table, key=lambda key: table[key]["mean_parity_pred_tps"]))
    assert receipt["speedup_vs_arm1"] == table[str(best)]["speedup_vs_arm1"]
    assert receipt["speedup_vs_prior_ced"] == pytest.approx(table[str(best)]["mean_parity_pred_tps"] / 18.31)
    check_arm(arms["dflash2_winner_np1"], 1, best, (16384,), holdouts=False)
    check_arm(arms["dflash2_np4"], 4, best, (512, 4096))
    check_arm(arms["base_ced_np4"], 4, None, (512,))
    assert set(receipt["depth_scaling"]) == {"d512", "d4096", "d16384"}
    for row in receipt["depth_scaling"].values():
        assert row["speedup_vs_arm1"] == pytest.approx(row["draft_pred_tps"] / row["base_pred_tps"])
        assert row["speedup_vs_prior_ced"] == pytest.approx(row["draft_pred_tps"] / 18.31)
    np4 = receipt["np4_comparison"]
    assert np4["holdout_parity"] == stage3.compare_parity(arms["base_ced_np4"], arms["dflash2_np4"])
    for workload in ("holdouts", "d512"):
        row = np4[workload]
        assert row["speedup"] == pytest.approx(row["draft_wall_agg_pred_tps"] / row["base_wall_agg_pred_tps"])


@pytest.mark.parametrize(
    ("temp", "regression", "speedup", "exact", "load_errors", "oom", "verdict"),
    [
        (79.9, 4.9, 1.01, 4, 0, 0, "GO"),
        (80, 4.9, 1.01, 4, 0, 0, "NO_GO"),
        (79.9, 5, 1.01, 4, 0, 0, "NO_GO"),
        (79.9, 4.9, 1, 4, 0, 0, "NO_GO"),
        (79.9, 4.9, 1.01, 3, 0, 0, "NO_GO"),
        (79.9, 4.9, 1.01, 4, 1, 0, "NO_GO"),
        (79.9, 4.9, 1.01, 4, 0, 1, "NO_GO"),
    ],
)
def test_verdict_thresholds(temp, regression, speedup, exact, load_errors, oom, verdict):
    receipt = {
        "status": "complete", "best_n_max": 5, "max_cpu_temp_c": temp,
        "load_error_count": load_errors, "oom_count": oom,
        "n_max_sweep": {
            str(n): {"parity_exact_count": exact if n == 7 else 4, "speedup_vs_arm1": speedup}
            for n in stage3.N_MAX_VALUES
        },
        "coresident_live_probes": {name: {"regression_pct": regression} for name in stage3.RESIDENTS},
    }
    stage3.apply_verdict(receipt)
    assert receipt["verdict"] == verdict
