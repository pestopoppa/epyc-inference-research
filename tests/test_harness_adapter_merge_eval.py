"""Unit tests for P11 offline BF16 merge, OpenCode A/B filter, and DFlash2 futility gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import harness_adapter_merge_eval as p11  # noqa: E402


def test_runtime_lora_and_export_lora_strictly_forbidden() -> None:
    with pytest.raises(ValueError, match="Forbidden runtime LoRA flag"):
        p11.validate_no_runtime_lora(["llama-server", "-m", "base.gguf", "--lora", "adapter.gguf"])

    with pytest.raises(ValueError, match="Forbidden runtime LoRA flag"):
        p11.validate_no_runtime_lora(["--lora-scaled", "adapter.gguf", "1.0"])

    with pytest.raises(ValueError, match="Forbidden tool"):
        p11.validate_no_runtime_lora(["./build/bin/llama-export-lora"])

    p11.validate_no_runtime_lora(["llama-server", "-m", "merged-Q8_0.gguf", "--jinja"])


def test_arm_specs_and_merge_plan_wiring() -> None:
    super_plan = p11.build_offline_merge_plan(p11.ADAPTER_ARMS["super_adapter"])
    assert super_plan["arm"]["target_port"] == 8083
    assert super_plan["arm"]["enable_thinking"] is True
    assert super_plan["arm"]["reasoning_effort"] == "medium"
    assert super_plan["runtime_lora_forbidden"] is True
    assert "--lora" not in super_plan["target_server_argv_preview"]
    assert super_plan["steps"][2]["argv"][-1] == "Q8_0"

    oc_plan = p11.build_offline_merge_plan(p11.ADAPTER_ARMS["opencode_adapted"])
    assert oc_plan["arm"]["target_port"] == 8080
    assert oc_plan["arm"]["enable_thinking"] is False


def test_filter_qualified_tasks_drops_always_pass_and_always_fail() -> None:
    pairs = [
        {"task_id": "t1", "baseline_passed": True, "candidate_passed": True},   # always-pass -> drop
        {"task_id": "t2", "baseline_passed": False, "candidate_passed": False}, # always-fail -> drop
        {"task_id": "t3", "baseline_passed": False, "candidate_passed": True},  # qualified win
        {"task_id": "t4", "baseline_passed": False, "candidate_passed": True},  # qualified win
        {"task_id": "t5", "baseline_passed": True, "candidate_passed": False},  # qualified loss
    ]
    qualified, summary = p11.filter_qualified_tasks(pairs)
    assert [r["task_id"] for r in qualified] == ["t3", "t4", "t5"]
    assert summary.total_pairs == 5
    assert summary.always_pass_filtered == 1
    assert summary.always_fail_filtered == 1
    assert summary.qualified_pairs == 3
    assert summary.candidate_only_pass == 2
    assert summary.baseline_only_pass == 1
    assert summary.pass1_gain_pp_all == pytest.approx(20.0)


def test_stop_on_futility_rules_exact_thresholds() -> None:
    # 1. pass@1 gain < +5.0 pp -> stop
    v_low_gain = p11.evaluate_stop_on_futility(
        pass1_gain_pp=4.99,
        dflash2_baseline_acceptance=0.60,
        dflash2_candidate_acceptance=0.60,
    )
    assert v_low_gain.stop_for_futility is True
    assert any("FUTILE_PASS_GAIN_BELOW_5PP" in r for r in v_low_gain.reasons)

    # 2. DFlash2 relative drop > 15% -> stop (0.60 -> 0.50 = 16.67% drop)
    v_drop = p11.evaluate_stop_on_futility(
        pass1_gain_pp=8.0,
        dflash2_baseline_acceptance=0.60,
        dflash2_candidate_acceptance=0.50,
    )
    assert v_drop.stop_for_futility is True
    assert any("FUTILE_DFLASH2_ACCEPTANCE_DROP_GT_15PCT" in r for r in v_drop.reasons)

    # 3. Exact boundary pass: +5.0 pp and exactly 15.0% relative drop -> continue
    v_ok = p11.evaluate_stop_on_futility(
        pass1_gain_pp=5.0,
        dflash2_baseline_acceptance=0.60,
        dflash2_candidate_acceptance=0.51,
    )
    assert v_ok.stop_for_futility is False
    assert v_ok.reasons == ()


def test_disk_headroom_and_dry_run_cli(capsys, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        p11.shutil,
        "disk_usage",
        lambda _p: p11.shutil._ntuple_diskusage(1000 * 1024**3, 800 * 1024**3, 200 * 1024**3),
    )
    disk = p11.check_disk_headroom(tmp_path, sequential_cleanup=True)
    assert disk["sufficient_headroom"] is True

    rc = p11.main(["--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert set(out["plans"]) == {"super_adapter", "opencode_adapted"}
