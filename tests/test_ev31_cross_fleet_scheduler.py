"""Unit tests for EV-31 Cross-Fleet Arm-Parallelism Rebaseline Scheduler."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

_WORKTREE_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _WORKTREE_ROOT / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import ev31_cross_fleet_scheduler as E31  # noqa: E402


def test_canonical_four_partition_topology_and_full_96t():
    parts = E31.CANONICAL_PARTITIONS
    assert set(parts.keys()) == {
        "mi210_node0_0_15",
        "cpu_node0_16_23",
        "cpu_node1_24_47",
        "cpu_nodes23_48_95",
        "cpu_full_96t",
    }
    _, cores_mi210 = E31.parse_cpu_list(parts["mi210_node0_0_15"].cpu_list)
    _, cores_n0_tail = E31.parse_cpu_list(parts["cpu_node0_16_23"].cpu_list)
    _, cores_n1 = E31.parse_cpu_list(parts["cpu_node1_24_47"].cpu_list)
    _, cores_n23 = E31.parse_cpu_list(parts["cpu_nodes23_48_95"].cpu_list)
    _, cores_full = E31.parse_cpu_list(parts["cpu_full_96t"].cpu_list)

    assert len(cores_mi210) == 16
    assert len(cores_n0_tail) == 8
    assert len(cores_n1) == 24
    assert len(cores_n23) == 48
    assert cores_mi210 | cores_n0_tail | cores_n1 | cores_n23 == cores_full == frozenset(range(96))
    assert cores_mi210.isdisjoint(cores_n0_tail)
    assert parts["mi210_node0_0_15"].numa_nodes == (0,)
    assert parts["cpu_node0_16_23"].numa_nodes == (0,)
    assert parts["cpu_node1_24_47"].numa_nodes == (1,)
    assert parts["cpu_nodes23_48_95"].numa_nodes == (2, 3)
    assert parts["cpu_full_96t"].default_requires_quiet_host is True


def test_heterogeneous_gpu_cpu_lpt_packing_and_speedup():
    arms = [
        E31.make_arm_from_partition(
            "mi210_node0_0_15",
            arm_id="gpu_mi210",
            role="architect_critic",
            duration_s=300.0,
            ram_gb=64.0,
            vram_gb=64.0,
            port=8083,
            eval_mode="timing_partitioned",
        ),
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="cpu_q1_24t",
            role="worker_general",
            duration_s=240.0,
            ram_gb=96.0,
            port=8085,
            eval_mode="timing_partitioned",
        ),
        E31.make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="cpu_half23_48t",
            role="frontdoor",
            duration_s=180.0,
            ram_gb=192.0,
            port=8086,
            eval_mode="timing_partitioned",
        ),
        # Shares NUMA Node 0 with gpu_mi210, so must serialize behind gpu_mi210.
        E31.make_arm_from_partition(
            "cpu_node0_16_23",
            arm_id="cpu_n0_tail",
            role="eval_harness",
            duration_s=120.0,
            ram_gb=32.0,
            port=8084,
            eval_mode="non_timing",
        ),
    ]
    plan = E31.plan_cross_fleet_schedule(arms, campaign_id="hetero-pack-test")
    by_id = {a["arm_id"]: a for a in plan["scheduled_arms"]}

    assert by_id["gpu_mi210"]["start_s"] == 0.0
    assert by_id["cpu_q1_24t"]["start_s"] == 0.0
    assert by_id["cpu_half23_48t"]["start_s"] == 0.0
    assert by_id["cpu_n0_tail"]["start_s"] == 300.0
    assert by_id["cpu_n0_tail"]["end_s"] == 420.0

    assert plan["serial_makespan_s"] == 840.0
    assert plan["parallel_makespan_s"] == 420.0
    assert plan["speedup_vs_serial"] == 2.0
    assert plan["max_concurrent_arms"] == 3
    assert plan["peak_vram_gb"] == 64.0
    assert plan["peak_ram_gb"] == 352.0
    assert plan["invariants"]["valid"] is True
    assert E31.check_json_hygiene(plan) == []


def test_quiet_host_exclusive_barrier_and_non_timing_separation():
    arms = [
        E31.make_arm_from_partition(
            "cpu_full_96t",
            arm_id="quiet_96t",
            role="architect_general",
            duration_s=500.0,
            ram_gb=256.0,
            port=8070,
            eval_mode="timing_quiet",
            requires_quiet_host=True,
        ),
        E31.make_arm_from_partition(
            "mi210_node0_0_15",
            arm_id="eval_gpu_nontiming",
            role="eval_gpu",
            duration_s=200.0,
            ram_gb=48.0,
            vram_gb=48.0,
            port=8083,
            eval_mode="non_timing",
        ),
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="eval_q1_nontiming",
            role="eval_q1",
            duration_s=150.0,
            ram_gb=48.0,
            port=8085,
            eval_mode="non_timing",
        ),
    ]
    plan = E31.plan_cross_fleet_schedule(arms)
    by_id = {a["arm_id"]: a for a in plan["scheduled_arms"]}

    # Quiet-host 96T arm has duration 500 -> LPT places it first at [0, 500) solo.
    assert by_id["quiet_96t"]["start_s"] == 0.0
    assert by_id["quiet_96t"]["end_s"] == 500.0
    assert by_id["eval_gpu_nontiming"]["start_s"] == 500.0
    assert by_id["eval_q1_nontiming"]["start_s"] == 500.0
    assert plan["parallel_makespan_s"] == 700.0
    assert plan["serial_makespan_s"] == 850.0
    assert plan["protocol_mode"] == "mixed_quiet_and_partitioned"

    for iv in plan["concurrency_timeline"]:
        if "quiet_96t" in iv["active_arm_ids"]:
            assert iv["active_arm_ids"] == ["quiet_96t"]
            assert iv["concurrency"] == 1


def test_paired_abba_isolation_enforces_sequential_order():
    arms = [
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="abba_A1",
            role="abba_a",
            duration_s=100.0,
            ram_gb=64.0,
            port=8101,
            eval_mode="paired_abba",
            abba_group="pair_q1",
            abba_order=0,
        ),
        E31.make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="abba_B1",
            role="abba_b",
            duration_s=100.0,
            ram_gb=64.0,
            port=8102,
            eval_mode="paired_abba",
            abba_group="pair_q1",
            abba_order=1,
        ),
        E31.make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="abba_B2",
            role="abba_b",
            duration_s=100.0,
            ram_gb=64.0,
            port=8103,
            eval_mode="paired_abba",
            abba_group="pair_q1",
            abba_order=2,
        ),
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="abba_A2",
            role="abba_a",
            duration_s=100.0,
            ram_gb=64.0,
            port=8104,
            eval_mode="paired_abba",
            abba_group="pair_q1",
            abba_order=3,
        ),
    ]
    # Even though A and B sit on disjoint NUMA nodes, paired_abba must serialize A->B->B->A.
    plan = E31.plan_cross_fleet_schedule(arms)
    by_id = {a["arm_id"]: a for a in plan["scheduled_arms"]}
    assert (by_id["abba_A1"]["start_s"], by_id["abba_A1"]["end_s"]) == (0.0, 100.0)
    assert (by_id["abba_B1"]["start_s"], by_id["abba_B1"]["end_s"]) == (100.0, 200.0)
    assert (by_id["abba_B2"]["start_s"], by_id["abba_B2"]["end_s"]) == (200.0, 300.0)
    assert (by_id["abba_A2"]["start_s"], by_id["abba_A2"]["end_s"]) == (300.0, 400.0)
    assert plan["max_concurrent_arms"] == 1


def test_lpt_minimizes_makespan_over_fifo_on_same_partition():
    # Two NUMA-1 jobs (50s, 300s) + one NUMA-0 job (300s) + one dependent tail (50s on NUMA-0? No, independent).
    # On NUMA 1 with two slots? Let's test heterogeneous LPT tie/ordering vs dependency chain:
    # NUMA 0: a1 (100s) -> a2 (200s, depends_on a1) vs b1 (50s, NUMA 0).
    # Wait: on two disjoint partitions where one arm has a dependent tail:
    # Arm X (NUMA 1, 200s), Arm Y (NUMA 1, 100s), Arm Z (NUMA 2+3, 250s).
    arms = [
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="q1_short",
            role="worker",
            duration_s=100.0,
            ram_gb=48.0,
            port=8085,
        ),
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="q1_long",
            role="worker",
            duration_s=200.0,
            ram_gb=48.0,
            port=8088,
        ),
        E31.make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="half_long",
            role="frontdoor",
            duration_s=250.0,
            ram_gb=128.0,
            port=8086,
        ),
    ]
    plan = E31.plan_cross_fleet_schedule(arms)
    by_id = {a["arm_id"]: a for a in plan["scheduled_arms"]}
    # LPT MUST place q1_long (200s) before q1_short (100s) on Node 1 despite input order.
    assert by_id["q1_long"]["start_s"] == 0.0
    assert by_id["q1_long"]["end_s"] == 200.0
    assert by_id["q1_short"]["start_s"] == 200.0
    assert by_id["q1_short"]["end_s"] == 300.0
    assert by_id["half_long"]["start_s"] == 0.0
    assert plan["parallel_makespan_s"] == 300.0
    assert math.isclose(plan["speedup_vs_serial"], 550.0 / 300.0, rel_tol=0.0, abs_tol=1e-6)


def test_determinism_across_shuffled_inputs():
    arms = E31.build_reference_rebaseline_campaign()
    plan_forward = E31.plan_cross_fleet_schedule(arms)
    plan_reversed = E31.plan_cross_fleet_schedule(list(reversed(arms)))
    plan_rotated = E31.plan_cross_fleet_schedule(arms[3:] + arms[:3])

    assert json.dumps(plan_forward, sort_keys=True) == json.dumps(plan_reversed, sort_keys=True)
    assert json.dumps(plan_forward, sort_keys=True) == json.dumps(plan_rotated, sort_keys=True)


def _sched(arm: E31.ArmSpec, start_s: float, end_s: float) -> E31.ScheduledArm:
    v = E31.validate_arm_spec(arm)
    return E31._to_scheduled_arm(v, start_s, end_s)


def test_fail_closed_vram_and_gpu_collisions():
    # Single arm > 64 GiB VRAM refused upfront
    with pytest.raises(E31.ResourceCollisionError):
        E31.validate_arm_spec(
            E31.make_arm_from_partition(
                "mi210_node0_0_15",
                arm_id="vram_too_big",
                role="gpu",
                duration_s=60.0,
                ram_gb=64.0,
                vram_gb=72.0,
            )
        )

    # VRAM > 0 with empty gpu_devices refused upfront
    with pytest.raises(E31.ResourceCollisionError):
        E31.validate_arm_spec(
            E31.ArmSpec(
                arm_id="vram_no_gpu",
                role="gpu",
                partition_id="custom",
                port=8083,
                cpu_list="0-15",
                numa_nodes=(0,),
                gpu_devices=(),
                vram_gb=16.0,
                ram_gb=32.0,
                duration_s=60.0,
            )
        )

    # Concurrent GPU collision + VRAM > 64 GiB refused by check_schedule_invariants
    gpu_a = _sched(
        E31.make_arm_from_partition(
            "mi210_node0_0_15",
            arm_id="gpu_a",
            role="gpu",
            duration_s=60.0,
            ram_gb=32.0,
            vram_gb=40.0,
            port=8083,
        ),
        0.0,
        60.0,
    )
    gpu_b = _sched(
        E31.ArmSpec(
            arm_id="gpu_b",
            role="gpu",
            partition_id="custom",
            port=8089,
            cpu_list="24-31",
            numa_nodes=(1,),
            gpu_devices=("mi210_0",),
            vram_gb=32.0,
            ram_gb=32.0,
            duration_s=60.0,
        ),
        10.0,
        70.0,
    )
    rep = E31.check_schedule_invariants([gpu_a, gpu_b])
    assert rep.valid is False
    codes = {v.code for v in rep.violations}
    assert "gpu_device_collision" in codes
    assert "vram_overcommit" in codes
    with pytest.raises(E31.ResourceCollisionError):
        E31.check_schedule_invariants([gpu_a, gpu_b], raise_on_violation=True)


def test_fail_closed_ram_cpu_smt_numa_and_port_collisions():
    # Node RAM overcommit (> 288 GiB on Node 1)
    with pytest.raises(E31.ResourceCollisionError):
        E31.validate_arm_spec(
            E31.make_arm_from_partition(
                "cpu_node1_24_47",
                arm_id="ram_over",
                role="cpu",
                duration_s=60.0,
                ram_gb=300.0,
            )
        )

    # Implicit NUMA spoofing (cores 24-31 live on Node 1, but only NUMA 0 declared)
    with pytest.raises(E31.ResourceCollisionError):
        E31.validate_arm_spec(
            E31.ArmSpec(
                arm_id="spoof_numa",
                role="cpu",
                partition_id="custom",
                port=8110,
                cpu_list="24-31",
                numa_nodes=(0,),
                ram_gb=16.0,
                duration_s=60.0,
            )
        )

    # CPU SMT sibling collision (core 24 vs SMT sibling 120)
    smt_a = _sched(
        E31.ArmSpec(
            arm_id="smt_a",
            role="cpu",
            partition_id="custom",
            port=8111,
            cpu_list="24-31",
            numa_nodes=(1,),
            ram_gb=32.0,
            duration_s=60.0,
        ),
        0.0,
        60.0,
    )
    smt_b = _sched(
        E31.ArmSpec(
            arm_id="smt_b",
            role="cpu",
            partition_id="custom",
            port=8112,
            cpu_list="120-127",
            numa_nodes=(1,),
            ram_gb=32.0,
            duration_s=60.0,
        ),
        0.0,
        60.0,
    )
    rep_cpu = E31.check_schedule_invariants([smt_a, smt_b])
    assert rep_cpu.valid is False
    assert "cpu_set_collision" in {v.code for v in rep_cpu.violations}
    assert "numa_node_collision" in {v.code for v in rep_cpu.violations}

    # Port collision across completely disjoint NUMA nodes
    n1 = _sched(
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="n1_p",
            role="cpu",
            duration_s=60.0,
            ram_gb=32.0,
            port=8085,
            extra_ports=(9001,),
        ),
        0.0,
        60.0,
    )
    n23 = _sched(
        E31.make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="n23_p",
            role="cpu",
            duration_s=60.0,
            ram_gb=32.0,
            port=9001,
        ),
        30.0,
        90.0,
    )
    rep_port = E31.check_schedule_invariants([n1, n23])
    assert rep_port.valid is False
    assert {v.code for v in rep_port.violations} == {"port_collision"}


def test_fail_closed_quiet_host_abba_and_dependency_cycles():
    # Quiet-host overlap refused
    q96 = _sched(
        E31.make_arm_from_partition(
            "cpu_full_96t",
            arm_id="q96",
            role="cpu",
            duration_s=100.0,
            ram_gb=256.0,
            port=8070,
            requires_quiet_host=True,
        ),
        0.0,
        100.0,
    )
    q1 = _sched(
        E31.make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="q1_bad",
            role="cpu",
            duration_s=50.0,
            ram_gb=64.0,
            port=8085,
        ),
        50.0,
        100.0,
    )
    with pytest.raises(E31.QuietHostViolationError):
        E31.check_schedule_invariants([q96, q1], raise_on_violation=True)

    # Dependency cycle refused
    cyc_a = E31.make_arm_from_partition(
        "cpu_node1_24_47",
        arm_id="cyc_a",
        role="a",
        duration_s=50.0,
        ram_gb=32.0,
        port=8085,
        depends_on=("cyc_b",),
    )
    cyc_b = E31.make_arm_from_partition(
        "cpu_nodes23_48_95",
        arm_id="cyc_b",
        role="b",
        duration_s=50.0,
        ram_gb=32.0,
        port=8086,
        depends_on=("cyc_a",),
    )
    with pytest.raises(E31.ScheduleValidationError):
        E31.plan_cross_fleet_schedule([cyc_a, cyc_b])


def test_json_hygiene_detector_and_cli_modes(tmp_path):
    assert E31.check_json_hygiene({"bad_path": "/tmp/evil"}) != []
    assert E31.check_json_hygiene({"bad_int": 10**11}) != []
    assert E31.check_json_hygiene({"bad_str": "id " + ("9" * 13)}) != []
    assert E31.check_json_hygiene({"bad_float": 1.1234567}) != []
    assert E31.check_json_hygiene({"bad_tag": "ok [belief: clm_1]"}) != []
    assert E31.check_json_hygiene({"ok": 1.123456, "count": 42}) == []

    script_path = _BENCH_DIR / "ev31_cross_fleet_scheduler.py"
    proc_self = subprocess.run(
        [sys.executable, str(script_path), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    self_payload = json.loads(proc_self.stdout)
    assert self_payload["self_test_passed"] is True
    assert self_payload["reference_campaign"]["invariants"]["valid"] is True
    assert self_payload["reference_campaign"]["speedup_vs_serial"] > 1.5
    assert E31.check_json_hygiene(self_payload) == []

    # Round-trip --plan-json
    in_file = tmp_path / "campaign.json"
    out_file = tmp_path / "plan.json"
    in_file.write_text(
        json.dumps(
            {
                "campaign_id": "cli-roundtrip",
                "arms": [
                    {
                        "arm_id": "gpu_arm",
                        "partition_id": "mi210_node0_0_15",
                        "role": "architect_critic",
                        "duration_s": 120.0,
                        "ram_gb": 64.0,
                        "vram_gb": 64.0,
                        "port": 8083,
                    },
                    {
                        "arm_id": "q1_arm",
                        "partition_id": "cpu_node1_24_47",
                        "role": "worker_general",
                        "duration_s": 120.0,
                        "ram_gb": 64.0,
                        "port": 8085,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--plan-json",
            str(in_file),
            "--out",
            str(out_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    planned = json.loads(out_file.read_text(encoding="utf-8"))
    assert planned["campaign_id"] == "cli-roundtrip"
    assert planned["speedup_vs_serial"] == 2.0
    assert planned["invariants"]["valid"] is True
    assert E31.check_json_hygiene(planned) == []
