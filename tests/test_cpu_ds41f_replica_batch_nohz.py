import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "benchmark" / "cpu_ds41f_replica_nohz"))
import host_irq_c6_audit as host  # noqa: E402
import run_cpu_ds41f_replica_batch_nohz as bench  # noqa: E402


@pytest.mark.parametrize(("cpus", "threads"), [
    (tuple(range(47, 96)), 49),
    (tuple(range(47, 95)), 48),
    (tuple(range(49, 97)), 48),
    (bench.ALL, 47),
    ((48, 48), 2),
    ((), 0),
])
def test_command_refuses_invalid_affinity(cpus, threads):
    with pytest.raises(ValueError):
        bench.command(cpus, threads, 18460, 2, 0, 2048)


def test_live_refuses_staging_affinity(monkeypatch):
    monkeypatch.setattr(bench.os, "sched_getaffinity", lambda _: set(range(38, 48)))
    monkeypatch.setattr(sys, "argv", ["runner", "--run"])
    with pytest.raises(SystemExit, match="2"):
        bench.main()


def test_plan_equal_resources():
    plan = bench.plan()
    for width in (2, 4):
        commands = plan[f"batch{width}"]
        replicas = plan[f"replica{width}"]
        masks = [set(map(int, cmd[cmd.index("-c") + 1].split(","))) for cmd in replicas]
        assert masks[0].isdisjoint(masks[1])
        assert masks[0] | masks[1] == set(bench.ALL)
        for arm in (commands, replicas):
            assert sum(int(cmd[cmd.index("-np") + 1]) for cmd in arm) == width
            assert sum(int(cmd[cmd.index("-t") + 1]) for cmd in arm) == 48
            assert all("--interleave=2,3" in cmd and "--mmap" in cmd for cmd in arm)


def test_aggregation_and_comparison():
    batch = bench.aggregate([{"start": 0, "first": 1, "end": 4, "tokens": 10},
                             {"start": 0, "first": 2, "end": 5, "tokens": 10}])
    replica = bench.aggregate([{"start": 0, "first": 1, "end": 3, "tokens": 10},
                               {"start": 0, "first": 1, "end": 4, "tokens": 10}])
    assert batch["aggregate_tok_s"] == 4
    assert batch["decode_window_tok_s"] == 4.5
    assert batch["all_requests_decode_overlap_s"] == 2
    assert replica["aggregate_tok_s"] == 5
    assert bench.comparison({"batch2-0": batch, "replica2-0": replica})["width2"] == [
        {"block": 0, "replica_over_batch_tok_s": 1.25}
    ]


def test_expert_union():
    assert bench.expected_union(256, 6, 1) == 6
    assert 6 < bench.expected_union(256, 6, 2) < 12
    a, b = list(range(6)), list(range(3, 9))
    observed = bench.empirical_union([[[a, b], [a, a]]], 2)
    assert observed == {"step_layers": 2, "mean_union": 7.5, "mean_separate": 12,
                        "separate_to_union": 1.6}
    with pytest.raises(ValueError):
        bench.empirical_union([[[a], [[0] * 6]]], 2)


def test_irq_parser_and_missing_or_reset():
    before = host.parse_loc(" CPU28 CPU48 CPU49\n LOC: 10 20 30 Local timer interrupts\n")
    after = host.parse_loc(" CPU49 CPU48 CPU28\n LOC: 1 32 14 Local timer interrupts\n")
    groups = host.irq_rates(before, after, 2)["groups"]
    assert groups["benchmark"]["per_cpu_hz"] == {48: 6}
    assert 49 in groups["benchmark"]["missing_cpus"]
    assert groups["reference"]["mean_hz"] == 2
    assert host.parse_loc(" CPU28\n NMI: 1\n") == {}


def test_c6_parser(tmp_path):
    state = tmp_path / "cpuidle/state2"
    state.mkdir(parents=True)
    for name, value in {"name": "C6", "latency": "120", "disable": "0", "usage": "312"}.items():
        (state / name).write_text(value)
    assert host.idle_states(tmp_path)["state2"] == {
        "name": "C6", "latency": 120, "disable": 0, "usage": 312, "time": None
    }


def test_memory_budget():
    nodes = host.parse_numa("node 2 size: 290244 MB\nnode 3 size: 290225 MB\n")
    budget = bench.memory_budget(nodes, 403 * bench.GIB)
    assert budget["shared_mmap_capacity_fit"]
    assert not budget["private_replica_weight_fit"]
    assert budget["required_per_node_bytes"] == 249.5 * bench.GIB


def test_hydration_latency_math():
    rows = [{"ttft_s": 4, "cache_n": 0, "output_ids": [7]},
            {"ttft_s": 1, "cache_n": 16382, "output_ids": [7]},
            {"ttft_s": 2, "cache_n": 16380, "output_ids": [8]}]
    result = bench.hydration_math(rows)
    assert result[1]["cold_over_turn_ttft"] == 4
    assert result[1]["ttft_saved_s"] == 3
    assert result[1]["cache_n"] == 16382
    assert not result[2]["matches_cold_tokens"]


def test_native_sse_timing(monkeypatch):
    timing = {"cache_n": 5, "prompt_n": 2, "predicted_n": 2, "predicted_per_second": 8}
    events = [{"tokens": [123], "stop": False}, {"tokens": [456], "stop": False},
              {"tokens": [], "stop": True, "timings": timing}]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    monkeypatch.setattr(bench, "request", lambda *_: io.BytesIO(body.encode()))
    stamps = iter([1.0, 1.5, 1.75, 2.0])
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(stamps))
    row = bench.complete(18460, [0], 2, True)
    assert row["cache_n"] == 5
    assert row["ttft_s"] == 0.5
    assert row["mean_itl_s"] == 0.25
    assert row["per_request_tok_s"] == 4


def test_dry_run_schema(monkeypatch, tmp_path, capsys):
    fixture = tmp_path / "audit.json"
    fixture.write_text(json.dumps({"numa": {"2": {"size_mib": 290244}, "3": {"size_mib": 290225}}}))
    monkeypatch.setattr(bench, "AUDIT", fixture)
    monkeypatch.setattr(bench, "identity", lambda _: [0, 0, 1, 0])
    monkeypatch.setattr(sys, "argv", ["runner", "--dry-run"])

    def disallow(*_args, **_kwargs):
        pytest.fail("dry-run attempted live work")

    monkeypatch.setattr(bench, "audit", disallow)
    monkeypatch.setattr(bench, "collect", disallow)
    monkeypatch.setattr(bench.subprocess, "Popen", disallow)
    bench.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema_version"] == 1
    assert receipt["task"] == bench.TASK
    assert receipt["mode"] == "dry-run"
    assert receipt["results"] == {}
    assert receipt["expert_union"]["2"]["empirical"] is None
    assert len(receipt["commands"]) == 6
    assert list(tmp_path.iterdir()) == [Path(fixture)]
