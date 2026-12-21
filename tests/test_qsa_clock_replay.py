import importlib.util
import hashlib
import struct
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "qsa_clock_replay", Path(__file__).parents[1] / "scripts/benchmark/qsa_clock_replay.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_clock_eviction_and_second_chance():
    cache = mod.ClockCache(3)
    assert cache.access_step([1, 2, 3]) == 3
    assert cache.access_step([1, 4]) == 1
    assert set(cache.locations) == {1, 3, 4}
    assert cache.bits == [True, True, False]
    assert cache.access_step([5]) == 1
    assert set(cache.locations) == {1, 4, 5}


def test_protected_hits_and_capacity():
    cache = mod.ClockCache(2)
    cache.access_step([1, 2])
    assert cache.access_step([3, 1]) == 1
    assert set(cache.locations) == {1, 3}
    with pytest.raises(ValueError):
        cache.access_step([1, 2, 3])


def test_bytes_and_replay_conservation():
    assert (mod.K_TOKEN, mod.V_TOKEN, mod.PAGE_BYTES) == (544, 288, 3328)
    steps = [{"layers": [[1, 2]] * 10}, {"layers": [[2, 3]] * 10}]
    first, second = mod.replay(steps, 2)
    assert first["miss_pages"] == 20
    assert second["miss_pages"] == 10
    assert second["h2d_bytes"] == 10 * 3328
    assert second["miss_rate"] == 0.5


def test_latency():
    assert mod.latency_ms(24_000_000, 24, 1, 20) == pytest.approx(1.02)
    assert mod.latency_ms(28_900_000, 28.9, 10, 50) == pytest.approx(1.5)
    assert mod.latency_ms(0) == 0


def test_binary_trace_and_cold_accounting(tmp_path):
    records = [(layer, [1, 2] if step == 0 else [2, 3])
               for step in range(2) for layer in range(10)]
    raw = b"".join(struct.pack("<ii2i", layer, 2, *values)
                   for layer, values in records)
    path = tmp_path / "trace.bin"
    path.write_bytes(raw)
    steps, metadata = mod.read_binary_trace(path, hashlib.sha256(raw).hexdigest(), 2)
    assert metadata["record_count"] == 20
    assert metadata["records_per_layer"] == 2
    for policy in ("clock", "lru"):
        result = mod.replay(steps, 2, policy, item_bytes=832)
        assert result[0]["miss_pages"] == 20
        assert result[1]["miss_pages"] == 10
        assert result[1]["h2d_bytes"] == 8320
    with pytest.raises(ValueError, match="SHA-256"):
        mod.read_binary_trace(path, "wrong", 2)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="truncated"):
        mod.read_binary_trace(path, expected_steps=2)


def test_shared_borrowing_and_conservation():
    steps = [{"layers": [[i % 4, (i + 1) % 4]] + [[0]] * 9} for i in range(12)]
    local = mod.replay(steps, 2, "lru")
    shared = mod.replay(steps, 2, "lru", pool_scope="global_shared")
    for row in local + shared:
        assert sum(row["layer_misses"]) == row["miss_pages"]
    a, b = mod.summarize(local), mod.summarize(shared)
    assert b["aggregate_total_misses"] <= .85 * a["aggregate_total_misses"]
    assert b["worst_layer_aggregate_misses"] <= .75 * a["worst_layer_aggregate_misses"]
    assert shared == mod.replay(steps, 2, "lru", pool_scope="global_shared")


def test_prefill_tail_and_validation():
    steps = [{"layers": [[8, 9, 10]] * 10}]
    for scope in ("per_layer", "global_shared"):
        rows = mod.replay(steps, 4, "lru", pool_scope=scope,
                          prefill_warmup_tail=8, prompt_len=40, divisor=4)
        assert rows[0]["layer_misses"] == [1] * 10
        rows = mod.replay(steps, 4, "lru", pool_scope=scope,
                          prefill_selections=[[8, 9, 10]] * 10)
        assert rows[0]["miss_pages"] == 0
    for tail, length in [(-1, 40), (41, 40), (1, None)]:
        with pytest.raises(ValueError):
            mod.replay(steps, 4, prefill_warmup_tail=tail, prompt_len=length)


def test_cli_global_warmup(tmp_path):
    import json
    import subprocess
    import sys

    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"steps": [{"layers": [[511]] * 10}]}))
    command = [sys.executable, mod.__file__, str(path), "--pool-scope", "global_shared",
               "--prefill-warmup-tail", "512", "--prompt-len", "512"]
    result = json.loads(subprocess.check_output(command, text=True))
    assert result["capacities"]["1024"][0]["miss_pages"] == 0


def test_sequential_protection_can_differ_from_whole_step():
    sequential = mod.LRUCache(2)
    sequential.access_step([(1, 1), (0, 1)])
    assert sequential.access_step([(0, 2)]) == 1
    assert sequential.access_step([(1, 1)]) == 1
    whole_step = mod.LRUCache(2)
    whole_step.access_step([(1, 1), (0, 1)])
    assert whole_step.access_step([(0, 2), (1, 1)]) == 1
