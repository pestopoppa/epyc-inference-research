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
