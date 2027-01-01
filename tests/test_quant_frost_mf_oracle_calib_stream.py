import hashlib
import importlib.util
import itertools
import json
import resource
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/colab_prep/frost_calib_stream_and_mf_oracle.py"
SPEC = importlib.util.spec_from_file_location("frost_prep", SCRIPT)
frost = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frost)


def test_disk_gather_matches_in_memory(tmp_path):
    data = bytes(range(96))
    first, second, output = (tmp_path / name for name in ("first", "second", "output"))
    first.write_bytes(data[:36])
    second.write_bytes(data[36:])
    indices = [0, 3, 5, 6, 6, 10, 15]
    with frost.memory_budget() as cap:
        frost.gather_ngram_rows([first, second], 6, iter(indices), output, cap, 13)
        expected = b"".join(data[i * 6:(i + 1) * 6] for i in indices)
        assert output.read_bytes() == expected
        with pytest.raises(IndexError):
            frost.gather_ngram_rows([first, second], 6, [0, 16], output, cap, 13)
        assert output.read_bytes() == expected


@pytest.mark.parametrize("mode, weights", [("gptaq", [0.25, 1]), ("margin", [2 ** 0.5, 1.75])])
def test_streamed_calibration_matches_in_memory(tmp_path, mode, weights):
    records = tmp_path / "records"
    values = [[1, 2], [3, 1]]
    records.write_text("".join(
        json.dumps(dict(expert=0, hidden=hidden, probability=prob, logit_gap=gap)) + "\n"
        for hidden, prob, gap in zip(values, [0.5, 1], [1, 0], strict=True)
    ))
    with frost.memory_budget() as cap:
        result, = frost.collect_layer(records, 1, 2, mode, cap)
    reference = [sum(w * v ** 2 for w, v in zip(weights, col)) / sum(weights) for col in zip(*values)]
    mean = sum(reference) / len(reference)
    alpha = [(v / mean) ** 0.45 for v in reference]
    assert result[0] == pytest.approx(alpha)
    assert result[1] == pytest.approx([v / a ** 2 for v, a in zip(reference, alpha)])


def test_atomic_checkpoint_and_resume(tmp_path, monkeypatch):
    records = tmp_path / "records"
    context = tmp_path / "context"
    output = tmp_path / "out"
    records.write_text('{"expert":0,"hidden":[2],"probability":1}\n')
    context.write_bytes(b"context")
    layers = [(records, context), (records, None)]
    marker = output / "layer-0001.json"
    real_replace = frost.os.replace

    def interrupt(source, target):
        if target == marker:
            raise OSError("interrupted publication")
        real_replace(source, target)

    with frost.memory_budget() as cap:
        with monkeypatch.context() as patch:
            patch.setattr(frost.os, "replace", interrupt)
            with pytest.raises(OSError, match="interrupted publication"):
                frost.calibrate_layers(layers, output, 1, 1, "gptaq", cap)
        first = output / "layer-0000.bin"
        timestamp = first.stat().st_mtime_ns
        assert first.read_bytes() == struct.pack("<2d", 1, 4)
        assert (output / "layer-0000.ctx").read_bytes() == b"context"
        assert not marker.exists()
        frost.calibrate_layers(layers, output, 1, 1, "gptaq", cap)
        assert first.stat().st_mtime_ns == timestamp
        assert marker.exists()
        first.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="checksum mismatch"):
            frost.calibrate_layers(layers, output, 1, 1, "gptaq", cap)


def test_ram_cap_fails_closed(tmp_path):
    original = resource.getrlimit(resource.RLIMIT_AS)
    with pytest.raises(frost.MemoryBudgetExceeded), frost.memory_budget(0.001):
        pytest.fail("over-budget process started work")
    output = tmp_path / "manifest.json"
    with pytest.raises(frost.MemoryBudgetExceeded):
        frost.prepare_manifest(output, 0.001)
    assert not output.exists()
    with frost.memory_budget() as cap:
        assert resource.getrlimit(resource.RLIMIT_AS)[0] <= cap
        with pytest.raises(frost.MemoryBudgetExceeded):
            frost.gather_ngram_rows([], 1, [], output, cap, chunk_bytes=cap)
    assert resource.getrlimit(resource.RLIMIT_AS) == original
    assert not output.exists()


def test_swiglu_migration_invariance():
    up = [[Fraction(2)], [Fraction(-3)]]
    down = [[Fraction(3), Fraction(2)]]
    gate_after_silu = [Fraction(3, 2), Fraction(-7, 4)]
    diagonal = [Fraction(16), Fraction(4)]
    new_up, new_down, new_diagonal = frost.migrate_swiglu(up, down, diagonal, [Fraction(2), Fraction(1, 2)])
    before = sum(g * u[0] * d for g, u, d in zip(gate_after_silu, up, down[0]))
    after = sum(g * u[0] * d for g, u, d in zip(gate_after_silu, new_up, new_down[0]))
    assert before == after
    assert new_diagonal == [4, 16]


def test_weights():
    assert frost.observation_weight(0.25) == 1 / 16
    assert frost.observation_weight(0.25, 1) == 0.5
    assert frost.observation_weight(0.25, 0) == frost.observation_weight(0.25, 2) == 0.21875
    with pytest.raises(ValueError):
        frost.observation_weight(0.5, float("nan"))


def test_integer_accumulation_rounding_and_overflow():
    assert frost.exact_dot([
        ([1], [1], 2 ** 100), ([1], [1], Fraction(3, 2)), ([-1], [1], 2 ** 100),
    ]) == Fraction(3, 2)
    assert round(frost.exact_dot([([-5], [1], Fraction(1, 2))])) == -2
    with pytest.raises(OverflowError, match="int32"):
        frost.exact_dot([(itertools.repeat(-128, 131072), itertools.repeat(-128, 131072), 1)])
    with pytest.raises(TypeError, match="exact"):
        frost.exact_dot([([1], [1], 0.5)])


def test_positive_and_negative_zero_select_distinct_banks():
    banks = [[(7,) * 8], [(-9,) * 8]]
    assert frost.decode_frost_group([1] * 8, 0, 0, banks) == ((7,) * 8, 0)
    assert frost.decode_frost_group([1] * 8, 0, 0x8000, banks) == ((-9,) * 8, 0)
    assert frost.decode_frost_group([1] * 8, 0, 0x8001, banks)[1] == Fraction(1, 2 ** 24)


def test_bpw_and_fixture_parity():
    assert frost.bits_per_weight(194, 384) == Fraction(97, 24)
    assert frost.bits_per_weight(273, 512) == Fraction(273, 64)
    assert all(frost.oracle_checks().values())


def test_colab_manifest_sha256_schema(tmp_path):
    output = tmp_path / "manifest.json"
    subprocess.run([sys.executable, "-B", str(SCRIPT), "manifest", "--output", str(output)], check=True)
    for path in (output, frost.DEFAULT_MANIFEST):
        manifest = json.loads(path.read_text())
        assert manifest["schema"] == "quant.frost-mf.colab-prep.v1"
        assert manifest["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
        assert manifest["ram_cap_gib"] == 16.0
        assert 0 < manifest["measured_dry_run_rss_mib"] < 16 * 1024
        assert manifest["measured_dry_run_tracemalloc_mib"] > 0
        assert manifest["exact_integer_oracle_parity_checks"] == dict.fromkeys(frost.oracle_checks(), True)
        assert manifest["ready_for_s4_colab"] is True
        assert manifest["cu_used"] == 0.0
