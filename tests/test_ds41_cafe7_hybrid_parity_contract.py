"""Offline acceptance and adversarial witnesses for CAFE-7 DS41 P4."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import ds41_cafe7_hybrid_parity_contract as c


ROUTE = [8, 3, 9, 1, 7, 2]
# Cancellation exposes reassociation and split partial-sum mistakes.
OUTPUTS = {e: [v, v / 2] for e, v in zip(ROUTE, [1e20, 1, -1e20, 3, 0.25, -2])}
FLAGS = ["-ffp-contract=off", "-fno-fast-math"]


def test_every_cpu_gpu_partition_has_exact_fixed_route_reduction() -> None:
    expected = c.deterministic_split_reduce(ROUTE, [1] * 6, OUTPUTS, {})
    assert expected.tolist() == [1.25, 0.625]
    for mask in itertools.product((False, True), repeat=6):
        cpu = {e: OUTPUTS[e] for e, is_cpu in zip(ROUTE, mask) if is_cpu}
        gpu = {e: OUTPUTS[e] for e in reversed(ROUTE) if e not in cpu}
        result = c.verify_route_pinned(ROUTE, ROUTE, [1] * 6, OUTPUTS, cpu, gpu, FLAGS)
        assert all(result.values())


def test_route_and_expert_bitwise_mismatch_fail_even_if_merged_cancels() -> None:
    changed = {e: list(v) for e, v in OUTPUTS.items()}
    changed[3][0] = 2
    result = c.verify_route_pinned(ROUTE, ROUTE, [1] * 6, OUTPUTS, changed, {}, FLAGS)
    assert not result["passed"] and not result["expert_bitwise_equal"]
    assert result["merged_bitwise_equal"]  # cancellation must not hide an expert mismatch
    with pytest.raises(ValueError, match="order"):
        c.verify_route_pinned(ROUTE, ROUTE[::-1], [1] * 6, OUTPUTS, OUTPUTS, {}, FLAGS)


@pytest.mark.parametrize("flags", [[], ["-ffp-contract=fast"], FLAGS + ["-ffp-contract=on"],
                                    FLAGS + ["-ffast-math"], FLAGS + ["-Ofast"],
                                    FLAGS + ["-fassociative-math"], FLAGS + ["-funsafe-math-optimizations"]])
def test_unsafe_compiler_flags_rejected(flags: list) -> None:
    with pytest.raises(ValueError):
        c.validate_compile_flags(flags)


@pytest.mark.parametrize("route,weights,cpu,gpu", [
    (ROUTE[:5], [1] * 6, OUTPUTS, {}), ([1] * 6, [1] * 6, OUTPUTS, {}),
    ([-1] + ROUTE[1:], [1] * 6, OUTPUTS, {}),
    (ROUTE, [1] * 5, OUTPUTS, {}), (ROUTE, [float("nan")] * 6, OUTPUTS, {}),
    (ROUTE, [1] * 6, OUTPUTS, {8: [1, 2]}),
    (ROUTE, [1] * 6, {}, {}), (ROUTE, [1] * 6, {**OUTPUTS, 8: [1]}, {}),
    (ROUTE, [1] * 6, {**OUTPUTS, 8: [float("inf"), 0]}, {}),
])
def test_bad_split_witnesses_rejected(route, weights, cpu, gpu) -> None:
    with pytest.raises(ValueError):
        c.deterministic_split_reduce(route, weights, cpu, gpu)


def test_kld_gate_uses_worst_token_and_no_support_smoothing() -> None:
    p = [[0.5, 0.5], [0, 1]]
    assert c.free_route_kld_gate(p, p, 0)["passed"]
    assert c.free_route_kld_gate([[0, 1]], [[0.1, 0.9]], 0.11)["passed"]
    assert not c.free_route_kld_gate(p, [[0.5, 0.5], [0.1, 0.9]], 0.06)["passed"]
    result = c.free_route_kld_gate([[1, 0]], [[0, 1]], 100)
    assert not result["passed"] and result["support_mismatch"]
    assert result["max_token_kld"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("p,q,threshold", [
    ([[1]], [[1]], -1), ([[1]], [[1]], float("inf")),
    ([1], [1], 0), ([], [], 0), ([[1]], [[0.5, 0.5]], 0),
    ([[0.4, 0.4]], [[0.4, 0.6]], 1), ([[-1, 2]], [[0, 1]], 1),
    ([[float("nan")]], [[1]], 1),
])
def test_kld_invalid_inputs(p, q, threshold) -> None:
    with pytest.raises(ValueError):
        c.free_route_kld_gate(p, q, threshold)


@pytest.mark.parametrize("scale", [0, 1, 126, 127, 128, 254])
def test_direct_mxfp4_e8m0_and_nibble_roundtrip(scale: int) -> None:
    codes = list(range(16)) * 2
    packed = c.pack_mxfp4_block(scale, codes)
    assert len(packed) == 17 and packed[0] == scale
    assert packed[1:] == bytes(i | i << 4 for i in range(16))
    assert c.unpack_mxfp4_block(packed) == (scale, tuple(codes))
    result = c.direct_mxfp4_read_witness(packed * 2, 17, scale, codes)
    assert result["passed"] and result["direct_packed"]
    assert result["decoded_values"][7] == 6 * 2.0 ** (scale - 127)
    assert result["decoded_values"][15] == -6 * 2.0 ** (scale - 127)


def test_mxfp4_nibble_halves_and_signed_zero_preserved() -> None:
    codes = list(range(16)) + list(reversed(range(16)))
    packed = c.pack_mxfp4_block(127, codes)
    assert packed[1] == 0xF0 and packed[16] == 0x0F
    result = c.direct_mxfp4_read_witness(packed, 0, 127, codes)
    assert np.signbit(result["decoded_values"][8])
    assert c.unpack_mxfp4_block(packed)[1] == tuple(codes)


@pytest.mark.parametrize("scale,codes", [(255, [0] * 32), (-1, [0] * 32), (1, [0] * 31),
                                          (1, [16] * 32), (1, [-1] * 32), (1, [0.5] * 32)])
def test_mxfp4_invalid_encoding(scale, codes) -> None:
    with pytest.raises(ValueError):
        c.pack_mxfp4_block(scale, codes)


@pytest.mark.parametrize("offset,address,alignment", [(1, 256, 256), (-17, 256, 256), (17, 256, 256),
                                                      (0, 257, 256), (0, 256, 0)])
def test_mxfp4_alignment_and_bounds(offset, address, alignment) -> None:
    with pytest.raises(ValueError):
        c.direct_mxfp4_read_witness(bytes(17), offset, 0, [0] * 32, address, alignment)


def test_mxfp4_corruption_scale_and_payload_rejected() -> None:
    for source in (bytes([255]) + bytes(16), bytes([128]) + bytes(16), bytes([127, 1]) + bytes(15), bytes(16)):
        with pytest.raises(ValueError):
            c.direct_mxfp4_read_witness(source, 0, 127, [0] * 32)


def test_seqmoe_fixed_pool_graph_pointers_lookup_reuse_and_zero_churn() -> None:
    pool = c.FixedHBMSlotPool(c.SlotPoolGeometry(100, 2, 256))
    pointers = pool.captured_pointers
    table = pool.id_to_slot
    first = pool.update(0, {3: b"A", 9: b"B"})
    a, b = pool.lookup(3), pool.lookup(9)
    assert a != b and a % 256 == b % 256 == 0
    assert first["slow_epoch_upload_bytes"] == 2
    assert pool.lookup(99) is None
    for epoch in range(1, 20):
        pool.begin_graph()
        with pytest.raises(ValueError, match="fence"):
            pool.update(epoch, {3: b"A", 7: b"C"})
        assert pool.captured_pointers == pointers
        assert pool.lookup(9 if epoch == 1 else 7) == b
        pool.complete_graph()
        result = pool.update(epoch, {3: b"A", 7: b"C"})
        assert result["pointer_churn"] == result["decode_weight_pcie_bytes"] == 0
        assert result["slow_epoch_upload_bytes"] == (1 if epoch == 1 else 0)
        assert pool.lookup(3) == a and pool.lookup(7) == b and pool.lookup(9) is None
        assert pool.id_to_slot is table and pool.captured_pointers == pointers
    pool.update(20, {})
    assert all(pool.lookup(e) is None for e in range(100))
    assert pool.captured_pointers == pointers


@pytest.mark.parametrize("geometry", [c.SlotPoolGeometry(0, 0, 256), c.SlotPoolGeometry(2, 3, 256),
                                         c.SlotPoolGeometry(2, -1, 256), c.SlotPoolGeometry(2, 1, 17),
                                         c.SlotPoolGeometry(2, 1, 256, 1), c.SlotPoolGeometry(2, 1, 256, alignment=0)])
def test_bad_pool_geometry(geometry) -> None:
    with pytest.raises(ValueError):
        c.FixedHBMSlotPool(geometry)


def test_pool_updates_atomic_epoch_capacity_payload_and_fences() -> None:
    pool = c.FixedHBMSlotPool(c.SlotPoolGeometry(4, 1, 256))
    pool.update(0, {1: b"a"})
    before = pool.id_to_slot.copy()
    for epoch, experts in [(0, {}), (1, {0: b"a", 1: b"b"}), (1, {4: b"a"}),
                           (1, {2: b""}), (1, {2: bytes(257)})]:
        with pytest.raises(ValueError):
            pool.update(epoch, experts)
        np.testing.assert_array_equal(pool.id_to_slot, before)
        assert pool.epoch == 0
    with pytest.raises(ValueError):
        pool.lookup(-1)
    with pytest.raises(ValueError):
        pool.complete_graph()
    pool.begin_graph()
    with pytest.raises(ValueError):
        pool.begin_graph()
    pool.complete_graph()
    pool.update(1, {1: b"changed"})
    assert pool.lookup(1) is not None
    empty = c.FixedHBMSlotPool(c.SlotPoolGeometry(4, 0, 256))
    assert empty.update(0, {})["pointer_churn"] == 0
    with pytest.raises(ValueError):
        empty.update(1, {1: b"a"})


def _fixture() -> dict:
    return {
        "parity": {"route": ROUTE, "candidate_route": ROUTE, "weights": [1] * 6,
                   "reference": OUTPUTS, "cpu": OUTPUTS, "gpu": {}, "flags": FLAGS},
        "free_route": {"reference": [[0.25, 0.75]], "candidate": [[0.25, 0.75]], "threshold": 0},
        "mxfp4": {"source_hex": c.pack_mxfp4_block(127, [0] * 32).hex(),
                  "block_offset": 0, "scale": 127, "nibbles": [0] * 32},
        "pool": {"geometry": {"n_experts": 10, "n_slots": 1, "slot_bytes": 256},
                 "updates": [{"epoch": 0, "experts": {"1": "00"}},
                             {"epoch": 1, "experts": {"2": "11"}}]},
    }


def test_end_to_end_offline_contract_fixture_and_cli(tmp_path: Path, capsys) -> None:
    fixture = _fixture()
    result = c.verify_offline_fixture(fixture)
    assert result["passed"] and not result["spec"]["native_parity_verified"]
    assert result["spec"]["merge_order"] == list(range(6))
    path, out = tmp_path / "witness.json", tmp_path / "report.json"
    path.write_text(json.dumps(fixture))
    assert c.main(["--fixture", str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"]
    assert c.main([]) == 0
    assert json.loads(capsys.readouterr().out)["offline_only"]
    fixture["free_route"]["candidate"] = [[0.5, 0.5]]
    path.write_text(json.dumps(fixture))
    assert c.main(["--fixture", str(path), "--out", str(out)]) == 1
    fixture["pool"]["updates"].pop()
    with pytest.raises(ValueError):
        c.verify_offline_fixture(fixture)
