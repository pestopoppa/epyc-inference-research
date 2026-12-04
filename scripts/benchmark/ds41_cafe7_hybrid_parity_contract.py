#!/usr/bin/env python3
"""CAFE-7 offline contract: exact CPU cold + direct-MXFP4 resident MI210 MoE.

This executable specification does not launch HIP or establish device parity.
Native acceptance requires captured CPU/MI210 witnesses under the same compiler,
route, scale/packing and reduction contract. Graph addresses below are symbolic.
No on-demand expert-weight PCIe transfer is permitted during decode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

TOP_K = 6
MXFP4_BLOCK_BYTES = 17
MXFP4_BLOCK_WEIGHTS = 32
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def contract_spec() -> dict:
    return {
        "task_id": "DS41-VERIFY-3-HYBRID-STATIC-PARITY-1", "contract": "CAFE-7",
        "offline_only": True, "native_parity_verified": False,
        "compile_flags": ["-ffp-contract=off", "-fno-fast-math"],
        "merge_order": list(range(TOP_K)), "reduction": "FP32 separate multiply/add in route-slot order",
        "route_pinned_gate": "bitwise equal expert outputs and merged outputs",
        "free_route_gate": "max token KL(reference || candidate) <= configured threshold",
        "mxfp4": {"block_weights": 32, "block_bytes": 17, "scale": "E8M0 exponent bias 127",
                  "payload": "16 bytes: low nibble weights 0..15, high nibble weights 16..31",
                  "read": "direct packed source; no dequantized/repacked weight staging"},
        "slot_pool": {"fixed_addresses": True, "lookup": "dense ID-to-slot array, O(1)",
                      "update": "slow epoch at graph completion fence; in-place table update",
                      "decode_weight_pcie_bytes": 0, "pointer_churn": 0},
    }


def validate_compile_flags(flags: Sequence[str]) -> None:
    if "-ffp-contract=off" not in flags:
        raise ValueError("requires -ffp-contract=off")
    if any((f.startswith("-ffp-contract=") and f != "-ffp-contract=off") or
           f in {"-ffast-math", "-Ofast", "-fassociative-math", "-funsafe-math-optimizations"}
           for f in flags):
        raise ValueError("unsafe floating point flags")


def _route(route: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(route)
    if len(ids) != TOP_K or len(set(ids)) != TOP_K or any(
        not isinstance(e, (int, np.integer)) or e < 0 for e in ids
    ):
        raise ValueError("requires six distinct nonnegative expert IDs in pinned order")
    return ids


def _finite_f32(values: object) -> np.ndarray:
    a = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("finite FP32 witnesses required")
    return a


def deterministic_split_reduce(
    route: Sequence[int], weights: Sequence[float], cpu: dict[int, Sequence[float]],
    gpu: dict[int, Sequence[float]],
) -> np.ndarray:
    """Gather expert outputs by route slot; never sum CPU/GPU partial sums.

    NumPy multiply and add are separate FP32 operations (no fused contraction).
    Identical math/quantization must also be witnessed in each native expert.
    """
    ids = _route(route)
    if set(cpu) & set(gpu) or set(cpu) | set(gpu) != set(ids):
        raise ValueError("each pinned expert must execute exactly once")
    w = _finite_f32(weights)
    if w.shape != (TOP_K,):
        raise ValueError("six route weights required")
    outputs = [_finite_f32((cpu if e in cpu else gpu)[e]) for e in ids]
    if outputs[0].ndim != 1 or not outputs[0].size or any(a.shape != outputs[0].shape for a in outputs):
        raise ValueError("expert output shapes differ or are empty")
    total = np.zeros_like(outputs[0])
    for i, out in enumerate(outputs):
        product = np.multiply(w[i], out, dtype=np.float32)
        total = np.add(total, product, dtype=np.float32)
    if not np.all(np.isfinite(total)):
        raise ValueError("nonfinite reduction")
    return total


def verify_route_pinned(
    route: Sequence[int], candidate_route: Sequence[int], weights: Sequence[float],
    reference: dict[int, Sequence[float]], cpu: dict[int, Sequence[float]],
    gpu: dict[int, Sequence[float]], flags: Sequence[str],
) -> dict:
    validate_compile_flags(flags)
    if _route(route) != _route(candidate_route):
        raise ValueError("pinned route/order mismatch")
    expected = deterministic_split_reduce(route, weights, reference, {})
    actual = deterministic_split_reduce(candidate_route, weights, cpu, gpu)
    contributions_equal = all(
        _finite_f32(reference[e]).tobytes() == _finite_f32((cpu if e in cpu else gpu)[e]).tobytes()
        for e in route
    )
    passed = contributions_equal and expected.tobytes() == actual.tobytes()
    return {"passed": passed, "expert_bitwise_equal": contributions_equal,
            "merged_bitwise_equal": expected.tobytes() == actual.tobytes()}


def free_route_kld_gate(reference: object, candidate: object, threshold: float) -> dict:
    """No epsilon smoothing: missing candidate support yields infinite KLD."""
    p, q = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("finite nonnegative KLD threshold required")
    if p.ndim != 2 or not p.size or p.shape != q.shape or any(
        not np.all(np.isfinite(a)) or np.any(a < 0) or not np.allclose(a.sum(axis=1), 1, atol=1e-8, rtol=0)
        for a in (p, q)
    ):
        raise ValueError("matching normalized token distributions required")
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    maximum = max(0.0, float(np.max(terms.sum(axis=1))))
    # JSON-safe failure witness (infinity is not valid JSON).
    return {"passed": maximum <= threshold, "max_token_kld": maximum if math.isfinite(maximum) else None,
            "support_mismatch": not math.isfinite(maximum), "threshold": threshold}


def pack_mxfp4_block(scale: int, nibbles: Sequence[int]) -> bytes:
    if not isinstance(scale, int) or not 0 <= scale < 255:
        raise ValueError("finite E8M0 scale byte required (255 is NaN)")
    if len(nibbles) != 32 or any(not isinstance(n, (int, np.integer)) or not 0 <= n < 16 for n in nibbles):
        raise ValueError("32 four-bit codes required")
    return bytes([scale] + [int(nibbles[i]) | (int(nibbles[i + 16]) << 4) for i in range(16)])


def unpack_mxfp4_block(block: bytes) -> tuple[int, tuple[int, ...]]:
    if len(block) != MXFP4_BLOCK_BYTES or block[0] == 255:
        raise ValueError("requires one finite 17-byte MXFP4 block")
    return block[0], tuple([b & 15 for b in block[1:]] + [b >> 4 for b in block[1:]])


def direct_mxfp4_read_witness(
    source: bytes, block_offset: int, expected_scale: int, expected_nibbles: Sequence[int],
    tensor_address: int = 0x100000, tensor_alignment: int = 256,
) -> dict:
    """Validate GGML block-relative alignment, source bytes and exact round trip.

    A 17-byte block need not have an individually 256-byte-aligned address;
    tensor base alignment and block-relative alignment are separate constraints.
    """
    if tensor_alignment <= 0 or tensor_address < 0 or tensor_address % tensor_alignment:
        raise ValueError("misaligned tensor base")
    if block_offset < 0 or block_offset % MXFP4_BLOCK_BYTES or block_offset + 17 > len(source):
        raise ValueError("unaligned or truncated block")
    expected = pack_mxfp4_block(expected_scale, expected_nibbles)
    block = bytes(memoryview(source)[block_offset:block_offset + 17])
    scale, codes = unpack_mxfp4_block(block)
    if block != expected or pack_mxfp4_block(scale, codes) != block:
        raise ValueError("direct-packed witness mismatch")
    values = [math.ldexp((-1.0 if n & 8 else 1.0) * E2M1[n & 7], scale - 127) for n in codes]
    return {"passed": True, "block_offset": block_offset, "scale_e8m0": scale,
            "payload_hex": block[1:].hex(), "packed_sha256": hashlib.sha256(block).hexdigest(),
            "decoded_values": values, "direct_packed": True}


@dataclass(frozen=True)
class SlotPoolGeometry:
    n_experts: int
    n_slots: int
    slot_bytes: int
    base_address: int = 0x100000
    alignment: int = 256


class FixedHBMSlotPool:
    """SeqMoE symbolic device addresses with dense, stable ID-to-slot storage.

    Native implementation must preallocate the pool and table on device, capture
    their pointers once, and copy new contents at a completed-graph fence. This
    offline model verifies that schedule; it does not allocate HIP memory.
    """

    def __init__(self, geometry: SlotPoolGeometry) -> None:
        g = geometry
        if (g.n_experts <= 0 or not 0 <= g.n_slots <= g.n_experts or g.slot_bytes <= 0 or
                g.alignment <= 0 or g.base_address < 0 or g.base_address % g.alignment or
                g.slot_bytes % g.alignment):
            raise ValueError("invalid aligned slot pool geometry")
        self.geometry = g
        self._pointers = tuple(g.base_address + i * g.slot_bytes for i in range(g.n_slots))
        self.id_to_slot = np.full(g.n_experts, -1, dtype=np.int32)
        self._payloads: list[bytes | None] = [None] * g.n_slots
        self.epoch = -1
        self.in_flight = False

    @property
    def captured_pointers(self) -> tuple[int, ...]:
        return self._pointers + (int(self.id_to_slot.ctypes.data),)

    def lookup(self, expert_id: int) -> int | None:
        if not 0 <= expert_id < self.geometry.n_experts:
            raise ValueError("expert ID out of range")
        slot = int(self.id_to_slot[expert_id])
        return None if slot < 0 else self._pointers[slot]

    def begin_graph(self) -> None:
        if self.in_flight:
            raise ValueError("graph already running")
        self.in_flight = True

    def complete_graph(self) -> None:
        if not self.in_flight:
            raise ValueError("no graph in flight")
        self.in_flight = False

    def update(self, epoch: int, experts: dict[int, bytes]) -> dict:
        g = self.geometry
        if self.in_flight or epoch <= self.epoch:
            raise ValueError("residency updates require a completion fence and increasing epoch")
        if len(experts) > g.n_slots or any(
            not isinstance(e, int) or not 0 <= e < g.n_experts or not isinstance(data, bytes)
            or not data or len(data) > g.slot_bytes for e, data in experts.items()
        ):
            raise ValueError("invalid expert payload or slot pool overflow")
        before = self.captured_pointers
        table = self.id_to_slot.copy()
        for e in range(g.n_experts):
            if e not in experts:
                table[e] = -1
        occupied = {int(s) for s in table if s >= 0}
        free = iter(s for s in range(g.n_slots) if s not in occupied)
        payloads: list[bytes | None] = [None] * g.n_slots
        uploaded = 0
        for e, data in sorted(experts.items()):
            if table[e] < 0:
                table[e] = next(free)
            slot = int(table[e])
            if self.id_to_slot[e] != slot or self._payloads[slot] != data:
                uploaded += len(data)
            payloads[slot] = data
        # All validation/planning precedes mutation; preserve the table allocation.
        self.id_to_slot[:] = table
        self._payloads[:] = payloads
        self.epoch = epoch
        return {"epoch": epoch, "slow_epoch_upload_bytes": uploaded,
                "pointer_churn": int(before != self.captured_pointers), "decode_weight_pcie_bytes": 0}


def verify_offline_fixture(fixture: dict) -> dict:
    """Verify captured/synthetic JSON witnesses against every CAFE-7 gate."""
    p = fixture["parity"]
    maps = [{int(e): v for e, v in p[name].items()} for name in ("reference", "cpu", "gpu")]
    parity = verify_route_pinned(p["route"], p["candidate_route"], p["weights"], *maps, p["flags"])
    k = fixture["free_route"]
    kld = free_route_kld_gate(k["reference"], k["candidate"], k["threshold"])
    m = fixture["mxfp4"]
    packed = direct_mxfp4_read_witness(bytes.fromhex(m["source_hex"]), m["block_offset"],
                                      m["scale"], m["nibbles"])
    pool = FixedHBMSlotPool(SlotPoolGeometry(**fixture["pool"]["geometry"]))
    initial_pointers = pool.captured_pointers
    epochs = []
    for update in fixture["pool"]["updates"]:
        epochs.append(pool.update(update["epoch"], {int(e): bytes.fromhex(v) for e, v in update["experts"].items()}))
        pool.begin_graph()
        pool.complete_graph()
    if len(epochs) < 2:
        raise ValueError("at least two slow epochs required to witness stable pointers")
    passed = parity["passed"] and kld["passed"] and initial_pointers == pool.captured_pointers
    return {"spec": contract_spec(), "passed": passed, "parity": parity, "free_route": kld,
            "mxfp4": packed, "pool_epochs": epochs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="JSON parity/packing/pool witness")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = verify_offline_fixture(json.loads(args.fixture.read_text())) if args.fixture else contract_spec()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
