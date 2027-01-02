"""Host-only scalar OCTA checks for personal non-commercial Phase 0.

Physical rates from k0_octaquanta, IDs from octa_admission_ledger, S4_K
and per-buffer-type sign ownership from k2_octa_commits (intake-4883).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import struct


@dataclass(frozen=True)
class Layout:
    name: str
    bits_per_step: int
    weights_per_step: int
    type_size: int
    qk: int = 256

    @property
    def bpw(self):
        return 8 * self.type_size / self.qk


E8P12, QTIP_2_5, QTIP_3_0, S4_K = range(47, 51)
LAYOUTS = {
    E8P12: Layout("E8P12", 16, 8, 70),
    QTIP_2_5: Layout("QTIP-2.5", 5, 2, 86),
    QTIP_3_0: Layout("QTIP-3.0", 6, 2, 102),
    S4_K: Layout("S4_K", 4, 1, 134),
}
for layout in LAYOUTS.values():
    assert (
        layout.bits_per_step * (layout.qk // layout.weights_per_step) + 48 == 8 * layout.type_size
    )
assert [v.bpw for v in LAYOUTS.values()] == [2.1875, 2.6875, 3.1875, 4.1875]


def fwht(values):
    """Orthonormal power-of-two Walsh-Hadamard transform."""
    out = list(values)
    n = len(out)
    if not n or n & (n - 1):
        raise ValueError("FWHT requires power-of-two length")
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            for i in range(start, start + width):
                a, b = out[i], out[i + width]
                out[i], out[i + width] = a + b, a - b
        width *= 2
    return tuple(x / math.sqrt(n) for x in out)


def rht(values, signs, *, inverse=False):
    if len(signs) != len(values) or any(s not in (-1, 1) for s in signs):
        raise ValueError("invalid odce8.rht_signs.<dim>")
    if inverse:
        return tuple(v * s for v, s in zip(fwht(values), signs))
    return fwht(v * s for v, s in zip(values, signs))


BACKENDS = ("ROCm0", "ROCm1", "CPU")


@dataclass(frozen=True)
class SignBuffer:
    owner: str
    address: int
    signs: tuple[int, ...]


class RhtSignVectorRegistry:
    """Simulated addresses only. Capture preserves the original allocation identity."""

    def __init__(self):
        self.buffers = {}
        self.captured = {}

    def register(self, backend, address, signs, *, owner=None):
        data = tuple(s for s in signs)
        if not data or any(type(s) is not int or s not in (-1, 1) for s in data):
            raise ValueError("invalid signs")
        self.buffers[len(data), backend] = SignBuffer(owner or backend, address, data)

    def capture(self):
        if self.captured:
            raise ValueError("already captured")
        self.captured = self.buffers.copy()


def validate_rht_sign_ownership(registry, values, *, replay_outputs=None):
    """Compare local eager and captured reads, optionally checking recorded replay outputs."""
    n = len(values)
    spans = []
    reference = None
    outputs = {}
    for backend in BACKENDS:
        key = n, backend
        live = registry.buffers.get(key)
        frozen = registry.captured.get(key)
        if live is None or live.owner != backend:
            raise ValueError(f"missing or foreign sign buffer on {backend}")
        if live is not frozen:
            raise ValueError("stale capture or reallocated signs")
        p = live.address
        if type(p) is not int or p <= 0 or any(abs(p - q) < n for q in spans):
            raise ValueError("invalid or aliased sign address")
        spans.append(p)
        if reference is not None and reference != live.signs:
            raise ValueError("inconsistent sign copies")
        reference = live.signs
        eager = rht(values, live.signs)
        replay = (
            rht(values, frozen.signs) if replay_outputs is None else replay_outputs.get(backend)
        )
        if (
            replay is None
            or len(replay) != n
            or struct.pack(f"<{n}d", *replay) != struct.pack(f"<{n}d", *eager)
        ):
            raise ValueError("graph replay bit mismatch")
        outputs[backend] = eager
    return outputs


S4_STRUCT = struct.Struct("<e4B128s")
assert S4_STRUCT.size == 134


def pack_s4(d, sub, codes):
    if (
        len(sub) != 4
        or len(codes) != 256
        or not math.isfinite(d)
        or any(not 0 <= q < 16 for q in codes)
    ):
        raise ValueError("invalid S4_K fields")
    packed = bytes(a | b << 4 for a, b in zip(codes[::2], codes[1::2]))
    return S4_STRUCT.pack(d, *sub, packed)


def unpack_s4(block, *, swar=False):
    if len(block) != 134:
        raise ValueError("invalid S4_K block")
    d, *sub, payload = S4_STRUCT.unpack(block)
    if not math.isfinite(d):
        raise ValueError("nonfinite scale")
    if not swar:
        return d, sub, [q for byte in payload for q in (byte & 15, byte >> 4)]
    codes = []
    for (word,) in struct.iter_unpack("<I", payload):
        # Bias each byte by 16 to avoid cross-byte borrow during centering.
        lo = ((word & 0x0F0F0F0F) << 1) + 0x01010101
        hi = (((word >> 4) & 0x0F0F0F0F) << 1) + 0x01010101
        for shift in range(0, 32, 8):
            codes.extend(((lo >> shift & 255) - 16, (hi >> shift & 255) - 16))
    return d, sub, codes


def decode_s4(block):
    d, sub, codes = unpack_s4(block)
    scales = [d * (s / 255) for s in sub]
    scalar = tuple(scales[i // 64] * (q - 7.5) for i, q in enumerate(codes))
    _, _, lanes = unpack_s4(block, swar=True)
    swar = tuple((scales[i // 64] * 0.5) * q for i, q in enumerate(lanes))
    if struct.pack("<256d", *scalar) != struct.pack("<256d", *swar):
        raise ArithmeticError("S4_K SWAR mismatch")
    return scalar


@dataclass(frozen=True)
class CodecFixture:
    """Explicit test contract, never inferred from a GGML ID.

    split(raw) supplies six metadata bytes and a logical low-bit-first
    payload. scales(metadata) returns 256 multipliers including normalization.
    e8_point maps a full 16-bit index (including sign/parity) to eight lanes.
    trellis(metadata, stream) returns initial state and 128 ordered symbols
    after tail handling. hash_pair maps (state, symbol) to two Gaussian indices.
    """

    split: Callable[[bytes], tuple[bytes, bytes]]
    join: Callable[[bytes, bytes], bytes]
    scales: Callable[[bytes], Sequence[float]]
    e8_point: Callable[[int], Sequence[float]] | None = None
    trellis: Callable[[bytes, tuple[int, ...]], tuple[int, Sequence[int]]] | None = None
    hash_pair: Callable[[int, int], tuple[int, int]] | None = None
    gaussian: bytes = b""


def pack_fields(kind, metadata, fields, fixture):
    layout = LAYOUTS[kind]
    width = layout.bits_per_step
    if (
        len(metadata) != 6
        or len(fields) != 256 // layout.weights_per_step
        or any(type(q) is not int or not 0 <= q < 1 << width for q in fields)
    ):
        raise ValueError("invalid fields")
    stream = sum(q << (i * width) for i, q in enumerate(fields))
    raw = fixture.join(metadata, stream.to_bytes(layout.type_size - 6, "little"))
    if len(raw) != layout.type_size:
        raise ValueError("invalid packed size")
    return raw


def unpack_fields(kind, raw, fixture):
    layout = LAYOUTS[kind]
    if len(raw) != layout.type_size:
        raise ValueError("invalid block length")
    metadata, payload = fixture.split(raw)
    if len(metadata) != 6 or len(payload) != layout.type_size - 6:
        raise ValueError("invalid field split")
    width = layout.bits_per_step
    stream = int.from_bytes(payload, "little")
    fields = tuple(
        (stream >> (i * width)) & ((1 << width) - 1) for i in range(256 // layout.weights_per_step)
    )
    if pack_fields(kind, metadata, fields, fixture) != raw:
        raise ValueError("non-reversible layout")
    return metadata, fields


def _pair(fixture, state, symbol):
    if fixture.hash_pair is None:
        raise ValueError("missing QTIP hash")
    i, j = fixture.hash_pair(state, symbol)
    if not (0 <= i < 256 and 0 <= j < 256):
        raise ValueError("invalid Gaussian indices")
    return bytes((fixture.gaussian[i], fixture.gaussian[j]))


def pair_lut(kind, fixture):
    """8192 pairs for 2.5. A full 3.0 test expansion requires twice that space."""
    if kind not in (48, 49) or len(fixture.gaussian) != 256:
        raise ValueError("expected QTIP and 256-byte Gaussian table")
    table = b"".join(
        _pair(fixture, state, symbol)
        for state in range(256)
        for symbol in range(1 << LAYOUTS[kind].bits_per_step)
    )
    assert len(table) == (16384 if kind == 48 else 32768)
    return table


def dequantize(kind, raw, *, fixture=None, lut=None):
    if kind == S4_K:
        return decode_s4(raw)
    if fixture is None:
        raise ValueError("missing external codec specification")
    metadata, fields = unpack_fields(kind, raw, fixture)
    scales = fixture.scales(metadata)
    if len(scales) != 256 or not all(map(math.isfinite, scales)):
        raise ValueError("invalid scales")
    lanes = []
    if kind == E8P12:
        if fixture.e8_point is None:
            raise ValueError("missing E8P12 mapping")
        for index in fields:
            point = fixture.e8_point(index)
            if len(point) != 8:
                raise ValueError("invalid lattice point")
            lanes.extend(point)
    else:
        width = LAYOUTS[kind].bits_per_step
        if lut is None:
            lut = pair_lut(kind, fixture)
        if len(lut) != 2 * (256 << width) or len(fixture.gaussian) != 256:
            raise ValueError("invalid lookup size")
        if fixture.trellis is None:
            raise ValueError("missing tail rule")
        state, symbols = fixture.trellis(metadata, fields)
        if len(symbols) != 128 or not 0 <= state < 256:
            raise ValueError("invalid trellis")
        for symbol in symbols:
            if not 0 <= symbol < 1 << width:
                raise ValueError("invalid symbol")
            register = state << width | symbol
            pair = _pair(fixture, state, symbol)
            if lut[2 * register : 2 * register + 2] != pair:
                raise ArithmeticError("Gaussian and pair-LUT disagree")
            lanes.extend(struct.unpack("bb", pair))
            state = register & 255
    return tuple(s * q for s, q in zip(scales, lanes, strict=True))


def dot(kind, raw, values, *, signs=None, **kwargs):
    x = values if signs is None else rht(values, signs)
    return math.fsum(a * b for a, b in zip(dequantize(kind, raw, **kwargs), x, strict=True))


def check_oracle(actual, expected, tol=0.0):
    """Return max error up to and including the first failing lane."""
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid tolerance")
    peak = None
    for a, b in zip(actual, expected, strict=True):
        err = abs(a - b)
        if not math.isfinite(err):
            return math.inf
        if err > tol:
            return err
        peak = err if peak is None else max(peak, err)
    if peak is None:
        raise ValueError("empty oracle comparison")
    return peak
