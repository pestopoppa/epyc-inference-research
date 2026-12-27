"""Finite Tract-style reference maps. First mode varies fastest, offsets in elements."""

import os
import shutil
from dataclasses import dataclass
from math import prod
from pathlib import Path


def leaves(tree):
    if isinstance(tree, tuple) and tree:
        for child in tree:
            yield from leaves(child)
    elif type(tree) is int:
        yield tree
    else:
        raise ValueError("expected integer or nonempty tuple")


def profile(tree):
    return tuple(map(profile, tree)) if isinstance(tree, tuple) else None


def digits(shape, coord):
    if type(coord) is int:
        for extent in leaves(shape):
            coord, digit = divmod(coord, extent)
            yield digit
        if coord:
            raise IndexError("coordinate outside layout")
    elif isinstance(coord, tuple) and isinstance(shape, tuple):
        for sub, value in zip(shape, coord, strict=True):
            yield from digits(sub, value)
    else:
        raise ValueError("coordinate profile mismatch")


@dataclass(frozen=True)
class Layout:
    shape: int | tuple
    stride: int | tuple

    def __post_init__(self):
        if (
            profile(self.shape) != profile(self.stride)
            or min(leaves(self.shape)) < 1
            or min(leaves(self.stride)) < 0
        ):
            raise ValueError("expected matching positive shape and nonnegative stride")

    @property
    def size(self):
        return prod(leaves(self.shape))

    @property
    def cosize(self):
        return self(self.size - 1) + 1

    def __call__(self, coord):
        return sum(
            i * s
            for i, s in zip(digits(self.shape, coord), leaves(self.stride), strict=True)
        )

    def modes(self):
        return zip(leaves(self.shape), leaves(self.stride), strict=True)


def from_modes(modes):
    if not modes:
        return Layout(1, 0)
    if len(modes) == 1:
        return Layout(*modes[0])
    return Layout(*zip(*modes))


def coalesce(layout):
    modes = []
    for n, s in layout.modes():
        if n == 1:
            continue
        if modes and modes[-1][0] * modes[-1][1] == s:
            count, step = modes.pop()
            modes.append((count * n, step))
        else:
            modes.append((n, s))
    return from_modes(modes)


@dataclass(frozen=True)
class Composition:
    """Lazy finite map, since carries across modes need not be affine."""

    outer: "Layout | Composition"
    inner: "Layout | Composition"

    @property
    def shape(self):
        return self.inner.shape

    @property
    def size(self):
        return self.inner.size

    @property
    def cosize(self):
        return 1 + max(map(self, range(self.size)))

    def __call__(self, coord):
        return self.outer(self.inner(coord))


def compose(a, b):
    if b.cosize > a.size:
        raise ValueError("inner image exceeds outer domain")
    return Composition(a, b)


def complement(layout, bound=None):
    """Fill mixed-radix gaps. Explicit bounds must admit an exact tiling."""
    modes = []
    span = 1
    for n, s in sorted(layout.modes(), key=lambda mode: mode[1]):
        if n == 1:
            continue
        if not s or s % span:
            raise ValueError("overlapping or indivisible modes")
        if s > span:
            modes.append((s // span, span))
        span = n * s
    if bound is not None:
        if type(bound) is not int or bound < span or bound % span:
            raise ValueError("bound does not tile")
        if bound > span:
            modes.append((bound // span, span))
    return from_modes(modes)


def lds_byte_offset(row, word):
    """32 rows of 32 dwords, each holding two FP16/BF16 elements."""
    if not (0 <= row < 32 and 0 <= word < 32):
        raise IndexError("outside LDS tile")
    return 4 * (32 * row + (word ^ row))


def verify_swizzle(address=lds_byte_offset):
    """Check scalar dword row and column accesses per 32-lane half-wave."""
    tile = [[address(r, c) for c in range(32)] for r in range(32)]
    return {x for row in tile for x in row} == set(range(0, 4096, 4)) and all(
        len({x // 4 % 32 for x in group}) == 32 for group in [*tile, *zip(*tile)]
    )


MFMA = {
    f"v_mfma_f32_{d}x{d}x{k}{suffix}": (d, k)
    for d, k in ((16, 16), (32, 8))
    for suffix in ("f16", "bf16_1k")
}


def fragment_layout(op, operand="C"):
    """(lane, slot) -> row-major tile offset, default MFMA modifiers.

    A[M,K] and B[K,N] slot = 2*VGPR + half. C[M,N] slot = FP32
    accumulator index. Each group of four accumulators spans four rows.
    """
    if op not in MFMA:
        raise ValueError("unsupported gfx90a atom")
    d, k = MFMA[op]
    lanes = (d, 64 // d)
    if operand == "A":
        return Layout((lanes, 4), ((k, 4), 1))
    if operand == "B":
        return Layout((lanes, 4), ((1, 4 * d), d))
    if operand == "C":
        return Layout((lanes, (4, d * d // 256)), ((1, 4 * d), (d, 256)))
    raise ValueError("expected A, B or C")


def probe_host_toolchain():
    """Report CLI prerequisites by file presence only, never load or run them."""
    root = Path(os.getenv("ROCM_PATH") or os.getenv("ROCM_HOME") or "/opt/rocm")
    llvm = root / "llvm" / "bin"
    search = os.pathsep.join([str(root / "bin"), str(llvm), os.environ.get("PATH", "")])
    header = root / "include/rocblas/rocblas.h"
    libs = (
        p
        for folder in ("lib", "lib64")
        for p in sorted((root / folder).glob("librocblas.so*"))
    )
    paths = {tool: shutil.which(tool, path=search) for tool in ("fly-opt", "mlir-opt")}
    paths.update(
        rocm_llvm=shutil.which("clang", path=str(llvm)),
        rocblas_header=str(header) if header.is_file() else None,
        rocblas_library=next((str(p) for p in libs if p.is_file()), None),
    )
    missing = [key for key, path in paths.items() if not path]
    status = "present_unverified"
    if missing:
        status = (
            "compiler_gap"
            if set(missing) & {"fly-opt", "mlir-opt", "rocm_llvm"}
            else "rocblas_gap"
        )
    return {
        "paths": paths,
        "missing": missing,
        "classification": status,
        "lowering": "convert-gpu-to-rocdl{chipset=gfx90a}",
    }
