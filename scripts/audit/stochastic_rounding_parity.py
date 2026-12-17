#!/usr/bin/env python3
"""CPU-only BF16 update rounding experiment (finite float32 inputs)."""

import numpy as np


def _bounds(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("inputs must be finite")
    bits = x.view(np.uint32)
    low_bits = bits & np.uint32(0xffff0000)
    remainder = bits & np.uint32(0xffff)
    if np.any((low_bits & np.uint32(0x7fffffff)) == np.uint32(0x7f7f0000)):
        raise ValueError("inputs too close to BF16 overflow")
    return low_bits, remainder


def round_to_nearest_bf16(x):
    """Round to BF16, ties to even, returned as float32."""
    low, rem = _bounds(x)
    up = (rem > 0x8000) | ((rem == 0x8000) & ((low >> 16) & 1 != 0))
    return (low + up.astype(np.uint32) * np.uint32(0x10000)).view(np.float32)


def stochastic_round_bf16(x, rng):
    """Randomly choose adjacent BF16 values in proportion to distance."""
    low, rem = _bounds(x)
    up = rng.random(low.shape) < rem.astype(np.float64) / 65536.0
    return (low + up.astype(np.uint32) * np.uint32(0x10000)).view(np.float32)


def compare_update_parity(weights, update, steps, seed):
    """Simulate repeated rounded updates independently across array elements."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    rtn = round_to_nearest_bf16(weights)
    sr = rtn.copy()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        rtn = round_to_nearest_bf16(rtn + update)
        sr = stochastic_round_bf16(sr + update, rng)
    return rtn, sr


if __name__ == "__main__":
    weights = np.ones(100000, dtype=np.float32)
    delta = np.float32(1 / 1024)
    nearest, stochastic = compare_update_parity(weights, delta, 10, 4209)
    print(f"RTN mean: {nearest.mean():.6f}; SR mean: {stochastic.mean():.6f}; "
          f"unrounded target: {1 + 10 * delta:.6f}")
