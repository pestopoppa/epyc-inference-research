"""Validate the Qwen4 CPU graph capture and pack it for CoPrune replay."""

import argparse
from pathlib import Path

import numpy as np

from luckyspec_coprune_replay import QWEN_EXPERTS, QWEN_LAYERS, QWEN_TOP_K


def pack(prefix: Path, output: Path):
    tokens = np.fromfile(f"{prefix}.tokens.i32", dtype="<i4")

    def read_layers(suffix, dtype, width):
        return np.stack([
            np.fromfile(f"{prefix}.{layer}.{suffix}", dtype=dtype).reshape(len(tokens), width)
            for layer in range(QWEN_LAYERS)
        ], axis=1)

    logits = read_layers("logits.f32", "<f4", QWEN_EXPERTS)
    ids = read_layers("ids.i32", "<i4", QWEN_TOP_K)
    weights = read_layers("weights.f32", "<f4", QWEN_TOP_K)
    if not tokens.size or not np.isfinite(logits).all() or not np.isfinite(weights).all():
        raise ValueError(f"{prefix}: empty or nonfinite capture")
    if np.any((ids < 0) | (ids >= QWEN_EXPERTS)) or np.any(np.diff(np.sort(ids), axis=-1) == 0):
        raise ValueError(f"{prefix}: invalid or repeated expert IDs")
    selected = np.take_along_axis(logits, ids, axis=-1)
    ranked = np.sort(logits, axis=-1)[..., -QWEN_TOP_K:][..., ::-1]
    if not np.array_equal(selected, ranked):
        raise ValueError(f"{prefix}: captured IDs do not match rank-ordered logits")
    selected = selected.astype(np.float64)
    expected = np.exp(selected - selected[..., :1])
    expected /= expected.sum(axis=-1, keepdims=True)
    if not np.allclose(weights, expected, atol=1e-7, rtol=1e-6):
        raise ValueError(f"{prefix}: captured weights do not match normalized top-k softmax")
    np.savez_compressed(output, tokens=tokens, logits=logits, ids=ids.astype(np.int16), weights=weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.prefix, args.output)
