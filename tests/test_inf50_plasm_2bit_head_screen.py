import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("screen", Path(__file__).parents[1] / "scripts/benchmark/inf50_plasm_2bit_head_screen.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def test_quantizer_zero_and_grid():
    w = np.zeros((2, 128), dtype=np.float32)
    w[1] = np.tile([-1.5, -0.5, 0.5, 1.5], 32)
    out = screen.quantize_groups(w)
    np.testing.assert_array_equal(out[0], 0)
    assert len(np.unique(out[1])) == 4
    np.testing.assert_allclose(out[1], w[1], atol=0.01)


def test_chunk_winners_and_recall():
    scores = np.zeros((1, 256), dtype=np.float32)
    scores[0, [3, 4, 130]] = [9, 8, 7]
    candidates = screen.chunk_candidates(scores)
    assert set(candidates[0]) == {3, 130}
    truth = np.array([[3, 4, 130] + list(range(10, 23))])
    r = screen.recall(truth, candidates)
    assert r["top1"] == 1 and r["top8"] == 0.25 and r["top16"] == 0.125
    assert set(screen.top_indices(scores, 2)[0]) == {3, 4}
