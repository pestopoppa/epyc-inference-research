import json
from pathlib import Path

import numpy as np
import pytest

from scripts.eval import kvc_hapc_hla_window_replay as replay


def test_rank_normalization_ties_and_exact_half_blend():
    baseline = [[4, 4, 9], [9, 4, 4]]
    probe = [[0, 0, 7], [8, 0, 0]]
    scores, attention = replay.hapc_scores(baseline, [probe] * 5)
    np.testing.assert_allclose(attention, [[0, 0, 1], [1, 0, 0]])
    np.testing.assert_allclose(scores, [[0.125, 0.125, 0.75], [0.75, 0.125, 0.125]])
    np.testing.assert_allclose(scores.sum(axis=-1), 1)
    transformed = [[-3, -3, 5], [100, 10, 10]]
    new_scores, _ = replay.hapc_scores(transformed, [np.asarray(probe) * 11] * 5)
    np.testing.assert_allclose(new_scores, scores)


def test_probe_order_and_layer_head_shape():
    common = np.broadcast_to([1, 0], (2, 3, 2))
    latest = np.broadcast_to([0, 10], common.shape)
    scores, attention = replay.hapc_scores(common, [common] * 4 + [latest])
    expected_latest = 1 / sum(0.95 ** i for i in range(5))
    assert attention[0, 0, 1] == pytest.approx(expected_latest)
    assert scores.shape == common.shape


@pytest.mark.parametrize("probes", [
    [[[1, 2]]] * 4,
    [[[0, 0]]] * 5,
    [[[1, -2]]] * 5,
    [[[1, float("nan")]]] * 5,
    [[[1, 2, 3]]] * 5,
])
def test_bad_probes(probes):
    with pytest.raises(ValueError):
        replay.hapc_scores([[1, 2]], probes)


def test_head_allocation_weight_and_total():
    attention = np.stack((np.zeros(256), np.ones(256)))
    # Probe-only split is (0, 128); interpolation shifts eight slots.
    np.testing.assert_array_equal(replay.allocate_heads(attention, [64, 64]), [56, 72])
    np.testing.assert_array_equal(
        replay.allocate_heads(attention, [64, 64], minimum=[100, 4]), [100, 28]
    )


def test_head_budget_boundaries():
    scores = np.ones((2, 3, 10))
    for value in (0, 1, 9, 10):
        budgets = np.full((2, 3), value)
        result = replay.allocate_heads(scores, budgets, minimum=0)
        assert result.sum() == budgets.sum()
        assert np.all((result >= 0) & (result <= 10))
    with pytest.raises(ValueError, match="minimums"):
        replay.allocate_heads(scores, np.ones((2, 3), dtype=int))


def test_rare_floor_counts_tail_and_sinks_without_expanding_budget():
    scores = np.broadcast_to(np.arange(20), (2, 20))
    mask = replay.select_entries(
        scores, [6, 8], rare_spans=[(0, 3), (4, 8), (17, 20)], rare_floor=2,
        sinks=2, window=2,
    )
    np.testing.assert_array_equal(mask.sum(axis=-1), [6, 8])
    assert mask[:, [0, 1, 6, 7, 18, 19]].all()
    # Stable ties preserve prefix order within each section.
    tied = replay.select_entries(np.zeros((1, 10)), [2], rare_spans=[(3, 6)], sinks=0)
    np.testing.assert_array_equal(np.flatnonzero(tied), [0, 3])


@pytest.mark.parametrize("spans,budget", [
    ([(2, 5), (4, 8)], 6),
    ([(2, 5)], 1),
    ([(2, 25)], 6),
])
def test_invalid_or_infeasible_rare_span(spans, budget):
    with pytest.raises(ValueError):
        replay.select_entries([[0] * 20], [budget], rare_spans=spans, sinks=1)


def test_hapc_plan_reserves_rare_floor_across_both_windows():
    base = np.ones((2, 200))
    scores, budgets = replay.hapc_plan(
        base, [base] * 5, [20, 200], sinks=0, rare_spans=[(40, 45)], windows=(4, 100),
    )
    assert budgets.sum() == 220
    for window in (4, 100):
        mask = replay.select_entries(scores, budgets, sinks=0, window=window, rare_spans=[(40, 45)])
        assert np.all(mask[:, 40:45].sum(axis=-1) >= 1)
        assert mask[:, -window:].all()


def test_matched_windows_and_lag_boundaries():
    tokens = 1300
    # Prefer the oldest keys, so a larger exact tail displaces history.
    scores = -np.arange(tokens)[None, :]
    lags = [1, 31, 32, 33, 127, 128, 129, 1023, 1024]
    key_positions = tokens - np.asarray(lags)
    seen = []

    def evaluate(mask):
        seen.append(mask.copy())
        missing = (~mask[:, 0, key_positions]).sum(axis=1)
        return np.column_stack((missing, np.zeros(len(missing))))

    result = replay.replay_windows(scores, [160], [tokens], evaluate)
    assert len(seen) == 11
    for index, window in enumerate((32, 128)):
        joint = seen[1 + 5 * index]
        assert joint.sum() == result[str(window)]["retained_entries"] == 160
        assert joint[..., -window:].all()
        for bucket_index, (_, lo, hi) in enumerate(replay.BUCKETS):
            intervened = seen[2 + 5 * index + bucket_index]
            prefix_lag = tokens - np.arange(tokens)
            in_bucket = (prefix_lag >= lo) & (True if hi is None else prefix_lag < hi)
            np.testing.assert_array_equal(~intervened, ~joint & in_bucket)

    small, large = (result[str(w)]["lag_buckets"] for w in (32, 128))
    assert small["1-31"]["mean_kl_nats"] == 0
    assert large["32-127"]["mean_kl_nats"] == 0
    # Lag 33 and 127 are both evicted in the small window.
    assert small["32-127"]["mean_kl_nats"] == pytest.approx(np.log(np.cosh(1)))
    # Lag 128 belongs to the third bucket and is exact in the larger window.
    assert small["128-1023"]["mean_kl_nats"] > large["128-1023"]["mean_kl_nats"]


def test_empty_buckets_and_multiple_teacher_forced_steps():
    scores = np.ones((2, 130))

    def evaluate(mask):
        return np.zeros((mask.shape[0], 2))

    windows = replay.replay_windows(scores, [128, 128], [130, 131], evaluate, sinks=0)
    assert windows["128"]["joint_mean_kl_nats"] == 0
    assert windows["32"]["lag_buckets"][">=1024"]["mean_kl_nats"] is None
    assert windows["32"]["lag_buckets"]["1-31"]["steps"] == 2


def test_infeasible_window_fails_before_evaluation():
    def evaluate(mask):
        pytest.fail("infeasible arm must not run")

    with pytest.raises(ValueError, match="protected"):
        replay.replay_windows([[0] * 200], [120], [200], evaluate)


@pytest.mark.parametrize("times,baseline", [
    ([0] * 4, 1), ([0] * 5, 0), ([-1] * 5, 1), ([float("inf")] * 5, 1),
    ([1] * 5, float("nan")),
])
def test_invalid_probe_timing(times, baseline):
    with pytest.raises(ValueError):
        replay.probe_wall_time_ratio(times, baseline)


def test_probe_timing_ratio():
    assert replay.probe_wall_time_ratio([1, 2, 3, 4, 5], 60) == pytest.approx(0.25)
    assert replay.probe_wall_time_ratio([0] * 5, 2) == 0


def test_receipt_reproducible_from_archive():
    data = Path(__file__).resolve().parents[1] / "data"
    path = data / "c26-campaign-20261130" / f"{replay.EXPERIMENT}-OFFLINE.json"
    assert path.stat().st_size < 200_000
    receipt = json.loads(path.read_text())
    assert receipt == replay.build_receipt(data)
    assert receipt["replayable_model_traces"] == 0
    assert receipt["frontiers"]["Qwen3.8-27B"]["archived_target_rows"] == 0
    max_arm = receipt["frontiers"]["Qwen4-35B-A3B"]["archived_outcome_rescore"]["gatesight_max@0.5"]
    assert (max_arm["strict_correct"], max_arm["items"]) == (44, 60)
