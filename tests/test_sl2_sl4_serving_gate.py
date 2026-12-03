import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/kernel_rnd"))

from autokernel.loop import serving  # noqa: E402


def test_exact_verifier_rate_and_missing_counter():
    slots = [serving._target_steps_slot({"predicted_n": 20, "predicted_ms": 100,
                                       "n_draft_verif_steps": n}) for n in (3, 5)]
    assert serving.verifier_steps_per_sec(slots, 2) == 4
    slots[0]["estimator"] = serving.TARGET_STEPS_ESTIMATOR_TARGET_STEPS
    assert serving.verifier_steps_per_sec(slots, 2) is None


def test_epoch_guard():
    serving.require_kernel_epoch("c7r", "c7r")
    for current, baseline in [("c7r", "fold1"), (None, "c7r"), ("c7r", None)]:
        with pytest.raises(serving.ServingFloorMismatch):
            serving.require_kernel_epoch(current, baseline)


def test_long_context_and_randomized_order():
    assert any(cell["ctx_tokens"] == 32768 and cell["prompt_tokens"] == 32768
               for cell in serving.serving_cell_manifest())
    schedules = [serving.randomize_arm_order(["A", "B"], seed) for seed in range(100)]
    assert schedules == [serving.randomize_arm_order(["A", "B"], seed)
                         for seed in range(100)]
    assert {tuple(order) for order in schedules} == {
        ("A", "B", "B", "A"), ("B", "A", "A", "B")}
    assert all(order.count("A") == order.count("B") == 2 for order in schedules)
