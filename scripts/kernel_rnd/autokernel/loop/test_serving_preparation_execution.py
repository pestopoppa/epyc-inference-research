"""Real scheduler/child/IPC/Journal preparation; synthetic observation boundaries.

The existing mock resource provider grants no real hardware authority. The tiny
owned child is not a model, and unknown scientific witnesses stay unknown.
"""


from ..loop_test_support.serving_preparation_execution_fixtures import (
    exercise_public_child_collection,
    exercise_placement_retry,
)


def test_actual_public_v3_child_collection_settlement_and_numeric_pool(tmp_path, monkeypatch):
    exercise_public_child_collection(tmp_path, monkeypatch)


def test_actual_observed_placement_failure_uses_only_predeclared_pair_retry(tmp_path, monkeypatch):
    exercise_placement_retry(tmp_path, monkeypatch)
