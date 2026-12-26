from decimal import Decimal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.autokernel.agentv_forum_lineage import (
    GpuCreditLedger,
    RunScopedForum,
    VerificationStarvationError,
    compute_lineage_rewards,
)


def test_forum_jsonl_round_trip_and_deterministic_replay_ids(tmp_path):
    path = tmp_path / "forum.jsonl"
    forum = RunScopedForum(path, "campaign-a", "commit-a")
    same_run = RunScopedForum(path, "campaign-a", "commit-a")
    assert forum.replay_id("tile-64") == same_run.replay_id("tile-64")
    assert forum.replay_id("tile-64") != forum.replay_id("tile-32")

    first = forum.post(
        worker_id="worker-a",
        hypothesis_key="tile-64",
        status="failed",
        speedup_ratio=0.9,
        parent_sha="base",
        notes="register pressure",
    )
    forum.post(
        worker_id="worker-b",
        hypothesis_key="tile-32",
        status="passed",
        speedup_ratio=1.2,
        parent_sha="base",
        notes="verified",
    )

    all_posts = forum.list_posts()
    assert len(all_posts) == 2
    assert all_posts[0] == first
    assert forum.list_posts(hypothesis_key="tile-64") == [first]
    assert forum.failed_hypotheses() == [first]
    assert forum.best_verified_post()["hypothesis_key"] == "tile-32"
    assert path.read_text(encoding="utf-8").count("\n") == 2


def test_credit_conservation_and_both_run_types_are_debited():
    ledger = GpuCreditLedger("20", "6")
    assert ledger.submit_candidate("4") == Decimal("4")
    assert ledger.run_verification("3", verification_queue_depth=2) == Decimal("4.50")
    assert ledger.candidate_spent == Decimal("4")
    assert ledger.verification_spent == Decimal("4.50")
    assert ledger.remaining == Decimal("11.50")
    assert ledger.conserved_total == ledger.total == Decimal("20")


def test_speculative_candidate_respects_demand_scaled_verification_reserve():
    ledger = GpuCreditLedger("10", "3", demand_step="0.5")
    ledger.submit_candidate("4")
    assert ledger.reserved_verification_budget(2) == Decimal("6.0")
    with pytest.raises(VerificationStarvationError):
        ledger.submit_candidate("1", verification_queue_depth=2)
    assert ledger.run_verification("1", verification_queue_depth=2) == Decimal("2.0")
    assert ledger.conserved_total == Decimal("10")


def test_lineage_rewards_are_monotonic_and_do_not_double_count_branches():
    parents = {"root": None, "left": "root", "left-tip": "left", "right": "root"}
    speedups = {"root": 1.1, "left": 1.25, "left-tip": 1.4, "right": 1.32}
    rewards = compute_lineage_rewards(parents, speedups)
    assert rewards == {
        "root": Decimal("0.1"),
        "left": Decimal("0.15"),
        "left-tip": Decimal("0.15"),
    }
    assert sum(rewards.values(), Decimal(0)) == Decimal("0.4")
    assert "right" not in rewards


def test_lineage_rewards_skip_non_improving_ancestors_and_handle_linear_chain():
    parents = {"a": None, "b": "a", "c": "b", "d": "c"}
    speedups = {"a": 1.2, "b": 1.15, "c": 1.3, "d": 1.3}
    rewards = compute_lineage_rewards(parents, speedups)
    assert rewards == {"a": Decimal("0.2"), "c": Decimal("0.1")}
    assert sum(rewards.values(), Decimal(0)) == Decimal("0.3")

