from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.assay_contracts.forum import ForumEvent, ForumReplay, Phase
from scripts.kernel_rnd.assay_contracts.resident import (
    DeviceBaseline,
    Job,
    JobFailed,
    Mode,
    replay_aba,
)

DEVICE = DeviceBaseline("fixture-0", "cpu", 32, 99)
A = Job("A", (5, 2050), 24, 8)
B = replace(A, label="B")


def run_fixture(device, mode, job, seed, capture):
    return f"{device.device_id}:{job.shape}:{seed}"


def test_order_modes_reuse_and_seed_precedence():
    seen = []

    def execute(device, mode, job, seed, capture):
        seen.append((device, mode, job.label, seed, capture))
        return run_fixture(device, mode, job, seed, capture)

    a = replace(A, seed=0)
    results = replay_aba(DEVICE, (a, B, a), execute, run_seed=12, mode_seeds={Mode.BATCH: 7})
    assert [result.mode for result in results] == [Mode.COLD, Mode.RESIDENT, Mode.BATCH]
    assert all(result.a_matches and result.baseline == DEVICE for result in results)
    assert [(label, seed, capture) for _, _, label, seed, capture in seen] == [
        ("A", 0, True), ("B", 12, True), ("A", 0, True),
        ("A", 0, True), ("B", 12, False), ("A", 0, False),
        ("A", 0, True), ("B", 7, False), ("A", 0, False),
    ]
    assert replay_aba(DEVICE, (A, B, A), execute)[0].results[0].seed == DEVICE.seed


def test_failed_middle_job_invalidates_capture_even_for_same_shape():
    def execute(device, mode, job, seed, capture):
        if job.label == "B":
            raise JobFailed("fixture interrupted")
        return run_fixture(device, mode, job, seed, capture)

    for replay in replay_aba(DEVICE, (A, B, A), execute):
        assert replay.a_matches
        assert replay.results[1].error == "fixture interrupted"
        assert replay.results[2].captured


def test_shape_changes_recapture_in_both_directions():
    for replay in replay_aba(DEVICE, (A, replace(B, shape=(7, 103)), A), run_fixture):
        assert all(result.captured for result in replay.results)
        assert replay.a_matches


def test_tight_memory_rejects_middle_before_capture_and_preserves_a():
    def execute(device, mode, job, seed, capture):
        assert job.label == "A"
        return run_fixture(device, mode, job, seed, capture)

    for replay in replay_aba(DEVICE, (A, replace(B, workspace_bytes=9), A), execute):
        assert replay.results[1].error == "memory_limit"
        assert replay.results[2].captured == (replay.mode is Mode.COLD)
        assert replay.a_matches


def test_mismatched_a_is_rejected():
    with pytest.raises(ValueError, match="identical A"):
        replay_aba(DEVICE, (A, B, replace(A, seed=42)), run_fixture)


def event(phase, producer, *, hint=None, hypothesis="tile", campaign="campaign"):
    return ForumEvent.from_delivery(
        authenticated_producer=producer, campaign_id=campaign, hypothesis_id=hypothesis,
        phase=phase, recipient_hint=hint,
        receipt_sha256="b" * 64 if phase is Phase.MEASURED else None,
    )


def test_ordered_lifecycle_preserves_authenticated_identity():
    forum = ForumReplay("campaign")
    proposed = event(Phase.PROPOSED, "author", hint="worker")
    claimed = event(Phase.CLAIMED, "worker", hint="author")
    measured = event(Phase.MEASURED, "worker", hint="reviewer")
    retracted = event(Phase.RETRACTED, "reviewer")
    for item in (proposed, claimed, measured, retracted):
        forum = forum.append(item)
    assert forum.events == (proposed, claimed, measured, retracted)
    assert measured.record()["producer_id"] == "worker"
    assert measured.record()["recipient_hint"] == "reviewer"
    with pytest.raises(ValueError, match="transition"):
        forum.append(event(Phase.CLAIMED, "worker-2"))


def test_invalid_transition_and_cross_campaign_event_rejected():
    forum = ForumReplay("campaign").append(event(Phase.PROPOSED, "author"))
    with pytest.raises(ValueError, match="transition"):
        forum.append(event(Phase.MEASURED, "worker"))
    with pytest.raises(ValueError, match="another campaign"):
        forum.append(event(Phase.PROPOSED, "author", campaign="foreign"))
    forum = forum.append(event(Phase.CLAIMED, "worker"))
    with pytest.raises(ValueError, match="claimant"):
        forum.append(event(Phase.MEASURED, "impostor", hint="worker"))


def test_wire_replay_checks_authenticated_producer():
    original = event(Phase.PROPOSED, "author", hint="worker")
    wire = json.loads(json.dumps(original.record()))
    assert ForumEvent.from_record(wire, authenticated_producer="author") == original
    with pytest.raises(ValueError, match="authenticated delivery"):
        ForumEvent.from_record(wire, authenticated_producer="worker")


def test_old_tail_drain_is_repeatable_and_excludes_new_arrivals():
    proposed = event(Phase.PROPOSED, "author")
    claimed = event(Phase.CLAIMED, "worker")
    initial = ForumReplay("campaign").append(proposed).append(claimed)
    high_water = len(initial.events)
    fresh = initial.append(event(Phase.MEASURED, "worker"))
    assert fresh.drain_old_tail(1, high_water) == (claimed,)
    assert fresh.drain_old_tail(1, high_water) == (claimed,)
    assert fresh.drain_old_tail(0, high_water) == initial.events
    with pytest.raises(ValueError, match="cursor"):
        fresh.drain_old_tail(2, 1)


def test_ambiguous_send_reconciliation_leaves_unread_events_intact():
    proposed = event(Phase.PROPOSED, "author")
    pending = event(Phase.CLAIMED, "worker", hint="original")
    before = ForumReplay("campaign").append(proposed)
    assert before.reconcile(pending) is None
    delivered = replace(pending, recipient_hint="rerouted")
    other = event(Phase.PROPOSED, "other", hypothesis="unrelated")
    after = before.append(delivered).append(other)
    assert after.reconcile(pending) == delivered
    assert after.reconcile(replace(pending, producer_id="impostor")) is None
    assert after.append(pending) is after
    assert after.drain_old_tail(1, len(after.events)) == (delivered, other)
    assert before.drain_old_tail(0, 1) == (proposed,)
