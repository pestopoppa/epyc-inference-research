"""Real controller-worker target-profile execution through the public driver path.

AKU-06d: every acceptance test here reaches the profiler through the actual
UnifiedCampaignDriver-issued sequence (tick -> materialize_profile -> registered
producer -> contained fixture child -> provider-authored held cost -> controller-read
stdout). No private issuance projection, trusted-receipt cache or worker accessor is
seeded; the profiler, provider and loaded identities are labelled fixtures.
"""
from __future__ import annotations

import json

import pytest

from . import actor_preparation_state as state
from . import campaign_control, target_profile_execution as execution
from ..loop_test_support.actor_preparation_fixtures import _resolved
from ..loop_test_support.campaign_control_fixtures import _command
from ..loop_test_support.profile_preparation_runtime_fixtures import (
    selected_profile_owner,
    prepare_selected,
    _held_events,
    _assert_spent_without_profile,
    exercise_owned_profiler,
)


def test_absent_profile_mechanism_is_visible_unsupported(tmp_path):
    controller = object.__new__(campaign_control.CampaignController)
    with pytest.raises(execution.ProfileExecutionRefused, match="unsupported/absent"):
        execution.TargetProfileExecution(controller=controller, mechanism=None)


@pytest.mark.parametrize("return_code", [0, 7])
def test_selected_profile_requires_success_after_binding_held_cost(tmp_path, return_code):
    exercise_owned_profiler(tmp_path, return_code)


def test_malformed_profile_output_settles_spent_cost_without_profile(tmp_path):
    owner = selected_profile_owner(tmp_path, stdout="not one json object {")
    try:
        with pytest.raises(execution.ProfileExecutionRefused, match="UTF-8 JSON"):
            prepare_selected(owner)
        _assert_spent_without_profile(owner)
    finally:
        owner.controller.close()


def test_selected_work_is_reserved_before_profiler_bytes_are_read(tmp_path):
    target = "a" * 64
    missing = tmp_path / "does-not-exist"
    resolved = _resolved()
    controller = campaign_control.CampaignController(
        resolved, tmp_path / "store", snapshot_version=2,
        readiness_check=lambda: (True, None))
    controller.__enter__()
    controller.apply_command(_command(resolved, "resume", "resume", 0))
    mechanism = execution.ProfileMechanism(
        "missing", missing, "1" * 64, tmp_path, {}, {
            "target_revision_digest": target, "model_digest": "2" * 64,
            "quantization": "Q4_K_M", "recipe_digest": "3" * 64,
            "executable_digest": "4" * 64, "dso_digest": "5" * 64,
        }, 1.0, 0.5, 1024)
    request = {
        "schema": execution.PROFILE_REQUEST_SCHEMA,
        "target_revision_digest": target,
        "stage_proposal": {"target_revision": target},
        "profile_contract": {"mechanism_id": "missing"},
    }
    with pytest.raises(campaign_control.ControlRefused,
                       match="exact issued transition"):
        execution.TargetProfileExecution(
            controller=controller, mechanism=mechanism).prepare(
                profile_request=request, catalog_id="6" * 64,
                transition_id="7" * 64,
                stage_plan_digest=state.digest(request), clock_domain="test",
                verified_at=1.0, valid_until=2.0)
    controller.close()


@pytest.mark.parametrize("case", ["no_selected_work", "unregistered_producer",
                                  "no_registered_producer"])
def test_profiler_requires_selected_admission_by_registered_producer(tmp_path, case):
    owner = selected_profile_owner(tmp_path, register=case != "no_registered_producer")
    counter = tmp_path / "profiler-ran"
    owner.mechanism.binary.write_text(
        f"#!/usr/bin/env python3\nopen({str(counter)!r}, 'w').write('ran')\n")
    try:
        if case == "no_selected_work":
            with pytest.raises(campaign_control.ControlRefused, match="selected profile advice"):
                prepare_selected(owner, selected_work=None)
        else:
            other = execution.TargetProfileExecution(
                controller=owner.controller, mechanism=owner.mechanism)
            with pytest.raises(campaign_control.ControlRefused, match="registered producer"):
                prepare_selected(owner, other)
        assert owner.provider.authorization is None
        assert not counter.exists()
        assert not owner.controller._actor_profile_execution_reservations
        assert not _held_events(owner)
    finally:
        owner.controller.close()


def test_schema_valid_caller_events_are_not_verified_profiles(tmp_path, monkeypatch):
    """A self-consistent PROFILE_VERIFIED event is refused without the producer admission,
    or when it names a loaded identity other than the registered producer's mechanism."""
    original = campaign_control.CampaignController.record_verified_target_profile
    captured = {}

    def foreign_identity(self, value, **kwargs):
        forged = dict(value)
        forged["loaded_identity"] = dict(value["loaded_identity"], model_digest="e" * 64)
        forged["target_profile_digest"] = state.digest({
            name: forged[name] for name in
            ("profile_content", "loaded_identity", "artifact_identity")})
        state.validate_event(forged)  # schema-valid and self-consistent
        captured.update(event=forged, **kwargs)
        return original(self, forged, **kwargs)

    monkeypatch.setattr(campaign_control.CampaignController,
                        "record_verified_target_profile", foreign_identity)
    owner = selected_profile_owner(tmp_path)
    try:
        with pytest.raises(campaign_control.ControlRefused, match="registered producer"):
            prepare_selected(owner)
        _assert_spent_without_profile(owner)
        monkeypatch.setattr(campaign_control.CampaignController,
                            "record_verified_target_profile", original)
        reservation = captured["reservation"]
        caller_reservation = execution.TargetProfileExecutionReservation(
            *(getattr(reservation, name) for name in (
                "reservation_id", "catalog_id", "transition_id", "profile_request_digest",
                "stage_plan_digest", "request_id", "stage_id", "supervisor_incarnation",
                "control_revision", "max_output_bytes")), object(), owner.producer)
        caller_event = dict(captured["event"], loaded_identity=owner.loaded)
        caller_event["target_profile_digest"] = state.digest({
            name: caller_event[name] for name in
            ("profile_content", "loaded_identity", "artifact_identity")})
        with pytest.raises(campaign_control.ControlRefused, match="current owner authority"):
            owner.controller.record_verified_target_profile(
                caller_event, reservation=caller_reservation,
                terminal=captured["terminal"],
                provider_cost_receipt=captured["provider_cost_receipt"])
        assert owner.controller.current_actor_profile(owner.target) is None
    finally:
        owner.controller.close()


def test_publication_rejects_output_not_matching_second_owner_read(tmp_path, monkeypatch):
    original = campaign_control.CampaignController.record_verified_target_profile
    seen = {"called": False}

    def reject_mismatch(self, value, **kwargs):
        prior = self.read_worker_stdout

        def mismatched(**read_request):
            raw = prior(**read_request)
            body = json.loads(raw.decode())
            body["profile_content"] = {"forged": True}
            return json.dumps(body, sort_keys=True).encode()

        self.read_worker_stdout = mismatched
        try:
            return original(self, value, **kwargs)
        finally:
            self.read_worker_stdout = prior
            seen["called"] = True

    monkeypatch.setattr(campaign_control.CampaignController,
                        "record_verified_target_profile", reject_mismatch)
    with pytest.raises(campaign_control.ControlRefused,
                       match="controller-read worker stdout"):
        test_selected_profile_requires_success_after_binding_held_cost(tmp_path, 0)
    assert seen["called"]
