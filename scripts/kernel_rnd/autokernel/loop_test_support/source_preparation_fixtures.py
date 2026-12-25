"""Shared source preparation fixtures."""

from __future__ import annotations

import pytest

from ..controller.discovery_controller import AuthoringAssignment
from ..loop import actor_preparation as actor
from ..loop import campaign, campaign_control, scheduling
from . import campaign_control_fixtures as _campaign_control
from . import source_candidate_fixtures as _source_candidate
from . import source_candidate_fixtures as source_fixture
from . import unified_driver_fixtures as _unified_driver
from . import unified_planner_fixtures as _unified_planner


@pytest.fixture
def tiny_source():
    fixture = source_fixture.SourceFixture("runTest")
    fixture.setUp()
    try:
        yield fixture
    finally:
        fixture.doCleanups()


def selected_actor(tmp_path, *, kind="source", revision="a" * 40):
    instance, _, enrolled, target, target_digest = _unified_driver.runtime_driver(git_source=True)
    raw = enrolled.to_dict()
    raw["campaign_id"] = "ak-source-bridge"
    ref = f"production-source:kernel:{revision}"
    raw["source_refs"] = {"kernel": ref}
    raw["source_snapshot"]["kernel"]["ref"] = ref
    enrolled = campaign.ResolvedCampaign.from_dict(raw)
    instance.runtime_anchors = _unified_planner.prepared(
        enrolled, {target_digest: _unified_planner.runtime_anchor(
            target, instance.runtime_anchors.recipes[target_digest], tmp_path)})
    instance.resolved = enrolled
    base, _ = _unified_planner.scheduler()
    config = scheduling.SchedulerConfig.from_dict(
        base.to_dict() | {"config_id": enrolled.campaign_id})
    engine = scheduling.SchedulerEngine(
        config, scheduling.initial_state(config, enrolled.campaign_id))
    instance.scheduler = engine
    cost = scheduling.ResourceVector(1.0, (), 0)
    instance.profiles = {target_digest: _unified_planner.profile(
        target, opportunities=[_unified_planner.opportunity(kind=kind, target=target, allocation=cost.digest)])}
    controller = campaign_control.CampaignController(
        enrolled, tmp_path / "owner", snapshot_version=3,
        scheduler_engine=engine, readiness_check=lambda: (True, None))
    controller.__enter__()
    controller.apply_command(_campaign_control._command(enrolled, "resume", "resume", 0))
    instance.controller = controller
    outcome = instance.tick(now=1.0)
    return instance, controller, outcome


def advice(selected, *, options=()):
    value = ({"mechanism": "threads", "target_surface": _source_candidate.PATH,
              "target_symbol": _source_candidate.SYMBOL, "implementation_plan": "change the fixture addition"}
             if selected.actor_request.actor_kind == "source" else
             {"build_system": "cmake", "configured_options": list(options),
              "artifact_expectations": "unverified output; owner must build and identify it"})
    return actor.PreparationResult(
        "proposed", actor._digest(selected.actor_request.to_dict()),
        selected.actor_request.proposal.target_revision_digest, "b" * 64, value)


def source_inputs(fixture, selected):
    assignment = AuthoringAssignment(
        selected.controller_binding["campaign_id"], "akp-source-bridge", "akc-source-bridge",
        fixture.prod, fixture.base)
    manifest = fixture.manifest(campaign_id=assignment.campaign_id,
                                proposal_id=assignment.proposal_id,
                                candidate_id=assignment.candidate_id, mechanism_id="threads")
    proposal = fixture.proposal() | {"proposal_id": assignment.proposal_id}
    return assignment, manifest, proposal
