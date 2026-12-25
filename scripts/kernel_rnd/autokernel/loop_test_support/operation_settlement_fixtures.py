"""Shared operation settlement fixtures."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

from ..execution import worktree
from ..loop import (
    actor_lifecycle,
    actor_preparation,
    measurement_capture,
    unified_driver,
    worker_lifecycle,
)
from ..loop import operation_accounting as oa
from ..loop import scheduling as S
from ..loop import source_build_execution as execution
from . import actor_preparation_fixtures as _actor_preparation
from . import profile_preparation_runtime_fixtures as _profile_preparation_runtime
from . import scheduling_fixtures as _scheduling
from . import source_build_execution_fixtures as _source_build_execution


def engine_and_selection(*, name="op", seed=None, **cfg):
    cfg_obj = S.SchedulerConfig.from_dict(_scheduling.config(**cfg))
    engine = S.SchedulerEngine(cfg_obj, S.initial_state(cfg_obj, "scheduler"))
    prop = _scheduling.proposal(name, seed=seed)
    selection = engine.select_stage([prop], now=1.0)
    assert selection.status == "selected"
    return engine, selection, prop


def child(selection, role, name, *, start, end, affinity=("0",), claims=None,
          fraction=0.25, memory=100):
    # Original child receipts keep their own (setup/build) provider identity,
    # deliberately NOT the selected proposal's identity.
    row = _scheduling.receipt({"proposal_id": f"{role}-request", "backend": "cpu",
                   "stage_class": "search"}, name, start=start, end=end,
                  fraction=fraction, memory=memory, affinity=affinity,
                  claims=claims or (f"claim-{name}",))
    return S.OperationChild(role, selection.digest, S.HeldClaimReceipt.from_dict(row))


def _settle_request(box, outcome):
    rows = box.controller.unified_driver_children(box.selected.transition_id)
    return {"schema": oa.SETTLEMENT_REQUEST_V2_SCHEMA,
            "catalog_id": box.selected.catalog_id,
            "transition_id": box.selected.transition_id,
            "selection": box.selected.selection.to_dict(), "outcome": outcome,
            "children": [r["digest"] for r in rows], "denial_ref": None}


def _prepare(box):
    return box.owner.actor_consumer.prepare(
        box.selected.actor_request, stage_plan_digest=box.selected.stage_plan_digest)


class _Crash(BaseException):
    pass


SHA = "a" * 64


def _terminal(request_id="r0", generation=1, grant=1, **changes):
    row = {"worker_id": "w0", "worker_generation": generation, "request_id": request_id,
           "plan_digest": SHA, "lineage_id": "lin", "stage_id": f"s-{request_id}",
           "grant_id": "g0", "grant_generation": grant, "container_id": "c0",
           "return_code": 0, "result_digest": SHA, "accepted": True, "reason": None}
    row.update(changes)
    return row


def _receipt_dict(name, *, start, end, generation=1, grant=1):
    held = S.HeldClaimReceipt.from_dict(_scheduling.receipt(
        {"proposal_id": "prop", "backend": "cpu", "stage_class": "search"}, name,
        start=start, end=end, fraction=0.25, memory=100, affinity=("0",),
        claims=(f"claim-{name}",)))
    row = held.to_dict()
    row["ownership_generation"], row["allocation_generation"] = generation, grant
    return row


def _record(role, previous=None, *, name=None, start=0.0, end=1.0, **changes):
    index = oa.ROLES.index(role)
    kwargs = dict(
        campaign_id="camp", config_generation=1, config_digest=SHA, supervisor_incarnation=1,
        catalog_id="b" * 64, transition_id="c" * 64, selection_digest="d" * 64,
        operation="source_build", role=role, binding_digest="e" * 64,
        terminal=_terminal(f"req-{role}"), receipt=_receipt_dict(
            name or f"rc-{role}", start=start + index * 2, end=end + index * 2),
        disposition="accepted", predecessor=None if previous is None else previous["digest"])
    kwargs.update(changes)
    return oa.make_child_record(**kwargs)


class _Fixture:
    pass


def _fixture(tmp_path, *, deny=None):
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    repo_root = tmp_path / "source"
    repo_root.mkdir()
    repo, snapshot, head = _source_build_execution._git(repo_root, shadow_marker=tmp_path / "shadow")
    plan = worktree.BuildPlan(
        snapshot.path,
        worktree.SandboxPath.create(repo_root / "build", sandbox_root=repo_root,
                                    production_trees=()),
        worktree.SandboxPath.create(repo_root / "actor", sandbox_root=repo_root,
                                    production_trees=()),
        worktree.BuildParallelism(1, cpu_list="0"),
        targets=("fixture",), cmake_defines=(("FIXTURE", "ON"),))
    materialized, registry, target, actor_profiles = _source_build_execution._profiled_build_runtime(
        runtime_root, source_revision=head, build_plan=plan)
    controller, runtime = _profile_preparation_runtime._start(materialized, registry)
    assert runtime.tick().status == "settled"
    profiles = runtime.profile_executor.planner_profiles(time.monotonic())
    build_driver = unified_driver.UnifiedCampaignDriver(
        resolved_campaign=runtime.driver.resolved, controller=controller,
        scheduler_engine=runtime.driver.scheduler, profiles=profiles,
        evidence_index=runtime.driver.evidence,
        runtime_anchors=runtime.driver.runtime_anchors,
        runtime_dimensions=runtime.driver.runtime_dimensions,
        experiment_plans=runtime.driver.experiment_plans,
        profile_requests=runtime.driver.profile_requests,
        actor_identities=runtime.driver.actor_identities,
        native_artifact_sink_ref=runtime.driver.sink_ref,
        execution_inputs=runtime.driver.execution_inputs,
        executable_work_kinds={"actor_preparation"})
    selected = build_driver.materialize_actor(build_driver.tick(now=time.monotonic()))
    lifecycle = actor_lifecycle.ActorLifecycleAdapter(
        controller=controller, persistence=controller,
        config=actor_lifecycle.ActorLifecycleConfig(
            campaign_digest=controller.config_digest, cwd=runtime_root,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            max_stage_seconds=5.0, teardown_seconds=1.0, max_retained_output_bytes=4096),
        target_profile_owner=controller)
    consumer = actor_preparation.ActorPreparationConsumer(
        resolved_campaign=runtime.driver.resolved, profiles=actor_profiles,
        budgets=_actor_preparation._budgets(), capability=lifecycle, clock=time.monotonic,
        clock_domain=worker_lifecycle.monotonic_clock_domain(), max_output_bytes=4096)
    artifact_root = Path(selected.controller_binding["artifact_root"])
    store = measurement_capture.ArtifactStore(artifact_root)
    module_root = Path(__file__).resolve().parents[2]
    python = Path(sys.executable).resolve()
    stage = execution.SourceBuildStageExecutor(
        driver=build_driver, controller=controller, artifact_store=store,
        artifact_root=artifact_root, python_executable=python,
        python_sha256=hashlib.sha256(python.read_bytes()).hexdigest(),
        module_root=module_root, max_build_log_bytes=1024 * 1024,
        worker_source_sha256=hashlib.sha256(
            (module_root / "autokernel/loop/source_build_worker.py").read_bytes()).hexdigest())
    owner = execution.SourceBuildExecutionOwner(
        driver=build_driver, actor_consumer=consumer, build_executor=stage)
    Path(plan.actor_worktree.path).mkdir()
    box = _Fixture()
    box.__dict__.update(
        runtime=runtime, controller=controller, selected=selected, owner=owner, store=store,
        repo=repo, snapshot=snapshot, head=head, plan=plan, stage=stage, lifecycle=lifecycle,
        materialized=materialized, registry=registry)
    return box


def _execute(box, *, settle=True):
    return box.owner.execute_selected(
        box.selected, source_worktree=box.snapshot, source_commit=box.head,
        materialized_source=None, build_plan=box.plan, candidate_id="akc-v2-fixture",
        output_binary=Path(box.plan.build_dir.path) / "fixture", toolchain="cmake fixture",
        libraries={}, linkage_sha256="c" * 64, log_path=box.stage.log_path_for(box.plan),
        configure_timeout_s=30, build_timeout_s=30,
        env={"PATH": os.environ["PATH"], "LANG": "C"},
        sandbox_cgroup_root=worktree.process_sandbox.default_cgroup_root(), settle=settle)


def _reopen(materialized, registry):
    """Reopen without requiring `recovered`: a durable unsettled issue is expected."""
    from types import SimpleNamespace

    from ..loop import standalone_inputs as si
    from . import campaign_control_fixtures as _campaign_control
    config = materialized.manifest.driver_config
    controller, runtime = si.runtime_factory(materialized, registry)(
        materialized.resolved, SimpleNamespace(
            store=config.store_path, config_generation=config.config_generation,
            snapshot_version=3))
    controller.apply_command(_campaign_control._command(materialized.resolved, "resume", "resume", 0))
    return controller, runtime


def _close(box):
    box.store.close()
    box.runtime.close()
    box.controller.close()
    box.repo.remove_worktree(box.snapshot.path, force=True)
