"""AK-RSM-1: route live AutoKernel executors and their native recovery authorities through StageRunner.

This module lives outside ``autokernel/loop/`` to respect the loop code budget while
providing the authoritative controller-side wiring for:

1. ``StandaloneRuntime`` / ``standalone_dispatch`` — all four installed work kinds
   (``runtime_comparison``, ``calibration_preparation``, ``profile_preparation``,
   ``actor_preparation``) route both live execution and cross-restart ``recover_issued``
   native recovery authorities through ``stage_receipts.StageRunner``.
2. ``SourceBuildExecutionOwner`` — routes ``assignment -> planner -> critic ->
   authorization -> build`` through ``StageRunner`` using the real
   ``ActorPreparationConsumer`` planner/critic chains, ``bind_build_preparation``,
   ``SourceBuildStageExecutor``, and controller child/uncertain-intent recovery.
3. ``LiveCampaignStageController`` — composes the full nine-stage graph
   (``assignment -> planner -> critic -> authorization -> build -> correctness ->
   attribution -> runner -> classification``) over real live executors and their
   native recovery authorities, with content-addressed receipt replay, file-backed
   ``StopLatch`` boundary checks, fenced interrupted intents, and versioned
   ``carry_forward`` graph upgrades that preserve deployment identity.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import agentv_forum_lineage as agentv
from . import kda_isolated_judge as kda
from .loop import stage_receipts as sr

DEFAULT_GRAPH_VERSION = 1
ASSIGNMENT_SCHEMA = "epyc.autokernel.stage_assignment.v1"
PLANNER_STAGE_SCHEMA = "epyc.autokernel.actor_planner_stage.v1"
CLASSIFICATION_SCHEMA = "epyc.autokernel.stage_classification.v1"

WORK_KIND_STAGES: Mapping[str, tuple[str, ...]] = {
    "runtime_comparison": ("assignment", "runner"),
    "calibration_preparation": ("assignment", "runner"),
    "profile_preparation": ("assignment", "attribution"),
    "actor_preparation": ("assignment", "build"),
}
SOURCE_BUILD_STAGES: tuple[str, ...] = (
    "assignment", "planner", "critic", "authorization", "build",
)
FULL_CAMPAIGN_STAGES: tuple[str, ...] = sr.STAGES


class StageStopLatched(RuntimeError):
    """Raised when StageRunner halts cleanly at a stage boundary due to StopLatch."""

    def __init__(self, outcome: sr.IterationOutcome) -> None:
        super().__init__(outcome.stop_reason or "stop latched")
        self.outcome = outcome


@dataclass(frozen=True)
class ReplayedStageReceipt:
    """Immutable receipt carrier returned when StageRunner replays a completed stage."""

    body: Mapping[str, Any]
    replayed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(_plain(self.body))

    def __getitem__(self, key: str) -> Any:
        return self.body[key]


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def runtime_deployment_identity(controller: Any) -> str:
    """Stable deployment identity bound to campaign, resolved config digest, and generation."""
    return (
        f"{controller.resolved.campaign_id}:{controller.config_digest}"
        f":gen{controller.config_generation}"
    )


def runtime_stage_store(controller: Any) -> sr.ReceiptStore:
    """Content-addressed stage receipt store alongside the controller's stage-stop latch."""
    return sr.ReceiptStore(Path(controller.store) / "stage-receipts")


def runtime_stop_latch(controller: Any, driver: Any = None) -> sr.StopLatch:
    """Return the driver's installed StopLatch or the canonical controller store latch."""
    latch = None if driver is None else getattr(driver, "stop_latch", None)
    if latch is not None:
        return latch
    return sr.StopLatch(Path(controller.store) / "stage-stop.json")


def attach_runtime_stage_state(runtime: Any, controller: Any) -> None:
    """Attach stage-receipt store, deployment identity, and graph version to StandaloneRuntime."""
    runtime.stage_receipt_store = runtime_stage_store(controller)
    runtime.stage_deployment_identity = runtime_deployment_identity(controller)
    runtime.stage_graph_version = DEFAULT_GRAPH_VERSION
    runtime._last_stage_outcome = None


def stage_runner_for_work_kind(
    runtime: Any,
    kind: str,
    *,
    graph_version: int | None = None,
) -> sr.StageRunner:
    """Build the StageRunner for one StandaloneRuntime work kind."""
    stages = WORK_KIND_STAGES.get(kind)
    if stages is None:
        from .loop.standalone_dispatch import ActorDispatchRefused
        raise ActorDispatchRefused(f"unsupported work kind: {kind!r}")
    controller = runtime.controller
    store = getattr(runtime, "stage_receipt_store", None) or runtime_stage_store(controller)
    deployment_identity = (
        getattr(runtime, "stage_deployment_identity", None)
        or runtime_deployment_identity(controller)
    )
    version = (
        graph_version if graph_version is not None
        else getattr(runtime, "stage_graph_version", DEFAULT_GRAPH_VERSION)
    )
    latch = runtime_stop_latch(controller, runtime.driver)
    graph = sr.StageGraph(version=version, deployment_identity=deployment_identity, stages=stages)
    return sr.StageRunner(store, graph, latch)


def dispatch_through_stage_runner(
    runtime: Any,
    kind: str,
    outcome: Any,
    *,
    recover: bool = False,
    retry: bool = False,
) -> Any:
    """Route StandaloneRuntime live executors and native recovery authorities via StageRunner."""
    from .loop.standalone_dispatch import ACTOR_KIND, ActorDispatchRefused

    if kind in ("profile_preparation", ACTOR_KIND):
        owner = (
            runtime.profile_executor if kind == "profile_preparation"
            else getattr(runtime, "actor_executor", None)
        )
        if owner is None:
            raise ActorDispatchRefused(f"{kind} owner is not installed")
    elif kind in ("runtime_comparison", "calibration_preparation"):
        owner = runtime.executor
    else:
        raise ActorDispatchRefused(f"unsupported work kind: {kind!r}")

    transition_id = getattr(outcome, "transition_id", None)
    if not isinstance(transition_id, str) or not transition_id:
        raise ActorDispatchRefused("stage dispatch requires an issued transition_id")

    runner = stage_runner_for_work_kind(runtime, kind)
    exec_stage = runner.graph.stages[1]
    selection = _plain(outcome.selection)
    seed = {
        "transition_id": transition_id,
        "work_kind": kind,
        "selection": selection,
    }
    live_receipt: list[Any] = []

    def _assignment(_inputs: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema": ASSIGNMENT_SCHEMA,
            "transition_id": transition_id,
            "work_kind": kind,
            "selection": selection,
        }

    def _call_execute() -> dict[str, Any]:
        receipt = (
            owner.execute(runtime.driver, outcome)
            if kind in ("profile_preparation", ACTOR_KIND)
            else owner.execute(outcome)
        )
        live_receipt.append(receipt)
        return _plain(receipt.to_dict())

    def _call_recover() -> dict[str, Any]:
        receipt = (
            owner.recover_issued(runtime.driver, outcome)
            if kind in ("profile_preparation", ACTOR_KIND)
            else owner.recover_issued(outcome)
        )
        live_receipt.append(receipt)
        return _plain(receipt.to_dict())

    if recover:
        stage_fns = {
            "assignment": _assignment,
            exec_stage: lambda _inputs: _call_recover(),
        }
        recovery_fns: Mapping[str, sr.RecoveryFn] | None = {
            "assignment": lambda _inputs, _intent: _assignment(_inputs),
            exec_stage: lambda _inputs, _intent: _call_recover(),
        }
    else:
        stage_fns = {
            "assignment": _assignment,
            exec_stage: lambda _inputs: _call_execute(),
        }
        pending = getattr(runtime, "_pending_outcome", None)
        same_lifetime_retry = bool(
            retry
            and pending is not None
            and getattr(pending, "transition_id", None) == transition_id
        )
        recovery_fns = (
            {exec_stage: lambda _inputs, _intent: _call_execute()}
            if same_lifetime_retry else None
        )

    run_outcome = runner.run(
        transition_id,
        stage_fns,
        seed=seed,
        recovery_fns=recovery_fns,
    )
    runtime._last_stage_outcome = run_outcome
    if run_outcome.status == "stopped":
        raise StageStopLatched(run_outcome)
    if live_receipt:
        return live_receipt[0]
    return ReplayedStageReceipt(run_outcome.outputs[exec_stage])


# ---------------------------------------------------------------------------
# Real live ActorPreparationConsumer split into planner and critic stages
# ---------------------------------------------------------------------------


def run_actor_planner_stage(
    consumer: Any,
    request: Any,
    *,
    stage_plan_digest: str,
) -> dict[str, Any]:
    """Execute only the planner chain of ``ActorPreparationConsumer`` for StageRunner."""
    from .loop import actor_preparation as ap

    row = ap._request_dict(request)
    proposal = ap._mapping(row["proposal"], "actor proposal")
    target = ap._text(proposal.get("target_revision_digest"), "target revision digest")
    expected_identity = ap._mapping(row["actor_identity"], "actor identity")
    planner_output = None
    planner_profile = None
    last_availability = None
    for index, profile in enumerate(consumer._chain("planner")):
        if index == 0 and expected_identity != profile.to_dict():
            raise ap.PreparationRefused("request actor identity differs from configured primary")
        invoked = consumer._invoke(
            row, profile, ap._actor_prompt(row), stage_plan_digest, consumer._now()
        )
        if isinstance(invoked, ap.ActorAvailability):
            last_availability = invoked
            continue
        reservation, outcome = invoked
        if outcome.status != "completed":
            disposition = (
                outcome.status if outcome.status in {"deadline", "output_limit"}
                else "actor_failed"
            )
            consumer._finish(reservation, outcome, disposition)
            continue
        try:
            planner_output = ap._validate_output(
                row["actor_kind"],
                outcome.stdout,
                backend=profile.backend(),
                workspace=consumer.reply_dir,
            )
        except ap.PreparationRefused:
            consumer._finish(reservation, outcome, "invalid_output")
            continue
        consumer._finish(reservation, outcome, "proposal_ready")
        planner_profile = profile
        break
    if planner_output is None or planner_profile is None:
        return {
            "schema": PLANNER_STAGE_SCHEMA,
            "status": "cooldown",
            "request_digest": ap._digest(row),
            "target_revision_digest": target,
            "planner_profile_digest": None,
            "planner_output": None,
            "failure_class": (
                last_availability.failure_class if last_availability else "planner_unavailable"
            ),
            "retry_after": last_availability.retry_after if last_availability else None,
        }
    return {
        "schema": PLANNER_STAGE_SCHEMA,
        "status": "proposed",
        "request_digest": ap._digest(row),
        "target_revision_digest": target,
        "planner_profile_digest": planner_profile.digest,
        "planner_output": _plain(planner_output),
        "failure_class": None,
        "retry_after": None,
    }


def run_actor_critic_stage(
    consumer: Any,
    request: Any,
    *,
    stage_plan_digest: str,
    planner_stage: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute only the critic chain of ``ActorPreparationConsumer`` for StageRunner."""
    from .loop import actor_preparation as ap

    row = ap._request_dict(request)
    request_digest = ap._digest(row)
    target = str(planner_stage["target_revision_digest"])
    if planner_stage.get("status") != "proposed" or planner_stage.get("planner_output") is None:
        return {
            "schema": ap.RESULT_SCHEMA,
            "status": "cooldown",
            "request_digest": request_digest,
            "target_revision_digest": target,
            "actor_profile_digest": None,
            "proposed_output": None,
            "failure_class": planner_stage.get("failure_class") or "planner_unavailable",
            "retry_after": planner_stage.get("retry_after"),
        }
    planner_output = planner_stage["planner_output"]
    planner_profile_digest = str(planner_stage["planner_profile_digest"])
    last_availability = None
    for critic in consumer._chain("critic"):
        invoked = consumer._invoke(
            row, critic, ap._review_prompt(row, planner_output), stage_plan_digest, consumer._now()
        )
        if isinstance(invoked, ap.ActorAvailability):
            last_availability = invoked
            continue
        reservation, outcome = invoked
        if outcome.status != "completed":
            disposition = (
                outcome.status if outcome.status in {"deadline", "output_limit"}
                else "critic_failed"
            )
            consumer._finish(reservation, outcome, disposition)
            continue
        try:
            accepted, _ = ap._validate_review(
                outcome.stdout, backend=critic.backend(), workspace=consumer.reply_dir
            )
        except ap.PreparationRefused:
            consumer._finish(reservation, outcome, "invalid_review")
            continue
        disposition = "review_accepted" if accepted else "review_rejected"
        consumer._finish(reservation, outcome, disposition)
        combined = ap._digest({"planner": planner_profile_digest, "critic": critic.digest})
        if not accepted:
            return {
                "schema": ap.RESULT_SCHEMA,
                "status": "refused",
                "request_digest": request_digest,
                "target_revision_digest": target,
                "actor_profile_digest": combined,
                "proposed_output": None,
                "failure_class": "review_rejected",
                "retry_after": None,
            }
        return {
            "schema": ap.RESULT_SCHEMA,
            "status": "proposed",
            "request_digest": request_digest,
            "target_revision_digest": target,
            "actor_profile_digest": combined,
            "proposed_output": _plain(planner_output),
            "failure_class": None,
            "retry_after": None,
        }
    return {
        "schema": ap.RESULT_SCHEMA,
        "status": "cooldown",
        "request_digest": request_digest,
        "target_revision_digest": target,
        "actor_profile_digest": planner_profile_digest,
        "proposed_output": None,
        "failure_class": (
            last_availability.failure_class if last_availability else "critic_unavailable"
        ),
        "retry_after": last_availability.retry_after if last_availability else None,
    }


def preparation_result_from_dict(data: Mapping[str, Any]) -> Any:
    """Reconstruct a validated ``actor_preparation.PreparationResult`` from a stage receipt."""
    from .loop import actor_preparation as ap

    return ap.PreparationResult(
        status=str(data["status"]),
        request_digest=str(data["request_digest"]),
        target_revision_digest=str(data["target_revision_digest"]),
        actor_profile_digest=data.get("actor_profile_digest"),
        proposed_output=data.get("proposed_output"),
        failure_class=data.get("failure_class"),
        retry_after=data.get("retry_after"),
        schema=str(data.get("schema", ap.RESULT_SCHEMA)),
    )


# ---------------------------------------------------------------------------
# SourceBuildExecutionOwner multi-stage routing through StageRunner
# ---------------------------------------------------------------------------


def _uncertain_for_role(controller: Any, transition_id: str, role: str) -> list[str]:
    """Return unresolved child request IDs matching ``role`` (fail-closed on unknown role)."""
    intents = getattr(controller, "_driver_child_intents", {}).get(transition_id, {})
    matched: list[str] = []
    for req_id in controller.unified_driver_uncertain_children(transition_id):
        entry = intents.get(req_id) if isinstance(intents, Mapping) else None
        entry_role = entry.get("role") if isinstance(entry, Mapping) else None
        if entry_role == role or entry_role is None:
            matched.append(str(req_id))
    return matched


def _reconcile_actor_role_intent(
    controller: Any,
    transition_id: str,
    role: str,
    fallback_run: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Native recovery authority for an interrupted planner/critic stage intent.

    Never relaunches a role that already has a durable child record or an unresolved
    uncertain child intent in the controller journal.
    """
    from .loop.source_build_execution import SourceBuildExecutionUncertain

    if _uncertain_for_role(controller, transition_id, role):
        raise SourceBuildExecutionUncertain(
            f"interrupted {role} child intent from an earlier lifetime has no terminal; "
            "reconcile ownership before retry"
        )
    accounted = [
        item for item in controller.unified_driver_children(transition_id)
        if item.get("role") == role
    ]
    if accounted:
        raise SourceBuildExecutionUncertain(
            f"{role} child is already durably accounted without a stage receipt; "
            "reconcile ownership instead of relaunching"
        )
    return fallback_run()


def _reconcile_build_stage_intent(
    owner: Any,
    selected: Any,
    bound: Any,
    *,
    source_worktree: Any,
    candidate_id: str,
    output_binary: Path,
    toolchain: str,
    libraries: Mapping[str, Path],
    linkage_sha256: str,
    log_path: str,
    configure_timeout_s: float,
    build_timeout_s: float,
    env: Mapping[str, str],
    sandbox_cgroup_root: str,
    production_trees: Sequence[Any],
    settle: bool,
) -> dict[str, Any]:
    """Native recovery authority for an interrupted build stage intent.

    Checks controller durable child/uncertain-intent records before taking any action:
    - Uncertain earlier-lifetime build intent -> stays fenced (never relaunches).
    - Already-accounted failed build child -> refuses (never relaunches).
    - Already-accounted accepted build child -> reopens verified enrollment artifact
      or build result without launching a second build child, then settles idempotently.
    - No build child / no uncertain intent (``not_acquired``) -> runs build once.
    """
    from .execution import worktree
    from .loop import source_build_execution as sbe

    controller = owner.driver.controller
    transition_id = selected.transition_id
    if _uncertain_for_role(controller, transition_id, "build"):
        raise sbe.SourceBuildExecutionUncertain(
            "build intent from an earlier lifetime has no terminal; cost is uncertain"
        )
    build_children = [
        item for item in controller.unified_driver_children(transition_id)
        if item.get("role") == "build"
    ]
    if build_children:
        child = build_children[-1]
        terminal = child["terminal"]
        if not terminal.get("accepted") or terminal.get("return_code") != 0:
            if settle and transition_id not in controller._driver_settled:
                owner.settle_selected(selected, outcome="failed")
            raise sbe.SourceBuildExecutionRefused(
                "reconciled build child failed; held cost remains chargeable"
            )
        # Reopen the child's verified result receipt without relaunching.
        snapshot = source_worktree.snapshot_digest()
        receipt_path = f"{log_path}.result.json"
        raw_receipt = Path(receipt_path).read_bytes()
        import hashlib
        receipt_sha = hashlib.sha256(raw_receipt).hexdigest()
        result = sbe.reopen_build_result(
            receipt_path,
            receipt_sha,
            bound.plan,
            expected_log_path=log_path,
            max_log_bytes=owner.build_executor.max_build_log_bytes,
        )
        identity = worktree.build_identity(
            result,
            candidate_id=candidate_id,
            campaign_id=owner.driver.resolved.campaign_id,
            worktree=source_worktree,
            snapshot=snapshot,
            output_binary=output_binary,
            toolchain=toolchain,
            libraries=libraries,
            linkage_sha256=linkage_sha256,
            production_trees=production_trees,
        )
        sel = bound.to_dict()["selected_work"]
        body = {
            "schema": sbe.ENROLLMENT_SCHEMA,
            "candidate_id": candidate_id,
            "campaign_id": owner.driver.resolved.campaign_id,
            "catalog_id": sel["catalog_id"],
            "transition_id": sel["transition_id"],
            "selection": sel["selection"],
            "bound_preparation_digest": bound.digest,
            "build_identity": identity.to_dict(),
            "build_identity_digest": identity.content_hash,
            "source_snapshot_sha256": snapshot.sha256,
            "source_snapshot_file_count": snapshot.file_count,
            "source_snapshot_total_bytes": snapshot.total_bytes,
        }
        enrolled = owner.build_executor.store.write("retention-enrollment", body)
        if owner.build_executor.store.verify("retention-enrollment", body) != enrolled:
            raise sbe.SourceBuildExecutionUncertain(
                "reconciled enrollment publication verification differs"
            )
        enrollment = {**body, "artifact": enrolled.to_dict()}
        if settle:
            owner.settle_selected(selected, outcome="prerequisite", enrollment=enrollment)
        return _plain(enrollment)

    # Controller proves no build child was ever acquired; execute cleanly once.
    try:
        enrollment = owner.build_executor.execute(
            bound,
            source_worktree=source_worktree,
            candidate_id=candidate_id,
            output_binary=output_binary,
            toolchain=toolchain,
            libraries=libraries,
            linkage_sha256=linkage_sha256,
            log_path=log_path,
            configure_timeout_s=configure_timeout_s,
            build_timeout_s=build_timeout_s,
            env=env,
            sandbox_cgroup_root=sandbox_cgroup_root,
            production_trees=production_trees,
        )
    except sbe.SourceBuildExecutionRefused:
        if settle:
            owner.settle_selected(selected, outcome="failed")
        raise
    if settle:
        owner.settle_selected(selected, outcome="prerequisite", enrollment=enrollment)
    return _plain(enrollment)


def execute_source_build_through_stage_runner(
    owner: Any,
    selected: Any,
    *,
    source_worktree: Any,
    source_commit: str,
    materialized_source: Any,
    build_plan: Any,
    candidate_id: str,
    output_binary: Path,
    toolchain: str,
    libraries: Mapping[str, Path],
    linkage_sha256: str,
    log_path: str,
    configure_timeout_s: float,
    build_timeout_s: float,
    env: Mapping[str, str],
    sandbox_cgroup_root: str,
    production_trees: Sequence[Any] = (),
    settle: bool = True,
    recover: bool = False,
    stage_graph_version: int | None = None,
) -> Mapping[str, Any]:
    """Route ``SourceBuildExecutionOwner`` through ``StageRunner``.

    Stages executed and individually receipted:
    ``assignment -> planner -> critic -> authorization -> build``.
    """
    from .loop import actor_preparation as ap
    from .loop import source_build_execution as sbe
    from .loop import source_build_preparation as sbp
    from .loop import unified_driver as ud

    if (
        not isinstance(selected, ud.SelectedActorWork)
        or selected.actor_request.actor_kind != "build_recipe"
    ):
        raise sbe.SourceBuildExecutionRefused("selected work is not one build recipe")

    controller = owner.driver.controller
    store = getattr(owner, "stage_receipt_store", None) or runtime_stage_store(controller)
    deployment_identity = (
        getattr(owner, "stage_deployment_identity", None)
        or runtime_deployment_identity(controller)
    )
    version = (
        stage_graph_version if stage_graph_version is not None
        else getattr(owner, "stage_graph_version", DEFAULT_GRAPH_VERSION)
    )
    latch = runtime_stop_latch(controller, owner.driver)
    graph = sr.StageGraph(
        version=version,
        deployment_identity=deployment_identity,
        stages=SOURCE_BUILD_STAGES,
    )
    runner = sr.StageRunner(store, graph, latch)
    seed = {
        "transition_id": selected.transition_id,
        "selection_digest": selected.selection.digest,
        "source_commit": source_commit,
        "build_plan": build_plan.to_dict(),
        "candidate_id": candidate_id,
        "output_binary": str(output_binary),
        "toolchain": toolchain,
        "libraries": {str(k): str(v) for k, v in sorted(libraries.items())},
        "linkage_sha256": linkage_sha256,
        "log_path": str(log_path),
        "settle": bool(settle),
    }

    current_holder: list[Any] = []
    bound_holder: list[Any] = []

    def _resolve_current(inputs: Mapping[str, Any]) -> Any:
        if current_holder:
            return current_holder[0]
        return ud.SelectedActorWork.from_dict(inputs["assignment"])

    def _resolve_bound(inputs: Mapping[str, Any]) -> Any:
        if bound_holder:
            return bound_holder[0]
        return sbp.BoundBuildPreparation(
            sbp._bytes(inputs["authorization"]["bound"]),
            build_plan,
            materialized_source,
        )

    def _stage_assignment(_inputs: Mapping[str, Any]) -> dict[str, Any]:
        current = owner.driver.materialize_actor(
            ud.DriverOutcome(
                "intent_recorded",
                ("revalidate selected source build",),
                selected.transition_id,
                selected.selection.to_dict(),
            )
        )
        if current.to_dict() != selected.to_dict():
            raise sbe.SourceBuildExecutionRefused("selected build work is no longer current")
        current_holder.append(current)
        return _plain(current.to_dict())

    def _stage_planner(inputs: Mapping[str, Any]) -> dict[str, Any]:
        cur = _resolve_current(inputs)
        try:
            planned = run_actor_planner_stage(
                owner.actor_consumer,
                cur.actor_request,
                stage_plan_digest=cur.stage_plan_digest,
            )
        except ap.PreparationDenied as exc:
            if exc.denial_class == "terminal":
                owner.settle_selected(
                    cur,
                    outcome="failed",
                    denial={"class": "terminal", "reason": str(exc)},
                )
            raise
        if planned["status"] != "proposed":
            if settle and controller.unified_driver_children(cur.transition_id):
                owner.settle_selected(cur, outcome="failed")
            raise sbe.SourceBuildExecutionRefused(
                f"build actor produced no accepted advice: {planned['status']}"
            )
        return planned

    def _stage_critic(inputs: Mapping[str, Any]) -> dict[str, Any]:
        cur = _resolve_current(inputs)
        try:
            reviewed = run_actor_critic_stage(
                owner.actor_consumer,
                cur.actor_request,
                stage_plan_digest=cur.stage_plan_digest,
                planner_stage=inputs["planner"],
            )
        except ap.PreparationDenied as exc:
            if exc.denial_class == "terminal":
                owner.settle_selected(
                    cur,
                    outcome="failed",
                    denial={"class": "terminal", "reason": str(exc)},
                )
            raise
        if reviewed["status"] != "proposed":
            if settle and controller.unified_driver_children(cur.transition_id):
                owner.settle_selected(
                    cur,
                    outcome="invalid" if reviewed["status"] == "refused" else "failed",
                )
            raise sbe.SourceBuildExecutionRefused(
                f"build actor produced no accepted advice: {reviewed['status']}"
            )
        return reviewed

    def _stage_authorization(inputs: Mapping[str, Any]) -> dict[str, Any]:
        cur = _resolve_current(inputs)
        result = preparation_result_from_dict(inputs["critic"])
        bound = sbp.bind_build_preparation(
            selected_actor_work=cur,
            preparation_result=result,
            resolved_campaign=owner.driver.resolved,
            source_commit=source_commit,
            build_plan=build_plan,
            source_worktree=source_worktree,
            materialized_source=materialized_source,
        )
        bound_holder.append(bound)
        return {"bound_digest": bound.digest, "bound": _plain(bound.to_dict())}

    def _stage_build(inputs: Mapping[str, Any]) -> dict[str, Any]:
        cur = _resolve_current(inputs)
        bound = _resolve_bound(inputs)
        try:
            enrollment = owner.build_executor.execute(
                bound,
                source_worktree=source_worktree,
                candidate_id=candidate_id,
                output_binary=output_binary,
                toolchain=toolchain,
                libraries=libraries,
                linkage_sha256=linkage_sha256,
                log_path=log_path,
                configure_timeout_s=configure_timeout_s,
                build_timeout_s=build_timeout_s,
                env=env,
                sandbox_cgroup_root=sandbox_cgroup_root,
                production_trees=production_trees,
            )
        except sbe.SourceBuildExecutionRefused:
            if settle:
                owner.settle_selected(cur, outcome="failed")
            raise
        if settle:
            owner.settle_selected(cur, outcome="prerequisite", enrollment=enrollment)
        return _plain(enrollment)

    stage_fns: dict[str, sr.StageFn] = {
        "assignment": _stage_assignment,
        "planner": _stage_planner,
        "critic": _stage_critic,
        "authorization": _stage_authorization,
        "build": _stage_build,
    }
    recovery_fns: Mapping[str, sr.RecoveryFn] | None = None
    if recover:
        recovery_fns = {
            "assignment": lambda inputs, _intent: _stage_assignment(inputs),
            "planner": lambda inputs, _intent: _reconcile_actor_role_intent(
                controller, selected.transition_id, "planner", lambda: _stage_planner(inputs)
            ),
            "critic": lambda inputs, _intent: _reconcile_actor_role_intent(
                controller, selected.transition_id, "critic", lambda: _stage_critic(inputs)
            ),
            "authorization": lambda inputs, _intent: _stage_authorization(inputs),
            "build": lambda inputs, _intent: _reconcile_build_stage_intent(
                owner,
                _resolve_current(inputs),
                _resolve_bound(inputs),
                source_worktree=source_worktree,
                candidate_id=candidate_id,
                output_binary=output_binary,
                toolchain=toolchain,
                libraries=libraries,
                linkage_sha256=linkage_sha256,
                log_path=log_path,
                configure_timeout_s=configure_timeout_s,
                build_timeout_s=build_timeout_s,
                env=env,
                sandbox_cgroup_root=sandbox_cgroup_root,
                production_trees=production_trees,
                settle=settle,
            ),
        }

    run_outcome = runner.run(
        selected.transition_id,
        stage_fns,
        seed=seed,
        recovery_fns=recovery_fns,
    )
    owner._last_stage_outcome = run_outcome
    if run_outcome.status == "stopped":
        raise StageStopLatched(run_outcome)
    return ud._freeze(run_outcome.outputs["build"])


# ---------------------------------------------------------------------------
# Full 9-stage campaign iteration controller over real live executors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KdaVerification:
    """Trusted judge setup with an ID that binds its candidate and inputs."""

    verification_id: str
    dtype: str
    verify: Callable[[], bool]
    settle_seconds: float | None = None

    @classmethod
    def isolated(
        cls, verification_id: str, candidate: str | Path, reference: kda.Reference,
        public_shapes: Sequence[kda.Shape], holdout_shapes: Sequence[kda.Shape],
        dtype: str, *, timeout: float = 5.0,
    ) -> KdaVerification:
        return cls(verification_id, dtype, lambda: kda.evaluate_candidate_isolated(
            candidate, reference, public_shapes, holdout_shapes, dtype, timeout=timeout,
        ))

    @classmethod
    def graph_replay(
        cls, verification_id: str, graph: kda.ReplayGraph,
        base: Sequence[kda.Scalar], perturbed: Sequence[kda.Scalar],
        reference: Callable[[Sequence[kda.Scalar]], Sequence[kda.Scalar]],
        dtype: str, *, settle_seconds: float = 5.0,
    ) -> KdaVerification:
        return cls(verification_id, dtype, lambda: kda.verify_perturbed_replay(
            graph, base, perturbed, reference, dtype,
        ), settle_seconds)


@dataclass(frozen=True)
class CampaignVerificationTurn:
    """Campaign judge and accounting inputs supplied by the verification owner.

    The caller owns the run ledger and supplies measured speedup evidence and
    previously verified Git ancestry. Change the verification ID when changing
    the candidate, reference, or verification inputs.
    """

    judge: KdaVerification
    forum: agentv.RunScopedForum
    ledger: agentv.GpuCreditLedger
    worker_id: str
    hypothesis_key: str
    parents: Mapping[str, str | None]
    verified_speedups: Mapping[str, int | float | str | Decimal]
    speedup_ratio: float
    verification_cost: int | float | str | Decimal
    queue_depth: int = 0

    def _correctness(self, original: sr.StageFn, inputs: Mapping[str, Any]) -> dict[str, Any]:
        rtol, atol = kda.DTYPE_TOLERANCES[self.judge.dtype]
        sha = self.forum.commit_sha
        speedups = dict(self.verified_speedups)
        speedup = Decimal(str(self.speedup_ratio))
        rewards = agentv.compute_lineage_rewards(dict(self.parents), {**speedups, sha: speedup})
        debit = self.ledger.run_verification(
            self.verification_cost, verification_queue_depth=self.queue_depth,
        )
        seconds = self.judge.settle_seconds
        settled = None if seconds is None else kda.thermal_settle(seconds)
        passed = self.judge.verify()
        witness = original(inputs) if passed else {"witness_status": "fail"}
        post = self.forum.post(
            worker_id=self.worker_id,
            hypothesis_key=self.hypothesis_key,
            status="passed" if passed else "failed",
            speedup_ratio=self.speedup_ratio if passed else 0,
            parent_sha=self.parents[sha],
        )
        return {
            **witness,
            "campaign_verification": {
                "passed": passed,
                "dtype": self.judge.dtype,
                "rtol": rtol,
                "atol": atol,
                "thermal_settle_s": settled,
                "verification_debit": str(debit),
                "lineage_rewards": {commit: str(reward) for commit, reward in rewards.items()}
                if passed else {},
                "forum_post": post,
            },
        }


def _after_campaign_verification(execute: Callable[..., Any]) -> Callable[..., Any]:
    def guarded(inputs: Mapping[str, Any], *args: Any) -> Any:
        if not inputs["correctness"]["campaign_verification"]["passed"]:
            return {"status": "skipped", "reason": "candidate failed campaign verification"}
        return execute(inputs, *args)

    return guarded


@dataclass(frozen=True)
class LiveStageExecutors:
    """Explicit wiring of the nine canonical stages to real live executors & recovery owners."""

    assignment: sr.StageFn
    planner: sr.StageFn
    critic: sr.StageFn
    authorization: sr.StageFn
    build: sr.StageFn
    correctness: sr.StageFn
    attribution: sr.StageFn
    runner: sr.StageFn
    classification: sr.StageFn
    recovery: Mapping[str, sr.RecoveryFn] | None = None

    def stage_map(self) -> dict[str, sr.StageFn]:
        return {
            "assignment": self.assignment,
            "planner": self.planner,
            "critic": self.critic,
            "authorization": self.authorization,
            "build": self.build,
            "correctness": self.correctness,
            "attribution": self.attribution,
            "runner": self.runner,
            "classification": self.classification,
        }


class LiveCampaignStageController:
    """Controller-bound 9-stage runner over real live executors and recovery authorities.

    Persists content-addressed receipts under ``<controller.store>/stage-receipts``,
    honors the file-backed stop latch at ``<controller.store>/stage-stop.json`` at every
    stage boundary, fences interrupted intents until reconciled through native recovery
    authorities, and executes versioned ``carry_forward`` graph upgrades without copying
    raw state or weakening deployment identity.
    """

    def __init__(
        self,
        *,
        controller: Any,
        driver: Any | None = None,
        graph_version: int = DEFAULT_GRAPH_VERSION,
        stages: tuple[str, ...] = FULL_CAMPAIGN_STAGES,
    ) -> None:
        self.controller = controller
        self.driver = driver
        self.store = runtime_stage_store(controller)
        self.latch = runtime_stop_latch(controller, driver)
        self.deployment_identity = runtime_deployment_identity(controller)
        self.graph = sr.StageGraph(
            version=graph_version,
            deployment_identity=self.deployment_identity,
            stages=stages,
        )
        self.stage_runner = sr.StageRunner(self.store, self.graph, self.latch)

    def run_iteration(
        self,
        iteration: str,
        executors: LiveStageExecutors | Mapping[str, sr.StageFn],
        *,
        seed: Mapping[str, Any] | None = None,
        recover: bool = False,
        recovery_fns: Mapping[str, sr.RecoveryFn] | None = None,
        verification_turn: CampaignVerificationTurn | None = None,
    ) -> sr.IterationOutcome:
        """Execute or resume one iteration on the current versioned stage graph."""
        if isinstance(executors, LiveStageExecutors):
            stage_map = executors.stage_map()
            effective_recovery = (
                recovery_fns if recovery_fns is not None
                else (executors.recovery if recover else None)
            )
        else:
            stage_map = dict(executors)
            effective_recovery = recovery_fns if recover else None
        if verification_turn is not None:
            turn = verification_turn
            if "correctness" not in self.graph.stages:
                raise ValueError("campaign verification requires a correctness stage")
            if turn.forum.campaign_id != self.controller.resolved.campaign_id:
                raise ValueError("verification forum belongs to a different campaign")
            if turn.judge.dtype not in kda.DTYPE_TOLERANCES:
                raise ValueError("unsupported judge dtype")
            if not turn.judge.verification_id:
                raise ValueError("verification configuration ID is required")
            seed = {**(seed or {}), "campaign_verification": {
                "configuration": turn.judge.verification_id,
                "dtype": turn.judge.dtype,
                "settle_seconds": turn.judge.settle_seconds,
                "hypothesis": turn.forum.replay_id(turn.hypothesis_key),
                "worker": turn.worker_id,
                "cost": str(turn.verification_cost),
                "queue_depth": turn.queue_depth,
                "parents": dict(turn.parents),
                "verified_speedups": {sha: str(value) for sha, value in turn.verified_speedups.items()},
                "speedup_ratio": turn.speedup_ratio,
            }}
            correctness = stage_map["correctness"]
            stage_map["correctness"] = lambda inputs: turn._correctness(correctness, inputs)
            effective_recovery = dict(effective_recovery or {})
            # An interrupted verification may have already spent credits or posted.
            effective_recovery.pop("correctness", None)
            downstream = self.graph.stages[self.graph.stages.index("correctness") + 1:]
            for stage in downstream:
                if stage in stage_map:
                    stage_map[stage] = _after_campaign_verification(stage_map[stage])
                if stage in effective_recovery:
                    effective_recovery[stage] = _after_campaign_verification(effective_recovery[stage])
        return self.stage_runner.run(
            iteration,
            stage_map,
            seed=seed,
            recovery_fns=effective_recovery,
        )

    def upgrade_graph(
        self,
        *,
        new_version: int,
        iteration: str,
        carry_stages: Sequence[str],
        reason: str,
        new_stages: tuple[str, ...] | None = None,
        deployment_identity: str | None = None,
    ) -> tuple["LiveCampaignStageController", str]:
        """Advance to a strictly newer graph version with a versioned carry-forward receipt."""
        target_identity = (
            self.deployment_identity if deployment_identity is None else deployment_identity
        )
        target_stages = self.graph.stages if new_stages is None else new_stages
        new_graph = sr.StageGraph(
            version=new_version,
            deployment_identity=target_identity,
            stages=target_stages,
        )
        carry_name = sr.carry_forward(
            self.store,
            old=self.graph,
            new=new_graph,
            iteration=iteration,
            stages=carry_stages,
            reason=reason,
        )
        upgraded = LiveCampaignStageController(
            controller=self.controller,
            driver=self.driver,
            graph_version=new_version,
            stages=target_stages,
        )
        return upgraded, carry_name


__all__ = [
    "ASSIGNMENT_SCHEMA",
    "CLASSIFICATION_SCHEMA",
    "CampaignVerificationTurn",
    "DEFAULT_GRAPH_VERSION",
    "FULL_CAMPAIGN_STAGES",
    "KdaVerification",
    "LiveCampaignStageController",
    "LiveStageExecutors",
    "PLANNER_STAGE_SCHEMA",
    "ReplayedStageReceipt",
    "SOURCE_BUILD_STAGES",
    "StageStopLatched",
    "WORK_KIND_STAGES",
    "dispatch_through_stage_runner",
    "execute_source_build_through_stage_runner",
    "preparation_result_from_dict",
    "run_actor_critic_stage",
    "run_actor_planner_stage",
    "runtime_deployment_identity",
    "runtime_stage_store",
    "runtime_stop_latch",
    "stage_runner_for_work_kind",
]
