#!/usr/bin/env python3
"""Candidate-only AutoKernel discovery controller.

The controller deliberately owns only the state machine.  Existing campaign
code owns source mutation, isolated worktrees, build, resource claims, source
proof, dispatch attribution, screening, cleanup, and frozen-tree proof.  This
module never accepts a command from a planner and never turns a screen into a
promotion.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import sqlite3
import math
import os
from pathlib import Path, PurePosixPath
import re
import statistics
import stat
import tempfile
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

from .. import hypothesis_portfolio, journal, schemas, source_candidate
from scripts.kernel_rnd import c6_reward_integrity
from ..evaluator import integrity, hawkeye_measurement
from ..execution import physical_bounds
from . import (claude_fable5_critic_actor, codex_container_actor,
               discovery_telemetry, do_not_repeat, hypotheses)
from . import experiments, gate_parameters, gpu_source_evidence, gpu_source_proofs
from . import admissibility_policy
# CH-2 champion seeding. `discovery_deployment` is imported under an alias because the
# controller must not shadow the local name `deployment` used for iteration payloads.
from . import champion, champion_seed
from . import discovery_deployment as deployment_module

from . import _benchmark_bridge

_LAZY_BENCHMARK = ('autokernel_progression', 'gpu_discovery')


def __getattr__(name: str):
    return _benchmark_bridge.resolve(globals(), name, _LAZY_BENCHMARK)

SCHEMA = "epyc.autokernel.discovery_controller.v5"
ROSTER_SCHEMA = "epyc.autokernel.discovery_roster.v3"
AUTHORITY = "nonpromotable_candidate_only_discovery"

#: Row statuses that mean "the actor's AUTHORED OUTPUT was rejected, and here is why".
#: These are fed back to the planner as `prior_authoring_refusals` so it can correct
#: the next diff instead of re-deriving the same rejected one.
#:
#: This set previously contained only `planner_refused`, which is written almost
#: never: across campaigns v28-v34 the real tally was `authoring_refused` 22 vs
#: `planner_refused` 1. So 22 of 23 authoring failures produced NO feedback, and the
#: planner re-proposed rejected work blind. Measured consequence, v33 turns 2 and 3:
#: two different diffs, byte-identical refusal
#: ("committed diff in 'ggml/src/ggml-cuda/vecdotq.cuh' derives undeclared symbols"),
#: on the same hypothesis, which then hit the 3-strike bounded_authoring_skip and
#: retired the hypothesis for the campaign without ever testing it.
#:
#: Kept deliberately to AUTHORING refusals. Screen/correctness outcomes are results,
#: not authoring defects, and reach the planner through `prior_results`.
AUTHORING_REFUSAL_STATUSES = frozenset({
    "planner_refused",
    "authoring_refused",
    "authorization_refused",
    "planner_contract_refused",
    "candidate_semantic_repeat_refused",
    "portfolio_dnr_refused",
})
#: Strikes before a hypothesis is skipped for the campaign. AK-VIS-2 splits what used
#: to be one budget: a malformed/rejected diff is an authoring failure, while a critic
#: REVISION is ordinary iteration and gets its own larger allowance. Both remain
#: `scientific_terminal: false` -- a skip is campaign-scoped, never a retirement.
AUTHORING_FAILURE_BUDGET = 3
CRITIC_REVISION_BUDGET = 6

#: The dashboard-visible telemetry event for an authoring refusal. Distinct from
#: `planner_refused`, which specifically means the actor's OUTPUT was refused at
#: contract time (returncode 0, exact typed result); an authoring refusal happens
#: later, when the committed diff fails a source guard. Emitting them under one name
#: would break the dashboard's exact-shape check for `planner_refused`.
AUTHORING_REFUSAL_TELEMETRY_EVENT = "planner_authoring_refused"
HASH = __import__("re").compile(r"^[0-9a-f]{64}$")
PORTFOLIO_DNR_CHECK_SCHEMA = "epyc.autokernel.portfolio_exact_dnr_check.v1"
SOL = {"provider": "codex", "model": "gpt-5.6-sol", "effort": "high", "role": "planner"}
FABLE5_CRITIC = {"provider": "claude", "model": "claude-fable-5", "effort": "high", "role": "critic"}


class DiscoveryControllerError(RuntimeError):
    pass


# AK-ADM-1: the six planner-memory limitations enforced as typed policy before
# any model judgment.  A violation is refused here; the critic never sees it.
PRE_MODEL_ADMISSIBILITY_POLICIES = frozenset({
    "ak-admit-exact-kernel-instantiation-v1",
    "ak-admit-command-phase-consistency-v1",
    "ak-admit-static-tool-execution-v1",
    "ak-admit-q4k-mmq-baseline-correctness-v1",
    "ak-admit-q8-native-source-premise-v1",
    "ak-trigger-iq-serving-residency-v1",
})
assert PRE_MODEL_ADMISSIBILITY_POLICIES == admissibility_policy.POLICY_IDS


class AdmissibilityRefused(DiscoveryControllerError):
    """Typed pre-model refusal; carries the policy rows that refused."""

    def __init__(self, refusals: Sequence[admissibility_policy.Refusal]) -> None:
        self.refusals = tuple(refusals)
        super().__init__("admissibility policy refused candidate before model judgment: "
                         + "; ".join(f"{r.policy_id}: {r.reason}" for r in self.refusals))


def enforce_admissibility_before_model_judgment(
        candidate: "PlannedCandidate", *, context: Mapping[str, Any],
        require_manifest: bool) -> admissibility_policy.PolicyManifest | None:
    """Refuse a candidate that violates the bound admissibility manifest."""
    planner_context = context.get("planner_context")
    body = planner_context.get("admissibility_policies") if isinstance(planner_context, Mapping) else None
    if body is None:
        if require_manifest:
            raise DiscoveryControllerError(
                "planner context lacks the bound admissibility policy manifest")
        return None
    try:
        manifest = admissibility_policy.validate(body)
    except admissibility_policy.AdmissibilityError as exc:
        raise DiscoveryControllerError(str(exc)) from exc
    if planner_context.get("admissibility_policy_sha256") != manifest.sha256:
        raise DiscoveryControllerError("admissibility_policy_sha256 does not bind the manifest")
    intent = candidate.experiment_intent
    manifest_row = candidate.source_manifest
    refusals = admissibility_policy.enforce(
        manifest, hypothesis_id=candidate.hypothesis_id, statement=candidate.statement,
        proposal=candidate.proposal,
        target_symbol=None if intent is None else intent.target_symbol,
        declared_files=manifest_row.declared_files, patch_text=manifest_row.patch_text)
    if refusals:
        raise AdmissibilityRefused(refusals)
    return manifest


class PlannerOutputRefusal(DiscoveryControllerError):
    """A safe, bounded refusal of a completed planner's authored artifacts.

    This type is deliberately narrower than ``DiscoveryControllerError``.  It
    may be raised only after the Sol process returned successfully and while
    validating files in its disposable workspace.  Runtime, authentication,
    containment, and later source/build failures must retain their native
    exception types.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        # Telemetry is observational.  A telemetry failure must never replace
        # the already-derived, controller-owned planner refusal.
        self.telemetry_status = "not_attempted"
        self.telemetry_failure: dict[str, str] | None = None

    def note_telemetry_failure(self, exc: Exception) -> None:
        self.telemetry_status = "emit_failed"
        self.telemetry_failure = {
            "type": type(exc).__name__,
            "message_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
        }


class PlannerProviderTransient(PlannerOutputRefusal):
    """A retryable provider/API interruption before candidate validation."""


class PlannerActorLaunchFailure(DiscoveryControllerError):
    """The planner actor container could not start; terminal, never retried."""


class GovernedStageRefusal(DiscoveryControllerError):
    stage = ""
    disposition = ""
    scientific_budget_spent = False

    def __init__(self, message: str, *, receipt_path: str,
                 receipt_sha256: str) -> None:
        super().__init__(message)
        if (not isinstance(receipt_path, str) or not receipt_path
                or not isinstance(receipt_sha256, str)
                or not HASH.fullmatch(receipt_sha256)):
            raise DiscoveryControllerError(
                "governed stage refusal lacks a sealed receipt")
        self.receipt_path = receipt_path
        self.receipt_sha256 = receipt_sha256


class SourceApplyRefusal(GovernedStageRefusal):
    stage = "source_apply"
    disposition = "authoring_refused"


class CompileRefusal(GovernedStageRefusal):
    stage = "compile"
    disposition = "authoring_refused"


class CorrectnessRefusal(GovernedStageRefusal):
    stage = "correctness"
    disposition = "correctness_falsified"


class C6SplitPolicyCorrectnessRefusal(CorrectnessRefusal):
    """Native C6 split policy refused this candidate (sealed c6-refusal.json).

    A per-candidate correctness verdict: recorded as that candidate's
    terminal like any CorrectnessRefusal; the controller continues.
    """


class TimedOutputCorrectnessRefusal(CorrectnessRefusal):
    """A measured same-input candidate divergence; science was consumed."""

    scientific_budget_spent = True

    def __init__(self, message: str, *, receipt_path: str,
                 receipt_sha256: str, result_sha256: str,
                 operation_key: str) -> None:
        super().__init__(message, receipt_path=receipt_path,
                         receipt_sha256=receipt_sha256)
        if not isinstance(result_sha256, str) or not HASH.fullmatch(result_sha256):
            raise DiscoveryControllerError(
                "timed-output correctness refusal lacks its native result hash")
        self.result_sha256 = result_sha256
        if (not isinstance(operation_key, str)
                or not HASH.fullmatch(operation_key)):
            raise DiscoveryControllerError(
                "timed-output correctness refusal lacks its operation identity")
        self.operation_key = operation_key


class DispatchAttributionRefusal(GovernedStageRefusal):
    stage = "dispatch_attribution"
    disposition = "attribution_route_falsified"


class MeasurementOutputRefusal(GovernedStageRefusal):
    stage = "measurement_output"
    disposition = "measurement_output_refused"


class PrecomputeScreenRefusal(DiscoveryControllerError):
    """Typed adapter refusal proving that no governed operation was started."""


class C6OperatorUnsupportedRefusal(PrecomputeScreenRefusal):
    """The operator has no reviewed native C6 harness and cannot be screened."""


class PostBuildEvidencePlanRefusal(PrecomputeScreenRefusal):
    """A completed build was refused before claim/proof/runner execution.

    The builder's exact terminal remains reusable by its sealed build key; the
    controller may durably classify this screen without treating the operation
    as an ambiguous GPU run.
    """


class ResumableScreenInterruption(DiscoveryControllerError):
    """A pre-run transport failure after durable proof was checkpointed.

    The current candidate and its scientific proof remain inflight.  The
    controller pauses without consuming an iteration so a corrected/reloaded
    runner can resume at the first incomplete stage.
    """


class ScreenInfrastructureAmbiguity(DiscoveryControllerError):
    """A sealed per-arm integrity failure requiring a fresh operation epoch."""

    def __init__(self, message: str, *, receipt_path: str,
                 receipt_sha256: str, operation_key: str) -> None:
        super().__init__(message)
        if (not isinstance(receipt_path, str) or not receipt_path
                or not isinstance(receipt_sha256, str)
                or not HASH.fullmatch(receipt_sha256)
                or not isinstance(operation_key, str)
                or not HASH.fullmatch(operation_key)):
            raise DiscoveryControllerError(
                "screen infrastructure ambiguity lacks sealed authority")
        self.receipt_path = receipt_path
        self.receipt_sha256 = receipt_sha256
        self.operation_key = operation_key


class ResourceWait(DiscoveryControllerError):
    """A durable pre-executor refusal caused only by resource contention."""

    def __init__(self, message: str, *, receipt: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.receipt = dict(receipt)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canon(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha(value: object) -> str:
    return hashlib.sha256(_canon(value)).hexdigest()


def _emit_observational_telemetry(
        telemetry: discovery_telemetry.DiscoveryTelemetry | None,
        *args: Any, failure_sink: list[dict[str, str]] | None = None,
        **kwargs: Any) -> Exception | None:
    """Emit dashboard telemetry without granting it controller authority.

    The durable state machine and actor result remain primary.  Returning the
    telemetry exception lets a typed primary refusal record the visibility
    degradation without allowing it to replace that refusal.
    """
    if telemetry is None:
        return None
    try:
        telemetry.emit(*args, **kwargs)
    except Exception as exc:
        if failure_sink is not None:
            failure_sink.append({
                "event": str(args[1]) if len(args) > 1 else "unknown",
                "operation_key": str(kwargs.get("operation_key", "")),
                "error_type": type(exc).__name__,
                "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            })
        return exc
    return None


def _validated_resource_wait(exc: ResourceWait, operation_key: str) -> dict[str, Any]:
    receipt = dict(exc.receipt)
    required = {
        "admitted": False,
        "phase": "pre_executor_reservation",
        "operation_key": operation_key,
        "promotion_claim": False,
    }
    if any(receipt.get(key) != value for key, value in required.items()):
        raise DiscoveryControllerError("resource wait does not bind the pre-executor operation")
    path = Path(str(receipt.get("stage_receipt_path", "")))
    expected = receipt.get("stage_receipt_sha256")
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.parent.name != "resource-waits"
            or path.parent.parent.name != operation_key
            or not isinstance(expected, str) or not HASH.fullmatch(expected)):
        raise DiscoveryControllerError("resource wait lacks its durable stage receipt")
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags)
        try:
            before = os.fstat(descriptor)
            if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                    or before.st_nlink != 1 or before.st_mode & 0o022):
                raise DiscoveryControllerError(
                    "resource wait stage receipt has unsafe file authority")
            with os.fdopen(descriptor, "rb") as handle:
                raw = handle.read()
                after = os.fstat(handle.fileno())
            if ((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_nlink)
                    != (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_nlink)):
                raise DiscoveryControllerError("resource wait stage receipt changed while read")
        except BaseException:
            try:
                os.close(descriptor)
            except OSError:
                pass
            raise
        if hashlib.sha256(raw).hexdigest() != expected:
            raise DiscoveryControllerError("resource wait stage receipt hash changed")
        stage = json.loads(raw.decode("utf-8", "strict"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DiscoveryControllerError("resource wait stage receipt is unreadable") from error
    stage_required = {
        "schema": "epyc.autokernel.gpu_source_resource_wait.v1",
        "authority": AUTHORITY,
        "promotion_claim": False,
        "operation_key": operation_key,
        "gpu_executor_started": False,
        "proof_root_created": False,
        "runner_plan_created": False,
        "runner_output_created": False,
    }
    if (not isinstance(stage, Mapping)
            or any(stage.get(key) != value for key, value in stage_required.items())
            or stage.get("contention") != {
                key: value for key, value in receipt.items()
                if key not in {"stage_receipt_path", "stage_receipt_sha256"}}
            or stage.get("receipt_sha256") != _sha({
                key: value for key, value in stage.items() if key != "receipt_sha256"})):
        raise DiscoveryControllerError("resource wait stage receipt is not a sealed pre-executor proof")
    return receipt


def _require_safe_resource_wait_recovery(screener: Screener,
                                         inflight: Mapping[str, Any]) -> None:
    reconcile = getattr(screener, "reconcile", None)
    if not callable(reconcile):
        raise DiscoveryControllerError("resource wait lacks reconciliation authority")
    recovery = reconcile(inflight)
    if not isinstance(recovery, Recovery) or recovery.status != "safe_to_start":
        raise DiscoveryControllerError(
            "resource wait conflicts with current operation artifacts")


def _atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sealed_roster() -> dict[str, Any]:
    return {"schema": ROSTER_SCHEMA, "members": [SOL, FABLE5_CRITIC], "claude_members": 1, "member_count": 2}


def _require_roster(value: Mapping[str, Any]) -> None:
    if dict(value) != sealed_roster():
        raise DiscoveryControllerError("runtime roster is not exact Sol planner + Claude Fable 5 critic")

def _require_runtime(value: Mapping[str, Any]) -> None:
    required={"kind","docker_path","docker_sha256","image_id","codex_native_sha256","code_mode_host_sha256","ca_certificate_sha256","writable_host_binds","host_network_mode"}
    if set(value) != required or value.get("kind")!="docker_workspace_bind_only" or value.get("host_network_mode")!="docker_bridge" or value.get("writable_host_binds") != ["/workspace"] or not all(isinstance(value.get(k),str) and value[k] for k in required-{"writable_host_binds"}):
        raise DiscoveryControllerError("Codex runtime attestation is incomplete or unsealed")


def _require_claude_runtime(value: Mapping[str, Any]) -> None:
    """Require a non-secret, byte-bound Fable 5 CLI runtime receipt."""
    required = {"kind", "provider", "model", "effort", "wrapper_path",
                "wrapper_sha256", "argv_policy_sha256", "auth_staging_policy"}
    if (set(value) != required
            or value.get("kind") != "claude_cli_structured_critic"
            or value.get("provider") != FABLE5_CRITIC["provider"]
            or value.get("model") != FABLE5_CRITIC["model"]
            or value.get("effort") != FABLE5_CRITIC["effort"]
            or value.get("auth_staging_policy")
            != claude_fable5_critic_actor.AUTH_STAGING_POLICY
            or not all(isinstance(value.get(key), str) and value[key]
                       for key in required - {"auth_staging_policy"})):
        raise DiscoveryControllerError("Claude critic runtime attestation is incomplete or unsealed")


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise DiscoveryControllerError(f"{label} must be non-empty text")
    return value.strip()


@dataclass(frozen=True)
class AuthoringAssignment:
    """Controller-owned identity tuple; the actor may fill content, not authority."""
    campaign_id: str
    proposal_id: str
    candidate_id: str
    production_base_commit: str
    instrument_commit: str
    portfolio_binding: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if (not self.campaign_id.startswith("ak-") or not self.proposal_id.startswith("akp-")
                or not self.candidate_id.startswith("akc-")
                or not all(isinstance(value, str) and len(value) == 40
                           and all(ch in "0123456789abcdef" for ch in value)
                           for value in (self.production_base_commit, self.instrument_commit))):
            raise DiscoveryControllerError("invalid controller-owned authoring identity")
        if self.portfolio_binding is not None:
            required = {"portfolio_sha256", "record_sha256", "hypothesis_id",
                        "statement", "falsifier", "mechanism_id", "regime",
                        "target_file", "target_symbols", "template_id",
                        "change_class", "decision_policy", "expected_dispatch"}
            value = self.portfolio_binding
            message = "invalid controller-owned portfolio binding"
            if (not isinstance(value, Mapping)
                    or set(value) != required):
                raise DiscoveryControllerError(f"{message}: fields")
            if not HASH.fullmatch(str(value.get("portfolio_sha256"))):
                raise DiscoveryControllerError(f"{message}: portfolio_sha256")
            if not HASH.fullmatch(str(value.get("record_sha256"))):
                raise DiscoveryControllerError(f"{message}: record_sha256")
            if not all(isinstance(value.get(key), str) and value[key]
                       for key in ("hypothesis_id", "statement", "falsifier",
                                   "mechanism_id", "target_file", "template_id", "change_class")):
                raise DiscoveryControllerError(f"{message}: text fields")
            if not isinstance(value.get("regime"), Mapping):
                raise DiscoveryControllerError(f"{message}: regime")
            if (not isinstance(value.get("target_symbols"), (list, tuple))
                    or not value["target_symbols"]
                    or not all(isinstance(item, str) and item for item in value["target_symbols"])):
                raise DiscoveryControllerError(f"{message}: target_symbols")
            if not isinstance(value.get("decision_policy"), Mapping):
                raise DiscoveryControllerError(f"{message}: decision_policy")
            if (not isinstance(value.get("expected_dispatch"), (list, tuple))
                    or not 1 <= len(value["expected_dispatch"]) <= 8
                    or not all(isinstance(row, Mapping)
                               and set(row) == {"route_id", "kernel_name", "calls", "grid",
                                               "workgroup", "lds_bytes"}
                               for row in value["expected_dispatch"])):
                raise DiscoveryControllerError(f"{message}: expected_dispatch")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundedDispatchExpectation:
    """Planner-authored literal geometry; never a regex, argv, or command."""
    route_id: str
    kernel_name: str
    calls: int
    grid: int
    workgroup: int
    lds_bytes: int

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.anchor\.[0-9]+", self.route_id):
            raise DiscoveryControllerError("dispatch route id is not deployed authority")
        # The reviewed profilers report complete demangled HIP symbols: v1 adds
        # ``[clone .kd]`` while v3 emits the native undecorated name.  This is
        # still a literal: the deployment factory escapes it before constructing
        # an evidence matcher.  Punctuation is admitted only on function-shaped
        # names; bare regex-like planner strings remain invalid.
        if (not isinstance(self.kernel_name, str)
                or not 1 <= len(self.kernel_name.encode("utf-8")) <= 2048
                or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in self.kernel_name)
                or (any(ch in self.kernel_name for ch in "*?[]|+\\^$")
                    and "(" not in self.kernel_name)
                or (" " in self.kernel_name and "(" not in self.kernel_name)):
            raise DiscoveryControllerError("dispatch kernel name must be a bounded literal")
        for label, value, maximum in (("calls", self.calls, 10_000_000), ("grid", self.grid, 1 << 31),
                                      ("workgroup", self.workgroup, 4096), ("lds_bytes", self.lds_bytes, 1 << 30)):
            if (isinstance(value, bool) or not isinstance(value, int) or value < 0
                    or value > maximum or (label != "lds_bytes" and value == 0)):
                raise DiscoveryControllerError(f"dispatch {label} is outside reviewed literal bounds")


@dataclass(frozen=True)
class LoadModeRecommendation:
    mode: str
    rationale: str
    example_ids: tuple[str, ...]
    def __post_init__(self) -> None:
        identifier = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
        if (self.mode not in {"cold_overlap", "cold_serialized", "hot_resident"}
                or not isinstance(self.rationale, str) or not self.rationale.strip()
                or len(self.rationale) > 1024 or not isinstance(self.example_ids, tuple)
                or len(self.example_ids) > 8
                or len(set(self.example_ids)) != len(self.example_ids)
                or any(not isinstance(item, str) or not identifier.fullmatch(item)
                       for item in self.example_ids)):
            raise DiscoveryControllerError("load-mode recommendation is malformed or unbounded")
        object.__setattr__(self, "rationale", self.rationale.strip())


@dataclass(frozen=True)
class GpuSourceExperimentIntent:
    """Actor-selected *registry IDs*, never actor-selected commands or regexes."""
    template_id: str
    target_surface: str
    target_symbol: str
    correctness_id: str
    dispatch_id: str
    expected_dispatch: tuple[BoundedDispatchExpectation, ...]
    load_mode_recommendation: LoadModeRecommendation | None = None

    def __post_init__(self) -> None:
        import re
        identifier = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
        for label, value in (("template_id", self.template_id),
                             ("correctness_id", self.correctness_id),
                             ("dispatch_id", self.dispatch_id)):
            if not isinstance(value, str) or not identifier.fullmatch(value):
                raise DiscoveryControllerError(f"experiment intent {label} is not a registry id")
        for label, value in (("target_surface", self.target_surface),
                             ("target_symbol", self.target_symbol)):
            _text(value, f"experiment intent {label}")
        if (not isinstance(self.expected_dispatch, tuple)
                or not 1 <= len(self.expected_dispatch) <= 8
                or not all(isinstance(item, BoundedDispatchExpectation)
                           for item in self.expected_dispatch)
                or len({(item.route_id, item.kernel_name, item.grid,
                         item.workgroup, item.lds_bytes)
                        for item in self.expected_dispatch}) != len(self.expected_dispatch)):
            raise DiscoveryControllerError(
                "experiment intent requires 1..8 distinct bounded literal dispatch expectations")
        if self.load_mode_recommendation is not None and not isinstance(
                self.load_mode_recommendation, LoadModeRecommendation):
            raise DiscoveryControllerError("load-mode recommendation must be typed and immutable")


@dataclass(frozen=True)
class PlannedCandidate:
    hypothesis_id: str
    statement: str
    falsifier: str
    regime: Mapping[str, Any]
    proposal: Mapping[str, Any]
    source_manifest: source_candidate.SourcePatchManifest
    source_manifest_sha256: str
    experiment_intent: GpuSourceExperimentIntent | None = None

    def __post_init__(self) -> None:
        _text(self.hypothesis_id, "hypothesis_id")
        _text(self.statement, "statement")
        _text(self.falsifier, "falsifier")
        if not self.hypothesis_id.startswith("akh-"):
            raise DiscoveryControllerError("hypothesis_id must start akh-")
        if not isinstance(self.regime, Mapping) or not isinstance(self.proposal, Mapping):
            raise DiscoveryControllerError("candidate regime and proposal must be mappings")
        if not isinstance(self.source_manifest, source_candidate.SourcePatchManifest):
            raise DiscoveryControllerError("candidate requires typed SourcePatchManifest")
        if not HASH.fullmatch(self.source_manifest_sha256):
            raise DiscoveryControllerError("source manifest hash is required")
        # Planner-owned effect fields are structurally impossible.
        if any("effect" in str(key).lower() or "result" in str(key).lower() for key in self.proposal):
            raise DiscoveryControllerError("planner proposal may not carry measured result fields")


@dataclass(frozen=True)
class Critique:
    decision: str
    reason: str
    def __post_init__(self) -> None:
        if self.decision not in {"accept", "reject", "revise"}:
            raise DiscoveryControllerError("critic decision must be accept, reject, or revise")
        _text(self.reason, "critic reason")


@dataclass(frozen=True)
class SealedScreen:
    receipt_path: str
    result_sha256: str
    effect_fraction: float
    classification: str
    baseline_sha256: str
    source_proof_sha256: str
    dispatch_proof_sha256: str
    exact_attribution_effect_fraction: float | None = None
    target_runtime_effect_fraction: float | None = None
    candidate_only: bool = True
    promotion_claim: bool = False
    stages: tuple[str, ...] = ("materialized", "built", "correctness", "attribution", "screen")
    # A series is one exact patch measured in one exact frame/baseline.  It is
    # deliberately not a hypothesis id: one scientific question can produce
    # several mutually independent source patches.
    series_key: str | None = None
    component_series_keys: tuple[str, ...] = ()
    # Pooled only by the controller after exact-series verification.  Adapter
    # receipts report their individual measured effect; they cannot nominate.
    series_effect_fraction: float | None = None
    # Ranked per-kernel device-time table, reduced from the rocprofv3 routes this
    # screen already produced.  Carried so the planner and both critic passes can see
    # WHERE the time goes; the profiler ran on every attempt for a month and only its
    # single scalar was ever read.
    hotspots: tuple[Mapping[str, Any], ...] = ()
    # C6 admission authority.  All absent unless the governed GPU screen sealed them.
    build_identity_sha256: str | None = None
    correctness_receipt_sha256: str | None = None
    c6_correctness_receipt_sha256: str | None = None
    c6_correctness_ref: Mapping[str, Any] | None = None
    attribution_receipt_sha256: str | None = None
    graphs_off_receipt_sha256: str | None = None
    graphs_on_receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.classification not in {"candidate", "screened_out", "inconclusive", "failed", "top_k_replicated_candidate", "replicated_but_subadditive"}:
            raise DiscoveryControllerError("unknown screen class")
        if (isinstance(self.effect_fraction, bool)
                or not isinstance(self.effect_fraction, (int, float))
                or not math.isfinite(float(self.effect_fraction))):
            raise DiscoveryControllerError("screen effect must be a finite measured number")
        for label, value in (
                ("exact attribution", self.exact_attribution_effect_fraction),
                ("target runtime", self.target_runtime_effect_fraction)):
            if (value is not None and (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)))):
                raise DiscoveryControllerError(
                    f"{label} effect must be a finite measured number")
        if (self.target_runtime_effect_fraction is not None
                and float(self.effect_fraction)
                != float(self.target_runtime_effect_fraction)):
            raise DiscoveryControllerError(
                "primary screen effect must be the target-runtime effect")
        if not self.candidate_only or self.promotion_claim:
            raise DiscoveryControllerError("discovery screen must remain nonpromotable")
        receipts = (
            self.build_identity_sha256, self.correctness_receipt_sha256,
            self.attribution_receipt_sha256,
            self.graphs_off_receipt_sha256, self.graphs_on_receipt_sha256)
        if any(value is not None for value in receipts):
            if not all(isinstance(value, str) and HASH.fullmatch(value)
                       for value in receipts):
                raise DiscoveryControllerError(
                    "screen replication evidence is incomplete")
        if self.c6_correctness_ref is not None and not isinstance(
                self.c6_correctness_ref, Mapping):
            raise DiscoveryControllerError(
                "screen C6 correctness reference must be typed")
        if tuple(self.stages) not in {
                ("materialized", "built", "correctness", "attribution", "screen"),
                ("materialized", "built", "correctness", "attribution",
                 "measurement_graphs_off_screen",
                 "target_runtime_graphs_on_screen"),
                ("materialized", "built", "correctness", "attribution")}:
            raise DiscoveryControllerError("screen did not prove the required fail-closed stage order")
        for value in (self.result_sha256, self.baseline_sha256, self.source_proof_sha256, self.dispatch_proof_sha256):
            if not HASH.fullmatch(value):
                raise DiscoveryControllerError("sealed result requires evidence hashes")
        if self.series_key is not None and not HASH.fullmatch(self.series_key):
            raise DiscoveryControllerError("screen series key must be a sealed hash")
        # JSON recovery naturally turns a tuple into a list; normalize it at
        # the durable boundary, then keep the in-memory receipt immutable.
        if isinstance(self.component_series_keys, list):
            object.__setattr__(self, "component_series_keys", tuple(self.component_series_keys))
        if not isinstance(self.component_series_keys, tuple) or not all(HASH.fullmatch(value) for value in self.component_series_keys):
            raise DiscoveryControllerError("component series provenance must be sealed hashes")
        if (self.series_effect_fraction is not None
                and (isinstance(self.series_effect_fraction, bool)
                     or not isinstance(self.series_effect_fraction, (int, float))
                     or not math.isfinite(float(self.series_effect_fraction)))):
            raise DiscoveryControllerError("pooled series effect must be finite")


class Planner(Protocol):
    def attest(self) -> Mapping[str, Any]:
        ...
    def plan(self, *, context: Mapping[str, Any], workspace: Path,
             checkpoint_path: Path | None = None) -> PlannedCandidate:
        ...
    def resume_plan(self, *, context: Mapping[str, Any],
                    workspace: Path, checkpoint_path: Path) -> PlannedCandidate:
        ...

class Critic(Protocol):
    def attest(self) -> Mapping[str, Any]:
        ...
    def review(self, candidate: PlannedCandidate, *, context: Mapping[str, Any], workspace: Path) -> Critique:
        ...

class Lease(Protocol):
    def admit(self, candidate: PlannedCandidate, *, operation_key: str) -> Mapping[str, Any]:
        ...
    def resume(self, candidate: PlannedCandidate,
               stale_permit: Mapping[str, Any]) -> Mapping[str, Any]:
        ...

class Screener(Protocol):
    def screen(self, candidate: PlannedCandidate, authorization: hypotheses.ClaimAuthorization, lease: Mapping[str, Any]) -> SealedScreen:
        ...
    def reconcile(self, inflight: Mapping[str, Any]) -> "Recovery":
        ...

@dataclass(frozen=True)
class Recovery:
    status: str
    result: SealedScreen | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"safe_to_start", "sealed_result", "ambiguous"}:
            raise DiscoveryControllerError("unknown recovery status")
        if (self.status == "sealed_result") != isinstance(self.result, SealedScreen):
            raise DiscoveryControllerError("recovery result binding is invalid")


@dataclass(frozen=True)
class ReviewedSourceFile:
    relative_path: str
    sha256: str
    content: bytes

    def __post_init__(self) -> None:
        path = PurePosixPath(self.relative_path)
        if (path.is_absolute() or path.as_posix() != self.relative_path
                or any(part in {"", ".", ".."} for part in path.parts)
                or not HASH.fullmatch(self.sha256)
                or hashlib.sha256(self.content).hexdigest() != self.sha256):
            raise DiscoveryControllerError("reviewed source file identity is malformed")


@dataclass(frozen=True)
class ReviewedSourcePackage:
    instrument_commit: str
    files: tuple[ReviewedSourceFile, ...]
    package_sha256: str

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"[0-9a-f]{40}", self.instrument_commit)
                or not self.files
                or tuple(sorted(item.relative_path for item in self.files)) != tuple(
                    item.relative_path for item in self.files)
                or len({item.relative_path for item in self.files}) != len(self.files)):
            raise DiscoveryControllerError("reviewed source package is malformed")
        body = {"schema": "epyc.autokernel.reviewed_source_package.v1",
                "instrument_commit": self.instrument_commit,
                "files": [{"relative_path": item.relative_path, "sha256": item.sha256,
                           "workspace_path": f"reviewed-source/{item.relative_path}"}
                          for item in self.files]}
        if self.package_sha256 != _sha(body):
            raise DiscoveryControllerError("reviewed source package hash mismatch")

    def manifest(self) -> dict[str, Any]:
        body = {"schema": "epyc.autokernel.reviewed_source_package.v1",
                "instrument_commit": self.instrument_commit,
                "files": [{"relative_path": item.relative_path, "sha256": item.sha256,
                           "workspace_path": f"reviewed-source/{item.relative_path}"}
                          for item in self.files]}
        return {**body, "package_sha256": self.package_sha256}

    def _manifest_bytes(self) -> bytes:
        return json.dumps(self.manifest(), sort_keys=True, indent=2).encode() + b"\n"

    @staticmethod
    def _require_owned_directory(path: Path, label: str) -> None:
        info = path.lstat()
        if (not stat.S_ISDIR(info.st_mode) or path.is_symlink()
                or info.st_uid != os.getuid() or info.st_nlink < 2):
            raise DiscoveryControllerError(f"{label} is not an owned non-symlink directory")

    def revalidate_materialized(self, workspace: Path) -> None:
        self._require_owned_directory(workspace, "actor workspace")
        root = workspace / "reviewed-source"
        self._require_owned_directory(root, "reviewed source root")
        for item in self.files:
            target = root.joinpath(*PurePosixPath(item.relative_path).parts)
            current = root
            for part in PurePosixPath(item.relative_path).parts[:-1]:
                current = current / part
                self._require_owned_directory(current, "reviewed source parent")
            info = target.lstat()
            if (not stat.S_ISREG(info.st_mode) or target.is_symlink()
                    or info.st_uid != os.getuid() or info.st_nlink != 1
                    or hashlib.sha256(target.read_bytes()).hexdigest() != item.sha256):
                raise DiscoveryControllerError("reviewed source bytes changed in actor workspace")
        manifest_path = root / "source-package.json"
        info = manifest_path.lstat()
        if (not stat.S_ISREG(info.st_mode) or manifest_path.is_symlink()
                or info.st_uid != os.getuid() or info.st_nlink != 1
                or manifest_path.read_bytes() != self._manifest_bytes()):
            raise DiscoveryControllerError("reviewed source package manifest changed")

    def materialize(self, workspace: Path) -> Mapping[str, Any]:
        self._require_owned_directory(workspace, "actor workspace")
        root = workspace / "reviewed-source"
        if root.exists() or root.is_symlink():
            raise DiscoveryControllerError("disposable reviewed-source root already exists")
        root.mkdir(mode=0o700)
        for item in self.files:
            target = root.joinpath(*PurePosixPath(item.relative_path).parts)
            target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(item.content)
                handle.flush()
                os.fsync(handle.fileno())
            target.chmod(0o400)
            if (target.is_symlink() or target.stat().st_nlink != 1
                    or hashlib.sha256(target.read_bytes()).hexdigest() != item.sha256):
                raise DiscoveryControllerError("reviewed source materialization changed bytes")
        manifest = self.manifest()
        encoded = self._manifest_bytes()
        manifest_path = root / "source-package.json"
        with manifest_path.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        manifest_path.chmod(0o400)
        self.revalidate_materialized(workspace)
        return manifest

    def critic_context(self, relative_path: str,
                       symbols: Sequence[str]) -> Mapping[str, Any]:
        matches = [item for item in self.files if item.relative_path == relative_path]
        if len(matches) != 1 or not symbols:
            raise DiscoveryControllerError("critic source preimage is outside reviewed package")
        item = matches[0]
        try:
            lines = item.content.decode("utf-8", "strict").splitlines(keepends=True)
        except UnicodeDecodeError as exc:
            raise DiscoveryControllerError("critic source preimage is not UTF-8") from exc
        ranges: list[tuple[int, int]] = []
        for symbol in symbols:
            indexes = [index for index, line in enumerate(lines) if symbol in line]
            if not indexes:
                raise DiscoveryControllerError(
                    f"critic source preimage lacks selected symbol: {symbol}")
            index = indexes[0]
            ranges.append((max(0, index - 24), min(len(lines), index + 25)))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        excerpts = []
        total = 0
        for start, end in merged:
            text = "".join(lines[start:end])
            total += len(text.encode("utf-8"))
            excerpts.append({"line_start": start + 1, "line_end": end,
                             "text": text,
                             "sha256": hashlib.sha256(text.encode()).hexdigest()})
        if total > 65536:
            raise DiscoveryControllerError("critic source preimage excerpt exceeds bound")
        value = {"schema": "epyc.autokernel.critic_source_preimage.v1",
                 "relative_path": relative_path, "source_sha256": item.sha256,
                 "symbols": list(symbols), "excerpts": excerpts}
        return {**value, "context_sha256": _sha(value)}


PLANNER_ACTOR_CHECKPOINT_SCHEMA = "epyc.autokernel.planner_actor_checkpoint.v1"


def _planner_artifact_manifest(workspace: Path) -> dict[str, Any]:
    """Hash every actor-owned artifact outside the immutable source package."""
    root_info = workspace.lstat()
    if (workspace.is_symlink() or not stat.S_ISDIR(root_info.st_mode)
            or root_info.st_uid != os.getuid()):
        raise DiscoveryControllerError("planner workspace is not an owned directory")
    files: list[dict[str, Any]] = []
    directories: list[str] = []
    total = 0
    for path in sorted(workspace.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(workspace)
        if relative.parts[0] == "reviewed-source":
            continue
        info = path.lstat()
        if path.is_symlink() or info.st_uid != os.getuid():
            raise DiscoveryControllerError(
                "planner artifact tree contains a symlink or foreign owner")
        if stat.S_ISDIR(info.st_mode):
            directories.append(relative.as_posix())
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise DiscoveryControllerError(
                "planner artifact tree contains a special file or hardlink")
        raw = path.read_bytes()
        total += len(raw)
        files.append({"path": relative.as_posix(), "size": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest()})
    if len(files) > 32 or len(directories) > 32 or total > 2 * 1024 * 1024:
        raise DiscoveryControllerError("planner artifact tree exceeds its sealed bound")
    return {"directories": directories, "files": files,
            "total_bytes": total}


def _seal_planner_actor_checkpoint(workspace: Path, checkpoint_path: Path, *,
                                   context: Mapping[str, Any],
                                   result: Mapping[str, Any]) -> Mapping[str, Any]:
    path = checkpoint_path
    if path.parent != workspace.parent or path.name != "actor-result.json":
        raise DiscoveryControllerError(
            "planner actor checkpoint is outside its controller operation")
    ReviewedSourcePackage._require_owned_directory(
        path.parent, "planner operation root")
    if path.exists() or path.is_symlink():
        raise DiscoveryControllerError("planner actor checkpoint already exists")
    body = {
        "schema": PLANNER_ACTOR_CHECKPOINT_SCHEMA,
        "context_sha256": _sha(context),
        "assignment_sha256": _sha(context.get("authoring_assignment")),
        "result": dict(result),
        "artifacts": _planner_artifact_manifest(workspace),
    }
    body["receipt_sha256"] = _sha(body)
    _atomic(path, body)
    return body


def _reopen_planner_actor_checkpoint(workspace: Path, checkpoint_path: Path, *,
                                     context: Mapping[str, Any]) -> Mapping[str, Any]:
    path = checkpoint_path
    if path.parent != workspace.parent or path.name != "actor-result.json":
        raise DiscoveryControllerError(
            "planner actor checkpoint is outside its controller operation")
    ReviewedSourcePackage._require_owned_directory(
        path.parent, "planner operation root")
    if not path.exists():
        raise PlannerOutputRefusal(
            "planner invocation stopped without a completed actor artifact checkpoint")
    info = path.lstat()
    if (path.is_symlink() or not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid() or info.st_nlink != 1):
        raise DiscoveryControllerError("planner actor checkpoint file is unsafe")
    checkpoint = _read_object(path, workspace.parent)
    declared = checkpoint.get("receipt_sha256")
    if (checkpoint.get("schema") != PLANNER_ACTOR_CHECKPOINT_SCHEMA
            or not isinstance(declared, str)
            or declared != _sha({key: value for key, value in checkpoint.items()
                                 if key != "receipt_sha256"})
            or checkpoint.get("context_sha256") != _sha(context)
            or checkpoint.get("assignment_sha256") !=
               _sha(context.get("authoring_assignment"))
            or checkpoint.get("artifacts") !=
               _planner_artifact_manifest(workspace)
            or not isinstance(checkpoint.get("result"), Mapping)
            or isinstance(checkpoint["result"].get("returncode"), bool)
            or not isinstance(checkpoint["result"].get("returncode"), int)):
        raise DiscoveryControllerError("planner actor checkpoint identity changed")
    return checkpoint


class CodexPlanner:
    """Concrete Sol actor. It may write only a plan and patch manifest in workspace."""
    def __init__(self, *, wrapper: Path, environment: Mapping[str, str],
                 template_catalog: Mapping[str, Any] | None = None,
                 reviewed_sources: ReviewedSourcePackage | None = None,
                 wrapper_sha256: str | None = None,
                 runtime_identity: Mapping[str, Any] | None = None,
                 actor_launcher_sha256: str | None = None,
                 telemetry: discovery_telemetry.DiscoveryTelemetry | None = None) -> None:
        self.wrapper, self.environment = wrapper, dict(environment)
        self.template_catalog = json.loads(json.dumps(template_catalog or {}, sort_keys=True))
        self.reviewed_sources = reviewed_sources
        self.wrapper_sha256 = wrapper_sha256
        self.runtime_identity = None if runtime_identity is None else dict(runtime_identity)
        self.actor_launcher_sha256 = actor_launcher_sha256
        self.telemetry = telemetry
        self.telemetry_failures: list[dict[str, str]] = []
    def _runtime(self) -> Mapping[str, Any]:
        if self.wrapper_sha256 is not None:
            if self.wrapper.is_symlink() or not self.wrapper.is_file() or hashlib.sha256(self.wrapper.read_bytes()).hexdigest() != self.wrapper_sha256:
                raise DiscoveryControllerError("sealed Codex planner wrapper bytes changed")
        current = codex_container_actor.runtime_identity(self.wrapper)
        if self.runtime_identity is not None and current != self.runtime_identity:
            raise DiscoveryControllerError("sealed Codex planner runtime identity changed")
        if (self.actor_launcher_sha256 is not None
                and hashlib.sha256(Path(codex_container_actor.__file__).resolve().read_bytes()).hexdigest()
                != self.actor_launcher_sha256):
            raise DiscoveryControllerError("sealed Codex planner launcher/argv policy changed")
        return current
    def attest(self) -> Mapping[str, Any]:
        return {**SOL, "runtime": self._runtime()}

    def _planner_catalog(self) -> dict[str, Any]:
        """Return the actor-visible projection of reviewed template authority.

        Candidate dispatch topology is controller-owned evidence authority.  It
        is useful to the critic and evidence reducer, but exposing its literal
        route/count/geometry cells to the planner invites those cells to be
        copied into ``expected_dispatch`` even though that field is deliberately
        the deployed anchor observation.  Preserve only the named authoring
        strategy and make the ownership boundary executable in the prompt.
        """
        catalog = json.loads(json.dumps(self.template_catalog, sort_keys=True))
        for template in catalog.values():
            if not isinstance(template, dict):
                continue
            semantics = template.get("semantics")
            if not isinstance(semantics, dict):
                continue
            variants = semantics.pop("candidate_dispatch_variants", None)
            if variants is None:
                continue
            if (template.get("template_id") != "cuda-fattn-tile-v1"
                    or not isinstance(variants, dict)
                    or set(variants) != {"gqa7_bulk_pairs", "gqa7_scalar_tail"}):
                raise DiscoveryControllerError(
                    "planner template candidate strategy authority is malformed")
            semantics["candidate_dispatch_strategy"] = {
                "strategy_id": "gqa7_pair_tail",
                "selection_authority": "controller_owned",
                "expected_dispatch_source":
                    "controller_owned_portfolio_binding.expected_dispatch",
                "instruction": (
                    "Author the bounded six-head pair plus one-head tail source mechanism. "
                    "Do not emit candidate route IDs, call counts, or geometry; the controller "
                    "derives and validates those after authorization."),
            }
        return catalog

    def plan(self, *, context: Mapping[str, Any], workspace: Path,
             checkpoint_path: Path | None = None) -> PlannedCandidate:
        return self._plan(context=context, workspace=workspace, resume=False,
                          checkpoint_path=checkpoint_path)

    def resume_plan(self, *, context: Mapping[str, Any],
                    workspace: Path, checkpoint_path: Path) -> PlannedCandidate:
        return self._plan(context=context, workspace=workspace, resume=True,
                          checkpoint_path=checkpoint_path)

    def _plan(self, *, context: Mapping[str, Any], workspace: Path,
              resume: bool, checkpoint_path: Path | None) -> PlannedCandidate:
        # The model gets a bounded source/profile brief plus a machine contract;
        # it never receives authority to select a campaign, base, executable,
        # argv, profile parser, or evidence regex.
        if resume and self.reviewed_sources is not None:
            self.reviewed_sources.revalidate_materialized(workspace)
            source_package = self.reviewed_sources.manifest()
        else:
            source_package = (None if self.reviewed_sources is None
                              else self.reviewed_sources.materialize(workspace))
        planner_context = context.get("planner_context")
        if (self.reviewed_sources is None or not isinstance(planner_context, Mapping)
                or planner_context.get("reviewed_source_package_sha256")
                != self.reviewed_sources.package_sha256):
            raise DiscoveryControllerError(
                "planner lacks the exact reviewed source preimage authority")
        contract = {
            "plan_json_keys": ["hypothesis_id", "statement", "falsifier", "regime",
                               "proposal", "source_manifest_path", "experiment_intent"],
            "experiment_intent_keys": ["template_id", "target_surface", "target_symbol",
                                       "correctness_id", "dispatch_id", "expected_dispatch",
                                       "load_mode_recommendation"],
            "admissibility_facts_schema": admissibility_policy.FACTS_SCHEMA,
            "admissibility_rule": (
                "The controller refuses, before any model judgment, a candidate that violates "
                "planner_context.admissibility_policies; put typed facts in "
                "proposal.admissibility_facts."),
            "load_mode_recommendation_keys": ["mode", "rationale", "example_ids"],
            "load_mode_recommendation_semantics": (
                "optional advisory only; it may request safer serialization but cannot author "
                "telemetry, profile facts, bytes, commands, or resource authority"),
            "load_mode_recommendation_modes": ["cold_overlap", "cold_serialized",
                                                "hot_resident"],
            "load_mode_example_ids": sorted({
                str(example.get("id")) for example in
                context.get("admission_policy", {}).get("examples", [])
                if isinstance(example, Mapping) and isinstance(example.get("id"), str)}),
            "expected_dispatch": (
                "array of 1..8 deployed anchor objects copied byte-for-byte from "
                "controller_owned_portfolio_binding.expected_dispatch"),
            "expected_dispatch_rule": (
                "Never substitute predicted candidate subroutes, counts, names, or geometry. "
                "Topology-changing candidate routes are controller-owned and derived only after "
                "the planner's source proposal passes authorization."),
            "expected_dispatch_item_keys": ["route_id", "kernel_name", "calls", "grid", "workgroup", "lds_bytes"],
            "source_manifest_schema": {
                "exact_keys": ["schema", "campaign_id", "proposal_id", "candidate_id",
                    "source_tree", "production_base_commit", "instrument_commit",
                    "change_class", "declared_files", "declared_symbols", "mechanism_id",
                    "patch_sha256", "patch_encoding", "patch_base64"],
                "constants": {"schema": source_candidate.SCHEMA_SOURCE_PATCH,
                              "source_tree": "llama.cpp", "patch_encoding": "base64"},
                "patch_rule": "patch_base64 is strict base64 of a complete UTF-8 unified diff; patch_sha256 hashes the decoded bytes",
                "unified_diff_hunk_rule": (
                    "Every @@ hunk header must contain exact old/new line counts matching its "
                    "body and must end with the reviewed enclosing function symbol from "
                    "declared_symbols for that file. Blank hunk context, a preceding function, "
                    "or a following function is invalid. Before exit, decode patch_base64, "
                    "recount every hunk, and recompute patch_sha256."),
            },
            "isa_schedule_contract": {
                "change_class": "isa_schedule",
                "mechanism_ids": sorted(schemas.GFX90A_ISA_SCHEDULE_MECHANISMS),
                "mechanism_rule": (
                    "For change_class isa_schedule, mechanism_id MUST be exactly one of "
                    "mechanism_ids; any other id is refused."),
                "sub_tier_a": (
                    "Source-level schedule mutation (scheduling intrinsics/attributes in the "
                    "reviewed .cu/.cuh text) carried in the ordinary v1 source-patch.json."),
                "sub_tier_b_hand_asm": (
                    "Hand-retargeted code objects are allowed ONLY after sub-tier (a) has been "
                    "tried and failed on the SAME op (see context.prior_results and "
                    "context.do_not_repeat). Do not open with asm_artifacts."),
                "v2_schema": {
                    "schema": source_candidate.SCHEMA_SOURCE_PATCH_V2,
                    "exact_keys": "the v1 keys plus asm_artifacts (non-empty list)",
                    "asm_artifacts_item_keys": ["name", "sha256", "bytes", "store_path", "provenance"],
                    "provenance_keys": ["retarget_tool_sha", "src_co_sha", "llvm_mc_ver"],
                    "name_rule": f"name stages under {source_candidate.ASM_STAGE_PREFIX!r}",
                    "store_rule": (
                        "Reference an artifact ONLY by its content address already present in the "
                        "strategy store: sha256 = hex digest, store_path = sha256/<that hex>. "
                        "NEVER emit raw bytes, base64 or hex of a code object in any field; extra "
                        "keys are refused. The patch carries only the CMake sha pin and dispatch."),
                    "provenance_rule": (
                        "retarget_tool_sha must equal the git blob sha of "
                        f"{source_candidate.ASM_RETARGET_TOOL_PATH}; do not invent provenance."),
                    "change_class_rule": "asm_artifacts is valid only with change_class isa_schedule",
                },
            },
            "proposal_schema": {
                "exact_keys": ["proposal_id", "change_class", "change"],
                "change_exact_keys": ["files_and_symbols", "estimated_diff_size"],
                "files_and_symbols_rule": "sorted file:symbol declarations exactly equal source manifest declarations",
                "estimated_diff_size_rule": (
                    "integer ceiling for actual changed lines in the decoded unified diff; "
                    "actual changed lines are added lines plus removed lines across every hunk"),
            },
            "proposal_requirements": ["proposal_id matches manifest", "change_class matches manifest",
                                       "change.files_and_symbols exactly matches manifest declarations",
                                       "change.estimated_diff_size is positive and is not less than the decoded patch's actual changed-line count"],
            "forbidden": ["commands", "argv", "environment", "measurement results",
                          "campaign/base/instrument selection", "unbounded source reads"],
        }
        assignment = context.get("authoring_assignment")
        if not isinstance(assignment, Mapping):
            raise DiscoveryControllerError("planner context lacks controller-owned authoring assignment")
        binding = assignment.get("portfolio_binding")
        if binding is not None:
            AuthoringAssignment(**assignment)
            example_file = binding["target_file"]
            example_symbol = binding["target_symbols"][0]
            example_symbols = list(binding["target_symbols"])
            example_hypothesis = binding["hypothesis_id"]
            example_statement = binding["statement"]
            example_falsifier = binding["falsifier"]
            example_regime = binding["regime"]
            example_template = binding["template_id"]
            example_mechanism = binding["mechanism_id"]
            example_change_class = binding["change_class"]
            example_dispatch = list(binding["expected_dispatch"])
        else:
            example_file = "ggml/src/ggml-cuda/example.cu"
            example_symbol = "example_symbol"
            example_symbols = [example_symbol]
            example_hypothesis = "akh-example"
            example_statement = "bounded hypothesis"
            example_falsifier = "an exact non-improvement falsifies it"
            example_regime = {"phase": "decode"}
            example_template = "replace-with-reviewed-id"
            example_mechanism = "bounded-example"
            example_change_class = "dispatcher"
            example_dispatch = [{"kernel_name": "exact rocprof demangled literal",
                                 "route_id": "replace-with-reviewed-id.anchor.0",
                                 "calls": 1, "grid": 64,
                                 "workgroup": 64, "lds_bytes": 0}]
        example_patch = (f"diff --git a/{example_file} b/{example_file}\n"
                         f"--- a/{example_file}\n+++ b/{example_file}\n"
                         f"@@ -1 +1 @@ {example_symbol}()\n-old\n+new\n")
        example = {
            "plan.json": {"hypothesis_id": example_hypothesis,
                "statement": example_statement,
                "falsifier": example_falsifier, "regime": example_regime,
                "proposal": {"proposal_id": assignment["proposal_id"], "change_class": example_change_class,
                    "change": {"files_and_symbols": [
                                   f"{example_file}:{symbol}"
                                   for symbol in example_symbols],
                               "estimated_diff_size": 2}},
                "source_manifest_path": "source-patch.json",
                "experiment_intent": {"template_id": example_template,
                    "target_surface": "gpu_decode", "target_symbol": example_symbol,
                    "correctness_id": "backend-ops-hip-v1",
                    "dispatch_id": "decode-tg128-rocprof-v3",
                    "expected_dispatch": example_dispatch}},
            "source-patch.json": {"schema": source_candidate.SCHEMA_SOURCE_PATCH,
                "campaign_id": assignment["campaign_id"], "proposal_id": assignment["proposal_id"],
                "candidate_id": assignment["candidate_id"], "source_tree": "llama.cpp",
                "production_base_commit": assignment["production_base_commit"],
                "instrument_commit": assignment["instrument_commit"], "change_class": example_change_class,
                "declared_files": [example_file],
                "declared_symbols": {example_file: example_symbols},
                "mechanism_id": example_mechanism,
                "patch_sha256": hashlib.sha256(example_patch.encode()).hexdigest(),
                "patch_encoding": "base64",
                "patch_base64": base64.b64encode(example_patch.encode()).decode("ascii")}}
        # DISCOVERY MODE. With a binding the task is implicit: implement the
        # assigned hypothesis. Without one the planner must CHOOSE the
        # hypothesis too, and saying nothing would leave it inferring the task
        # from a placeholder example — so state it explicitly.
        #
        # Everything this asks for is already in the prompt: `context` carries
        # prior_results (with effect sizes, mechanism ids and target symbols),
        # do_not_repeat, and prior_authoring_refusals; the template catalogue
        # bounds the authorable surface; reviewed_source_package is the code.
        discovery_mode = None if binding is not None else {
            "task": ("No hypothesis is assigned. PROPOSE one and implement it in "
                     "the same turn."),
            "propose_from": [
                "context.kernel_hotspots — WHERE THE DEVICE TIME ACTUALLY GOES on "
                "the tree you are editing, ranked by anchor share, from the most "
                "recent screen that profiled it (rocprofv3 --kernel-trace): per "
                "route, total_duration_ns and calls for both arms. Attack a route "
                "near the top of this table; a mechanism aimed at a route with a "
                "negligible anchor_share_of_device_time cannot move the target "
                "runtime no matter how correct it is",
                "context.prior_results — what has already been measured here, "
                "with its exact effect sizes, mechanism ids and target symbols",
                "context.do_not_repeat — mechanisms already refuted or receipted; "
                "proposing one of these again will be refused",
                "context.prior_authoring_refusals — how previous patches were "
                "rejected, so the same shape is not re-authored",
                "experiment_template_catalog — the ONLY files and symbols you may "
                "touch; a patch outside a reviewed template is refused",
                "reviewed_source_package — the actual source under those templates",
            ],
            "requirements": [
                "State a bounded hypothesis and the primary falsifier that would "
                "refute it; a proposal that nothing could falsify is not a "
                "hypothesis.",
                "Exactly ONE conceptual mutation per proposal.",
                "The mechanism must be structurally distinct from every entry in "
                "do_not_repeat.",
                "Prefer a mechanism whose effect the declared dispatch route can "
                "actually attribute; an unattributable change screens out before "
                "it is ever benchmarked.",
            ],
            "note": ("Correctness is judged before speed and a wrong kernel is a "
                     "failure, never a ranked result. A negative or inconclusive "
                     "measurement is a legitimate outcome and is preferred to a "
                     "mechanism chosen because it is easy to make look fast."),
        }
        prompt = json.dumps({"role": SOL, "context": context,
                             "experiment_template_catalog": self._planner_catalog(),
                             "reviewed_source_package": source_package,
                             "authoring_contract": contract,
                             "controller_owned_portfolio_binding": binding,
                             "discovery_mode": discovery_mode,
                             "structural_example_only": example,
                             "output": "Write plan.json and source-patch.json in workspace."}, sort_keys=True)
        checkpoint_operation_key = (
            checkpoint_path.parent.name if checkpoint_path is not None else None)
        telemetry_operation_key = (
            checkpoint_operation_key
            if isinstance(checkpoint_operation_key, str)
            and HASH.fullmatch(checkpoint_operation_key)
            else _sha({"context": context, "workspace": str(workspace)}))
        self._runtime()
        # Re-emitting on resume is intentional: operation-key idempotence
        # repairs a crash-partial planner projection without duplicating a
        # previously committed start event.
        _emit_observational_telemetry(
            self.telemetry,
            "planner", "planner_started",
            campaign_id=assignment["campaign_id"],
            hypothesis_id=example_hypothesis, provider=SOL["provider"],
            model=SOL["model"], effort=SOL["effort"],
            operation_key=telemetry_operation_key,
            failure_sink=self.telemetry_failures)
        if resume:
            if checkpoint_path is None:
                raise DiscoveryControllerError(
                    "planner resume lacks its controller checkpoint path")
            checkpoint = _reopen_planner_actor_checkpoint(
                workspace, checkpoint_path, context=context)
            result_facts = dict(checkpoint["result"])
            actor_failure_message = None
            non_transient_failure = (
                result_facts.get("returncode")
                in codex_container_actor.DOCKER_LAUNCH_FAILURE_CODES)
            actor_failure_detail = ""
        else:
            try:
                result = codex_container_actor.run_actor(wrapper=self.wrapper, workspace=workspace, model=SOL["model"], effort=SOL["effort"], prompt=prompt, environment=self.environment,
                    expected_wrapper_sha256=self.wrapper_sha256,
                    expected_runtime_identity=self.runtime_identity,
                    expected_launcher_sha256=self.actor_launcher_sha256)
            except Exception as exc:
                _emit_observational_telemetry(
                        self.telemetry,
                        "planner", "planner_failed",
                        campaign_id=assignment["campaign_id"],
                        hypothesis_id=example_hypothesis, provider=SOL["provider"],
                        model=SOL["model"], effort=SOL["effort"],
                        operation_key=telemetry_operation_key,
                        failure_sink=self.telemetry_failures)
                # Transport-class failures (docker unavailable, container
                # timeout, staging I/O) are provider availability, not a
                # terminal controller fault: surface them as a typed transient
                # so the loop backs off and retries instead of dying.  A
                # signal-driven interruption is a real stop request and stays
                # terminal.
                if (isinstance(exc, (codex_container_actor.CodexContainerError, OSError))
                        and not isinstance(
                            exc, codex_container_actor.CodexContainerConfigurationError)
                        and "interrupted" not in str(exc)):
                    raise PlannerProviderTransient(
                        f"actor transport failure: {type(exc).__name__}: "
                        f"{str(exc)[-400:]}") from exc
                raise
            result_facts = {
                "returncode": result.returncode,
                "stdout_sha256": hashlib.sha256(
                    getattr(result, "stdout", "").encode()).hexdigest(),
                "stderr_sha256": hashlib.sha256(
                    getattr(result, "stderr", "").encode()).hexdigest(),
            }
            actor_failure_message = (
                f"Sol actor failed: {getattr(result, 'stderr', '')[-400:]}"
                if result.returncode else None)
            non_transient_failure = bool(
                result.returncode
                and codex_container_actor.is_non_transient_failure(result))
            actor_failure_detail = (
                getattr(result, "stdout", "")[-400:] if non_transient_failure else "")
            if result.returncode and checkpoint_path is not None:
                # The checkpoint and telemetry carry only digests; keep the
                # failing actor's stderr text beside them for diagnosis.
                _atomic_text(checkpoint_path.with_name("actor-stderr.txt"),
                             getattr(result, "stderr", "")[-8000:]
                             + "\n--- stdout tail ---\n"
                             + getattr(result, "stdout", "")[-4000:])
            if checkpoint_path is not None:
                _seal_planner_actor_checkpoint(
                    workspace, checkpoint_path, context=context,
                    result=result_facts)
        if result_facts["returncode"]:
            _emit_observational_telemetry(
                    self.telemetry,
                    "planner", "planner_failed",
                    campaign_id=assignment["campaign_id"],
                    hypothesis_id=example_hypothesis, provider=SOL["provider"],
                    model=SOL["model"], effort=SOL["effort"],
                    result=result_facts,
                    operation_key=telemetry_operation_key,
                    failure_sink=self.telemetry_failures)
            if non_transient_failure:
                # The container never ran, or its credential is dead: a
                # deployment fault, not provider availability.  Fail closed
                # now instead of backing off.
                raise PlannerActorLaunchFailure(
                    f"planner actor failed non-transiently "
                    f"(rc={result_facts['returncode']}): "
                    f"{actor_failure_message or ''} {actor_failure_detail}")
            raise PlannerProviderTransient(
                actor_failure_message
                or f"sealed Sol actor invocation failed with return code "
                   f"{result_facts['returncode']}")
        if self.reviewed_sources is not None:
            self.reviewed_sources.revalidate_materialized(workspace)
        try:
            candidate = _load_plan(
                workspace / "plan.json", workspace,
                assignment=AuthoringAssignment(**assignment))
        except PlannerOutputRefusal as exc:
            telemetry_exc = _emit_observational_telemetry(
                self.telemetry, "planner", "planner_refused",
                campaign_id=assignment["campaign_id"],
                hypothesis_id=example_hypothesis,
                provider=SOL["provider"], model=SOL["model"],
                effort=SOL["effort"], operation_key=telemetry_operation_key,
                failure_sink=self.telemetry_failures,
                result={
                    **result_facts,
                    "refusal_type": "planner_output_refusal",
                    "refusal_reason_sha256": hashlib.sha256(
                        str(exc).encode()).hexdigest(),
                })
            if self.telemetry is not None and telemetry_exc is None:
                exc.telemetry_status = "emitted"
            elif telemetry_exc is not None:
                exc.note_telemetry_failure(telemetry_exc)
            raise
        _emit_observational_telemetry(
                self.telemetry,
                "planner", "planner_completed",
                campaign_id=assignment["campaign_id"],
                hypothesis_id=example_hypothesis, provider=SOL["provider"],
                model=SOL["model"], effort=SOL["effort"], result=result_facts,
                operation_key=telemetry_operation_key,
                failure_sink=self.telemetry_failures)
        return candidate


class ClaudeCritic:
    """Concrete Fable 5 critic. It can bind a veto but never alters the candidate."""
    def __init__(self, *, wrapper: Path, environment: Mapping[str, str],
                 template_catalog: Mapping[str, Any] | None = None,
                 reviewed_sources: ReviewedSourcePackage | None = None,
                 wrapper_sha256: str | None = None,
                 runtime_identity: Mapping[str, Any] | None = None,
                 actor_launcher_sha256: str | None = None,
                 telemetry: discovery_telemetry.DiscoveryTelemetry | None = None,
                 auth_root: Path = Path("/home/node/.claude")) -> None:
        self.wrapper, self.environment = wrapper, dict(environment)
        self.template_catalog = json.loads(json.dumps(template_catalog or {}, sort_keys=True))
        self.reviewed_sources = reviewed_sources
        self.wrapper_sha256 = wrapper_sha256
        self.runtime_identity = None if runtime_identity is None else dict(runtime_identity)
        self.actor_launcher_sha256 = actor_launcher_sha256
        self.telemetry = telemetry
        self.telemetry_failures: list[dict[str, str]] = []
        self.auth_root = auth_root
    def _runtime(self) -> Mapping[str, Any]:
        if self.wrapper_sha256 is not None:
            if self.wrapper.is_symlink() or not self.wrapper.is_file() or hashlib.sha256(self.wrapper.read_bytes()).hexdigest() != self.wrapper_sha256:
                raise DiscoveryControllerError("sealed Claude critic wrapper bytes changed")
        current = claude_fable5_critic_actor.runtime_identity(self.wrapper)
        if self.runtime_identity is not None and current != self.runtime_identity:
            raise DiscoveryControllerError("sealed Claude critic runtime identity changed")
        if (self.actor_launcher_sha256 is not None
                and hashlib.sha256(Path(claude_fable5_critic_actor.__file__).resolve().read_bytes()).hexdigest()
                != self.actor_launcher_sha256):
            raise DiscoveryControllerError("sealed Claude critic launcher/argv policy changed")
        return current
    def attest(self) -> Mapping[str, Any]:
        return {**FABLE5_CRITIC, "runtime": self._runtime()}
    def review(self, candidate: PlannedCandidate, *, context: Mapping[str, Any], workspace: Path) -> Critique:
        manifest = candidate.source_manifest
        if len(manifest.patch_text.encode("utf-8")) > 65536:
            raise DiscoveryControllerError("candidate patch exceeds bounded critic visibility")
        enforce_admissibility_before_model_judgment(
            candidate, context=context, require_manifest=self.reviewed_sources is not None)
        source_context = None
        if self.reviewed_sources is not None:
            if len(manifest.declared_files) != 1:
                raise DiscoveryControllerError("critic requires one exact reviewed source preimage")
            relative = manifest.declared_files[0]
            source_context = self.reviewed_sources.critic_context(
                relative, manifest.declared_symbols[relative])
        critic_context = {**context, "selected_source_preimage": source_context}
        bindings = {
            "proposal_sha256": _sha(candidate.proposal),
            "source_manifest_sha256": candidate.source_manifest_sha256,
            "candidate_patch_sha256": manifest.patch_sha256,
            "context_sha256": _sha(critic_context),
            "template_catalog_sha256": _sha(self.template_catalog),
        }
        prompt = json.dumps({"role": FABLE5_CRITIC, "context": critic_context,
            "experiment_template_catalog": self.template_catalog, "candidate": {
            "hypothesis_id": candidate.hypothesis_id, "statement": candidate.statement,
            "falsifier": candidate.falsifier, "proposal": candidate.proposal,
            "experiment_intent": asdict(candidate.experiment_intent) if candidate.experiment_intent else None,
            "source_manifest_sha256": candidate.source_manifest_sha256,
            "manifest": {"campaign_id": manifest.campaign_id, "proposal_id": manifest.proposal_id,
                         "candidate_id": manifest.candidate_id,
                         "production_base_commit": manifest.production_base_commit,
                         "instrument_commit": manifest.instrument_commit,
                         "declared_files": list(manifest.declared_files),
                         "declared_symbols": {key: list(value) for key, value in manifest.declared_symbols.items()},
                         "patch_sha256": manifest.patch_sha256, "patch_text": manifest.patch_text}},
            "required_output_bindings": bindings,
            "output": "Return only the strict structured critique; do not edit files or use tools."}, sort_keys=True)
        self._runtime()
        campaign_id = manifest.campaign_id
        telemetry_operation_key = _sha(bindings)
        _emit_observational_telemetry(
                self.telemetry,
                "autokernel", "critic_started", campaign_id=campaign_id,
                hypothesis_id=candidate.hypothesis_id,
                provider=FABLE5_CRITIC["provider"], model=FABLE5_CRITIC["model"],
                effort=FABLE5_CRITIC["effort"],
                operation_key=telemetry_operation_key,
                failure_sink=self.telemetry_failures)
        try:
            result = claude_fable5_critic_actor.run_critic(
                wrapper=self.wrapper, workspace=workspace, prompt=prompt,
                bindings=bindings, environment=self.environment,
                auth_root=self.auth_root,
                expected_wrapper_sha256=self.wrapper_sha256,
                expected_runtime_identity=self.runtime_identity,
                expected_launcher_sha256=self.actor_launcher_sha256)
        except Exception:
            _emit_observational_telemetry(
                    self.telemetry,
                    "autokernel", "critic_failed", campaign_id=campaign_id,
                    hypothesis_id=candidate.hypothesis_id,
                    provider=FABLE5_CRITIC["provider"], model=FABLE5_CRITIC["model"],
                    effort=FABLE5_CRITIC["effort"],
                    operation_key=telemetry_operation_key,
                    failure_sink=self.telemetry_failures)
            raise
        if self.telemetry is not None:
            _emit_observational_telemetry(
                    self.telemetry,
                    "autokernel", "critic_completed", campaign_id=campaign_id,
                    hypothesis_id=candidate.hypothesis_id,
                    provider=FABLE5_CRITIC["provider"], model=FABLE5_CRITIC["model"],
                    effort=FABLE5_CRITIC["effort"],
                    operation_key=telemetry_operation_key,
                    failure_sink=self.telemetry_failures, result={
                        "stdout_sha256": result.stdout_sha256,
                        "stderr_sha256": result.stderr_sha256,
                        "decision": result.decision,
                    })
        return Critique(result.decision, result.reason)


def _read_object(path: Path, root: Path) -> dict[str, Any]:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise DiscoveryControllerError("actor artifact escaped workspace") from exc
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiscoveryControllerError(f"invalid actor artifact {path.name}") from exc
    if not isinstance(value, dict):
        raise DiscoveryControllerError("actor artifact must be object")
    return value


def _read_planner_object(path: Path, root: Path) -> dict[str, Any]:
    """Read planner JSON while keeping containment violations terminal."""
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise DiscoveryControllerError("actor artifact escaped workspace") from exc
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PlannerOutputRefusal(f"invalid actor artifact {path.name}") from exc
    if not isinstance(value, dict):
        raise PlannerOutputRefusal("actor artifact must be object")
    return value


_RETRYABLE_PLANNER_SOURCE_ERRORS = (
    "source patch manifest is not strict JSON:",
    "source patch manifest fields must be exactly",
    "source patch manifest schema/encoding is unsupported",
    "patch_base64 is invalid:",
    "patch_sha256 does not match the embedded patch bytes",
    "patch is not strict UTF-8:",
    "patch contains NUL bytes",
    "patch is not an accounted unified diff:",
    "hunk appears before a diff --git header",
    "source patch contains no accounted hunk",
    "patch bytes must end in a newline",
    "v2 asm_artifacts must be",
    "asm_artifacts[]",
    "asm_artifacts names must be unique",
    "asm_artifacts must be",
    "asm_artifacts require change_class",
    "isa_schedule mechanism_id",
    "asm artifact ",
    "provenance.",
)

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_planner_manifest(path: Path) -> source_candidate.SourcePatchManifest:
    """Classify only syntactic carrier/patch defects as retryable output.

    Identity, path/symbol scope, change-class, reward-integrity, and instrument
    policy errors intentionally retain ``SourceCandidateError`` and terminate
    fail closed.
    """
    try:
        manifest = source_candidate.load_source_patch_manifest(path)
        source_candidate.verify_retarget_tool_sha(manifest, _REPO_ROOT)
        return manifest
    except source_candidate.SourceCandidateError as exc:
        reason = str(exc)
        if any(reason.startswith(prefix) for prefix in
               _RETRYABLE_PLANNER_SOURCE_ERRORS):
            raise PlannerOutputRefusal(
                f"SourceCandidateError: {reason}") from exc
        raise


def _load_plan(path: Path, root: Path, *, assignment: AuthoringAssignment | None = None) -> PlannedCandidate:
    value = _read_planner_object(path, root)
    allowed = {"hypothesis_id", "statement", "falsifier", "regime", "proposal", "source_manifest_path", "experiment_intent"}
    if set(value) not in (allowed, allowed - {"experiment_intent"}):
        raise PlannerOutputRefusal("planner output schema mismatch")
    intent_raw = value.pop("experiment_intent", None)
    if intent_raw is not None:
        allowed_intent = {"template_id", "target_surface", "target_symbol", "correctness_id", "dispatch_id", "expected_dispatch", "load_mode_recommendation"}
        if not isinstance(intent_raw, Mapping) or set(intent_raw) not in (allowed_intent, allowed_intent - {"load_mode_recommendation"}):
            raise PlannerOutputRefusal("planner experiment intent schema mismatch")
        expected = intent_raw["expected_dispatch"]
        expected_keys = {"route_id", "kernel_name", "calls", "grid", "workgroup", "lds_bytes"}
        if (not isinstance(expected, list) or not 1 <= len(expected) <= 8
                or not all(isinstance(row, Mapping) and set(row) == expected_keys
                           for row in expected)):
            raise PlannerOutputRefusal("planner bounded dispatch schema mismatch")
        try:
            recommendation = intent_raw.get("load_mode_recommendation")
            if recommendation is not None:
                if not isinstance(recommendation, Mapping) or set(recommendation) != {"mode", "rationale", "example_ids"}:
                    raise PlannerOutputRefusal("planner load-mode recommendation schema mismatch")
                recommendation = LoadModeRecommendation(
                    mode=recommendation["mode"], rationale=recommendation["rationale"],
                    example_ids=tuple(recommendation["example_ids"]))
            intent = GpuSourceExperimentIntent(**{**intent_raw,
                "expected_dispatch": tuple(BoundedDispatchExpectation(**row) for row in expected),
                "load_mode_recommendation": recommendation})
        except PlannerOutputRefusal:
            raise
        except (DiscoveryControllerError, TypeError, ValueError) as exc:
            # This is actor-authored plan content, not controller/deployment
            # corruption.  Keep the durable reason bounded and secret-free;
            # telemetry records only its class and digest.
            raise PlannerOutputRefusal(
                "planner experiment intent violates deployed authority") from exc
    else:
        intent = None
    raw_path = Path(_text(value.pop("source_manifest_path"), "source_manifest_path"))
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise DiscoveryControllerError("source manifest path must be a workspace-relative path")
    manifest_path = root / raw_path
    try:
        resolved_manifest = manifest_path.resolve(strict=True)
    except OSError as exc:
        raise PlannerOutputRefusal(
            f"invalid actor artifact {manifest_path.name}") from exc
    try:
        resolved_manifest.relative_to(root.resolve())
    except ValueError as exc:
        raise DiscoveryControllerError(
            "source manifest escaped disposable workspace") from exc
    manifest = _load_planner_manifest(resolved_manifest)
    if assignment is not None:
        if (manifest.campaign_id, manifest.proposal_id, manifest.candidate_id,
                manifest.production_base_commit, manifest.instrument_commit) != (
                    assignment.campaign_id, assignment.proposal_id, assignment.candidate_id,
                    assignment.production_base_commit, assignment.instrument_commit):
            raise DiscoveryControllerError("actor attempted to invent campaign/base/instrument identity")
        if value.get("proposal", {}).get("proposal_id") != assignment.proposal_id:
            raise DiscoveryControllerError("actor proposal does not use controller-assigned proposal identity")
        # Bind the actor's proposal to controller-owned identity and the exact
        # manifest file:symbol scope before the critic or any claim can run.
        # The actor may not omit, regroup, or reformat these declarations.
        manifest.bind(
            proposal=value.get("proposal", {}),
            campaign_id=assignment.campaign_id,
            candidate_id=assignment.candidate_id,
            production_base_commit=assignment.production_base_commit,
            instrument_commit=assignment.instrument_commit)
        proposal = value.get("proposal")
        change = proposal.get("change") if isinstance(proposal, Mapping) else None
        estimated = change.get("estimated_diff_size") if isinstance(change, Mapping) else None
        if isinstance(estimated, bool) or not isinstance(estimated, int) or estimated < 1:
            raise PlannerOutputRefusal("planner estimated_diff_size must be a positive integer")
        try:
            actual_changed_lines = integrity.parse_unified_diff(
                manifest.patch_bytes.decode("utf-8")).total_changed
        except (UnicodeDecodeError, integrity.DiffParseError) as exc:
            raise PlannerOutputRefusal(
                "planner patch cannot be counted as a complete UTF-8 unified diff") from exc
        if estimated < actual_changed_lines:
            raise PlannerOutputRefusal(
                "planner estimated_diff_size is smaller than the decoded patch's actual "
                f"changed-line count ({estimated} < {actual_changed_lines})")
    return PlannedCandidate(**value, source_manifest=manifest, source_manifest_sha256=manifest.patch_bundle_sha256,
                            experiment_intent=intent)


@dataclass(frozen=True)
class GpuSourceBuild:
    """A completed isolated build, returned only by a typed source-build seam."""
    anchor_build: Path
    candidate_build: Path
    candidate_identity: gpu_source_proofs.BuildIdentity
    anchor_identity: gpu_source_proofs.BuildIdentity
    measurement_binary: Path | None = None
    common_loader_dir: Path | None = None
    anchor_loader_dir: Path | None = None
    candidate_loader_dir: Path | None = None
    reward_runtime_sha256: str | None = None
    operation_key: str | None = None
    build_key: str | None = None
    materialization_receipt: Path | None = None
    materialization_sha256: str | None = None
    anchor_source_tree_receipt: Path | None = None
    anchor_source_tree_sha256: str | None = None
    candidate_source_tree_receipt: Path | None = None
    candidate_source_tree_sha256: str | None = None
    anchor_correctness_binary: Path | None = None
    anchor_correctness_binary_sha256: str | None = None
    candidate_correctness_binary: Path | None = None
    candidate_correctness_binary_sha256: str | None = None
    anchor_correctness_capability_receipt: Path | None = None
    anchor_correctness_capability_sha256: str | None = None
    candidate_correctness_capability_receipt: Path | None = None
    candidate_correctness_capability_sha256: str | None = None
    teardown_receipt: Path | None = None
    teardown_sha256: str | None = None
    def __post_init__(self) -> None:
        for path in (self.anchor_build, self.candidate_build):
            if not path.is_absolute() or not path.is_dir():
                raise DiscoveryControllerError("GPU source build paths must be existing absolute directories")
        if self.candidate_identity == self.anchor_identity:
            raise DiscoveryControllerError("source screen requires distinct sealed anchor and candidate build identities")
        runtime = (self.measurement_binary, self.common_loader_dir, self.anchor_loader_dir,
                   self.candidate_loader_dir, self.reward_runtime_sha256)
        if any(value is not None for value in runtime):
            if (not all(value is not None for value in runtime)
                    or not isinstance(self.measurement_binary, Path) or not self.measurement_binary.is_file()
                    or not isinstance(self.common_loader_dir, Path) or not self.common_loader_dir.is_dir()
                    or not isinstance(self.anchor_loader_dir, Path) or not self.anchor_loader_dir.is_dir()
                    or not isinstance(self.candidate_loader_dir, Path) or not self.candidate_loader_dir.is_dir()
                    or not isinstance(self.reward_runtime_sha256, str) or not HASH.fullmatch(self.reward_runtime_sha256)):
                raise DiscoveryControllerError("GPU source build has an incomplete shared reward closure")
        if self.operation_key is not None and (not isinstance(self.operation_key, str) or not HASH.fullmatch(self.operation_key)):
            raise DiscoveryControllerError("GPU source build operation key is invalid")
        if self.build_key is not None and (not isinstance(self.build_key, str) or not HASH.fullmatch(self.build_key)):
            raise DiscoveryControllerError("GPU source build cache key is invalid")
        for path, expected, label in ((self.materialization_receipt, self.materialization_sha256, "materialization"),
                                      (self.anchor_source_tree_receipt, self.anchor_source_tree_sha256, "anchor source tree"),
                                      (self.candidate_source_tree_receipt, self.candidate_source_tree_sha256, "candidate source tree"),
                                      (self.anchor_correctness_binary, self.anchor_correctness_binary_sha256, "anchor correctness binary"),
                                      (self.candidate_correctness_binary, self.candidate_correctness_binary_sha256, "candidate correctness binary"),
                                      (self.anchor_correctness_capability_receipt, self.anchor_correctness_capability_sha256, "anchor correctness capability"),
                                      (self.candidate_correctness_capability_receipt, self.candidate_correctness_capability_sha256, "candidate correctness capability"),
                                      (self.teardown_receipt, self.teardown_sha256, "teardown")):
            if (path is None) != (expected is None):
                raise DiscoveryControllerError(f"GPU source build has incomplete {label} receipt")
            if path is not None:
                if (not isinstance(path, Path) or not path.is_absolute() or path.is_symlink()
                        or not path.is_file() or not isinstance(expected, str) or not HASH.fullmatch(expected)):
                    raise DiscoveryControllerError(f"GPU source build has invalid {label} receipt")
                assert isinstance(path, Path) and isinstance(expected, str)
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise DiscoveryControllerError(f"GPU source {label} receipt bytes changed")


@dataclass(frozen=True)
class ProofReceipt:
    """Hash-bound source or dispatch proof produced before any screen call."""
    path: Path
    sha256: str
    kind: str
    def __post_init__(self) -> None:
        if self.kind not in {"source", "dispatch"} or not self.path.is_absolute() or not self.path.is_file() or not HASH.fullmatch(self.sha256):
            raise DiscoveryControllerError("proof receipt must be an existing typed source/dispatch artifact")
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.sha256:
            raise DiscoveryControllerError("proof receipt bytes differ from its sealed hash")


class GpuSourceScreener:
    """GPU source lane using the existing governed discovery runner.

    This intentionally does not reuse the CPU baseline bank: that bank proves an
    unchanged binary with a parameter delta.  GPU source runs need distinct
    build identities and their own sealed paired receipt.
    """
    def __init__(self, *, build_source: Callable[[PlannedCandidate, hypotheses.ClaimAuthorization, Mapping[str, Any]], GpuSourceBuild],
                 proof_bundle: Callable[[PlannedCandidate, GpuSourceBuild], gpu_source_proofs.GpuSourceProofBundle],
                 args_factory: Callable[[PlannedCandidate, GpuSourceBuild, Mapping[str, Any]], Any],
                 runner_attest: Callable[[], None] = lambda: None) -> None:
        self.build_source, self.proof_bundle, self.args_factory = build_source, proof_bundle, args_factory
        self.runner_attest = runner_attest

    def screen(self, candidate: PlannedCandidate, authorization: hypotheses.ClaimAuthorization, lease: Mapping[str, Any]) -> SealedScreen:
        try:
            build = self.build_source(candidate, authorization, lease)
        except source_candidate.SourceCandidateError as exc:
            # Source materialization re-derives the committed diff after the
            # critic's review.  A mismatch here is an authoring rejection, not
            # an ambiguous GPU operation: proof production, reservation, and
            # the throughput runner are all strictly downstream of this call.
            # Preserve that ordering as a typed precompute refusal so the
            # controller durably records the failed iteration and advances.
            raise PrecomputeScreenRefusal(
                f"source candidate authoring rejected: {type(exc).__name__}: {exc}"
            ) from exc
        bundle = self.proof_bundle(candidate, build)
        if not isinstance(bundle, gpu_source_proofs.GpuSourceProofBundle):
            raise DiscoveryControllerError("GPU source gate did not return a validated proof bundle")
        if bundle.manifest_sha256 != candidate.source_manifest_sha256:
            raise DiscoveryControllerError("GPU proof bundle does not bind the candidate manifest")
        if bundle.candidate != build.candidate_identity or bundle.anchor != build.anchor_identity:
            raise DiscoveryControllerError("GPU proof bundle does not bind both sealed build identities")
        args = self.args_factory(candidate, build, lease)
        target_args = getattr(args, "_target_runtime_args", None)
        if target_args is None:
            raise DiscoveryControllerError(
                "GPU source runner lacks a separate target-runtime stage")
        # The established runner owns KFD/VRAM, device claims, paired samples,
        # and its durable result.  This controller does not spawn a shell.
        if any(getattr(current, "factor", None) != "source_patch"
               or Path(getattr(current, "anchor_build", "")).resolve()
               != build.anchor_build
               or Path(getattr(current, "candidate_build", "")).resolve()
               != build.candidate_build
               for current in (args, target_args)):
            raise DiscoveryControllerError("GPU source runner arguments are not bound to the typed build")
        attribution_body = bundle.attribution.get("body")
        comparison = (attribution_body.get("exact_duration_comparison")
                      if isinstance(attribution_body, Mapping) else None)
        if not isinstance(comparison, Mapping):
            raise DiscoveryControllerError(
                "GPU source proof lacks exact-duration decision evidence")
        exact_effect = float(comparison["relative_improvement_fraction"])
        if exact_effect <= 0:
            # A valid neutral/regressed exact-route measurement is a scientific
            # outcome, not a refusal.  It terminates before any whole-model
            # benchmark and therefore cannot consume a target-runtime call.
            result_path = (Path(args.output_dir).resolve().parent /
                           "exact-attribution-outcome.json")
            body = {
                "schema": "epyc.autokernel.exact_attribution_outcome.v1",
                "authority": "nonpromotable_candidate_only_discovery",
                "non_promotable": True, "promotion_claim": False,
                "status": "complete", "classification": "screened_out",
                "manifest_sha256": candidate.source_manifest_sha256,
                "exact_attribution_effect_fraction": exact_effect,
                "target_runtime_executed": False,
                "target_runtime_reason": "nonpositive_exact_duration",
                "dispatch_proof_sha256": bundle.attribution["file_sha256"],
            }
            body["result_sha256"] = schemas.content_hash(body)
            if result_path.exists() or result_path.is_symlink():
                if result_path.is_symlink() or json.loads(
                        result_path.read_text(encoding="utf-8")) != body:
                    raise DiscoveryControllerError(
                        "exact-attribution outcome receipt changed")
            else:
                _atomic(result_path, body)
            return SealedScreen(
                receipt_path=str(result_path),
                result_sha256=body["result_sha256"],
                effect_fraction=exact_effect, classification="screened_out",
                baseline_sha256=schemas.content_hash(
                    comparison.get("anchor_routes", comparison)),
                source_proof_sha256=bundle.correctness["file_sha256"],
                dispatch_proof_sha256=bundle.attribution["file_sha256"],
                exact_attribution_effect_fraction=exact_effect,
                target_runtime_effect_fraction=None,
                hotspots=tuple(gpu_source_evidence.kernel_hotspots(comparison)),
                stages=("materialized", "built", "correctness", "attribution"))
        def run_stage(current: Any, *, graph_mode: str) -> tuple[Path, Mapping[str, Any]]:
            # Immediately-before-call byte attestation prevents a validated
            # graph from silently executing changed controller/runner bytes.
            self.runner_attest()
            result_path = Path(current.output_dir).resolve() / "result.json"
            if result_path.exists() and not result_path.is_symlink():
                raw = gpu_source_proofs.load_receipt(
                    result_path,
                    schema="epyc.autokernel.gpu_candidate_only_screen.v2")["body"]
            else:
                gpu_discovery = _benchmark_bridge.resolve(globals(), 'gpu_discovery', _LAZY_BENCHMARK)
                try:
                    raw = gpu_discovery.run(current)
                except gpu_discovery.TimedOutputInfrastructureAmbiguity as exc:
                    raise ScreenInfrastructureAmbiguity(
                        str(exc), receipt_path=exc.receipt_path,
                        receipt_sha256=exc.receipt_sha256,
                        operation_key=exc.operation_key) from exc
                except gpu_discovery.CandidateCorrectnessDivergence as exc:
                    raise TimedOutputCorrectnessRefusal(
                        str(exc), receipt_path=exc.receipt_path,
                        receipt_sha256=exc.receipt_sha256,
                        result_sha256=exc.result_sha256,
                        operation_key=exc.operation_key) from exc
                except gpu_discovery.MeasurementOutputRefusal as exc:
                    raise MeasurementOutputRefusal(
                        str(exc), receipt_path=exc.receipt_path,
                        receipt_sha256=exc.receipt_sha256) from exc
            raw = gpu_source_proofs.require_result_file(result_path, raw)["body"]
            if not (raw.get("schema") == "epyc.autokernel.gpu_candidate_only_screen.v2"
                    and raw.get("non_promotable") is True
                    and raw.get("promotion_claim") is False
                    and raw.get("hip_residency_proved") is True
                    and raw.get("runtime_graphs") == graph_mode):
                raise DiscoveryControllerError(
                    f"GPU {graph_mode} runner returned an unsealed/non-resident result")
            if (hasattr(current, "_device_claim_acquirer")
                    and raw.get("device_claim_mode") != "borrowed_outer_reservation"):
                raise DiscoveryControllerError(
                    "GPU runner did not bind throughput to the borrowed outer reservation")
            if not hasattr(current, "_device_claim_acquirer"):
                return result_path, raw
            expected_outer = getattr(current, "_expected_outer_claim_id", None)
            opened = raw.get("device_claim_open")
            phase_end = raw.get("device_claim_borrowed_phase_end")
            if (not isinstance(expected_outer, str)
                    or not isinstance(opened, Mapping)
                    or opened.get("claim_id") != expected_outer
                    or not isinstance(phase_end, Mapping)
                    or phase_end.get("schema") !=
                    "epyc.autokernel.borrowed_device_claim_phase.v1"
                    or phase_end.get("outer_claim_id") != expected_outer
                    or phase_end.get("physical_release") is not False
                    or "released_at" in phase_end
                    or raw.get("device_claim_released") is not None):
                raise DiscoveryControllerError(
                    "GPU runner borrowed phase does not bind the exact outer claim")
            governance_path = Path(current.output_dir).resolve() / "live-governance.json"
            try:
                governance = json.loads(governance_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DiscoveryControllerError(
                    "GPU runner lacks terminal borrowed-phase governance") from exc
            if (not isinstance(governance, Mapping)
                    or governance.get("status") != "borrowed_phase_ended"
                    or governance.get("device_claim_mode") != "borrowed_outer_reservation"
                    or governance.get("device_claim_open") != opened
                    or governance.get("device_claim_borrowed_phase_end") != phase_end
                    or governance.get("device_claim_released") is not None):
                raise DiscoveryControllerError(
                    "GPU runner terminal governance differs from its borrowed phase")
            return result_path, raw

        graphs_off_path, _graphs_off = run_stage(args, graph_mode="off")
        result_path, raw = run_stage(target_args, graph_mode="on")
        projection = _benchmark_bridge.resolve(globals(), 'autokernel_progression', _LAZY_BENCHMARK)._gpu_screen(result_path, raw)
        if projection is None:
            raise DiscoveryControllerError("GPU result failed canonical progression validation")
        target_effect = float(raw["median_relative"])
        c6_ref = (bundle.correctness.get("body", {}).get("c6_correctness")
                  if isinstance(bundle.correctness, Mapping) else None)
        if c6_ref is not None and not isinstance(c6_ref, Mapping):
            raise DiscoveryControllerError(
                "source proof carries a malformed C6 correctness reference")
        return SealedScreen(receipt_path=str(result_path), result_sha256=str(raw["result_sha256"]), effect_fraction=target_effect, classification=str(projection["stage"]), baseline_sha256=str(raw["baseline_sha256"]), source_proof_sha256=bundle.correctness["file_sha256"], dispatch_proof_sha256=bundle.attribution["file_sha256"], exact_attribution_effect_fraction=exact_effect, target_runtime_effect_fraction=target_effect, hotspots=tuple(gpu_source_evidence.kernel_hotspots(comparison)), stages=("materialized", "built", "correctness", "attribution", "measurement_graphs_off_screen", "target_runtime_graphs_on_screen"), build_identity_sha256=schemas.content_hash(vars(build.candidate_identity)), correctness_receipt_sha256=bundle.correctness["file_sha256"], c6_correctness_receipt_sha256=(None if c6_ref is None else str(c6_ref["file_sha256"])), c6_correctness_ref=(None if c6_ref is None else dict(c6_ref)), attribution_receipt_sha256=bundle.attribution["file_sha256"], graphs_off_receipt_sha256=hashlib.sha256(graphs_off_path.read_bytes()).hexdigest(), graphs_on_receipt_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest())


@dataclass(frozen=True)
class ControllerConfig:
    output_root: Path
    max_iterations: int = 1
    nomination_threshold: float = 0.03
    dry_run: bool = False
    # This is the AutoKernel evidence root that owns the canonical progression
    # projection.  The controller state root is never silently treated as a
    # second evidence tree in live mode.
    evidence_root: Path | None = None
    # Sealed deployment data, never planner-authored prose.  Keeping the hash
    # separately makes a changed profile/source brief a durable-resume refusal.
    planner_context: Mapping[str, Any] | None = None
    planner_context_sha256: str | None = None
    production_base_commit: str | None = None
    instrument_commit: str | None = None
    campaign_id: str = "ak-discovery"
    experiment_template_registry_sha256: str | None = None
    admission_corpus_sha256: str | None = None
    admission_corpus_version: str | None = None
    # The sealed deployment file is the authority for repository paths/refs as
    # well as the hashes separately carried below.  Durable state records this
    # one canonical identity so a resume cannot silently switch checkout roots.
    deployment_identity_sha256: str | None = None
    hypothesis_portfolio: hypothesis_portfolio.Portfolio | None = None
    hypothesis_portfolio_sha256: str | None = None
    #: Durable experiment memory, deliberately OUTSIDE deployments/<name>/state.
    #: A new deployment is a new sealed configuration, not a new set of facts about
    #: what has already been tried -- every crash used to mint a fresh deployment and
    #: reset the counters, which is why one patch was proposed 38 times. None keeps
    #: the store off (dry runs, unit fixtures).
    experiment_memory_root: Path | None = None
    # Planner-provider outages (API auth refresh, docker hiccup, timeout) are
    # WAITED OUT, never spun on and never terminal: exponential backoff from
    # `planner_backoff_base_s`, capped at `planner_backoff_max_s`.  Origin: v27
    # emitted 284 planner_failed events in 23 minutes on a codex 401 (08-26).
    planner_backoff_base_s: float = 30.0
    planner_backoff_max_s: float = 1800.0
    # HYBRID DISCOVERY (2026-08-27). Default False, so every existing campaign
    # keeps its exact semantics: a sealed portfolio is the exhaustive list and
    # running out of eligible records completes the campaign.
    #
    # When True, the operator portfolio becomes a PRIORITY SEED rather than the
    # whole hypothesis space: eligible records are still selected first, in rank
    # order, and only once they are spent does the planner begin proposing its
    # own mechanisms from prior results, the do-not-repeat ledger and the sealed
    # template catalogue. A campaign with no portfolio at all is autonomous from
    # turn 1.
    #
    # This does NOT widen what the planner may touch. The authorable surface is
    # the sealed template catalogue, which is unchanged; the portfolio only ever
    # bounded WHICH IDEAS were allowed, never WHICH FILES. Correctness,
    # attribution, replication and DNR gates are identical on both paths.
    autonomous_discovery: bool = False
    # CH-2: the frozen production tree, used ONCE at campaign start to seed Champion0.
    # The operator's standing requirement is that an aggregate production candidate
    # ALWAYS exists and is ready for promotion gate testing; composition was previously
    # an end-of-campaign release action, so early in a campaign there was simply no
    # champion. Seeding from the anchor makes "a champion exists" true from turn 0, and
    # at worst the aggregate equals production.
    #
    # `production_binary_sha256` carries the ratified per-backend digests from
    # scripts/session/verify_llama_cpp.sh. Supplying them is what stops the seed from
    # anchoring on an unratified build, which would silently re-anchor every later
    # comparison. Seeding is SKIPPED (not failed) when the path is absent, so callers
    # that never had a production tree -- tests, dry runs -- are unaffected.
    production_tree_path: Path | None = None
    production_binary_sha256: Mapping[str, str] | None = None
    c6_admission_store_path: Path | None = None
    c6_admission_alpha: float | None = None
    c6_admission_beta: float | None = None
    c6_roofline_authority: Mapping[str, Any] | None = None
    c6_reopen_when: str | None = None
    c6_evaluator_commit: str | None = None

    def __post_init__(self) -> None:
        for name in ("planner_backoff_base_s", "planner_backoff_max_s"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or value < 0):
                raise DiscoveryControllerError(f"invalid controller config: {name}")
        if self.planner_backoff_max_s < self.planner_backoff_base_s:
            raise DiscoveryControllerError(
                "invalid controller config: planner_backoff_max_s < planner_backoff_base_s")
        if (not self.output_root.is_absolute() or not 1 <= self.max_iterations <= 1000
                or isinstance(self.nomination_threshold, bool)
                or not math.isfinite(float(self.nomination_threshold))
                or self.nomination_threshold <= 0
                or self.evidence_root is not None and not self.evidence_root.is_absolute()
                or (self.planner_context is None) != (self.planner_context_sha256 is None)
                or self.planner_context_sha256 is not None and not HASH.fullmatch(self.planner_context_sha256)
                or (self.production_base_commit is None) != (self.instrument_commit is None)
                or self.production_base_commit is not None and not all(
                    isinstance(value, str) and len(value) == 40
                    and all(ch in "0123456789abcdef" for ch in value)
                    for value in (self.production_base_commit, self.instrument_commit))
                or not self.campaign_id.startswith("ak-")
                or self.experiment_template_registry_sha256 is not None and not HASH.fullmatch(self.experiment_template_registry_sha256)
                or self.admission_corpus_sha256 is not None and not HASH.fullmatch(self.admission_corpus_sha256)
                or self.admission_corpus_version is not None and not re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}", self.admission_corpus_version)):
            raise DiscoveryControllerError("invalid controller config")
        if self.deployment_identity_sha256 is not None and not HASH.fullmatch(self.deployment_identity_sha256):
            raise DiscoveryControllerError("invalid sealed deployment identity")
        if ((self.hypothesis_portfolio is None) !=
                (self.hypothesis_portfolio_sha256 is None)
                or self.hypothesis_portfolio_sha256 is not None
                and not HASH.fullmatch(self.hypothesis_portfolio_sha256)):
            raise DiscoveryControllerError("invalid sealed hypothesis portfolio authority")
        if (self.hypothesis_portfolio is not None
                and (not isinstance(self.hypothesis_portfolio, hypothesis_portfolio.Portfolio)
                     or self.hypothesis_portfolio.sha256 != self.hypothesis_portfolio_sha256)):
            raise DiscoveryControllerError(
                "controller portfolio must be one loader-validated immutable authority")
        c6_values = (
            self.c6_admission_store_path, self.c6_admission_alpha,
            self.c6_admission_beta, self.c6_roofline_authority,
            self.c6_reopen_when, self.c6_evaluator_commit)
        if any(value is not None for value in c6_values):
            if not all(value is not None for value in c6_values):
                raise DiscoveryControllerError(
                    "C6 admission configuration is incomplete")
            if (self.evidence_root is None
                    or not isinstance(self.c6_admission_store_path, Path)
                    or not self.c6_admission_store_path.is_absolute()
                    or self.c6_admission_store_path !=
                       self.evidence_root / "c6-admission.jsonl"
                    or not isinstance(self.c6_reopen_when, str)
                    or not self.c6_reopen_when.strip()
                    or not isinstance(self.c6_evaluator_commit, str)
                    or not re.fullmatch(
                        r"[0-9a-f]{40}", self.c6_evaluator_commit)):
                raise DiscoveryControllerError(
                    "C6 admission store/reopen authority is invalid")
            authority = self.c6_roofline_authority
            facts_path = (Path(str(authority.get("facts_path", "")))
                          if isinstance(authority, Mapping) else Path("."))
            try:
                facts_bytes = facts_path.read_bytes()
                facts = json.loads(facts_bytes)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DiscoveryControllerError(
                    "C6 roofline authority is unreadable") from exc
            if (not isinstance(authority, Mapping)
                    or authority.get("schema") !=
                       "epyc.autokernel.c6_roofline_authority.v1"
                    or authority.get("gpu_part") != "gfx90a"
                    or authority.get("facts_sha256") !=
                       hashlib.sha256(facts_bytes).hexdigest()
                    or facts.get("hardware") != "AMD Instinct MI210 (gfx90a)"
                    or facts.get("facts", {}).get("memory_bandwidth_gbps", {}).get(
                        "measured") != 1433.3
                    or facts.get("facts", {}).get("compute_tflops", {}).get(
                        "measured") != 172.2
                    or authority.get("workload") != "decode_tg128"
                    or authority.get("batch_size") != 1
                    or authority.get("dense_model_bytes_per_token") is not True):
                raise DiscoveryControllerError(
                    "C6 roofline authority is not the reviewed MI210 decode frame")
        sealed = (self.planner_context_sha256, self.production_base_commit,
                  self.instrument_commit, self.experiment_template_registry_sha256,
                  self.admission_corpus_sha256, self.admission_corpus_version,
                  self.deployment_identity_sha256)
        if (not self.dry_run and any(value is not None for value in sealed)
                and not all(value is not None for value in sealed)):
            raise DiscoveryControllerError("live sealed controller configuration has incomplete deployment authority")


class DurableState:
    def __init__(self, root: Path) -> None:
        self.root=root
        self.book=journal.Journal(str(root / "journal"))
        self.book.initialize()
        self.path=root / "state.json"
    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema": SCHEMA, "authority": AUTHORITY, "roster": sealed_roster(), "iterations": [], "next": 1, "scientific_attempts": 0, "complete": False}
        value=_read_object(self.path, self.root)
        _require_roster(value.get("roster", {}))
        if value.get("schema") != SCHEMA or value.get("authority") != AUTHORITY:
            raise DiscoveryControllerError("wrong controller journal")
        declared=value.get("state_sha256")
        if not isinstance(declared,str) or declared != _sha({k:v for k,v in value.items() if k!="state_sha256"}):
            raise DiscoveryControllerError("durable controller state hash mismatch")
        return value
    def save(self, state: dict[str, Any], phase: str, *, reason: str | None = None) -> None:
        state["updated_at"] = _now()
        state["state_sha256"] = _sha({k: v for k, v in state.items() if k != "state_sha256"})
        _atomic(self.path, state)
        event = {"state": f"discovery_{phase}", "controller_state_sha256": state["state_sha256"]}
        if reason is not None:
            event["reason"] = reason
        self.book.append(journal.KIND_STOP_STATE, event)
    def run_lock(self):
        self.root.mkdir(parents=True,exist_ok=True)
        handle=(self.root / "controller.run.lock").open("a+")
        try:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise DiscoveryControllerError("another discovery controller owns this output root") from exc
        return handle


def _tracker(store: DurableState) -> hypotheses.HypothesisTracker:
    return hypotheses.HypothesisTracker(journal_=store.book, root=str(store.root / "hypotheses"), campaign_id="ak-discovery")


def _campaign_epoch(config: ControllerConfig) -> str:
    """The configuration epoch this campaign's measurements belong to.

    Anchor commit plus the sealed admission corpus: the two things that decide
    whether two numbers are comparable at all. Deliberately NOT the deployment
    identity -- that changes on every relaunch, which would make every record stale
    and rebuild the amnesia this store exists to end.
    """
    return experiments.epoch_sha256(
        anchor_commit=config.instrument_commit or config.production_base_commit,
        build_recipe={"admission_corpus_sha256": config.admission_corpus_sha256,
                      "admission_corpus_version": config.admission_corpus_version})


def _recall_experiments(state: Mapping[str, Any],
                        config: ControllerConfig) -> list[dict[str, Any]]:
    """Sync this campaign's rows into durable memory, then read the history back.

    Syncing at READ time is deliberate: `state["iterations"]` is appended from a
    dozen sites and a per-site hook would eventually miss one. `record` is idempotent
    on attempt identity, so replaying the whole list every turn costs nothing and
    cannot drift from the state it mirrors.

    Failures here are never fatal. Memory is an input to hypothesis formation, not a
    trust boundary; a loop that cannot read its own history should run worse, not
    refuse to run.
    """
    if config.experiment_memory_root is None:
        return []
    epoch = _campaign_epoch(config)
    try:
        with experiments.ExperimentStore(config.experiment_memory_root) as store:
            store.record_all(
                (row for row in state.get("iterations", []) if isinstance(row, Mapping)),
                epoch=epoch, recorded_at=_now(), campaign_id=config.campaign_id)
            store.write_markdown(epoch=epoch)
            return store.recall(epoch=epoch, include_claims=True)
    except (sqlite3.Error, OSError, ValueError):
        return []


def _memory_block(tracker: hypotheses.HypothesisTracker, turn: int) -> Mapping[str, Any]:
    ledger=do_not_repeat.compile_for_tracker(tracker)
    return do_not_repeat.planner_round_block(tracker, ledger, round_id=f"discovery-{turn}")


def _ensure_question(tracker: hypotheses.HypothesisTracker, item: PlannedCandidate,
                     portfolio_binding: Mapping[str, Any] | None = None) -> None:
    """Open the exact question whose campaign-ledger DNR gate will authorize it.

    Legacy/generic callers retain their original regime verbatim: an old question
    which did not declare a structural mechanism must continue to read
    ``COULD_NOT_CHECK`` rather than acquiring authority retroactively.  A sealed
    portfolio candidate is different.  The controller already owns its exact
    manifest mechanism, so omitting that key would make every new AutoKernel
    authorization structurally incomparable to the campaign ledger.  On this path the
    mechanism is mandatory, controller-derived, and any actor-authored disagreement is
    refused rather than silently overwritten.
    """
    regime = dict(item.regime)
    if portfolio_binding is not None:
        mechanism = item.source_manifest.mechanism_id
        if (not isinstance(mechanism, str) or not HASH.fullmatch(mechanism)
                or mechanism != portfolio_binding.get("mechanism_id")):
            raise DiscoveryControllerError(
                "portfolio candidate lacks its controller-owned structural mechanism")
        declared = regime.get("mechanism")
        if declared is not None and declared != mechanism:
            raise DiscoveryControllerError(
                "portfolio candidate regime disagrees with its controller-owned mechanism")
        regime["mechanism"] = mechanism
    question=hypotheses.Hypothesis(hypothesis_id=item.hypothesis_id, statement=item.statement, falsifier=item.falsifier, origin=hypotheses.ORIGIN_PLANNER, author="gpt-5.6-sol", regime=regime, source={"manifest_sha256":item.source_manifest_sha256})
    try:
        tracker.open_hypothesis(question)
    except hypotheses.HypothesisAlreadyTracked:
        pass

def _record_attempt_once(tracker: hypotheses.HypothesisTracker, item: PlannedCandidate, proposal_id: str, result: SealedScreen) -> None:
    ref=f"sha256:{result.result_sha256}"
    for event in tracker.read().events:
        attempt=event.payload.get("attempt") if event.kind==hypotheses.EVENT_ATTEMPTED else None
        if isinstance(attempt,Mapping) and attempt.get("hypothesis_id")==item.hypothesis_id and ref in attempt.get("refs",[]):
            return
    tracker.note_attempt(item.hypothesis_id,proposal_id=proposal_id,disposition=result.classification,bears_on_falsifier=True,note=f"sealed screen {result.result_sha256}; effect={result.effect_fraction:.9g}",refs=(ref,))


def _portfolio_binding(config: ControllerConfig,
                       record: Mapping[str, Any]) -> dict[str, Any]:
    """Project one eligible scientific question into exact actor authority."""
    if config.hypothesis_portfolio is None or config.hypothesis_portfolio_sha256 is None:
        raise DiscoveryControllerError("controller lacks a sealed hypothesis portfolio")
    target = record.get("target")
    eligibility = record.get("current_bundle_eligibility")
    mechanism = record.get("mechanism")
    policy = record.get("decision_policy")
    falsifiers = record.get("falsifiers")
    if (not isinstance(target, Mapping) or not isinstance(eligibility, Mapping)
            or eligibility.get("eligible") is not True
            or not isinstance(mechanism, Mapping)
            or not isinstance(policy, Mapping)
            or not isinstance(falsifiers, (list, tuple)) or not falsifiers
            or record.get("primary_falsifier") not in falsifiers
            or not isinstance(record.get("regime"), Mapping)):
        raise DiscoveryControllerError("eligible portfolio record is incomplete")
    files = target.get("source_files")
    symbols = target.get("source_symbols")
    templates = eligibility.get("template_ids")
    policy_keys = {"metric", "frame_id", "effect_unit", "continuation_floor_pct",
                   "nomination_floor_pct", "min_replication_effect_pct",
                   "required_replications", "max_replication_spread_pct",
                   "sign_policy", "conflict_policy", "max_distinct_candidates",
                   "terminal_rule"}
    facets = mechanism.get("facets") if isinstance(mechanism, Mapping) else None
    message = "eligible portfolio record is not expressible by one exact reviewed template"
    if (not isinstance(files, (list, tuple))
            or len(files) != 1):
        raise DiscoveryControllerError(f"{message}: source_files")
    if (not isinstance(symbols, (list, tuple))
            or not symbols):
        raise DiscoveryControllerError(f"{message}: source_symbols")
    if not all(isinstance(value, str) and value for value in files + symbols):
        raise DiscoveryControllerError(f"{message}: source file or symbol text")
    if (not isinstance(templates, (list, tuple))
            or len(templates) != 1):
        raise DiscoveryControllerError(f"{message}: template_ids")
    if target.get("template_intent") != templates[0]:
        raise DiscoveryControllerError(f"{message}: template_intent")
    if not HASH.fullmatch(str(mechanism.get("fingerprint_sha256"))):
        raise DiscoveryControllerError(f"{message}: mechanism fingerprint")
    if (not isinstance(facets, Mapping)
            or facets.get("change_class") not in schemas.CHANGE_CLASSES
            or facets.get("change_class") == "parameter"):
        raise DiscoveryControllerError(f"{message}: change_class")
    if (not isinstance(policy.get("max_distinct_candidates"), int)
            or isinstance(policy.get("max_distinct_candidates"), bool)
            or not 1 <= policy["max_distinct_candidates"] <= 8):
        raise DiscoveryControllerError(f"{message}: max_distinct_candidates")
    if set(policy) != policy_keys:
        raise DiscoveryControllerError(f"{message}: decision_policy fields")
    if policy.get("effect_unit") != "relative_percent":
        raise DiscoveryControllerError(f"{message}: effect_unit")
    if policy.get("required_replications") != 2:
        raise DiscoveryControllerError(f"{message}: required_replications")
    if policy.get("sign_policy") != "all_positive":
        raise DiscoveryControllerError(f"{message}: sign_policy")
    if policy.get("conflict_policy") not in {"retire", "retain_inconclusive"}:
        raise DiscoveryControllerError(f"{message}: conflict_policy")
    if policy.get("terminal_rule") not in {"retire", "retain_inconclusive", "needs_review"}:
        raise DiscoveryControllerError(f"{message}: terminal_rule")
    binding = {
        "portfolio_sha256": config.hypothesis_portfolio_sha256,
        "record_sha256": hypothesis_portfolio.content_sha256(record),
        "hypothesis_id": record.get("hypothesis_id"),
        "statement": record.get("statement"),
        "falsifier": record["primary_falsifier"],
        "mechanism_id": mechanism["fingerprint_sha256"],
        "change_class": facets["change_class"],
        "regime": dict(record["regime"]),
        "target_file": files[0],
        "target_symbols": list(symbols),
        "template_id": templates[0],
        "decision_policy": dict(policy),
    }
    dispatch_authority = (config.planner_context or {}).get(
        "portfolio_dispatch_authority", {})
    rows = dispatch_authority.get(binding["hypothesis_id"])
    if not isinstance(rows, list):
        raise DiscoveryControllerError(
            "eligible portfolio record lacks deployed raw dispatch authority")
    binding["expected_dispatch"] = [dict(row) for row in rows]
    AuthoringAssignment(
        campaign_id="ak-portfolio-validation", proposal_id="akp-portfolio-validation",
        candidate_id="akc-portfolio-validation", production_base_commit="0" * 40,
        instrument_commit="0" * 40, portfolio_binding=binding)
    return binding


def _select_portfolio_binding(state: Mapping[str, Any],
                              config: ControllerConfig, *,
                              trace: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    if config.hypothesis_portfolio is None:
        return None
    records = config.hypothesis_portfolio.hypotheses
    eligible = [row for row in records if isinstance(row, Mapping)
                and isinstance(row.get("current_bundle_eligibility"), Mapping)
                and row["current_bundle_eligibility"].get("eligible") is True]
    try:
        eligible.sort(key=lambda row: (int(row["priority"]["rank"]),
                                       str(row["hypothesis_id"])))
    except (KeyError, TypeError, ValueError) as exc:
        raise DiscoveryControllerError("eligible portfolio priority is malformed") from exc
    for record in eligible:
        entry = {"hypothesis_id": record["hypothesis_id"],
                 "rank": int(record["priority"]["rank"])}
        if trace is not None:
            trace.append(entry)
        # Keep binding validation ahead of skip checks so malformed authority
        # fails closed, including for previously handled hypotheses.
        try:
            binding = _portfolio_binding(config, record)
        except DiscoveryControllerError as exc:
            entry.update(outcome="malformed", reason=str(exc))
            raise
        for key, outcome in (("portfolio_terminals", "terminal"),
                             ("portfolio_skips", "skipped"),
                             ("portfolio_validations", "validation")):
            if binding["hypothesis_id"] in state.get(key, {}):
                entry["outcome"] = outcome
                break
        if "outcome" in entry:
            continue
        attempts = {(row.get("candidate_semantic_sha256")
                     or row.get("source_manifest_sha256"))
                    for row in state["iterations"]
                    if row.get("portfolio_hypothesis_id") == binding["hypothesis_id"]
                    and isinstance((row.get("candidate_semantic_sha256")
                                    or row.get("source_manifest_sha256")), str)
                    and isinstance(row.get("result_sha256"), str)
                    and HASH.fullmatch(row["result_sha256"])
                    and isinstance(row.get("evidence"), Mapping)}
        limit = binding["decision_policy"]["max_distinct_candidates"]
        if len(attempts) < limit:
            entry["outcome"] = "selected"
            return binding
        entry.update(outcome="attempt_cap", attempts=len(attempts), max_attempts=limit)
    return None


def _record_portfolio_selection(state: dict[str, Any], config: ControllerConfig,
                                store: DurableState) -> dict[str, Any] | None:
    if config.hypothesis_portfolio is None:
        return None
    trace: list[dict[str, Any]] = []
    state["portfolio_selection_trace"] = trace
    try:
        return _select_portfolio_binding(state, config, trace=trace)
    except DiscoveryControllerError as exc:
        store.save(state, "portfolio_selection_refused", reason=str(exc))
        raise


def _validate_portfolio_candidate(item: PlannedCandidate, binding: Mapping[str, Any],
                                  portfolio: hypothesis_portfolio.Portfolio) -> None:
    """Refuse any actor attempt to rename or expand a reviewed question."""
    if not isinstance(portfolio, hypothesis_portfolio.Portfolio):
        raise DiscoveryControllerError("portfolio candidate lacks typed portfolio authority")
    intent = item.experiment_intent
    manifest = item.source_manifest
    message = "planner candidate differs from its controller-owned portfolio assignment"
    if item.hypothesis_id != binding["hypothesis_id"]:
        raise DiscoveryControllerError(f"{message}: hypothesis_id")
    if item.statement != binding["statement"]:
        raise DiscoveryControllerError(f"{message}: statement")
    if item.falsifier != binding["falsifier"]:
        raise DiscoveryControllerError(f"{message}: falsifier")
    if dict(item.regime) != dict(binding["regime"]):
        raise DiscoveryControllerError(f"{message}: regime")
    if manifest.mechanism_id != binding["mechanism_id"]:
        raise DiscoveryControllerError(f"{message}: mechanism_id")
    if (manifest.change_class != binding["change_class"]
            or item.proposal.get("change_class") != binding["change_class"]):
        raise DiscoveryControllerError(f"{message}: change_class")
    if tuple(manifest.declared_files) != (binding["target_file"],):
        raise DiscoveryControllerError(f"{message}: declared_files")
    if set(manifest.declared_symbols.get(binding["target_file"], ())) != set(binding["target_symbols"]):
        raise DiscoveryControllerError(f"{message}: declared_symbols")
    if intent is None:
        raise DiscoveryControllerError(f"{message}: experiment_intent")
    if intent.template_id != binding["template_id"]:
        raise DiscoveryControllerError(f"{message}: template_id")
    if intent.target_symbol not in binding["target_symbols"]:
        raise DiscoveryControllerError(f"{message}: target_symbol")
    if [asdict(row) for row in intent.expected_dispatch] != list(binding["expected_dispatch"]):
        raise DiscoveryControllerError(f"{message}: expected_dispatch")


def _portfolio_exact_dnr_check(config: ControllerConfig, item: PlannedCandidate,
                               binding: Mapping[str, Any]) -> dict[str, Any]:
    """Return one canonical, candidate-bound receipt before critic or authorization.

    This is intentionally separate from the campaign ledger.  The portfolio is sealed
    input authority and can answer an exact mechanism/regime question directly; the
    campaign ledger is derived runtime memory and may honestly answer
    ``COULD_NOT_CHECK``.  Conflating the two outcomes makes a portfolio refusal vanish
    into a generic authorization reason on restart.
    """
    portfolio = config.hypothesis_portfolio
    semantic_sha256 = config.hypothesis_portfolio_sha256
    if (not isinstance(portfolio, hypothesis_portfolio.Portfolio)
            or not isinstance(semantic_sha256, str)
            or portfolio.sha256 != semantic_sha256):
        raise DiscoveryControllerError(
            "portfolio exact-DNR check lacks sealed semantic authority")
    mechanism_id = item.source_manifest.mechanism_id
    if (not isinstance(mechanism_id, str) or not HASH.fullmatch(mechanism_id)
            or mechanism_id != binding.get("mechanism_id")):
        raise DiscoveryControllerError(
            "portfolio exact-DNR check lacks the controller-owned candidate mechanism")
    regime = dict(item.regime)
    if regime != dict(binding.get("regime") or {}):
        raise DiscoveryControllerError(
            "portfolio exact-DNR check candidate regime differs from assignment")
    matched: list[str] = []
    for index, dnr in enumerate(portfolio.do_not_repeat):
        if not isinstance(dnr, Mapping):
            raise DiscoveryControllerError("portfolio DNR record is malformed")
        dnr_id = dnr.get("dnr_id")
        mechanism = dnr.get("mechanism")
        dnr_regime = dnr.get("regime")
        if (not isinstance(dnr_id, str) or not dnr_id.startswith("dnr-")
                or not isinstance(mechanism, Mapping)
                or not HASH.fullmatch(str(mechanism.get("fingerprint_sha256")))
                or not isinstance(dnr_regime, Mapping)):
            raise DiscoveryControllerError(
                f"portfolio DNR record {index} lacks exact mechanism/regime identity")
        if (mechanism_id == mechanism["fingerprint_sha256"]
                and regime == dict(dnr_regime)):
            matched.append(dnr_id)
    body: dict[str, Any] = {
        "schema": PORTFOLIO_DNR_CHECK_SCHEMA,
        "portfolio_semantic_sha256": semantic_sha256,
        "portfolio_hypothesis_id": binding.get("hypothesis_id"),
        "candidate_source_manifest_sha256": item.source_manifest_sha256,
        "candidate_mechanism_id": mechanism_id,
        "canonical_regime_sha256": schemas.content_hash(regime),
        "matched_dnr_ids": sorted(set(matched)),
        "outcome": schemas.FAIL if matched else schemas.PASS,
    }
    body["receipt_sha256"] = schemas.content_hash(body)
    return body


def _revalidate_portfolio_checkpoint(config: ControllerConfig,
                                     item: PlannedCandidate,
                                     row: Mapping[str, Any]) -> None:
    """Fail closed when a new portfolio checkpoint omitted or changed its DNR receipt."""
    if config.hypothesis_portfolio is None:
        # Legacy generic campaigns never had this receipt.  Their campaign-ledger
        # COULD_NOT_CHECK semantics are preserved rather than rewritten on resume.
        return
    if row.get("discovery_mode") == "autonomous":
        # A planner-proposed candidate has no portfolio record to revalidate
        # against, by construction. This checks the MARKER rather than merely
        # "the binding is missing", so a portfolio-bound candidate whose binding
        # disappeared still fails closed below.
        return
    binding = row.get("portfolio_binding")
    if not isinstance(binding, Mapping):
        raise DiscoveryControllerError(
            "portfolio pending candidate lacks controller-owned binding")
    _validate_portfolio_candidate(item, binding, config.hypothesis_portfolio)
    expected = _portfolio_exact_dnr_check(config, item, binding)
    actual = row.get("portfolio_exact_dnr_check")
    if not isinstance(actual, Mapping) or dict(actual) != expected:
        raise DiscoveryControllerError(
            "portfolio pending candidate DNR receipt is missing or changed")
    if expected["outcome"] != schemas.PASS:
        raise DiscoveryControllerError(
            "portfolio pending candidate exactly matches a sealed DNR")
    semantic = row.get("candidate_semantic_sha256")
    if semantic is not None and semantic != _candidate_semantic_identity(item):
        raise DiscoveryControllerError(
            "portfolio pending candidate semantic identity changed")


def _bind_campaign_ledger_outcome(row: dict[str, Any],
                                  authorization: hypotheses.ClaimAuthorization) -> None:
    """Keep runtime-ledger disposition distinct from the sealed portfolio receipt."""
    expected = authorization.do_not_repeat_outcome
    reasons = list(authorization.do_not_repeat_reasons)
    prior = row.get("campaign_ledger_dnr_outcome")
    prior_reasons = row.get("campaign_ledger_dnr_reasons")
    if prior is not None and (prior != expected or prior_reasons != reasons):
        raise DiscoveryControllerError(
            "campaign-ledger DNR outcome differs from durable authorization")
    row["campaign_ledger_dnr_outcome"] = expected
    row["campaign_ledger_dnr_reasons"] = reasons


def _context(state: Mapping[str, Any], tracker: hypotheses.HypothesisTracker, turn: int,
             config: ControllerConfig,
             portfolio_binding: Mapping[str, Any] | None = None) -> dict[str, Any]:
    prior = []
    for row in state["iterations"]:
        if not isinstance(row.get("result_sha256"), str):
            continue
        prior.append({key: row.get(key) for key in (
            "result_sha256", "status", "effect_fraction", "series_effect_fraction",
            "source_manifest_sha256", "series_key", "evidence", "statement",
            "falsifier", "experiment_intent", "mechanism_id", "target_surface",
            "target_symbol")})
    # Where the device time actually goes, from the most recent screen that profiled
    # it. rocprofv3 has run on every attempt since the GPU lane opened and this table
    # was sealed and discarded every time -- the planner chose which kernel to attack
    # while blind to the profile of the tree it was editing. Most-recent rather than
    # pooled, because every accepted patch moves the distribution and a stale ranking
    # aims the loop at the previous champion's hotspots.
    experiment_memory = _recall_experiments(state, config)
    gate_history = [row.get("gate_parameters") for row in state["iterations"]
                    if isinstance(row.get("gate_parameters"), Mapping)]
    gate_changes = (gate_parameters.diff(gate_history[-2], gate_history[-1])
                    if len(gate_history) >= 2 else [])
    hotspots: list[Any] = []
    hotspots_from = None
    for row in reversed(state["iterations"]):
        candidate_rows = row.get("hotspots")
        if isinstance(candidate_rows, (list, tuple)) and candidate_rows:
            hotspots = [dict(item) for item in candidate_rows]
            hotspots_from = row.get("result_sha256")
            break
    assignment = None
    # An AUTONOMOUS turn still needs proposal/candidate identities even though no
    # hypothesis was assigned — the planner cannot emit a source patch without
    # them, and `_plan` refuses a context with no authoring assignment.
    if (config.production_base_commit is not None or portfolio_binding is not None
            or config.autonomous_discovery):
        assignment = AuthoringAssignment(
            campaign_id=config.campaign_id, proposal_id=f"akp-discovery-{turn}",
            candidate_id=f"akc-discovery-{turn}",
            production_base_commit=config.production_base_commit or "0" * 40,
            instrument_commit=(config.instrument_commit
                               or config.production_base_commit or "0" * 40),
            portfolio_binding=portfolio_binding).to_dict()
    prior_refusals = [
        {key: row.get(key) for key in (
            "turn", "status", "reason", "portfolio_hypothesis_id",
            "context_sha256")}
        for row in state["iterations"]
        if row.get("status") in AUTHORING_REFUSAL_STATUSES
    ][-8:]
    return {"authority": AUTHORITY, "turn":turn, "roster":sealed_roster(),
            "planner_context": config.planner_context,
            "planner_context_sha256": config.planner_context_sha256,
            "admission_corpus_sha256": config.admission_corpus_sha256,
            "admission_corpus_version": config.admission_corpus_version,
            "deployment_identity_sha256": config.deployment_identity_sha256,
            "hypothesis_portfolio_sha256": config.hypothesis_portfolio_sha256,
            "authoring_assignment": assignment,
            "prior_authoring_refusals": prior_refusals,
            "kernel_hotspots": hotspots,
            "kernel_hotspots_from_result_sha256": hotspots_from,
            "prior_experiments": experiment_memory,
            "gate_parameter_changes": gate_changes,
            "gate_parameter_widenings": gate_parameters.widenings(gate_changes),
            "prior_results": prior, "do_not_repeat":_memory_block(tracker,turn)}


def _pending_item(item: PlannedCandidate) -> dict[str, Any]:
    manifest = item.source_manifest
    raw_manifest=source_candidate.source_patch_manifest_bytes(manifest)
    intent = (None if item.experiment_intent is None else
              json.loads(json.dumps(asdict(item.experiment_intent),
                                    sort_keys=True)))
    return {"hypothesis_id": item.hypothesis_id, "statement": item.statement,
            "falsifier": item.falsifier, "regime": dict(item.regime),
            "proposal": dict(item.proposal), "source_manifest_sha256": item.source_manifest_sha256,
            "experiment_intent": intent,
            "manifest": {"campaign_id":manifest.campaign_id,"proposal_id":manifest.proposal_id,
                "candidate_id":manifest.candidate_id,"source_tree":manifest.source_tree,
                "production_base_commit":manifest.production_base_commit,"instrument_commit":manifest.instrument_commit,
                "change_class":manifest.change_class,"declared_files":list(manifest.declared_files),
                "declared_symbols":{k:list(v) for k,v in manifest.declared_symbols.items()},
                "mechanism_id":manifest.mechanism_id,"patch_sha256":manifest.patch_sha256,
                "patch_base64":base64.b64encode(manifest.patch_bytes).decode("ascii")},
            "manifest_raw_base64":base64.b64encode(raw_manifest).decode("ascii"),"manifest_file_sha256":hashlib.sha256(raw_manifest).hexdigest(),"patch_bundle_sha256":manifest.patch_bundle_sha256}


def _restore_pending(value: Mapping[str, Any]) -> PlannedCandidate:
    raw=value.get("candidate")
    if not isinstance(raw,Mapping) or not isinstance(raw.get("manifest"),Mapping):
        raise DiscoveryControllerError("pending candidate is missing sealed manifest")
    m=raw["manifest"]
    try:
        manifest=source_candidate.SourcePatchManifest(campaign_id=m["campaign_id"],proposal_id=m["proposal_id"],candidate_id=m["candidate_id"],source_tree=m["source_tree"],production_base_commit=m["production_base_commit"],instrument_commit=m["instrument_commit"],change_class=m["change_class"],declared_files=tuple(m["declared_files"]),declared_symbols={k:tuple(v) for k,v in m["declared_symbols"].items()},mechanism_id=m["mechanism_id"],patch_sha256=m["patch_sha256"],patch_bytes=base64.b64decode(m["patch_base64"],validate=True))
    except (KeyError,TypeError,ValueError,source_candidate.SourceCandidateError) as exc:
        raise DiscoveryControllerError("pending candidate manifest is invalid") from exc
    try:
        raw_bytes=base64.b64decode(raw.get("manifest_raw_base64",""),validate=True)
    except (TypeError, ValueError) as exc:
        raise DiscoveryControllerError("pending manifest carrier is invalid") from exc
    canonical_bytes=source_candidate.source_patch_manifest_bytes(manifest)
    canonical_sha256=hashlib.sha256(canonical_bytes).hexdigest()
    identities=(canonical_sha256, manifest.patch_bundle_sha256,
                raw.get("manifest_file_sha256"), raw.get("patch_bundle_sha256"),
                raw.get("source_manifest_sha256"))
    if raw_bytes != canonical_bytes or any(value != canonical_sha256 for value in identities):
        raise DiscoveryControllerError("pending manifest identity mismatch")
    intent = raw.get("experiment_intent")
    if intent is not None and not isinstance(intent, Mapping):
        raise DiscoveryControllerError("pending experiment intent is malformed")
    if intent is not None:
        expected = intent.get("expected_dispatch")
        if not isinstance(expected, list) or not expected:
            raise DiscoveryControllerError("pending bounded dispatch is malformed")
        recommendation = intent.get("load_mode_recommendation")
        if recommendation is not None:
            if not isinstance(recommendation, Mapping):
                raise DiscoveryControllerError("pending load-mode recommendation is malformed")
            recommendation = LoadModeRecommendation(
                mode=recommendation.get("mode"), rationale=recommendation.get("rationale"),
                example_ids=tuple(recommendation.get("example_ids", ())))
        intent = {**intent, "expected_dispatch": tuple(
                      BoundedDispatchExpectation(**row) for row in expected),
                  "load_mode_recommendation": recommendation}
    return PlannedCandidate(hypothesis_id=raw["hypothesis_id"],statement=raw["statement"],falsifier=raw["falsifier"],regime=raw["regime"],proposal=raw["proposal"],source_manifest=manifest,source_manifest_sha256=raw["source_manifest_sha256"],experiment_intent=GpuSourceExperimentIntent(**intent) if intent else None)


def _decision_floor(policy: Mapping[str, Any] | None, key: str,
                    fallback: float) -> float:
    if policy is None:
        return fallback
    value = policy.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not 0 <= float(value) <= 100):
        raise DiscoveryControllerError("portfolio decision policy has an invalid numeric floor")
    return float(value) / 100.0


def _required_replications(policy: Mapping[str, Any] | None) -> int:
    if policy is None:
        return 2
    value = policy.get("required_replications")
    if (isinstance(value, bool) or not isinstance(value, int)
            or not 2 <= value <= 8
            or policy.get("sign_policy") not in {"all_positive", "median_positive"}
            or policy.get("conflict_policy") not in {"retire", "retain_inconclusive"}):
        raise DiscoveryControllerError("portfolio replication policy is malformed")
    return value


def _append_nomination(root: Path, item: PlannedCandidate, result: SealedScreen,
                       threshold: float) -> None:
    # A single screen is discovery evidence, never a nomination.  Only a
    # replicated series that retained a positive pooled classification may be
    # placed in the operator queue.
    if (result.series_effect_fraction is None
            or result.series_effect_fraction < threshold
            or result.classification != "top_k_replicated_candidate"):
        return
    path=root / "promotion-queue.jsonl"
    lock=root / "promotion-queue.lock"
    key=_sha({"result":result.result_sha256,"manifest":item.source_manifest_sha256})
    row={"schema":"epyc.autokernel.discovery_nomination.v1","idempotency_key":key,"receipt_path":result.receipt_path,"result_sha256":result.result_sha256,"source_manifest_sha256":item.source_manifest_sha256,"effect_fraction":result.effect_fraction,"series_effect_fraction":result.series_effect_fraction,"threshold":threshold,"promotion_claim":False,"operator_decision_required":True,"authority":AUTHORITY}
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a+") as guard:
        fcntl.flock(guard.fileno(),fcntl.LOCK_EX)
        existing=path.read_text() if path.exists() else ""
        if key in existing:
            return
        with path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,sort_keys=True)+"\n")
            f.flush()
            os.fsync(f.fileno())


def _write_projection(root: Path) -> None:
    # Canonical projection is derived from receipts, not planner text.
    _benchmark_bridge.resolve(globals(), 'autokernel_progression', _LAZY_BENCHMARK).export_progression(root=root, output=root / "surface" / "kernel_progression.json")


def classify_screen_series(effects: Sequence[float], *,
                           component_pooled_effects: Sequence[float] = (),
                           continuation_floor: float = 0.0,
                           nomination_floor: float = 0.0,
                           min_replication_effect: float = 0.0,
                           max_replication_spread: float = 0.10,
                           required_replications: int = 2) -> str:
    """Discovery policy classifier; dashboard projection is not authority."""
    if not effects or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in effects):
        raise DiscoveryControllerError("screen series must contain numeric measured effects")
    if (any(isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not 0 <= float(value) <= 1
            for value in (continuation_floor, nomination_floor,
                          min_replication_effect, max_replication_spread))
            or isinstance(required_replications, bool)
            or not isinstance(required_replications, int)
            or not 2 <= required_replications <= 8
            or nomination_floor < continuation_floor):
        raise DiscoveryControllerError("screen series decision policy is malformed")
    if len(effects) == 1:
        return ("candidate" if effects[0] > 0
                and effects[0] >= continuation_floor else "screened_out")
    if min(effects) < 0 < max(effects):
        return "inconclusive"
    # A materially divergent pair is no more rankable than opposite signs.
    # This is the discovery lane's 10 percentage-point spread rule, not a
    # calibration gate; it requests a retest rather than declaring a failure.
    if max(effects) - min(effects) > max_replication_spread:
        return "inconclusive"
    if len(effects) < required_replications:
        return ("candidate" if all(v > 0 and v >= continuation_floor for v in effects)
                else "screened_out")
    pooled = float(statistics.median(effects))
    if any(value < min_replication_effect for value in effects):
        return "screened_out"
    if all(v > 0 for v in effects) and component_pooled_effects and pooled < max(component_pooled_effects):
        return "replicated_but_subadditive"
    if all(v > 0 for v in effects) and pooled >= nomination_floor:
        return "top_k_replicated_candidate"
    return "screened_out"

def _screen_series_key(item: PlannedCandidate, result: SealedScreen) -> str:
    """Return the hash that permits only like-for-like replications to pool."""
    if result.series_key is not None:
        return result.series_key
    # Legacy/replay fakes have no explicitly captured frame.  Their fallback
    # remains conservative: different patch, regime, or immutable baseline is
    # a different series.  Live GPU adapters must populate series_key from the
    # sealed model/workload/runtime frame before returning a SealedScreen.
    return _sha({"source_manifest_sha256": item.source_manifest_sha256,
                 "regime": item.regime,
                 "baseline_sha256": result.baseline_sha256})


def _pooled_component_effects(state: Mapping[str, Any], component_keys: Sequence[str]) -> list[float]:
    values: list[float] = []
    for key in component_keys:
        effects = [float(row["effect_fraction"]) for row in state["iterations"]
                   if row.get("series_key") == key and isinstance(row.get("effect_fraction"), (int, float))]
        if effects:
            values.append(sum(effects) / len(effects))
    return values

def _classified_result(state: Mapping[str, Any], item: PlannedCandidate,
                       result: SealedScreen,
                       decision_policy: Mapping[str, Any] | None = None) -> SealedScreen:
    series_key = _screen_series_key(item, result)
    prior = [float(row["effect_fraction"]) for row in state["iterations"]
             if row.get("series_key") == series_key
             and isinstance(row.get("effect_fraction"), (int, float))]
    # Component provenance is measured/sealed by the adapter.  Planner text
    # cannot name its own component evidence and thereby manufacture a
    # subadditivity claim.
    raw_components = result.component_series_keys
    if not isinstance(raw_components, (list, tuple)) or not all(isinstance(key, str) and HASH.fullmatch(key) for key in raw_components):
        raise DiscoveryControllerError("composition requires exact component series provenance")
    components = tuple(raw_components)
    effects = prior + [result.effect_fraction]
    classification = classify_screen_series(
        effects,
        component_pooled_effects=_pooled_component_effects(state, components),
        continuation_floor=_decision_floor(
            decision_policy, "continuation_floor_pct", 0.0),
        nomination_floor=_decision_floor(
            decision_policy, "nomination_floor_pct", 0.0),
        min_replication_effect=_decision_floor(
            decision_policy, "min_replication_effect_pct", 0.0),
        max_replication_spread=_decision_floor(
            decision_policy, "max_replication_spread_pct", 0.10),
        required_replications=_required_replications(decision_policy),
    )
    dual_effects_present = (result.exact_attribution_effect_fraction is not None
                            or result.target_runtime_effect_fraction is not None)
    if dual_effects_present and (
            result.exact_attribution_effect_fraction is None
            or result.target_runtime_effect_fraction is None
            or result.exact_attribution_effect_fraction <= 0
            or result.target_runtime_effect_fraction <= 0):
        # Route/device-time and target-runtime throughput are conjunctive.  A
        # disagreement is measured evidence, but never a candidate/nomination.
        classification = "inconclusive"
    return SealedScreen(receipt_path=result.receipt_path,result_sha256=result.result_sha256,effect_fraction=result.effect_fraction,classification=classification,baseline_sha256=result.baseline_sha256,source_proof_sha256=result.source_proof_sha256,dispatch_proof_sha256=result.dispatch_proof_sha256,exact_attribution_effect_fraction=result.exact_attribution_effect_fraction,target_runtime_effect_fraction=result.target_runtime_effect_fraction,candidate_only=result.candidate_only,promotion_claim=result.promotion_claim,stages=result.stages,series_key=series_key,component_series_keys=components,series_effect_fraction=float(statistics.median(effects)),hotspots=result.hotspots,build_identity_sha256=result.build_identity_sha256,correctness_receipt_sha256=result.correctness_receipt_sha256,c6_correctness_receipt_sha256=result.c6_correctness_receipt_sha256,c6_correctness_ref=result.c6_correctness_ref,attribution_receipt_sha256=result.attribution_receipt_sha256,graphs_off_receipt_sha256=result.graphs_off_receipt_sha256,graphs_on_receipt_sha256=result.graphs_on_receipt_sha256)


def _screen_iteration_fields(result: SealedScreen, *, repetition: int,
                             gate: Mapping[str, Any] | None = None) -> dict[str, Any]:
    target_executed = result.target_runtime_effect_fraction is not None
    return {
        # The gate as it stood for THIS decision. Recorded beside the result it
        # decided, so a later widening is visible in the record rather than
        # reconstructable only by an audit -- every historical `keep` came after
        # drift_bound was widened 6x, and nothing compared consecutive thresholds.
        **({"gate_parameters": dict(gate)} if gate is not None else {}),
        "status": result.classification,
        "result_sha256": result.result_sha256,
        "evidence": {"baseline": result.baseline_sha256,
                     "source": result.source_proof_sha256,
                     "dispatch": result.dispatch_proof_sha256},
        "effect_fraction": result.effect_fraction,
        "series_effect_fraction": result.series_effect_fraction,
        "series_key": result.series_key,
        "component_series_keys": list(result.component_series_keys),
        "exact_attribution_effect_fraction":
            result.exact_attribution_effect_fraction,
        "target_runtime_effect_fraction":
            result.target_runtime_effect_fraction,
        # Persisted so a LATER turn's planner and critics can read the profile. The
        # rocprofv3 table only exists inside the screen that produced it; without
        # this it dies with the SealedScreen and the next turn is blind again.
        "hotspots": [dict(item) for item in result.hotspots],
        "target_runtime_executed": target_executed,
        "target_runtime_reason": (
            None if target_executed else
            "nonpositive_exact_duration"
            if result.exact_attribution_effect_fraction is not None
            and result.exact_attribution_effect_fraction <= 0
            else "not_required_or_unavailable"),
        "stages": list(result.stages),
        "repetition": repetition,
        "scientific_budget_spent": True,
    }


_C6_ADMISSION_LEG_SCHEMA = "epyc.autokernel.c6_admission_leg.v2"


def _c6_admission_enabled(config: ControllerConfig) -> bool:
    return config.c6_admission_store_path is not None


def _c6_admission_config(config: ControllerConfig) -> dict[str, Any] | None:
    if not _c6_admission_enabled(config):
        return None
    body = {
        "schema": "epyc.autokernel.c6_admission_controller_config.v1",
        "store_path": str(config.c6_admission_store_path),
        "alpha": config.c6_admission_alpha,
        "beta": config.c6_admission_beta,
        "roofline_authority": dict(config.c6_roofline_authority),
        "reopen_when": config.c6_reopen_when,
        "evaluator_commit": config.c6_evaluator_commit,
    }
    body["config_sha256"] = _sha(body)
    return body


def _c6_full_gate_reached(result: SealedScreen) -> bool:
    return tuple(result.stages) == (
        "materialized", "built", "correctness", "attribution",
        "measurement_graphs_off_screen", "target_runtime_graphs_on_screen")


def _reopen_c6_admission_correctness(
        reference: object, expected_sha256: object) -> Mapping[str, Any]:
    """Reopen the exact native C6 pass used by an admission leg."""
    if (not isinstance(reference, Mapping)
            or not isinstance(expected_sha256, str)
            or HASH.fullmatch(expected_sha256) is None):
        raise DiscoveryControllerError(
            "C6 admission native correctness reference is malformed")
    try:
        loaded = gpu_source_proofs.load_receipt(
            Path(str(reference.get("path", ""))),
            schema="epyc.autokernel.c6_correctness_receipt.v1")
    except (gpu_source_proofs.ProofError, OSError) as exc:
        raise DiscoveryControllerError(
            "C6 admission cannot reopen its native correctness receipt") from exc
    c6_path = Path(str(loaded["path"]))
    if (c6_path.name != "c6-receipt.json"
            or c6_path.parent.name != "correctness"):
        raise DiscoveryControllerError(
            "C6 admission correctness receipt escaped its evidence bundle")
    bundle_path = c6_path.parent.parent / "proof-bundle.json"
    try:
        bundle = gpu_source_evidence.load_gpu_source_evidence_bundle(bundle_path)
    except (gpu_source_evidence.EvidenceProducerError,
            gpu_source_proofs.ProofError, OSError) as exc:
        raise DiscoveryControllerError(
            "C6 admission cannot recursively reopen its full evidence bundle") from exc
    nested = (bundle.correctness.get("body", {}).get("c6_correctness")
              if isinstance(bundle.correctness, Mapping) else None)
    if not isinstance(nested, Mapping) or any(
            nested.get(key) != loaded.get(key)
            for key in ("path", "file_sha256", "native_sha256", "body")):
        raise DiscoveryControllerError(
            "C6 admission receipt is not the full bundle correctness child")
    if (any(loaded.get(key) != reference.get(key)
            for key in ("path", "file_sha256", "native_sha256", "body"))
            or loaded["file_sha256"] != expected_sha256
            or loaded["body"].get("result") != "PASS"
            or loaded["body"].get("native_execution") is not True
            or loaded["body"].get("wrapper_used") is not False
            or loaded["body"].get("semantic_judge_gating") is not False
            or loaded["body"].get("determinism", {}).get("correct") is not True
            or not isinstance(loaded["body"].get("numeric_verdicts"), list)
            or not loaded["body"]["numeric_verdicts"]
            or any(not isinstance(row, Mapping)
                   or row.get("correct") is not True for row in
                   loaded["body"]["numeric_verdicts"])):
        raise DiscoveryControllerError(
            "C6 admission native correctness receipt is not an exact pass")
    return loaded


def _c6_roofline_cap(
        config: ControllerConfig, *, raw: Mapping[str, Any],
        baseline_center: float, frame_sha256: str) -> dict[str, Any]:
    """Derive the exact batch-1 dense-decode ceiling from sealed evidence."""
    authority = config.c6_roofline_authority
    frame = raw.get("frame")
    model_size = raw.get("model_size_bytes")
    if (not isinstance(authority, Mapping) or not isinstance(frame, Mapping)
            or frame.get("backend") != "llama_gpu"
            or frame.get("recipe") != authority.get("workload")
            or frame.get("metric") != "tokens_per_second"
            or frame.get("n_prompt") != 0 or frame.get("n_gen") != 128
            or frame.get("architecture") != "gfx90a"
            or isinstance(model_size, bool) or not isinstance(model_size, int)
            or model_size <= 0):
        raise DiscoveryControllerError(
            "C6 roofline cap requires the exact batch-1 dense decode frame")
    facts_path = Path(str(authority["facts_path"]))
    try:
        facts_bytes = facts_path.read_bytes()
        facts = json.loads(facts_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryControllerError("C6 roofline facts are unreadable") from exc
    if hashlib.sha256(facts_bytes).hexdigest() != authority.get("facts_sha256"):
        raise DiscoveryControllerError("C6 roofline facts changed after launch")
    measured = facts.get("facts", {})
    bandwidth = measured.get("memory_bandwidth_gbps", {}).get("measured")
    compute = measured.get("compute_tflops", {}).get("measured")
    if bandwidth != 1433.3 or compute != 172.2:
        raise DiscoveryControllerError("C6 roofline facts are not the pinned MI210 values")
    envelope = physical_bounds.PhysicalEnvelope(
        shape_id="dense-batch1-decode-model-read-per-token-v1",
        delivered_unit="token",
        # No reviewed exact ops/token authority exists.  One flop/token makes
        # compute non-limiting; the full model-file read is the conservative
        # workload-specific memory lower bound.
        flops_per_unit=1.0,
        bytes_per_unit=float(model_size),
        peak_compute_flops_s=float(compute) * 1e12,
        peak_memory_bytes_s=float(bandwidth) * 1e9,
        measurement_frame_sha256=frame_sha256,
        work_derivation_ref=(
            "sealed result.model_size_bytes; batch-1 dense decode reads the full "
            "model per delivered token"),
        hardware_peak_ref=(
            f"{facts_path}@sha256:{authority['facts_sha256']}#measured"))
    cap = hawkeye_measurement.derive_roofline_speedup_cap(
        gpu_part=str(authority["gpu_part"]), envelope=envelope,
        baseline_throughput_units_s=float(baseline_center))
    carrier = hawkeye_measurement.serialize_carrier(cap)
    if cap.max_speedup <= 1.0:
        raise DiscoveryControllerError("C6 roofline speedup cap is not above unity")
    return carrier


def _validate_c6_roofline_carrier(value: object) -> float:
    if (not isinstance(value, Mapping)
            or value.get("schema") != "epyc.autokernel.roofline_speedup_cap.v1"
            or value.get("gpu_part") != "gfx90a"
            or value.get("shape_id") !=
               "dense-batch1-decode-model-read-per-token-v1"
            or value.get("carrier_sha256") != _sha({
                key: item for key, item in value.items()
                if key != "carrier_sha256"})):
        raise DiscoveryControllerError("C6 roofline carrier is invalid")
    maximum = value.get("max_speedup")
    baseline = value.get("baseline_throughput_units_s")
    ceiling = value.get("roofline_throughput_ceiling_units_s")
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or isinstance(baseline, bool) or not isinstance(baseline, (int, float))
            or isinstance(ceiling, bool) or not isinstance(ceiling, (int, float))
            or not all(math.isfinite(float(item)) and float(item) > 0
                       for item in (maximum, baseline, ceiling))
            or not math.isclose(float(maximum), float(ceiling) / float(baseline),
                                rel_tol=0.0, abs_tol=0.0)
            or float(maximum) <= 1.0):
        raise DiscoveryControllerError("C6 roofline carrier does not rederive")
    return float(maximum)


def _c6_admission_leg(
        config: ControllerConfig, item: PlannedCandidate, result: SealedScreen, *,
        evaluator_commit: str) -> dict[str, Any]:
    """Reopen one fully-gated screen as an immutable C6 admission leg.

    The leg is built only after source materialization, build, correctness,
    exact-route attribution, native same-input three-run bitwise determinism,
    and the target runtime throughput screen have all completed.  It converts
    throughput to latency-per-1000-tokens; the ratio is therefore exactly the native
    candidate/anchor throughput ratio used by the controller.
    """
    if (not _c6_full_gate_reached(result)
            or result.target_runtime_effect_fraction is None
            or not isinstance(result.c6_correctness_ref, Mapping)
            or not all(isinstance(value, str) and HASH.fullmatch(value)
                       for value in (
                           result.build_identity_sha256,
                           result.correctness_receipt_sha256,
                           result.c6_correctness_receipt_sha256,
                           result.attribution_receipt_sha256,
                           result.graphs_off_receipt_sha256,
                           result.graphs_on_receipt_sha256))):
        raise DiscoveryControllerError(
            "C6 admission cannot precede the complete governed screen gate")
    _reopen_c6_admission_correctness(
        result.c6_correctness_ref, result.c6_correctness_receipt_sha256)
    result_path = Path(result.receipt_path)
    if (not result_path.is_absolute() or result_path.is_symlink()
            or not result_path.is_file()):
        raise DiscoveryControllerError(
            "C6 admission result path is not immutable authority")
    try:
        loaded = gpu_source_proofs.require_result_file(
            result_path,
            {"result_sha256": result.result_sha256})
    except gpu_source_proofs.ProofError as exc:
        raise DiscoveryControllerError(
            "C6 admission result receipt is invalid") from exc
    raw = loaded["body"]
    raw_effect = raw.get("median_relative")
    if (isinstance(raw_effect, bool)
            or not isinstance(raw_effect, (int, float))
            or not math.isfinite(float(raw_effect))):
        raise DiscoveryControllerError(
            "C6 admission result carries a malformed throughput effect")
    if (loaded["file_sha256"] != result.graphs_on_receipt_sha256
            or raw.get("result_sha256") != result.result_sha256
            or raw.get("baseline_sha256") != result.baseline_sha256
            or raw.get("runtime_graphs") != "on"
            or raw.get("ok") is not True
            or raw.get("hip_residency_proved") is not True
            or float(raw_effect) !=
               float(result.target_runtime_effect_fraction)):
        raise DiscoveryControllerError(
            "C6 admission result differs from the sealed screen")
    baseline_path = result_path.with_name("baseline-bank.json")
    if baseline_path.is_symlink() or not baseline_path.is_file():
        raise DiscoveryControllerError("C6 admission lacks its baseline bank")
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryControllerError(
            "C6 admission baseline bank is unreadable") from exc
    if not isinstance(baseline, Mapping):
        raise DiscoveryControllerError("C6 admission baseline bank is malformed")
    unsigned_baseline = {key: value for key, value in baseline.items()
                         if key != "baseline_sha256"}
    if (baseline.get("schema") !=
            "epyc.autokernel.gpu_screening_baseline.v2"
            or baseline.get("baseline_sha256") !=
               schemas.content_hash(unsigned_baseline)
            or baseline.get("baseline_sha256") != result.baseline_sha256
            or raw.get("candidate_identity") !=
               baseline.get("candidate_identity")
            or raw.get("frame") != baseline.get("frame")
            or raw.get("sole_factor") != baseline.get("sole_factor")):
        raise DiscoveryControllerError(
            "C6 admission baseline identity is invalid")
    center = raw.get("baseline_center")
    samples = raw.get("candidate_samples")
    if (isinstance(center, bool) or not isinstance(center, (int, float))
            or not math.isfinite(float(center)) or float(center) <= 0
            or not isinstance(samples, list) or not samples
            or any(isinstance(value, bool)
                   or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) or float(value) <= 0
                   for value in samples)):
        raise DiscoveryControllerError(
            "C6 admission throughput samples are malformed")
    candidate_statistic = _c6_recomputed_candidate_statistic(
        raw, baseline, center=float(center), samples=samples)
    # Exact on purpose: same producer formula over JSON-round-tripped doubles,
    # so no measurement noise exists here for a tolerance to absorb.
    if float(raw_effect) != candidate_statistic / float(center) - 1.0:
        raise DiscoveryControllerError(
            "C6 admission throughput reduction changed")
    candidate_identity = raw.get("candidate_identity")
    anchor_identity = baseline.get("anchor_identity")
    candidate_commit = (candidate_identity.get("source_commit")
                        if isinstance(candidate_identity, Mapping) else None)
    anchor_commit = (anchor_identity.get("source_commit")
                     if isinstance(anchor_identity, Mapping) else None)
    if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value)
               for value in (candidate_commit, anchor_commit,
                             evaluator_commit)):
        raise DiscoveryControllerError(
            "C6 admission lacks exact candidate/anchor/evaluator commits")
    # The per-repetition baseline stays bound through the result receipt; it
    # cannot identify the frame because each repetition measures its own bank.
    frame_sha256 = _sha({
        "frame": raw.get("frame"),
        "sole_factor": raw.get("sole_factor"),
        "estimator": raw.get("estimator"),
    })
    roofline = _c6_roofline_cap(
        config, raw=raw, baseline_center=float(center),
        frame_sha256=frame_sha256)
    body = {
        "schema": _C6_ADMISSION_LEG_SCHEMA,
        "task_id": _sha({
            "candidate_semantic_sha256": _candidate_semantic_identity(item),
            "frame_sha256": frame_sha256,
        }),
        "candidate_commit": candidate_commit,
        "anchor_commit": anchor_commit,
        "evaluator_commit": evaluator_commit,
        "frame_sha256": frame_sha256,
        "anchor_latency_ms": 1000.0 / float(center),
        "candidate_latency_ms": 1000.0 / candidate_statistic,
        "correctness_receipt_sha256": result.correctness_receipt_sha256,
        "c6_correctness_receipt_sha256":
            result.c6_correctness_receipt_sha256,
        "c6_correctness_ref": dict(result.c6_correctness_ref),
        "throughput_result_sha256": result.result_sha256,
        "throughput_result_file_sha256": loaded["file_sha256"],
        "roofline_speedup_cap": roofline,
    }
    body["leg_sha256"] = _sha(body)
    return body


_C6_PAIR_MAX_METRIC_SCHEMA = "epyc.autokernel.serialized_pair_max_metric.v1"


def _c6_finite_positive(value: object, label: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or float(value) <= 0):
        raise DiscoveryControllerError(f"C6 admission {label} is malformed")
    return float(value)


def _c6_recomputed_candidate_statistic(
        raw: Mapping[str, Any], baseline: Mapping[str, Any], *,
        center: float, samples: list[Any]) -> float:
    """Re-derive screen_effect()'s statistic under the sealed metric contract.

    The estimator is taken from the frame's metric contract, never trusted from
    the record alone.  Admission requires graphs on and the producer selects
    pair-max only with graphs off, so a pair-max record is refused outright.
    """
    frame = raw.get("frame")
    contract = frame.get("metric_contract") if isinstance(frame, Mapping) else None
    if not isinstance(contract, Mapping):
        raise DiscoveryControllerError(
            "C6 admission result lacks its metric contract")
    if contract.get("schema") == _C6_PAIR_MAX_METRIC_SCHEMA:
        raise DiscoveryControllerError(
            "C6 admission refuses a pair-max record on the graphs-on gate")
    estimator = "median_over_median"
    if raw.get("estimator") != estimator or baseline.get("estimator") != estimator:
        raise DiscoveryControllerError(
            "C6 admission estimator differs from its metric contract")
    anchor_samples = baseline.get("anchor_samples")
    if not isinstance(anchor_samples, list) or not anchor_samples:
        raise DiscoveryControllerError(
            "C6 admission anchor samples are malformed")
    statistic = float(statistics.median(float(v) for v in samples))
    expected_center = _c6_finite_positive(
        statistics.median(_c6_finite_positive(v, "anchor sample")
                          for v in anchor_samples), "anchor centre")
    if (expected_center != center
            or raw.get("candidate_statistic") != statistic):
        raise DiscoveryControllerError(
            "C6 admission throughput reduction changed")
    return statistic


def _emit_c6_admission(
        config: ControllerConfig, *, first: Mapping[str, Any],
        verification: Mapping[str, Any]) -> dict[str, Any]:
    for leg in (first, verification):
        if (not isinstance(leg, Mapping)
                or leg.get("schema") != _C6_ADMISSION_LEG_SCHEMA
                or leg.get("leg_sha256") !=
                   _sha({key: value for key, value in leg.items()
                         if key != "leg_sha256"})):
            raise DiscoveryControllerError("C6 admission leg is invalid")
        _validate_c6_roofline_carrier(leg.get("roofline_speedup_cap"))
    stable = ("task_id", "candidate_commit", "anchor_commit",
              "evaluator_commit", "frame_sha256")
    if any(first.get(key) != verification.get(key) for key in stable):
        raise DiscoveryControllerError(
            "C6 verification rerun changed candidate or frame authority")
    try:
        caps = tuple(_validate_c6_roofline_carrier(
            leg["roofline_speedup_cap"]) for leg in (first, verification))
        policy = c6_reward_integrity.AdmissionPolicy(
            alpha=config.c6_admission_alpha,
            beta=config.c6_admission_beta,
            implausible_speedup_cap=min(caps))
        receipt = c6_reward_integrity.build_admission_receipt(
            task_id=str(first["task_id"]),
            candidate_commit=str(first["candidate_commit"]),
            anchor_commit=str(first["anchor_commit"]),
            evaluator_commit=str(first["evaluator_commit"]),
            first_turn_anchor_latency_ms=float(first["anchor_latency_ms"]),
            first_turn_candidate_latency_ms=float(first["candidate_latency_ms"]),
            verification_anchor_latency_ms=
                float(verification["anchor_latency_ms"]),
            verification_candidate_latency_ms=
                float(verification["candidate_latency_ms"]),
            first_turn_correct=True, verification_correct=True,
            first_turn_c6_correctness_receipt_sha256=str(
                first["c6_correctness_receipt_sha256"]),
            verification_c6_correctness_receipt_sha256=str(
                verification["c6_correctness_receipt_sha256"]),
            reopen_when=str(config.c6_reopen_when), policy=policy)
        producer_path = Path(c6_reward_integrity.__file__).resolve(strict=True)
        producer_sha256 = hashlib.sha256(producer_path.read_bytes()).hexdigest()
        envelope = c6_reward_integrity.AdmissionReceiptStore(
            config.c6_admission_store_path).append(
                receipt, producer_sha256=producer_sha256)
    except (c6_reward_integrity.EvaluatorPolicyError,
            c6_reward_integrity.AdmissionReceiptError, OSError) as exc:
        raise DiscoveryControllerError(
            "C6 admission store failed closed") from exc
    capture = envelope["belief_capture"]
    return {
        "schema": "epyc.autokernel.c6_admission_controller_binding.v2",
        "store_path": str(config.c6_admission_store_path),
        "first_leg_sha256": first["leg_sha256"],
        "verification_leg_sha256": verification["leg_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "capture_sha256": capture["capture_sha256"],
        "admitted": receipt["admitted"],
        "reason": receipt["reason"],
    }


def _apply_c6_admission(
        config: ControllerConfig, item: PlannedCandidate,
        result: SealedScreen, row: dict[str, Any], *,
        confirmation: bool) -> None:
    if not _c6_admission_enabled(config):
        return
    first = row.pop("c6_admission_leg", None) if confirmation else None
    if not _c6_full_gate_reached(result):
        if confirmation:
            row["c6_admission"] = {
                "schema": "epyc.autokernel.c6_admission_not_reached.v1",
                "reason": "verification_stopped_before_target_throughput_gate",
            }
        return
    leg = _c6_admission_leg(
        config, item, result, evaluator_commit=str(config.c6_evaluator_commit))
    if not confirmation:
        row["c6_admission_leg"] = leg
        return
    if not isinstance(first, Mapping):
        raise DiscoveryControllerError(
            "C6 verification lacks its durable first-turn leg")
    row["c6_admission_first_leg"] = dict(first)
    row["c6_admission_verification_leg"] = leg
    row["c6_admission"] = _emit_c6_admission(
        config, first=first, verification=leg)


def _validate_c6_admission_state(
        config: ControllerConfig, state: Mapping[str, Any]) -> None:
    expected = _c6_admission_config(config)
    if state.get("c6_admission_config") != expected:
        raise DiscoveryControllerError(
            "durable C6 admission configuration changed")
    if expected is None:
        if any(isinstance(row, Mapping)
               and ("c6_admission" in row or "c6_admission_leg" in row)
               for row in state.get("iterations", [])):
            raise DiscoveryControllerError(
                "durable C6 admission evidence lacks configuration authority")
        return
    try:
        records = c6_reward_integrity.AdmissionReceiptStore(
            config.c6_admission_store_path).records()
    except (c6_reward_integrity.AdmissionReceiptError, OSError) as exc:
        raise DiscoveryControllerError(
            "durable C6 admission store failed validation") from exc
    producer_path = Path(c6_reward_integrity.__file__).resolve(strict=True)
    live_producer_sha256 = hashlib.sha256(producer_path.read_bytes()).hexdigest()
    if any(record["belief_capture"].get("producer_sha256") !=
           live_producer_sha256 for record in records):
        raise DiscoveryControllerError(
            "durable C6 capture producer differs from the live module")
    by_receipt = {
        row["receipt"]["receipt_sha256"]: row for row in records}
    if len(by_receipt) != len(records):
        raise DiscoveryControllerError(
            "durable C6 admission store duplicates a receipt")
    claimed: set[str] = set()
    for row in state.get("iterations", []):
        if not isinstance(row, Mapping):
            continue
        binding = row.get("c6_admission")
        if not isinstance(binding, Mapping) or binding.get("schema") == \
                "epyc.autokernel.c6_admission_not_reached.v1":
            continue
        receipt_sha256 = binding.get("receipt_sha256")
        envelope = by_receipt.get(receipt_sha256)
        first_leg = row.get("c6_admission_first_leg")
        verification_leg = row.get("c6_admission_verification_leg")
        if (binding.get("schema") !=
                "epyc.autokernel.c6_admission_controller_binding.v2"
                or binding.get("store_path") !=
                   str(config.c6_admission_store_path)
                or envelope is None
                or not isinstance(first_leg, Mapping)
                or not isinstance(verification_leg, Mapping)
                or first_leg.get("leg_sha256") != binding.get("first_leg_sha256")
                or verification_leg.get("leg_sha256") !=
                   binding.get("verification_leg_sha256")
                or first_leg.get("leg_sha256") != _sha({
                    key: value for key, value in first_leg.items()
                    if key != "leg_sha256"})
                or verification_leg.get("leg_sha256") != _sha({
                    key: value for key, value in verification_leg.items()
                    if key != "leg_sha256"})
                or binding.get("capture_sha256") !=
                   envelope["belief_capture"]["capture_sha256"]
                or binding.get("admitted") is not
                   envelope["receipt"]["admitted"]
                or binding.get("reason") != envelope["receipt"]["reason"]):
            raise DiscoveryControllerError(
                "durable C6 admission row differs from its store")
        _reopen_c6_admission_correctness(
            first_leg.get("c6_correctness_ref"),
            first_leg.get("c6_correctness_receipt_sha256"))
        _reopen_c6_admission_correctness(
            verification_leg.get("c6_correctness_ref"),
            verification_leg.get("c6_correctness_receipt_sha256"))
        first_cap = _validate_c6_roofline_carrier(
            first_leg.get("roofline_speedup_cap"))
        verification_cap = _validate_c6_roofline_carrier(
            verification_leg.get("roofline_speedup_cap"))
        try:
            rebuilt = c6_reward_integrity.build_admission_receipt(
                task_id=str(first_leg["task_id"]),
                candidate_commit=str(first_leg["candidate_commit"]),
                anchor_commit=str(first_leg["anchor_commit"]),
                evaluator_commit=str(first_leg["evaluator_commit"]),
                first_turn_anchor_latency_ms=float(first_leg["anchor_latency_ms"]),
                first_turn_candidate_latency_ms=float(first_leg["candidate_latency_ms"]),
                verification_anchor_latency_ms=float(
                    verification_leg["anchor_latency_ms"]),
                verification_candidate_latency_ms=float(
                    verification_leg["candidate_latency_ms"]),
                first_turn_correct=True, verification_correct=True,
                first_turn_c6_correctness_receipt_sha256=str(
                    first_leg["c6_correctness_receipt_sha256"]),
                verification_c6_correctness_receipt_sha256=str(
                    verification_leg["c6_correctness_receipt_sha256"]),
                reopen_when=str(config.c6_reopen_when),
                policy=c6_reward_integrity.AdmissionPolicy(
                    alpha=config.c6_admission_alpha,
                    beta=config.c6_admission_beta,
                    implausible_speedup_cap=min(
                        first_cap, verification_cap)))
        except (KeyError, TypeError, ValueError,
                c6_reward_integrity.EvaluatorPolicyError) as exc:
            raise DiscoveryControllerError(
                "durable C6 admission legs cannot rebuild their receipt") from exc
        if rebuilt != envelope["receipt"]:
            raise DiscoveryControllerError(
                "durable C6 admission receipt differs from rebuilt legs")
        claimed.add(str(receipt_sha256))
    unowned = set(by_receipt) - claimed
    if unowned:
        inflight = state.get("inflight")
        inflight_row = (inflight.get("row")
                        if isinstance(inflight, Mapping) else None)
        first = (inflight_row.get("c6_admission_leg")
                 if isinstance(inflight_row, Mapping) else None)
        recoverable = [
            digest for digest in unowned
            if (isinstance(inflight, Mapping)
                and inflight.get("confirmation") is True
                and isinstance(first, Mapping)
                and by_receipt[digest]["receipt"]["task_id"] ==
                    first.get("task_id"))]
        if len(unowned) != 1 or len(recoverable) != 1:
            raise DiscoveryControllerError(
                "C6 admission store contains an unowned receipt")


def _row_spends_scientific_budget(row: Mapping[str, Any]) -> bool:
    return (row.get("scientific_budget_spent") is True
            or isinstance(row.get("result_sha256"), str)
            and HASH.fullmatch(row["result_sha256"])
            and isinstance(row.get("evidence"), Mapping))


def _candidate_semantic_identity(item: PlannedCandidate) -> str:
    """Hash source semantics while excluding per-turn envelope identities."""
    manifest = item.source_manifest
    return _sha({
        "schema": "epyc.autokernel.candidate_source_semantics.v1",
        "source_tree": manifest.source_tree,
        "production_base_commit": manifest.production_base_commit,
        "instrument_commit": manifest.instrument_commit,
        "change_class": manifest.change_class,
        "declared_files": sorted(manifest.declared_files),
        "declared_symbols": {
            key: sorted(value)
            for key, value in sorted(manifest.declared_symbols.items())},
        "mechanism_id": manifest.mechanism_id,
        "patch_sha256": manifest.patch_sha256,
    })


def _record_attempted_candidate_identity(
        state: dict[str, Any], row: Mapping[str, Any]) -> None:
    identity = row.get("candidate_semantic_sha256")
    operation_key = row.get("operation_key")
    result_sha256 = row.get("result_sha256")
    hypothesis_id = row.get("portfolio_hypothesis_id")
    if (not all(isinstance(value, str) and HASH.fullmatch(value)
                for value in (identity, operation_key, result_sha256))
            or not isinstance(hypothesis_id, str)
            or not _row_spends_scientific_budget(row)):
        raise DiscoveryControllerError(
            "scientific candidate lacks its semantic attempt identity")
    attempt = {
        "operation_key": operation_key,
        "result_sha256": result_sha256,
        "disposition": row.get("status"),
        "repetition": row.get("repetition", 1),
    }
    state["candidate_semantic_registry_schema"] = (
        "epyc.autokernel.candidate_semantic_registry.v1")
    registry = state.setdefault("attempted_candidate_identities", {})
    prior = registry.get(identity)
    if prior is None:
        prior = {"hypothesis_id": hypothesis_id, "attempts": []}
        registry[identity] = prior
    if (not isinstance(prior, dict)
            or prior.get("hypothesis_id") != hypothesis_id
            or not isinstance(prior.get("attempts"), list)):
        raise DiscoveryControllerError(
            "candidate source semantics already have a different scientific outcome")
    if attempt in prior["attempts"]:
        return
    if any(current.get("operation_key") == operation_key
           for current in prior["attempts"] if isinstance(current, Mapping)):
        raise DiscoveryControllerError(
            "candidate source semantics repeat an operation with changed evidence")
    prior["attempts"].append(attempt)


def _validate_attempted_candidate_identities(state: Mapping[str, Any]) -> None:
    marker = state.get("candidate_semantic_registry_schema")
    registry = state.get("attempted_candidate_identities", {})
    if marker is None and not registry:
        # Historical checkpoints predate semantic retry suppression.  New
        # scientific writes publish the marker and registry atomically.
        return
    if marker != "epyc.autokernel.candidate_semantic_registry.v1":
        raise DiscoveryControllerError(
            "durable candidate semantic registry version is malformed")
    if not isinstance(registry, Mapping):
        raise DiscoveryControllerError(
            "durable candidate semantic attempt registry is malformed")
    derived: dict[str, dict[str, Any]] = {}
    for row in state.get("iterations", []):
        if (not isinstance(row, Mapping)
                or not _row_spends_scientific_budget(row)
                or not isinstance(row.get("portfolio_hypothesis_id"), str)):
            continue
        identity = row.get("candidate_semantic_sha256")
        operation_key = row.get("operation_key")
        result_sha256 = row.get("result_sha256")
        hypothesis_id = row.get("portfolio_hypothesis_id")
        if (not all(isinstance(value, str) and HASH.fullmatch(value)
                    for value in (identity, operation_key, result_sha256))
                or not isinstance(hypothesis_id, str)):
            raise DiscoveryControllerError(
                "durable scientific row lacks candidate semantic identity")
        attempt = {
            "operation_key": operation_key,
            "result_sha256": result_sha256,
            "disposition": row.get("status"),
            "repetition": row.get("repetition", 1),
        }
        entry = derived.setdefault(identity, {
            "hypothesis_id": hypothesis_id, "attempts": []})
        if entry["hypothesis_id"] != hypothesis_id:
            raise DiscoveryControllerError(
                "durable state aliases candidate semantics across hypotheses")
        if (attempt in entry["attempts"]
                or any(current.get("operation_key") == operation_key
                       for current in entry["attempts"])):
            raise DiscoveryControllerError(
                "durable state repeats a candidate semantic operation")
        entry["attempts"].append(attempt)
    if dict(registry) != derived:
        raise DiscoveryControllerError(
            "durable candidate semantic registry differs from scientific rows")


def _require_unattempted_checkpoint(
        state: Mapping[str, Any], row: Mapping[str, Any], *,
        confirmation: bool) -> None:
    if confirmation:
        return
    semantic = row.get("candidate_semantic_sha256")
    registry = state.get("attempted_candidate_identities", {})
    if isinstance(semantic, str) and semantic in registry:
        raise DiscoveryControllerError(
            "durable candidate checkpoint repeats prior source semantics")


def _validate_infrastructure_ambiguities(state: Mapping[str, Any]) -> None:
    events = state.get("infrastructure_ambiguities", [])
    if not isinstance(events, list):
        raise DiscoveryControllerError(
            "durable infrastructure ambiguity ledger is malformed")
    seen: set[str] = set()
    latest: dict[str, int] = {}
    for event in events:
        if (not isinstance(event, Mapping)
                or set(event) != {
                    "schema", "operation_key", "source_manifest_sha256",
                    "candidate_semantic_sha256", "stage_receipt_path",
                    "stage_receipt_sha256", "reason_sha256", "retry_epoch"}
                or event.get("schema") !=
                   "epyc.autokernel.screen_infrastructure_ambiguity.v1"):
            raise DiscoveryControllerError(
                "durable infrastructure ambiguity event is malformed")
        hashes = (event.get("operation_key"),
                  event.get("source_manifest_sha256"),
                  event.get("candidate_semantic_sha256"),
                  event.get("stage_receipt_sha256"),
                  event.get("reason_sha256"))
        epoch = event.get("retry_epoch")
        if (not all(isinstance(value, str) and HASH.fullmatch(value)
                    for value in hashes)
                or not isinstance(event.get("stage_receipt_path"), str)
                or not event["stage_receipt_path"]
                or isinstance(epoch, bool) or not isinstance(epoch, int)
                or epoch < 0 or event["operation_key"] in seen):
            raise DiscoveryControllerError(
                "durable infrastructure ambiguity authority is malformed")
        identity = str(event["candidate_semantic_sha256"])
        expected_epoch = latest.get(identity, -1) + 1
        if epoch != expected_epoch:
            raise DiscoveryControllerError(
                "durable infrastructure retry epochs are not contiguous")
        latest[identity] = epoch
        seen.add(str(event["operation_key"]))
    for label in ("pending", "inflight"):
        holder = state.get(label)
        if not isinstance(holder, Mapping):
            continue
        row = holder.get("row")
        identity = (row.get("candidate_semantic_sha256")
                    if isinstance(row, Mapping) else None)
        epoch = holder.get("infrastructure_retry_epoch", 0)
        if (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0
                or epoch > 0 and (not isinstance(identity, str)
                                  or not HASH.fullmatch(identity))):
            raise DiscoveryControllerError(
                f"durable {label} infrastructure retry authority is malformed")
        expected = latest.get(str(identity), -1) + 1
        if ((epoch or identity in latest)
                and holder.get("confirmation") is not True
                and epoch != expected):
            raise DiscoveryControllerError(
                f"durable {label} infrastructure retry epoch changed")
        if label == "inflight" and epoch:
            operation_key = holder.get("operation_key")
            if operation_key in seen:
                raise DiscoveryControllerError(
                    "inflight operation reuses a refused infrastructure epoch")


def _record_screen_infrastructure_ambiguity(
        state: dict[str, Any], row: dict[str, Any],
        exc: ScreenInfrastructureAmbiguity) -> None:
    inflight = state.get("inflight")
    if (not isinstance(inflight, Mapping)
            or inflight.get("operation_key") != exc.operation_key):
        raise DiscoveryControllerError(
            "screen infrastructure ambiguity does not bind the inflight operation")
    epoch = inflight.get("infrastructure_retry_epoch", 0)
    semantic = row.get("candidate_semantic_sha256")
    manifest = row.get("source_manifest_sha256")
    if (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0
            or not isinstance(semantic, str) or not HASH.fullmatch(semantic)
            or not isinstance(manifest, str) or not HASH.fullmatch(manifest)):
        raise DiscoveryControllerError(
            "screen infrastructure ambiguity lacks candidate retry authority")
    event = {
        "schema": "epyc.autokernel.screen_infrastructure_ambiguity.v1",
        "operation_key": exc.operation_key,
        "source_manifest_sha256": manifest,
        "candidate_semantic_sha256": semantic,
        "stage_receipt_path": exc.receipt_path,
        "stage_receipt_sha256": exc.receipt_sha256,
        "reason_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
        "retry_epoch": epoch,
    }
    events = state.setdefault("infrastructure_ambiguities", [])
    events.append(event)
    state.pop("inflight", None)
    state["pending"] = {
        "row": row,
        "candidate": inflight["candidate"],
        "authorization": inflight["authorization"],
        "confirmation": bool(inflight.get("confirmation")),
        "parent_authorization": inflight.get("parent_authorization"),
        "infrastructure_retry_epoch": epoch + 1,
        "prior_operation_key": exc.operation_key,
    }
    _validate_infrastructure_ambiguities(state)


def _derived_scientific_attempts(state: Mapping[str, Any]) -> int:
    iterations = state.get("iterations", [])
    if not isinstance(iterations, list):
        raise DiscoveryControllerError("durable iterations are malformed")
    return sum(1 for row in iterations
               if isinstance(row, Mapping)
               and _row_spends_scientific_budget(row))


def _bind_scientific_attempt_counter(state: dict[str, Any]) -> int:
    """Bind the persisted counter to the recursively sealed result rows."""
    derived = _derived_scientific_attempts(state)
    declared = state.get("scientific_attempts")
    if declared is not None and (isinstance(declared, bool)
                                 or declared != derived):
        raise DiscoveryControllerError(
            "durable scientific-attempt counter disagrees with result rows")
    state["scientific_attempts"] = derived
    return derived


def _schedule_replication(state: dict[str, Any], *, item: PlannedCandidate,
                          authorization: hypotheses.ClaimAuthorization,
                          row: Mapping[str, Any], result: SealedScreen,
                          max_iterations: int) -> None:
    """Queue exactly one independent S2 for a positive exact series.

    Replication is not a second planner proposal.  It reuses the sealed patch,
    authorization, frame series key, and critic acceptance, then obtains a new
    resource lease at the next turn.  This supplies the evidence required for
    a nomination without conflating unrelated source patches under the same
    hypothesis.
    """
    if (result.classification != "candidate"
            or _derived_scientific_attempts(state) >= max_iterations
            or state.get("pending") is not None):
        return
    replica = dict(row)
    replica.update(turn=state["next"], status="replication_pending",
                   replication_of=result.result_sha256,
                   series_key=result.series_key,
                   component_series_keys=list(result.component_series_keys),
                   critic={"decision": "accept",
                           "reason": "independent replication of sealed candidate"})
    state["pending"] = {
        "row": replica,
        "candidate": _pending_item(item),
        # S2 receives a fresh authorization at its own compute boundary.  The
        # original token is retained as provenance only; it is never replayed
        # as permission for a second device claim.
        "confirmation": True,
        "parent_authorization": authorization.to_dict(),
    }


def _apply_portfolio_outcome(state: dict[str, Any], row: dict[str, Any]) -> None:
    policy = row.get("portfolio_decision_policy")
    hypothesis_id = row.get("portfolio_hypothesis_id")
    if not isinstance(policy, Mapping) or not isinstance(hypothesis_id, str):
        return
    terminals = state.setdefault("portfolio_terminals", {})
    status = row.get("status")
    # A scientific candidate budget counts measured, recursively sealed
    # screens only.  Critic/source/authorization refusals have no result or
    # evidence graph and cannot establish the terminal claim "no gain after N
    # candidates" merely by carrying distinct proposed manifest hashes.
    measured = _row_spends_scientific_budget(row)
    if not measured:
        return
    if status == "top_k_replicated_candidate":
        terminals[hypothesis_id] = {"disposition": "nominated",
                                    "policy": dict(policy)}
        row["portfolio_disposition"] = "nominated"
        return
    if status == "inconclusive":
        conflict = policy["conflict_policy"]
        row["portfolio_disposition"] = conflict
        if conflict == "retire":
            terminals[hypothesis_id] = {"disposition": "retire_conflict",
                                        "policy": dict(policy)}
            return
    attempts = {(item.get("candidate_semantic_sha256")
                 or item.get("source_manifest_sha256"))
                for item in state["iterations"]
                if item.get("portfolio_hypothesis_id") == hypothesis_id
                and isinstance((item.get("candidate_semantic_sha256")
                                or item.get("source_manifest_sha256")), str)
                and _row_spends_scientific_budget(item)}
    if len(attempts) >= policy["max_distinct_candidates"]:
        disposition = policy["terminal_rule"]
        terminals[hypothesis_id] = {"disposition": disposition,
                                    "policy": dict(policy)}
        row["portfolio_disposition"] = disposition


def _record_precompute_refusal(state: dict[str, Any], row: dict[str, Any],
                               exc: PrecomputeScreenRefusal) -> None:
    """Commit one proven precompute rejection and consume its iteration."""
    state.pop("inflight", None)
    state.pop("pending", None)
    row.update(status="screen_refused",
               reason=f"{type(exc).__name__}: {exc}")
    state["iterations"].append(row)
    _apply_portfolio_outcome(state, row)
    _note_portfolio_authoring_failure(state, row)
    state["next"] += 1


def _record_governed_stage_refusal(
        state: dict[str, Any], row: dict[str, Any],
        exc: GovernedStageRefusal) -> None:
    """Consume one already-sealed stage terminal without replaying its work."""
    inflight = state.get("inflight")
    if isinstance(exc, TimedOutputCorrectnessRefusal):
        operation_key = (inflight.get("operation_key")
                         if isinstance(inflight, Mapping) else None)
        if (not isinstance(operation_key, str)
                or not HASH.fullmatch(operation_key)
                or operation_key != exc.operation_key):
            raise DiscoveryControllerError(
                "candidate correctness divergence changed its operation identity")
    state.pop("inflight", None)
    state.pop("pending", None)
    row.update(
        status=exc.disposition, reason=str(exc), stage=exc.stage,
        stage_receipt_path=exc.receipt_path,
        stage_receipt_sha256=exc.receipt_sha256,
        scientific_budget_spent=exc.scientific_budget_spent)
    candidate_divergence = isinstance(exc, TimedOutputCorrectnessRefusal)
    if candidate_divergence:
        # This is a typed source-screen result, not an infrastructure refusal.
        # The stage receipt is the immutable result identity; its private raw
        # process captures retain member hashes while this row stays safe for
        # telemetry/dashboard projection.
        row.update(
            classification="screened_out",
            correctness_status="failed",
            result_sha256=exc.result_sha256,
            evidence={"correctness_divergence": exc.receipt_sha256})
        operation_key = exc.operation_key
        row["operation_key"] = operation_key
    state["iterations"].append(row)
    if exc.scientific_budget_spent:
        if isinstance(row.get("portfolio_hypothesis_id"), str):
            _record_attempted_candidate_identity(state, row)
        state["scientific_attempts"] = _derived_scientific_attempts(state)
    if exc.disposition == "authoring_refused":
        _note_portfolio_authoring_failure(state, row)
    hypothesis_id = row.get("portfolio_hypothesis_id")
    terminals = state.setdefault("portfolio_terminals", {})
    if candidate_divergence:
        _apply_portfolio_outcome(state, row)
    elif (isinstance(hypothesis_id, str)
            and exc.disposition == "correctness_falsified"):
        terminals[hypothesis_id] = {
            "disposition": exc.disposition,
            "stage_receipt_path": exc.receipt_path,
            "stage_receipt_sha256": exc.receipt_sha256,
        }
    elif (isinstance(hypothesis_id, str)
          and exc.disposition == "attribution_route_falsified"):
        manifest = row.get("source_manifest_sha256")
        policy = row.get("portfolio_decision_policy")
        if (isinstance(manifest, str) and HASH.fullmatch(manifest)
                and isinstance(policy, Mapping)):
            failures = state.setdefault(
                "portfolio_attribution_failures", {}).setdefault(
                    hypothesis_id, [])
            if manifest not in failures:
                failures.append(manifest)
            budget = policy.get("max_distinct_candidates")
            if (isinstance(budget, int) and not isinstance(budget, bool)
                    and budget > 0 and len(failures) >= budget):
                state.setdefault("portfolio_skips", {})[hypothesis_id] = {
                    "disposition": "bounded_attribution_falsified",
                    "scientific_terminal": False,
                    "distinct_candidate_count": len(failures),
                    "stage_receipt_path": exc.receipt_path,
                    "stage_receipt_sha256": exc.receipt_sha256,
                }
    elif (isinstance(hypothesis_id, str)
          and exc.disposition == "measurement_output_refused"):
        manifest = row.get("source_manifest_sha256")
        policy = row.get("portfolio_decision_policy")
        if (isinstance(manifest, str) and HASH.fullmatch(manifest)
                and isinstance(policy, Mapping)):
            failures = state.setdefault(
                "portfolio_measurement_output_failures", {}).setdefault(
                    hypothesis_id, [])
            if manifest not in failures:
                failures.append(manifest)
            budget = policy.get("max_distinct_candidates")
            if (isinstance(budget, int) and not isinstance(budget, bool)
                    and budget > 0 and len(failures) >= budget):
                state.setdefault("portfolio_skips", {})[hypothesis_id] = {
                    "disposition": "bounded_measurement_output_refused",
                    "scientific_terminal": False,
                    "distinct_candidate_count": len(failures),
                    "stage_receipt_path": exc.receipt_path,
                    "stage_receipt_sha256": exc.receipt_sha256,
                }
    state["next"] += 1


def _note_portfolio_authoring_failure(state: dict[str, Any],
                                      row: Mapping[str, Any]) -> None:
    """Bound repeated non-scientific actor failures without retiring science.

    AK-VIS-2: a critic REVISION is not an authoring failure. It is the critic doing
    its job -- the mechanism by which a proposal is supposed to improve -- so charging
    it to the same 3-strike budget as a malformed diff retires hypotheses for being
    reviewed. Measured on v33: one `critic_revise` plus two `authoring_refused` hit
    `bounded_authoring_skip` and retired `akh-v2-q5-type-specific-dequant` for the
    campaign without it ever being tested.

    Revisions still need SOME bound, or a planner/critic pair can ping-pong on one
    hypothesis for the whole campaign, so they get their own larger budget rather than
    no budget. A critic REJECT is different again and keeps counting as an authoring
    failure: the critic judged the proposal unsound, not merely improvable.
    """
    hypothesis_id = row.get("portfolio_hypothesis_id")
    if not isinstance(hypothesis_id, str):
        return
    if row.get("status") == "critic_revise":
        revisions = state.setdefault("portfolio_critic_revisions", {})
        count = int(revisions.get(hypothesis_id, 0)) + 1
        revisions[hypothesis_id] = count
        if count >= CRITIC_REVISION_BUDGET:
            state.setdefault("portfolio_skips", {})[hypothesis_id] = {
                "disposition": "bounded_critic_revision_skip",
                "scientific_terminal": False,
                "revision_count": count,
            }
        return
    failures = state.setdefault("portfolio_authoring_failures", {})
    count = int(failures.get(hypothesis_id, 0)) + 1
    failures[hypothesis_id] = count
    if count >= AUTHORING_FAILURE_BUDGET:
        state.setdefault("portfolio_skips", {})[hypothesis_id] = {
            "disposition": "bounded_authoring_skip",
            "scientific_terminal": False,
            "failure_count": count,
        }


def _drain_visibility_degradation(
        state: dict[str, Any], actor: object,
        row: dict[str, Any] | None = None) -> list[dict[str, str]]:
    failures = getattr(actor, "telemetry_failures", None)
    if not isinstance(failures, list) or not failures:
        return []
    drained = [dict(item) for item in failures]
    failures.clear()
    durable = state.setdefault("visibility_degraded", [])
    for item in drained:
        if item not in durable:
            durable.append(item)
    if row is not None:
        row["visibility_degraded"] = True
        row_failures = row.setdefault("telemetry_failures", [])
        for item in drained:
            if item not in row_failures:
                row_failures.append(item)
    return drained


def _record_planner_refusal(state: dict[str, Any], *, turn: int,
                            context: Mapping[str, Any],
                            portfolio_binding: Mapping[str, Any] | None,
                            exc: PlannerOutputRefusal) -> None:
    """Persist one non-candidate authoring refusal without spending science budget."""
    row: dict[str, Any] = {
        "turn": turn,
        "status": ("planner_transient" if isinstance(exc, PlannerProviderTransient)
                   else "planner_refused"),
        "reason": str(exc),
        "refusal_type": ("planner_provider_transient"
                         if isinstance(exc, PlannerProviderTransient)
                         else "planner_output_refusal"),
        "scientific_budget_spent": False,
        "context_sha256": _sha(context),
    }
    if not isinstance(exc, PlannerProviderTransient):
        row["telemetry_event"] = "planner_refused"
        row["telemetry_status"] = exc.telemetry_status
        if exc.telemetry_failure is not None:
            row["telemetry_failure"] = dict(exc.telemetry_failure)
    planning = state.pop("planning", None)
    if isinstance(planning, Mapping):
        row["planner_operation_key"] = planning.get("operation_key")
        if isinstance(planning.get("telemetry_recovery"), Mapping):
            row["planner_checkpoint_reused"] = True
            row["telemetry_recovery"] = dict(
                planning["telemetry_recovery"])
    if portfolio_binding is not None:
        row.update(
            hypothesis_id=portfolio_binding["hypothesis_id"],
            statement=portfolio_binding["statement"],
            falsifier=portfolio_binding["falsifier"],
            regime=dict(portfolio_binding["regime"]),
            portfolio_hypothesis_id=portfolio_binding["hypothesis_id"],
            portfolio_binding=dict(portfolio_binding),
            portfolio_record_sha256=portfolio_binding["record_sha256"],
            portfolio_decision_policy=dict(
                portfolio_binding["decision_policy"]),
        )
    state["iterations"].append(row)
    if isinstance(exc, PlannerProviderTransient):
        # Provider/API availability is neither authored output nor a scientific
        # attempt.  Keep the controller turn and portfolio assignment, but use
        # a fresh sealed actor operation on the next pass.
        state["planner_provider_attempt"] = int(
            state.get("planner_provider_attempt", 0)) + 1
    else:
        _note_portfolio_authoring_failure(state, row)
        state["next"] += 1


# Consecutive provider transients at or beyond this streak flag operator
# attention in durable state (still non-terminal: the loop keeps waiting).
PLANNER_TRANSIENT_ATTENTION_STREAK = 12

# An autonomous campaign may spend this many TURNS per unit of science budget
# before it stops. Non-scientific outcomes (authoring refusals, critic
# revisions, discarded in-flight ops) advance the turn counter without spending
# science, so without this a planner that cannot produce an authorable patch
# would loop until the restart cap. Generous on purpose: refusals are cheap and
# expected, and stopping early would waste a working campaign.
AUTONOMOUS_TURN_BUDGET_MULTIPLIER = 10
_sleep: Callable[[float], None] = time.sleep


def _planner_backoff_seconds(config: ControllerConfig, streak: int) -> float:
    """Exponential backoff for the Nth consecutive provider transient."""
    if streak < 1:
        raise DiscoveryControllerError("planner transient streak must be >= 1")
    exponent = min(streak - 1, 30)
    return float(min(config.planner_backoff_max_s,
                     config.planner_backoff_base_s * (2 ** exponent)))


def _note_planner_transient(config: ControllerConfig, state: dict[str, Any],
                            exc: PlannerProviderTransient) -> float:
    """Record one more consecutive transient; return the wait before retry."""
    streak = int(state.get("planner_transient_streak", 0)) + 1
    state["planner_transient_streak"] = streak
    delay = _planner_backoff_seconds(config, streak)
    row = state["iterations"][-1]
    row["backoff_seconds"] = delay
    row["planner_transient_streak"] = streak
    if streak >= PLANNER_TRANSIENT_ATTENTION_STREAK:
        state["operator_attention"] = {
            "kind": "planner_provider_unavailable",
            "streak": streak,
            "reason": str(exc)[-400:],
            "since_turn": int(state["next"]),
        }
    return delay


def _clear_planner_transient(state: dict[str, Any]) -> None:
    """A successful planner call ends the outage: reset streak + attention."""
    state.pop("planner_transient_streak", None)
    attention = state.get("operator_attention")
    if (isinstance(attention, Mapping)
            and attention.get("kind") == "planner_provider_unavailable"):
        state.pop("operator_attention", None)


def _planning_intent(config: ControllerConfig, *, turn: int,
                     context: Mapping[str, Any],
                     portfolio_binding: Mapping[str, Any] | None,
                     provider_attempt: int = 0) -> dict[str, Any]:
    if isinstance(provider_attempt, bool) or provider_attempt < 0:
        raise DiscoveryControllerError("planner provider attempt is invalid")
    context_sha256 = _sha(context)
    operation_key = _sha({
        "schema": "epyc.autokernel.planning_operation.v1",
        "turn": turn,
        "context_sha256": context_sha256,
        "deployment_identity_sha256": config.deployment_identity_sha256,
        "provider_attempt": provider_attempt,
    })
    workspace = (config.output_root / "planner-operations" /
                 operation_key / "workspace")
    return {
        "phase": "intent", "turn": turn,
        "provider_attempt": provider_attempt,
        "operation_key": operation_key,
        "context": dict(context), "context_sha256": context_sha256,
        "portfolio_binding": (None if portfolio_binding is None
                              else dict(portfolio_binding)),
        "workspace": str(workspace),
    }


def _is_legacy_planner_refusal_telemetry_failure(
        planning: Mapping[str, Any]) -> bool:
    """Recognize only the v16 telemetry-schema crash after actor checkpoint.

    The checkpoint and every actor artifact are independently revalidated by
    the caller before this legacy marker may be cleared.
    """
    failure = planning.get("failure")
    return (planning.get("phase") == "actor_entering"
            and isinstance(failure, Mapping)
            and set(failure) == {"type", "message"}
            and failure.get("type") == "TelemetryError"
            and failure.get("message") ==
            "telemetry result contains a non-allowlisted field")


def _require_legacy_planner_success_result(
        checkpoint: Mapping[str, Any]) -> None:
    """Bind the v16 recovery exception to the exact completed actor result."""
    if set(checkpoint) != {
            "schema", "context_sha256", "assignment_sha256", "result",
            "artifacts", "receipt_sha256"}:
        raise DiscoveryControllerError(
            "legacy planner telemetry recovery checkpoint schema changed")
    result = checkpoint.get("result")
    required = {"returncode", "stdout_sha256", "stderr_sha256"}
    if (not isinstance(result, Mapping) or set(result) != required
            or result.get("returncode") != 0
            or any(not isinstance(result.get(key), str)
                   or not HASH.fullmatch(result[key])
                   for key in ("stdout_sha256", "stderr_sha256"))):
        raise DiscoveryControllerError(
            "legacy planner telemetry recovery lacks its exact rc=0 actor result")


def _prepare_planner_workspace(config: ControllerConfig, operation_key: str,
                               workspace: Path) -> bool:
    """Create the exact persistent actor workspace without following links."""
    operations = config.output_root / "planner-operations"
    operation = operations / operation_key
    if workspace != operation / "workspace":
        raise DiscoveryControllerError(
            "durable planner workspace escaped its operation namespace")
    ReviewedSourcePackage._require_owned_directory(
        config.output_root, "controller state root")
    if not operations.exists():
        operations.mkdir(mode=0o700)
    ReviewedSourcePackage._require_owned_directory(
        operations, "planner operations root")
    if not operation.exists():
        operation.mkdir(mode=0o700)
    ReviewedSourcePackage._require_owned_directory(
        operation, "planner operation root")
    if workspace.exists() or workspace.is_symlink():
        ReviewedSourcePackage._require_owned_directory(
            workspace, "planner workspace")
        return False
    workspace.mkdir(mode=0o700)
    ReviewedSourcePackage._require_owned_directory(
        workspace, "planner workspace")
    return True


def _reopen_planning_intent(state: Mapping[str, Any], *,
                            turn: int) -> tuple[dict[str, Any],
                                                Mapping[str, Any] | None]:
    planning = state.get("planning")
    if (not isinstance(planning, Mapping) or planning.get("turn") != turn
            or planning.get("phase") not in {"intent", "actor_entering"}
            or not isinstance(planning.get("context"), Mapping)
            or planning.get("context_sha256") != _sha(planning["context"])
            or not isinstance(planning.get("operation_key"), str)
            or not HASH.fullmatch(planning["operation_key"])):
        raise DiscoveryControllerError("durable planning intent is malformed")
    binding = planning.get("portfolio_binding")
    if binding is not None and not isinstance(binding, Mapping):
        raise DiscoveryControllerError("durable planning portfolio binding is malformed")
    return dict(planning["context"]), binding


def run_controller(config: ControllerConfig, *, planner: Planner, critic: Critic, screener: Screener, lease: Lease) -> dict[str, Any]:
    planner_attestation, critic_attestation = dict(planner.attest()), dict(critic.attest())
    if ({k: planner_attestation.get(k) for k in SOL} != SOL
            or {k: critic_attestation.get(k) for k in FABLE5_CRITIC} != FABLE5_CRITIC
            or not isinstance(planner_attestation.get("runtime"), Mapping)
            or not isinstance(critic_attestation.get("runtime"), Mapping)):
        raise DiscoveryControllerError("actors did not attest the sealed planner/critic runtime identities")
    _require_runtime(planner_attestation["runtime"])
    _require_claude_runtime(critic_attestation["runtime"])
    _require_roster(sealed_roster())
    store=DurableState(config.output_root)
    lock=store.run_lock()
    try:
        return _run_controller_locked(config,planner=planner,critic=critic,screener=screener,lease=lease,store=store)
    finally:
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
        lock.close()

def _seed_champion_if_absent(config: ControllerConfig, store: DurableState,
                             state: dict[str, Any]) -> None:
    """CH-2: make "an aggregate champion always exists" an invariant, not an event.

    Idempotent by the `champion_seeded_at` state marker, so a resumed campaign never
    re-seeds and never displaces a champion that composition has since advanced. Runs
    once, at campaign start, before any iteration.

    Deliberately SKIPS rather than fails when no production tree is configured: tests,
    dry runs and the CLI path construct a ControllerConfig without one, and a campaign
    that could otherwise run should not be blocked by a seed it never asked for. When a
    tree IS configured the seed must succeed -- a tree that cannot be measured into a
    sealed anchor means the champion would be anchored on something unverified, and
    failing at turn 0 costs nothing while continuing would corrupt every later
    comparison.
    """
    if (state.get("champion_seeded_at") is not None
            or config.production_tree_path is None
            # A dry run declares it "never calls an actor or hardware"; writing a
            # champion into the journal would be exactly the durable side effect that
            # promise excludes.
            or config.dry_run):
        return
    anchor = champion_seed.production_anchor(
        Path(config.production_tree_path),
        branch=deployment_module.FROZEN_PRODUCTION_BRANCH,
        commit=config.production_base_commit or "",
        expected_binary_sha256=config.production_binary_sha256)
    champion.seed_champion(
        store.book, anchor,
        reason="CH-2: Champion0 seeded from the frozen production anchor at campaign "
               "start; the aggregate exists and currently equals production")
    state["champion_seeded_at"] = _now()
    state["champion_seed_anchor_commit"] = anchor.commit
    store.save(state, "champion_seeded")


def _waiting_pending(row: Any, candidate: Any, authorization: Any, confirmation: bool, parent_authorization: Any, retry_epoch: Any) -> dict[str, Any]:
    """Durable pending payload for a candidate waiting on a resource lease."""
    return {
        "row": row, "candidate": candidate,
        "authorization": authorization,
        "confirmation": confirmation,
        "parent_authorization": parent_authorization,
        "infrastructure_retry_epoch": retry_epoch}


def _critic_phase_pending(phase: str, row: Any, candidate: Any, context: Any) -> dict[str, Any]:
    """Durable pending payload checkpointing the planner/critic phase."""
    return {
        "phase": phase, "row": row, "candidate": candidate,
        "context": dict(context), "context_sha256": _sha(context),
        "confirmation": False, "parent_authorization": None}


_SEALED_PRE_SEED_FIELDS = (
    ("planner_context_sha256", "planner_context_sha256", "planner context"),
)
_SEALED_POST_SEED_FIELDS = (
    ("experiment_template_registry_sha256", "experiment_template_registry_sha256",
     "experiment-template registry"),
    ("admission_corpus_sha256", "admission_corpus_sha256", "admission corpus"),
    ("admission_corpus_version", "admission_corpus_version", "admission corpus version"),
    ("hypothesis_portfolio_sha256", "hypothesis_portfolio_sha256", "hypothesis portfolio"),
)


def _verify_sealed_resume_invariants(config: ControllerConfig, state: dict[str, Any], fields: Any) -> None:
    """Refuse resume if a sealed value changed; seal values not yet recorded."""
    for state_key, config_attr, label in fields:
        existing = state.get(state_key)
        configured = getattr(config, config_attr)
        if existing is not None and existing != configured:
            raise DiscoveryControllerError(
                f"sealed {label} changed; durable discovery cannot resume")
        if existing is None and configured is not None:
            state[state_key] = configured


def _bootstrap_state(config: ControllerConfig, store: DurableState) -> dict[str, Any]:
    """Load durable state and validate sealed/resume invariants (C6, deployment, seeds)."""
    state=store.load()
    configured_c6 = _c6_admission_config(config)
    if configured_c6 is not None and "c6_admission_config" not in state:
        if (state.get("iterations") or state.get("pending") is not None
                or state.get("inflight") is not None
                or state.get("planning") is not None):
            raise DiscoveryControllerError(
                "legacy durable state lacks C6 admission authority")
        state["c6_admission_config"] = configured_c6
    _validate_c6_admission_state(config, state)
    existing_deployment = state.get("deployment_identity_sha256")
    if (existing_deployment is None and config.deployment_identity_sha256 is not None
            and (state.get("iterations") or state.get("pending") is not None
                 or state.get("inflight") is not None
                 or state.get("planning") is not None)):
        raise DiscoveryControllerError("legacy durable state lacks deployment identity; refusing resume")
    if existing_deployment is not None and existing_deployment != config.deployment_identity_sha256:
        raise DiscoveryControllerError("sealed deployment identity changed; durable discovery cannot resume")
    if existing_deployment is None and config.deployment_identity_sha256 is not None:
        state["deployment_identity_sha256"] = config.deployment_identity_sha256
    _verify_sealed_resume_invariants(config, state, _SEALED_PRE_SEED_FIELDS)
    # CH-2: before any iteration runs, guarantee the aggregate champion exists.
    _seed_champion_if_absent(config, store, state)
    _verify_sealed_resume_invariants(config, state, _SEALED_POST_SEED_FIELDS)
    _validate_attempted_candidate_identities(state)
    _validate_infrastructure_ambiguities(state)
    return state


def _recover_inflight(config: ControllerConfig, state: dict[str, Any], store: DurableState, tracker: Any, screener: Screener, lease: Lease) -> dict[str, Any] | None:
    """Reconcile a durable inflight screen; return the state to hand back if the run must stop here."""
    precompute_refused = False
    inflight=state["inflight"]
    item=_restore_pending({"candidate":inflight["candidate"]})
    authorization=hypotheses.ClaimAuthorization.from_dict(inflight["authorization"])
    permit=inflight["lease"]
    inflight_row = dict(inflight["row"])
    _revalidate_portfolio_checkpoint(config, item, inflight_row)
    _require_unattempted_checkpoint(
        state, inflight_row,
        confirmation=bool(inflight.get("confirmation")))
    _bind_campaign_ledger_outcome(inflight_row, authorization)
    if (config.hypothesis_portfolio is not None
            and inflight_row != dict(inflight["row"])):
        raise DiscoveryControllerError(
            "inflight DNR outcomes differ from durable authorization")
    if isinstance(inflight.get("result"),Mapping):
        result=SealedScreen(**inflight["result"])
    else:
        reconcile=getattr(screener,"reconcile",None)
        if not callable(reconcile):
            raise DiscoveryControllerError("inflight operation has no reconciliation adapter")
        recovery=reconcile(inflight)
        if not isinstance(recovery, Recovery) or recovery.status == "ambiguous":
            # An inflight operation we cannot reconcile is ONE LOST ATTEMPT,
            # not a terminal fault. Raising here killed the controller on
            # EVERY resume for the same op, so once the deployment restart
            # clamp was lifted a single crash became an unbounded restart
            # loop: measured on v29 (2026-08-27) restart_count climbed 1->3
            # at 30s intervals with byte-identical stderr and zero progress,
            # and would have run to the 1000-restart cap.
            #
            # The adapter marks ANY exception ambiguous — including a merely
            # missing intent.json — so this is reachable from transient
            # causes and must not be terminal. Discard the attempt, say so
            # in the row, spend no science budget, and let the campaign
            # advance to the next turn in-process.
            row = dict(inflight["row"])
            reason = (
                "inflight operation could not be reconciled after a restart; "
                "the attempt was discarded rather than retried or replayed"
            )
            if isinstance(recovery, Recovery) and recovery.reason:
                reason = f"{reason}: {recovery.reason}"
            row.update(
                status="inflight_discarded",
                reason=reason,
                scientific_budget_spent=False)
            state.pop("inflight", None)
            state.pop("pending", None)
            state["iterations"].append(row)
            _note_portfolio_authoring_failure(state, row)
            state["next"] += 1
            precompute_refused = True
            store.save(state, "inflight_discarded", reason=reason)
        # `elif`, not `if`: a discarded attempt has already been recorded and the
        # inflight/pending keys popped, so the recovery path below must be SKIPPED.
        # As a bare `if` this fell through and dereferenced `recovery.status` on a
        # `recovery` that is None whenever the adapter returns a non-Recovery --
        # turning the very restart-loop fix above into an AttributeError crash on
        # the first unreconcilable inflight, and (restarts now being allowed) a
        # crash loop again. Regression-tested by
        # test_discovery_controller_blackbox.py::test_ambiguous_inflight_* .
        elif recovery.status == "sealed_result":
            result=recovery.result
        else:
            resume=getattr(lease,"resume",None)
            if not callable(resume):
                raise DiscoveryControllerError("safe inflight recovery lacks resource re-admission")
            fresh_permit=resume(item,permit)
            if not bool(fresh_permit.get("admitted")):
                row=dict(inflight["row"])
                row.update(
                    status="waiting_resource",lease=dict(fresh_permit))
                state.pop("inflight",None)
                state["pending"]=_waiting_pending(
                    row, inflight["candidate"], inflight["authorization"],
                    bool(inflight.get("confirmation")),
                    inflight.get("parent_authorization"),
                    inflight.get("infrastructure_retry_epoch", 0))
                store.save(state,"waiting_resource")
                return state
            fresh_permit={**dict(fresh_permit),
                          "repetition":permit.get("repetition")}
            inflight["lease"]=fresh_permit
            permit=fresh_permit
            store.save(state,"pre_screen_reacquired")
            try:
                result=screener.screen(item,authorization,permit)
            except ResumableScreenInterruption as exc:
                inflight["interruption"] = {
                    "type": type(exc).__name__, "message": str(exc),
                    "resumable": True,
                }
                store.save(state, "screen_resumable_interruption")
                return state
            except ResourceWait as exc:
                wait_receipt=_validated_resource_wait(
                    exc,str(inflight["operation_key"]))
                _require_safe_resource_wait_recovery(screener,inflight)
                row=dict(inflight["row"])
                row.update(
                    status="waiting_resource",lease=wait_receipt)
                state.pop("inflight",None)
                state["pending"]=_waiting_pending(
                    row, inflight["candidate"], inflight["authorization"],
                    bool(inflight.get("confirmation")),
                    inflight.get("parent_authorization"),
                    inflight.get("infrastructure_retry_epoch", 0))
                store.save(state,"waiting_resource")
                return state
            except ScreenInfrastructureAmbiguity as exc:
                row = dict(inflight["row"])
                _record_screen_infrastructure_ambiguity(state, row, exc)
                store.save(state, "screen_infrastructure_ambiguity")
                return state
            except PrecomputeScreenRefusal as exc:
                row = dict(inflight["row"])
                _record_precompute_refusal(state, row, exc)
                store.save(state, "screen_refused")
                precompute_refused = True
            except GovernedStageRefusal as exc:
                row = dict(inflight["row"])
                _record_governed_stage_refusal(state, row, exc)
                store.save(state, exc.disposition)
                precompute_refused = True
    if not precompute_refused:
        if not isinstance(result,SealedScreen):
            raise DiscoveryControllerError("inflight recovery produced no sealed result")
        row=dict(inflight["row"])
        policy=row.get("portfolio_decision_policy")
        row["operation_key"] = inflight["operation_key"]
        result=_classified_result(state,item,result,policy)
        row.update(
            _screen_iteration_fields(
                result, repetition=int(inflight["lease"].get(
                    "repetition", 2 if inflight.get("confirmation") else 1))))
        _apply_c6_admission(
            config, item, result, row,
            confirmation=bool(inflight.get("confirmation")))
        _record_attempt_once(tracker,item,str(item.proposal.get("proposal_id",row["proposal_sha256"])),result)
        state.pop("inflight",None)
        state.pop("pending",None)
        state["iterations"].append(row)
        if isinstance(row.get("portfolio_hypothesis_id"), str):
            _record_attempted_candidate_identity(state, row)
        state["scientific_attempts"]=_derived_scientific_attempts(state)
        _apply_portfolio_outcome(state,row)
        state["next"]+=1
        _schedule_replication(state,item=item,authorization=authorization,row=row,result=result,max_iterations=config.max_iterations)
        _append_nomination(config.output_root,item,result,_decision_floor(policy,"nomination_floor_pct",config.nomination_threshold))
        _write_projection(config.evidence_root or config.output_root)
        store.save(state,"recovered_screen")
    return None


def _plan_or_resume_turn(config: ControllerConfig, state: dict[str, Any], store: DurableState, tracker: Any, turn: int, pending: Any) -> tuple[bool, Any, Any]:
    """Resolve planner context/portfolio binding for a turn; first element True halts the loop."""
    planning=state.get("planning")
    if pending is not None and planning is not None:
        raise DiscoveryControllerError(
            "controller cannot own pending candidate and planning intent together")
    if planning is not None:
        context, portfolio_binding = _reopen_planning_intent(
            state, turn=turn)
    else:
        portfolio_binding = (pending.get("row", {}).get("portfolio_binding")
                             if pending is not None else
                             _record_portfolio_selection(state, config, store))
        if (pending is None and config.hypothesis_portfolio is not None
                and portfolio_binding is None):
            if not config.autonomous_discovery:
                state["complete"] = True
                state["terminal_reason"] = "portfolio_exhausted"
                store.save(state, "portfolio_exhausted")
                return True, None, None
            # HYBRID: the seed portfolio is spent, not the search space.
            # Fall through with portfolio_binding=None so the planner
            # proposes its own mechanism. Recorded once, so the transition
            # is legible in durable state rather than inferred from a gap.
            if state.get("autonomous_since") is None:
                state["autonomous_since"] = turn
                store.save(state, "autonomous_discovery_engaged")
        if (pending is not None and isinstance(pending.get("context"), Mapping)):
            context = dict(pending["context"])
            if pending.get("context_sha256") != _sha(context):
                raise DiscoveryControllerError(
                    "pending actor context identity changed")
        else:
            context=_context(state,tracker,turn,config,portfolio_binding)
        if pending is None:
            state["planning"] = _planning_intent(
                config, turn=turn, context=context,
                portfolio_binding=portfolio_binding,
                provider_attempt=int(
                    state.get("planner_provider_attempt", 0)))
            store.save(state, "planner_intent")
            planning = state["planning"]
    return False, context, portfolio_binding


def _critic_pending_turn(config: ControllerConfig, state: dict[str, Any], store: DurableState, critic: Critic, pending: Any, context: Any, workspace: Path) -> None:
    """Run the critic review for a pending candidate and checkpoint the outcome."""
    item=_restore_pending(pending)
    row=dict(pending["row"])
    _revalidate_portfolio_checkpoint(config, item, row)
    _require_unattempted_checkpoint(
        state, row,
        confirmation=bool(pending.get("confirmation")))
    try:
        review=critic.review(item,context=context,workspace=workspace)
    except Exception:
        if _drain_visibility_degradation(state, critic, row):
            state["pending"]["row"] = row
            store.save(state, "visibility_degraded")
        raise
    _drain_visibility_degradation(state, critic, row)
    row["critic"]=asdict(review)
    if review.decision != "accept":
        row["status"]="critic_"+review.decision
        state.pop("pending", None)
        state["iterations"].append(row)
        _apply_portfolio_outcome(state,row)
        _note_portfolio_authoring_failure(state, row)
        state["next"]+=1
        store.save(state,"critic_refused")
        return
    state["pending"]=_critic_phase_pending(
        "critic_complete", row, pending["candidate"], context)
    store.save(state,"critic_checkpointed")



def _restore_reviewed_pending(config: ControllerConfig, state: dict[str, Any], tracker: Any, pending: Any, pending_phase: Any) -> tuple[Any, dict[str, Any], Critique, Any]:
    """Restore a critic-reviewed pending candidate and its sealed authorization."""
    item=_restore_pending(pending)
    row=dict(pending["row"])
    review=Critique(**row["critic"])
    _revalidate_portfolio_checkpoint(config, item, row)
    _require_unattempted_checkpoint(
        state, row,
        confirmation=bool(pending.get("confirmation")))
    if "authorization" in pending:
        authorization=hypotheses.ClaimAuthorization.from_dict(pending["authorization"])
        durable_row = dict(row)
        _bind_campaign_ledger_outcome(row, authorization)
        if config.hypothesis_portfolio is not None and row != durable_row:
            raise DiscoveryControllerError(
                "portfolio pending candidate lacks campaign-ledger DNR outcome")
    elif pending_phase == "critic_complete":
        authorization=None
    elif pending.get("confirmation") is True:
        # A positive S1 is not a receipted negative.  Re-consult
        # DNR and mint the explicit confirmation token before its
        # own device claim, rather than reusing S1's token.
        _ensure_question(
            tracker, item,
            row.get("portfolio_binding")
            if isinstance(row.get("portfolio_binding"), Mapping) else None)
        authorization=tracker.authorize_claim(item.hypothesis_id,purpose="candidate_only_confirmation",authorized_by="discovery_controller",ledger=do_not_repeat.compile_for_tracker(tracker))
        _bind_campaign_ledger_outcome(row, authorization)
    else:
        raise DiscoveryControllerError("pending candidate lacks a sealed authorization")
    return item, row, review, authorization


def _run_planner_actor(config: ControllerConfig, state: dict[str, Any], store: DurableState, planner: Planner, turn: int, context: Any, portfolio_binding: Any) -> Any:
    """Invoke (or resume) the planner actor; None means a refusal was recorded and the turn is spent."""
    planning = state["planning"]
    planner_workspace=Path(str(planning["workspace"]))
    expected_workspace=(config.output_root / "planner-operations" /
                        planning["operation_key"] / "workspace")
    if planner_workspace != expected_workspace:
        raise DiscoveryControllerError(
            "durable planner workspace escaped its operation namespace")
    checkpoint_path=planner_workspace.parent / "actor-result.json"
    if isinstance(planning.get("failure"), Mapping):
        if _is_legacy_planner_refusal_telemetry_failure(planning):
            # This exact historical failure occurred after rc=0 was
            # checkpointed and while emitting the typed refusal.
            # Validate the private, single-link actor closure now;
            # a missing/extra/tampered artifact stays terminal.
            checkpoint = _reopen_planner_actor_checkpoint(
                planner_workspace, checkpoint_path,
                context=context)
            _require_legacy_planner_success_result(checkpoint)
            planning.pop("failure")
            planning["telemetry_recovery"] = {
                "schema": "epyc.autokernel.planner_telemetry_recovery.v1",
                "disposition": "resume_checkpoint_and_rederive_refusal",
            }
            store.save(state, "planner_telemetry_recovery")
        else:
            raise DiscoveryControllerError(
                "prior planner infrastructure/authority failure remains terminal: "
                f"{planning['failure'].get('type')}: "
                f"{planning['failure'].get('message')}")
    if planning["phase"] == "intent":
        planning["phase"] = "actor_entering"
        store.save(state, "planner_entering")
    try:
        workspace_created=_prepare_planner_workspace(
            config, planning["operation_key"], planner_workspace)
        if not workspace_created:
            resume_plan=getattr(planner,"resume_plan",None)
            if not callable(resume_plan):
                raise PlannerOutputRefusal(
                    "planner stopped before a reusable actor checkpoint")
            resume_kwargs={"context":context,"workspace":planner_workspace}
            if "checkpoint_path" in inspect.signature(resume_plan).parameters:
                resume_kwargs["checkpoint_path"]=checkpoint_path
            item=resume_plan(**resume_kwargs)
        else:
            plan_kwargs={"context":context,"workspace":planner_workspace}
            if "checkpoint_path" in inspect.signature(planner.plan).parameters:
                plan_kwargs["checkpoint_path"]=checkpoint_path
            item=planner.plan(**plan_kwargs)
    except PlannerOutputRefusal as exc:
        _record_planner_refusal(
            state, turn=turn, context=context,
            portfolio_binding=portfolio_binding, exc=exc)
        _drain_visibility_degradation(
            state, planner, state["iterations"][-1])
        if isinstance(exc, PlannerProviderTransient):
            delay = _note_planner_transient(config, state, exc)
            store.save(state, "planner_transient")
            # Checkpoint first, then wait: a SIGTERM during the
            # wait loses nothing and the streak survives restart.
            _sleep(delay)
        else:
            store.save(state, "planner_refused")
        return None
    except Exception as exc:
        state["planning"]["failure"]={
            "type":type(exc).__name__, "message":str(exc)}
        _drain_visibility_degradation(
            state, planner, state["planning"])
        store.save(state,"planner_terminal_failure")
        raise
    _clear_planner_transient(state)
    return item


def _planned_row(config: ControllerConfig, state: dict[str, Any], planner: Planner, turn: int, item: Any, context: Any, portfolio_binding: Any) -> dict[str, Any]:
    """Build the durable iteration row for a freshly planned candidate."""
    row={"turn":turn,"hypothesis_id":item.hypothesis_id,"statement":item.statement,
         "falsifier":item.falsifier,"regime":dict(item.regime),
         "proposal_sha256":_sha(item.proposal),"source_manifest_sha256":item.source_manifest_sha256,
         "experiment_intent":asdict(item.experiment_intent) if item.experiment_intent else None,
         "mechanism_id":item.source_manifest.mechanism_id,
         "target_surface":item.experiment_intent.target_surface if item.experiment_intent else None,
         "target_symbol":item.experiment_intent.target_symbol if item.experiment_intent else None,
         "context_sha256":_sha(context),
         "candidate_semantic_sha256":_candidate_semantic_identity(item)}
    _drain_visibility_degradation(state, planner, row)
    if portfolio_binding is None and config.autonomous_discovery:
        # Mark the turn EXPLICITLY as planner-proposed. Downstream
        # portfolio revalidation keys off this marker rather than
        # merely "binding is absent", so a portfolio-bound candidate
        # that LOST its binding still fails closed instead of being
        # mistaken for an autonomous one.
        row["discovery_mode"] = "autonomous"
    if portfolio_binding is not None:
        row.update(portfolio_hypothesis_id=portfolio_binding["hypothesis_id"],
                   portfolio_binding=dict(portfolio_binding),
                   portfolio_record_sha256=portfolio_binding["record_sha256"],
                   portfolio_decision_policy=dict(
                       portfolio_binding["decision_policy"]))
    return row


def _portfolio_gate(config: ControllerConfig, state: dict[str, Any], store: DurableState, item: Any, row: dict[str, Any], portfolio_binding: Any) -> bool:
    """Apply portfolio contract/DNR/semantic-repeat gates; True means the candidate was refused."""
    try:
        _validate_portfolio_candidate(
            item, portfolio_binding,
            config.hypothesis_portfolio)
    except DiscoveryControllerError as exc:
        row.update(status="planner_contract_refused",
                   reason=str(exc))
        state.pop("planning", None)
        state["iterations"].append(row)
        _note_portfolio_authoring_failure(state, row)
        state["next"] += 1
        store.save(state, "planner_contract_refused")
        return True
    receipt = _portfolio_exact_dnr_check(
        config, item, portfolio_binding)
    row["portfolio_exact_dnr_check"] = receipt
    if receipt["outcome"] == schemas.FAIL:
        row.update(
            status="portfolio_dnr_refused",
            reason="candidate exactly repeats sealed portfolio DNR "
                   + ", ".join(receipt["matched_dnr_ids"]))
        state.pop("planning", None)
        state["iterations"].append(row)
        state.setdefault("portfolio_terminals", {})[
            portfolio_binding["hypothesis_id"]] = {
                "disposition": "portfolio_dnr_refused",
                "policy": dict(portfolio_binding["decision_policy"]),
                "receipt_sha256": receipt["receipt_sha256"],
            }
        state["next"] += 1
        store.save(state, "portfolio_dnr_refused")
        return True
    semantic = row["candidate_semantic_sha256"]
    prior_semantics = state.get(
        "attempted_candidate_identities", {})
    if semantic in prior_semantics:
        row.update(
            status="candidate_semantic_repeat_refused",
            reason=("candidate patch/base/mechanism/scope exactly "
                    "repeats a prior scientific candidate"))
        state.pop("planning", None)
        state["iterations"].append(row)
        _note_portfolio_authoring_failure(state, row)
        state["next"] += 1
        store.save(state, "candidate_semantic_repeat_refused")
        return True
    return False


def _planner_turn(config: ControllerConfig, state: dict[str, Any], store: DurableState, planner: Planner, turn: int, context: Any, portfolio_binding: Any) -> None:
    """Plan a candidate, gate it, and checkpoint it as critic-pending (or record the refusal)."""
    item = _run_planner_actor(config, state, store, planner, turn, context, portfolio_binding)
    if item is None:
        return
    row = _planned_row(config, state, planner, turn, item, context, portfolio_binding)
    if portfolio_binding is not None and _portfolio_gate(config, state, store, item, row, portfolio_binding):
        return
    state.pop("planning", None)
    state["pending"]=_critic_phase_pending(
        "critic_pending", row, _pending_item(item), context)
    store.save(state,"planner_checkpointed")



def _post_critic_gate(state: dict[str, Any], store: DurableState, tracker: Any, item: Any, row: dict[str, Any], review: Critique, authorization: Any, pending_phase: Any) -> tuple[Any, bool]:
    """Record critic refusals and mint post-critic authorization; False means skip the turn."""
    if review.decision != "accept":
        row["status"]="critic_"+review.decision
        state["iterations"].append(row)
        _apply_portfolio_outcome(state,row)
        _note_portfolio_authoring_failure(state,row)
        state["next"]+=1
        store.save(state,"critic_refused")
        return authorization, False
    if pending_phase == "critic_complete":
        _ensure_question(
            tracker, item,
            row.get("portfolio_binding")
            if isinstance(row.get("portfolio_binding"), Mapping) else None)
        ledger=do_not_repeat.compile_for_tracker(tracker)
        try:
            authorization=tracker.authorize_claim(item.hypothesis_id,purpose="candidate_only_discovery",authorized_by="discovery_controller",ledger=ledger)
            _bind_campaign_ledger_outcome(row, authorization)
        except hypotheses.RepeatsAReceiptedNegative as exc:
            row.update(campaign_ledger_dnr_outcome=schemas.FAIL,
                       campaign_ledger_dnr_reasons=[str(exc)],
                       status="authorization_refused",reason=str(exc))
            state.pop("pending",None)
            state["iterations"].append(row)
            _apply_portfolio_outcome(state,row)
            _note_portfolio_authoring_failure(state,row)
            state["next"]+=1
            store.save(state,"authorization_refused")
            return authorization, False
        except hypotheses.HypothesisError as exc:
            row.update(status="authorization_refused",reason=str(exc))
            state.pop("pending",None)
            state["iterations"].append(row)
            _apply_portfolio_outcome(state,row)
            _note_portfolio_authoring_failure(state,row)
            state["next"]+=1
            store.save(state,"authorization_refused")
            return authorization, False
    return authorization, True


def _dry_run_turn(config: ControllerConfig, state: dict[str, Any], store: DurableState, row: dict[str, Any], authorization: Any) -> None:
    """Record a dry-run authorization without touching leases or actors."""
    # The dry-run still proves exact Sol/Terra actor attestation,
    # plan schema, critic binding, and DNR authorization.  It
    # deliberately never asks for a resource lease or starts a
    # source build, correctness, attribution, or model call.
    row.update(status="dry_run_authorized", authorization=authorization.to_dict())
    state.pop("pending", None)
    state["iterations"].append(row)
    _apply_portfolio_outcome(state,row)
    dry_hypothesis = row.get("portfolio_hypothesis_id")
    if isinstance(dry_hypothesis, str):
        state.setdefault("portfolio_validations", {})[dry_hypothesis] = {
            "disposition": "dry_run_validated",
            "scientific_terminal": False,
        }
    state["next"] += 1
    if (config.hypothesis_portfolio is not None
            and not config.autonomous_discovery
            and _record_portfolio_selection(state, config, store) is None):
        # Under hybrid discovery an exhausted seed is a handover,
        # not a terminal state; the loop above engages the planner.
        state["complete"] = True
        state["terminal_reason"] = "portfolio_exhausted"
    store.save(state, "dry_run_authorized")



def _admit_lease(state: dict[str, Any], store: DurableState, lease: Lease, turn: int, item: Any, row: dict[str, Any], authorization: Any, pending: Any) -> tuple[str, dict[str, Any], int, int] | None:
    """Derive the operation key and admit the lease; None means the candidate is waiting on a resource."""
    repetition=2 if pending and pending.get("confirmation") else 1
    retry_epoch = (pending.get("infrastructure_retry_epoch", 0)
                   if isinstance(pending, Mapping) else 0)
    if (isinstance(retry_epoch, bool)
            or not isinstance(retry_epoch, int) or retry_epoch < 0):
        raise DiscoveryControllerError(
            "pending infrastructure retry epoch is malformed")
    operation_identity = {"turn":turn,
                          "manifest":item.source_manifest_sha256,
                          "authorization":authorization.to_dict(),
                          "repetition":repetition}
    if retry_epoch:
        operation_identity["infrastructure_retry_epoch"] = retry_epoch
    operation_key=_sha(operation_identity)
    row["operation_key"] = operation_key
    permit=lease.admit(item, operation_key=operation_key)
    if not bool(permit.get("admitted")):
        # Waiting is durable but is not an experiment and cannot spend an
        # iteration budget.  Planning/critique may continue elsewhere;
        # this exact candidate is retried only after a new lease admits it.
        row.update(status="waiting_resource",lease=dict(permit))
        state["pending"]=_waiting_pending(
            row, _pending_item(item), authorization.to_dict(),
            bool(pending and pending.get("confirmation")),
            pending.get("parent_authorization") if pending else None,
            retry_epoch)
        store.save(state,"waiting_resource")
        return None
    # The governed GPU adapter owns an operation-key-bound receipt
    # namespace.  It refuses an unkeyed lease, making recovery and
    # result reconciliation refer to the same durable operation.
    if permit.get("operation_key") != operation_key:
        raise DiscoveryControllerError("resource lease did not bind the exact operation key")
    permit={**dict(permit), "repetition":repetition}
    return operation_key, permit, repetition, retry_epoch


def _screen_and_record(config: ControllerConfig, state: dict[str, Any], store: DurableState, tracker: Any, screener: Screener, item: Any, row: dict[str, Any], authorization: Any, pending: Any, operation_key: str, permit: dict[str, Any], repetition: int, retry_epoch: int) -> bool:
    """Write the inflight intent, screen the candidate, and record the result; True halts the loop."""
    state.pop("pending",None)
    state["inflight"]={"operation_key":operation_key,"row":row,"candidate":_pending_item(item),"authorization":authorization.to_dict(),"lease":dict(permit),"confirmation":bool(pending and pending.get("confirmation")),"parent_authorization":pending.get("parent_authorization") if pending else None,"infrastructure_retry_epoch":retry_epoch}
    store.save(state,"pre_screen_intent")
    try:
        result=screener.screen(item,authorization,permit)
    except ResumableScreenInterruption as exc:
        state["inflight"]["interruption"] = {
            "type": type(exc).__name__, "message": str(exc),
            "resumable": True,
        }
        store.save(state, "screen_resumable_interruption")
        return True
    except ResourceWait as exc:
        wait_receipt=_validated_resource_wait(exc,operation_key)
        _require_safe_resource_wait_recovery(screener,state["inflight"])
        state.pop("inflight",None)
        row.update(status="waiting_resource",lease=wait_receipt)
        state["pending"]=_waiting_pending(
            row, _pending_item(item), authorization.to_dict(),
            bool(pending and pending.get("confirmation")),
            pending.get("parent_authorization") if pending else None,
            retry_epoch)
        store.save(state,"waiting_resource")
        return True
    except ScreenInfrastructureAmbiguity as exc:
        _record_screen_infrastructure_ambiguity(state, row, exc)
        store.save(state, "screen_infrastructure_ambiguity")
        return True
    except PrecomputeScreenRefusal as exc:
        _record_precompute_refusal(state, row, exc)
        store.save(state,"screen_refused")
        return False
    except GovernedStageRefusal as exc:
        _record_governed_stage_refusal(state, row, exc)
        store.save(state, exc.disposition)
        return False
    except Exception as exc:
        # The durable start intent has been written.  An ordinary
        # exception may follow a build, claim, or model invocation, so
        # it is an ambiguous operation until the governed adapter
        # reconciles its operation-key-bound artifacts on restart.
        state["inflight"]["exception"]={"type":type(exc).__name__,"message":str(exc)}
        store.save(state,"screen_ambiguous")
        raise
    state["inflight"]["result"]=asdict(result)
    store.save(state,"post_screen_result")
    policy=row.get("portfolio_decision_policy")
    result=_classified_result(state,item,result,policy)
    row.update(
        _screen_iteration_fields(result, repetition=repetition))
    _apply_c6_admission(
        config, item, result, row,
        confirmation=bool(state["inflight"].get("confirmation")))
    # Record the measured disposition before exposing it to the next
    # planner context.  This is the only source of repeat suppression.
    _record_attempt_once(tracker,item,str(item.proposal.get("proposal_id",row["proposal_sha256"])),result)
    state.pop("inflight",None)
    state.pop("pending",None)
    state["iterations"].append(row)
    if isinstance(row.get("portfolio_hypothesis_id"), str):
        _record_attempted_candidate_identity(state, row)
    state["scientific_attempts"]=_derived_scientific_attempts(state)
    _apply_portfolio_outcome(state,row)
    state["next"]+=1
    _schedule_replication(state,item=item,authorization=authorization,row=row,result=result,max_iterations=config.max_iterations)
    _append_nomination(config.output_root,item,result,_decision_floor(policy,"nomination_floor_pct",config.nomination_threshold))
    _write_projection(config.evidence_root or config.output_root)
    store.save(state,"screened")
    return False


def _finalize_run(config: ControllerConfig, state: dict[str, Any], store: DurableState) -> None:
    """Apply terminal/budget completion and persist the final checkpoint."""
    if config.hypothesis_portfolio is not None:
        if (not state.get("complete")
                and state["scientific_attempts"] >= config.max_iterations):
            state["complete"] = True
            state["terminal_reason"] = "scientific_budget_exhausted"
    else:
        state["complete"]=bool(state.get("complete")) or state["next"]>config.max_iterations
    if state["complete"]:
        state.pop("pending",None)
    store.save(state,"complete" if state["complete"] else "paused")



def _run_controller_locked(config: ControllerConfig, *, planner: Planner, critic: Critic, screener: Screener, lease: Lease, store: DurableState) -> dict[str, Any]:
    state = _bootstrap_state(config, store)
    # A completed state is an acknowledged terminal checkpoint.  Re-entering it
    # must be a read, not another executor opportunity or a timestamp rewrite.
    if state["complete"]:
        return state
    _bind_scientific_attempt_counter(state)
    tracker = _tracker(store)
    if state.get("inflight") is not None:
        recovered = _recover_inflight(config, state, store, tracker, screener, lease)
        if recovered is not None:
            return recovered
    while (not state["complete"]
           and (state["scientific_attempts"] < config.max_iterations
                if config.hypothesis_portfolio is not None
                else state["next"] <= config.max_iterations)
           # AUTONOMOUS TURN CEILING. The science budget alone cannot bound an
           # autonomous campaign: refusals, critic revisions and discarded
           # in-flight ops all advance the turn WITHOUT spending science, so a
           # planner stuck emitting unauthorable patches would spin forever
           # (found by test, not in production). Portfolio-only campaigns were
           # bounded by exhaustion instead; hybrid removed that stop, so this
           # replaces it.
           and (not config.autonomous_discovery
                or state["next"] <= config.max_iterations * AUTONOMOUS_TURN_BUDGET_MULTIPLIER)):
        turn = state["next"]
        pending = state.get("pending")
        halt, context, portfolio_binding = _plan_or_resume_turn(
            config, state, store, tracker, turn, pending)
        if halt:
            break
        with tempfile.TemporaryDirectory(prefix=f"ak-discovery-{turn}-", dir=config.output_root) as temp:
            workspace = Path(temp)
            pending_phase = pending.get("phase") if isinstance(pending, Mapping) else None
            if pending is not None and pending_phase == "critic_pending":
                _critic_pending_turn(config, state, store, critic, pending, context, workspace)
                continue
            if pending is None:
                _planner_turn(config, state, store, planner, turn, context, portfolio_binding)
                continue
            item, row, review, authorization = _restore_reviewed_pending(
                config, state, tracker, pending, pending_phase)
            authorization, proceed = _post_critic_gate(
                state, store, tracker, item, row, review, authorization, pending_phase)
            if not proceed:
                continue
            if config.dry_run:
                _dry_run_turn(config, state, store, row, authorization)
                continue
            admitted = _admit_lease(state, store, lease, turn, item, row, authorization, pending)
            if admitted is None:
                break
            if _screen_and_record(config, state, store, tracker, screener, item, row,
                                  authorization, pending, *admitted):
                break
    _finalize_run(config, state, store)
    return state



def build_controller_adapters(*, planner: Planner, critic: Critic, screener: Screener,
                              lease: Lease) -> dict[str, Any]:
    """Bind the four concrete controller seams without accepting shell commands.

    A live factory constructs its governed GPU source screener separately (with
    its proof producer configuration) and supplies that object here.  Keeping
    this top-level boundary object-only prevents a JSON launch manifest from
    becoming an arbitrary command executor.
    """
    parts = {"planner": planner, "critic": critic, "screener": screener, "lease": lease}
    if any(value is None for value in parts.values()):
        raise DiscoveryControllerError("controller adapters must bind every required seam")
    if not callable(getattr(planner, "plan", None)) or not callable(getattr(critic, "review", None)):
        raise DiscoveryControllerError("controller factory did not bind typed planner/critic actors")
    if not callable(getattr(screener, "screen", None)) or not callable(getattr(screener, "reconcile", None)):
        raise DiscoveryControllerError("controller factory did not bind governed screen/reconcile adapter")
    if not callable(getattr(lease, "admit", None)):
        raise DiscoveryControllerError("controller factory did not bind a resource lease adapter")
    return parts


def _load_adapter_config(path: str | None) -> Mapping[str, Any]:
    if path is None:
        return {}
    config_path = Path(path).resolve(strict=True)
    if config_path.is_symlink() or not config_path.is_file():
        raise DiscoveryControllerError("adapter config must be a regular file")
    try:
        value = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiscoveryControllerError("adapter config must be a JSON object") from exc
    if not isinstance(value, Mapping):
        raise DiscoveryControllerError("adapter config must be a JSON object")
    return dict(value)


def _load_factory(reference: str, factory_config: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    if reference.count(":") != 1:
        raise DiscoveryControllerError("adapter factory must be module:callable")
    module, name = reference.split(":", 1)
    try:
        factory = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise DiscoveryControllerError("adapter factory could not be imported") from exc
    if not callable(factory):
        raise DiscoveryControllerError("adapter factory must be callable")
    # Standard factory contract is factory(config: Mapping) -> adapter bundle.
    # A no-argument factory stays useful for narrowly-bound deployment modules.
    try:
        signature = inspect.signature(factory)
        value = factory() if not signature.parameters else factory(dict(factory_config or {}))
    except (TypeError, ValueError) as exc:
        raise DiscoveryControllerError("adapter factory has an unsupported signature") from exc
    if not isinstance(value, Mapping):
        raise DiscoveryControllerError("adapter factory must return mapping")
    try:
        return build_controller_adapters(**dict(value))
    except TypeError as exc:
        raise DiscoveryControllerError("adapter factory must return exactly planner, critic, screener, lease") from exc


def main(argv: Sequence[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",required=True)
    parser.add_argument("--max-iterations",type=int,default=1)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--adapter-factory", required=True)
    parser.add_argument("--adapter-config")
    parser.add_argument("--evidence-root")
    args=parser.parse_args(argv)
    config=ControllerConfig(Path(args.output_root).resolve(),args.max_iterations,dry_run=args.dry_run,evidence_root=Path(args.evidence_root).resolve() if args.evidence_root else None)
    parts=_load_factory(args.adapter_factory, _load_adapter_config(args.adapter_config))
    run_controller(config,planner=parts["planner"],critic=parts["critic"],screener=parts["screener"],lease=parts["lease"])
    return 0

if __name__=="__main__":
    main()
