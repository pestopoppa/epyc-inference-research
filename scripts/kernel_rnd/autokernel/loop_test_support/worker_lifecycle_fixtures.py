"""Shared worker lifecycle test fixtures."""
from __future__ import annotations

import os
import signal
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..controller.discovery_supervisor_secure import RuntimeRoot
from ..loop import scheduling
from ..loop import worker_lifecycle as lifecycle

from .. import journal as journal_module
from ..loop import actor_lifecycle, actor_preparation, campaign_control, worker_lifecycle
from . import actor_preparation_fixtures as _actor_preparation
from . import campaign_control_fixtures as _campaign_control


class MockOwnedContainer:
    """PID-identity mock only; it makes no real containment claim."""

    def __init__(self, root: Path, name: str) -> None:
        self.path = root / name
        self._owned: dict[int, lifecycle.ProcessIdentity] = {}
        self.signals: list[tuple[int, int, int]] = []
        self.killed: list[tuple[int, int]] = []

    def create(self) -> None:
        self.path.mkdir(mode=0o700)

    def identity(self):
        info = self.path.stat()
        return {"path": str(self.path), "dev": info.st_dev, "ino": info.st_ino,
                "uid": info.st_uid, "nlink": info.st_nlink,
                "mode": info.st_mode & 0o777}

    def add(self, pid: int) -> None:
        self._owned[pid] = lifecycle.process_identity(pid)

    def _capture_descendants(self) -> None:
        pending = list(self._owned)
        seen = set(pending)
        while pending:
            parent = pending.pop()
            try:
                raw = Path(f"/proc/{parent}/task/{parent}/children").read_text()
            except OSError:
                continue
            for text in raw.split():
                pid = int(text)
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    self._owned[pid] = lifecycle.process_identity(pid)
                except lifecycle.LifecycleRefused:
                    continue
                pending.append(pid)

    def pids(self) -> tuple[int, ...]:
        self._capture_descendants()
        return tuple(sorted(pid for pid, identity in self._owned.items()
                            if lifecycle.same_process(identity)))

    def populated(self) -> bool:
        return bool(self.pids())

    def signal_all(self, signum: int, identities):
        sent = False
        self._capture_descendants()
        for pid in self.pids():
            identity = self._owned[pid]
            if identities.get(pid) != identity.start_ticks:
                continue
            os.kill(pid, signum)
            self.signals.append((pid, identity.start_ticks, signum))
            sent = True
        return sent

    def kill(self) -> None:
        self._capture_descendants()
        for pid in reversed(self.pids()):
            identity = self._owned[pid]
            if lifecycle.same_process(identity):
                try:
                    os.kill(pid, signal.SIGKILL)
                    self.killed.append((pid, identity.start_ticks))
                except ProcessLookupError:
                    pass

    def wait_empty(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # A local subreaper may adopt an exact owned bootstrap child.
            # Reap only identities captured by this mock; live children return 0
            # and children still parented elsewhere raise ChildProcessError.
            for pid, identity in tuple(self._owned.items()):
                if lifecycle.same_process(identity):
                    try:
                        os.waitpid(pid, os.WNOHANG)
                    except (ChildProcessError, ProcessLookupError):
                        pass
            if not self.populated():
                return True
            time.sleep(0.005)
        return not self.populated()

    def close_and_remove(self) -> None:
        if self.populated():
            raise lifecycle.ContainmentFailure("mock container remains populated")
        self.path.rmdir()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class MockProvider:
    def __init__(self, root: Path, *, refresh=None, release_ok: bool = True) -> None:
        self.root = root
        self.refresh_value = refresh
        self.release_ok = release_ok
        self.authorization = None
        self.released: list[tuple[str, float]] = []

    def authorize(self, request, container_id, deadline):
        del request, deadline
        grant = lifecycle.GrantReceipt(
            "fixture-grant", 1, time.monotonic() + 5.0,
            lifecycle.monotonic_clock_domain())
        self.authorization = lifecycle.AuthorizedLaunch(
            grant, container_id, MockOwnedContainer(self.root, container_id))
        return self.authorization

    def refresh(self, authorization, deadline):
        del deadline
        return self.refresh_value or authorization.grant

    def release(self, authorization, deadline):
        self.released.append((authorization.container_id, deadline))
        return self.release_ok

    def inspect_pending(self, identity, deadline):
        del deadline
        if self.authorization and self.authorization.container_id == identity.container_id:
            return lifecycle.PendingAcquisitionInspection(
                "exact", self.authorization, "fixture exact pending acquisition")
        return lifecycle.PendingAcquisitionInspection(
            "absent", None, "fixture certifies no pending acquisition")

    def inspect(self, grant, container_id, deadline):
        del deadline
        if self.authorization and self.authorization.container_id == container_id:
            if not self.authorization.container.path.exists():
                self.released.append((container_id, time.monotonic()))
                return lifecycle.RecoveryInspection(
                    "absent_released", None, "fixture confirms absent/released")
            refreshed = lifecycle.AuthorizedLaunch(
                lifecycle.GrantReceipt(grant.grant_id, grant.generation,
                                       time.monotonic() + 2.0,
                                       lifecycle.monotonic_clock_domain()),
                container_id, self.authorization.container)
            return lifecycle.RecoveryInspection("exact", refreshed, "fixture exact container")
        return lifecycle.RecoveryInspection(
            "absent_released", None, "fixture confirms absent/released")


class ReceiptProvider(MockProvider):
    def close_held_receipt(self, *, authorization, request, worker_id,
                           worker_generation, container_identity,
                           lifecycle_started_at, released_at, deadline):
        del container_identity, deadline
        binding = request.accounting_binding
        receipt = scheduling.HeldClaimReceipt(
            f"receipt:{authorization.grant.grant_id}:{worker_generation}",
            request.request_id if binding is None else binding.proposal_id,
            "cpu" if binding is None else binding.backend,
            "search" if binding is None else binding.scheduler_stage_class,
            lifecycle_started_at,
            released_at, worker_generation, authorization.grant.generation,
            (f"claim:{authorization.container_id}",), 0.5, (), 1024,
            ("0",), {request.request_id: 1.0})
        return lifecycle.TrustedHeldClaimReceipt(
            request.request_id, request.plan_digest, worker_id, worker_generation,
            authorization.grant.grant_id, authorization.grant.generation,
            authorization.container_id, authorization.grant.clock_domain,
            lifecycle_started_at, released_at, receipt)


class Harness:
    def __init__(self, *, provider=True, binding_current=True, refresh=None,
                 release_ok=True) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)
        self.runtime = RuntimeRoot.create_or_open(self.path / "runtime")
        self.events = []
        self.acquisitions = []
        self.provider = (MockProvider(self.path / "containers", refresh=refresh,
                                      release_ok=release_ok) if provider else None)
        (self.path / "containers").mkdir(mode=0o700)
        self.binding = lifecycle.CampaignBinding(
            "campaign-fixture", "a" * 64, 1, "supervisor-fixture", 1)
        self.engine = lifecycle.WorkerLifecycle(
            binding=self.binding, runtime=self.runtime,
            event_sink=self._record_event,
            provider=self.provider,
            admission_fence=lambda _request, _grant, _now_, _until: lifecycle.StageAdmission(
                True, "admitted"),
            binding_fence=lambda _binding: binding_current,
            runtime_fence=lambda _request, _now_: lifecycle.RuntimeDirective(
                "continue", "held stage remains authorized"),
            wall_clock=_now)

    def _record_event(self, row):
        target = (self.acquisitions if row.get("schema") == lifecycle.ACQUISITION_SCHEMA
                  else self.events)
        target.append(dict(row))

    def request(self, code: str, *, stage_seconds=1.0, teardown_seconds=0.5):
        return lifecycle.StageRequest(
            "request-fixture", "b" * 64, "lineage-fixture", "stage-fixture",
            "sampling", (sys.executable, "-B", "-c", code),
            {"PATH": os.environ.get("PATH", "/usr/bin"),
             "PYTHONDONTWRITEBYTECODE": "1"}, self.path, "c" * 64,
            stage_seconds, teardown_seconds, 0)

    def close(self) -> None:
        self.runtime.close()
        self.temporary.cleanup()


def _receipt_harness():
    harness = Harness()
    provider = ReceiptProvider(harness.path / "containers")
    harness.provider = provider
    harness.engine.provider = provider
    return harness


def _binding(**changes):
    row = dict(catalog_digest="1" * 64, transition_digest="2" * 64,
               selection_digest="3" * 64, proposal_digest="4" * 64,
               proposal_id="profile:fixture", backend="cpu",
               scheduler_stage_class="prerequisite")
    row.update(changes)
    return lifecycle.AccountingBinding(**row)


def _bound_request(harness, **changes):
    return replace(harness.request("pass"), accounting_binding=_binding(**changes))


class SelectedPersistence:
    """Fixture for the still-primary-owned selected/profile/budget Journal seam."""

    def __init__(self, request, stage_digest, target_profile_digest,
                 *, control_revision=1):
        self.request = request.to_dict()
        self.stage_digest = stage_digest
        self.target_profile_digest = target_profile_digest
        self.control_revision = control_revision
        self.events = []
        self.receipts = []

    def reserve_actor_preparation(
            self, *, request, request_digest, stage_plan_digest, actor_profile,
            actor_profile_digest, target_profile_receipt,
            target_profile_receipt_digest, budgets, now, clock_domain):
        assert request == self.request
        assert request_digest == actor_preparation._digest(request)
        assert stage_plan_digest == self.stage_digest
        assert budgets == _actor_preparation._budgets().to_dict()
        assert actor_preparation._digest(target_profile_receipt) == target_profile_receipt_digest
        self.receipts.append((dict(target_profile_receipt), target_profile_receipt_digest))
        # This event precedes WorkerLifecycle's OWNED_LAUNCH_INTENT and stands in
        # for the primary-owned durable callback that Rev10 explicitly reserves.
        self.events.append(("PREPARATION_INTENT", request_digest,
                            self.target_profile_digest, dict(budgets)))
        return {"schema": actor_preparation.RESERVATION_SCHEMA,
                "reservation_id": f"reservation-{len(self.events)}-{actor_profile['role']}",
                "request_digest": request_digest, "stage_plan_digest": stage_plan_digest,
                "transition_id": "selected-controller-transition",
                "target_profile_digest": self.target_profile_digest,
                "target_profile_receipt_digest": target_profile_receipt_digest,
                "actor_profile_digest": actor_profile_digest,
                "deadline": now + 10.0, "clock_domain": clock_domain,
                "control_revision": self.control_revision}

    def finish_actor_preparation(
            self, *, reservation, outcome, disposition, provider_cost_receipt):
        if outcome["charged_seconds"]:
            assert provider_cost_receipt is not None
        self.events.append(("PREPARATION_FINISH", reservation["reservation_id"],
                            outcome["charged_seconds"], disposition))


def _profile_receipt(resolved, *, now, valid_until=None, target="a" * 64):
    profile_request = {
        "schema": "epyc.autokernel.profile_preparation_request.v1",
        "target_revision_digest": target,
        "stage_proposal": {"opaque": "exact-primary-owned-scheduler-proposal"},
        "profile_contract": {"opaque": "exact-primary-owned-adapter-contract"},
    }
    return actor_lifecycle.TargetProfileReceipt(
        campaign_digest=actor_preparation._digest(resolved.to_dict()),
        profile_request=profile_request,
        profile_request_digest=actor_preparation._digest(profile_request),
        target_revision_digest=target, target_profile_digest="8" * 64,
        verified_at=now - 1.0,
        valid_until=now + 30.0 if valid_until is None else valid_until,
        clock_domain=worker_lifecycle.monotonic_clock_domain(),
        verifier_ref="primary:profile-preparation:fixture")


class VerifiedProfileOwner:
    def __init__(self, receipt):
        self.receipt = receipt
        self.requests = []

    def verified_target_profile(self, **kwargs):
        self.requests.append(dict(kwargs))
        return self.receipt


def exercise_owned_actor(tmp_path):
    binary = _actor_preparation._fake_executable(tmp_path)
    profiles = _actor_preparation._profiles(binary)
    actor_request = _actor_preparation._request(profiles["gpt-5.6-sol"])
    stage_digest = "7" * 64
    target_profile_digest = "8" * 64
    persistence = SelectedPersistence(actor_request, stage_digest, target_profile_digest)
    (tmp_path / "containers").mkdir()
    # AKU-06d: the provider authors the held cost; no worker accessor is monkeypatched.
    provider = ReceiptProvider(tmp_path / "containers")
    resolved = _actor_preparation._resolved()
    controller = campaign_control.CampaignController(
        resolved, tmp_path / "store", snapshot_version=2,
        lifecycle_provider=provider, readiness_check=lambda: (True, None))
    controller.__enter__()
    controller.apply_command(_campaign_control._command(resolved, "resume", "resume", 0))
    journal = journal_module.Journal(
        str(tmp_path / "store" / "journal"), campaign_id=resolved.campaign_id)
    config = actor_lifecycle.ActorLifecycleConfig(
        campaign_digest=actor_preparation._digest(resolved.to_dict()),
        cwd=tmp_path, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        max_stage_seconds=1.0, teardown_seconds=0.5,
        max_retained_output_bytes=4096)
    profile_owner = VerifiedProfileOwner(
        _profile_receipt(resolved, now=time.monotonic()))
    adapter = actor_lifecycle.ActorLifecycleAdapter(
        controller=controller, persistence=persistence, config=config,
        target_profile_owner=profile_owner)
    consumer = actor_preparation.ActorPreparationConsumer(
        resolved_campaign=resolved, profiles=profiles, budgets=_actor_preparation._budgets(),
        capability=adapter, clock=time.monotonic,
        clock_domain=worker_lifecycle.monotonic_clock_domain(), max_output_bytes=4096)
    try:
        result = consumer.prepare(actor_request, stage_plan_digest=stage_digest)
        assert result.status == "proposed"
        assert result.proposed_output["target_symbol"] == "kernel_x"
        assert [event[0] for event in persistence.events] == [
            "PREPARATION_INTENT", "PREPARATION_FINISH",
            "PREPARATION_INTENT", "PREPARATION_FINISH"]
        entries = journal.read_all()
        lifecycle_events = [entry.payload["event"] for entry in entries
                            if entry.kind == journal_module.KIND_WORKER_LIFECYCLE]
        assert lifecycle_events.count("OWNED_CHILD_CAPTURED") == 2
        assert lifecycle_events.count("WORKER_RESULT_ACCEPTED") == 2
        assert lifecycle_events.count("OWNED_TERMINAL") == 2
        assert provider.authorization is not None
        assert not provider.authorization.container.populated()
        assert len(persistence.receipts) == 2
        assert len(profile_owner.requests) == 2
        assert all(item["target_revision_digest"] == "a" * 64
                   and item["campaign_digest"] == config.campaign_digest
                   for item in profile_owner.requests)
    finally:
        controller.close()
