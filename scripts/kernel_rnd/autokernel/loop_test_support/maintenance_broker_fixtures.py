"""Shared maintenance broker fixtures."""

from __future__ import annotations

import itertools
import shutil
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from .. import journal as journal_module
from ..loop import maintenance_execution as me
from ..loop import native_retention_catalog as catalog
from ..loop import retention_consumer as rc
from . import native_retention_catalog_fixtures as _native_retention_catalog
from . import retention_consumer_fixtures as _retention_consumer

_REAL_RMTREE = shutil.rmtree


ZERO = me.MaintenanceCost(0, 0, 0, 0)


class InMemoryMaintenanceBroker(me.BrokerHoldProvider):
    """FIXTURE ONLY: in-memory stand-in for the OP-41 maintenance hold broker."""

    PROVIDER_ID = "fixture-in-memory-broker"

    def __init__(self, *, state=None, mutex=None, clock_start=1000, lease_s=3600.0):
        self.state = state or {"holds": {}, "ledger": [], "max_active": 0}
        self.mutex, self.lease_s = mutex, lease_s
        self._clock = itertools.count(clock_start, 250)
        self.lock = threading.Lock()
        self.calls, self.violations, self.gate, self.fail = [], [], {}, {}

    def _enter(self, name):
        self.calls.append(name)
        if self.mutex is not None:
            if self.mutex._is_owned() or not self.mutex.acquire(blocking=False):
                self.violations.append(name)
            else:
                self.mutex.release()
        if name in self.gate:
            entered, release = self.gate[name]
            entered.set()
            assert release.wait(10)
        if name in self.fail:
            raise self.fail.pop(name)

    def _receipt(self, hold_id):
        row = self.state["holds"][hold_id]
        return me.HoldReceipt(self.PROVIDER_ID, hold_id, row["request_digest"], 1, 1,
                              row["deadline"], True, False)

    def _issue(self, hold_id):
        receipt = self._receipt(hold_id)
        self.state["holds"][hold_id]["issued"].append(receipt.receipt_digest)
        return receipt

    def latest(self, hold_id):
        return self._receipt(hold_id)

    def acquire(self, token):
        self._enter("acquire")
        with self.lock:
            holds = self.state["holds"]
            hold_id = f"hold-{len(holds) + 1}"
            holds[hold_id] = {"request_digest": me._request_digest(token),
                              "token_digest": token.token_digest,
                              "acquired_ms": next(self._clock),
                              "deadline": time.time() + self.lease_s,
                              "refreshes": 0, "issued": [], "settlement": None}
            active = sum(row["settlement"] is None for row in holds.values())
            self.state["max_active"] = max(self.state["max_active"], active)
            return self._issue(hold_id)

    def refresh(self, hold, token):
        self._enter("refresh")
        with self.lock:
            row = self.state["holds"].get(hold.hold_id)
            if (row is None or row["settlement"] is not None
                    or row["request_digest"] != me._request_digest(token)):
                raise me.MaintenanceExecutionRefused("broker hold is unknown or settled")
            row["deadline"] = time.time() + self.lease_s
            row["refreshes"] += 1
            return self._issue(hold.hold_id)

    def _settle_locked(self, hold, token, cost, disposition):
        row = self.state["holds"].get(hold.hold_id)
        if (row is None or hold.receipt_digest not in row["issued"]
                or row["token_digest"] != token.token_digest):
            raise me.MaintenanceExecutionRefused("broker never issued this hold receipt")
        if row["settlement"] is not None:
            existing = me.HoldSettlement.from_dict(row["settlement"])
            if (existing.hold_receipt_digest, existing.cost, existing.disposition) \
                    == (hold.receipt_digest, cost, disposition):
                return existing
            raise me.MaintenanceExecutionRefused("broker hold already settled differently")
        settled_at = next(self._clock)
        settlement = me.HoldSettlement(
            self.PROVIDER_ID, hold.hold_id, hold.receipt_digest, token.token_digest, cost,
            disposition, me.AccountingReceipt(hold.receipt_digest, token.token_digest, cost,
                                              disposition).receipt_digest,
            row["acquired_ms"], settled_at, settled_at - row["acquired_ms"], row["refreshes"])
        row["settlement"] = settlement.to_dict()
        self.state["ledger"].append(settlement.to_dict())
        return settlement

    def settle(self, hold, token, cost, disposition):
        self._enter("settle")
        with self.lock:
            return self._settle_locked(hold, token, cost, disposition)

    def resolve(self, token, hold):
        self._enter("resolve")
        request = me._request_digest(token)
        with self.lock:
            for hold_id, row in self.state["holds"].items():
                if row["request_digest"] == request:
                    if row["settlement"] is not None:
                        return me.HoldSettlement.from_dict(row["settlement"])
                    return self._settle_locked(self._receipt(hold_id), token, ZERO, "aborted")
            return me.NoHoldReceipt(self.PROVIDER_ID, request, 1, _retention_consumer.NOW.isoformat(),
                                    "no hold exists for the unresolved request")


@pytest.fixture
def root():
    path = Path(tempfile.mkdtemp(prefix="_maintenance_broker_", dir=Path(__file__).parent.parent / "loop"))
    try:
        yield path
    finally:
        _REAL_RMTREE(path, ignore_errors=True)


def _runtime(path, seeded=None, *, artifact_root=True, bind=True):
    # A declared artifact store lets every owner class register a gap-free record.
    artifact_root = path / "artifacts" if artifact_root else None
    resolved, anchors, seed = seeded or _native_retention_catalog._seed(artifact_root=artifact_root)
    store = path / "service"
    store.mkdir(mode=0o700)
    store.chmod(0o700)
    controller = _native_retention_catalog._controller(resolved, store)
    controller.__enter__()
    controller.install_native_retention_catalog(
        seed, runtime_anchors=anchors, model_preparations=_native_retention_catalog._preparations(seed),
        artifact_root=artifact_root)
    frontier = controller.native_retention_catalog_capture()["frontier"]
    view, old = _retention_consumer._view(path)
    node = view.nodes[-1]
    node = replace(node, expiry=replace(node.expiry, campaign_id=resolved.campaign_id))
    view = replace(view, snapshot_id=seed.seed_digest,
                   generation=max(1, int(frontier[2]) + 1), nodes=view.nodes[:-1] + (node,))
    prepared = _prepared(view, frontier)
    policy = _retention_consumer._policy(path)
    job, _ = rc.prepare(view, policy, limit=1, now=_retention_consumer.NOW)
    if bind:
        controller.bind_prepared_retention_job(job, prepared=prepared, policy=policy)
    return controller, prepared, policy, job, old


def _prepared(view, frontier):
    return catalog.PreparedCatalogView(
        view, frontier, rc.collect_native_snapshot(view).snapshot_digest, catalog._VIEW_TOKEN)


def _events(controller):
    return [entry.payload for entry in controller._journal.read_all()
            if entry.kind == journal_module.KIND_MAINTENANCE_EXECUTION]


def _plain_view(view):
    return {
        "snapshot_id": view.snapshot_id, "generation": view.generation,
        "candidate_state": view.candidate_state.to_dict(),
        "manifests": [{"manifest": item.manifest.to_dict(),
                       "artifact_ids": list(item.artifact_ids)}
                      for item in view.manifests],
        "nodes": [item.to_dict() for item in view.nodes],
        "roots": {name: list(getattr(view.roots, name))
                  for name in view.roots.__dataclass_fields__},
        "identities": [{"artifact_id": item.artifact_id, "path": item.path,
                        "sha256": item.sha256, "branch": item.branch,
                        "source": item.source.to_dict()}
                       for item in view.identities],
        "uncertain_scopes": list(view.uncertain_scopes),
    }


def _native_view(value):
    return rc.NativeRetentionView(
        value["snapshot_id"], value["generation"],
        rc.cm.CandidateState.from_dict(value["candidate_state"]),
        tuple(rc.ManifestArtifacts(
            rc.cm.CandidateManifest.from_dict(item["manifest"]),
            tuple(item["artifact_ids"])) for item in value["manifests"]),
        tuple(rc.retention.ArtifactNode.from_dict(item) for item in value["nodes"]),
        rc.NativeRoots(**{key: tuple(items) for key, items in value["roots"].items()}),
        tuple(rc.NativeArtifactIdentity(
            item["artifact_id"], item["path"], item["sha256"], item["branch"],
            rc.cm.SourceIdentity.from_dict(item["source"]))
              for item in value["identities"]),
        tuple(value["uncertain_scopes"]))
