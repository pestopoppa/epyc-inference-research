"""Governed GPU source adapter fixtures and fake reservations."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from .. import schemas
from ..controller import discovery_controller as D
from ..controller import discovery_deployment_factory as F
from ..controller import gpu_source_adapter as A
from ..controller import gpu_source_evidence as E
from .gpu_source_evidence import ClaimFactory, FakeExecutors, digest, plan


def screen_receipt(path: Path, effect: float, label: str) -> D.SealedScreen:
    body = {
        "schema": "epyc.autokernel.gpu_candidate_only_screen.v2",
        "non_promotable": True,
        "promotion_claim": False,
        "label": label,
        "median_relative": effect,
    }
    body["result_sha256"] = schemas.content_hash(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, sort_keys=True))
    return D.SealedScreen(
        receipt_path=str(path.resolve()), result_sha256=body["result_sha256"],
        effect_fraction=effect, classification="candidate",
        baseline_sha256=digest(label + "-baseline"),
        source_proof_sha256=digest(label + "-source"),
        dispatch_proof_sha256=digest(label + "-dispatch"))


class FakeDelegate:
    def __init__(self, *, build_source, proof_bundle, args_factory,
                 runner_attest=lambda: None):
        self.build_source = build_source
        self.proof_bundle = proof_bundle
        self.args_factory = args_factory
        self.runner_attest = runner_attest

    def screen(self, candidate, authorization, lease):
        build = self.build_source(candidate, authorization, lease)
        self.proof_bundle(candidate, build)
        self.runner_attest()
        return self.args_factory(candidate, build, lease).screen


class ReservationManager:
    def __init__(self, *, waits=0):
        self.waits = waits
        self.reserve_calls = 0
        self.borrow_calls = 0
        self.release_calls = 0
        self.active = False
        self.outer = E.device_claim.ClaimReceipt(
            claim_id="akd-outer", device_id="mi210_0", lock_path="/claim",
            state="held", holder_pid=1, holder_start_ticks=1,
            holder_boot_id="boot", host="host", holder_label="outer",
            purpose="outer reservation", campaign_id="ak-gpu-source-evidence-test",
            acquired_at="2026-08-14T00:00:00Z")

    def reserve(self, operation_key):
        self.reserve_calls += 1
        if self.reserve_calls <= self.waits:
            raise D.ResourceWait(
                "busy", receipt={"admitted": False, "phase": "pre_executor_reservation",
                                 "reason": "device_busy", "device_id": "mi210_0",
                                 "operation_key": operation_key, "promotion_claim": False})
        self.active = True
        return self.outer.to_dict()

    def borrower(self, _operation_key):
        def acquire(_device, **_kwargs):
            self.borrow_calls += 1
            return F._BorrowedDeviceClaim(self.outer.to_dict())
        return acquire

    def release(self, _operation_key):
        if not self.active:
            return None
        self.release_calls += 1
        self.active = False
        return F.replace(self.outer, released_at="2026-08-14T00:01:00Z").to_dict()


def make_adapter(directory: str, *, series=False, plan_factory=plan):
    root = Path(directory).resolve()
    production = root / "production"
    production.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(production)], check=True)
    subprocess.run(["git", "-C", str(production), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(production), "config", "user.name", "Test"], check=True)
    (production / "README").write_text("frozen\n")
    subprocess.run(["git", "-C", str(production), "add", "README"], check=True)
    subprocess.run(["git", "-C", str(production), "commit", "-qm", "freeze"], check=True)
    protected_readme = E.BoundInputFile(
        "production_artifact", (production / "README").resolve(),
        hashlib.sha256((production / "README").read_bytes()).hexdigest())
    evidence_plan = plan_factory(root / "inputs")
    (root / "candidate-build").mkdir()
    (root / "anchor-build").mkdir()
    build = D.GpuSourceBuild(
        anchor_build=(root / "anchor-build").resolve(),
        candidate_build=(root / "candidate-build").resolve(),
        candidate_identity=evidence_plan.candidate,
        anchor_identity=evidence_plan.anchor)
    current = screen_receipt(root / "measured/current.json", .12, "current")
    prior = screen_receipt(root / "measured/prior.json", .08, "prior")
    executors, claims = FakeExecutors(), ClaimFactory()
    adapter = A.build_governed_gpu_source_adapter(
        operations_root=(root / "operations").resolve(),
        build_source=lambda *_: build,
        plan_factory=lambda *_: evidence_plan,
        args_factory=lambda *_: SimpleNamespace(
            screen=current,
            output_dir=str(root / "operations" / digest("operation") /
                           "runner" / "screen")),
        correctness_executor=executors.correctness,
        rocprof_executor=executors.rocprof,
        claim_journal=object(), claim_acquirer=claims,
        claim_verifier=lambda _receipt: True, claim_timeout_s=0,
        protected_roots=(production.resolve(),),
        protected_files=(protected_readme,),
        receipt_series=(lambda _candidate, result: (prior, result))
                       if series else (lambda _candidate, result: (result,)))
    candidate = SimpleNamespace(source_manifest_sha256=evidence_plan.manifest_sha256)
    authorization = {"claim": "candidate-only", "promotion_claim": False}
    operation_key = digest("operation")
    lease = {"admitted": True, "operation_key": operation_key}
    inflight = {
        "operation_key": operation_key,
        "candidate": {"source_manifest_sha256": evidence_plan.manifest_sha256},
        "authorization": authorization,
        "lease": lease,
    }
    return adapter, candidate, authorization, lease, inflight, current, executors
