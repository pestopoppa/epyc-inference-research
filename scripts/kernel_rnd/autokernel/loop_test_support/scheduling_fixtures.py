"""Shared scheduling test fixtures."""
from __future__ import annotations

from ..loop import scheduling as S

from ..loop import serial_scheduling as ss


def vector(*, fraction=1.0, gpus=(), memory=1000):
    return {"schema": S.VECTOR_SCHEMA, "physical_region_fraction": fraction,
            "gpu_devices": list(gpus), "memory_reservation_bytes": memory}


def config(**changes):
    row = {"schema": S.CONFIG_SCHEMA, "config_id": "provisional-v1",
           "max_stage_seconds": 10.0, "noncoverage_slots": 2,
           "reservation_slots": {}, "reservation_shares": {}, "campaign_attempt_cap": 20,
           "campaign_charged_seconds_cap": 100.0, "seed_attempt_cap": 2,
           "seed_charged_seconds_cap": 15.0,
           "capacity": vector(gpus=("gpu0",), memory=10000),
           "weights_source": "provisional manifest constants",
           "apportionment_rule": "explicit normalized beneficiary shares",
           "adaptive_rule_id": None, "normal_weight": 1.0, "seed_weight": 2.0,
           "seed_valid_comparison_cap": 3}
    row.update(changes)
    return row


def proposal(name="p", *, frontier=None, seed=None, backend="cpu", submitted=1.0,
             stage="search", duration=5.0, claims=None, eligible=True,
             reservation=None, full=False, alias=None, chunked=False, target=None):
    return {"schema": S.PROPOSAL_SCHEMA, "proposal_id": name,
            "submitted_at": submitted, "backend": backend,
            "target_revision": target or f"revision-{name}",
            "alias_identity": alias or f"alias-{name}",
            "frontier_id": frontier, "production_frontier": frontier is not None,
            "seed_id": seed, "stage_class": stage,
            "estimated_duration_seconds": duration,
            "estimated_claims": claims or vector(fraction=0.5, memory=500),
            "eligible": eligible, "eligibility_ref": "trusted:eligible-receipt",
            "reservation_kind": reservation, "full_region": full,
            "compatibility_authority_refs": [], "safe_chunking_declared": chunked}


def receipt(prop, name="r", *, start=0.0, end=5.0, fraction=0.5, gpus=(),
            memory=500, claims=("cpu-region",), affinity=("0",), shares=None):
    return {"schema": S.RECEIPT_SCHEMA, "receipt_id": name,
            "proposal_id": prop["proposal_id"], "backend": prop["backend"],
            "stage_class": prop["stage_class"], "started_at": start, "ended_at": end,
            "ownership_generation": 1, "allocation_generation": 1,
            "physical_claim_ids": list(claims), "physical_region_fraction": fraction,
            "gpu_device_ids": list(gpus), "memory_reservation_bytes": memory,
            "affinity_cores": list(affinity),
            "beneficiary_shares": shares or {prop["proposal_id"]: 1.0}}


def manifest():
    return ss.SerialSchedulerManifest.from_dict({
        "schema": ss.MANIFEST_SCHEMA, "scheduler_id": "serial-fixture",
        "config": config(noncoverage_slots=2,
                         capacity=vector(gpus=("mi210_0",), memory=10000)),
        "targets": {
            "cpu": proposal("cpu", backend="cpu", target="cpu-revision",
                            alias="cpu-workload"),
            "gpu": proposal("gpu", backend="gpu", target="gpu-revision",
                            alias="gpu-workload",
                            claims=vector(fraction=0.5, gpus=("mi210_0",), memory=0)),
        },
    })
