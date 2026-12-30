"""Versioned CPU assessment receipt with explicit build and proof custody."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
from hashlib import sha256
import json
import re


def canonical_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def require_digest(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")


def utc_stamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("timestamp must be timezone aware")
    return value.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True)
class RequestedItem:
    item_id: str
    target: str
    request_sha256: str

    def __post_init__(self):
        if not self.item_id or not self.target:
            raise ValueError("item identity and target are required")
        require_digest(self.request_sha256)


@dataclass(frozen=True)
class Exposure:
    pool: str
    request_sha256: str
    observed_at: datetime

    def __post_init__(self):
        if not self.pool:
            raise ValueError("development pool identity is required")
        require_digest(self.request_sha256)
        utc_stamp(self.observed_at)


@dataclass(frozen=True)
class VerifiedLowering:
    assumption: str
    verification_sha256: str

    def __post_init__(self):
        if not self.assumption.strip():
            raise ValueError("verified assumption is required")
        require_digest(self.verification_sha256)


@dataclass(frozen=True)
class ProofCustody:
    binary_sha256: str
    compiler_flags: tuple[str, ...]
    reference_sha256: tuple[str, ...]
    verified_lowering: tuple[VerifiedLowering, ...]

    def __post_init__(self):
        require_digest(self.binary_sha256)
        if not self.reference_sha256 or not self.verified_lowering:
            raise ValueError("reference and lowering verification evidence are required")
        for digest in self.reference_sha256:
            require_digest(digest)

    def bind(self, lineage: dict) -> dict:
        if self.binary_sha256 != lineage["binary_sha256"]:
            raise ValueError("proof custody binary differs from assessment binary")
        ledger = asdict(self)
        return {**ledger, "binding_sha256": canonical_digest([lineage, ledger])}


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class Attempt:
    item_id: str
    number: int
    outcome: Outcome

    def __post_init__(self):
        if type(self.number) is not int or self.number < 1:
            raise ValueError("attempt number must be a positive integer")
        if not isinstance(self.outcome, Outcome):
            raise ValueError("attempt outcome must be typed")


def assessment_receipt(
    *,
    build_frozen_at: datetime,
    dev_pool_exposure: tuple[Exposure, ...],
    requested: tuple[RequestedItem, ...],
    scorer_sha256: str,
    binary_sha256: str,
    attempts: tuple[Attempt, ...],
    proof: ProofCustody,
) -> dict:
    """Count every requested item in its target, including items never attempted."""
    for digest in (scorer_sha256, binary_sha256):
        require_digest(digest)
    items = {item.item_id: item for item in requested}
    if not items or len(items) != len(requested):
        raise ValueError("requested item identities must be unique and nonempty")
    by_item: dict[str, list[Outcome]] = {item_id: [] for item_id in items}
    for attempt in attempts:
        if attempt.item_id not in items:
            raise ValueError("attempt references an unrequested item")
        outcomes = by_item[attempt.item_id]
        if attempt.number != len(outcomes) + 1:
            raise ValueError("attempts must be contiguous and ordered per item")
        outcomes.append(attempt.outcome)

    counts = Counter(item.target for item in requested)
    targets = {}
    for target, total in sorted(counts.items()):
        results = [by_item[item.item_id] for item in requested if item.target == target]
        first = sum(outcomes[:1] == [Outcome.PASS] for outcomes in results)
        eventual = sum(Outcome.PASS in outcomes for outcomes in results)
        targets[target] = {
            "requested": total,
            "first_attempt_pass": first,
            "eventual_pass": eventual,
            "unattempted": sum(not outcomes for outcomes in results),
            "first_attempt_success_share": first / total,
            "eventual_success_share": eventual / total,
        }

    exposure = [
        {**asdict(event), "observed_at": utc_stamp(event.observed_at)}
        for event in sorted(dev_pool_exposure, key=lambda event: (
            utc_stamp(event.observed_at), event.pool, event.request_sha256,
        ))
    ]
    lineage = {
        "build_frozen_at": utc_stamp(build_frozen_at),
        "requested": [asdict(item) for item in requested],
        "scorer_sha256": scorer_sha256,
        "binary_sha256": binary_sha256,
        "dev_pool_exposure": exposure,
    }
    return {
        "schema": "akx.assessment.v1",
        "lineage": lineage,
        "attempts": [asdict(attempt) for attempt in attempts],
        "proof_custody": proof.bind(lineage),
        "targets": targets,
        "first_attempt_pass": sum(target["first_attempt_pass"] for target in targets.values()),
        "eventual_pass": sum(target["eventual_pass"] for target in targets.values()),
        "target_clustered_success_share": {
            metric: sum(target[metric] for target in targets.values()) / len(targets)
            for metric in ("first_attempt_success_share", "eventual_success_share")
        },
    }
