"""Versioned campaign lifecycle events and side-effect-free delivery replay."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from .assessment import canonical_digest, require_digest


class Phase(StrEnum):
    PROPOSED = "proposed"
    CLAIMED = "claimed"
    MEASURED = "measured"
    RETRACTED = "retracted"


SCHEMA = "akx.forum-lifecycle.v1"


_ALLOWED = {
    None: {Phase.PROPOSED},
    Phase.PROPOSED: {Phase.CLAIMED, Phase.RETRACTED},
    Phase.CLAIMED: {Phase.MEASURED, Phase.RETRACTED},
    Phase.MEASURED: {Phase.RETRACTED},
    Phase.RETRACTED: set(),
}


@dataclass(frozen=True)
class ForumEvent:
    campaign_id: str
    hypothesis_id: str
    phase: Phase
    producer_id: str
    recipient_hint: str | None
    receipt_sha256: str | None

    @classmethod
    def from_delivery(
        cls,
        *,
        authenticated_producer: str,
        campaign_id: str,
        hypothesis_id: str,
        phase: Phase,
        recipient_hint: str | None = None,
        receipt_sha256: str | None = None,
    ) -> "ForumEvent":
        """Take producer identity from the authenticated delivery context."""
        return cls(
            campaign_id, hypothesis_id, phase, authenticated_producer,
            recipient_hint, receipt_sha256,
        )

    def __post_init__(self):
        if not (self.campaign_id and self.hypothesis_id and self.producer_id):
            raise ValueError("campaign, hypothesis and authenticated producer are required")
        if not isinstance(self.phase, Phase):
            raise ValueError("phase must be typed")
        if self.phase is Phase.MEASURED:
            if self.receipt_sha256 is None:
                raise ValueError("measurement requires a receipt")
            require_digest(self.receipt_sha256)
        elif self.receipt_sha256 is not None:
            raise ValueError("only a measurement carries a receipt")

    def record(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_record(cls, record: dict, *, authenticated_producer: str) -> "ForumEvent":
        if record["schema"] != SCHEMA:
            raise ValueError("unsupported forum lifecycle schema")
        if record["producer_id"] != authenticated_producer:
            raise ValueError("producer identity differs from authenticated delivery")
        return cls.from_delivery(
            authenticated_producer=authenticated_producer,
            campaign_id=record["campaign_id"],
            hypothesis_id=record["hypothesis_id"],
            phase=Phase(record["phase"]),
            recipient_hint=record["recipient_hint"],
            receipt_sha256=record["receipt_sha256"],
        )

    @property
    def event_id(self) -> str:
        # Delivery routing can change while the semantic event stays the same.
        body = self.record()
        del body["recipient_hint"]
        return canonical_digest(body)


@dataclass(frozen=True)
class ForumReplay:
    """Immutable verified snapshot. The delivery cursor is owned by the caller."""

    campaign_id: str
    events: tuple[ForumEvent, ...] = ()

    def __post_init__(self):
        latest: dict[str, ForumEvent] = {}
        for event in self.events:
            if event.campaign_id != self.campaign_id:
                raise ValueError("event belongs to another campaign")
            prior = latest.get(event.hypothesis_id)
            if event.phase not in _ALLOWED[prior.phase if prior else None]:
                raise ValueError("invalid lifecycle transition")
            if event.phase is Phase.MEASURED and prior and event.producer_id != prior.producer_id:
                raise ValueError("measurement must come from the claimant")
            latest[event.hypothesis_id] = event

    def reconcile(self, pending: ForumEvent) -> ForumEvent | None:
        """Find a pending send in a fresh authoritative snapshot without advancing reads."""
        if pending.campaign_id != self.campaign_id:
            raise ValueError("pending event belongs to another campaign")
        return next((event for event in self.events if event.event_id == pending.event_id), None)

    def append(self, event: ForumEvent) -> "ForumReplay":
        if self.reconcile(event) is not None:
            return self
        return ForumReplay(self.campaign_id, (*self.events, event))

    def drain_old_tail(self, cursor: int, through: int) -> tuple[ForumEvent, ...]:
        """Preview unread events through a previously captured high-water mark."""
        if not 0 <= cursor <= through <= len(self.events):
            raise ValueError("invalid forum cursor or high-water mark")
        return self.events[cursor:through]
