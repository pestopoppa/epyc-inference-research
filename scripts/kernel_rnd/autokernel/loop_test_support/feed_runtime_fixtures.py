"""Shared feed runtime test fixtures."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..loop import evidence_feed
from ..loop import feed_runtime as F
from . import evidence_feed_fixtures as _evidence


def binding(root=None, **kwargs):
    root = root or _evidence._root_repo()
    return F.InstalledFeedBinding(root, {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in F.ROOT_SOURCES}, "epoch-1", **kwargs)


def config(tmp_path, **kwargs):
    return F.FeedConfig("installed-feed", "epoch-1", str(tmp_path / "campaign" / "journal"),
                        str(tmp_path / "corpus"), str(tmp_path / "ledger" / "ledger.jsonl"),
                        str(tmp_path / "projection"), max_seconds=2, **kwargs)


def opened_owner(tmp_path, *, supported=False, cap=2):
    cfg = config(tmp_path, max_projection_entries=cap)
    Path(cfg.corpus_root).mkdir()
    _evidence._native_event(Path(cfg.source_root), Path(cfg.corpus_root))
    callbacks = ({"finding_projector": lambda *_: None,
                  "scope_verifier": lambda *_: True,
                  "use_verifier": lambda *_: True,
                  "result_verifier": lambda *_: True,
                  "support_rule_identity": "test:registered-support:v1"}
                 if supported else {})
    owner = F.FeedRuntimeOwner(cfg, binding(**callbacks))
    owner.drain()
    return owner


def _receipt_feed(tmp_path, base, lookup, eligibility, reader_id="receipt-feed"):
    return evidence_feed.EvidenceFeed(
        source_root=tmp_path / "source", corpus_root=tmp_path / "corpus",
        ledger_path=base / "ledger.jsonl", store_root=base / "store", root_repo=_evidence._root_repo(),
        current_epoch="epoch-1", reader_id=reader_id,
        finding_projector=F.ReceiptBackedFindingProjector(lookup, eligibility, epoch="epoch-1"),
        scope_verifier=lambda *_: True, use_verifier=lambda *_: True,
        result_verifier=lambda *_: True, support_rule_identity="test:comparison-receipt:v1")
