"""Local forum, GPU-credit ledger, and verified Git-lineage rewards."""

from __future__ import annotations

import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any


class VerificationStarvationError(RuntimeError):
    """Raised when speculative work would consume reserved verifier credits."""


def _decimal(value: int | float | str | Decimal) -> Decimal:
    result = value if isinstance(value, Decimal) else Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("credit amounts must be finite and non-negative")
    return result


class RunScopedForum:
    """Append-only JSONL evidence for one campaign and source commit."""

    def __init__(self, path: str | Path, campaign_id: str, commit_sha: str):
        if not campaign_id or not commit_sha:
            raise ValueError("campaign_id and commit_sha are required")
        self.path = Path(path)
        self.campaign_id = campaign_id
        self.commit_sha = commit_sha

    def replay_id(self, hypothesis_key: str) -> str:
        identity = json.dumps(
            [self.campaign_id, self.commit_sha, hypothesis_key],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(identity).hexdigest()

    def post(
        self,
        *,
        worker_id: str,
        hypothesis_key: str,
        status: str,
        speedup_ratio: float,
        parent_sha: str | None,
        notes: str = "",
    ) -> dict[str, Any]:
        if status not in {"passed", "failed", "reverted"}:
            raise ValueError("status must be passed, failed, or reverted")
        if not worker_id or not hypothesis_key:
            raise ValueError("worker_id and hypothesis_key are required")
        record = {
            "campaign_id": self.campaign_id,
            "commit_sha": self.commit_sha,
            "replay_id": self.replay_id(hypothesis_key),
            "worker_id": worker_id,
            "hypothesis_key": hypothesis_key,
            "status": status,
            "speedup_ratio": float(speedup_ratio),
            "parent_sha": parent_sha,
            "notes": notes,
        }
        if not (record["speedup_ratio"] >= 0 and record["speedup_ratio"] < float("inf")):
            raise ValueError("speedup_ratio must be finite and non-negative")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            written = os.write(fd, payload)
            if written != len(payload):
                raise OSError("short append while writing forum record")
        finally:
            os.close(fd)
        return record

    def list_posts(
        self,
        *,
        hypothesis_key: str | None = None,
        parent_sha: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        posts: list[dict[str, Any]] = []
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                post = json.loads(line)
                if post.get("campaign_id") != self.campaign_id:
                    continue
                if post.get("commit_sha") != self.commit_sha:
                    continue
                if hypothesis_key is not None and post.get("hypothesis_key") != hypothesis_key:
                    continue
                if parent_sha is not None and post.get("parent_sha") != parent_sha:
                    continue
                posts.append(post)
        return posts

    def failed_hypotheses(self) -> list[dict[str, Any]]:
        return [post for post in self.list_posts() if post["status"] == "failed"]

    def best_verified_post(self) -> dict[str, Any] | None:
        passed = [post for post in self.list_posts() if post["status"] == "passed"]
        return max(passed, key=lambda post: post["speedup_ratio"], default=None)


class GpuCreditLedger:
    """Conserving credit pool that reserves demand-scaled verification capacity."""

    def __init__(
        self,
        total_credits: int | float | str | Decimal,
        verification_reserve: int | float | str | Decimal,
        *,
        demand_step: int | float | str | Decimal = "0.25",
    ):
        self.total = _decimal(total_credits)
        self.base_reserve = _decimal(verification_reserve)
        self.demand_step = _decimal(demand_step)
        if self.base_reserve > self.total:
            raise ValueError("verification reserve cannot exceed total credits")
        self.candidate_spent = Decimal(0)
        self.verification_spent = Decimal(0)

    @property
    def spent(self) -> Decimal:
        return self.candidate_spent + self.verification_spent

    @property
    def remaining(self) -> Decimal:
        return self.total - self.spent

    @property
    def conserved_total(self) -> Decimal:
        return self.remaining + self.spent

    def demand_multiplier(self, verification_queue_depth: int) -> Decimal:
        if verification_queue_depth < 0:
            raise ValueError("verification queue depth cannot be negative")
        return Decimal(1) + self.demand_step * verification_queue_depth

    def reserved_verification_budget(self, verification_queue_depth: int = 0) -> Decimal:
        return self.base_reserve * self.demand_multiplier(verification_queue_depth)

    def submit_candidate(
        self, cost: int | float | str | Decimal, *, verification_queue_depth: int = 0
    ) -> Decimal:
        debit = _decimal(cost)
        reserve = self.reserved_verification_budget(verification_queue_depth)
        if self.remaining - debit < reserve:
            raise VerificationStarvationError(
                "candidate debit would encroach on the demand-scaled verification reserve"
            )
        self.candidate_spent += debit
        return debit

    def run_verification(
        self, cost: int | float | str | Decimal, *, verification_queue_depth: int = 0
    ) -> Decimal:
        debit = _decimal(cost) * self.demand_multiplier(verification_queue_depth)
        if debit > self.remaining:
            raise ValueError("insufficient GPU credits for verification run")
        self.verification_spent += debit
        return debit


def compute_lineage_rewards(
    parents: dict[str, str | None],
    verified_speedups: dict[str, int | float | str | Decimal],
    *,
    baseline_speedup: int | float | str | Decimal = 1,
) -> dict[str, Decimal]:
    """Attribute the best verified frontier gain once, along its Git ancestry.

    Each credited commit receives only the increase over the best verified
    ancestor. Sibling branches compete for the single best frontier; their gains
    are not added together. The returned deltas therefore sum to the winning
    frontier's gain over the baseline without rewarding the same gain twice.
    """
    baseline = _decimal(baseline_speedup)
    records = {sha: _decimal(value) for sha, value in verified_speedups.items()}
    if set(records) - set(parents):
        raise ValueError("every verified record must have a parent entry")
    for sha, parent in parents.items():
        if parent is not None and parent not in parents:
            raise ValueError(f"unknown parent {parent!r} for commit {sha!r}")

    def ancestry(sha: str) -> list[str]:
        chain: list[str] = []
        seen: set[str] = set()
        current: str | None = sha
        while current is not None:
            if current in seen:
                raise ValueError("commit parent graph contains a cycle")
            seen.add(current)
            chain.append(current)
            current = parents[current]
        return list(reversed(chain))

    if not records:
        return {}
    winner = max(records, key=lambda sha: (records[sha], sha))
    chain = ancestry(winner)
    rewards: dict[str, Decimal] = {}
    best = baseline
    for sha in chain:
        value = records.get(sha)
        if value is not None and value > best:
            rewards[sha] = value - best
            best = value
    return rewards

