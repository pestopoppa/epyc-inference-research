"""Shared pending hypotheses fixtures."""

from __future__ import annotations

from autokernel.controller import experiments
from autokernel.loop import loop, resume

from . import resume_fixtures as base

EPOCH, TARGET, SRC = base.EPOCH, base.TARGET, base.SRC


AUTHORING_1 = "uses _mm512_permutexvar_epi8 with a non-GCC spelling; will not compile"


AUTHORING_2 = "wrong arity: Q4Bits_X4T_AVX512::prepare takes (x, j), called with (x)"


class Owner(base.Owner):
    """run.py's recorder: settle a resumed claim with `settle_outcome`, never `settle`."""

    def __init__(self, *args):
        super().__init__(*args)
        self.dispositions = []
        self.claims_at_disposal = []

    def _record(self, outcome):
        attempt = outcome.to_attempt()
        attempt.setdefault("spawn_parent", self.anchor)
        resume.bind_checkpoints(attempt, epoch=EPOCH, anchor_commit=self.anchor, target=TARGET)
        with experiments.ExperimentStore(self.store) as store:
            store.record(attempt, epoch=EPOCH, recorded_at=loop._now(), campaign_id="ak-loop")
        self.rows.append(attempt)
        if outcome.resumed_from is not None:
            with resume.ClaimLedger(self.store) as ledger:
                self.dispositions.append(ledger.settle_outcome(
                    outcome.resumed_from, self.anchor, result_status=outcome.status,
                    detail=outcome.reasons[0] if outcome.reasons else None))

    def record_abandoned(self, candidate):
        super().record_abandoned(candidate)
        if candidate.resumed_from is not None:
            with resume.ClaimLedger(self.store) as ledger:
                self.claims_at_disposal.append(
                    {row["checkpoint_id"]: row for row in ledger.rows()}
                    [candidate.resumed_from]["result_status"])


class NoPlanner(base.Planner):
    """Authors normally; the planner must NOT be asked for a new hypothesis."""

    def __init__(self, case, repo, **kwargs):
        super().__init__(repo, [], **kwargs)
        self.case = case

    def propose(self, context):
        self.case.fail("a pending accepted hypothesis resumes before the planner is asked")


class Fixture(base.Fixture):

    def setUp(self):
        super().setUp()
        self.owner = Owner(self.store, self.repo, self.anchor)

    def attempt(self, patch_verdicts, *, point=None, planner=None, author_attempts=3,
                gate=None, measure=None):
        """One iteration: a fresh (or resumed) accepted hypothesis, authored and judged."""
        planner = planner or (NoPlanner(self, self.repo) if point is not None
                              else base.Planner(self.repo, [base.hyp()]))
        critic = base.Critic([], list(patch_verdicts))
        outcome = loop.iterate(
            planner=planner, critic=critic, context={},
            measure=measure or (lambda h, p: self.fail("a rejected patch is never measured")),
            gate=gate or (lambda h, p: self.fail("a rejected patch is never gated")),
            commit=lambda h, p, c: None, hypothesis_rounds=3,
            record_abandoned=self.owner.record_abandoned, resume=point,
            author_attempts=author_attempts)
        self.owner.record(outcome)
        base.reset(self.repo)
        return outcome, planner

    def take(self, **overrides):
        queue, report = self.prepare(**overrides)
        return queue.take(base.Worker(self.repo), self.anchor), report

    def claim(self, checkpoint_id):
        return self.claims().get(checkpoint_id)


def rejected(reason):
    return loop.Review(False, reason)
