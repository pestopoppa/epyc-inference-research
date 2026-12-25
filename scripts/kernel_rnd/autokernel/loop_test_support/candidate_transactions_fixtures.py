"""Shared candidate transactions test fixtures."""
from __future__ import annotations

from ..loop import campaign_control as control
from ..loop import candidate_transactions as transactions
from . import campaign_control_fixtures as _campaign_control


class FakeGitBackend:
    def __init__(self):
        self.refs: dict[tuple[str, str], str] = {}

    def plan(self, transaction_id, sources):
        return tuple(transactions.PreparedRef(
            item.repo_id, f"refs/autokernel/candidates/test/{transaction_id}/{item.repo_id}",
            item.commit, item.tree, item.object_format) for item in sources)

    def prepare(self, item):
        key = (item.repo_id, item.ref)
        old = self.refs.get(key)
        if old not in (None, item.commit):
            raise transactions.CandidateRecoveryRequired("prepared ref changed")
        self.refs[key] = item.commit

    def verify(self, item):
        if self.refs.get((item.repo_id, item.ref)) != item.commit:
            raise transactions.CandidateRecoveryRequired(
                f"restore exact prepared ref {item.repo_id}:{item.ref}")


def _manager(tmp_path, *, backend=None, fault_hook=None, verifiers=None):
    controller = control.CampaignController(_campaign_control._resolved(), tmp_path / "service")
    controller.__enter__()
    manager = transactions.CandidateTransactions(
        controller, git_backend=backend or FakeGitBackend(), fault_hook=fault_hook,
        verifiers=verifiers)
    return controller, manager
