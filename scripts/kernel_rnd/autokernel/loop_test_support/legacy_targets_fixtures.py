"""Fail-fast guards for selection-only legacy target tests."""

import pytest

from ..loop import run


def _forbid_execution(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("selection reached execution or a provider")
    for module, names in ((run.claim, ("hold", "hold_cpu")),
                          (run.pool, ("provision", "drive")),
                          (run.gates, ("compiles", "op_correctness")),
                          (run.actors, ("AgentPlanner", "AgentCritic"))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
