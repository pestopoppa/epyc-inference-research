"""Shared cpu quiet region backoff fixtures."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

from ..loop import claim


@pytest.fixture
def native(tmp_path, monkeypatch):
    claim._ensure_orchestrator_importable()
    import importlib
    quiet = importlib.import_module('src.runtime.gpu_quiet_lock')
    regions = importlib.import_module('src.runtime.cpu_region_lock')
    cli = importlib.import_module('src.runtime.region_lock_cli')
    # Fresh worker API check: fail rather than silently use an older unbounded owner.
    assert 'region_attempt_s' in inspect.signature(quiet.gpu_quiet_then_regions).parameters
    assert Path(quiet.__file__).resolve() == Path('/mnt/raid0/llm/epyc-orchestrator/src/runtime/gpu_quiet_lock.py')
    monkeypatch.setenv('ORCHESTRATOR_TMP_DIR', str(tmp_path / 'private-native-locks'))
    monkeypatch.setenv('ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT', '1')
    monkeypatch.setenv('EPYC_LOCK_FIFO', '0')
    monkeypatch.setattr(cli, '_preflight', lambda **kwargs: None)
    assert quiet.gpu_quiet_lock_path().parent == tmp_path / 'private-native-locks'
    # A CPU-only claim or preflight refusal need not create the quiet file.
    # Establish readable private custody through the ORIGINAL native provider;
    # None stays an unknown observation, never an alias for no live owners.
    with quiet.gpu_quiet_lock('exclusive', role='private-fixture-custody', timeout_s=1):
        assert quiet.lock_owners() == {os.getpid(): 'exclusive'}
    assert quiet.lock_owners() == {}
    return quiet, regions
