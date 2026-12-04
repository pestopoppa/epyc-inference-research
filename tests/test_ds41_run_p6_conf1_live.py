import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('conf1_runner', SCRIPTS / 'ds41_run_p6_conf1_live.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def args(tmp_path, **kwargs):
    values = dict(server=runner.SERVER, rounds_out=tmp_path / 'rounds', report_out=tmp_path / 'report',
                  rounds=512, cost=0.5, date='2026-12-04', dry_run=True)
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_dry_run_and_signature(tmp_path):
    doc = runner.run(args(tmp_path))
    assert doc['status'] == 'DRY_RUN_OK'
    assert doc['conf1']['n_rounds'] == 512
    assert doc['validation']['status'] == 'OK'
    assert doc['content_sha256'] == runner.p6.canonical_sha(doc)
    assert not list(tmp_path.iterdir())
    assert doc['commands']['draft'][2:7] == ['numactl', '--cpunodebind=1', 'taskset', '-c', '24-31']
    assert '--interleave=2,3' in doc['commands']['target']


def test_guards(tmp_path):
    with pytest.raises(ValueError, match='v11'):
        runner.run(args(tmp_path, server=Path('/tmp/cpu-v11/bin/llama-server')))
    with pytest.raises(ValueError, match='512'):
        runner.run(args(tmp_path, rounds=511))


def test_cleanup_when_second_launch_fails(tmp_path, monkeypatch):
    proc = Mock()
    proc.poll.return_value = None
    popen = Mock(side_effect=[proc, OSError('launch failed')])
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    with pytest.raises(OSError, match='launch failed'):
        runner.run(args(tmp_path, dry_run=False))
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
