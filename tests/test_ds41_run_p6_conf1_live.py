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
    assert set(doc['commands']) == {'target'}
    assert 'draft-dspark' in doc['commands']['target']


def test_guards(tmp_path):
    with pytest.raises(ValueError, match='v11'):
        runner.run(args(tmp_path, server=Path('/tmp/cpu-v11/bin/llama-server')))
    with pytest.raises(ValueError, match='512'):
        runner.run(args(tmp_path, rounds=511))


def test_unsupported_native_logger_fails_before_launch(tmp_path, monkeypatch):
    binary = tmp_path / 'server'
    binary.write_bytes(b'no native logger')
    popen = Mock()
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    with pytest.raises(ValueError, match='b428d739'):
        runner.run(args(tmp_path, dry_run=False, server=binary))
    popen.assert_not_called()


def test_cleanup_when_health_fails(tmp_path, monkeypatch):
    binary = tmp_path / 'server'
    binary.write_bytes(b'LLAMA_DSPARK_CONF_LOG')
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(runner.subprocess, 'Popen', Mock(return_value=proc))
    monkeypatch.setattr(runner, 'wait_health', Mock(side_effect=RuntimeError('health failed')))
    with pytest.raises(RuntimeError, match='health failed'):
        runner.run(args(tmp_path, dry_run=False, server=binary))
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()


def test_live_reads_native_head_and_preserves_receipts(tmp_path, monkeypatch):
    binary = tmp_path / 'server'
    binary.write_bytes(b'LLAMA_DSPARK_CONF_LOG')
    proc = Mock()
    proc.poll.return_value = None
    popen = Mock(return_value=proc)
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    monkeypatch.setattr(runner, 'wait_health', Mock())
    a = args(tmp_path, dry_run=False, server=binary)

    def post(url, body):
        import json
        native = a.rounds_out.with_suffix('.native.jsonl')
        native.write_text(''.join(json.dumps({'round': i, 'slot': 0, 'n_past': i, 'block': 1,
                                              'conf': [0.8 if i % 2 else 0.2], 'accepted': [i % 2],
                                              'evaluated': [1], 'n_accepted': i % 2}) + '\n'
                                  for i in range(512)))
        return {'timings': {'draft_n': 512, 'draft_n_accepted': 256}}

    monkeypatch.setattr(runner.p6, '_post', post)
    doc = runner.run(a)
    assert doc['status'] == 'OK' and doc['conf1']['auc'] == 1
    assert doc['confidence_source'] == 'dspark_confidence_head'
    assert a.report_out.exists() and a.rounds_out.exists()
    env = popen.call_args.kwargs['env']
    assert env['LLAMA_DSPARK_CONF_PMIN_LOG'] == '0'
    assert env['LLAMA_DSPARK_SPECFIT'] == '0'
