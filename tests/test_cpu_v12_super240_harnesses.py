"""Mock tests for the Super-240 48T harnesses."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super240_ab as ab  # noqa: E402
import cpu_v12_super240_parity as parity  # noqa: E402


def test_flags_and_environment():
    assert len(ab.S240_FLAGS) == 11
    assert ab.BINARY.endswith('/build-s240-exp/bin/llama-bench')
    assert ab.SERVER.endswith('/build-s240-exp/bin/llama-server')
    for arm, expected in [('baseline_off', set()), ('super230_core', set(ab.S230_STACK)),
                          ('super240_all', set(ab.NEW_FLAGS))]:
        env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), arm)
        assert {k for k in ab.NEW_FLAGS if env[k] != '0'} == expected
    assert parity.make_env({}, True) == {**ab.make_env({}, 'super240_all'), **parity.CONTROLS}


@pytest.mark.parametrize('nodes', ['2,3', '1,2,3'])
def test_dry_runs(nodes, tmp_path):
    out = tmp_path / 'out.json'
    assert ab.main(['--dry-run', '--models', 'ds41f', '--depths', '0', '--kv-types', 'f16',
                    '--spec-check', '--nodes', nodes, '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['nodes'] == nodes
    assert f'--interleave={nodes}' in r['cases']['ds41f:f16:0']['arms']['super240_all']['command']
    assert f'--interleave={nodes}' in r['spec_check']['cases']['f16:2']['arms']['super240_all']['command']
    assert parity.main(['--dry-run', '--models', 'ds41f', '--nodes', nodes, '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['nodes'] == nodes
    assert f'--interleave={nodes}' in r['models']['ds41f']['arms']['super240_all']['command']


def test_checkpoint_survives_later_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(ab, 'check_binary', lambda p: None)
    monkeypatch.setattr(ab.Path, 'is_file', lambda self: True)
    monkeypatch.setattr(ab, 'parse_bench', lambda *a: {'tg': 1.0})
    monkeypatch.setattr(ab, 'compare', lambda *a: {'ok': True})
    calls = iter([SimpleNamespace(returncode=0, stdout='ok', stderr='')] * 3)
    def run(*a, **k):
        try:
            return next(calls)
        except StopIteration:
            raise RuntimeError('interrupted')
    monkeypatch.setattr(ab.subprocess, 'run', run)
    out = tmp_path / 'out.json'
    assert ab.main(['--models', 'qwen38_27b', '--depths', '0', '1', '--kv-types', 'f16', '--out', str(out)]) == 1
    assert list(json.loads(out.read_text())['cases']) == ['qwen38_27b:f16:0']


def test_spec_error_and_atomic_replace(monkeypatch, tmp_path):
    monkeypatch.setattr(ab, 'check_binary', lambda p: None)
    monkeypatch.setattr(ab.Path, 'is_file', lambda self: True)
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='ok', stderr=''))
    monkeypatch.setattr(ab, 'parse_bench', lambda *a: {'tg': 1.0})
    monkeypatch.setattr(ab, 'compare', lambda *a: {'ok': True})
    monkeypatch.setattr(ab.subprocess, 'Popen', lambda *a, **k: (_ for _ in ()).throw(OSError('boom')))
    out = tmp_path / 'out.json'
    assert ab.main(['--models', 'ds41f', '--depths', '0', '--kv-types', 'f16', '--spec-check', '--out', str(out)]) == 4
    r = json.loads(out.read_text())
    assert 'boom' in r['spec_check']['cases']['f16:2']['arms']['baseline_off']['error']
    assert list(tmp_path.iterdir()) == [out]


def test_parity_checkpoint_survives_later_model_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(parity, 'check_binary', lambda p: None)
    monkeypatch.setattr(parity.Path, 'is_file', lambda self: True)
    calls = iter([[{'token': 1}], [{'token': 1}]])
    def run(*a):
        try:
            return next(calls)
        except StopIteration:
            raise RuntimeError('server failed')
    monkeypatch.setattr(parity, 'run_arm', run)
    monkeypatch.setattr(parity, 'compare', lambda *a: {'verdict': 'PASS'})
    out = tmp_path / 'out.json'
    assert parity.main(['--models', 'ds41f', 'qwen38_27b', '--out', str(out)]) == 1
    assert list(json.loads(out.read_text())['models']) == ['ds41f']
