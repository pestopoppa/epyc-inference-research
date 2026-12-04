import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import cpu_v12_wave20_21_ab as ab  # noqa: E402


@pytest.mark.parametrize('arm,enabled', [
    ('super40_base', set()),
    ('opt49_mmid_slab', {'GGML_IQK_MMID_PREFILL_SLAB'}),
    ('opt50_sparse_prealloc', {'LLAMA_DSV41_SPARSE_CHUNK_PREALLOC'}),
    ('opt51_kq_r16u', {'GGML_IQK_KQ_PREFILL_R16U'}),
    ('super44_all', set(ab.WAVE.values())),
])
def test_prefill_flags(arm, enabled):
    env = ab.make_env({key: '1' for key in (*ab.WAVE.values(), ab.ARGMAX)}, arm)
    assert {key for key in ab.WAVE.values() if env[key] == '1'} == enabled
    assert env[ab.ARGMAX] == '0'
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    for key in ab.SUPER_KEYS:
        assert env[key] == ab.super_env({}, 'super40_all')[key]


def test_spec_env_and_command():
    baseline = ab.make_env({}, 'super40_base')
    candidate = ab.make_env({}, 'opt55_host_argmax')
    assert {k for k in candidate if candidate[k] != baseline[k]} == {ab.ARGMAX}
    cmd = ab.spec_cmd(12, 'q8_0')
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert cmd[3] == ab.SERVER
    for flag, value in [('-td', '12'), ('--port', '18430'), ('--spec-draft-n-max', '3'),
                        ('-m', ab.MODELS['ds41f'][0]), ('-md', ab.DRAFT)]:
        assert cmd[cmd.index(flag) + 1] == value


def test_dry_run_receipt(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert ab.main(['--models', 'ds41f', '--kv-types', 'q8_0', '--depths', '8192',
                    '--trials', '1', '--spec-check', '--td', '7', '--dry-run',
                    '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    case = receipt['cases']['ds41f:q8_0:8192']
    assert set(case['arms']) == set(ab.ARMS)
    cmd = case['arms']['super40_base']['command']
    assert cmd[cmd.index('-p') + 1] == '512,2048'
    assert cmd[cmd.index('-n') + 1] == '64'
    spec = receipt['spec_check']['cases']['q8_0']['arms']
    assert set(spec) == set(ab.SPEC_ARMS)
    assert spec['opt55_host_argmax']['command'][spec['opt55_host_argmax']['command'].index('-td') + 1] == '7'


def test_parity_failure_returns_nonzero(monkeypatch, capsys):
    monkeypatch.setattr(ab.Path, 'is_file', lambda self: True)
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='', stderr=''))
    monkeypatch.setattr(ab, 'parse_bench', lambda *a: {'pp512': 1})
    monkeypatch.setattr(ab, 'spec_check', lambda args: {'cases': {'f16': {'comparisons': {
        'opt55_host_argmax': {'token_parity': False}}}}})
    assert ab.main(['--models', 'ds41f', '--kv-types', 'f16', '--depths', '0',
                    '--arms', 'super40_base', '--spec-check']) == 3
    assert not json.loads(capsys.readouterr().out)['spec_check']['cases']['f16']['comparisons'][
        'opt55_host_argmax']['token_parity']


def test_exact_token_parity():
    base = [{'tokens': [1, 2], 'tps': 1.0}]
    assert ab.compare_spec(base, [{'tokens': [1, 2], 'tps': 2.0}])['token_parity']
    assert not ab.compare_spec(base, [{'tokens': [1, 3], 'tps': 2.0}])['token_parity']


@pytest.mark.parametrize('args', [
    ['--arms', 'super44_all'], ['--depths', '-1'], ['--trials', '0'],
    ['--models', 'ds41f', 'ds41f'], ['--td', '0'],
])
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        ab.main(['--dry-run', *args])
