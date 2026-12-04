"""Wave 15 harness tests; inference is mocked."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('wave15', SCRIPTS / 'cpu_v12_wave15_ab.py')
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def test_defaults_and_command(capsys):
    assert harness.main(['--dry-run']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert len(receipt['cases']) == 8
    assert receipt['trials'] == 2
    case = receipt['cases']['qwen38_27b:f16:8192']
    assert list(case['arms']) == list(harness.ARMS)
    cmd = case['arms']['super28_base']['command']
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert cmd[cmd.index('-ngl') + 1] == '0'
    assert cmd[cmd.index('-t') + 1] == '48'
    assert cmd[-2:] == ['-o', 'json']


def test_receipt_file(tmp_path, capsys):
    path = tmp_path / 'receipt.json'
    assert harness.main(['--dry-run', '--models', 'qwen38_flash_next', '--out', str(path)]) == 0
    assert json.loads(path.read_text()) == json.loads(capsys.readouterr().out)


@pytest.mark.parametrize('arm', harness.ARMS)
def test_arm_flags(arm):
    env = harness.make_env(dict.fromkeys(harness.ENV_KEYS, 'bad'), arm)
    baseline = harness.super_env({}, 'super28_all')
    assert all(env[key] == baseline[key] for key in harness.SUPER_KEYS)
    for name, flag in harness.WAVE15.items():
        assert env[flag] == ('1' if arm in (name, 'super31_all') else '0')
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert env['OMP_NUM_THREADS'] == '48'


def test_unknown_arm():
    with pytest.raises(ValueError):
        harness.make_env({}, 'invalid')


@pytest.mark.parametrize('args', [
    ['--binary', '/mnt/raid0/llm/llama.cpp/build/bin/llama-bench'],
    ['--trials', '0'], ['--depths', '-1'], ['--depths', '3', '3'],
    ['--models', 'bad'], ['--models', 'ds41f', 'ds41f'],
    ['--arms', 'opt32_fa_gqa'], ['--kv-types', 'q4_0'],
    ['--arms', 'super28_base', 'super28_base'],
])
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        harness.main(['--dry-run', *args])


def test_frozen_symlink(tmp_path):
    link = tmp_path / 'bench'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/build/bin/llama-bench')
    with pytest.raises(ValueError):
        harness.check_binary(link)


def test_parse_and_compare():
    suite = {'prompts': (4,), 'generation': 64}
    rows = [{'n_prompt': 4, 'n_gen': 0, 'avg_ts': 10, 'n_depth': 8192},
            {'n_prompt': 0, 'n_gen': 64, 'avg_ts': 5, 'n_depth': 8192}]
    result = harness.parse_bench(json.dumps(rows), suite, 8192)
    assert result == {'pp4': 10, 'tg64': 5}
    assert harness.compare(result, {'pp4': 15, 'tg64': 4}) == {
        'pp4': {'speedup': 1.5, 'delta_pct': 50},
        'tg64': {'speedup': 0.8, 'delta_pct': (0.8 - 1) * 100}}


@pytest.mark.parametrize('payload', ['{}', '[]', 'not json',
                                    '[{"n_prompt":4,"n_gen":0,"avg_ts":0}]'])
def test_invalid_json_results(payload):
    with pytest.raises(ValueError):
        harness.parse_bench(payload, {'prompts': (4,), 'generation': 64}, 0)


def test_comparison_mismatch():
    with pytest.raises(ValueError):
        harness.compare({'pp4': 1}, {'tg64': 1})


def test_missing_files():
    with pytest.raises(SystemExit):
        harness.main(['--binary', '/missing/bench'])


def test_execution(monkeypatch, tmp_path, capsys):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setitem(harness.MODELS, 'ds41f', (str(binary), {'prompts': (4,), 'generation': 64}))
    def run(cmd, env, **kwargs):
        n = 1 + sum(env[flag] == '1' for flag in harness.WAVE15.values())
        rows = [{'n_prompt': 4, 'n_gen': 0, 'avg_ts': n},
                {'n_prompt': 0, 'n_gen': 64, 'avg_ts': n}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr='')
    monkeypatch.setattr(harness.subprocess, 'run', run)
    assert harness.main(['--binary', str(binary), '--models', 'ds41f', '--kv-types', 'f16',
                         '--depths', '0']) == 0
    result = json.loads(capsys.readouterr().out)['cases']['ds41f:f16:0']['comparison']
    assert result['opt32_fa_gqa']['pp4'] == {'speedup': 2, 'delta_pct': 100}
    assert result['super31_all']['tg64'] == {'speedup': 4, 'delta_pct': 300}


def test_process_failure(monkeypatch, tmp_path, capsys):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setitem(harness.MODELS, 'ds41f', (str(binary), {'prompts': (4,), 'generation': 64}))
    monkeypatch.setattr(harness.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='failed'))
    assert harness.main(['--binary', str(binary), '--models', 'ds41f']) == 1
    assert 'failed' in capsys.readouterr().err
