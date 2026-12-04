"""Tests for the super-flagship benchmark harness; no inference is run."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super28', SCRIPTS / 'cpu_v12_super28_ab.py')
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def test_defaults_dry_run(capsys):
    assert harness.main(['--dry-run']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert len(receipt['cases']) == 6
    assert receipt['threads'] == 48
    case = receipt['cases']['ds41f:q8_0:0']
    assert list(case['arms']) == ['base_iqk', 'w13_23patch', 'super28_all']
    assert case['arms']['base_iqk']['command'][:3] == [
        'numactl', '--physcpubind=48-95', '--interleave=2,3']


def test_receipt_file(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert harness.main(['--dry-run', '--models', 'qwen38_27b', '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)


@pytest.mark.parametrize('arm', harness.ARMS)
def test_arms_clear_inherited_flags(arm):
    env = harness.make_env(dict.fromkeys(harness.ENV_KEYS, 'bad'), arm, True)
    assert all(env[k] in ('0', '1') for k in harness.IQK | harness.W13 | set().union(*harness.W14.values()))
    assert all(env[k] == '1' for k in harness.IQK)
    assert all(env[k] == ('0' if arm == 'base_iqk' else '1') for k in harness.W13)
    for group, flags in harness.W14.items():
        assert all(env[k] == ('1' if arm in (group, 'super28_all') else '0') for k in flags)
    assert (env['HIP_VISIBLE_DEVICES'], env['OMP_NUM_THREADS'], env['GGML_CPU_PROF']) == ('-1', '48', '1')


def test_unknown_arm():
    with pytest.raises(ValueError):
        harness.make_env({}, 'unknown')


@pytest.mark.parametrize('args', [
    ['--binary', '/mnt/raid0/llm/llama.cpp/build/bin/llama-bench'],
    ['--trials', '0'], ['--depths', '-1'], ['--depths', '0', '0'],
    ['--models', 'nope'], ['--arms', 'base_iqk'], ['--kv-types', 'q4_0'],
])
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        harness.main(['--dry-run', *args])


def test_frozen_symlink(tmp_path):
    link = tmp_path / 'bench'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/build/bin/llama-bench')
    with pytest.raises(ValueError):
        harness.check_binary(link)


def test_barrier_parser():
    line = '[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: '
    assert harness.parse_barriers(line + '4.5\n' + line + '2') == [4.5, 2]


@pytest.mark.parametrize('data', ['', '[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: nan'])
def test_invalid_barriers(data):
    with pytest.raises(ValueError):
        harness.parse_barriers(data)


def test_json_parser():
    suite = {'prompts': (4,), 'generation': 64}
    data = [{'n_prompt': 4, 'n_gen': 0, 'avg_ts': 10, 'n_depth': 0},
            {'n_prompt': 0, 'n_gen': 64, 'avg_ts': 5, 'n_depth': 0}]
    assert harness.parse_bench(json.dumps(data), suite, 0) == {'pp4': 10, 'tg64': 5}
    data.append(data[0])
    with pytest.raises(ValueError):
        harness.parse_bench(json.dumps(data), suite, 0)


def test_comparisons():
    assert harness.compare({'pp4': 4}, {'pp4': 6})['pp4'] == {'speedup': 1.5, 'delta_pct': 50}
    assert harness.compare_barriers([10, 4], [7, 5]) == [-3, 1]
    with pytest.raises(ValueError):
        harness.compare_barriers([1], [])


def test_missing_files():
    with pytest.raises(SystemExit):
        harness.main(['--binary', '/missing/bench'])


def test_execution_and_both_baselines(monkeypatch, tmp_path, capsys):
    binary = tmp_path / 'bench'
    binary.touch()
    model = tmp_path / 'model'
    model.touch()
    monkeypatch.setitem(harness.MODELS, 'ds41f', (str(model), {'prompts': (4,), 'generation': 64}))
    line = '[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: '
    def run(cmd, env, **kwargs):
        n = 1 + (env['GGML_CPU_GDN_CONV_T4'] == '1') + (env['GGML_CPU_ADD_RMS_NORM_FUSE'] == '1')
        rows = [{'n_prompt': 4, 'n_gen': 0, 'avg_ts': n},
                {'n_prompt': 0, 'n_gen': 64, 'avg_ts': n}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr=line + str(n))
    monkeypatch.setattr(harness.subprocess, 'run', run)
    assert harness.main(['--binary', str(binary), '--models', 'ds41f', '--depths', '0',
                         '--prof-barriers']) == 0
    case = json.loads(capsys.readouterr().out)['cases']['ds41f:q8_0:0']
    result = case['comparison']['super28_all']
    assert result['vs_base_iqk']['throughput']['pp4']['speedup'] == 3
    assert result['vs_w13_23patch']['throughput']['pp4']['speedup'] == 1.5
    assert result['vs_w13_23patch']['barrier_delta'] == [1]


def test_process_failure(monkeypatch, tmp_path, capsys):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setitem(harness.MODELS, 'ds41f', (str(binary), {'prompts': (4,), 'generation': 64}))
    monkeypatch.setattr(harness.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='failed'))
    assert harness.main(['--binary', str(binary), '--models', 'ds41f', '--depths', '0']) == 1
    assert 'failed' in capsys.readouterr().err
