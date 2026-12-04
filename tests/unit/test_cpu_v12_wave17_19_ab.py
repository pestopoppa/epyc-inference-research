import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('wave17_19', SCRIPTS / 'cpu_v12_wave17_19_ab.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def rows(scale=1):
    return json.dumps([
        {'n_prompt': 512, 'n_gen': 0, 'n_depth': 8192, 'avg_ts': 20 * scale,
         'samples_ts': [10 * scale, 30 * scale, 20 * scale]},
        {'n_prompt': 0, 'n_gen': 64, 'n_depth': 8192, 'avg_ts': 4 * scale,
         'samples_ts': [3 * scale, 5 * scale, 4 * scale]},
    ])


def test_arms_are_independent_and_all_combines_flags():
    flags = set().union(*bench.WAVE.values())
    for arm in bench.ARMS:
        env = bench.make_env({key: 'contaminated' for key in bench.ENV_KEYS}, arm)
        enabled = flags if arm == 'super40_all' else bench.WAVE.get(arm, set())
        assert {key for key in flags if env[key] == '1'} == enabled
        assert all(env[key] == '0' for key in flags - enabled)
        assert all(env[key] == '1' for key in bench.WAVE16)
        assert env['GGML_IQK'] == '1'
        assert env['HIP_VISIBLE_DEVICES'] == '-1'
        assert env['OMP_NUM_THREADS'] == '48'
    with pytest.raises(ValueError):
        bench.make_env({}, 'invalid')


def test_parse_median_and_reject_invalid():
    assert bench.parse_bench(rows(), bench.SUITE, 8192) == {'pp512': 20, 'tg64': 4}
    data = json.loads(rows())
    data[0]['samples_ts'] = [1, 100, 2]
    assert bench.parse_bench(json.dumps(data), bench.SUITE, 8192)['pp512'] == 2
    for samples in ([], [0], [-1], [float('nan')], [float('inf')]):
        data[0]['samples_ts'] = samples
        with pytest.raises(ValueError):
            bench.parse_bench(json.dumps(data), bench.SUITE, 8192)
    with pytest.raises(ValueError):
        bench.parse_bench(rows(), bench.SUITE, 0)


def test_dry_run_receipt_and_output(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert bench.main(['--dry-run', '--models', 'ds41f', 'qwen38_flash_next',
                       '--kv-types', 'f16', 'q8_0', '--depths', '0', '16384',
                       '--arms', 'super32_base', 'super40_all', '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    assert len(receipt['cases']) == 8
    case = receipt['cases']['ds41f:f16:0']
    item = case['arms']['super40_all']
    assert item['command'][:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert item['command'][3] == bench.BINARY
    assert item['command'][item['command'].index('-p') + 1] == '512'
    assert item['command'][item['command'].index('-n') + 1] == '64'
    assert 'throughput_tps' not in item
    assert 'comparison' not in case


def test_run_comparison(monkeypatch, capsys):
    monkeypatch.setattr(bench.Path, 'is_file', lambda self: True)
    def run(cmd, env, **kwargs):
        return SimpleNamespace(returncode=0, stdout=rows(2 if env['GGML_IQK_FA_BALANCED_SPLIT'] == '1' else 1), stderr='')
    monkeypatch.setattr(bench.subprocess, 'run', run)
    assert bench.main(['--models', 'qwen38_27b', '--kv-types', 'q8_0', '--depths', '8192',
                       '--arms', 'super32_base', 'opt38_fa_balanced']) == 0
    case = json.loads(capsys.readouterr().out)['cases']['qwen38_27b:q8_0:8192']
    assert case['arms']['opt38_fa_balanced']['throughput_tps'] == {'pp512': 40, 'tg64': 8}
    assert case['comparison']['opt38_fa_balanced']['pp512']['speedup'] == 2
    assert case['comparison']['super32_base']['tg64']['speedup'] == 1


@pytest.mark.parametrize('args', [
    ['--trials', '0'], ['--depths', '-1'], ['--models', 'ds41f', 'ds41f'],
    ['--arms', 'super40_all'], ['--binary', '/mnt/raid0/llm/llama.cpp/llama-bench'],
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        bench.main(['--dry-run', *args])


def test_failed_process(monkeypatch, capsys):
    monkeypatch.setattr(bench.Path, 'is_file', lambda self: True)
    monkeypatch.setattr(bench.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='failed', stdout=''))
    assert bench.main(['--models', 'ds41f', '--kv-types', 'f16', '--depths', '0',
                       '--arms', 'super32_base']) == 1
    assert 'failed rc=1' in capsys.readouterr().err
