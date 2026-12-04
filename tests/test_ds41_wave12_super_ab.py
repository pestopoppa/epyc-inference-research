import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    'wave12', Path(__file__).resolve().parents[1] / 'scripts/ds41_wave12_super_ab.py')
w = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w)


def rows(suite, depth=16384):
    return [{'n_prompt': p, 'n_gen': 0, 'n_depth': depth, 'avg_ts': 10.0}
            for p in suite['prompts']] + [
        {'n_prompt': 0, 'n_gen': suite['generation'], 'n_depth': depth, 'avg_ts': 20.0}]


def test_defaults_dry_run(capsys):
    assert w.main(['--dry-run']) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data['suites']) == {'ds41f', 'qwen38'}
    case = data['suites']['ds41f']['cases']['f16:16384']
    assert set(case['arms']) == {'flagship17', 'super_all'}
    assert data['trials'] == 2


def test_receipt_file(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert w.main(['--dry-run', '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)


@pytest.mark.parametrize('arm', w.ARMS)
def test_arm_env(arm):
    env = w.make_env({key: 'contaminated' for key in w.WAVE.values()}, arm)
    assert all(env[k] == '1' for k in w.BASE)
    assert all(env[k] == ('1' if arm in (name, 'super_all') else '0')
               for name, k in w.WAVE.items())
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert env['OMP_NUM_THREADS'] == '48'


def test_command_flags():
    cmd = w.bench_cmd('bench', 'model', w.SUITES['ds41f'], 2, 'q8_0', 32768)
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    for flag, value in [('-ctk', 'q8_0'), ('-ctv', 'q8_0'), ('-d', '32768'),
                        ('-ngl', '0'), ('-o', 'json')]:
        assert cmd[cmd.index(flag) + 1] == value


@pytest.mark.parametrize('path', ['/tmp/v11/bin/llama-bench',
                                  '/mnt/raid0/llm/llama.cpp/build/bin/llama-bench',
                                  '/tmp/production-consolidated/bin/llama-bench'])
def test_frozen(path):
    with pytest.raises(ValueError, match='frozen'):
        w.check_binary(path)


def test_frozen_symlink(tmp_path):
    target = tmp_path / 'v11'
    target.mkdir()
    link = tmp_path / 'bench'
    link.symlink_to(target / 'llama-bench')
    with pytest.raises(ValueError, match='frozen'):
        w.check_binary(link)


def test_parse():
    suite = w.SUITES['qwen38']
    assert w.parse_bench(json.dumps(rows(suite)), suite, 16384)['tg64'] == 20


@pytest.mark.parametrize('mutation', ['duplicate', 'missing', 'invalid', 'depth', 'object'])
def test_parse_errors(mutation):
    suite = w.SUITES['ds41f']
    data = rows(suite)
    if mutation == 'duplicate':
        data.append(data[0])
    elif mutation == 'missing':
        data.pop()
    elif mutation == 'invalid':
        data[0]['avg_ts'] = 0
    elif mutation == 'depth':
        data[0]['n_depth'] = 1
    else:
        data = {}
    with pytest.raises(ValueError):
        w.parse_bench(json.dumps(data), suite, 16384)


def test_compare():
    assert w.compare({'pp': 8}, {'pp': 10}) == {'pp': {'speedup': 1.25, 'delta_pct': 25.0}}
    with pytest.raises(ValueError):
        w.compare({'pp': 0}, {'pp': 10})
    with pytest.raises(ValueError):
        w.compare({'pp': 1}, {'tg': 1})


@pytest.mark.parametrize('args', [['--trials', '0'], ['--depths', '0'],
                                  ['--arms', 'super_all'], ['--kv-types', 'bad'],
                                  ['--suites', 'ds41f', 'ds41f']])
def test_cli_errors(args):
    with pytest.raises(SystemExit):
        w.main(['--dry-run', *args])


def test_run_comparison(tmp_path, monkeypatch, capsys):
    binary = tmp_path / 'bench'
    model = tmp_path / 'model'
    binary.touch()
    model.touch()
    def run(cmd, **kwargs):
        data = rows(w.SUITES['ds41f'])
        if kwargs['env'][w.WAVE['opt19_lid_topk']] == '1':
            for row in data:
                row['avg_ts'] *= 1.25
        return SimpleNamespace(returncode=0, stdout=json.dumps(data), stderr='')
    monkeypatch.setattr(w.subprocess, 'run', run)
    assert w.main(['--binary', str(binary), '--ds41-model', str(model), '--suites', 'ds41f',
                   '--kv-types', 'f16', '--arms', 'opt19_lid_topk', 'flagship17']) == 0
    data = json.loads(capsys.readouterr().out)
    comparison = data['suites']['ds41f']['cases']['f16:16384']['comparison']
    assert comparison['opt19_lid_topk']['pp512']['delta_pct'] == 25


def test_subprocess_failure(tmp_path, monkeypatch):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setattr(w.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='failed', stdout=''))
    assert w.main(['--binary', str(binary), '--ds41-model', str(binary), '--suites', 'ds41f',
                   '--kv-types', 'f16']) == 1
