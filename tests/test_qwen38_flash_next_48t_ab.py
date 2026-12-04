import json
from types import SimpleNamespace

import pytest

from scripts import qwen38_flash_next_48t_ab as ab


def rows(depth=0):
    return [dict(n_prompt=p, n_gen=g, n_depth=depth, avg_ts=10)
            for p, g in [(4, 0), (512, 0), (2048, 0), (0, 64)]]


def test_defaults(capsys):
    assert ab.main(['--dry-run']) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data['cases']) == {'q8_0:0', 'q8_0:8192'}
    assert list(data['cases']['q8_0:0']['arms']) == list(ab.ARMS[:3])


def test_dry_run_output(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert ab.main(['--dry-run', '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)


@pytest.mark.parametrize('path', ['/mnt/raid0/llm/llama.cpp/build/bin/llama-bench',
                                   '/tmp/production-consolidated/bin', '/tmp/v11/bin'])
def test_frozen(path):
    with pytest.raises(ValueError):
        ab.check_binary(path)


def test_frozen_symlink(tmp_path):
    link = tmp_path / 'bench'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/build/bin/llama-bench')
    with pytest.raises(ValueError):
        ab.check_binary(link)


@pytest.mark.parametrize('arm,enabled', [
    ('base_iqk', set()),
    ('opt16_gdn_t4', {ab.WAVE[0]}),
    ('w12_super', set(ab.WAVE[:-1])),
    ('w14_super', set(ab.WAVE)),
])
def test_arm_flags(arm, enabled):
    env = ab.make_env({key: '1' for key in ab.WAVE}, arm)
    assert {key for key in ab.WAVE if env[key] == '1'} == enabled
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert env['OMP_NUM_THREADS'] == '48'
    assert env['GGML_IQK_PREFETCH_NTA'] == '1'


def test_unknown_arm():
    with pytest.raises(ValueError):
        ab.make_env({}, 'invalid')


def test_command():
    cmd = ab.bench_cmd('bench', 'model', ab.SUITE, 2, 'q8_0', 8192)
    assert cmd == ['numactl', '--physcpubind=48-95', '--interleave=2,3', 'bench',
                   '-m', 'model', '-t', '48', '-p', '4,512,2048', '-n', '64',
                   '-r', '2', '-ngl', '0', '-fa', '1', '-ctk', 'q8_0', '-ctv',
                   'q8_0', '-d', '8192', '-o', 'json']


def test_parse():
    assert ab.parse_bench(json.dumps(rows()), ab.SUITE, 0) == dict.fromkeys(
        ['pp4', 'pp512', 'pp2048', 'tg64'], 10.0)


@pytest.mark.parametrize('data', [[], rows() + rows()[:1], rows(1),
                                 [dict(n_prompt=4, n_gen=0, avg_ts=0)]])
def test_bad_rows(data):
    with pytest.raises(ValueError):
        ab.parse_bench(json.dumps(data), ab.SUITE, 0)


def test_compare():
    assert ab.compare({'pp4': 8}, {'pp4': 10}) == {
        'pp4': {'speedup': 1.25, 'delta_pct': 25.0}}


def test_compare_mismatch():
    with pytest.raises(ValueError):
        ab.compare({'a': 1}, {'b': 1})


@pytest.mark.parametrize('args', [['--trials', '0'], ['--depths', '-1'],
                                  ['--arms', 'w12_super'], ['--kv-types', 'bad'],
                                  ['--depths', '0', '0']])
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        ab.main(['--dry-run', *args])


def test_run_and_compare(tmp_path, monkeypatch, capsys):
    binary = tmp_path / 'bench'
    model = tmp_path / 'model'
    binary.touch()
    model.touch()
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(rows()), stderr=''))
    assert ab.main(['--binary', str(binary), '--model', str(model), '--depths', '0']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['cases']['q8_0:0']['comparison']['w12_super']['pp4']['speedup'] == 1


def test_subprocess_failure(tmp_path, monkeypatch):
    binary = tmp_path / 'bench'
    binary.touch()
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=2, stdout='', stderr='failed'))
    assert ab.main(['--binary', str(binary), '--model', str(binary), '--depths', '0']) == 1
