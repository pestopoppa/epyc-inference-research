import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / 'scripts/ds41_wave13_hc_softpool_ab.py'
spec = importlib.util.spec_from_file_location('wave13', PATH)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def rows():
    return [{'n_prompt': 512, 'n_gen': 0, 'avg_ts': 10},
            {'n_prompt': 2048, 'n_gen': 0, 'avg_ts': 20},
            {'n_prompt': 0, 'n_gen': 128, 'avg_ts': 5}]


def test_defaults_dry_run(capsys):
    assert w.main(['--dry-run']) == 0
    data = json.loads(capsys.readouterr().out)
    assert list(data['cases']) == ['q8_0:1024', 'q8_0:16384']
    assert list(data['cases']['q8_0:1024']['arms']) == [
        'w12_base', 'opt23_hc_pre', 'opt25_hc_mixes', 'w13_all']


def test_output_file(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert w.main(['--dry-run', '--out', str(out), '--prof-barriers']) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text())['prof_barriers']


def test_command():
    cmd = w.bench_cmd('bench', 'model', 2, 'q8_0', 1024)
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', 'bench']
    assert cmd[-2:] == ['-o', 'json']
    assert cmd[cmd.index('-ngl') + 1] == '0'


@pytest.mark.parametrize('arm', w.ARMS)
def test_env_arm(arm):
    env = w.make_env({key: 'inherited' for key in w.WAVE.values()}, arm)
    for name, key in w.WAVE.items():
        assert env[key] == ('1' if arm in (name, 'w13_all') else '0')
    assert all(env[key] == '1' for key in w.BASE)
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert env['OMP_NUM_THREADS'] == '48'
    assert env['GGML_CPU_PROF'] == '0'


def test_prof_env():
    assert w.make_env({}, 'w12_base', True)['GGML_CPU_PROF'] == '1'


def test_unknown_arm():
    with pytest.raises(ValueError):
        w.make_env({}, 'bad')


def test_frozen_path(tmp_path):
    link = tmp_path / 'bench'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/build/bin/llama-bench')
    with pytest.raises(ValueError):
        w.check_binary(link)


def test_parse_bench():
    assert w.parse_bench(json.dumps(rows()), 1024) == {'pp512': 10, 'pp2048': 20, 'tg128': 5}


@pytest.mark.parametrize('payload', ['{}', '[]', json.dumps(rows() + rows()),
                                    json.dumps([{**rows()[0], 'avg_ts': 0}])])
def test_bad_bench(payload):
    with pytest.raises(ValueError):
        w.parse_bench(payload, 1024)


def test_bad_depth():
    with pytest.raises(ValueError):
        w.parse_bench(json.dumps([{**row, 'n_depth': 7} for row in rows()]), 1024)


def test_barriers():
    line = '[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: '
    assert w.parse_barriers(line + '12.5\n' + line + '2e1') == [12.5, 20]
    assert w.compare_barriers([12.5, 20], [10, 25]) == [-2.5, 5]


@pytest.mark.parametrize('value', ['', 'nan', '-1', 'oops'])
def test_bad_barriers(value):
    with pytest.raises(ValueError):
        w.parse_barriers('[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: ' + value)


def test_barrier_count_mismatch():
    with pytest.raises(ValueError):
        w.compare_barriers([1], [1, 2])


def test_speedup():
    assert w.compare({'pp512': 10}, {'pp512': 15}) == {
        'pp512': {'speedup': 1.5, 'delta_pct': 50}}


@pytest.mark.parametrize('base,candidate', [({'x': 0}, {'x': 1}), ({'x': 1}, {'y': 1})])
def test_bad_comparison(base, candidate):
    with pytest.raises(ValueError):
        w.compare(base, candidate)


@pytest.mark.parametrize('args', [['--arms', 'opt23_hc_pre'], ['--depths', '0'],
                                  ['--trials', '0'], ['--kv-types', 'bad'],
                                  ['--arms', 'w12_base', 'w12_base']])
def test_cli_errors(args):
    with pytest.raises(SystemExit):
        w.main(['--dry-run', *args])


def test_missing_files():
    with pytest.raises(SystemExit):
        w.main(['--binary', '/missing/bench'])


def test_run_receipt(tmp_path, monkeypatch, capsys):
    bench, model = tmp_path / 'bench', tmp_path / 'model'
    bench.touch()
    model.touch()
    line = '[cpu_prof] SYNC measured ggml_barrier() calls per graph eval: 5.5\n'
    monkeypatch.setattr(w.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(rows()), stderr=line))
    assert w.main(['--binary', str(bench), '--ds41-model', str(model), '--depths', '1024',
                   '--arms', 'w12_base', 'w13_all', '--prof-barriers']) == 0
    case = json.loads(capsys.readouterr().out)['cases']['q8_0:1024']
    assert case['comparison']['w13_all']['barrier_delta'] == [0]
    assert case['comparison']['w13_all']['throughput']['tg128']['speedup'] == 1


def test_run_failure(tmp_path, monkeypatch):
    bench = tmp_path / 'file'
    bench.touch()
    monkeypatch.setattr(w.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=1, stderr='failed'))
    assert w.main(['--binary', str(bench), '--ds41-model', str(bench)]) == 1
