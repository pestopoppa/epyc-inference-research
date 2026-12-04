import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import ds41_spec_verify_48t_ab as harness


def test_defaults_dry_run(capsys):
    assert harness.main(['--dry-run']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['draft_max'] == 3 and data['reps'] == 3
    assert list(data['arms']) == list(harness.ARMS[:3])


def test_dry_run_receipt(tmp_path):
    out = tmp_path / 'receipt.json'
    assert harness.main(['--dry-run', '--draft-max', '4', '--out', str(out)]) == 0
    assert json.loads(out.read_text())['draft_max'] == 4


@pytest.mark.parametrize('port', [18399, 18500])
def test_bad_port(port):
    with pytest.raises(ValueError):
        harness.check_port(port)


@pytest.mark.parametrize('port', [18400, 18499])
def test_port_edges(port):
    assert harness.check_port(port) == port


@pytest.mark.parametrize('path', ['/mnt/raid0/llm/llama.cpp/build/server',
                                  '/mnt/raid0/llm/kernels/production/cpu/server', '/tmp/cpu-v11/server'])
def test_frozen(path):
    with pytest.raises(ValueError):
        harness.check_binary(path)


def test_frozen_symlink(tmp_path):
    link = tmp_path / 'server'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/bin/server')
    with pytest.raises(ValueError):
        harness.check_binary(link)


def test_arm_flags():
    for arm in harness.ARMS:
        env = harness.make_env({harness.OPT6: 'wrong', harness.W13[0]: 'wrong'}, arm)
        assert env['HIP_VISIBLE_DEVICES'] == '-1' and env['OMP_NUM_THREADS'] == '48'
        assert env[harness.OPT6] == ('0' if arm == 'iqk_base' else '1')
        assert all(env[f] == ('1' if arm in harness.ARMS[2:] else '0') for f in harness.W12)
        assert all(env[f] == ('1' if arm == 'w13_super' else '0') for f in harness.W13)


def test_unknown_arm():
    with pytest.raises(ValueError):
        harness.make_env({}, 'bad')


def test_server_args():
    args = SimpleNamespace(server_bin='/tmp/server', model='target', draft_model='draft',
                           n_ctx=4096, port=18426, draft_max=4, kv_type='q8_0')
    cmd = harness.server_cmd(args)
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    for flag, value in [('-md', 'draft'), ('--spec-draft-n-max', '4'),
                        ('--spec-draft-n-min', '1'), ('-ngl', '0'), ('-ctk', 'q8_0'),
                        ('-ctv', 'q8_0'), ('--temp', '0'), ('--seed', '42')]:
        assert cmd[cmd.index(flag) + 1] == value


def test_health_fail_fast():
    proc = Mock(returncode=7)
    proc.poll.return_value = 7
    log = io.StringIO(''.join(f'line {i}\n' for i in range(50)))
    with pytest.raises(RuntimeError, match='line 49') as exc:
        harness.wait_health(18426, proc, log)
    assert 'line 0\n' not in str(exc.value)


def test_health_timeout():
    with pytest.raises(TimeoutError):
        harness.wait_health(18426, Mock(), io.StringIO('tail'), timeout=0)


def test_extract_acceptance():
    row = harness.extract({'tokens': [1, 2], 'timings': {'predicted_per_second': 8,
                          'draft_n': 10, 'draft_n_accepted': 7}})
    assert row['tps'] == 8 and row['acceptance_rate'] == 0.7


def test_extract_missing_telemetry():
    assert harness.extract({'tokens': [1], 'timings': {'predicted_per_second': 1}})['acceptance_rate'] is None


def test_log_acceptance():
    log = io.StringIO('draft acceptance = 0.70000 (    7 accepted /    10 generated), mean len = 2\n')
    assert harness.log_acceptance(log)[0]['acceptance_rate'] == 0.7


@pytest.mark.parametrize('response', [{'tokens': [], 'timings': {'predicted_per_second': 1}},
                                      {'tokens': [1], 'timings': {'predicted_per_second': 0}},
                                      {'tokens': [1], 'timings': {'predicted_per_second': 1, 'draft_n': 2}},
                                      {'tokens': [1], 'timings': {'predicted_per_second': 1,
                                                                  'draft_n': 1, 'draft_n_accepted': 2}}])
def test_bad_response(response):
    with pytest.raises(ValueError):
        harness.extract(response)


def test_compare_speedup_and_parity():
    base = [{'tokens': [1, 2], 'tps': 10}, {'tokens': [3], 'tps': 20}]
    result = harness.compare(base, [{'tokens': [1, 2], 'tps': 20}, {'tokens': [4], 'tps': 10}])
    assert result['paired_speedup_mean'] == 1.25
    assert not result['token_parity'] and result['sample_token_parity'] == [True, False]


def test_compare_bad_lengths():
    with pytest.raises(ValueError):
        harness.compare([], [])


@pytest.mark.parametrize('args', [['--port', '1'], ['--reps', '0'], ['--n-ctx', str(10**11)],
                                  ['--arms', 'w12_super'], ['--arms', 'iqk_base', 'iqk_base'],
                                  ['--kv-type', 'bad']])
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        harness.main(['--dry-run', *args])


def test_missing_files():
    with pytest.raises(SystemExit):
        harness.main(['--server-bin', '/missing/server'])


def test_live_parity_failure(monkeypatch, tmp_path, capsys):
    path = tmp_path / 'file'
    path.touch()
    proc = Mock()
    proc.poll.return_value = 0
    monkeypatch.setattr(harness.subprocess, 'Popen', lambda *a, **k: proc)
    monkeypatch.setattr(harness, 'wait_health', lambda *a: None)
    responses = iter([{'tokens': [i], 'timings': {'predicted_per_second': 1}} for i in [1, 2, 3, 1, 2, 4]])
    monkeypatch.setattr(harness, 'completion', lambda *a: next(responses))
    rc = harness.main(['--server-bin', str(path), '--model', str(path), '--draft-model', str(path),
                       '--reps', '1', '--arms', 'iqk_base', 'opt6_nobarrier'])
    assert rc == 3
    assert not json.loads(capsys.readouterr().out)['comparisons']['opt6_nobarrier']['token_parity']
