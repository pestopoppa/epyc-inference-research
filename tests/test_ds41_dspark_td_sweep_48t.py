import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ds41_dspark_td_sweep_48t as sweep  # noqa: E402


def sample(tps=10, tokens=None, drafted=10, accepted=5):
    return {'tps': tps, 'tokens': tokens or [1, 2], 'draft_n': drafted,
            'draft_n_accepted': accepted}


def test_defaults_dry_run(capsys):
    assert sweep.main(['--dry-run']) == 0
    data = json.loads(capsys.readouterr().out)
    assert list(data['arms']) == ['4', '8', '12', '16', '24', '48']
    assert data['arms']['4']['command'][0:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert data['arms']['4']['env']['GGML_CPU_HC_PRE_NORM_FUSE'] == '1'


def test_td_flag_and_options(capsys):
    assert sweep.main(['--dry-run', '--td-values', '8', '48', '--draft-max', '5', '--port', '18499']) == 0
    cmd = json.loads(capsys.readouterr().out)['arms']['8']['command']
    assert cmd[cmd.index('-td') + 1] == '8'
    assert cmd[cmd.index('-t') + 1] == '48'
    assert cmd[cmd.index('--spec-draft-n-max') + 1] == '5'
    assert cmd[cmd.index('--spec-draft-n-min') + 1] == '1'
    assert '-md' in cmd


@pytest.mark.parametrize('port', ['18399', '18500'])
def test_bad_port(port):
    with pytest.raises(SystemExit):
        sweep.main(['--dry-run', '--port', port])


def test_frozen_guard():
    with pytest.raises(SystemExit):
        sweep.main(['--dry-run', '--server-bin', '/mnt/raid0/llm/llama.cpp/bin/server'])


def test_frozen_symlink(tmp_path):
    link = tmp_path / 'server'
    link.symlink_to('/mnt/raid0/llm/llama.cpp/bin/server')
    with pytest.raises(SystemExit):
        sweep.main(['--dry-run', '--server-bin', str(link)])


@pytest.mark.parametrize('values', [['4'], ['48', '48'], ['0', '48'], [str(10**11), '48']])
def test_invalid_td(values):
    with pytest.raises(SystemExit):
        sweep.main(['--dry-run', '--td-values', *values])


def test_invalid_reps():
    with pytest.raises(SystemExit):
        sweep.main(['--dry-run', '--reps', '0'])


def test_receipt_file(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert sweep.main(['--dry-run', '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)


def test_missing_files():
    with pytest.raises(SystemExit):
        sweep.main(['--server-bin', '/nonexistent/experimental-server'])


def test_health_fail_fast():
    proc = Mock(returncode=7)
    proc.poll.return_value = 7
    with pytest.raises(RuntimeError, match='rc=7.*stderr tail'):
        sweep.wait_health(18428, proc, io.StringIO('failed'))


def test_best_speedup_parity():
    arms = {4: {'samples': [sample(20)]}, 8: {'samples': [sample(30, [9])]},
            48: {'samples': [sample(10)]}}
    best, speedup = sweep.evaluate(arms)
    assert (best, speedup) == (4, 2)
    assert not arms[8]['token_parity']
    assert arms[4]['acceptance_rate'] == 0.5
    assert arms[4]['median_tps'] == 20


def test_unequal_samples():
    with pytest.raises(ValueError, match='sample counts'):
        sweep.evaluate({48: {'samples': [sample()]}, 4: {'samples': []}})


def test_missing_acceptance():
    with pytest.raises(ValueError, match='missing draft'):
        sweep.summarize([sample(drafted=None, accepted=None)])


def test_zero_drafts():
    assert sweep.summarize([sample(drafted=0, accepted=0)])['acceptance_rate'] is None


def test_run_and_parity_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sweep.Path, 'is_file', lambda _: True)
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(sweep.subprocess, 'Popen', lambda *a, **k: proc)
    monkeypatch.setattr(sweep, 'wait_health', lambda *a: None)
    responses = iter([sample(20, [1])] * 3 + [sample(10, [2])] * 3)
    monkeypatch.setattr(sweep, 'completion', lambda *a: next(responses))
    monkeypatch.setattr(sweep, 'extract', lambda x: x)
    assert sweep.main(['--td-values', '4', '48', '--reps', '1', '--out', str(tmp_path / 'out')]) == 3
    data = json.loads(capsys.readouterr().out)
    assert data['best_td'] == 48
    assert proc.terminate.call_count == 2


def test_runtime_error(monkeypatch, capsys):
    monkeypatch.setattr(sweep.Path, 'is_file', lambda _: True)
    monkeypatch.setattr(sweep.subprocess, 'Popen', Mock(side_effect=OSError('failed')))
    assert sweep.main(['--td-values', '48']) == 1
    assert 'failed' in capsys.readouterr().err
