import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / 'scripts/benchmark/weekend_mi210_queue.py'


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('wq', SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    row = tmp_path / 'row'
    row.mkdir()
    (row / 'STOP').write_text('')
    monkeypatch.setattr(m, 'EA_ROW', row)
    monkeypatch.setattr(m, 'SUMMARY', tmp_path / 'S.json')
    monkeypatch.setattr(m, 'LOG_DIR', tmp_path / 'logs')
    return m


def test_dry_run_keeps_stop(q):
    assert q.main(['--dry-run', '--arm-weekend']) == 0
    assert (q.EA_ROW / 'STOP').exists()


def test_refuse_without_arm(q, monkeypatch):
    monkeypatch.setattr(q.subprocess, 'run', lambda *a, **k: pytest.fail('ran'))
    assert q.main([]) != 0
    assert (q.EA_ROW / 'STOP').exists()


def test_armed_mocked(q, monkeypatch):
    calls = []

    def fake(cmd, env, **k):
        calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 3 if 'ds41' in cmd[1] else 0)
    monkeypatch.setattr(q.subprocess, 'run', fake)
    rc = q.main(['--arm-weekend', '--ea-max-hours', '2'])
    assert rc == 1 and len(calls) == 2  # p6 failure isolated, ea_pool still ran
    assert not (q.EA_ROW / 'STOP').exists()
    env = calls[1][1]
    assert env['REGION_LOCK'] == str(q.REGION_LOCK)
    assert env['PATH'].startswith(str(q.ORCH_SCRIPTS))
    assert int(env['FILLER_DEADLINE']) > 0
    doc = json.loads(q.SUMMARY.read_text())
    assert doc['status'] == 'PARTIAL_FAIL' and [s['rc'] for s in doc['steps']] == [3, 0]
    assert all(s['wall_s'] is not None and s['receipt'] for s in doc['steps'])


def test_stop_on_error_and_no_deadline(q, monkeypatch):
    calls = []
    monkeypatch.setattr(q.subprocess, 'run',
                        lambda cmd, env, **k: calls.append(env) or subprocess.CompletedProcess(cmd, 1))
    monkeypatch.delenv('FILLER_DEADLINE', raising=False)
    assert q.main(['--arm-weekend', '--stop-on-error']) == 1
    assert len(calls) == 1 and 'FILLER_DEADLINE' not in calls[0]
    assert (q.EA_ROW / 'STOP').exists()


def test_cli_subprocess_dry_run():
    r = subprocess.run([sys.executable, str(SRC), '--dry-run'], capture_output=True, text=True)
    assert r.returncode == 0 and '"stop_present"' in r.stdout
