import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import cpu_v12_wave22_24_ab as ab  # noqa: E402


@pytest.mark.parametrize('arm', ab.ARMS)
def test_arm_flags(arm):
    env = ab.make_env({flag: '1' for flag in ab.WAVE.values()}, arm)
    enabled = set(ab.WAVE.values()) if arm == 'super51_all' else {ab.WAVE[arm]} if arm in ab.WAVE else set()
    assert {flag for flag in ab.WAVE.values() if env[flag] == '1'} == enabled
    assert env[ab.IQ4_NL] == '1'
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert all(env[key] == value for key, value in ab.super_env({}, 'super44_all').items()
               if key not in ab.WAVE.values() and key != ab.IQ4_NL)


def test_dry_run_receipt(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert ab.main(['--models', 'qwen38_flash_next', '--kv-types', 'q8_0', '--depths', '8192',
                    '--trials', '1', '--dry-run', '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    case = receipt['cases']['qwen38_flash_next:q8_0:8192']
    assert set(case['arms']) == set(ab.ARMS)
    cmd = case['arms']['super44_base']['command']
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', ab.BINARY]
    for flag, value in [('-m', ab.MODELS['qwen38_flash_next'][0]), ('-p', '512'), ('-n', '64'),
                        ('-ctk', 'q8_0'), ('-ctv', 'q8_0'), ('-d', '8192')]:
        assert cmd[cmd.index(flag) + 1] == value


def test_measurements_and_speedups(monkeypatch, capsys):
    monkeypatch.setattr(ab.Path, 'is_file', lambda self: True)
    rows = [{'n_prompt': 512, 'n_gen': 0, 'n_depth': 0, 'avg_ts': 3, 'samples_ts': [1, 3, 5]},
            {'n_prompt': 0, 'n_gen': 64, 'n_depth': 0, 'avg_ts': 4, 'samples_ts': [2, 4, 6]}]
    monkeypatch.setattr(ab.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(rows), stderr=''))
    assert ab.main(['--models', 'ds41f', '--kv-types', 'f16', '--depths', '0',
                    '--arms', 'super44_base', 'super51_all']) == 0
    case = json.loads(capsys.readouterr().out)['cases']['ds41f:f16:0']
    assert case['arms']['super51_all']['throughput_tps'] == {'pp512': 3, 'tg64': 4}
    assert case['comparison']['super51_all']['pp512']['speedup'] == 1


@pytest.mark.parametrize('args', [
    ['--arms', 'super51_all'], ['--depths', '-1'], ['--trials', '0'],
    ['--models', 'ds41f', 'ds41f'],
])
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        ab.main(['--dry-run', *args])
