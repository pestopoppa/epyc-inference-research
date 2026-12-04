import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_wave25_26_ab as harness  # noqa: E402


def test_cumulative_env():
    previous = harness.make_env({}, 'super51_base')
    assert previous['GGML_IQK_IQ4_NL'] == '1'
    assert previous['GGML_CPU_Q2_0_AVX512'] == '1'
    for arm, flags in harness.WAVE.items():
        current = harness.make_env({}, arm)
        assert {k for k in harness.ENV_KEYS if previous[k] != current[k]} == set(flags)
        assert all(current[k] == '1' for k in flags)
        previous = current
    assert harness.make_env({}, 'super56_all') == previous
    with pytest.raises(ValueError):
        harness.make_env({}, 'bad')


def test_spec_command():
    cmd = harness.spec_cmd(12, 'f16', 4)
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    for flag, value in [('--port', '18436'), ('-td', '12'), ('--spec-draft-n-max', '4')]:
        assert cmd[cmd.index(flag) + 1] == value
    assert harness.DRAFT in cmd
    assert harness.MODELS['ds41f'][0] in cmd


def test_cli_validation():
    for args in (['--trials', '0'], ['--depths', '-1'], ['--td', '49'],
                 ['--arms', 'opt66_mxfp4_hybrid'], ['--models', 'bad'],
                 ['--models', 'ds41f', 'ds41f']):
        with pytest.raises(SystemExit):
            harness.main(args)


def test_missing_model_skipped(capsys):
    with patch.object(harness, 'check_binary'), patch.object(Path, 'is_file', return_value=False):
        assert harness.main(['--dry-run', '--models', 'ds41f', '--spec-check']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['cases'] == {}
    assert receipt['skipped_models']['ds41f']['reason'] == 'model file missing'
    assert receipt['spec_check']['skipped']


def test_dry_run_receipt(capsys, tmp_path):
    out = tmp_path / 'receipt.json'
    with patch.object(harness, 'check_binary'), patch.object(Path, 'is_file', return_value=True):
        assert harness.main(['--dry-run', '--models', 'ds41f', '--kv-types', 'f16',
                             '--depths', '0', '--arms', 'super51_base',
                             '--spec-check', '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    assert receipt['binary'] == harness.BINARY
    assert receipt['threads'] == 48 and receipt['cores'] == '48-95'
    assert receipt['nodes'] == '2,3' and receipt['skipped_models'] == {}
    item = receipt['cases']['ds41f:f16:0']['arms']['super51_base']
    assert item['command'][:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert set(item['env']) == harness.ENV_KEYS
    cases = receipt['spec_check']['cases']
    assert set(cases) == {'f16:3', 'f16:4'}
    assert set(cases['f16:3']['arms']) == set(harness.SPEC_ARMS)
