import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super60_ab as harness  # noqa: E402


def test_cumulative_arms():
    previous = harness.make_env({'GGML_CPU_RMS_NORM_ZMM': '1'}, 'super53_base')
    for key in ('GGML_IQK_MXFP4', 'GGML_IQK_IQ4_NL', 'GGML_IQK_NVFP4',
                'GGML_IQK_MXFP4_FUSED_HYBRID', 'GGML_IQK_NVFP4_PANEL'):
        assert previous[key] == '1'
    assert all(previous[k] == '1' for k in harness.SUPER_WAVE.values())
    for arm, flags in harness.WAVE.items():
        current = harness.make_env({}, arm)
        assert {k for k in harness.ENV_KEYS if previous[k] != current[k]} == set(flags)
        assert all(current[k] == '1' for k in flags)
        previous = current
    with pytest.raises(ValueError):
        harness.make_env({}, 'bad')


@pytest.mark.parametrize('depth', [2, 3, 4])
def test_spec_command(depth):
    cmd = harness.spec_cmd(12, 'f16', depth)
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    for flag, value in [('--port', '18438'), ('-td', '12'),
                        ('--spec-draft-n-max', str(depth)), ('-ctk', 'f16'), ('-ctv', 'f16')]:
        assert cmd[cmd.index(flag) + 1] == value
    assert harness.SERVER in cmd and harness.DRAFT in cmd and harness.MODELS['ds41f'][0] in cmd


@pytest.mark.parametrize('args', [
    ['--trials', '0'], ['--depths', '-1'], ['--td', '49'],
    ['--arms', 'super60_all'], ['--models', 'bad'], ['--models', 'ds41f', 'ds41f'],
])
def test_cli_validation(args):
    with pytest.raises(SystemExit):
        harness.main(args)


def test_missing_models_skipped(capsys):
    with patch.object(harness, 'check_binary'), patch.object(Path, 'is_file', return_value=False):
        assert harness.main(['--dry-run', '--spec-check']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert not receipt['cases']
    assert set(harness.MODELS) == set(receipt['skipped_models']) - {'ds41f_spec'}
    assert receipt['spec_check']['skipped']


def test_dry_run_receipt(capsys, tmp_path):
    out = tmp_path / 'receipt.json'
    with patch.object(harness, 'check_binary'), patch.object(Path, 'is_file', return_value=True):
        assert harness.main(['--dry-run', '--kv-types', 'f16', '--depths', '0',
                             '--spec-check', '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    assert len(receipt['cases']) == 5
    assert receipt['binary'] == harness.BINARY
    assert receipt['threads'] == 48 and receipt['cores'] == '48-95'
    item = receipt['cases']['ds41f:f16:0']['arms']['super53_base']
    assert set(item['env']) == harness.ENV_KEYS
    cases = receipt['spec_check']['cases']
    assert set(cases) == {'f16:2', 'f16:3', 'f16:4'}
    for depth in (2, 3, 4):
        arms = cases[f'f16:{depth}']['arms']
        assert set(arms) == set(harness.SPEC_ARMS)
        for item in arms.values():
            cmd = item['command']
            assert cmd[cmd.index('--spec-draft-n-max') + 1] == str(depth)
            assert cmd[cmd.index('-td') + 1] == '12'
