import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super100', SCRIPTS / 'cpu_v12_super100_ab.py')
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def test_arms_and_environment():
    dirty = dict.fromkeys(ab.ENV_KEYS, '1')
    baseline = ab.make_env(dirty, ab.BASELINE)
    assert all(baseline[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert baseline['HIP_VISIBLE_DEVICES'] == '-1'
    full = ab.make_env(dirty, 'super100_all')
    assert all(full[k] == '1' for k in ab.NEW_FLAGS if k not in ab.W40_FLAGS)
    assert all(full[k] == '0' for k in ab.W40_FLAGS)
    assert all(ab.make_env({}, 'super100_all', True)[k] == '1' for k in ab.W40_FLAGS)
    for arm, flags in ab.WAVE.items():
        env = ab.make_env(dirty, arm)
        assert {k for k in set(ab.NEW_FLAGS) | set(ab.W40_FLAGS) if env[k] == '1'} == set(flags)
    with pytest.raises(ValueError):
        ab.make_env({}, 'unknown')


def test_model_applicability():
    assert set(ab.MODELS) == {'ds41f', 'qwen38_27b', 'qwen38_flash_next',
                              'nemotron_bolt', 'inkling_nvfp4'}
    assert ab.applies('opt128_inkling_relbias', 'inkling_nvfp4')
    assert not ab.applies('opt128_inkling_relbias', 'ds41f')
    assert ab.applies('opt129_131_mamba2', 'nemotron_bolt')
    assert not ab.applies('opt129_131_mamba2', 'ds41f')


@pytest.mark.parametrize('draft', [2, 3, 4])
def test_spec_command(draft):
    cmd = ab.spec_cmd(12, 'q8_0', draft)
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', ab.SERVER]
    for flag, value in [('--port', '18484'), ('-t', '48'), ('-td', '12'),
                        ('--spec-draft-n-max', str(draft)), ('-ctk', 'q8_0')]:
        assert cmd[cmd.index(flag) + 1] == value


@pytest.mark.parametrize('argv', [['--arms', 'super100_all'], ['--trials', '0'],
                                  ['--td', '49'], ['--port', '0'], ['--depths', '0', '0']])
def test_invalid_cli(argv):
    with pytest.raises(SystemExit):
        ab.main(argv)


def test_dry_run_schema(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ab, 'check_binary', lambda _: None)
    out = tmp_path / 'out.json'
    assert ab.main(['--dry-run', '--models', 'ds41f', '--kv-types', 'f16',
                    '--spec-check', '--td', '12', '--include-w40', '--out', str(out)]) == 0
    data = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == data
    assert (data['chain'], data['port'], data['threads'], data['cores'], data['nodes']) == (
        26, 18484, 48, '48-95', '2,3')
    assert set(data['cases']) == {'ds41f:f16:0', 'ds41f:f16:8192'}
    arms = data['cases']['ds41f:f16:0']['arms']
    assert set(arms) == set(ab.SPEC_ARMS)
    assert arms['super100_all']['env']['GGML_CPU_SIN_COS_AVX512'] == '1'
    assert arms['baseline_off']['command'][:3] == [
        'numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert set(data['spec_check']['cases']) == {'f16:2', 'f16:3', 'f16:4'}
    for case in data['spec_check']['cases'].values():
        assert set(case['arms']) == set(ab.SPEC_ARMS)
