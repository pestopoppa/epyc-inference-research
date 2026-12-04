import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super100_parity', SCRIPTS / 'cpu_v12_super100_parity.py')
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)

import cpu_v12_super100_ab as ab  # noqa: E402


def sample(tokens, probs):
    return {'tokens': tokens, 'top1_logprobs': probs}


def test_models_and_defaults():
    assert list(parity.MODELS) == ['ds41f', 'qwen38_27b', 'qwen38_flash_next',
                                   'nemotron_bolt', 'inkling_nvfp4']
    assert parity.SERVER.endswith('cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server')


def test_env_on_matches_super100_flags_and_off_disables_them():
    noisy = dict.fromkeys(ab.ENV_KEYS, '1')
    off = parity.make_env(noisy, False)
    on = parity.make_env(dict.fromkeys(ab.ENV_KEYS, '0'), True)
    for flag in (*ab.NEW_FLAGS, *ab.EXTRA_FLAGS):
        assert off[flag] == '0'
        if flag not in ab.W40_FLAGS:
            assert on[flag] == '1'
    assert all(on[f] == '0' for f in ab.W40_FLAGS)
    for env in (on, off):
        assert env['HIP_VISIBLE_DEVICES'] == '-1' and env['OMP_NUM_THREADS'] == '48'


def test_include_w40_enables_wave40_flags():
    on = parity.make_env({}, True, include_w40=True)
    assert all(on[f] == '1' for f in ab.W40_FLAGS)
    assert all(parity.make_env({}, False, True)[f] == '0' for f in ab.W40_FLAGS)


def test_command_numa_and_port():
    cmd = parity.command(parity.SERVER, '/m.gguf', 18486, 'q8_0')
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', parity.SERVER]
    assert cmd[cmd.index('--port') + 1] == '18486' and cmd[cmd.index('-t') + 1] == '48'
    assert cmd[cmd.index('-ctk') + 1] == cmd[cmd.index('-ctv') + 1] == 'q8_0'


def test_arms_baseline_choice():
    assert parity.arms('env_off')[0][1] == parity.SERVER
    assert parity.arms('production')[0][1] == parity.PRODUCTION
    assert parity.arms('production')[1] == ('super100_all', parity.SERVER, True)


def test_compare_pass_and_fail():
    a = [sample([1, 2], [-0.1, -0.2])]
    assert parity.compare(a, [sample([1, 2], [-0.11, -0.2])], 0.05)['verdict'] == 'PASS'
    bad = parity.compare(a, [sample([1, 3], [-0.1, -0.2])], 0.05)
    assert bad['verdict'] == 'FAIL' and bad['first_divergence'] == {'output_index': 0, 'token_index': 1}
    drift = parity.compare(a, [sample([1, 2], [-0.1, -0.5])], 0.05)
    assert drift['verdict'] == 'FAIL' and drift['max_abs_logprob_diff'] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        parity.compare([], [], 0.05)
    with pytest.raises(ValueError):
        parity.compare(a, [sample([1, 2], [-0.1, float('nan')])], 0.05)


@pytest.mark.parametrize('argv', [['--port', '18500'], ['--n-predict', '0'],
                                  ['--max-logprob-diff', '-1'], ['--models', 'ds41f', 'ds41f'],
                                  ['--kv-type', 'q4_0'], ['--baseline', 'nope']])
def test_cli_rejects_invalid(argv):
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', *argv])


def test_dry_run_schema(tmp_path, capsys):
    out = tmp_path / 'r.json'
    assert parity.main(['--dry-run', '--include-w40', '--baseline', 'production',
                        '--out', str(out)]) == 0
    data = json.loads(out.read_text())
    assert data == json.loads(capsys.readouterr().out)
    assert data['port'] == 18486 and data['kv_type'] == 'q8_0' and data['n_predict'] == 32
    assert data['include_w40'] is True and data['baseline'] == 'production'
    assert list(data['models']) == list(parity.MODELS) and 'comparison' not in data
    arms = data['models']['ds41f']['arms']
    assert arms['baseline']['command'][3] == parity.PRODUCTION
    assert arms['super100_all']['env']['GGML_CPU_RMS_ROPE_FUSE'] == '1'
    assert arms['baseline']['env']['GGML_CPU_RMS_ROPE_FUSE'] == '0'
