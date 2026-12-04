import importlib.util
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super50_parity', SCRIPTS / 'cpu_v12_super50_parity.py')
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


def sample(tokens=(1, 2), logprobs=(-0.1, -0.2)):
    return {'tokens': list(tokens), 'top1_logprobs': list(logprobs)}


def test_flags_match_complete_wave_set():
    from cpu_v12_wave22_24_ab import ENV_KEYS, IQ4_NL, WAVE

    assert parity.FLAGS == ENV_KEYS - parity.CONTROLS
    assert set(WAVE.values()) <= parity.FLAGS
    for enabled in (False, True):
        env = parity.make_env({key: 'contaminated' for key in ENV_KEYS}, enabled)
        assert all(env[key] == str(int(enabled)) for key in parity.FLAGS)
        assert env[IQ4_NL] == env['GGML_IQK'] == '1'
        assert env['HIP_VISIBLE_DEVICES'] == '-1'
        assert env['OMP_NUM_THREADS'] == '48'
        assert env['GGML_CPU_PROF'] == '0'


def test_command():
    cmd = parity.command('/model', 18434, 'q8_0')
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert cmd[3] == parity.SERVER and cmd[cmd.index('-t') + 1] == '48'
    assert cmd[cmd.index('-ctk') + 1] == cmd[cmd.index('-ctv') + 1] == 'q8_0'
    assert cmd[cmd.index('--temp') + 1] == '0'


@pytest.mark.parametrize(('left', 'right', 'threshold', 'verdict'), [
    (sample(), sample(), 0.05, 'PASS'),
    (sample(), sample(logprobs=(-0.1, -0.25)), 0.051, 'PASS'),
    (sample(), sample(logprobs=(-0.1, -0.3)), 0.05, 'FAIL'),
    (sample(), sample(tokens=(1, 3)), 0.05, 'FAIL'),
    (sample(), sample(tokens=(1,), logprobs=(-0.1,)), 0.05, 'FAIL'),
])
def test_compare(left, right, threshold, verdict):
    assert parity.compare([left], [right], threshold)['verdict'] == verdict


@pytest.mark.parametrize(('left', 'right'), [
    ([], []),
    ([sample()], []),
    ([sample(tokens=(), logprobs=())], [sample()]),
    ([sample(logprobs=(-0.1,))], [sample()]),
    ([sample(logprobs=(math.nan, -0.2))], [sample()]),
])
def test_compare_rejects_invalid_outputs(left, right):
    with pytest.raises(ValueError):
        parity.compare(left, right, 0.05)


def test_dry_run_receipt(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert parity.main(['--dry-run', '--out', str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == receipt
    assert list(receipt['models']) == ['ds41f', 'qwen38_27b', 'qwen38_flash_next']
    assert len(receipt['prompts']) == 3 and receipt['n_predict'] == 32
    for case in receipt['models'].values():
        assert set(case['arms']) == {'baseline', 'super51_all'}
        assert case['arms']['baseline']['env']['GGML_IQK_IQ4_NL'] == '1'
        assert case['arms']['super51_all']['env']['GGML_CPU_GLU_AVX512'] == '1'


@pytest.mark.parametrize(('right', 'expected'), [(sample(), 0), (sample(tokens=(2, 1)), 3)])
def test_main_verdict(tmp_path, capsys, right, expected):
    with patch.object(parity.Path, 'is_file', return_value=True), patch.object(
        parity, 'run_arm', side_effect=[[sample()], [right]]
    ):
        out = tmp_path / 'result.json'
        assert parity.main(['--models', 'ds41f', '--prompts', 'hello', '--out', str(out)]) == expected
    receipt = json.loads(out.read_text())
    assert receipt['comparison']['verdict'] == ('PASS' if expected == 0 else 'FAIL')
    capsys.readouterr()


@pytest.mark.parametrize('args', [
    ['--max-logprob-diff', 'nan'], ['--max-logprob-diff', '-1'],
    ['--n-predict', '0'], ['--port', '1'], ['--models', 'ds41f', 'ds41f'],
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        parity.main(args)
