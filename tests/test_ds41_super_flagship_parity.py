import io
import json
from types import SimpleNamespace

import pytest

from scripts import ds41_super_flagship_parity as parity


def output(tokens, probs=None, text='answer'):
    return {'tokens': tokens, 'text': text, 'top1_ids': tokens,
            'top1_logprobs': probs if probs is not None else [-0.1] * len(tokens)}


def test_defaults():
    assert parity.main(['--dry-run']) == 0


@pytest.mark.parametrize('port', [18399, 18500])
def test_port_guard(port):
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--port', str(port)])


def test_port_boundary():
    assert parity.check_port(18400) == 18400
    assert parity.check_port(18499) == 18499


def test_frozen_guard(tmp_path):
    target = tmp_path / 'production-consolidated-server'
    target.touch()
    link = tmp_path / 'server'
    link.symlink_to(target)
    with pytest.raises(ValueError, match='frozen'):
        parity.check_binary(link)


def test_dry_run_receipt(tmp_path):
    path = tmp_path / 'receipt.json'
    assert parity.main(['--dry-run', '--out', str(path)]) == 0
    receipt = json.loads(path.read_text())
    assert receipt['dry_run'] and receipt['threads'] == 48
    assert set(receipt['arms']) == {'arm_off', 'arm_on'}
    assert 'comparison' not in receipt
    assert '--physcpubind=48-95' in receipt['arms']['arm_on']['command']


def test_env_clears_inherited_flags():
    env = parity.make_env({parity.FLAGS[0]: '1', 'OTHER': 'x'}, 'ds41f_w12', False)
    assert all(env[k] == '0' for k in parity.FLAGS)
    assert env['OTHER'] == 'x' and env['HIP_VISIBLE_DEVICES'] == '-1'
    assert env['OMP_NUM_THREADS'] == '48'


def test_env_all_on_and_override():
    env = parity.make_env({}, 'qwen38_w12', True, {parity.FLAGS[0]: '0'})
    assert env[parity.FLAGS[0]] == '0'
    assert all(env[k] == '1' for k in parity.FLAGS[1:])


def test_invalid_override():
    with pytest.raises(ValueError):
        parity.parse_overrides(['OTHER=1'])


def test_health_fail_fast_with_tail():
    proc = SimpleNamespace(poll=lambda: 7, returncode=7)
    log = io.StringIO(''.join(f'line {i}\n' for i in range(50)))
    with pytest.raises(RuntimeError) as error:
        parity.wait_health(18424, proc, log)
    assert 'line 49' in str(error.value) and 'line 9\n' not in str(error.value)


def test_compare_exact():
    result = parity.compare([output([1, 2])], [output([1, 2])])
    assert result['verdict'] == 'PASS' and result['exact_token_match_rate'] == 1
    assert result['first_divergence_idx'] is None


def test_compare_divergence_and_length():
    result = parity.compare([output([1, 2, 3])], [output([1, 4])])
    assert result['verdict'] == 'FAIL'
    assert result['first_divergence_idx'] == 1
    assert result['exact_token_match_rate'] == pytest.approx(1 / 3)


def test_compare_logprobs_and_text():
    result = parity.compare([output([1], [-0.1])], [output([1], [-0.3], 'other')])
    assert result['max_top1_logprob_abs_diff'] == pytest.approx(0.2)
    assert not result['prompts'][0]['text_match']


def test_extract_probabilities():
    result = parity.extract({'tokens': [4], 'content': 'a', 'completion_probabilities': [
        {'top_probs': [{'id': 4, 'prob': 0.5}]}]})
    assert result['top1_ids'] == [4]
    assert result['top1_logprobs'][0] == pytest.approx(-0.69314718056)


def test_extract_rejects_missing_ids():
    with pytest.raises(ValueError, match='token ID'):
        parity.extract({'tokens': [1], 'content': 'a', 'completion_probabilities': [
            {'top_probs': [{'prob': 0.5}]}]})


def test_cli_rejects_invalid_size():
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--n-ctx', str(10**11)])
