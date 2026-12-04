import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super42_parity', SCRIPTS / 'cpu_v12_super42_parity.py')
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


def sample(tokens, probs):
    return {'tokens': tokens, 'top1_logprobs': probs}


def test_flags_are_explicit_and_override_inherited_environment():
    from cpu_v12_wave20_21_ab import ENV_KEYS

    assert parity.FLAGS == ENV_KEYS - parity.CONTROLS
    off = parity.make_env(dict.fromkeys(parity.FLAGS, '1'), False)
    on = parity.make_env(dict.fromkeys(parity.FLAGS, '0'), True)
    assert all(off[k] == ('1' if k == 'GGML_IQK' else '0') for k in parity.FLAGS)
    assert all(on[k] == '1' for k in parity.FLAGS)
    assert off['HIP_VISIBLE_DEVICES'] == on['HIP_VISIBLE_DEVICES'] == '-1'


def test_compare_counts_length_and_logprob_failures():
    left = [sample([1, 2, 3], [-1, -2, -3])]
    right = [sample([1, 4], [-1, -2.2])]
    result = parity.compare(left, right, 0.05)
    assert (result['matched_tokens'], result['total_tokens']) == (1, 3)
    assert result['first_divergence']['token_index'] == 1
    assert result['max_abs_logprob_diff'] == pytest.approx(0.2)
    assert result['verdict'] == 'FAIL'


def test_logprob_threshold_and_invalid_data():
    left = [sample([1], [-1])]
    assert parity.compare(left, [sample([1], [-1.04])], 0.05)['verdict'] == 'PASS'
    assert parity.compare(left, [sample([1], [-1.06])], 0.05)['verdict'] == 'FAIL'
    with pytest.raises(ValueError):
        parity.compare(left, [sample([1], [float('nan')])], 0.05)
    with pytest.raises(ValueError):
        parity.compare(left, [sample([1, 2], [-1])], 0.05)


def test_dry_run_receipt(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert parity.main(['--dry-run', '--out', str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == receipt
    assert list(receipt['models']) == ['ds41f', 'qwen38_27b', 'qwen38_flash_next']
    for case in receipt['models'].values():
        cmd = case['arms']['baseline']['command']
        assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
        assert cmd[3] == parity.SERVER
        assert case['arms']['super_all']['env']['LLAMA_DSPARK_HOST_ARGMAX'] == '1'


def test_main_fails_for_logprob_difference(monkeypatch, capsys):
    monkeypatch.setattr(parity.Path, 'is_file', lambda self: True)
    outputs = iter([[sample([1], [-1])], [sample([1], [-1.1])]])
    monkeypatch.setattr(parity, 'run_arm', lambda *args: next(outputs))
    assert parity.main(['--models', 'ds41f', '--prompts', 'test']) == 3
    assert json.loads(capsys.readouterr().out)['comparison']['verdict'] == 'FAIL'
