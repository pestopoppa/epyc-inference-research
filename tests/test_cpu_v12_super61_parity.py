import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cpu_v12_super61_parity as parity  # noqa: E402


def test_env_deltas():
    baseline = parity.make_env({'GGML_CPU_RMS_NORM_ZMM': '1'}, False)
    enabled = parity.make_env({}, True)
    assert all(baseline[k] == '0' and enabled[k] == '1' for k in parity.FLAGS)
    assert all(baseline[k] == enabled[k] for k in parity.CONTROLS)
    assert enabled['GGML_IQK'] == enabled['GGML_IQK_IQ4_NL'] == '1'
    assert parity.EXTRA_FLAGS <= parity.FLAGS


def test_dry_run_receipt(tmp_path, capsys):
    out = tmp_path / 'receipt.json'
    assert parity.main(['--dry-run', '--out', str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text()) == receipt
    assert set(receipt['models']) == {'ds41f', 'qwen38_27b', 'qwen38_flash_next',
                                      'nemotron_bolt', 'inkling_nvfp4'}
    assert receipt['kv_type'] == 'q8_0' and receipt['n_predict'] == 32
    for case in receipt['models'].values():
        assert set(case['arms']) == {'baseline', 'super64_all'}
        cmd = case['arms']['baseline']['command']
        assert cmd[1:3] == ['--physcpubind=48-95', '--interleave=2,3']
        assert cmd[cmd.index('--port') + 1] == '18440'


@pytest.mark.parametrize('args', [ ['--port', '18399'], ['--n-predict', '0'],
                                  ['--models', 'ds41f', 'ds41f'],
                                  ['--max-logprob-diff', 'nan'] ])
def test_cli_rejects_invalid(args):
    with pytest.raises(SystemExit) as exc:
        parity.main(args)
    assert exc.value.code == 2


def test_frozen_binary_refused(monkeypatch, capsys):
    monkeypatch.setattr(parity, 'SERVER', '/mnt/raid0/llm/llama.cpp/build/bin/llama-server')
    assert parity.main(['--dry-run']) == 1
    assert 'refusing frozen binary' in capsys.readouterr().err


def test_missing_model_skipped(monkeypatch, tmp_path, capsys):
    server = tmp_path / 'llama-server'
    server.touch()
    monkeypatch.setattr(parity, 'SERVER', str(server))
    monkeypatch.setattr(parity, 'MODELS', {'missing': (str(tmp_path / 'missing.gguf'), None)})
    assert parity.main([]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['models'] == {}
    assert receipt['skipped_models']['missing']['reason'] == 'model file missing'


def test_compare_tokens_and_logprobs():
    left = [{'tokens': [1, 2], 'top1_logprobs': [-0.1, -0.2]}]
    right = [{'tokens': [1, 3], 'top1_logprobs': [-0.1, -0.3]}]
    result = parity.compare(left, right, 0.05)
    assert result['verdict'] == 'FAIL'
    assert result['first_divergence']['token_index'] == 1
    assert result['max_abs_logprob_diff'] == pytest.approx(0.1)
