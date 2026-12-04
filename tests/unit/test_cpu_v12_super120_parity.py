import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super120_parity', SCRIPTS / 'cpu_v12_super120_parity.py')
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)

import cpu_v12_super100_ab as ab  # noqa: E402

REQUIRED = '''GGML_CPU_SINCOS_AVX512 GGML_CPU_QUANT_REF2_AVX512 GGML_CPU_ROPE_VISION_AVX512
GGML_CPU_FP16_BF16_ROW_AVX512 LLAMA_SAMPLER_FAST_TOPK GGML_CPU_DEQUANT_ZOO4_AVX512
GGML_CPU_DEQUANT_IQ_ZOO_AVX512 GGML_CPU_BINARY_OPS_AVX512 GGML_CPU_ARGSORT_AVX512
GGML_CPU_DIAG_MASK_PAD_AVX512 GGML_CPU_DEQUANT_ZOO6_AVX512 GGML_CPU_UNARY_EXP_AVX512
GGML_CPU_UNARY_ROUND_AVX512 GGML_IQK_FA_SINGLE_PASS_VERIFY GGML_CPU_RMS_ROPE_FUSE
GGML_CPU_MAMBA2_SCAN_SHARD GGML_CPU_MAMBA2_STATE_FWD GGML_CPU_MOE_SIGMOID_ROUTER_FUSE
GGML_CPU_ROPE_SET_ROWS_FUSE GGML_CPU_DS41_MLA_STORE_FUSE GGML_CPU_MOE_WSUM_RESIDUAL_FUSE
GGML_CPU_CLAMP_LRELU_AVX512 GGML_CPU_CONV_DW_AVX512 LLAMA_SAMPLER_FAST_GREEDY
LLAMA_KV_KSHIFT_FAST'''.split()


def sample(tokens, probs):
    return {'tokens': tokens, 'top1_logprobs': probs}


def test_models_and_server():
    assert list(parity.MODELS) == ['ds41f', 'qwen38_27b', 'qwen38_flash_next',
                                   'nemotron_bolt', 'inkling_nvfp4']
    assert parity.SERVER == ('/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/'
                             'build-w13-exp/bin/llama-server')


def test_flag_set_exact():
    assert set(parity.SUPER120_FLAGS) == set(REQUIRED) | {'LLAMA_GRAPH_CACHE_SLOTS'}
    assert parity.SUPER120_FLAGS['LLAMA_GRAPH_CACHE_SLOTS'] == '4'
    assert all(parity.SUPER120_FLAGS[f] == '1' for f in REQUIRED)


def test_env_on_enables_super100_base_and_all_new_flags():
    on = parity.make_env(dict.fromkeys(ab.ENV_KEYS | set(REQUIRED), '0'), True)
    for flag in (*ab.NEW_FLAGS, *ab.EXTRA_FLAGS):
        if flag not in ab.W40_FLAGS:
            assert on[flag] == '1'
    assert all(on[f] == '1' for f in REQUIRED)
    assert on['LLAMA_GRAPH_CACHE_SLOTS'] == '4'


def test_env_off_disables_everything_even_if_inherited():
    noisy = dict.fromkeys(ab.ENV_KEYS | set(parity.SUPER120_FLAGS), '1')
    off = parity.make_env(noisy, False)
    for flag in (*ab.NEW_FLAGS, *ab.EXTRA_FLAGS, *ab.W40_FLAGS, *parity.SUPER120_FLAGS):
        assert off[flag] == '0'


@pytest.mark.parametrize('enabled', [True, False])
def test_controls(enabled):
    env = parity.make_env({'HIP_VISIBLE_DEVICES': '0', 'OMP_NUM_THREADS': '1'}, enabled)
    assert env['HIP_VISIBLE_DEVICES'] == '-1' and env['OMP_NUM_THREADS'] == '48'
    assert env['GGML_CPU_PROF'] == '0'


def test_make_env_does_not_mutate_base():
    base = {'X': '1'}
    parity.make_env(base, True)
    assert base == {'X': '1'}


def test_command_numa_and_port():
    cmd = parity.command(parity.SERVER, '/m.gguf', 18490, 'q8_0')
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', parity.SERVER]
    assert cmd[cmd.index('--port') + 1] == '18490' and cmd[cmd.index('-t') + 1] == '48'
    assert cmd[cmd.index('-ctk') + 1] == cmd[cmd.index('-ctv') + 1] == 'q8_0'
    assert cmd[cmd.index('--temp') + 1] == '0' and cmd[cmd.index('-m') + 1] == '/m.gguf'


def test_arms_same_binary_env_off_baseline():
    assert parity.arms() == (('baseline', parity.SERVER, False),
                             ('super120_all', parity.SERVER, True))


def test_compare_pass_and_fail():
    a = [sample([1, 2], [-0.1, -0.2])]
    assert parity.compare(a, [sample([1, 2], [-0.11, -0.2])], 0.05)['verdict'] == 'PASS'
    bad = parity.compare(a, [sample([1, 3], [-0.1, -0.2])], 0.05)
    assert bad['verdict'] == 'FAIL'
    drift = parity.compare(a, [sample([1, 2], [-0.1, -0.5])], 0.05)
    assert drift['verdict'] == 'FAIL' and drift['max_abs_logprob_diff'] == pytest.approx(0.3)


@pytest.mark.parametrize('argv', [['--port', '18500'], ['--port', '18399'], ['--n-predict', '0'],
                                  ['--max-logprob-diff', '-1'], ['--max-logprob-diff', 'nan'],
                                  ['--models', 'ds41f', 'ds41f'], ['--models', 'nope'],
                                  ['--kv-type', 'q4_0']])
def test_cli_rejects_invalid(argv):
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', *argv])


def test_dry_run_schema(tmp_path, capsys):
    out = tmp_path / 'r.json'
    assert parity.main(['--dry-run', '--out', str(out)]) == 0
    data = json.loads(out.read_text())
    assert data == json.loads(capsys.readouterr().out)
    assert data['chain'] == 29 and data['port'] == 18490 and data['kv_type'] == 'q8_0'
    assert data['n_predict'] == 32 and data['max_logprob_diff'] == 0.05
    assert data['baseline'] == 'env_off'
    assert list(data['models']) == list(parity.MODELS) and 'comparison' not in data
    for case in data['models'].values():
        arms = case['arms']
        assert arms['baseline']['command'][3] == arms['super120_all']['command'][3] == parity.SERVER
        for flag, value in parity.SUPER120_FLAGS.items():
            assert arms['super120_all']['env'][flag] == value
            assert arms['baseline']['env'][flag] == '0'


def _fake_run(left, right):
    calls = iter([left, right] * 10)
    return lambda *a, **k: next(calls)


def _live(monkeypatch, tmp_path, left, right):
    monkeypatch.setattr(parity, 'check_binary', lambda s: None)
    monkeypatch.setattr(parity, 'SERVER', str(tmp_path / 'srv'))
    (tmp_path / 'srv').write_text('')
    model = tmp_path / 'm.gguf'
    model.write_text('')
    monkeypatch.setitem(parity.MODELS, 'ds41f', (str(model), None))
    monkeypatch.setattr(parity, 'run_arm', _fake_run(left, right))
    return parity.main(['--models', 'ds41f'])


def test_live_pass_exit_0(monkeypatch, tmp_path, capsys):
    a = [sample([1, 2], [-0.1, -0.2])]
    assert _live(monkeypatch, tmp_path, a, a) == 0
    assert json.loads(capsys.readouterr().out)['comparison']['verdict'] == 'PASS'


def test_live_token_mismatch_exit_3(monkeypatch, tmp_path):
    assert _live(monkeypatch, tmp_path, [sample([1, 2], [-0.1, -0.2])],
                 [sample([1, 9], [-0.1, -0.2])]) == 3


def test_live_logprob_drift_exit_3(monkeypatch, tmp_path):
    assert _live(monkeypatch, tmp_path, [sample([1, 2], [-0.1, -0.2])],
                 [sample([1, 2], [-0.1, -0.4])]) == 3


def test_missing_model_skipped(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(parity, 'check_binary', lambda s: None)
    monkeypatch.setattr(parity, 'SERVER', str(tmp_path / 'srv'))
    (tmp_path / 'srv').write_text('')
    monkeypatch.setitem(parity.MODELS, 'ds41f', (str(tmp_path / 'absent.gguf'), None))
    assert parity.main(['--models', 'ds41f']) == 0
    assert 'ds41f' in json.loads(capsys.readouterr().out)['skipped_models']


def test_missing_server_exit_1(monkeypatch, tmp_path):
    monkeypatch.setattr(parity, 'check_binary', lambda s: None)
    monkeypatch.setattr(parity, 'SERVER', str(tmp_path / 'nope'))
    assert parity.main(['--models', 'ds41f']) == 1
