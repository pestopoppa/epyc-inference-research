import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super113', SCRIPTS / 'cpu_v12_super113_ab.py')
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

EXPECTED_ARMS = {
    'opt149_170_fast_sampler': {'LLAMA_SAMPLER_FAST_TOPK', 'LLAMA_SAMPLER_FAST_GREEDY'},
    'opt155_162_moe_router': {'GGML_CPU_ARGSORT_AVX512', 'GGML_CPU_MOE_SIGMOID_ROUTER_FUSE'},
    'opt163_164_kv_store_fuse': {'GGML_CPU_ROPE_SET_ROWS_FUSE', 'GGML_CPU_DS41_MLA_STORE_FUSE'},
    'opt145_151_160_ggml_base_all': {'GGML_CPU_FP16_BF16_ROW_AVX512', *ab.ZOO_FLAGS},
    'opt146_graph_cache': {'LLAMA_GRAPH_CACHE_SLOTS'},
}


def active(env):
    return {k for k in ab.NEW_FLAGS if env[k] != '0'}


def test_constants():
    assert ab.DEFAULT_PORT == 18488
    assert ab.SERVER.endswith('cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server')
    assert set(ab.MODELS) == {'ds41f', 'qwen38_27b', 'qwen38_flash_next',
                              'nemotron_bolt', 'inkling_nvfp4'}
    assert ab.ARMS == ('baseline_off', 'super113_all', *EXPECTED_ARMS)


def test_baseline_clears_dirty_env():
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'


CORE_NEW = {'GGML_CPU_SINCOS_AVX512', 'GGML_CPU_QUANT_REF2_AVX512',
            'GGML_CPU_ROPE_VISION_AVX512', 'GGML_CPU_DEQUANT_IQ_ZOO_AVX512',
            'GGML_CPU_BINARY_OPS_AVX512', 'GGML_CPU_DIAG_MASK_PAD_AVX512',
            'GGML_CPU_UNARY_EXP_AVX512', 'GGML_CPU_UNARY_ROUND_AVX512'}
W4243_NEW = {'GGML_IQK_FA_SINGLE_PASS_VERIFY', 'GGML_CPU_RMS_ROPE_FUSE',
             'GGML_CPU_MOE_WSUM_RESIDUAL_FUSE', 'GGML_CPU_CLAMP_LRELU_AVX512',
             'GGML_CPU_CONV_DW_AVX512', 'LLAMA_KV_KSHIFT_FAST'}


def test_exact_new_flag_names():
    env = ab.make_env({}, 'super113_all')
    assert all(env[k] == '1' for k in CORE_NEW)
    assert all(env[k] == '0' for k in W4243_NEW)
    full = ab.make_env({}, 'super113_all', include_w4243=True)
    assert all(full[k] == '1' for k in CORE_NEW | W4243_NEW)
    base = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(base[k] == '0' for k in CORE_NEW | W4243_NEW)


def test_super113_all_core_and_optional():
    env = ab.make_env({}, 'super113_all')
    assert active(env) == set(ab.CORE_FLAGS)
    assert all(env[k] == '1' for k in ab.s100.NEW_FLAGS if k not in ab.s100.W40_FLAGS)
    full = ab.make_env({}, 'super113_all', include_w4243=True)
    assert active(full) == set(ab.CORE_FLAGS) | set(ab.W4243_FLAGS) | {ab.GRAPH_CACHE}
    assert full['LLAMA_GRAPH_CACHE_SLOTS'] == '4'


@pytest.mark.parametrize('arm', list(EXPECTED_ARMS))
def test_isolation_arms(arm):
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), arm)
    assert active(env) == EXPECTED_ARMS[arm]
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    if arm == 'opt146_graph_cache':
        assert env['LLAMA_GRAPH_CACHE_SLOTS'] == '4'


def test_unknown_arm():
    with pytest.raises(ValueError):
        ab.make_env({}, 'unknown')


@pytest.mark.parametrize('draft', [2, 3, 4])
def test_spec_command_numa_and_port(draft):
    cmd = ab.spec_cmd(12, 'q8_0', draft)
    assert cmd[:4] == ['numactl', '--physcpubind=48-95', '--interleave=2,3', ab.SERVER]
    for flag, value in [('--port', '18488'), ('-t', '48'), ('-td', '12'),
                        ('--spec-draft-n-max', str(draft)), ('-ctk', 'q8_0')]:
        assert cmd[cmd.index(flag) + 1] == value


def test_cli_defaults():
    args = ab.parse_args([])
    assert (args.port, args.threads_draft, args.depths, args.spec_check) == (18488, 12, [0, 8192], False)
    assert args.models == list(ab.MODELS) and args.arms == list(ab.ARMS)
    args = ab.parse_args(['--spec-check', '--td', '12', '--include-w4243', '--port', '19000'])
    assert args.spec_check and args.include_w4243 and args.port == 19000


@pytest.mark.parametrize('argv', [['--arms', 'super113_all'], ['--trials', '0'], ['--td', '49'],
                                  ['--port', '0'], ['--port', '70000'], ['--depths', '0', '0'],
                                  ['--depths', '-1'], ['--models', 'bogus']])
def test_invalid_cli(argv):
    with pytest.raises(SystemExit):
        ab.main(argv)


def test_live_runs_not_blocked(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ab, 'check_binary', lambda _: None)
    monkeypatch.setattr(ab, 'BINARY', str(tmp_path / 'missing-bench'))
    assert ab.main(['--models', 'ds41f']) == 1
    assert 'missing file' in capsys.readouterr().err
    assert not hasattr(ab, 'LIVE_BLOCKED')


def test_dry_run_schema(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ab, 'check_binary', lambda _: None)
    out = tmp_path / 'out.json'
    assert ab.main(['--dry-run', '--models', 'ds41f', '--kv-types', 'f16',
                    '--spec-check', '--td', '12', '--include-w4243', '--out', str(out)]) == 0
    data = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == data
    assert (data['chain'], data['port'], data['threads'], data['cores'], data['nodes'],
            data['hip_visible_devices'], data['live_runs_allowed'], data['harness']) == (
        28, 18488, 48, '48-95', '2,3', '-1', True, 'super113_ab')
    assert data['server'] == ab.SERVER and data['include_w4243'] is True
    assert set(data['cases']) == {'ds41f:f16:0', 'ds41f:f16:8192'}
    arms = data['cases']['ds41f:f16:0']['arms']
    assert set(arms) == set(ab.ARMS)
    assert arms['super113_all']['env']['GGML_CPU_DS41_MLA_STORE_FUSE'] == '1'
    assert arms['baseline_off']['env']['HIP_VISIBLE_DEVICES'] == '-1'
    assert set(data['spec_check']['cases']) == {'f16:2', 'f16:3', 'f16:4'}
    for case in data['spec_check']['cases'].values():
        assert set(case['arms']) == set(ab.SPEC_ARMS)
        cmd = case['arms']['baseline_off']['command']
        assert cmd[cmd.index('--port') + 1] == '18488'
