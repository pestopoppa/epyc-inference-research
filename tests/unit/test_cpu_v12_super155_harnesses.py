import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ab = _load('super155_ab', 'cpu_v12_super155_ab.py')
parity = _load('super155_parity', 'cpu_v12_super155_parity.py')
import cpu_v12_super145_parity as s145  # noqa: E402

MODELS = {'ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4'}
S155 = '''GGML_CPU_GDN_CHUNK_OPT GGML_CPU_MAMBA2_CHUNK64_PREFILL GGML_IQK_IQ4NL_ZMM
GGML_IQK_IQ4NL_FUSED_UPGATE_NY1 GGML_IQK_IQ4NL_FUSED_UPGATE_VERIFY GGML_IQK_DENSE_Q6K_IQ4NL_UPGATE_FUSE
GGML_IQK_Q5K_Q6K_MOE_UPGATE_FUSE GGML_CPU_GDN_DT_SIGMOID_FUSE GGML_CPU_ADD3_RESIDUAL_FUSE
GGML_CPU_GEMMA4_POST_FUSE GGML_CPU_QKV_SHARED_QUANT_FUSE GGML_CPU_TINY_SOLO_VERIFY
GGML_CPU_GET_ROWS_QUANT_PREFETCH GGML_CPU_ROPE_SINCOS_AVX512 GGML_CPU_CPY_QUANT_SHARD
LLAMA_SERVER_LCP_FAST LLAMA_SPEC_REUSE_CHECKPOINT_BUF GGML_IQK_FA_MLA_MERGE_AVX512
GGML_IQK_FA_CAUSAL_PAIR_BALANCE GGML_IQK_PREFILL_Y_BLOCK GGML_IQK_ZMM_NY78
GGML_IQK_FA_MASK_SKIP_FAST LLAMA_KV_FAST_MASK_BUILD'''.split()


def on(env):
    return {k for k in ab.NEW_FLAGS if env[k] != '0'}


def test_constants():
    assert ab.DEFAULT_PORT == 18480 and parity.DEFAULT_PORT == 18481
    assert set(ab.MODELS) == MODELS
    assert set(ab.S155_FLAGS) == set(S155) and len(ab.S155_FLAGS) == 23
    assert ab.ARMS == ('baseline_off', 'super155_all', 'super145_core', *ab.GROUPS)
    assert set(s145.W51_FLAGS) <= set(ab.S145_STACK)


def test_baseline_clears_dirty_env():
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'


def test_arms_compose():
    core = on(ab.make_env({}, 'super145_core'))
    assert core == set(ab.S145_STACK)
    assert on(ab.make_env({}, 'super155_all')) == set(ab.NEW_FLAGS)
    for group, flags in ab.GROUPS.items():
        assert on(ab.make_env({}, group)) == core | set(flags)
    assert ab.make_env({}, 'super155_all')[ab.GRAPH_CACHE] == '4'
    with pytest.raises(ValueError):
        ab.make_env({}, 'nope')


def test_ab_dry_run_with_spec(capsys, tmp_path):
    out = tmp_path / 'r.json'
    assert ab.main(['--dry-run', '--spec-check', '--trials', '1', '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['chain'] == 34 and r['port'] == 18480 and r['harness'] == 'super155_ab'
    assert len(r['cases']) == 5 * 2 * 2
    case = r['spec_check']['cases']['q8_0:3']
    assert set(case['arms']) == set(ab.ARMS)
    assert '18480' in case['arms']['super155_all']['command']


@pytest.mark.parametrize('argv', [['--port', '19000'], ['--arms', 'super155_all'], ['--trials', '0']])
def test_ab_rejects(argv):
    with pytest.raises(SystemExit):
        ab.parse_args(argv)


def test_parity_env():
    base = parity.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), False)
    assert not on(base) and base['OMP_NUM_THREADS'] == '48'
    assert on(parity.make_env({}, True)) == set(ab.NEW_FLAGS)
    one = parity.make_env({}, True, ['prefill_fa_gemm'])
    assert on(one) == set(ab.S145_STACK) | set(ab.GROUPS['prefill_fa_gemm'])
    with pytest.raises(ValueError):
        parity.make_env({}, True, ['bad'])


def test_parity_dry_run(capsys):
    assert parity.main(['--dry-run', '--groups', 'gdn_mamba2_chunk']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['chain'] == 35 and r['port'] == 18481 and set(r['models']) == MODELS
    arms = r['models']['ds41f']['arms']
    assert arms['super155_all']['env']['GGML_CPU_GDN_CHUNK_OPT'] == '1'
    assert arms['super155_all']['env']['LLAMA_KV_FAST_MASK_BUILD'] == '0'
    assert arms['baseline']['env']['GGML_CPU_GDN_CHUNK_OPT'] == '0'


def test_parity_rejects_bad_port():
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--port', '18500'])
