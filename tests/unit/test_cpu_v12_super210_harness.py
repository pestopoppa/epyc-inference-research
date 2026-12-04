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


ab = _load('super210_ab', 'cpu_v12_super210_ab.py')
parity = _load('super210_parity', 'cpu_v12_super210_parity.py')
import cpu_v12_super165_ab as s165  # noqa: E402

MODELS = {'ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4'}
S210 = '''GGML_CPU_GRAPH_DISPATCH_PLAN GGML_CPU_GRAPH_SETUP_FUSE LLAMA_KV_FAST_MASK_BUILD LLAMA_SERVER_FAST_STREAM_SCAN
GGML_CPU_NUMA_PIN_ONCE LLAMA_SAMPLER_FAST_FILTER GGML_CPU_MOE_SOFTMAX_TOPK_FUSE GGML_CPU_REPACK_Q8_ZMM_4ROW
GGML_CPU_Q8H_BATCH_SCALE GGML_CPU_MMID_DOWN_WSUM_FUSE GGML_CPU_GLU_AVX512 LLAMA_GRAMMAR_FAST_APPLY
LLAMA_GRAMMAR_CACHE_UTF8 GGML_IQK_R4_VERIFY_ZMM LLAMA_VERIFY_BORROW_HOST_LOGITS GGML_IQK_IQ4XS_R8_ZMM
GGML_CPU_F16_ACTIVATION_ZMM GGML_CPU_SUM_ROWS_MEAN_AVX512 GGML_CPU_ROUTER_SMALLN_AVX512 GGML_CPU_NORM_SOFTMAX_BACK_AVX512
LLAMA_GRAMMAR_PREFIX_TRIE GGML_CPU_CONV2D_DW_POOL2D_AVX512 GGML_CPU_BINARY_BCAST_AVX512 LLAMA_RS_STABLE_HEAD
LLAMA_RECURRENT_CKPT_MT LLAMA_BATCH_LAZY_CLEAR GGML_GALLOC_SPARSE_RESET GGML_CPU_SOFTMAX_SHARD_3D
GGML_CPU_SGEMM_STATIC_JOBS GGML_CPU_RMS_PAD_PARTIALS GGML_CPU_ROUTER_CACHELINE_OWN LLAMA_SPEC_CLAMP_DRAFT_RS
GGML_CPU_PAD_DIAGMASK_AVX512 LLAMA_KV_SINGLE_UBATCH_PLAN GGML_IQK_Q41_Q51_ZMM_ROWS LLAMA_KV_FIND_SLOT_BITMAP
LLAMA_GEMMA4_SHARED_NORM GGML_CPU_LOGIT_SOFTCAP_FUSE GGML_IQK_IQ3XXS_VBMI_NY8 GGML_CPU_W63_Q40_IQ4NL_GEMM_ZMM
GGML_CPU_W63_Q40_Q80_Q81_ZMM GGML_CPU_W63_TQ_VNNI GGML_CPU_POST_SILU_CLAMP_GLU_FUSE GGML_CPU_W63_Q80_NRC2_ZMM
LLAMA_W64_DENSE_PENALTY_COUNTS GGML_CPU_SIGMOID_MUL_STRIDED_AVX512 GGML_CPU_W66_VEC_FA_PACK'''.split()
SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server'


def on(env):
    return {k for k in ab.NEW_FLAGS if env[k] != '0'}


def test_constants():
    assert ab.DEFAULT_PORT == 18487 and parity.DEFAULT_PORT == 18489
    assert ab.SERVER == SERVER and ab.BINARY == str(Path(SERVER).with_name('llama-bench'))
    assert set(ab.MODELS) == MODELS
    assert ab.S210_FLAGS == tuple(S210) and len(set(S210)) == len(S210)
    assert set(s165.NEW_FLAGS) <= set(ab.NEW_FLAGS)
    assert ab.ARMS == ('baseline_off', 'super210_all', 'super165_core')


def test_baseline_clears_dirty_env():
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert not any(env[k] == '1' for k in S210)


def test_arms_compose():
    assert on(ab.make_env({}, 'super165_core')) == set(s165.NEW_FLAGS)
    full = ab.make_env({}, 'super210_all')
    assert on(full) == set(ab.NEW_FLAGS)
    assert all(full[k] == '1' for k in S210)
    assert full[ab.GRAPH_CACHE] == '4'
    with pytest.raises(ValueError):
        ab.make_env({}, 'nope')


def test_ab_dry_run_with_spec(tmp_path):
    out = tmp_path / 'r.json'
    assert ab.main(['--dry-run', '--spec-check', '--trials', '1', '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['chain'] == 38 and r['port'] == 18487 and r['harness'] == 'super210_ab'
    assert len(r['cases']) == 5 * 2 * 2
    case = r['spec_check']['cases']['q8_0:3']
    assert set(case['arms']) == set(ab.ARMS)
    assert '18487' in case['arms']['super210_all']['command']
    assert case['arms']['super210_all']['env']['GGML_CPU_W66_VEC_FA_PACK'] == '1'
    assert case['arms']['baseline_off']['env']['GGML_CPU_W66_VEC_FA_PACK'] == '0'


@pytest.mark.parametrize('argv', [['--port', '19000'], ['--arms', 'super210_all'], ['--trials', '0']])
def test_ab_rejects(argv):
    with pytest.raises(SystemExit):
        ab.parse_args(argv)


def test_parity_env():
    base = parity.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), False)
    assert not on(base) and base['OMP_NUM_THREADS'] == '48'
    assert on(parity.make_env({}, True)) == set(ab.NEW_FLAGS)
    with pytest.raises(ValueError):
        parity.make_env({}, True, ['bad'])


def test_parity_dry_run(capsys):
    assert parity.main(['--dry-run']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['chain'] == 39 and r['port'] == 18489 and set(r['models']) == MODELS
    arms = r['models']['ds41f']['arms']
    assert all(arms['super210_all']['env'][k] == '1' for k in S210)
    assert all(arms['baseline']['env'][k] == '0' for k in S210)
    assert arms['super210_all']['command'][3] == SERVER


def test_parity_rejects_bad_port():
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--port', '18500'])
