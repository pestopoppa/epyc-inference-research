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


ab = _load('super165_ab', 'cpu_v12_super165_ab.py')
parity = _load('super165_parity', 'cpu_v12_super165_parity.py')
import cpu_v12_super155_ab as s155  # noqa: E402

MODELS = {'ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4'}
S165 = '''GGML_IQK_NVFP4_PREFILL_TILE GGML_IQK_FA_SHARED_Q_QUANT GGML_CPU_REPACK_Q8_ZMM_4ROW
GGML_CPU_Q8H_BATCH_SCALE GGML_CPU_CONT_TRANSPOSE4D_AVX512 GGML_CPU_GLU_AVX512 GGML_CPU_GRAPH_SETUP_FUSE
GGML_CPU_NUMA_PIN_ONCE LLAMA_SERVER_FAST_STREAM_SCAN LLAMA_BPE_WORD_CACHE LLAMA_GRAMMAR_FAST_APPLY
LLAMA_GRAMMAR_CACHE_UTF8 LLAMA_VERIFY_BORROW_HOST_LOGITS GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS
GGML_CPU_MMID_DOWN_WSUM_FUSE GGML_CPU_MOE_SOFTMAX_TOPK_FUSE GGML_IQK_R4_VERIFY_ZMM GGML_IQK_IQ4XS_R8_ZMM
LLAMA_SAMPLER_FAST_FILTER'''.split()


def on(env):
    return {k for k in ab.NEW_FLAGS if env[k] != '0'}


def test_constants():
    assert ab.DEFAULT_PORT == 18483 and parity.DEFAULT_PORT == 18485
    assert set(ab.MODELS) == MODELS
    assert set(ab.S165_FLAGS) == set(S165) and len(ab.S165_FLAGS) == 19
    assert set(ab.DELTA_FLAGS) == set(S165) - {'LLAMA_BPE_WORD_CACHE'}  # already in Super-155 stack
    assert ab.ARMS == ('baseline_off', 'super165_all', 'super155_core', *ab.GROUPS)
    assert set(s155.NEW_FLAGS) == set(ab.S155_STACK)


def test_baseline_clears_dirty_env():
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'


def test_arms_compose():
    core = on(ab.make_env({}, 'super155_core'))
    assert core == set(ab.S155_STACK)
    assert on(ab.make_env({}, 'super165_all')) == set(ab.NEW_FLAGS)
    for group, flags in ab.GROUPS.items():
        assert on(ab.make_env({}, group)) == core | set(flags)
    assert ab.make_env({}, 'super165_all')[ab.GRAPH_CACHE] == '4'
    with pytest.raises(ValueError):
        ab.make_env({}, 'nope')


def test_ab_dry_run_with_spec(capsys, tmp_path):
    out = tmp_path / 'r.json'
    assert ab.main(['--dry-run', '--spec-check', '--trials', '1', '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['chain'] == 36 and r['port'] == 18483 and r['harness'] == 'super165_ab'
    assert len(r['cases']) == 5 * 2 * 2
    case = r['spec_check']['cases']['q8_0:3']
    assert set(case['arms']) == set(ab.ARMS)
    assert '18483' in case['arms']['super165_all']['command']


@pytest.mark.parametrize('argv', [['--port', '19000'], ['--arms', 'super165_all'], ['--trials', '0']])
def test_ab_rejects(argv):
    with pytest.raises(SystemExit):
        ab.parse_args(argv)


def test_parity_env():
    base = parity.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), False)
    assert not on(base) and base['OMP_NUM_THREADS'] == '48'
    assert on(parity.make_env({}, True)) == set(ab.NEW_FLAGS)
    one = parity.make_env({}, True, ['runtime_server'])
    assert on(one) == set(ab.S155_STACK) | set(ab.GROUPS['runtime_server'])
    with pytest.raises(ValueError):
        parity.make_env({}, True, ['bad'])


def test_parity_dry_run(capsys):
    assert parity.main(['--dry-run', '--groups', 'nvfp4_prefill']) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['chain'] == 37 and r['port'] == 18485 and set(r['models']) == MODELS
    arms = r['models']['ds41f']['arms']
    assert arms['super165_all']['env']['GGML_IQK_NVFP4_PREFILL_TILE'] == '1'
    assert arms['super165_all']['env']['GGML_CPU_GRAPH_SETUP_FUSE'] == '0'
    assert arms['super165_all']['env']['LLAMA_KV_FAST_MASK_BUILD'] == '1'
    assert arms['baseline']['env']['GGML_IQK_NVFP4_PREFILL_TILE'] == '0'


def test_parity_rejects_bad_port():
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--port', '18500'])
