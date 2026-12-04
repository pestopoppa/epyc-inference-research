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


ab = _load('super225_ab', 'cpu_v12_super225_ab.py')
parity = _load('super225_parity', 'cpu_v12_super225_parity.py')
import cpu_v12_super210_ab as s210  # noqa: E402

MODELS = {'ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt', 'inkling_nvfp4'}
S225 = '''GGML_IQK_MOE_COMPACT_ACTIVE_EXPERTS GGML_CPU_W66_FA_OPT LLAMA_SERVER_FAST_SSE_DELTA LLAMA_SERVER_W65_CONTROL_SCAN_SIMD
LLAMA_W65_SCHEMA_ASCII_SCAN GGML_CPU_W65_SET_ROWS_F16_DIRECT MTMD_CPU_AUDIO_FFT_MEL_FAST MTMD_CPU_IMAGE_RESIZE_NORM_FAST
LLAMA_W69_JINJA_FAST GGML_CPU_W69_TRI_RUNS GGML_CPU_W69_NVFP4_QUANT_SIMD GGML_IQK_Q23K_R4_ZMM
GGML_IQK_IQ45K_R4_ZMM GGML_BACKEND_SCHED_CPU_FAST LLAMA_CPU_SCHED_OUTPUT_FAST GGML_IQK_IQ4KSR4_ZMM
GGML_CPU_W69_IQ4_INDEX_SIMD'''.split()
SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server'


def on(env):
    return {k for k in ab.NEW_FLAGS if env[k] != '0'}


def test_constants():
    assert ab.DEFAULT_PORT == 18491 and parity.DEFAULT_PORT == 18493
    assert ab.SERVER == SERVER and ab.BINARY == str(Path(SERVER).with_name('llama-bench'))
    assert set(ab.MODELS) == MODELS
    assert ab.S225_FLAGS == tuple(S225) and len(S225) == 17 and len(set(S225)) == len(S225)
    assert set(s210.NEW_FLAGS) <= set(ab.NEW_FLAGS)
    assert set(s210.S210_FLAGS) <= set(ab.NEW_FLAGS) and set(s210.NEW_FLAGS) <= set(ab.NEW_FLAGS)
    assert ab.ARMS == ('baseline_off', 'super225_all', 'super210_core')


def test_baseline_clears_dirty_env():
    env = ab.make_env(dict.fromkeys(ab.ENV_KEYS, '1'), ab.BASELINE)
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'
    assert not any(env[k] == '1' for k in S225)


def test_arms_compose():
    assert on(ab.make_env({}, 'super210_core')) == set(s210.NEW_FLAGS)
    full = ab.make_env({}, 'super225_all')
    assert on(full) == set(ab.NEW_FLAGS)
    assert all(full[k] == '1' for k in S225)
    assert full[ab.GRAPH_CACHE] == '4'
    with pytest.raises(ValueError):
        ab.make_env({}, 'nope')


def test_ab_dry_run_with_spec(tmp_path):
    out = tmp_path / 'r.json'
    assert ab.main(['--dry-run', '--spec-check', '--trials', '1', '--out', str(out)]) == 0
    r = json.loads(out.read_text())
    assert r['chain'] == 41 and r['port'] == 18491 and r['harness'] == 'super225_ab'
    assert len(r['cases']) == 5 * 2 * 2
    case = r['spec_check']['cases']['q8_0:3']
    assert set(case['arms']) == set(ab.ARMS)
    assert '18491' in case['arms']['super225_all']['command']
    assert case['arms']['super225_all']['env']['GGML_CPU_W66_VEC_FA_PACK'] == '1'
    assert case['arms']['super225_all']['env']['GGML_CPU_W69_IQ4_INDEX_SIMD'] == '1'
    assert case['arms']['baseline_off']['env']['GGML_CPU_W66_VEC_FA_PACK'] == '0'
    assert case['arms']['baseline_off']['env']['GGML_CPU_W69_IQ4_INDEX_SIMD'] == '0'


@pytest.mark.parametrize('argv', [['--port', '19000'], ['--arms', 'super225_all'], ['--trials', '0']])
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
    assert r['chain'] == 42 and r['port'] == 18493 and set(r['models']) == MODELS
    arms = r['models']['ds41f']['arms']
    assert all(arms['super225_all']['env'][k] == '1' for k in S225)
    assert all(arms['baseline']['env'][k] == '0' for k in S225)
    assert arms['super225_all']['command'][3] == SERVER


def test_parity_rejects_bad_port():
    with pytest.raises(SystemExit):
        parity.main(['--dry-run', '--port', '18500'])
