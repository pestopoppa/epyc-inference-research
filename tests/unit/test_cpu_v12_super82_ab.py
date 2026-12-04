import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('super82', SCRIPTS / 'cpu_v12_super82_ab.py')
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
DIRTY = {k: 'contaminated' for k in ab.ENV_KEYS}


def on(env, flags):
    return {f for f in flags if env[f] == '1'}


def test_arm_list():
    assert ab.ARMS == ('base_iqk', 'super60_all', 'opt86_87_fusions', 'opt95_q6k_zmm',
                       'opt71_dep_barrier', 'opt73_fa_single_pass', 'opt111_solve_tri',
                       'super82_all')


def test_base_iqk_all_off_and_cpu_only():
    env = ab.make_env(DIRTY, 'base_iqk')
    assert all(env[k] == '0' for k in ab.ENV_KEYS - {'HIP_VISIBLE_DEVICES'})
    assert env['HIP_VISIBLE_DEVICES'] == '-1'


def test_super60_all_has_no_super82_flags():
    env = ab.make_env(DIRTY, 'super60_all')
    assert on(env, ab.SUPER60_FLAGS) == set(ab.SUPER60_FLAGS)
    assert not on(env, ab.SUPER82_FLAGS)
    assert all(env[k] == v for k, v in ab.SUPER53_ENV.items())


@pytest.mark.parametrize('arm', list(ab.WAVE))
def test_isolated_arms_stack_only_own_flags(arm):
    env = ab.make_env(DIRTY, arm)
    assert on(env, ab.SUPER82_FLAGS) == set(ab.WAVE[arm])
    assert on(env, ab.SUPER60_FLAGS) == set(ab.SUPER60_FLAGS)


def test_specific_arm_flags():
    assert ab.WAVE['opt86_87_fusions'] == ('GGML_CPU_MAMBA2_FUSE', 'GGML_CPU_INKLING_FUSE')
    assert ab.WAVE['opt95_q6k_zmm'] == ('GGML_IQK_Q6_K_R16U_ZMM',)
    assert ab.WAVE['opt111_solve_tri'] == ('GGML_CPU_SOLVE_TRI_AVX512',)


def test_super82_all_enables_everything():
    env = ab.make_env(DIRTY, 'super82_all')
    assert on(env, ab.SUPER82_FLAGS) == set(ab.SUPER82_FLAGS)
    assert set().union(*map(set, ab.WAVE.values())) <= set(ab.SUPER82_FLAGS)


def test_unknown_arm_rejected():
    with pytest.raises(ValueError):
        ab.make_env({}, 'nope')


def test_models_include_flagships():
    assert {'ds41f', 'qwen38_27b', 'qwen38_flash_next', 'nemotron_bolt',
            'inkling_nvfp4'} <= set(ab.MODELS)


def test_spec_cmd_numa_and_draft():
    cmd = ab.spec_cmd(12, 'q8_0', 3)
    assert cmd[:3] == ['numactl', '--physcpubind=48-95', '--interleave=2,3']
    assert cmd[cmd.index('--spec-draft-n-max') + 1] == '3'
    assert cmd[cmd.index('-t') + 1] == '48' and cmd[cmd.index('-td') + 1] == '12'
    assert cmd[cmd.index('-ctk') + 1] == 'q8_0'


def test_spec_check_dry_run_cases(monkeypatch):
    args = type('A', (), {'dry_run': True, 'trials': 1, 'kv_types': ['f16'], 'threads_draft': 12})
    res = ab.spec_check(args)
    assert res['draft_max'] == [2, 3, 4]
    assert set(res['cases']) == {'f16:2', 'f16:3', 'f16:4'}
    assert set(res['cases']['f16:2']['arms']) == set(ab.SPEC_ARMS)


@pytest.mark.parametrize('argv', [['--arms', 'super82_all'], ['--trials', '0'],
                                  ['--td', '49'], ['--depths', '0', '0']])
def test_cli_rejects_bad_args(argv):
    with pytest.raises(SystemExit):
        ab.main(argv)


def test_dry_run_receipt(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ab, 'check_binary', lambda path: None)
    monkeypatch.setattr(ab.Path, 'is_file', lambda self: True)
    out = tmp_path / 'r.json'
    rc = ab.main(['--dry-run', '--models', 'ds41f', '--kv-types', 'f16', '--depths', '0',
                  '--trials', '1', '--spec-check', '--out', str(out)])
    assert rc == 0
    receipt = json.loads(out.read_text())
    assert receipt['threads'] == 48 and receipt['cores'] == '48-95' and receipt['nodes'] == '2,3'
    assert receipt['chain'] == 25
    case = receipt['cases']['ds41f:f16:0']
    assert set(case['arms']) == set(ab.ARMS)
    assert case['arms']['super82_all']['env']['GGML_CPU_SOLVE_TRI_AVX512'] == '1'
    assert len(receipt['spec_check']['cases']) == 3


def test_super82_extra_exact_verified_flags():
    expected = (('GGML_CPU_DEP_BARRIER_ELIDE', 'GGML_IQK_FA_SINGLE_PASS_VERIFY', 'GGML_CPU_MAMBA2_FUSE', 'GGML_CPU_INKLING_FUSE', 'GGML_CPU_GET_ROWS_Q_AVX512', 'GGML_CPU_SOLO_EXT2', 'GGML_CPU_GET_ROWS_IQ_AVX512', 'GGML_CPU_SSM_CONV_TREE_AVX512', 'GGML_CPU_GROUP_NORM_AVX512', 'GGML_IQK_Q6_K_R16U_ZMM', 'GGML_CPU_GEGLU_REGLU_AVX512', 'GGML_CPU_VEC_DOT_MXFP4_ZMM', 'GGML_CPU_DUP_TRANSPOSE_AVX512', 'GGML_CPU_VEC_DOT_KQ_ZMM', 'GGML_CPU_REPEAT_CONCAT_MT', 'GGML_CPU_TANH_AVX512', 'GGML_CPU_GELU_AVX512', 'GGML_CPU_VEC_DOT_Q50_ZMM', 'GGML_CPU_GELU_ERF_SIGMOID_AVX512', 'GGML_CPU_FA_SOFTCAP_EXP_AVX512', 'GGML_CPU_UPSCALE_AVX512', 'GGML_CPU_POOL2D_AVX512', 'GGML_CPU_CONV_TRANSPOSE_1D_AVX512', 'GGML_CPU_SOLVE_TRI_AVX512', 'GGML_CPU_SSM_SCAN_EXPF_AVX512', 'GGML_CPU_VEC_DOT_Q3K_Q5K_ZMM', 'GGML_CPU_CUMSUM_AVX512'))
    assert ab.SUPER82_EXTRA == expected
    for dropped in ('GGML_IQK_Q6_K_R16U', 'GGML_IQK_FA_Q8_SCORE_ZMM', 'GGML_IQK_KQ_R16U_FAST_CONV'):
        assert dropped not in ab.SUPER82_FLAGS
    env = ab.make_env({}, 'super82_all')
    assert all(env[f] == '1' for f in expected)
    base = ab.make_env({}, ab.BASELINE)
    assert all(base[f] == '0' for f in expected)
