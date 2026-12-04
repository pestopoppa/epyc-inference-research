#!/usr/bin/env python3
"""Chain #25: 48-thread Super-82 ablation/parity harness stacked on super60_all."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from cpu_v12_wave22_24_ab import ENV_KEYS as SUPER_KEYS, MODELS as BASE_MODELS, WAVE as SUPER_WAVE
from cpu_v12_wave22_24_ab import bench_cmd, check_binary, compare, make_env as super_env, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec

BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-bench'
SERVER = str(Path(BINARY).with_name('llama-server'))
MODELS = {**BASE_MODELS,
          'nemotron_bolt': ('/mnt/raid0/llm/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf', None),
          'inkling_nvfp4': ('/mnt/raid0/llm/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf', None)}
# The prior harness enables Wave 22–24 one at a time; the baseline is cumulative.
SUPER53_ENV = {**super_env({}, 'super51_all'),
               **{flag: '1' for flag in SUPER_WAVE.values()},
               'GGML_CPU_Q2_0_AVX512': '1', 'GGML_IQK_NVFP4': '1',
               'GGML_IQK_MXFP4_FUSED_HYBRID': '1', 'GGML_IQK_NVFP4_PANEL': '1'}
SUPER60_WAVE = {
    'opt76_rms_zmm': ('GGML_CPU_RMS_NORM_ZMM',),
    'opt79_iq2_q40_repack': ('GGML_IQK_IQ2XXS_REPACK', 'GGML_IQK_Q4_0_R16U'),
    'opt81_fa_v_reg': ('GGML_IQK_FA_V_REG_TILE',),
    'opt49_mmid_slab': ('GGML_IQK_MMID_PREFILL_SLAB',),
    'super60_all': ('LLAMA_KV_SEQ_RM_FAST', 'LLAMA_SAMPLER_AVX512_SOFTMAX',
                    'LLAMA_SPEC_VERIFY_LAZY_MAP'),
}
SUPER60_FLAGS = tuple(f for flags in SUPER60_WAVE.values() for f in flags)
# Super-82 isolated arms: each stacks only its own flags on super60_all.
WAVE = {
    'opt86_87_fusions': ('GGML_CPU_MAMBA2_FUSE', 'GGML_CPU_INKLING_FUSE'),
    'opt95_q6k_zmm': ('GGML_IQK_Q6_K_R16U_ZMM',),
    'opt71_dep_barrier': ('GGML_CPU_DEP_BARRIER_ELIDE',),
    'opt73_fa_single_pass': ('GGML_IQK_FA_SINGLE_PASS_VERIFY',),
    'opt111_solve_tri': ('GGML_CPU_SOLVE_TRI_AVX512',),
}
# super82_all: OPT-71/73/86/87/90-97/99-114 default-OFF flags known to this tree.
SUPER82_EXTRA = (
    'GGML_CPU_DEP_BARRIER_ELIDE',
    'GGML_IQK_FA_SINGLE_PASS_VERIFY',
    'GGML_CPU_MAMBA2_FUSE',
    'GGML_CPU_INKLING_FUSE',
    'GGML_CPU_GET_ROWS_Q_AVX512',
    'GGML_CPU_SOLO_EXT2',
    'GGML_CPU_GET_ROWS_IQ_AVX512',
    'GGML_CPU_SSM_CONV_TREE_AVX512',
    'GGML_CPU_GROUP_NORM_AVX512',
    'GGML_IQK_Q6_K_R16U_ZMM',
    'GGML_CPU_GEGLU_REGLU_AVX512',
    'GGML_CPU_VEC_DOT_MXFP4_ZMM',
    'GGML_CPU_DUP_TRANSPOSE_AVX512',
    'GGML_CPU_VEC_DOT_KQ_ZMM',
    'GGML_CPU_REPEAT_CONCAT_MT',
    'GGML_CPU_TANH_AVX512',
    'GGML_CPU_GELU_AVX512',
    'GGML_CPU_VEC_DOT_Q50_ZMM',
    'GGML_CPU_GELU_ERF_SIGMOID_AVX512',
    'GGML_CPU_FA_SOFTCAP_EXP_AVX512',
    'GGML_CPU_UPSCALE_AVX512',
    'GGML_CPU_POOL2D_AVX512',
    'GGML_CPU_CONV_TRANSPOSE_1D_AVX512',
    'GGML_CPU_SOLVE_TRI_AVX512',
    'GGML_CPU_SSM_SCAN_EXPF_AVX512',
    'GGML_CPU_VEC_DOT_Q3K_Q5K_ZMM',
    'GGML_CPU_CUMSUM_AVX512',
)
SUPER82_FLAGS = tuple(dict.fromkeys(
    [f for flags in WAVE.values() for f in flags] + list(SUPER82_EXTRA)))
ARMS = ('base_iqk', 'super60_all', *WAVE, 'super82_all')
BASELINE = 'base_iqk'
SPEC_ARMS = ('base_iqk', 'super60_all', 'super82_all')
ENV_KEYS = (SUPER_KEYS | set(SUPER53_ENV) | set(SUPER60_FLAGS) | set(SUPER82_FLAGS))
SUITE = {'prompts': (512,), 'generation': 64}


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = dict(base)
    env.update({k: '0' for k in ENV_KEYS})
    env['HIP_VISIBLE_DEVICES'] = '-1'
    if arm == BASELINE:
        return env  # production IQK baseline: every ablation flag OFF
    env.update(super_env(base, 'super51_all'))
    env.update({k: '0' for k in set(SUPER60_FLAGS) | set(SUPER82_FLAGS)})
    env.update(SUPER53_ENV)
    env.update({f: '1' for f in SUPER60_FLAGS})
    if arm == 'super82_all':
        env.update({f: '1' for f in SUPER82_FLAGS})
    elif arm in WAVE:
        env.update({f: '1' for f in WAVE[arm]})
    env['HIP_VISIBLE_DEVICES'] = '-1'
    return env


def spec_cmd(threads_draft, kv, draft_max):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', '18482', '--no-warmup',
            '--spec-draft-n-max', str(draft_max), '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv]


def spec_check(args):
    result = {'dry_run': args.dry_run, 'draft_max': [2, 3, 4], 'n_ctx': 4096,
              'n_predict': 128, 'reps': args.trials, 'prompts': PROMPTS, 'cases': {}}
    for kv, draft_max in ((kv, d) for kv in args.kv_types for d in (2, 3, 4)):
        case = {'kv_type': kv, 'draft_max': draft_max, 'arms': {}}
        result['cases'][f'{kv}:{draft_max}'] = case
        for arm in SPEC_ARMS:
            env = make_env(os.environ, arm)
            item = {'command': spec_cmd(args.threads_draft, kv, draft_max),
                    'env': {k: env[k] for k in sorted(ENV_KEYS)}}
            case['arms'][arm] = item
            if args.dry_run:
                continue
            with tempfile.TemporaryFile(mode='w+t') as log:
                proc = subprocess.Popen(item['command'], env=env, stdout=log, stderr=log)
                try:
                    wait_health(18482, proc, log)
                    item['samples'] = [extract(completion(18482, prompt, 128))
                                       for _ in range(args.trials) for prompt in PROMPTS]
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                item['log_acceptance'] = log_acceptance(log)
            item['mean_tps'] = statistics.fmean(s['tps'] for s in item['samples'])
        if not args.dry_run:
            baseline = case['arms']['base_iqk']['samples']
            case['comparisons'] = {arm: compare_spec(baseline, item['samples'])
                                   for arm, item in case['arms'].items()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('q8_0', 'f16'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192, 16384])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--spec-check', action='store_true')
    parser.add_argument('--threads-draft', '--td', type=int, default=12)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.trials < 10**11 or not 0 < args.threads_draft <= 48:
        parser.error('trials must be positive and draft threads must be in 1..48')
    if any(not 0 <= d < 10**11 for d in args.depths):
        parser.error('depths must be nonnegative and below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if 'base_iqk' not in args.arms:
        parser.error(f'--arms must include {BASELINE}')
    try:
        check_binary(BINARY)
        if args.spec_check:
            check_binary(SERVER)
        if not args.dry_run and not Path(BINARY).is_file():
            raise ValueError(f'missing file: {BINARY}')
        if args.spec_check and not args.dry_run and not Path(SERVER).is_file():
            raise ValueError(f'missing file: {SERVER}')
        receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   'binary': BINARY, 'trials': args.trials, 'dry_run': args.dry_run,
                   'threads': 48, 'cores': '48-95', 'nodes': '2,3',
                   'harness': 'super82_ab', 'chain': 25,
                   'parity': 'throughput; spec-check token parity vs base_iqk', 'cases': {},
                   'skipped_models': {}}
        for name in args.models:
            model = MODELS[name][0]
            if not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                continue
            for kv in args.kv_types:
                for depth in args.depths:
                    case = {'model': name, 'model_path': model, 'kv_type': kv,
                            'depth': depth, 'arms': {}}
                    receipt['cases'][f'{name}:{kv}:{depth}'] = case
                    cmd = bench_cmd(BINARY, model, SUITE, args.trials, kv, depth)
                    for arm in args.arms:
                        env = make_env(os.environ, arm)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                            item['throughput_tps'] = parse_bench(run.stdout, SUITE, depth)
                    if not args.dry_run:
                        baseline = case['arms']['base_iqk']['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        if args.spec_check:
            missing = [path for path in (MODELS['ds41f'][0], DRAFT) if not Path(path).is_file()]
            if missing:
                receipt['spec_check'] = {'skipped': True, 'reason': 'missing model files', 'paths': missing}
                receipt['skipped_models'].setdefault('ds41f_spec', {'paths': missing, 'reason': 'model file missing'})
            else:
                receipt['spec_check'] = spec_check(args)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        if args.spec_check and not args.dry_run and not receipt['spec_check'].get('skipped'):
            if not all(c['token_parity'] for case in receipt['spec_check']['cases'].values()
                       for c in case['comparisons'].values()):
                return 3
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
