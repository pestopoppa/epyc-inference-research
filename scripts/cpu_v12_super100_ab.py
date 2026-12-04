#!/usr/bin/env python3
"""Chain #26: 48-thread Super-100 ablation and speculative parity harness."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from cpu_v12_wave22_24_ab import MODELS as BASE_MODELS
from cpu_v12_wave22_24_ab import bench_cmd, check_binary, compare, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec

BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-bench'
SERVER = str(Path(BINARY).with_name('llama-server'))
MODELS = {**{k: BASE_MODELS[k] for k in ('ds41f', 'qwen38_27b', 'qwen38_flash_next')},
          'nemotron_bolt': ('/mnt/raid0/llm/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf', None),
          'inkling_nvfp4': ('/mnt/raid0/llm/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf', None)}
# Optional flags may require a newer kernel than the selected binary.
BASE_FLAGS = ('GGML_CPU_DEQUANT_Q80_AVX512', 'GGML_CPU_DEQUANT_ZOO_AVX512',
              'GGML_CPU_DEQUANT_ZOO2_AVX512', 'GGML_CPU_DEQUANT_ZOO3_AVX512',
              'GGML_CPU_QUANT_REF_AVX512')
W40_FLAGS = ('GGML_CPU_RMS_ROPE_FUSE', 'GGML_CPU_MAMBA2_SCAN_SHARD',
             'GGML_CPU_MAMBA2_STATE_FWD', 'GGML_CPU_SIN_COS_AVX512',
             'GGML_CPU_QUANT_REF2_AVX512', 'GGML_CPU_FP16_BF16_ROW_AVX512')
WAVE = {
    'opt128_inkling_relbias': ('GGML_CPU_INKLING_RELBIAS_FA',),
    'opt130_skinny_repack': ('GGML_IQK_SKINNY_REPACK_REUSE',),
    'opt124_141_ggml_base_avx512': BASE_FLAGS,
    'opt129_131_mamba2': W40_FLAGS[1:3],
}
NEW_FLAGS = tuple(dict.fromkeys((*BASE_FLAGS, *(f for flags in WAVE.values() for f in flags),
                                'GGML_CPU_SOFTPLUS_LOG_AVX512',
                                'GGML_CPU_FA_V_Q40_FUSED_AVX512',
                                'GGML_CPU_FA_V_Q41_Q50_FUSED_AVX512')))
from cpu_v12_super82_ab import ENV_KEYS as OLD_KEYS, make_env as old_env

ENV_KEYS = OLD_KEYS | set(NEW_FLAGS) | set(W40_FLAGS) | {
    'GGML_CPU_LAYER_NORM_AVX512', 'GGML_CPU_ROPE_F16_AVX512',
    'GGML_CPU_FA_V_Q80_FUSED_AVX512'}
EXTRA_FLAGS = ('GGML_CPU_LAYER_NORM_AVX512', 'GGML_CPU_ROPE_F16_AVX512',
               'GGML_CPU_FA_V_Q80_FUSED_AVX512')
ARMS = ('baseline_off', 'super100_all', *WAVE)
BASELINE = 'baseline_off'
SPEC_ARMS = ('baseline_off', 'super100_all', 'opt130_skinny_repack',
             'opt124_141_ggml_base_avx512')
SUITE = {'prompts': (512,), 'generation': 64}


def make_env(base, arm, include_w40=False):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = old_env(base, 'base_iqk' if arm == BASELINE else 'super82_all')
    env.update({k: '0' for k in set(NEW_FLAGS) | set(W40_FLAGS) | set(EXTRA_FLAGS)})
    if arm == 'super100_all':
        env.update({k: '1' for k in (*NEW_FLAGS, *EXTRA_FLAGS) if k not in W40_FLAGS})
        if include_w40:
            env.update({k: '1' for k in W40_FLAGS})
    elif arm in WAVE:
        env.update({k: '1' for k in WAVE[arm]})
    return env


def applies(arm, model):
    return (arm != 'opt128_inkling_relbias' or model == 'inkling_nvfp4') and (
        arm != 'opt129_131_mamba2' or model == 'nemotron_bolt')


def spec_cmd(threads_draft, kv, draft_max, port=18484):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', str(port), '--no-warmup',
            '--spec-draft-n-max', str(draft_max), '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv]


def spec_check(args):
    result = {'dry_run': args.dry_run, 'draft_max': [2, 3, 4], 'n_ctx': 4096,
              'n_predict': 128, 'reps': args.trials, 'prompts': PROMPTS, 'cases': {}}
    for kv, draft_max in ((kv, d) for kv in args.kv_types for d in (2, 3, 4)):
        case = {'kv_type': kv, 'draft_max': draft_max, 'arms': {}}
        result['cases'][f'{kv}:{draft_max}'] = case
        for arm in (arm for arm in args.arms if arm in SPEC_ARMS):
            env = make_env(os.environ, arm, args.include_w40)
            item = {'command': spec_cmd(args.threads_draft, kv, draft_max, args.port),
                    'env': {k: env[k] for k in sorted(ENV_KEYS)}}
            case['arms'][arm] = item
            if args.dry_run:
                continue
            with tempfile.TemporaryFile(mode='w+t') as log:
                proc = subprocess.Popen(item['command'], env=env, stdout=log, stderr=log)
                try:
                    wait_health(args.port, proc, log)
                    item['samples'] = [extract(completion(args.port, prompt, 128))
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
            baseline = case['arms'][BASELINE]['samples']
            case['comparisons'] = {arm: compare_spec(baseline, item['samples'])
                                   for arm, item in case['arms'].items()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('q8_0', 'f16'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--spec-check', action='store_true')
    parser.add_argument('--include-w40', action='store_true')
    parser.add_argument('--port', type=int, default=18484)
    parser.add_argument('--threads-draft', '--td', type=int, default=12)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('port must be in 1..65535')
    if not 0 < args.trials < 10**11 or not 0 < args.threads_draft <= 48:
        parser.error('trials must be positive and draft threads must be in 1..48')
    if any(not 0 <= d < 10**11 for d in args.depths):
        parser.error('depths must be nonnegative and below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if BASELINE not in args.arms:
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
                   'harness': 'super100_ab', 'chain': 26, 'port': args.port,
                   'include_w40': args.include_w40,
                   'parity': 'throughput; spec-check token parity vs baseline_off', 'cases': {},
                   'skipped_models': {}}
        for name in args.models:
            model = MODELS[name][0]
            if not args.dry_run and not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                continue
            for kv in args.kv_types:
                for depth in args.depths:
                    case = {'model': name, 'model_path': model, 'kv_type': kv,
                            'depth': depth, 'arms': {}}
                    receipt['cases'][f'{name}:{kv}:{depth}'] = case
                    cmd = bench_cmd(BINARY, model, SUITE, args.trials, kv, depth)
                    for arm in args.arms:
                        if not applies(arm, name):
                            continue
                        env = make_env(os.environ, arm, args.include_w40)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                            item['throughput_tps'] = parse_bench(run.stdout, SUITE, depth)
                    if not args.dry_run:
                        baseline = case['arms'][BASELINE]['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        if args.spec_check:
            missing = [path for path in (MODELS['ds41f'][0], DRAFT) if not Path(path).is_file()]
            if missing and not args.dry_run:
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
