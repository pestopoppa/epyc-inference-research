#!/usr/bin/env python3
"""CPU-only 48-thread Wave 17–19 throughput comparisons against Super32."""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from statistics import median

from cpu_v12_wave15_ab import BINARY, ENV_KEYS as SUPER_KEYS, MODELS
from cpu_v12_wave15_ab import bench_cmd, check_binary, compare, make_env as super_env
from qwen38_flash_next_48t_ab import parse_bench as validate_bench

WAVE = {
    'opt38_fa_balanced': {'GGML_IQK_FA_BALANCED_SPLIT'},
    'opt41_q4k_zmm': {'GGML_IQK_Q4_K_ZMM_DENSE'},
    'opt42_43_kq_tls_pf': {'GGML_IQK_KQ_META_TLS', 'GGML_IQK_KQ_PREFETCH'},
    'opt44_gdn_verify': {'GGML_CPU_GDN_VERIFY_TILE'},
    'opt45_q8_quant_zmm': {'GGML_CPU_Q8_QUANT_ZMM'},
    'opt46_48_cpy_scale': {'GGML_CPU_CPY_Q8_SPLIT', 'GGML_CPU_CPY_STRIDED_F16',
                           'GGML_CPU_SCALE_SPLIT'},
}
WAVE16 = {'GGML_CPU_ROPE_CONCAT_AVX512', 'GGML_CPU_DS41_MOE_ROUTE_AVX512'}
ARMS = ('super32_base', *WAVE, 'super40_all')
ENV_KEYS = SUPER_KEYS | WAVE16 | set().union(*WAVE.values())
SUITE = {'prompts': (512,), 'generation': 64}


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = super_env(base, 'super31_all')
    env.update({flag: '1' for flag in WAVE16})
    env.update({flag: '0' for flags in WAVE.values() for flag in flags})
    enabled = set().union(*WAVE.values()) if arm == 'super40_all' else WAVE.get(arm, set())
    env.update({flag: '1' for flag in enabled})
    return env


def parse_bench(stdout, suite, depth):
    validate_bench(stdout, suite, depth)
    result = {}
    for row in json.loads(stdout):
        samples = row.get('samples_ts')
        if not isinstance(samples, list) or not samples:
            raise ValueError('missing throughput samples')
        import math
        values = [float(value) for value in samples]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('invalid throughput samples')
        name = f"pp{row['n_prompt']}" if row['n_prompt'] else f"tg{row['n_gen']}"
        result[name] = median(values)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=BINARY)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('f16', 'q8_0'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192, 16384])
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.trials < 10**11 or any(d < 0 or d >= 10**11 for d in args.depths):
        parser.error('trials must be positive and depths nonnegative; both must be below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if 'super32_base' not in args.arms:
        parser.error('--arms must include super32_base for comparisons')
    try:
        check_binary(args.binary)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run:
        for path in [args.binary, *(MODELS[name][0] for name in args.models)]:
            if not Path(path).is_file():
                parser.error(f'missing file: {path}')
    receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'binary': args.binary, 'trials': args.trials, 'dry_run': args.dry_run,
               'threads': 48, 'cores': '48-95', 'nodes': '2,3',
               'parity': 'throughput only; output correctness not checked', 'cases': {}}
    try:
        for name in args.models:
            model, _ = MODELS[name]
            suite = SUITE
            for kv in args.kv_types:
                for depth in args.depths:
                    case = {'model': name, 'model_path': model, 'kv_type': kv,
                            'depth': depth, 'arms': {}}
                    receipt['cases'][f'{name}:{kv}:{depth}'] = case
                    cmd = bench_cmd(args.binary, model, suite, args.trials, kv, depth)
                    for arm in args.arms:
                        env = make_env(os.environ, arm)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        print(f'# {name} {kv} {depth} {arm}\n+ {shlex.join(cmd)}', file=sys.stderr)
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                            item['throughput_tps'] = parse_bench(run.stdout, suite, depth)
                    if not args.dry_run:
                        baseline = case['arms']['super32_base']['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
