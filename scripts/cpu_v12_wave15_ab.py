#!/usr/bin/env python3
"""CPU-only 48-thread Wave 15 throughput comparisons against Super-Flagship."""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from cpu_v12_super28_ab import BINARY, ENV_KEYS as SUPER_KEYS, MODELS
from cpu_v12_super28_ab import bench_cmd, check_binary, compare, make_env as super_env, parse_bench

WAVE15 = {
    'opt32_fa_gqa': 'GGML_CPU_FA_GQA_GROUP',
    'opt33_softmax': 'GGML_CPU_SOFTMAX_FUSED',
    'opt34_splat_exp': 'GGML_CPU_BINARY_SPLAT',
}
ARMS = ('super28_base', *WAVE15, 'super31_all')
ENV_KEYS = SUPER_KEYS | set(WAVE15.values())


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = super_env(base, 'super28_all')
    env.update({flag: '0' for flag in WAVE15.values()})
    enabled = WAVE15.values() if arm == 'super31_all' else (WAVE15[arm],) if arm in WAVE15 else ()
    env.update({flag: '1' for flag in enabled})
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=BINARY)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=['qwen38_27b', 'ds41f'])
    parser.add_argument('--kv-types', nargs='+', choices=('f16', 'q8_0'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[8192, 16384])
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
    if 'super28_base' not in args.arms:
        parser.error('--arms must include super28_base for comparisons')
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
            model, suite = MODELS[name]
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
                        baseline = case['arms']['super28_base']['throughput_tps']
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
