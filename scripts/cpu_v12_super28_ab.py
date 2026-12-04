#!/usr/bin/env python3
"""CPU-only 48-thread super-flagship A/B and barrier profiler."""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from ds41_wave13_hc_softpool_ab import (
    BASE as W13_BASE,
    BINARY,
    DS41,
    WAVE as W13_WAVE,
    check_binary,
    compare,
    compare_barriers,
    parse_barriers,
)
from qwen38_flash_next_48t_ab import MODEL as FLASH_MODEL
from qwen38_flash_next_48t_ab import bench_cmd, parse_bench

MODELS = {
    'ds41f': (DS41, {'prompts': (512, 2048), 'generation': 128}),
    'qwen38_27b': ('/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf',
                   {'prompts': (4, 512, 2048), 'generation': 64}),
    'qwen38_flash_next': (FLASH_MODEL, {'prompts': (4, 512, 2048), 'generation': 64}),
}
# IQK controls stay enabled in every arm; all experimental controls are explicit.
IQK = {'GGML_IQK', 'GGML_IQK_MXFP4', 'GGML_IQK_MXFP4_PRIV_QUANT'}
W13 = (set(W13_BASE) - IQK) | set(W13_WAVE.values()) | {
    'GGML_IQK_PREFETCH_NTA', 'GGML_CPU_D6_SMALL_GEMV', 'GGML_CPU_SIBLING_GEMV',
    'GGML_CPU_HINA_MOE', 'GGML_CPU_GATE_CONT_FUSE',
}
W14 = {
    'opt28_31_expf': {'GGML_CPU_SIGMOID_MUL_AVX512', 'GGML_CPU_FUSE_EXPF_AVX512'},
    'opt29_add_rms': {'GGML_CPU_ADD_RMS_NORM_FUSE'},
    'opt30_hc_post': {'GGML_CPU_HC_POST_ADD_FUSE'},
}
ARMS = ('base_iqk', 'w13_23patch', *W14, 'super28_all')
ENV_KEYS = IQK | W13 | set().union(*W14.values()) | {
    'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'GGML_CPU_PROF'}


def make_env(base, arm, prof_barriers=False):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = dict(base)
    env.update({key: '0' for key in ENV_KEYS})
    env.update({key: '1' for key in IQK})
    if arm != 'base_iqk':
        env.update({key: '1' for key in W13})
    enabled = set().union(*W14.values()) if arm == 'super28_all' else W14.get(arm, set())
    env.update({key: '1' for key in enabled})
    env.update(HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48',
               GGML_CPU_PROF='1' if prof_barriers else '0')
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=BINARY)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('f16', 'q8_0'), default=['q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192])
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--arms', nargs='+', choices=ARMS,
                        default=['base_iqk', 'w13_23patch', 'super28_all'])
    parser.add_argument('--prof-barriers', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.trials < 10**11 or any(d < 0 or d >= 10**11 for d in args.depths):
        parser.error('trials must be positive and depths nonnegative; both must be below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if not {'base_iqk', 'w13_23patch'} <= set(args.arms):
        parser.error('--arms must include base_iqk and w13_23patch for comparisons')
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
               'prof_barriers': args.prof_barriers, 'threads': 48, 'cores': '48-95',
               'nodes': '2,3', 'parity': 'throughput only; output correctness not checked',
               'cases': {}}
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
                        env = make_env(os.environ, arm, args.prof_barriers)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        print(f'# {name} {kv} {depth} {arm}\n+ {shlex.join(cmd)}', file=sys.stderr)
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                            item['throughput_tps'] = parse_bench(run.stdout, suite, depth)
                            if args.prof_barriers:
                                item['barriers_per_graph_eval'] = parse_barriers(run.stderr)
                    if not args.dry_run:
                        case['comparison'] = {}
                        for arm, item in case['arms'].items():
                            case['comparison'][arm] = {}
                            for baseline in ('base_iqk', 'w13_23patch'):
                                ref = case['arms'][baseline]
                                result = {'throughput': compare(ref['throughput_tps'], item['throughput_tps'])}
                                if args.prof_barriers:
                                    result['barrier_delta'] = compare_barriers(
                                        ref['barriers_per_graph_eval'], item['barriers_per_graph_eval'])
                                case['comparison'][arm][f'vs_{baseline}'] = result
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
