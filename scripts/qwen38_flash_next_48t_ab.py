#!/usr/bin/env python3
"""CPU-only Qwen3.8 Flash Next throughput comparisons, without correctness checks."""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-bench'
MODEL = ('/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/'
         'Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf')
BASE = {'GGML_IQK': '1', 'GGML_IQK_PREFETCH_NTA': '1',
        'GGML_CPU_D6_SMALL_GEMV': '1', 'GGML_CPU_SIBLING_GEMV': '1',
        'GGML_CPU_HINA_MOE': '1'}
WAVE = ('GGML_CPU_GDN_CONV_T4', 'GGML_CPU_ROPE_AVX512',
        'GGML_CPU_GET_ROWS_Q8_AVX512', 'GGML_CPU_SET_ROWS_COLSPLIT',
        'GGML_CPU_GATE_CONT_FUSE')
ARMS = ('base_iqk', 'opt16_gdn_t4', 'w12_super', 'w14_super')
SUITE = {'prompts': (4, 512, 2048), 'generation': 64}
FROZEN_MARKERS = ('v11', '/kernels/production/', 'production-consolidated',
                  '/mnt/raid0/llm/llama.cpp/')


def check_binary(path):
    for value in (str(path), str(Path(path).resolve())):
        if any(marker in value for marker in FROZEN_MARKERS):
            raise ValueError(f'refusing frozen binary: {path}')
    return str(path)


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = dict(base)
    env.update(BASE)
    env.update({key: '0' for key in WAVE})
    if arm != 'base_iqk':
        env['GGML_CPU_GDN_CONV_T4'] = '1'
    if arm in ('w12_super', 'w14_super'):
        env.update({key: '1' for key in WAVE if key != 'GGML_CPU_GATE_CONT_FUSE'})
    if arm == 'w14_super':
        env['GGML_CPU_GATE_CONT_FUSE'] = '1'
    env.update(HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48')
    return env


def bench_cmd(binary, model, suite, trials, kv, depth):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', binary,
            '-m', model, '-t', '48', '-p', ','.join(map(str, suite['prompts'])),
            '-n', str(suite['generation']), '-r', str(trials), '-ngl', '0',
            '-fa', '1', '-ctk', kv, '-ctv', kv, '-d', str(depth), '-o', 'json']


def parse_bench(stdout, suite, depth):
    rows = json.loads(stdout)
    if not isinstance(rows, list):
        raise ValueError('llama-bench output must be a JSON array')
    expected = {f'pp{n}' for n in suite['prompts']} | {f"tg{suite['generation']}"}
    result = {}
    for row in rows:
        if int(row.get('n_depth', depth)) != depth:
            raise ValueError('unexpected depth')
        prompt, generation = int(row['n_prompt']), int(row['n_gen'])
        if bool(prompt) == bool(generation):
            raise ValueError('expected a pure prompt or generation row')
        name = f'pp{prompt}' if prompt else f'tg{generation}'
        if name not in expected or name in result:
            raise ValueError(f'unexpected or duplicate test: {name}')
        value = float(row['avg_ts'])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'invalid throughput for {name}')
        result[name] = value
    if result.keys() != expected:
        raise ValueError(f'missing tests: {sorted(expected - result.keys())}')
    return result


def compare(base, candidate):
    if base.keys() != candidate.keys():
        raise ValueError('arms have different tests')
    result = {}
    for name, value in base.items():
        other = candidate[name]
        if not all(math.isfinite(x) and x > 0 for x in (value, other)):
            raise ValueError(f'invalid throughput for {name}')
        ratio = other / value
        result[name] = {'speedup': ratio, 'delta_pct': (ratio - 1) * 100}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=BINARY)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--kv-types', nargs='+', choices=('f16', 'q8_0'), default=['q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192])
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--arms', nargs='+', choices=ARMS,
                        default=['base_iqk', 'opt16_gdn_t4', 'w12_super'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.trials < 1 or args.trials >= 10**11 or any(d < 0 or d >= 10**11 for d in args.depths):
        parser.error('trials must be positive and depths nonnegative; both must be below 1e11')
    for field in ('kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if 'base_iqk' not in args.arms:
        parser.error('--arms must include base_iqk for comparisons')
    try:
        check_binary(args.binary)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run:
        for path in (args.binary, args.model):
            if not Path(path).is_file():
                parser.error(f'missing file: {path}')
    receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'binary': args.binary, 'model': args.model, 'trials': args.trials,
               'dry_run': args.dry_run, 'threads': 48, 'cores': '48-95', 'nodes': '2,3',
               'parity': 'throughput comparison only; output correctness not checked', 'cases': {}}
    try:
        for kv in args.kv_types:
            for depth in args.depths:
                case = {'kv_type': kv, 'depth': depth, 'arms': {}}
                receipt['cases'][f'{kv}:{depth}'] = case
                cmd = bench_cmd(args.binary, args.model, SUITE, args.trials, kv, depth)
                for arm in args.arms:
                    env = make_env(os.environ, arm)
                    keys = set(BASE) | set(WAVE) | {'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS'}
                    item = {'env': {k: env[k] for k in sorted(keys)}, 'command': cmd}
                    case['arms'][arm] = item
                    print(f'# {kv} {depth} {arm}\n+ {shlex.join(cmd)}', file=sys.stderr)
                    if not args.dry_run:
                        run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                        if run.returncode:
                            raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                        item['throughput_tps'] = parse_bench(run.stdout, SUITE, depth)
                if not args.dry_run:
                    baseline = case['arms']['base_iqk']['throughput_tps']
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
