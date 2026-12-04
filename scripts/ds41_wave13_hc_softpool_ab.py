#!/usr/bin/env python3
"""CPU-only Wave 13 throughput and optional barrier comparisons."""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-bench'
DS41 = ('/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/'
        'DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf')
BASE = {k: '1' for k in (
    'GGML_IQK', 'GGML_IQK_MXFP4', 'GGML_IQK_MXFP4_PRIV_QUANT',
    'LLAMA_DSV41_PREFILL_SPARSE_GATHER', 'GGML_CPU_TOPK_PREFILL_RADIX',
    'GGML_CPU_LIGHTNING_INDEXER_TILED', 'GGML_CPU_LIGHTNING_INDEXER_F16_TILED',
    'GGML_CPU_MQA512_K2TILE', 'GGML_CPU_MQA512_Q8_K2TILE',
    'GGML_CPU_FA_KV_SPLIT64', 'GGML_CPU_ENGRAM_AVX512', 'GGML_CPU_FWHT_AVX512',
    'GGML_CPU_GDN_CONV_L2_FUSE', 'GGML_CPU_GDN_CONV_T4',
    'GGML_CPU_LID_TOPK_FUSED', 'GGML_CPU_ROPE_AVX512',
    'GGML_CPU_GET_ROWS_Q8_AVX512', 'GGML_CPU_SET_ROWS_COLSPLIT')}
WAVE = {'opt23_hc_pre': 'GGML_CPU_HC_PRE_NORM_FUSE',
        'opt24_softpool': 'GGML_CPU_CSA2_SOFTPOOL',
        'opt25_hc_mixes': 'GGML_CPU_HC_MIXES_NORM_FUSE'}
ARMS = ('w12_base', *WAVE, 'w13_all')
FROZEN_MARKERS = ('v11', '/kernels/production/', 'production-consolidated',
                  '/mnt/raid0/llm/llama.cpp/')
SUITE = {'prompts': (512, 2048), 'generation': 128}


def check_binary(path):
    for value in (str(path), str(Path(path).resolve())):
        if any(marker in value for marker in FROZEN_MARKERS):
            raise ValueError(f'refusing frozen binary: {path}')
    return str(path)


def make_env(base, arm, prof_barriers=False):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = dict(base)
    env.update(BASE)
    env.update({key: '0' for key in WAVE.values()})
    for name, key in WAVE.items():
        if arm in (name, 'w13_all'):
            env[key] = '1'
    env.update(HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48',
               GGML_CPU_PROF='1' if prof_barriers else '0')
    return env


def bench_cmd(binary, model, trials, kv, depth):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', binary,
            '-m', model, '-t', '48', '-p', '512,2048', '-n', '128',
            '-r', str(trials), '-ngl', '0', '-fa', '1', '-ctk', kv,
            '-ctv', kv, '-d', str(depth), '-o', 'json']


def parse_bench(stdout, depth):
    rows = json.loads(stdout)
    if not isinstance(rows, list):
        raise ValueError('llama-bench output must be a JSON array')
    expected = {'pp512', 'pp2048', 'tg128'}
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


def parse_barriers(stderr):
    pattern = (r'\[cpu_prof\] SYNC measured ggml_barrier\(\) calls per graph eval:'
               r'\s*([^\s]+)')
    values = [float(value) for value in re.findall(pattern, stderr)]
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('missing or invalid barrier telemetry')
    return values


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


def compare_barriers(base, candidate):
    if len(base) != len(candidate) or not base:
        raise ValueError('arms have different barrier telemetry counts')
    return [other - value for value, other in zip(base, candidate)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=BINARY)
    parser.add_argument('--ds41-model', default=DS41)
    parser.add_argument('--kv-types', nargs='+', choices=('f16', 'q8_0'), default=['q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[1024, 16384])
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--arms', nargs='+', choices=ARMS,
                        default=['w12_base', 'opt23_hc_pre', 'opt25_hc_mixes', 'w13_all'])
    parser.add_argument('--prof-barriers', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.trials < 10**11 or any(not 0 < d < 10**11 for d in args.depths):
        parser.error('trials and depths must be positive and below 1e11')
    for field in ('kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if 'w12_base' not in args.arms:
        parser.error('--arms must include w12_base for comparisons')
    try:
        check_binary(args.binary)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run:
        for path in (args.binary, args.ds41_model):
            if not Path(path).is_file():
                parser.error(f'missing file: {path}')
    receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'binary': args.binary, 'model': args.ds41_model, 'trials': args.trials,
               'dry_run': args.dry_run, 'prof_barriers': args.prof_barriers,
               'threads': 48, 'cores': '48-95', 'nodes': '2,3',
               'parity': 'throughput comparison only; output correctness not checked', 'cases': {}}
    try:
        for kv in args.kv_types:
            for depth in args.depths:
                case = {'kv_type': kv, 'depth': depth, 'arms': {}}
                receipt['cases'][f'{kv}:{depth}'] = case
                cmd = bench_cmd(args.binary, args.ds41_model, args.trials, kv, depth)
                for arm in args.arms:
                    env = make_env(os.environ, arm, args.prof_barriers)
                    keys = set(BASE) | set(WAVE.values()) | {
                        'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'GGML_CPU_PROF'}
                    item = {'env': {k: env[k] for k in sorted(keys)}, 'command': cmd}
                    case['arms'][arm] = item
                    print(f'# {kv} {depth} {arm}\n+ {shlex.join(cmd)}', file=sys.stderr)
                    if not args.dry_run:
                        run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                        if run.returncode:
                            raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                        item['throughput_tps'] = parse_bench(run.stdout, depth)
                        if args.prof_barriers:
                            item['barriers_per_graph_eval'] = parse_barriers(run.stderr)
                if not args.dry_run:
                    baseline = case['arms']['w12_base']
                    case['comparison'] = {}
                    for arm, item in case['arms'].items():
                        comparison = {'throughput': compare(baseline['throughput_tps'], item['throughput_tps'])}
                        if args.prof_barriers:
                            comparison['barrier_delta'] = compare_barriers(
                                baseline['barriers_per_graph_eval'], item['barriers_per_graph_eval'])
                        case['comparison'][arm] = comparison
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
