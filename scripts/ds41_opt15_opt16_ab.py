#!/usr/bin/env python3
"""CPU-only paired OPT-15 and OPT-16 throughput comparisons on nodes 2 and 3.

This measures performance parity between arms; llama-bench does not verify output
correctness. Use a separate inference-output comparison for numerical parity.
"""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-opt15-engram-fwht-20261204/build-opt16-exp/bin/llama-bench'
DS41 = ('/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/'
        'DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf')
QWEN = '/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf'
SUITES = {
    'opt15_ds41f': {
        'model_arg': 'ds41_model', 'prompts': (512, 2048), 'generation': 128,
        'arms': {
            'arm0_off': {'GGML_CPU_ENGRAM_AVX512': '0', 'GGML_CPU_FWHT_AVX512': '0'},
            'arm1_engram_fwht': {'GGML_CPU_ENGRAM_AVX512': '1', 'GGML_CPU_FWHT_AVX512': '1'},
        },
        'base': {'GGML_IQK': '1', 'GGML_IQK_MXFP4': '1', 'GGML_IQK_MXFP4_PRIV_QUANT': '1'},
    },
    'opt16_qwen38': {
        'model_arg': 'qwen38_model', 'prompts': (4, 512, 2048), 'generation': 64,
        'arms': {
            'arm0_off': {'GGML_CPU_GDN_CONV_L2_FUSE': '1', 'GGML_CPU_GDN_CONV_T4': '0'},
            'arm1_gdn_t4': {'GGML_CPU_GDN_CONV_L2_FUSE': '1', 'GGML_CPU_GDN_CONV_T4': '1'},
        },
        'base': {},
    },
}
# Remove inherited tuning settings so neither suite inherits an uncontrolled arm.
KNOBS = {key for suite in SUITES.values() for key in suite['base']}
KNOBS.update(key for suite in SUITES.values() for arm in suite['arms'].values() for key in arm)


def make_env(base, suite, arm):
    env = {k: v for k, v in base.items() if k not in KNOBS}
    env.update(suite['base'])
    env.update(suite['arms'][arm])
    env.update(HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48')
    return env


def bench_cmd(binary, model, suite, trials):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', binary,
            '-m', model, '-t', '48', '-p', ','.join(map(str, suite['prompts'])),
            '-n', str(suite['generation']), '-r', str(trials), '-fa', '1', '-o', 'json']


def parse_bench(stdout, suite):
    rows = json.loads(stdout)
    if not isinstance(rows, list):
        raise ValueError('llama-bench output must be a JSON array')
    expected = {f'pp{n}' for n in suite['prompts']} | {f"tg{suite['generation']}"}
    result = {}
    for row in rows:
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
    parser.add_argument('--ds41-model', default=DS41)
    parser.add_argument('--qwen38-model', default=QWEN)
    parser.add_argument('--suites', nargs='+', choices=SUITES, default=list(SUITES))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error('--trials must be positive')
    if len(set(args.suites)) != len(args.suites):
        parser.error('--suites must be unique')
    if not args.dry_run:
        for path in [args.binary] + [getattr(args, SUITES[s]['model_arg']) for s in args.suites]:
            if not Path(path).is_file():
                parser.error(f'missing file: {path}')
    receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'binary': args.binary, 'trials': args.trials, 'dry_run': args.dry_run,
               'threads': 48, 'cores': '48-95', 'nodes': '2,3',
               'parity': 'throughput comparison only; output correctness not checked', 'suites': {}}
    try:
        for name in args.suites:
            suite = SUITES[name]
            model = getattr(args, suite['model_arg'])
            cmd = bench_cmd(args.binary, model, suite, args.trials)
            entry = {'model': model, 'arms': {}}
            receipt['suites'][name] = entry
            for arm in suite['arms']:
                env = make_env(os.environ, suite, arm)
                overrides = {k: env[k] for k in sorted(KNOBS | {'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS'}) if k in env}
                entry['arms'][arm] = {'env': overrides, 'command': cmd}
                print(f"# {name} {arm}\n+ {shlex.join(cmd)}", file=sys.stderr)
                if not args.dry_run:
                    run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                    if run.returncode:
                        raise RuntimeError(f'{name} {arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                    entry['arms'][arm]['throughput_tps'] = parse_bench(run.stdout, suite)
            if not args.dry_run:
                arms = list(entry['arms'].values())
                entry['comparison'] = compare(arms[0]['throughput_tps'], arms[1]['throughput_tps'])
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
