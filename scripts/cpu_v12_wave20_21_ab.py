#!/usr/bin/env python3
"""48-thread Wave 20 prefill and Wave 21 speculative verification ablations."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from cpu_v12_wave17_19_ab import BINARY, ENV_KEYS as SUPER_KEYS, MODELS
from cpu_v12_wave17_19_ab import bench_cmd, check_binary, compare, make_env as super_env, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec

SERVER = str(Path(BINARY).with_name('llama-server'))
WAVE = {'opt49_mmid_slab': 'GGML_IQK_MMID_PREFILL_SLAB',
        'opt50_sparse_prealloc': 'LLAMA_DSV41_SPARSE_CHUNK_PREALLOC',
        'opt51_kq_r16u': 'GGML_IQK_KQ_PREFILL_R16U'}
ARGMAX = 'LLAMA_DSPARK_HOST_ARGMAX'
ARMS = ('super40_base', *WAVE, 'super44_all')
SPEC_ARMS = ('super40_base', 'opt55_host_argmax')
ENV_KEYS = SUPER_KEYS | set(WAVE.values()) | {ARGMAX}
SUITE = {'prompts': (512, 2048), 'generation': 64}


def make_env(base, arm):
    if arm not in (*ARMS, 'opt55_host_argmax'):
        raise ValueError(f'unknown arm: {arm}')
    env = super_env(base, 'super40_all')
    env.update({flag: '0' for flag in (*WAVE.values(), ARGMAX)})
    enabled = WAVE.values() if arm == 'super44_all' else (WAVE[arm],) if arm in WAVE else ()
    env.update({flag: '1' for flag in enabled})
    if arm == 'opt55_host_argmax':
        env[ARGMAX] = '1'
    return env


def spec_cmd(threads_draft, kv):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', '18430', '--no-warmup',
            '--spec-draft-n-max', '3', '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv]


def spec_check(args):
    result = {'dry_run': args.dry_run, 'draft_max': 3, 'n_ctx': 4096,
              'n_predict': 128, 'reps': args.trials, 'prompts': PROMPTS, 'cases': {}}
    for kv in args.kv_types:
        case = {'kv_type': kv, 'arms': {}}
        result['cases'][kv] = case
        for arm in SPEC_ARMS:
            env = make_env(os.environ, arm)
            item = {'command': spec_cmd(args.threads_draft, kv),
                    'env': {k: env[k] for k in sorted(ENV_KEYS)}}
            case['arms'][arm] = item
            if args.dry_run:
                continue
            with tempfile.TemporaryFile(mode='w+t') as log:
                proc = subprocess.Popen(item['command'], env=env, stdout=log, stderr=log)
                try:
                    wait_health(18430, proc, log)
                    item['samples'] = [extract(completion(18430, prompt, 128))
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
            baseline = case['arms']['super40_base']['samples']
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
    if 'super40_base' not in args.arms:
        parser.error('--arms must include super40_base')
    try:
        check_binary(BINARY)
        if args.spec_check:
            check_binary(SERVER)
        if not args.dry_run:
            paths = [BINARY, *(MODELS[name][0] for name in args.models)]
            if args.spec_check:
                paths += [SERVER, MODELS['ds41f'][0], DRAFT]
            for path in paths:
                if not Path(path).is_file():
                    raise ValueError(f'missing file: {path}')
        receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   'binary': BINARY, 'trials': args.trials, 'dry_run': args.dry_run,
                   'threads': 48, 'cores': '48-95', 'nodes': '2,3',
                   'parity': 'throughput only; output correctness not checked', 'cases': {}}
        for name in args.models:
            model = MODELS[name][0]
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
                        baseline = case['arms']['super40_base']['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        if args.spec_check:
            receipt['spec_check'] = spec_check(args)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        if args.spec_check and not args.dry_run:
            if not all(c['token_parity'] for case in receipt['spec_check']['cases'].values()
                       for c in case['comparisons'].values()):
                return 3
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
