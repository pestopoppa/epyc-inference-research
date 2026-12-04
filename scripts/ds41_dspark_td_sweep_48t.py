#!/usr/bin/env python3
"""Sweep CPU draft threads with DS41F and verify greedy tokens against 48 threads."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from ds41_spec_verify_48t_ab import (
    DRAFT, IQK, MODEL, OPT6, PROMPTS, W12, W13, check_binary, check_port,
    completion, extract, log_acceptance, make_env, server_cmd, wait_health,
)

SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server'


def summarize(samples):
    if not samples:
        raise ValueError('no samples')
    rates = [sample['tps'] for sample in samples]
    counts = [(s['draft_n'], s['draft_n_accepted']) for s in samples]
    if any(d is None or a is None for d, a in counts):
        raise ValueError('missing draft acceptance telemetry')
    drafted = sum(d for d, _ in counts)
    accepted = sum(a for _, a in counts)
    return {'mean_tps': statistics.fmean(rates), 'median_tps': statistics.median(rates),
            'acceptance_rate': accepted / drafted if drafted else None,
            'draft_n': drafted, 'draft_n_accepted': accepted}


def evaluate(arms):
    baseline = arms[48]['samples']
    if not baseline:
        raise ValueError('baseline has no samples')
    for item in arms.values():
        samples = item['samples']
        if len(samples) != len(baseline):
            raise ValueError('sample counts differ from baseline')
        item.update(summarize(samples))
        item['sample_token_parity'] = [a['tokens'] == b['tokens'] for a, b in zip(baseline, samples)]
        item['token_parity'] = all(item['sample_token_parity'])
        item['speedup_vs_48'] = item['mean_tps'] / arms[48]['mean_tps'] if 'mean_tps' in arms[48] else None
    baseline_mean = arms[48]['mean_tps']
    for item in arms.values():
        item['speedup_vs_48'] = item['mean_tps'] / baseline_mean
    eligible = [td for td, item in arms.items() if item['token_parity']]
    best = max(eligible, key=lambda td: arms[td]['mean_tps'])
    return best, arms[best]['speedup_vs_48']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-bin', default=SERVER)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--draft-model', default=DRAFT)
    parser.add_argument('--port', type=int, default=18428)
    parser.add_argument('--td-values', type=int, nargs='+', default=[4, 8, 12, 16, 24, 48])
    parser.add_argument('--draft-max', type=int, default=3)
    parser.add_argument('--kv-type', choices=('f16', 'q8_0'), default='q8_0')
    parser.add_argument('--n-ctx', type=int, default=4096)
    parser.add_argument('--n-predict', type=int, default=128)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        check_binary(args.server_bin)
        check_port(args.port)
        if any(not 0 < n < 10**11 for n in (args.draft_max, args.n_ctx, args.n_predict, args.reps, *args.td_values)):
            raise ValueError('numeric arguments must be positive and below 10**11')
        if len(set(args.td_values)) != len(args.td_values) or 48 not in args.td_values:
            raise ValueError('td values must be unique and include 48')
        if not args.dry_run:
            for path in (args.server_bin, args.model, args.draft_model):
                if not Path(path).is_file():
                    raise ValueError(f'missing file: {path}')
    except ValueError as exc:
        parser.error(str(exc))
    receipt = {'dry_run': args.dry_run, 'draft_max': args.draft_max, 'n_ctx': args.n_ctx,
               'n_predict': args.n_predict, 'reps': args.reps, 'prompts': PROMPTS, 'arms': {}}
    try:
        for td in args.td_values:
            env = make_env(os.environ, 'w13_super')
            cmd = server_cmd(args)
            cmd[cmd.index('-td') + 1] = str(td)
            item = {'command': cmd, 'env': {k: env[k] for k in (*IQK, *W12, *W13, OPT6,
                                                                   'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS')}}
            receipt['arms'][td] = item
            if args.dry_run:
                continue
            with tempfile.TemporaryFile(mode='w+t') as log:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
                try:
                    wait_health(args.port, proc, log)
                    item['samples'] = [extract(completion(args.port, prompt, args.n_predict))
                                       for _ in range(args.reps) for prompt in PROMPTS]
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                logs = log_acceptance(log)
            # Older servers expose acceptance only in the per-completion log.
            if any(s['draft_n'] is None for s in item['samples']):
                if len(logs) != len(item['samples']):
                    raise ValueError('missing per-sample draft acceptance telemetry')
                for sample, telemetry in zip(item['samples'], logs):
                    if sample['draft_n'] is None:
                        sample.update(telemetry)
            item['log_acceptance'] = logs
        if not args.dry_run:
            receipt['best_td'], receipt['speedup_vs_48'] = evaluate(receipt['arms'])
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        return 3 if not args.dry_run and not all(x['token_parity'] for x in receipt['arms'].values()) else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
