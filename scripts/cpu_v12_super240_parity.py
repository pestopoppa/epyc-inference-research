#!/usr/bin/env python3
"""Chain #44: 48T greedy token + top-1 logprob parity of Super-240 on five flagship models."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

from cpu_v12_super61_parity import PROMPTS, compare, run_arm
import cpu_v12_super240_ab as s240
from cpu_v12_super100_ab import MODELS
from ds41_super_flagship_parity import check_binary

CONTROLS = {'HIP_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '48', 'GGML_CPU_PROF': '0'}
DEFAULT_PORT = 18497
GRAPH_CACHE = s240.GRAPH_CACHE
GROUPS = s240.GROUPS
ARM = 'super240_all'


def make_env(base, enabled, groups=None):
    """Baseline (all off) or Super-230 stack + selected Super-240 groups (default: all)."""
    if groups is not None and any(g not in GROUPS for g in groups):
        raise ValueError(f'unknown groups: {groups}')
    env = s240.make_env(base, 'super230_core' if enabled else s240.BASELINE)
    if enabled:
        for g in (GROUPS if groups is None else groups):
            s240._on(env, GROUPS[g])
    env.update(CONTROLS)
    return env


def command(server, model, port, kv_type, nodes='2,3'):
    return ['numactl', '--physcpubind=48-95', f'--interleave={nodes}', server,
            '-m', model, '-t', '48', '-ngl', '0', '-fa', 'on', '-c', '4096',
            '-np', '1', '--kv-unified', '--fit', 'off', '--host', '127.0.0.1', '--port', str(port), '--temp', '0',
            '--seed', '42', '--no-warmup', '-ctk', kv_type, '-ctv', kv_type]


def arms():
    return (('baseline', s240.SERVER, False), (ARM, s240.SERVER, True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-type', choices=('q8_0', 'f16'), default='q8_0')
    parser.add_argument('--nodes', choices=('2,3', '1,2,3'), default='2,3')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT)
    parser.add_argument('--groups', nargs='+', choices=list(GROUPS), default=list(GROUPS))
    parser.add_argument('--n-predict', type=int, default=32)
    parser.add_argument('--prompts', nargs='+', default=list(PROMPTS))
    parser.add_argument('--max-logprob-diff', type=float, default=0.05)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 18400 <= args.port <= 18499 or not 0 < args.n_predict < 10**11:
        parser.error('port must be in 18400..18499 and n-predict must be positive')
    if not math.isfinite(args.max_logprob_diff) or args.max_logprob_diff < 0:
        parser.error('max-logprob-diff must be finite and nonnegative')
    if len(set(args.models)) != len(args.models) or len(set(args.groups)) != len(args.groups):
        parser.error('models and groups must be unique')
    receipt = {'chain': 44, 'groups': args.groups, 'dry_run': args.dry_run, 'prompts': args.prompts,
               'nodes': args.nodes, 'kv_type': args.kv_type, 'n_predict': args.n_predict, 'port': args.port,
               'baseline': 'env_off', 'max_logprob_diff': args.max_logprob_diff,
               'models': {}, 'skipped_models': {}}
    keys = sorted(s240.ENV_KEYS | set(CONTROLS))
    try:
        check_binary(s240.SERVER)
        if not args.dry_run and not Path(s240.SERVER).is_file():
            raise ValueError(f'missing file: {s240.SERVER}')
        all_left, all_right = [], []
        for name in args.models:
            model = MODELS[name][0]
            if not args.dry_run and not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                s240.write_checkpoint(args.out, receipt)
                continue
            case = {'model_path': model, 'arms': {}}
            receipt['models'][name] = case
            outputs = []
            for arm, server, enabled in arms():
                cmd = command(server, model, args.port, args.kv_type, args.nodes)
                env = make_env(os.environ, enabled, args.groups)
                item = {'command': cmd, 'env': {k: env.get(k) for k in keys}}
                case['arms'][arm] = item
                if not args.dry_run:
                    item['outputs'] = run_arm(cmd, env, args.port, args.prompts, args.n_predict)
                    outputs.append(item['outputs'])
            if not args.dry_run:
                case['comparison'] = compare(*outputs, args.max_logprob_diff)
                all_left.extend(outputs[0])
                all_right.extend(outputs[1])
            s240.write_checkpoint(args.out, receipt)
        if not args.dry_run and all_left:
            receipt['comparison'] = compare(all_left, all_right, args.max_logprob_diff)
        failed = receipt.get('comparison', {}).get('verdict') == 'FAIL' or any(
            c.get('comparison', {}).get('verdict') == 'FAIL' for c in receipt['models'].values())
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            s240.write_checkpoint(args.out, receipt)
        print(output, end='')
        return 3 if failed else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
