#!/usr/bin/env python3
"""Chain #33: 48T greedy token + top-1 logprob parity of Super-145+ on five flagship models."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

from cpu_v12_super61_parity import PROMPTS, compare, run_arm
import cpu_v12_super140_ab as s140
from cpu_v12_super100_ab import MODELS
from ds41_super_flagship_parity import check_binary

CONTROLS = {'HIP_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '48', 'GGML_CPU_PROF': '0'}
DEFAULT_PORT = 18498
GRAPH_CACHE = s140.GRAPH_CACHE
# Super-140 arm reused verbatim from cpu_v12_super140_ab (super140_all).
SUPER140_FLAGS = s140.NEW_FLAGS
# Optional (--include-w51): Wave 51-52 fused up+gate / QKV / prefill env switches.
W51_FLAGS = ('GGML_IQK_IQ4NL_FUSED_UPGATE_VERIFY', 'GGML_IQK_DENSE_Q6K_IQ4NL_UPGATE_FUSE',
             'GGML_IQK_PREFILL_CHUNKED_UPGATE_FUSE', 'GGML_CPU_QKV_SHARED_QUANT_FUSE',
             'GGML_IQK_Q5K_Q6K_MOE_UPGATE_FUSE', 'GGML_CPU_MAMBA2_CHUNK64_PREFILL',
             'LLAMA_BPE_WORD_CACHE', 'GGML_CPU_ROPE_SINCOS_AVX512')
W51_ENV = dict.fromkeys(W51_FLAGS, '1')
ARM = 'super145_all'


def make_env(base, enabled, include_w51=False):
    env = s140.make_env(base, 'super140_all' if enabled else 'baseline_off')
    env.update(dict.fromkeys(W51_FLAGS, '0'))
    if enabled and include_w51:
        env.update(W51_ENV)
    env.update(CONTROLS)
    return env


def command(server, model, port, kv_type):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', server,
            '-m', model, '-t', '48', '-ngl', '0', '-fa', 'on', '-c', '4096',
            '-np', '1', '--host', '127.0.0.1', '--port', str(port), '--temp', '0',
            '--seed', '42', '--no-warmup', '-ctk', kv_type, '-ctv', kv_type]


def arms():
    return (('baseline', s140.SERVER, False), (ARM, s140.SERVER, True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-type', choices=('q8_0', 'f16'), default='q8_0')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT)
    parser.add_argument('--include-w51', action='store_true')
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
    if len(set(args.models)) != len(args.models):
        parser.error('models must be unique')
    receipt = {'chain': 33, 'include_w51': args.include_w51, 'dry_run': args.dry_run, 'prompts': args.prompts,
               'kv_type': args.kv_type, 'n_predict': args.n_predict, 'port': args.port,
               'baseline': 'env_off', 'max_logprob_diff': args.max_logprob_diff,
               'models': {}, 'skipped_models': {}}
    keys = sorted(s140.ENV_KEYS | set(W51_FLAGS) | set(CONTROLS))
    try:
        check_binary(s140.SERVER)
        if not args.dry_run and not Path(s140.SERVER).is_file():
            raise ValueError(f'missing file: {s140.SERVER}')
        all_left, all_right = [], []
        for name in args.models:
            model = MODELS[name][0]
            if not args.dry_run and not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                continue
            case = {'model_path': model, 'arms': {}}
            receipt['models'][name] = case
            outputs = []
            for arm, server, enabled in arms():
                cmd = command(server, model, args.port, args.kv_type)
                env = make_env(os.environ, enabled, args.include_w51)
                item = {'command': cmd, 'env': {k: env.get(k) for k in keys}}
                case['arms'][arm] = item
                if not args.dry_run:
                    item['outputs'] = run_arm(cmd, env, args.port, args.prompts, args.n_predict)
                    outputs.append(item['outputs'])
            if not args.dry_run:
                case['comparison'] = compare(*outputs, args.max_logprob_diff)
                all_left.extend(outputs[0])
                all_right.extend(outputs[1])
        if not args.dry_run and all_left:
            receipt['comparison'] = compare(all_left, all_right, args.max_logprob_diff)
        failed = receipt.get('comparison', {}).get('verdict') == 'FAIL' or any(
            c.get('comparison', {}).get('verdict') == 'FAIL' for c in receipt['models'].values())
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        return 3 if failed else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
