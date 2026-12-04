#!/usr/bin/env python3
"""Chain #29: 48T greedy token + top-1 logprob parity of Super-120+ on five flagship models."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

from cpu_v12_super61_parity import PROMPTS, compare, run_arm
from cpu_v12_super100_ab import ENV_KEYS, MODELS, SERVER, W40_FLAGS, make_env as ab_env
from ds41_super_flagship_parity import check_binary

CONTROLS = {'HIP_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '48', 'GGML_CPU_PROF': '0'}
# Super-113 + Wave 42-43 flags layered on top of the Super-100 base (value when enabled).
SUPER120_FLAGS = {
    **dict.fromkeys((
        'GGML_CPU_SINCOS_AVX512', 'GGML_CPU_QUANT_REF2_AVX512', 'GGML_CPU_ROPE_VISION_AVX512',
        'GGML_CPU_FP16_BF16_ROW_AVX512', 'LLAMA_SAMPLER_FAST_TOPK', 'GGML_CPU_DEQUANT_ZOO4_AVX512',
        'GGML_CPU_DEQUANT_IQ_ZOO_AVX512', 'GGML_CPU_BINARY_OPS_AVX512', 'GGML_CPU_ARGSORT_AVX512',
        'GGML_CPU_DIAG_MASK_PAD_AVX512', 'GGML_CPU_DEQUANT_ZOO6_AVX512', 'GGML_CPU_UNARY_EXP_AVX512',
        'GGML_CPU_UNARY_ROUND_AVX512', 'GGML_IQK_FA_SINGLE_PASS_VERIFY', 'GGML_CPU_RMS_ROPE_FUSE',
        'GGML_CPU_MAMBA2_SCAN_SHARD', 'GGML_CPU_MAMBA2_STATE_FWD'), '1'),
    'LLAMA_GRAPH_CACHE_SLOTS': '4',
    **dict.fromkeys((
        'GGML_CPU_MOE_SIGMOID_ROUTER_FUSE', 'GGML_CPU_ROPE_SET_ROWS_FUSE',
        'GGML_CPU_DS41_MLA_STORE_FUSE', 'GGML_CPU_MOE_WSUM_RESIDUAL_FUSE',
        'GGML_CPU_CLAMP_LRELU_AVX512', 'GGML_CPU_CONV_DW_AVX512', 'LLAMA_SAMPLER_FAST_GREEDY',
        'LLAMA_KV_KSHIFT_FAST'), '1'),
}
ARM = 'super120_all'


def make_env(base, enabled):
    env = ab_env(base, 'super100_all' if enabled else 'baseline_off', False)
    env.update(dict.fromkeys(set(SUPER120_FLAGS) | set(W40_FLAGS), '0'))
    if enabled:
        env.update(SUPER120_FLAGS)
    env.update(CONTROLS)
    return env


def command(server, model, port, kv_type):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', server,
            '-m', model, '-t', '48', '-ngl', '0', '-fa', 'on', '-c', '4096',
            '-np', '1', '--host', '127.0.0.1', '--port', str(port), '--temp', '0',
            '--seed', '42', '--no-warmup', '-ctk', kv_type, '-ctv', kv_type]


def arms():
    return (('baseline', SERVER, False), (ARM, SERVER, True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-type', choices=('q8_0', 'f16'), default='q8_0')
    parser.add_argument('--port', type=int, default=18490)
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
    receipt = {'chain': 29, 'dry_run': args.dry_run, 'prompts': args.prompts,
               'kv_type': args.kv_type, 'n_predict': args.n_predict, 'port': args.port,
               'baseline': 'env_off', 'max_logprob_diff': args.max_logprob_diff,
               'models': {}, 'skipped_models': {}}
    keys = sorted(ENV_KEYS | set(W40_FLAGS) | set(SUPER120_FLAGS) | set(CONTROLS))
    try:
        check_binary(SERVER)
        if not args.dry_run and not Path(SERVER).is_file():
            raise ValueError(f'missing file: {SERVER}')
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
                env = make_env(os.environ, enabled)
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
