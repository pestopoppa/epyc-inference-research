#!/usr/bin/env python3
"""Verify 48-thread greedy token and top-1 logprob parity with Super-64 on five model-zoo models."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from cpu_v12_super60_ab import MODELS, SERVER, SUPER53_ENV
from cpu_v12_wave22_24_ab import ENV_KEYS
from ds41_super_flagship_parity import check_binary, completion, extract, wait_health

PROMPTS = (
    'Write a Python function that returns the first n prime numbers.',
    'Solve 3x + 7 = 28 and explain each step.',
    'Describe a quiet morning in a forest in three sentences.',
)
CONTROLS = {'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'GGML_CPU_PROF', 'GGML_IQK', 'GGML_IQK_IQ4_NL'}
EXTRA_FLAGS = {
    'GGML_IQK_MMID_PREFILL_SLAB', 'GGML_CPU_RMS_NORM_ZMM',
    'GGML_IQK_IQ2XXS_REPACK', 'GGML_IQK_Q4_0_R16U', 'LLAMA_KV_SEQ_RM_FAST',
    'GGML_IQK_FA_V_REG_TILE', 'LLAMA_SAMPLER_AVX512_SOFTMAX',
    'LLAMA_SPEC_VERIFY_LAZY_MAP', 'GGML_IQK_CONVERT_Q8K_ZMM',
    'GGML_CPU_GET_ROWS_Q_AVX512', 'GGML_CPU_GET_ROWS_IQ_AVX512',
    'GGML_CPU_SSM_CONV_TREE_AVX512',
}
FLAGS = (ENV_KEYS | set(SUPER53_ENV) | EXTRA_FLAGS) - CONTROLS


def make_env(base, enabled):
    env = dict(base)
    env.update({key: '1' if enabled else '0' for key in FLAGS})
    env.update(GGML_IQK='1', GGML_IQK_IQ4_NL='1',
               HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48',
               GGML_CPU_PROF='0')
    return env


def command(model, port, kv_type):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', model, '-t', '48', '-ngl', '0', '-fa', 'on', '-c', '4096',
            '-np', '1', '--host', '127.0.0.1', '--port', str(port), '--temp', '0',
            '--seed', '42', '--no-warmup', '-ctk', kv_type, '-ctv', kv_type]


def compare(baseline, super_all, threshold):
    if not baseline or len(baseline) != len(super_all):
        raise ValueError('arms must have the same nonzero number of outputs')
    cases = []
    for left, right in zip(baseline, super_all):
        a, b = left['tokens'], right['tokens']
        la, lb = left['top1_logprobs'], right['top1_logprobs']
        if not a or not b or len(a) != len(la) or len(b) != len(lb):
            raise ValueError('each token must have a top-1 logprob')
        if not all(math.isfinite(x) for x in (*la, *lb)):
            raise ValueError('non-finite logprob')
        total = max(len(a), len(b))
        matched = sum(x == y for x, y in zip(a, b))
        first = next((i for i in range(total)
                      if i >= min(len(a), len(b)) or a[i] != b[i]), None)
        diff = max((abs(x - y) for x, y in zip(la, lb)), default=0.0)
        cases.append({'matched_tokens': matched, 'total_tokens': total,
                      'first_divergence_index': first, 'max_abs_logprob_diff': diff})
    matched = sum(c['matched_tokens'] for c in cases)
    total = sum(c['total_tokens'] for c in cases)
    diff = max(c['max_abs_logprob_diff'] for c in cases)
    return {'matched_tokens': matched, 'total_tokens': total, 'match_rate': matched / total,
            'first_divergence': next(({'output_index': i, 'token_index': c['first_divergence_index']}
                                      for i, c in enumerate(cases)
                                      if c['first_divergence_index'] is not None), None),
            'max_abs_logprob_diff': diff, 'prompts': cases,
            'verdict': 'PASS' if matched == total and diff <= threshold else 'FAIL'}


def run_arm(cmd, env, port, prompts, n_predict):
    with tempfile.TemporaryFile(mode='w+t') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            wait_health(port, proc, log)
            return [extract(completion(port, prompt, n_predict)) for prompt in prompts]
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-type', choices=('q8_0', 'f16'), default='q8_0')
    parser.add_argument('--port', type=int, default=18440)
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
    receipt = {'dry_run': args.dry_run, 'prompts': args.prompts, 'kv_type': args.kv_type,
               'n_predict': args.n_predict, 'max_logprob_diff': args.max_logprob_diff,
               'models': {}, 'skipped_models': {}}
    try:
        check_binary(SERVER)
        if not args.dry_run and not Path(SERVER).is_file():
            raise ValueError(f'missing file: {SERVER}')
        all_left, all_right = [], []
        for name in args.models:
            if not args.dry_run and not Path(MODELS[name][0]).is_file():
                receipt['skipped_models'][name] = {'path': MODELS[name][0],
                                                   'reason': 'model file missing'}
                continue
            cmd = command(MODELS[name][0], args.port, args.kv_type)
            case = {'model_path': MODELS[name][0], 'arms': {}}
            receipt['models'][name] = case
            outputs = []
            for arm, enabled in (('baseline', False), ('super64_all', True)):
                env = make_env(os.environ, enabled)
                item = {'command': cmd, 'env': {k: env[k] for k in sorted(FLAGS | CONTROLS)}}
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
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        return 3 if receipt.get('comparison', {}).get('verdict') == 'FAIL' else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
