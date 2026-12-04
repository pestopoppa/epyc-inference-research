#!/usr/bin/env python3
"""Compare greedy completions with the stacked Wave 1–12 CPU flags off and on."""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave12-super-20261204/build-w12-exp/bin/llama-server'
MODEL = '/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf'
FLAGS = (
    'GGML_IQK', 'GGML_IQK_MXFP4', 'GGML_IQK_MXFP4_PRIV_QUANT',
    'LLAMA_DSV41_PREFILL_SPARSE_GATHER', 'GGML_CPU_TOPK_PREFILL_RADIX',
    'GGML_CPU_LIGHTNING_INDEXER_TILED', 'GGML_CPU_LIGHTNING_INDEXER_F16_TILED',
    'GGML_CPU_MQA512_K2TILE', 'GGML_CPU_MQA512_Q8_K2TILE',
    'GGML_CPU_FA_KV_SPLIT64', 'GGML_CPU_ENGRAM_AVX512', 'GGML_CPU_FWHT_AVX512',
    'GGML_CPU_GDN_CONV_L2_FUSE', 'GGML_CPU_GDN_CONV_T4',
    'GGML_CPU_LID_TOPK_FUSED', 'GGML_CPU_ROPE_AVX512',
    'GGML_CPU_GET_ROWS_Q8_AVX512', 'GGML_CPU_SET_ROWS_COLSPLIT',
)
PROMPTS = ('Describe a quiet morning in a forest in three sentences.',
           'Write a Python function that returns the first n prime numbers.',
           'Solve 3x + 7 = 28 and explain each step.')
FROZEN = ('v11', '/kernels/production/', 'production-consolidated', '/mnt/raid0/llm/llama.cpp/')


def check_binary(path):
    if any(marker in value for value in (str(path), str(Path(path).resolve())) for marker in FROZEN):
        raise ValueError(f'refusing frozen binary: {path}')
    return str(path)


def check_port(port):
    if not 18400 <= port <= 18499:
        raise ValueError('port must be in 18400..18499')
    return port


def parse_overrides(items):
    result = {}
    for item in items or []:
        key, sep, value = item.partition('=')
        if not sep or key not in FLAGS or value not in ('0', '1') or key in result:
            raise ValueError(f'invalid or duplicate flag override: {item}')
        result[key] = value
    return result


def make_env(base, suite, on, overrides=None):
    if suite not in ('ds41f_w12', 'qwen38_w12'):
        raise ValueError(f'unknown suite: {suite}')
    env = dict(base)
    env.update({flag: '1' if on else '0' for flag in FLAGS})
    env.update(overrides or {})
    env.update(HIP_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='48')
    return env


def server_cmd(args):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', args.server_bin,
            '-m', args.model, '-t', '48', '-ngl', '0', '-fa', 'on', '-c', str(args.n_ctx),
            '--host', '127.0.0.1', '--port', str(args.port), '--temp', '0', '--seed', '42',
            '--no-warmup', '-ctk', args.kv_type, '-ctv', args.kv_type]


def wait_health(port, proc, log, timeout=1800):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log.flush()
            log.seek(0)
            tail = ''.join(log.readlines()[-40:])
            raise RuntimeError(f'llama-server exited rc={proc.returncode}; stderr tail:\n{tail}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise TimeoutError(f'llama-server not healthy within {timeout}s')


def completion(port, prompt, n_predict):
    body = {'prompt': prompt, 'n_predict': n_predict, 'temperature': 0.0, 'seed': 42,
            'n_probs': 5, 'cache_prompt': False, 'return_tokens': True}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as response:
        return json.load(response)


def extract(response):
    tokens = response.get('tokens')
    steps = response.get('completion_probabilities')
    if not isinstance(tokens, list) or not tokens or not all(type(t) is int for t in tokens):
        raise ValueError('completion did not return generated token IDs')
    if not isinstance(steps, list) or len(steps) != len(tokens):
        raise ValueError('completion probabilities do not cover generated tokens')
    logprobs = []
    top_ids = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError('invalid completion probability step')
        # Current llama-server: 'top_logprobs' (n_probs, default) or 'top_probs'
        # (post_sampling_probs=true); legacy builds used 'probs'.
        top = next((step[k] for k in ('top_logprobs', 'top_probs', 'probs')
                    if isinstance(step.get(k), list) and step[k]), None)
        if top is None:
            if type(step.get('id')) is int and ('logprob' in step or 'prob' in step):
                top = [step]
            else:
                raise ValueError('missing top probabilities')
        best = top[0]
        token_id = best.get('id')
        if type(token_id) is not int:
            raise ValueError('top probability is missing token ID')
        if 'logprob' in best:
            value = float(best['logprob'])
        else:
            probability = float(best['prob'])
            if not 0 < probability <= 1:
                raise ValueError('invalid top probability')
            value = math.log(probability)
        if not math.isfinite(value):
            raise ValueError('invalid top logprob')
        top_ids.append(token_id)
        logprobs.append(value)
    text = response.get('content')
    if not isinstance(text, str):
        raise ValueError('completion is missing text')
    return {'tokens': tokens, 'text': text, 'top1_ids': top_ids, 'top1_logprobs': logprobs}


def compare(off, on):
    if len(off) != len(on) or not off:
        raise ValueError('arms must have the same nonzero number of prompts')
    cases = []
    matched = total = 0
    max_diff = 0.0
    for left, right in zip(off, on):
        a, b = left['tokens'], right['tokens']
        size = max(len(a), len(b))
        same = sum(x == y for x, y in zip(a, b))
        first = next((i for i in range(size) if i >= min(len(a), len(b)) or a[i] != b[i]), None)
        diffs = [abs(x - y) for x, y in zip(left['top1_logprobs'], right['top1_logprobs'])]
        diff = max(diffs, default=0.0)
        max_diff = max(max_diff, diff)
        matched += same
        total += size
        cases.append({'first_divergence_idx': first, 'exact_token_match_rate': same / size if size else 1.0,
                      'text_match': left['text'] == right['text'],
                      'top1_token_match': left['top1_ids'] == right['top1_ids'],
                      'max_top1_logprob_abs_diff': diff})
    return {'exact_token_match_rate': matched / total if total else 1.0,
            'first_divergence_idx': next((c['first_divergence_idx'] for c in cases
                                          if c['first_divergence_idx'] is not None), None),
            'max_top1_logprob_abs_diff': max_diff,
            'verdict': 'PASS' if all(c['first_divergence_idx'] is None for c in cases) else 'FAIL',
            'prompts': cases}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-bin', default=SERVER)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--port', type=int, default=18424)
    parser.add_argument('--kv-type', choices=('f16', 'q8_0'), default='q8_0')
    parser.add_argument('--n-predict', type=int, default=64)
    parser.add_argument('--n-ctx', type=int, default=4096)
    parser.add_argument('--prompts', nargs='+', default=list(PROMPTS))
    parser.add_argument('--suite', choices=('ds41f_w12', 'qwen38_w12'), default='qwen38_w12')
    parser.add_argument('--arm-off-env', nargs='*', default=[] , metavar='FLAG=0/1')
    parser.add_argument('--arm-on-env', nargs='*', default=[], metavar='FLAG=0/1')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        check_binary(args.server_bin)
        check_port(args.port)
        overrides = [parse_overrides(args.arm_off_env), parse_overrides(args.arm_on_env)]
        if not all(0 < n < 10**11 for n in (args.n_predict, args.n_ctx)):
            raise ValueError('n-predict and n-ctx must be positive and below 10**11')
        if not args.dry_run:
            for path in (args.server_bin, args.model):
                if not Path(path).is_file():
                    raise ValueError(f'missing file: {path}')
    except ValueError as exc:
        parser.error(str(exc))
    cmd = server_cmd(args)
    receipt = {'suite': args.suite, 'server_bin': args.server_bin, 'model': args.model,
               'port': args.port, 'kv_type': args.kv_type, 'n_predict': args.n_predict,
               'n_ctx': args.n_ctx, 'threads': 48, 'cores': '48-95', 'nodes': '2,3',
               'dry_run': args.dry_run, 'input_prompts': args.prompts, 'arms': {}}
    try:
        results = []
        for index, name in enumerate(('arm_off', 'arm_on')):
            env = make_env(os.environ, args.suite, bool(index), overrides[index])
            receipt['arms'][name] = {'command': cmd, 'env': {k: env[k] for k in
                                      (*FLAGS, 'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS')}}
            print(f'+ {name} {shlex.join(cmd)}', file=sys.stderr)
            if args.dry_run:
                continue
            with tempfile.TemporaryFile(mode='w+t') as log:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
                try:
                    wait_health(args.port, proc, log)
                    outputs = [extract(completion(args.port, p, args.n_predict)) for p in args.prompts]
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            receipt['arms'][name]['outputs'] = outputs
            results.append(outputs)
        if not args.dry_run:
            receipt['comparison'] = compare(*results)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        return 3 if not args.dry_run and receipt['comparison']['verdict'] == 'FAIL' else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
