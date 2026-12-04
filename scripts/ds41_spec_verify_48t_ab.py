#!/usr/bin/env python3
"""Paired CPU speculative verification throughput and greedy-token parity harness."""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave12-super-20261204/build-w12-exp/bin/llama-server'
MODEL = ('/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/'
         'DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf')
DRAFT = '/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf'
IQK = ('GGML_IQK', 'GGML_IQK_MXFP4', 'GGML_IQK_MXFP4_PRIV_QUANT')
W12 = ('LLAMA_DSV41_PREFILL_SPARSE_GATHER', 'GGML_CPU_TOPK_PREFILL_RADIX',
       'GGML_CPU_LIGHTNING_INDEXER_TILED', 'GGML_CPU_LIGHTNING_INDEXER_F16_TILED',
       'GGML_CPU_MQA512_K2TILE', 'GGML_CPU_MQA512_Q8_K2TILE', 'GGML_CPU_FA_KV_SPLIT64',
       'GGML_CPU_ENGRAM_AVX512', 'GGML_CPU_FWHT_AVX512', 'GGML_CPU_GDN_CONV_L2_FUSE',
       'GGML_CPU_GDN_CONV_T4', 'GGML_CPU_LID_TOPK_FUSED', 'GGML_CPU_ROPE_AVX512',
       'GGML_CPU_GET_ROWS_Q8_AVX512', 'GGML_CPU_SET_ROWS_COLSPLIT')
W13 = ('GGML_CPU_HC_PRE_NORM_FUSE', 'GGML_CPU_CSA2_SOFTPOOL', 'GGML_CPU_HC_MIXES_NORM_FUSE')
OPT6 = 'GGML_IQK_VERIFY_NOBARRIER'
ARMS = ('iqk_base', 'opt6_nobarrier', 'w12_super', 'w13_super')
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


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = dict(base)
    env.update({flag: '1' for flag in IQK})
    env.update({flag: '1' if arm in ('w12_super', 'w13_super') else '0' for flag in W12})
    env.update({flag: '1' if arm == 'w13_super' else '0' for flag in W13})
    env.update({OPT6: '0' if arm == 'iqk_base' else '1',
                'HIP_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '48'})
    return env


def server_cmd(args):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', check_binary(args.server_bin),
            '-m', args.model, '-md', args.draft_model, '-t', '48', '-tb', '48', '-td', '48',
            '-ngl', '0', '-fa', 'on', '-c', str(args.n_ctx), '-np', '1',
            '--host', '127.0.0.1', '--port', str(check_port(args.port)), '--no-warmup',
            '--spec-draft-n-max', str(args.draft_max), '--spec-draft-n-min', '1',
            '--temp', '0', '--seed', '42', '-ctk', args.kv_type, '-ctv', args.kv_type]


def log_tail(log):
    log.flush()
    log.seek(0)
    return ''.join(log.readlines()[-40:])


def wait_health(port, proc, log, timeout=1800):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'llama-server exited rc={proc.returncode}; stderr tail:\n{log_tail(log)}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise TimeoutError(f'llama-server health timeout; stderr tail:\n{log_tail(log)}')


def completion(port, prompt, n_predict):
    body = {'prompt': prompt, 'n_predict': n_predict, 'temperature': 0.0, 'seed': 42,
            'cache_prompt': False, 'return_tokens': True}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as response:
        return json.load(response)


def extract(response):
    tokens = response.get('tokens')
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int or abs(t) >= 10**11 for t in tokens):
        raise ValueError('completion did not return valid generated token IDs')
    timings = response['timings']
    tps = float(timings['predicted_per_second'])
    if not math.isfinite(tps) or tps <= 0:
        raise ValueError('invalid predicted_per_second')
    drafted, accepted = timings.get('draft_n'), timings.get('draft_n_accepted')
    if (drafted is None) != (accepted is None):
        raise ValueError('incomplete draft acceptance telemetry')
    if drafted is not None:
        if (type(drafted) is not int or type(accepted) is not int or
                not 0 <= accepted <= drafted < 10**11):
            raise ValueError('invalid draft acceptance telemetry')
    return {'tokens': tokens, 'tps': tps, 'draft_n': drafted, 'draft_n_accepted': accepted,
            'acceptance_rate': accepted / drafted if drafted else None}


def compare(base, candidate):
    if not base or len(base) != len(candidate):
        raise ValueError('arms must have the same nonzero number of samples')
    speedups = [b['tps'] / a['tps'] for a, b in zip(base, candidate)]
    parity = [a['tokens'] == b['tokens'] for a, b in zip(base, candidate)]
    return {'paired_speedup_mean': statistics.fmean(speedups), 'paired_speedups': speedups,
            'token_parity': all(parity), 'sample_token_parity': parity}


def log_acceptance(log):
    log.flush()
    log.seek(0)
    matches = re.findall(r'draft acceptance\s*=\s*[\d.]+\s*\(\s*(\d+) accepted\s*/\s*(\d+) generated\)',
                         log.read())
    counts = [(int(accepted), int(drafted)) for accepted, drafted in matches]
    if any(not 0 <= accepted <= drafted < 10**11 for accepted, drafted in counts):
        raise ValueError('invalid log acceptance telemetry')
    return [{'draft_n': drafted, 'draft_n_accepted': accepted,
             'acceptance_rate': accepted / drafted if drafted else None} for accepted, drafted in counts]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-bin', default=SERVER)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--draft-model', default=DRAFT)
    parser.add_argument('--port', type=int, default=18426)
    parser.add_argument('--draft-max', type=int, default=3)
    parser.add_argument('--kv-type', choices=('f16', 'q8_0'), default='q8_0')
    parser.add_argument('--n-ctx', type=int, default=4096)
    parser.add_argument('--n-predict', type=int, default=128)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS[:3]))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        check_binary(args.server_bin)
        check_port(args.port)
        if any(not 0 < n < 10**11 for n in (args.draft_max, args.n_ctx, args.n_predict, args.reps)):
            raise ValueError('numeric arguments must be positive and below 10**11')
        if len(set(args.arms)) != len(args.arms) or 'iqk_base' not in args.arms:
            raise ValueError('arms must be unique and include iqk_base')
        if not args.dry_run:
            for path in (args.server_bin, args.model, args.draft_model):
                if not Path(path).is_file():
                    raise ValueError(f'missing file: {path}')
    except ValueError as exc:
        parser.error(str(exc))
    cmd = server_cmd(args)
    receipt = {'dry_run': args.dry_run, 'draft_max': args.draft_max, 'n_ctx': args.n_ctx,
               'n_predict': args.n_predict, 'reps': args.reps, 'prompts': PROMPTS, 'arms': {}}
    try:
        for arm in args.arms:
            env = make_env(os.environ, arm)
            item = {'command': cmd, 'env': {k: env[k] for k in (*IQK, *W12, *W13, OPT6,
                                                                  'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS')}}
            receipt['arms'][arm] = item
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
                item['log_acceptance'] = log_acceptance(log)
            item['mean_tps'] = statistics.fmean(s['tps'] for s in item['samples'])
        if not args.dry_run:
            base = receipt['arms']['iqk_base']['samples']
            receipt['comparisons'] = {arm: compare(base, receipt['arms'][arm]['samples']) for arm in args.arms}
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        return 3 if not args.dry_run and not all(c['token_parity'] for c in receipt['comparisons'].values()) else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
