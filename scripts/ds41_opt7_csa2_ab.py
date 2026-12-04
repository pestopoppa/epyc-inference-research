#!/usr/bin/env python3
"""Experimental OPT-7 A/B at depth 32768; dry-run prints commands only.

This targeted two-node experiment is not the canonical throughput recipe.
Run only when CPUs 48-95 are available; region-lock enforces exclusion.
"""

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path('/mnt/raid0/llm/llama-worktrees/cpu-v12-opt7-csa2-skipmask-20261204')
BENCH = ROOT / 'build-opt7-exp/bin/llama-bench'
MODEL = ('/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/'
         'DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf')
LOCK = '/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--bench', default=str(BENCH))
    p.add_argument('--model', default=MODEL)
    p.add_argument('--depth', type=int, default=32768)
    p.add_argument('--prompt', type=int, default=512)
    p.add_argument('--gen', type=int, default=128)
    p.add_argument('--trials', type=int, default=4)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if min(a.depth, a.prompt, a.gen, a.trials) <= 0:
        p.error('depth, prompt, gen and trials must be positive')
    if not a.dry_run:
        for path in (a.bench, a.model, LOCK):
            if not Path(path).is_file():
                p.error(f'missing file: {path}')
    samples = {str(arm): {'pp': [], 'tg': []} for arm in (0, 1)}
    for trial in range(a.trials):
        for arm in (trial % 2, 1 - trial % 2):
            env = dict(os.environ, HIP_VISIBLE_DEVICES='-1',
                       GGML_CPU_FA_KV_SPLIT64='1', GGML_CPU_FA_SKIP_MASKED_BLOCKS=str(arm))
            cmd = [LOCK, 'run', '--cpu-list', '48-95', '--role', 'bench-canonical',
                   '--tag', 'opt7-csa2', '--', 'numactl', '--physcpubind=48-95',
                   '--interleave=2,3', a.bench, '-m', a.model, '-t', '48', '-p',
                   str(a.prompt), '-n', str(a.gen), '-d', str(a.depth), '-r', '1',
                   '-mmp', '0', '-ngl', '0', '-fa', 'on', '-o', 'json']
            print(f"# trial={trial + 1} arm={arm}", flush=True)
            print('+', ' '.join(f'{k}={env[k]}' for k in (
                'HIP_VISIBLE_DEVICES', 'GGML_CPU_FA_KV_SPLIT64',
                'GGML_CPU_FA_SKIP_MASKED_BLOCKS')), shlex.join(cmd), flush=True)
            if a.dry_run:
                continue
            result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if result.returncode:
                sys.exit(f'arm {arm} failed ({result.returncode}):\n{result.stderr[-4000:]}')
            rows = json.loads(result.stdout)
            for metric, field in (('pp', 'n_prompt'), ('tg', 'n_gen')):
                matches = [row for row in rows if row[field] > 0 and row['n_depth'] == a.depth]
                if len(matches) != 1:
                    sys.exit(f'expected one {metric} result at depth {a.depth}, got {len(matches)}')
                samples[str(arm)][metric].append(float(matches[0]['avg_ts']))
    if not a.dry_run:
        summary = {}
        for metric in ('pp', 'tg'):
            base = statistics.median(samples['0'][metric])
            opt = statistics.median(samples['1'][metric])
            summary[metric] = {'baseline_median': base, 'enabled_median': opt,
                               'delta_pct': 100 * (opt / base - 1)}
        receipt = json.dumps({'args': {**vars(a), 'out': str(a.out) if a.out else None},
                              'samples': samples, 'summary': summary}, indent=2)
        print(receipt)
        if a.out:
            a.out.write_text(receipt + '\n')


if __name__ == '__main__':
    main()
