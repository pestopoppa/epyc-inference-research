#!/usr/bin/env python3
"""Chain #43: 48-thread Super-240 (5-model + DS41F spec-verify, 11-flag Super-240 delta over Super-230) ablation and speculative parity harness."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cpu_v12_super140_ab as s140
import cpu_v12_super230_ab as s230
from cpu_v12_wave22_24_ab import bench_cmd, check_binary, compare, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec
from cpu_v12_super_server_safe import bench_skip_reason, harden_server_cmd

SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-super240-20261204/build-s240-exp/bin/llama-server'
BINARY = '/mnt/raid0/llm/llama-worktrees/cpu-v12-super240-20261204/build-s240-exp/bin/llama-bench'
MODELS = s140.MODELS
DEFAULT_PORT = 18495
PORT_BAND = s140.PORT_BAND
GRAPH_CACHE = s140.GRAPH_CACHE
# Super-230 stack: all Super-230 flags (always on in candidate arms).
S230_STACK = s230.NEW_FLAGS
# Super-240 flags (11), all enabled on the candidate arm.
S240_FLAGS = (
    'GGML_CPU_RMS_NORM_FANOUT_FUSE',
    'GGML_IQK_MOE_DESC_QUANT_OPT',
    'LLAMA_W72_SPEC_TREE_FAST',
    'LLAMA_W74_DS41_COMP_FUSE',
    'GGML_CPU_W76_FUSIONS',
    'GGML_IQK_W78_R16U_FUSED_CONVERT',
    'LLAMA_W77_LORA_B64_FAST',
    'GGML_CPU_W76_TAIL_OPS',
    'GGML_CPU_W73_KQUANT_FIT_SIMD',
    'GGML_IQK_W79_VERIFY_FUSED_OPT',
    'LLAMA_W80_SPEC_SERVER_FAST',
)
DELTA_FLAGS = tuple(f for f in S240_FLAGS if f not in S230_STACK)
NEW_FLAGS = tuple(dict.fromkeys((*S230_STACK, *S240_FLAGS)))
ENV_KEYS = s230.ENV_KEYS | set(NEW_FLAGS)
GROUPS = {'super240_delta': DELTA_FLAGS}
# super230_core = Super-230 stack only; super240_all = Super-230 stack + all Super-240 flags.
ARMS = ('baseline_off', 'super240_all', 'super230_core')
BASELINE = 'baseline_off'
SPEC_ARMS = ARMS
SUITE = s140.SUITE


def _on(env, flags):
    env.update({k: '4' if k == GRAPH_CACHE else '1' for k in flags})


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = s230.make_env(base, BASELINE if arm == BASELINE else 'super230_all')
    env.update({k: '0' for k in NEW_FLAGS})
    env['HIP_VISIBLE_DEVICES'] = '-1'
    if arm != BASELINE:
        _on(env, S230_STACK)
        if arm == 'super240_all':
            _on(env, S240_FLAGS)
    return env


def spec_cmd(threads_draft, kv, draft_max, port=DEFAULT_PORT, nodes="2,3"):
    return harden_server_cmd(['numactl', '--physcpubind=48-95', f'--interleave={nodes}', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', str(port), '--no-warmup',
            '--spec-draft-n-max', str(draft_max), '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv])


def spec_check(args, checkpoint=None):
    result = {'dry_run': args.dry_run, 'draft_max': [2, 3, 4], 'n_ctx': 4096,
              'n_predict': 128, 'reps': args.trials, 'prompts': PROMPTS, 'cases': {}}
    if checkpoint:
        checkpoint(result)
    for kv in args.kv_types:
        for draft_max in (2, 3, 4):
            case = {'kv_type': kv, 'draft_max': draft_max, 'arms': {}}
            result['cases'][f'{kv}:{draft_max}'] = case
            for arm in (a for a in args.arms if a in SPEC_ARMS):
                env = make_env(os.environ, arm)
                item = {'command': spec_cmd(args.threads_draft, kv, draft_max, args.port, args.nodes),
                        'env': {k: env[k] for k in sorted(ENV_KEYS)}}
                case['arms'][arm] = item
                if args.dry_run:
                    continue
                try:
                    with tempfile.TemporaryFile(mode='w+t') as log:
                        proc = subprocess.Popen(item['command'], env=env, stdout=log, stderr=log)
                        try:
                            wait_health(args.port, proc, log)
                            item['samples'] = [extract(completion(args.port, p, 128))
                                               for _ in range(args.trials) for p in PROMPTS]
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
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
                    item['error'] = f'{type(exc).__name__}: {exc}'
                if checkpoint:
                    checkpoint(result)
            if not args.dry_run:
                baseline = case['arms'].get(BASELINE, {}).get('samples')
                case['comparisons'] = {arm: compare_spec(baseline, item['samples'])
                                       for arm, item in case['arms'].items()
                                       if baseline is not None and 'samples' in item}
            if checkpoint:
                checkpoint(result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('q8_0', 'f16'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--spec-check', action='store_true')
    parser.add_argument('--nodes', choices=('2,3', '1,2,3'), default='2,3')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT)
    parser.add_argument('--threads-draft', '--td', type=int, default=12)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not PORT_BAND[0] <= args.port <= PORT_BAND[1]:
        parser.error(f'port must be in S2 band {PORT_BAND[0]}..{PORT_BAND[1]}')
    if not 0 < args.trials < 10**11 or not 0 < args.threads_draft <= 48:
        parser.error('trials must be positive and draft threads must be in 1..48')
    if any(not 0 <= d < 10**11 for d in args.depths):
        parser.error('depths must be nonnegative and below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if BASELINE not in args.arms:
        parser.error(f'--arms must include {BASELINE}')
    return args


def write_checkpoint(path, receipt):
    if path is None:
        return
    data = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    try:
        check_binary(BINARY)
        if args.spec_check:
            check_binary(SERVER)
        for path, needed in ((BINARY, True), (SERVER, args.spec_check)):
            if needed and not args.dry_run and not Path(path).is_file():
                raise ValueError(f'missing file: {path}')
        receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   'binary': BINARY, 'server': SERVER, 'trials': args.trials,
                   'dry_run': args.dry_run, 'live_runs_allowed': True,
                   'threads': 48, 'cores': '48-95', 'nodes': args.nodes,
                   'hip_visible_devices': '-1',
                   'harness': 'super240_ab', 'chain': 43, 'port': args.port,
                   'parity': 'throughput; spec-check token parity vs baseline_off', 'cases': {},
                   'skipped_models': {}}
        for name in args.models:
            model = MODELS[name][0]
            if not args.dry_run and not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                write_checkpoint(args.out, receipt)
                continue
            for kv in args.kv_types:
                for depth in args.depths:
                    case = {'model': name, 'model_path': model, 'kv_type': kv,
                            'depth': depth, 'arms': {}}
                    receipt['cases'][f'{name}:{kv}:{depth}'] = case
                    skip = bench_skip_reason(name, depth)
                    if skip:
                        case['skipped'] = skip
                        write_checkpoint(args.out, receipt)
                        continue
                    cmd = bench_cmd(BINARY, model, SUITE, args.trials, kv, depth)
                    cmd = [f'--interleave={args.nodes}' if x.startswith('--interleave=') else x for x in cmd]
                    for arm in args.arms:
                        env = make_env(os.environ, arm)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                item['error'] = f'rc={run.returncode}: {run.stderr[-4000:]}'
                                case['failed'] = arm
                                break
                            item['throughput_tps'] = parse_bench(run.stdout, SUITE, depth)
                    if not args.dry_run and 'failed' not in case:
                        baseline = case['arms'][BASELINE]['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
                    write_checkpoint(args.out, receipt)
        if args.spec_check:
            missing = [p for p in (MODELS['ds41f'][0], DRAFT) if not Path(p).is_file()]
            if missing and not args.dry_run:
                receipt['spec_check'] = {'skipped': True, 'reason': 'missing model files', 'paths': missing}
            else:
                receipt['spec_check'] = spec_check(args, lambda result: (receipt.update(spec_check=result),
                                                                   write_checkpoint(args.out, receipt)))
        receipt['failed_cases'] = sorted(k for k, c in receipt['cases'].items() if 'failed' in c)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            write_checkpoint(args.out, receipt)
        print(output, end='')
        if receipt['failed_cases']:
            print(f"error: llama-bench failed for cases: {receipt['failed_cases']}", file=sys.stderr)
            return 4
        if args.spec_check and not args.dry_run and not receipt['spec_check'].get('skipped'):
            if any('error' in item for case in receipt['spec_check']['cases'].values()
                   for item in case['arms'].values()):
                return 4
            if not all(c['token_parity'] for case in receipt['spec_check']['cases'].values()
                       for c in case['comparisons'].values()):
                return 3
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
