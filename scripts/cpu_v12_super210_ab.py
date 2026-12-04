#!/usr/bin/env python3
"""Chain #38: 48-thread Super-210 (5-model + DS41F spec-verify, Wave 59-70 delta over Super-165) ablation and speculative parity harness."""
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
import cpu_v12_super165_ab as s165
from cpu_v12_wave22_24_ab import bench_cmd, check_binary, compare, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec
from cpu_v12_super_server_safe import bench_skip_reason, harden_server_cmd

SERVER = s140.SERVER
BINARY = s140.BINARY
MODELS = s140.MODELS
DEFAULT_PORT = 18487
PORT_BAND = s140.PORT_BAND
GRAPH_CACHE = s140.GRAPH_CACHE
# Super-165 stack: every Super-155 + Super-165 flag (always on in candidate arms).
S165_STACK = s165.NEW_FLAGS
# Super-210 audited-CLEAN flags (Waves 59-70), all enabled on the candidate arm.
S210_FLAGS = tuple(dict.fromkeys((
    'GGML_CPU_GRAPH_DISPATCH_PLAN',
    'GGML_CPU_GRAPH_SETUP_FUSE',
    'LLAMA_KV_FAST_MASK_BUILD',
    'LLAMA_SERVER_FAST_STREAM_SCAN',
    'GGML_CPU_NUMA_PIN_ONCE',
    'LLAMA_SAMPLER_FAST_FILTER',
    'GGML_CPU_MOE_SOFTMAX_TOPK_FUSE',
    'GGML_CPU_REPACK_Q8_ZMM_4ROW',
    'GGML_CPU_Q8H_BATCH_SCALE',
    'GGML_CPU_MMID_DOWN_WSUM_FUSE',
    'GGML_CPU_GLU_AVX512',
    'LLAMA_GRAMMAR_FAST_APPLY',
    'LLAMA_GRAMMAR_CACHE_UTF8',
    'GGML_IQK_R4_VERIFY_ZMM',
    'LLAMA_VERIFY_BORROW_HOST_LOGITS',
    'GGML_IQK_IQ4XS_R8_ZMM',
    'GGML_CPU_F16_ACTIVATION_ZMM',
    'GGML_CPU_SUM_ROWS_MEAN_AVX512',
    'GGML_CPU_ROUTER_SMALLN_AVX512',
    'GGML_CPU_NORM_SOFTMAX_BACK_AVX512',
    'LLAMA_GRAMMAR_PREFIX_TRIE',
    'GGML_CPU_CONV2D_DW_POOL2D_AVX512',
    'GGML_CPU_BINARY_BCAST_AVX512',
    'LLAMA_RS_STABLE_HEAD',
    'LLAMA_RECURRENT_CKPT_MT',
    'LLAMA_BATCH_LAZY_CLEAR',
    'GGML_GALLOC_SPARSE_RESET',
    'GGML_CPU_SOFTMAX_SHARD_3D',
    'GGML_CPU_SGEMM_STATIC_JOBS',
    'GGML_CPU_RMS_PAD_PARTIALS',
    'GGML_CPU_ROUTER_CACHELINE_OWN',
    'LLAMA_SPEC_CLAMP_DRAFT_RS',
    'GGML_CPU_PAD_DIAGMASK_AVX512',
    'LLAMA_KV_SINGLE_UBATCH_PLAN',
    'GGML_IQK_Q41_Q51_ZMM_ROWS',
    'LLAMA_KV_FIND_SLOT_BITMAP',
    'LLAMA_GEMMA4_SHARED_NORM',
    'GGML_CPU_LOGIT_SOFTCAP_FUSE',
    'GGML_IQK_IQ3XXS_VBMI_NY8',
    'GGML_CPU_W63_Q40_IQ4NL_GEMM_ZMM',
    'GGML_CPU_W63_Q40_Q80_Q81_ZMM',
    'GGML_CPU_W63_TQ_VNNI',
    'GGML_CPU_POST_SILU_CLAMP_GLU_FUSE',
    'GGML_CPU_W63_Q80_NRC2_ZMM',
    'LLAMA_W64_DENSE_PENALTY_COUNTS',
    'GGML_CPU_SIGMOID_MUL_STRIDED_AVX512',
    'GGML_CPU_W66_VEC_FA_PACK',
    )))
DELTA_FLAGS = tuple(f for f in S210_FLAGS if f not in S165_STACK)
NEW_FLAGS = tuple(dict.fromkeys((*S165_STACK, *S210_FLAGS)))
ENV_KEYS = s165.ENV_KEYS | set(NEW_FLAGS)
GROUPS = {'super210_delta': DELTA_FLAGS}
# super165_core = Super-165 stack only; super210_all = Super-165 stack + all Super-210 flags.
ARMS = ('baseline_off', 'super210_all', 'super165_core')
BASELINE = 'baseline_off'
SPEC_ARMS = ARMS
SUITE = s140.SUITE


def _on(env, flags):
    env.update({k: '4' if k == GRAPH_CACHE else '1' for k in flags})


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = s165.make_env(base, BASELINE if arm == BASELINE else 'super165_all')
    env.update({k: '0' for k in NEW_FLAGS})
    env['HIP_VISIBLE_DEVICES'] = '-1'
    if arm != BASELINE:
        _on(env, S165_STACK)
        if arm == 'super210_all':
            _on(env, S210_FLAGS)
    return env


def spec_cmd(threads_draft, kv, draft_max, port=DEFAULT_PORT):
    return harden_server_cmd(['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', str(port), '--no-warmup',
            '--spec-draft-n-max', str(draft_max), '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv])


def spec_check(args):
    result = {'dry_run': args.dry_run, 'draft_max': [2, 3, 4], 'n_ctx': 4096,
              'n_predict': 128, 'reps': args.trials, 'prompts': PROMPTS, 'cases': {}}
    for kv in args.kv_types:
        for draft_max in (2, 3, 4):
            case = {'kv_type': kv, 'draft_max': draft_max, 'arms': {}}
            result['cases'][f'{kv}:{draft_max}'] = case
            for arm in (a for a in args.arms if a in SPEC_ARMS):
                env = make_env(os.environ, arm)
                item = {'command': spec_cmd(args.threads_draft, kv, draft_max, args.port),
                        'env': {k: env[k] for k in sorted(ENV_KEYS)}}
                case['arms'][arm] = item
                if args.dry_run:
                    continue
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
            if not args.dry_run:
                baseline = case['arms'][BASELINE]['samples']
                case['comparisons'] = {arm: compare_spec(baseline, item['samples'])
                                       for arm, item in case['arms'].items()}
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('q8_0', 'f16'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--spec-check', action='store_true')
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
                   'threads': 48, 'cores': '48-95', 'nodes': '2,3',
                   'hip_visible_devices': '-1',
                   'harness': 'super210_ab', 'chain': 38, 'port': args.port,
                   'parity': 'throughput; spec-check token parity vs baseline_off', 'cases': {},
                   'skipped_models': {}}
        for name in args.models:
            model = MODELS[name][0]
            if not args.dry_run and not Path(model).is_file():
                receipt['skipped_models'][name] = {'path': model, 'reason': 'model file missing'}
                continue
            for kv in args.kv_types:
                for depth in args.depths:
                    case = {'model': name, 'model_path': model, 'kv_type': kv,
                            'depth': depth, 'arms': {}}
                    receipt['cases'][f'{name}:{kv}:{depth}'] = case
                    skip = bench_skip_reason(name, depth)
                    if skip:
                        case['skipped'] = skip
                        continue
                    cmd = bench_cmd(BINARY, model, SUITE, args.trials, kv, depth)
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
        if args.spec_check:
            missing = [p for p in (MODELS['ds41f'][0], DRAFT) if not Path(p).is_file()]
            if missing and not args.dry_run:
                receipt['spec_check'] = {'skipped': True, 'reason': 'missing model files', 'paths': missing}
            else:
                receipt['spec_check'] = spec_check(args)
        receipt['failed_cases'] = sorted(k for k, c in receipt['cases'].items() if 'failed' in c)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
        if receipt['failed_cases']:
            print(f"error: llama-bench failed for cases: {receipt['failed_cases']}", file=sys.stderr)
            return 4
        if args.spec_check and not args.dry_run and not receipt['spec_check'].get('skipped'):
            if not all(c['token_parity'] for case in receipt['spec_check']['cases'].values()
                       for c in case['comparisons'].values()):
                return 3
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
