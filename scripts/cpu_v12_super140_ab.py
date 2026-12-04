#!/usr/bin/env python3
"""Chain #32: 48-thread Super-140+ (Super-140 blockbuster delta) ablation and speculative parity harness."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cpu_v12_super100_ab as s100
from cpu_v12_wave22_24_ab import bench_cmd, check_binary, compare, parse_bench
from ds41_spec_verify_48t_ab import DRAFT, PROMPTS, completion, extract, log_acceptance, wait_health
from ds41_spec_verify_48t_ab import compare as compare_spec

SERVER = '/mnt/raid0/llm/llama-worktrees/cpu-v12-wave13-super-20261204/build-w13-exp/bin/llama-server'
BINARY = str(Path(SERVER).with_name('llama-bench'))
MODELS = s100.MODELS
DEFAULT_PORT = 18496
PORT_BAND = (18400, 18499)
GRAPH_CACHE = 'LLAMA_GRAPH_CACHE_SLOTS'
ZOO_FLAGS = s100.BASE_FLAGS
# Verified Super-113 core (OPT-142..166 subset with known env switches).
CORE_FLAGS = ('LLAMA_SAMPLER_FAST_TOPK', 'GGML_CPU_ARGSORT_AVX512',
              'GGML_CPU_FP16_BF16_ROW_AVX512', *ZOO_FLAGS,
              'GGML_CPU_SINCOS_AVX512',  # OPT-142
              'GGML_CPU_QUANT_REF2_AVX512',  # OPT-143
              'GGML_CPU_ROPE_VISION_AVX512',  # OPT-144
              'GGML_CPU_DEQUANT_IQ_ZOO_AVX512',  # OPT-152
              'GGML_CPU_BINARY_OPS_AVX512',  # OPT-154
              'GGML_CPU_DIAG_MASK_PAD_AVX512',  # OPT-156
              'GGML_CPU_UNARY_EXP_AVX512',  # OPT-161
              'GGML_CPU_UNARY_ROUND_AVX512')  # OPT-166
S121_FLAGS = ('GGML_CPU_RMS_ROPE_FUSE', GRAPH_CACHE, 'GGML_CPU_ROPE_SET_ROWS_FUSE',
              'GGML_CPU_MOE_WSUM_RESIDUAL_FUSE', 'GGML_CPU_CLAMP_LRELU_AVX512',
              'GGML_CPU_CONV_DW_AVX512', 'LLAMA_KV_KSHIFT_FAST')
S131_FLAGS = ('GGML_CPU_MAMBA2_SCAN_SHARD', 'GGML_CPU_MAMBA2_STATE_FWD',
              'GGML_CPU_MOE_SIGMOID_ROUTER_FUSE', 'GGML_CPU_DS41_MLA_STORE_FUSE',
              'LLAMA_SERVER_BATCH_STREAM_TOKENS', 'GGML_CPU_POOL1D_TSTEP_AVX512',
              'GGML_CPU_XENT_WIN_AVX512', 'GGML_CPU_WKV6_GLA_COLBLOCK_AVX512',
              'GGML_CPU_FA_K_4ROW_AVX512', 'GGML_CPU_OPT_BACK_AVX512')
# Super-140+ blockbuster wave (OPT-73..215).
S140_FLAGS = ('GGML_IQK_FA_SINGLE_PASS_VERIFY',  # OPT-73
              'LLAMA_SAMPLER_FAST_GREEDY',  # OPT-170
              'GGML_CPU_RWKV7_REG_TILE_AVX512',  # OPT-182
              'GGML_CPU_REPACK_Q5K_Q6K_AVX512',  # OPT-187
              'GGML_CPU_VEC_DOT_IQ4XS_Q2K_AVX512',  # OPT-188
              'GGML_CPU_REPACK_MXFP4_AVX512',  # OPT-189
              'GGML_IQK_FP4_VNNI_BIAS_SEED',  # OPT-190
              'GGML_CPU_CONV_TRANSPOSE_2D_GEMM',  # OPT-199
              'LLAMA_RECURRENT_FAST_CHECKPOINT',  # OPT-203
              'GGML_CPU_GDN_GATED_RMSNORM_FUSE',  # OPT-204
              'GGML_CPU_SSM_CONV_PREFILL_AVX512',  # OPT-210
              'GGML_CPU_GDN_COL_SHARD_AVX512',  # OPT-213
              'LLAMA_KV_FAST_ROLLBACK')  # OPT-215
S131_CORE = tuple(dict.fromkeys((*CORE_FLAGS, *S121_FLAGS, *S131_FLAGS)))
DELTA_FLAGS = S140_FLAGS
WAVE = {
    'super140_delta': S140_FLAGS,
    'super121_only': S121_FLAGS,
    'super131_only': S131_FLAGS,
}
NEW_FLAGS = tuple(dict.fromkeys((*S131_CORE, *S140_FLAGS)))
ENV_KEYS = s100.ENV_KEYS | set(NEW_FLAGS)
# super131_core = super140_all minus Super-140 delta (ablation arm).
ARMS = ('baseline_off', 'super140_all', 'super131_core', *WAVE)
BASELINE = 'baseline_off'
SPEC_ARMS = ARMS
SUITE = s100.SUITE


def _on(env, flags):
    env.update({k: '4' if k == GRAPH_CACHE else '1' for k in flags})


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = s100.make_env(base, 'baseline_off' if arm == BASELINE else 'super100_all')
    env.update({k: '0' for k in NEW_FLAGS})
    env['HIP_VISIBLE_DEVICES'] = '-1'
    if arm in ('super140_all', 'super131_core'):
        _on(env, S131_CORE)
        if arm == 'super140_all':
            _on(env, S140_FLAGS)
    elif arm in WAVE:
        _on(env, WAVE[arm])
    return env


def spec_cmd(threads_draft, kv, draft_max, port=DEFAULT_PORT):
    return ['numactl', '--physcpubind=48-95', '--interleave=2,3', SERVER,
            '-m', MODELS['ds41f'][0], '-md', DRAFT, '-t', '48', '-tb', '48',
            '-td', str(threads_draft), '-ngl', '0', '-fa', 'on', '-c', '4096', '-np', '1',
            '--host', '127.0.0.1', '--port', str(port), '--no-warmup',
            '--spec-draft-n-max', str(draft_max), '--spec-draft-n-min', '1', '--temp', '0',
            '--seed', '42', '-ctk', kv, '-ctv', kv]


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
                   'harness': 'super140_ab', 'chain': 32, 'port': args.port,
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
                    cmd = bench_cmd(BINARY, model, SUITE, args.trials, kv, depth)
                    for arm in args.arms:
                        env = make_env(os.environ, arm)
                        item = {'env': {k: env[k] for k in sorted(ENV_KEYS)}, 'command': cmd}
                        case['arms'][arm] = item
                        if not args.dry_run:
                            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                            if run.returncode:
                                raise RuntimeError(f'{arm} failed rc={run.returncode}: {run.stderr[-4000:]}')
                            item['throughput_tps'] = parse_bench(run.stdout, SUITE, depth)
                    if not args.dry_run:
                        baseline = case['arms'][BASELINE]['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        if args.spec_check:
            missing = [p for p in (MODELS['ds41f'][0], DRAFT) if not Path(p).is_file()]
            if missing and not args.dry_run:
                receipt['spec_check'] = {'skipped': True, 'reason': 'missing model files', 'paths': missing}
            else:
                receipt['spec_check'] = spec_check(args)
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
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
