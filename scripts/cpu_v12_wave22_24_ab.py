#!/usr/bin/env python3
"""CPU-only 48-thread Wave 22–24 throughput ablations against Super44."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from cpu_v12_wave20_21_ab import BINARY, ENV_KEYS as SUPER_KEYS, MODELS
from cpu_v12_wave20_21_ab import bench_cmd, check_binary, compare, parse_bench
from cpu_v12_wave20_21_ab import make_env as super_env

WAVE = {
    'opt56_engram_gate': 'GGML_CPU_DS41_ENGRAM_GATE_FUSED',
    'opt60_float_dot': 'GGML_CPU_FLOAT_MULTIROW_DOT',
    'opt63_glu_avx512': 'GGML_CPU_GLU_AVX512',
    'opt64_iq4nl_r16u': 'GGML_IQK_IQ4_NL_R16U',
    'opt65_iq3s_prefill': 'GGML_IQK_IQ3S_ZMM_PREFILL',
    'opt66_mxfp4_1pass': 'GGML_IQK_MXFP4_FUSED_1PASS',
    'opt67_q6k_zmm': 'GGML_IQK_Q6_K_ZMM_PREFILL',
}
IQ4_NL = 'GGML_IQK_IQ4_NL'
ARMS = ('super44_base', *WAVE, 'super51_all')
ENV_KEYS = SUPER_KEYS | set(WAVE.values()) | {IQ4_NL}
SUITE = {'prompts': (512,), 'generation': 64}


def make_env(base, arm):
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    env = super_env(base, 'super44_all')
    env[IQ4_NL] = '1'
    env.update({flag: '0' for flag in WAVE.values()})
    enabled = WAVE.values() if arm == 'super51_all' else (WAVE[arm],) if arm in WAVE else ()
    env.update({flag: '1' for flag in enabled})
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--kv-types', nargs='+', choices=('q8_0', 'f16'), default=['f16', 'q8_0'])
    parser.add_argument('--depths', nargs='+', type=int, default=[0, 8192, 16384])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.trials < 10**11:
        parser.error('trials must be positive and below 1e11')
    if any(not 0 <= d < 10**11 for d in args.depths):
        parser.error('depths must be nonnegative and below 1e11')
    for field in ('models', 'kv_types', 'depths', 'arms'):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'{field} must be unique')
    if 'super44_base' not in args.arms:
        parser.error('--arms must include super44_base')
    try:
        check_binary(BINARY)
        if not args.dry_run:
            paths = [BINARY, *(MODELS[name][0] for name in args.models)]
            for path in paths:
                if not Path(path).is_file():
                    raise ValueError(f'missing file: {path}')
        receipt = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   'binary': BINARY, 'trials': args.trials, 'dry_run': args.dry_run,
                   'threads': 48, 'cores': '48-95', 'nodes': '2,3',
                   'parity': 'throughput only; output correctness not checked', 'cases': {}}
        for name in args.models:
            model = MODELS[name][0]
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
                        baseline = case['arms']['super44_base']['throughput_tps']
                        case['comparison'] = {arm: compare(baseline, item['throughput_tps'])
                                              for arm, item in case['arms'].items()}
        output = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(output)
        print(output, end='')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
