#!/usr/bin/env python3
"""Keep gate v2 (AK-KEEPGATE-NUMERIC-CLASS-AND-CANARIES-1): P8 plus 91 K14 canaries, with a numeric class per HIP op leg.

PASS needs: P8 PASS; a clean K14 pass with every case present, passing, armed (guard / NaN poison) and none skipped;
every seeded fault caught on every case it targets; each pass within --budget seconds.
Needs a test-backend-ops built with new_canaries_v2.diff. Standard library only.
"""
import argparse
import collections
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

CASES = 91
FAULT_TARGETS = {'zeros': CASES, 'constant': CASES, 'eps': CASES, 'swap': CASES, 'race': 17, 'redzone': 9}
NEW_PROBES = {'num_splits1_nan_poison': 6, 'red_zone': 9, 'offset_2g': 1, 'bf16_reduct_order': 5, 'ftz_envelope': 2}
ROW = re.compile(r'K14_CANARY (.*?) shape=([^\n]*)')

# (class, gate coverage, basis). Classes of files without a gate case come from reading kernel keywords, not from a test.
CLASS_TABLE = {
    'CONCAT': ('INT-EXACT', 'gate', 'element copy'),
    'ARGSORT': ('INT-EXACT', 'gate', 'integer order, unique keys'),
    'TOP_K': ('INT-EXACT', 'gate', 'integer set per row'),
    'MOE_WEIGHTED_REDUCTION': ('FMA-CHAIN', 'gate', 'serial f32 multiply-add'),
    'QSA_SPARSE_ATTN': ('FMA-CHAIN', 'gate', 'f32 multiply-add over atomically ordered cells'),
    'FLASH_ATTN_EXT': ('FTZ-MULADD', 'gate', 'f16 MFMA operands'),
    'SOFT_MAX': ('TRANSCENDENTAL', 'gate', 'expf'),
    'TOPK_MOE': ('TRANSCENDENTAL', 'gate', 'softmax weights (ids are INT-EXACT)'),
    'MUL_MAT[BF16]': ('FTZ-MULADD', 'k14 bf16_reduct_order', 'bf16 MFMA; bf16 vs bf16_1k is compile-time CDNA1 vs CDNA2 on gfx90a'),
    'hc-fuse.cu': ('TRANSCENDENTAL', 'no gate case', 'expf in sigmoid/silu'),
    'qwen4-hc-fuse.cu': ('TRANSCENDENTAL', 'no gate case', 'expf, rsqrtf'),
    'qwen4-hc-batch-w31c.cuh': ('TRANSCENDENTAL', 'no gate case', 'rsqrtf, sigmoid, silu'),
    'qwen4-wave2b.cuh': ('TRANSCENDENTAL', 'no gate case', 'fmaf chain ending in sigmoid'),
    'qsa-score-fuse.cuh': ('FMA-CHAIN', 'no gate case', 'f32 dot, relu, sum; no MFMA or libm call found'),
    'ssm-conv.cu': ('TRANSCENDENTAL', 'no gate case', 'silu legs; the plain convolution leg is FMA-CHAIN'),
    'rope.cu': ('TRANSCENDENTAL', 'no gate case', 'sinf, cosf, powf'),
    'convert.cu': ('FMA-CHAIN', 'no gate case', 'dequantize scale*code+offset; pure casts and Q8_0 are INT-EXACT'),
    'gdn-sublayer-plan.h': ('TRANSCENDENTAL', 'no gate case', 'host planner for gdn-sublayer.cu: expf, rsqrtf, softplus'),
}


def parse(text):
    rows = []
    for m in ROW.finditer(text):
        r = dict(re.findall(r'(\w+)=(\S+)', m.group(1)))
        row = {'op': r['op'], 'numeric_class': r['class'], 'probe': r['probe'], 'shape': m.group(2)}
        for key in ('repeat_ok', 'injected', 'value_bad', 'oracle_bad', 'passed', 'guarded', 'redzone_bad', 'poisoned'):
            row[key] = r[key] == '1'
        for key in ('err', 'tol', 'oracle', 'oracle_tol', 'repeat_rel'):
            row[key] = r[key]
        rows.append(row)
    return rows


def judge(fault, rows, returncode, skipped=False, timeout=False):
    """Return the list of reasons this pass fails; empty means PASS."""
    bad = []
    if timeout:
        bad.append('timeout')
    if skipped:
        bad.append('case skipped')
    if len(rows) != CASES:
        bad.append(f'{len(rows)}/{CASES} cases')
    if fault == 'none':
        if returncode != 0:
            bad.append(f'returncode {returncode}')
        bad += [f"failed {r['op']} {r['probe']} {r['shape']}" for r in rows if not r['passed']]
        seen = collections.Counter(r['probe'] for r in rows)
        bad += [f'{p}: {seen[p]}/{n}' for p, n in NEW_PROBES.items() if seen[p] != n]
        bad += ['unarmed guard' for r in rows if r['probe'] == 'red_zone' and not r['guarded']]
        bad += ['unarmed poison' for r in rows if r['probe'] == 'num_splits1_nan_poison' and not r['poisoned']]
    else:
        hit = [r for r in rows if r['injected']]
        if returncode != 1:
            bad.append(f'returncode {returncode}')
        if len(hit) != FAULT_TARGETS[fault]:
            bad.append(f'injected {len(hit)}/{FAULT_TARGETS[fault]}')
        bad += [f"missed {r['op']} {r['probe']} {r['shape']}" for r in hit if r['passed']]
        if fault == 'redzone':
            bad += ['not caught by the guard' for r in hit if not r['redzone_bad']]
    return bad


def eps_breakdown(rows):
    names = {(True, True): 'value_and_oracle', (True, False): 'value_only', (False, True): 'oracle_only', (False, False): 'neither'}
    return dict(collections.Counter(names[r['value_bad'], r['oracle_bad']] for r in rows if r['injected']))


def k14_pass(a, fault, log):
    cmd = ['nice', '-n', '19', 'taskset', '-c', a.cpus, str(a.binary), 'test', '-b', a.backend, '-j', '1', '--suite-seed', '8',
           '-p', 'canary=k14', '--canary-k14', str(a.repeats), '--canary-fault-inject', fault]
    env = dict(os.environ, AUTOKERNEL_CPU_N_THREADS='2', OMP_NUM_THREADS='2')
    t0, timeout = time.monotonic(), False
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            p.wait(timeout=a.budget)
        except subprocess.TimeoutExpired:
            timeout = True
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    text = Path(log).read_text(errors='replace')
    rows = parse(text)
    bad = judge(fault, rows, p.returncode, 'K14_SKIP' in text, timeout)
    return {'fault': fault, 'verdict': 'FAIL' if bad else 'PASS', 'reasons': bad[:20], 'returncode': p.returncode,
                'seconds': round(time.monotonic() - t0, 2), 'log': str(log), 'cases': rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--binary', type=Path, required=True)
    ap.add_argument('--receipt', type=Path, required=True)
    ap.add_argument('--p8-runner', type=Path, help='run_p8_canaries.py; required unless --k14-clean-only')
    ap.add_argument('--backend', default='ROCm0')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--budget', type=float, default=60)
    ap.add_argument('--cpus', default='16-17')
    ap.add_argument('--k14-clean-only', action='store_true')
    a = ap.parse_args(argv)
    if not a.k14_clean_only and a.p8_runner is None:
        ap.error('--p8-runner is required for the full gate')
    if a.backend != 'CPU':  # this switch replaces the device output by the CPU reference: every device fault would pass
        os.environ.pop('AUTOKERNEL_CANARY_REF_SELFTEST', None)
    a.binary = a.binary.resolve(strict=True)
    a.receipt = a.receipt.resolve()
    base = str(a.receipt.parent / a.receipt.stem)
    out = {'schema': 'ak.keepgate.k14.v2', 'scope': 'clean_only' if a.k14_clean_only else 'full', 'binary': str(a.binary),
               'backend': a.backend, 'class_table': CLASS_TABLE, 'p8': None, 'k14': {}}
    if not a.k14_clean_only:
        receipt = Path(base + '.p8.json')
        receipt.unlink(missing_ok=True)
        subprocess.run([sys.executable, str(a.p8_runner), '--binary', str(a.binary), '--backend', a.backend,
                        '--receipt', str(receipt)], check=False)
        verdict = json.loads(receipt.read_text())['verdict'] if receipt.exists() else 'FAIL'
        out['p8'] = {'receipt': str(receipt), 'verdict': verdict}
    for fault in ('none',) + (() if a.k14_clean_only else tuple(FAULT_TARGETS)):
        out['k14'][fault] = k14_pass(a, fault, f'{base}.k14_{fault}.log')
    if 'eps' in out['k14']:
        out['eps_breakdown'] = eps_breakdown(out['k14']['eps']['cases'])
    ok = all(p['verdict'] == 'PASS' for p in out['k14'].values()) and (a.k14_clean_only or out['p8']['verdict'] == 'PASS')
    out['verdict'] = 'PASS' if ok else 'FAIL'
    a.receipt.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({'receipt': str(a.receipt), 'scope': out['scope'], 'verdict': out['verdict'],
                          'reasons': out['k14']['none']['reasons'][:5]}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
