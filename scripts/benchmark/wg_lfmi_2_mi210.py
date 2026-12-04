#!/usr/bin/env python3
"""WG-LFMI-2 pure-GPU MI210 arm (model-evaluation-queue.md:130).

LFM2.5-1.2B-Instruct Q4_K_M & Q8_0 on promoted v11 (gpu-20261203-32a68f07a-v11), interleaved:
  * llama-bench: -r 5, pp512/pp2048, tg128/tg512, -fa 1 -ngl 99 (native samples + mean/stddev)
  * short deterministic task replay: temp=0, 12 prompts via llama-server; per-quant completion
    tokens, finish reason, tok/s; Q4_K_M vs Q8_0 exact/normalized agreement
  * rocm-smi clocks/power/VRAM receipts before/after each leg + sampled peak VRAM
Outer process re-execs itself under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive (Node 0, CPUs 0-15, HIP_VISIBLE_DEVICES=0)
Gate-class = futility-only; capped/missing responses stay UNKNOWN; no quality/role verdict.

Usage:
  wg_lfmi_2_mi210.py --dry-run     # preflight + print plan, no GPU
  wg_lfmi_2_mi210.py               # run (re-execs inside region-lock)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path('/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin')
BENCH, SERVER = BUILD / 'llama-bench', BUILD / 'llama-server'
MODELS = {q: Path(f'/mnt/raid0/llm/models/LFM2.5-1.2B-Instruct-{q}.gguf') for q in ('Q4_K_M', 'Q8_0')}
OUT = ROOT / 'data/c26-campaign-20261130/WG-LFMI-2-MI210.json'
SLOT, NODE, CPUS = 'mi210-run', '0', '0-15'
REPS, PP, TG = 5, (512, 2048), (128, 512)
ROUNDS = 3  # rotated interleave: ABBA-ish Q4/Q8 order per round
MAX_TOK = 256
PROMPTS = [
    ('arith1', 'What is 17*23? Answer with the number only.'),
    ('arith2', 'Compute 3*4*6. Answer with the number only.'),
    ('arith3', 'What is 144 divided by 12? Answer with the number only.'),
    ('capital', 'What is the capital of Australia? One word.'),
    ('synonym', 'Give one synonym for "rapid". One word.'),
    ('sort', 'Sort these numbers ascending, comma-separated: 9, 2, 7, 4'),
    ('json', 'Return a JSON object with keys "name" = "lfm" and "size" = 1.2. Output JSON only.'),
    ('code', 'Write a Python one-liner that returns the sum of a list named xs.'),
    ('logic', 'If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Yes or no.'),
    ('reverse', 'Reverse the string "inference". Output only the result.'),
    ('count', 'How many letters r are in the word "strawberry"? Answer with the number only.'),
    ('summ', 'Summarize in one sentence: The MI210 is a datacenter GPU with 64 GB of HBM2e memory.'),
]


def region_lock() -> str | None:
    return os.environ.get('REGION_LOCK') or shutil.which('region-lock')


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rocm_smi() -> dict:
    try:
        r = subprocess.run(['rocm-smi', '-d', '0', '--showclocks', '--showpower', '--showmeminfo', 'vram',
                            '--showtemp', '--json'], capture_output=True, text=True, timeout=30)
        return {'ts': now(), 'rc': r.returncode, 'data': json.loads(r.stdout) if r.stdout.strip() else None}
    except Exception as e:  # noqa: BLE001
        return {'ts': now(), 'error': repr(e)}


def vram_used_bytes() -> int | None:
    d = rocm_smi().get('data') or {}
    for card in d.values():
        for k, v in card.items():
            if 'VRAM Total Used' in k:
                return int(v)
    return None


class VramSampler:
    def __init__(self, period: float = 0.5):
        self.period, self.peak, self.n, self._stop = period, 0, 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = vram_used_bytes()
            if v is not None:
                self.peak, self.n = max(self.peak, v), self.n + 1
            self._stop.wait(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(5)


def bench_leg(quant: str) -> dict:
    cmd = [str(BENCH), '-m', str(MODELS[quant]), '-r', str(REPS), '-fa', '1', '-ngl', '99',
           '-p', ','.join(map(str, PP)), '-n', ','.join(map(str, TG)), '-t', '16', '-o', 'json']
    pre = rocm_smi()
    t0 = time.time()
    with VramSampler() as vs:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    cells = []
    if r.returncode == 0:
        for row in json.loads(r.stdout):
            s = row.get('samples_ts') or []
            cells.append({'n_prompt': row.get('n_prompt'), 'n_gen': row.get('n_gen'), 'samples_ts': s,
                          'mean_ts': statistics.fmean(s) if s else row.get('avg_ts'),
                          'stddev_ts': statistics.stdev(s) if len(s) > 1 else row.get('stddev_ts'),
                          'build_commit': row.get('build_commit')})
    return {'kind': 'bench', 'quant': quant, 'cmd': cmd, 'rc': r.returncode, 'wall_s': time.time() - t0,
            'cells': cells, 'peak_vram_bytes': vs.peak, 'vram_samples': vs.n,
            'stderr_tail': r.stderr[-2000:], 'rocm_smi_pre': pre, 'rocm_smi_post': rocm_smi()}


def http_json(url: str, body: dict | None = None, timeout: float = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


def replay_leg(quant: str, port: int) -> dict:
    cmd = [str(SERVER), '-m', str(MODELS[quant]), '-ngl', '99', '-fa', 'on', '-c', '4096', '-np', '1',
           '-t', '16', '--host', '127.0.0.1', '--port', str(port), '--seed', '0']
    pre = rocm_smi()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    out = {'kind': 'replay', 'quant': quant, 'cmd': cmd, 'rocm_smi_pre': pre, 'tasks': []}
    try:
        with VramSampler() as vs:
            for _ in range(240):
                try:
                    if http_json(f'http://127.0.0.1:{port}/health', timeout=2).get('status') == 'ok':
                        break
                except Exception:  # noqa: BLE001
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f'server exited rc={proc.returncode}')
                time.sleep(0.5)
            else:
                raise RuntimeError('server health timeout')
            for tid, p in PROMPTS:
                t0 = time.time()
                try:
                    j = http_json(f'http://127.0.0.1:{port}/v1/chat/completions', {
                        'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'top_k': 1,
                        'seed': 0, 'max_tokens': MAX_TOK})
                    ch, u, tm = j['choices'][0], j.get('usage', {}), j.get('timings', {})
                    fin = ch.get('finish_reason')
                    out['tasks'].append({'id': tid, 'text': ch['message'].get('content'), 'finish_reason': fin,
                                         'status': 'OK' if fin == 'stop' else 'UNKNOWN',
                                         'completion_tokens': u.get('completion_tokens'),
                                         'prompt_tokens': u.get('prompt_tokens'),
                                         'predicted_per_second': tm.get('predicted_per_second'),
                                         'prompt_per_second': tm.get('prompt_per_second'),
                                         'wall_s': time.time() - t0})
                except Exception as e:  # noqa: BLE001
                    out['tasks'].append({'id': tid, 'status': 'UNKNOWN', 'error': repr(e)})
        out['peak_vram_bytes'], out['vram_samples'] = vs.peak, vs.n
    except Exception as e:  # noqa: BLE001
        out['error'] = repr(e)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        out['stderr_tail'] = (proc.stderr.read() if proc.stderr else '')[-2000:]
        out['rocm_smi_post'] = rocm_smi()
    return out


def norm(s: str | None) -> str:
    return re.sub(r'\W+', ' ', (s or '').lower()).strip()


def summarize(legs: list[dict]) -> dict:
    summ: dict = {'bench': {}, 'replay': {}, 'agreement': {}}
    for q in MODELS:
        by: dict = {}
        for leg in legs:
            if leg['kind'] == 'bench' and leg['quant'] == q:
                for c in leg['cells']:
                    key = f"pp{c['n_prompt']}" if c['n_gen'] == 0 else f"tg{c['n_gen']}"
                    by.setdefault(key, []).append(c)
        summ['bench'][q] = {k: {'pooled_mean_ts': statistics.fmean([x for c in v for x in c['samples_ts']] or [0]),
                                'within_launch_stddev_ts': [c['stddev_ts'] for c in v],
                                'between_launch_stddev_ts': statistics.stdev([c['mean_ts'] for c in v])
                                if len(v) > 1 else None, 'launches': len(v)} for k, v in by.items()}
        summ['bench'][q]['peak_vram_bytes'] = max((lg.get('peak_vram_bytes') or 0) for lg in legs
                                                  if lg['quant'] == q) if legs else None
    reps = {lg['quant']: lg for lg in legs if lg['kind'] == 'replay'}
    for q, lg in reps.items():
        ts = [t for t in lg['tasks'] if t.get('status') == 'OK']
        summ['replay'][q] = {'ok': len(ts), 'unknown': len(lg['tasks']) - len(ts),
                             'completion_tokens_total': sum(t['completion_tokens'] or 0 for t in ts),
                             'mean_decode_tps': statistics.fmean([t['predicted_per_second'] for t in ts
                                                                  if t.get('predicted_per_second')] or [0]),
                             'peak_vram_bytes': lg.get('peak_vram_bytes')}
    if len(reps) == 2:
        a = {t['id']: t for t in reps['Q4_K_M']['tasks']}
        b = {t['id']: t for t in reps['Q8_0']['tasks']}
        both = [i for i, _ in PROMPTS if a.get(i, {}).get('status') == 'OK' and b.get(i, {}).get('status') == 'OK']
        summ['agreement'] = {'comparable': len(both),
                             'exact': sum(a[i]['text'] == b[i]['text'] for i in both),
                             'normalized': sum(norm(a[i]['text']) == norm(b[i]['text']) for i in both),
                             'per_task': {i: norm(a[i]['text']) == norm(b[i]['text']) for i in both}}
    return summ


def plan() -> list[tuple[str, str]]:
    legs = []
    for r in range(ROUNDS):
        order = ['Q4_K_M', 'Q8_0'] if r % 2 == 0 else ['Q8_0', 'Q4_K_M']
        legs += [('bench', q) for q in order]
    return legs + [('replay', 'Q4_K_M'), ('replay', 'Q8_0')]


def preflight() -> list[str]:
    issues = [f'missing {p}' for p in (BENCH, SERVER, *MODELS.values()) if not p.exists()]
    if not region_lock():
        issues.append('region-lock not on PATH (set REGION_LOCK=/path)')
    if not shutil.which('rocm-smi'):
        issues.append('rocm-smi not on PATH')
    return issues


def inner(port: int) -> int:
    os.environ['HIP_VISIBLE_DEVICES'] = '0'
    rec: dict = {'row': 'WG-LFMI-2', 'arm': 'MI210-pure-GPU', 'build': str(BUILD), 'models': {
        k: str(v) for k, v in MODELS.items()}, 'started': now(), 'host_pin': {'node': NODE, 'cpus': CPUS},
        'port': port, 'gate_class': 'futility-only', 'rocm_smi_start': rocm_smi(), 'legs': []}
    for kind, q in plan():
        print(f'[{now()}] {kind} {q}', flush=True)
        leg = bench_leg(q) if kind == 'bench' else replay_leg(q, port)
        rec['legs'].append(leg)
        OUT.write_text(json.dumps(rec, indent=1))
        if kind == 'bench' and leg['rc'] != 0:
            rec['futility_stop'] = f'native execution failure on {q}'
            break
    rec['summary'] = summarize(rec['legs'])
    rec['rocm_smi_end'], rec['finished'] = rocm_smi(), now()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec['summary'], indent=1))
    return 0 if 'futility_stop' not in rec else 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--inner', action='store_true')
    ap.add_argument('--port', type=int)
    a = ap.parse_args()
    if a.inner:
        return inner(a.port)
    issues = preflight()
    for i in issues:
        print(f'BLOCKER: {i}')
    print('plan:', ', '.join(f'{k}:{q}' for k, q in plan()), f'| {len(PROMPTS)} prompts | out {OUT}')
    if a.dry_run:
        rl = region_lock() or 'region-lock'
        print(f'would run: HIP_VISIBLE_DEVICES=0 {rl} run --slot {SLOT} --pin --gpu-quiet exclusive -- '
              f'numactl --cpunodebind={NODE} --membind={NODE} taskset -c {CPUS} {sys.executable} -I -B '
              f'{Path(__file__).resolve()} --inner --port <region-lock port --slot {SLOT}>')
        return 0
    if issues:
        return 2
    rl = region_lock()
    port = int(subprocess.run([rl, 'port', '--slot', SLOT], capture_output=True, text=True,
                              check=True).stdout.split()[-1])
    cmd = [rl, 'run', '--slot', SLOT, '--pin', '--gpu-quiet', 'exclusive', '--',
           '/usr/bin/numactl', f'--cpunodebind={NODE}', f'--membind={NODE}', '--', '/usr/bin/taskset', '-c', CPUS,
           sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--inner', '--port', str(port)]
    print('exec:', ' '.join(cmd))
    return subprocess.run(cmd, env={**os.environ, 'HIP_VISIBLE_DEVICES': '0'}).returncode


if __name__ == '__main__':
    sys.exit(main())
