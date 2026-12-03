#!/usr/bin/env python3
"""S1-safe MI210 runner for EA-POOL-SCREEN (handoffs/active/long-context-program.md:207).

Resumes the frozen autokernel row (default r6, which supersedes r3/r4/r5 and holds the banked
(item, arm) units) under ``region-lock run --slot mi210-run --pin --gpu-quiet exclusive``.

S1 placement only: host threads on Node 0 cores 0-15, ``numactl --membind=0``. The frozen
launch-r4.sh used ``--claim-cpus 184-191 --membind=3`` (the old gpu-q3 region, now Session S2's
Node 3); this runner never uses those. The hard-coded PORT 18881 in job.py is overridden in-process
with the port from ``region-lock port --slot mi210-run``. The row's job.py / am_job.py / inputs are
run unmodified and verified against SOURCE.sha256 + BIN.sha256 first; any mismatch or a missing
pinned llama-server refuses the run.

Usage:
  ea_pool_screen_mi210.py --dry-run            # verify + report completed/remaining + ETA
  ea_pool_screen_mi210.py                      # run (re-execs itself inside region-lock)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROW = Path('/mnt/raid0/llm/tmp/ak-ea-pool-screen-gpu-20261122-r6')
MODEL = Path('/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf')
OUT_JSON = REPO / 'data/c26-campaign-20261130/EA-POOL-SCREEN-MI210.json'
SLOT = 'mi210-run'
S1_CPUS = '0-15'
S1_NODE = '0'
FORBIDDEN_NODES = {1, 2, 3}
ARMS = ['E1', 'P7', 'P15', 'P63', 'R32', 'CE10', 'RT', 'RS']
NITEMS = 60
OVERHEAD = 1.25  # program rule: + 25%
DEFAULT_UNIT_S = 270.0


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_manifest(row: Path, name: str, base: Path) -> dict:
    bad, missing = [], []
    mf = row / name
    if not mf.exists():
        return {'ok': False, 'manifest_missing': str(mf)}
    for line in mf.read_text().splitlines():
        if not line.strip():
            continue
        want, rel = line.split(None, 1)
        p = base / rel.lstrip('*')
        if not p.exists():
            missing.append(rel)
        elif sha256(p) != want:
            bad.append(rel)
    return {'ok': not bad and not missing, 'mismatch': bad, 'missing': missing}


def load_units(row: Path) -> list[dict]:
    res = row / 'out/results.jsonl'
    if not res.exists():
        return []
    recs = [json.loads(x) for x in res.read_text().splitlines() if x.strip()]
    return [r for r in recs if 'arm' in r and r.get('final', True)]


def census(row: Path) -> dict:
    recs = load_units(row)
    done = collections.Counter(r['arm'] for r in recs)
    walls = [r['wall_s'] for r in recs if isinstance(r.get('wall_s'), (int, float))]
    unit_s = sum(walls) / len(walls) if walls else DEFAULT_UNIT_S
    per_arm = {f'{a}@0.8': {'done': done.get(f'{a}@0.8', 0),
                            'correct': sum(1 for r in recs if r['arm'] == f'{a}@0.8' and r.get('correct')),
                            'remaining': NITEMS - done.get(f'{a}@0.8', 0)} for a in ARMS}
    completed = sum(v['done'] for v in per_arm.values())
    remaining = sum(v['remaining'] for v in per_arm.values())
    return {'completed_units_k08': completed, 'remaining_units_k08': remaining,
            'total_units_k08': NITEMS * len(ARMS), 'per_arm': per_arm,
            'other_arms': {k: v for k, v in done.items() if not k.endswith('@0.8')},
            'mean_unit_wall_s': round(unit_s, 1),
            'eta_k08_h': round(remaining * unit_s * OVERHEAD / 3600, 1),
            'eta_note': 'keep 0.8 only, +25%; keep 0.5 adds 60 units per passing arm'}


def region_lock() -> str | None:
    return os.environ.get('REGION_LOCK') or shutil.which('region-lock')


def rocm_receipt(tag: str, out: Path) -> dict:
    smi = shutil.which('rocm-smi') or '/opt/rocm/bin/rocm-smi'
    rec = {'tag': tag, 'at': now()}
    for k, args in {'showuse': ['--showuse', '--showmemuse', '--json'],
                    'clocks': ['--showclocks', '--json'], 'pids': ['--showpids', '--json']}.items():
        try:
            p = subprocess.run([smi, *args], capture_output=True, text=True, timeout=30)
            rec[k] = json.loads(p.stdout) if p.stdout.strip().startswith('{') else p.stdout[-2000:]
        except Exception as e:  # noqa: BLE001
            rec[k] = f'error: {e!r}'
    with open(out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def assert_s1_affinity() -> list[int]:
    cpus = sorted(os.sched_getaffinity(0))
    if not cpus or max(cpus) > 15:
        sys.exit(f'REFUSE: affinity {cpus} leaves Node 0 cores 0-15')
    return cpus


def preflight(row: Path) -> dict:
    src = check_manifest(row, 'SOURCE.sha256', row)
    binm = check_manifest(row, 'BIN.sha256', row / 'build-hip/bin')
    server = row / 'build-hip/bin/llama-server'
    issues = []
    if not src['ok']:
        issues.append(f'SOURCE.sha256 failed: {src}')
    if not server.exists():
        issues.append(f'pinned binary missing: {server}')
    if not binm['ok']:
        issues.append(f'BIN.sha256 failed: missing={len(binm.get("missing", []))} mismatch={binm.get("mismatch")}')
    if not MODEL.exists():
        issues.append(f'model missing: {MODEL}')
    if (row / 'STOP').exists():
        issues.append(f'STOP file present in row ({row / "STOP"}); remove deliberately to resume')
    if not region_lock():
        issues.append('region-lock not on PATH (set REGION_LOCK=/path)')
    return {'source': src, 'bin': binm, 'server': str(server), 'model': str(MODEL), 'issues': issues}


def write_summary(row: Path, extra: dict) -> None:
    c = census(row)
    result = row / 'out/RESULT.json'
    doc = {'task': 'handoffs/active/long-context-program.md:EA-POOL-SCREEN', 'row': row.name,
           'session': 'S1', 'placement': {'cpus': S1_CPUS, 'membind': S1_NODE, 'slot': SLOT},
           'at': now(), 'census': c,
           'row_result': json.loads(result.read_text()) if result.exists() else None, **extra}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=1) + '\n')
    print(f'wrote {OUT_JSON}')


def inner(row: Path, port: int) -> int:
    """Runs inside region-lock: pin, override port, call job.main() unmodified."""
    os.sched_setaffinity(0, {c for c in range(16)})
    assert_s1_affinity()
    receipts = row / 'out/rocm-smi-s1.jsonl'
    (row / 'out').mkdir(exist_ok=True)
    rocm_receipt('pre', receipts)
    spec = importlib.util.spec_from_file_location('ea_job', row / 'job.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if getattr(mod, 'D', None) != str(row):
        sys.exit(f'REFUSE: job.py D={mod.D!r} != row {row}')
    mod.PORT = port  # load_orig() copies the global into am_job at call time
    rc = 0
    try:
        mod.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    finally:
        rocm_receipt('post', receipts)
        write_summary(row, {'port': port, 'rc': rc, 'rocm_smi_receipts': str(receipts)})
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--row', type=Path, default=DEFAULT_ROW)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--inner', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--port', type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    row = a.row.resolve()

    if a.inner:
        return inner(row, a.port)

    pf = preflight(row)
    c = census(row)
    print(json.dumps({'row': str(row), 'census': {k: v for k, v in c.items() if k != 'per_arm'}}, indent=1))
    for arm, v in c['per_arm'].items():
        print(f'  {arm:9s} done {v["done"]:2d}/60  correct {v["correct"]:2d}  remaining {v["remaining"]}')
    for i in pf['issues']:
        print(f'BLOCKER: {i}')
    if a.dry_run:
        rl = region_lock() or 'region-lock'
        print(f'would run: {rl} run --slot {SLOT} --pin --gpu-quiet exclusive -- numactl --membind={S1_NODE} '
              f'taskset -c {S1_CPUS} {sys.executable} -I -B {Path(__file__).resolve()} --inner --row {row} --port <region-lock port>')
        return 0
    if pf['issues']:
        return 2
    rl = region_lock()
    port = int(subprocess.run([rl, 'port', '--slot', SLOT], capture_output=True, text=True, check=True).stdout.split()[-1])
    cmd = [rl, 'run', '--slot', SLOT, '--pin', '--gpu-quiet', 'exclusive', '--',
           '/usr/bin/numactl', f'--membind={S1_NODE}', '--', '/usr/bin/taskset', '-c', S1_CPUS,
           sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--inner', '--row', str(row), '--port', str(port)]
    assert not any(f'--membind={n}' in cmd for n in FORBIDDEN_NODES)
    print('exec:', ' '.join(cmd))
    return subprocess.run(cmd, env={**os.environ, 'HSA_OVERRIDE_CPU_AFFINITY_DEBUG': '0'}).returncode


if __name__ == '__main__':
    sys.exit(main())
