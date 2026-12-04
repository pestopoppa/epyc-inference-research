#!/usr/bin/env python3
"""Unattended weekend MI210 batch queue (zero-LLM-token): p6_cv -> ea_pool.

Safe by default: without --arm-weekend it only prints a preflight (dry-run) or refuses.
  weekend_mi210_queue.py --dry-run
  weekend_mi210_queue.py --arm-weekend [--steps p6_cv,ea_pool] [--ea-max-hours 40] [--stop-on-error]
The ea_pool row STOP file is removed ONLY with --arm-weekend and ea_pool selected.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ORCH_SCRIPTS = Path('/mnt/raid0/llm/epyc-orchestrator/scripts')
REGION_LOCK = ORCH_SCRIPTS / 'region-lock'
P6_SCRIPT = REPO / 'scripts/benchmark/ds41_verify_p6_mi210_hybrid.py'
EA_SCRIPT = REPO / 'scripts/benchmark/ea_pool_screen_mi210.py'
P6_BINARY = Path('/mnt/raid0/llm/worktrees-cow/worktrees/s1-p6-specfit-20261204/build-hip-p6/bin/llama-server')
P6_CONF_ROUNDS = REPO / 'data/ds41-verify-20261204/p6_mi210_conf1_rounds.jsonl'
P6_RECEIPT = REPO / 'data/c26-campaign-20261130/DS41-VERIFY-0-LIVE-COST-CALIB-1-MI210-HYBRID.json'
P6_MODELS = [Path('/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/'
                  'DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf'),
             Path('/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf')]
EA_ROW = Path('/mnt/raid0/llm/tmp/ak-ea-pool-screen-gpu-20261122-r6')
EA_MODEL = Path('/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf')
EA_RECEIPT = REPO / 'data/c26-campaign-20261130/EA-POOL-SCREEN-MI210.json'
SUMMARY = REPO / 'data/c26-campaign-20261130/WEEKEND-MI210-SUMMARY.json'
LOG_DIR = REPO / 'data/c26-campaign-20261130/weekend-mi210-logs'
STEPS = ('p6_cv', 'ea_pool')


def utc() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def step_cmd(step: str) -> list[str]:
    py = sys.executable
    if step == 'p6_cv':
        cmd = [py, str(P6_SCRIPT), '--binary', str(P6_BINARY), '--no-conf-live']
        if P6_CONF_ROUNDS.exists():
            cmd += ['--conf-rounds', str(P6_CONF_ROUNDS)]
        return cmd
    return [py, str(EA_SCRIPT), '--row', str(EA_ROW)]


def receipt_for(step: str) -> str:
    return str(P6_RECEIPT if step == 'p6_cv' else EA_RECEIPT)


def build_env(ea_max_hours: float, now: float | None = None) -> dict:
    env = dict(os.environ)
    env['REGION_LOCK'] = str(REGION_LOCK)
    env['PATH'] = f"{ORCH_SCRIPTS}{os.pathsep}{env.get('PATH', '')}"
    if ea_max_hours > 0:
        env['FILLER_DEADLINE'] = str(int((now or time.time()) + ea_max_hours * 3600))
    return env


def preflight(steps: list[str]) -> dict:
    checks = {'region_lock': (str(REGION_LOCK), REGION_LOCK.exists())}
    if 'p6_cv' in steps:
        checks.update(p6_script=(str(P6_SCRIPT), P6_SCRIPT.exists()), p6_binary=(str(P6_BINARY), P6_BINARY.exists()),
                      p6_conf_rounds=(str(P6_CONF_ROUNDS), P6_CONF_ROUNDS.exists()))
        for i, m in enumerate(P6_MODELS):
            checks[f'p6_model_{i}'] = (str(m), m.exists())
    if 'ea_pool' in steps:
        checks.update(ea_script=(str(EA_SCRIPT), EA_SCRIPT.exists()), ea_row=(str(EA_ROW), EA_ROW.is_dir()),
                      ea_model=(str(EA_MODEL), EA_MODEL.exists()))
    return {'checks': {k: {'path': p, 'ok': ok} for k, (p, ok) in checks.items()},
            'all_ok': all(ok for _, ok in checks.values()),
            'stop_present': (EA_ROW / 'STOP').exists()}


def write_summary(doc: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARY.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, indent=1) + '\n')
    tmp.replace(SUMMARY)


def run_step(step: str, env: dict, doc: dict) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = step_cmd(step)
    rec = {'step': step, 'command': cmd, 'start_utc': utc(), 'end_utc': None, 'wall_s': None, 'rc': None,
           'receipt': receipt_for(step), 'log': str(LOG_DIR / f'{step}.log')}
    doc['steps'].append(rec)
    write_summary(doc)
    t0 = time.monotonic()
    try:
        if step == 'ea_pool':
            stop = EA_ROW / 'STOP'
            rec['stop_removed'] = stop.exists()
            if stop.exists():
                stop.unlink()
        with open(rec['log'], 'a') as lf:
            rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO).returncode
    except Exception as e:  # noqa: BLE001 - fail-isolated
        rec['error'] = repr(e)
        rc = 99
    rec.update(end_utc=utc(), wall_s=round(time.monotonic() - t0, 1), rc=rc)
    write_summary(doc)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--arm-weekend', action='store_true', help='required for live execution')
    ap.add_argument('--steps', default=','.join(STEPS))
    ap.add_argument('--ea-max-hours', type=float, default=0.0, help='0 = no FILLER_DEADLINE override')
    ap.add_argument('--stop-on-error', action='store_true')
    a = ap.parse_args(argv)
    steps = [s.strip() for s in a.steps.split(',') if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad or not steps:
        ap.error(f'unknown steps {bad}; choose from {STEPS}')
    steps = [s for s in STEPS if s in steps]  # deterministic order
    pf = preflight(steps)
    if a.dry_run or not a.arm_weekend:
        print(json.dumps({'mode': 'dry-run', 'steps': steps, 'commands': {s: step_cmd(s) for s in steps},
                          'region_lock_env': str(REGION_LOCK), **pf}, indent=1))
        if not a.dry_run:
            print('REFUSING live run: pass --arm-weekend (STOP untouched)', file=sys.stderr)
            return 2
        return 0
    env = build_env(a.ea_max_hours)
    doc = {'schema': 'epyc.weekend_mi210_queue.v1', 'start_utc': utc(), 'end_utc': None, 'steps_requested': steps,
           'ea_max_hours': a.ea_max_hours, 'filler_deadline': env.get('FILLER_DEADLINE'),
           'region_lock': env['REGION_LOCK'], 'preflight': pf, 'steps': [], 'status': 'RUNNING'}
    write_summary(doc)
    failed = []
    for s in steps:
        rc = run_step(s, env, doc)
        print(f'[{utc()}] {s} rc={rc}', flush=True)
        if rc != 0:
            failed.append(s)
            if a.stop_on_error:
                break
    doc.update(end_utc=utc(), status='OK' if not failed else 'PARTIAL_FAIL', failed=failed)
    write_summary(doc)
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
