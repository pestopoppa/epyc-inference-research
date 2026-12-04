#!/usr/bin/env python3
"""Run the uncensored DS41-CONF.1 calibration collection on two CPU servers."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import ds41_collect_conf1_rounds as collector

p6 = collector.p6
SERVER = Path('/mnt/raid0/llm/llama-worktrees/cpu-v12-opt10-indexer-tile-20261204/build-opt10-exp/bin/llama-server')
OUT_DIR = p6.REPO / 'data/ds41-verify-20261204'
ROUNDS_OUT = OUT_DIR / 'p6_conf1_rounds.jsonl'
REPORT_OUT = OUT_DIR / 'p6_conf1_calib_report.json'


def commands(server: Path, date: str) -> dict:
    p6.check_binary(server)
    common = ['--host', '127.0.0.1', '-np', '1', '--no-warmup', '--jinja',
              '--chat-template-kwargs', json.dumps(p6.chat_template_kwargs(date), sort_keys=True)]
    return {
        'draft': ['env', 'HIP_VISIBLE_DEVICES=-1', 'numactl', '--cpunodebind=1',
                  'taskset', '-c', '24-31', str(server), '-m', str(p6.DRAFT_MODEL),
                  '-t', '8', '--port', '18413', *common],
        'target': ['env', 'HIP_VISIBLE_DEVICES=-1', 'GGML_IQK_MXFP4=1', 'numactl',
                   '--cpunodebind=2,3', '--interleave=2,3', 'taskset', '-c', '48-95',
                   str(server), '-m', str(p6.TARGET_MODEL), '-t', '48', '--port', '18412', *common],
    }


def wait_health(procs: list[subprocess.Popen], timeout: float = 1800) -> None:
    pending = {18413, 18412}
    deadline = time.monotonic() + timeout
    while pending and time.monotonic() < deadline:
        for proc in procs:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during startup (rc={proc.returncode})")
        for port in tuple(pending):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                    if response.status == 200:
                        pending.remove(port)
            except OSError:
                pass
        if pending:
            time.sleep(2)
    if pending:
        raise TimeoutError(f'servers did not become healthy: {sorted(pending)}')


def stop_servers(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run(args: argparse.Namespace) -> dict:
    cmds = commands(args.server, args.date)
    collector.check_ports(18413, 18412)
    if args.rounds < 512:
        raise ValueError('--rounds must be >= 512')
    if not 0 <= args.cost <= 1:
        raise ValueError('--cost must be between 0 and 1')
    if args.rounds_out.resolve() == args.report_out.resolve():
        raise ValueError('rounds and report paths must differ')
    doc = {'schema': p6.SCHEMA, 'task_id': p6.TASK_ID, 'status': 'PENDING',
           'chat_template_date': args.date, 'binary': str(args.server), 'commands': cmds,
           'rounds_out': str(args.rounds_out), 'conf1': None}
    if args.dry_run:
        rows = collector.collect(collector.synthetic_fetch_factory(), args.rounds, args.date)
        doc['validation'] = collector.validate_rows(rows, 512)
        doc['conf1'] = p6.conf1_summary(rows, args.cost)
        doc['status'] = 'DRY_RUN_OK'
        return p6.sign(doc)
    procs = []
    try:
        with tempfile.TemporaryDirectory(prefix='ds41-conf1-') as tmp:
            for role in ('draft', 'target'):
                log = Path(tmp) / f'{role}.log'
                with log.open('w') as stream:
                    proc = subprocess.Popen(cmds[role], stdout=stream, stderr=subprocess.STDOUT)
                procs.append(proc)
            wait_health(procs)
            args.rounds_out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(Path(collector.__file__).resolve()), '--rounds', str(args.rounds),
                            '--date', args.date, '--cost', str(args.cost), '--out', str(args.rounds_out)], check=True)
            rows = p6.load_rounds(args.rounds_out)
            doc['validation'] = collector.validate_rows(rows, 512)
            if doc['validation']['status'] != 'OK':
                raise ValueError(f"invalid rounds: {doc['validation']}")
            doc['conf1'] = p6.conf1_summary(rows, args.cost)
            if doc['conf1']['status'] != 'OK':
                raise ValueError(f"invalid summary: {doc['conf1']}")
            import hashlib
            doc['jsonl_sha256'] = hashlib.sha256(args.rounds_out.read_bytes()).hexdigest()
            doc['status'] = 'OK'
            p6.sign(doc)
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n')
            return doc
    finally:
        stop_servers(procs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, default=SERVER)
    parser.add_argument('--rounds-out', type=Path, default=ROUNDS_OUT)
    parser.add_argument('--report-out', type=Path, default=REPORT_OUT)
    parser.add_argument('--rounds', type=int, default=512)
    parser.add_argument('--date', default=p6.DEFAULT_DATE)
    parser.add_argument('--cost', type=float, default=0.5)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    doc = run(args)
    print(json.dumps({'status': doc['status'], 'content_sha256': doc['content_sha256']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
