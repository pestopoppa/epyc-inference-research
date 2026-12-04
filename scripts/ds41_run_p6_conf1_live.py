#!/usr/bin/env python3
"""Run DS41-CONF.1 using an integrated target + DSpark server and native confidence logging."""
from __future__ import annotations

import argparse
import json
import mmap
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import ds41_collect_conf1_rounds as collector

p6 = collector.p6
SERVER = p6.BINARY
OUT_DIR = p6.REPO / 'data/ds41-verify-20261204'
ROUNDS_OUT = OUT_DIR / 'p6_conf1_rounds.jsonl'
REPORT_OUT = OUT_DIR / 'p6_conf1_calib_report.json'


def commands(server: Path, date: str) -> dict:
    p6.check_binary(server)
    return {'target': p6.build_server_cmd(depth=1, ctx_tokens=1024, date=date, binary=server)}


def require_native_logger(server: Path) -> None:
    # Refuse an unsupported build before loading hundreds of GB of weights.
    # In shared-library builds, LLAMA_DSPARK_CONF_LOG lives in libllama-common.so* beside llama-server.
    candidates = [server] + sorted(
        p for p in server.parent.glob('libllama*.so*') if p.is_file() and p.stat().st_size > 0
    )
    found = False
    for path in candidates:
        if path.stat().st_size == 0:
            continue
        with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as binary:
            if binary.find(b'LLAMA_DSPARK_CONF_LOG') >= 0:
                found = True
                break
    if not found:
        raise ValueError('native confidence logger absent: port commit '
                             'b428d7392edc1740fe410ef1b8bcdd37f992e090 from '
                             'experimental/ds41-conf1-logging-20261021 (common/speculative.cpp, '
                             'common/speculative.h, tools/server/server-context.cpp), then rebuild')


def wait_health(procs: list[subprocess.Popen], timeout: float = 1800) -> None:
    pending = {18412}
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
    require_native_logger(args.server)
    args.rounds_out.parent.mkdir(parents=True, exist_ok=True)
    native_log = args.rounds_out.with_suffix('.native.jsonl')
    server_log = args.rounds_out.with_suffix('.server.log')
    # Append-only kernel logging requires a fresh file, never mix sessions.
    with native_log.open('x'):
        pass
    env = dict(os.environ, LLAMA_DSPARK_CONF_LOG=str(native_log.resolve()),
               LLAMA_DSPARK_CONF_PMIN_LOG='0', LLAMA_DSPARK_SPECFIT='0')
    procs = []
    try:
        with server_log.open('w') as stream:
            procs.append(subprocess.Popen(cmds['target'], stdout=stream, stderr=subprocess.STDOUT, env=env))
        wait_health(procs)
        rows = []
        for pid in range(args.rounds):  # bounded: fail if native rounds never arrive
            prompt = collector.PROMPTS[pid % len(collector.PROMPTS)]
            response = p6._post('http://127.0.0.1:18412/v1/chat/completions',
                                p6.build_request(prompt, args.date, n_predict=128, seed=pid))
            p6.draft_counts(response.get('timings', {}), expected=True)
            rows = collector.native_rows(p6.load_rounds(native_log), args.date)
            if not rows:
                raise ValueError('native logger produced no verify rounds; refusing probability fallback')
            if len(rows) >= args.rounds:
                break
        if len(rows) < args.rounds:
            raise ValueError('insufficient native verify rounds')
        rows = rows[:args.rounds]
        doc['jsonl_sha256'] = collector.write_jsonl(rows, args.rounds_out)
        doc['native_log'] = str(native_log)
        doc['confidence_source'] = 'dspark_confidence_head'
        doc['validation'] = {'status': 'OK', 'n_rounds': len(rows), 'depth': 1, 'n_censored': 0}
        doc['conf1'] = p6.conf1_summary(rows, args.cost, require_native=True)
        doc['status'] = 'OK' if doc['conf1']['status'] == 'OK' else 'INVALID_CONF1'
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
    return 0 if doc['status'] in {'OK', 'DRY_RUN_OK'} else 2


if __name__ == '__main__':
    sys.exit(main())
