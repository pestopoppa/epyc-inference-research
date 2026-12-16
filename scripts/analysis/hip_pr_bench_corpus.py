#!/usr/bin/env python3
"""Freeze upstream HIP PR patches and perform offline, non-execution checks."""

import argparse
import base64
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

REPO = '/mnt/raid0/llm/llama.cpp'
CANDIDATES = {
    '10e2aca03': 'MMVQ / RDNA2',
    'e73bdeb34': 'MMF dispatch / RDNA3',
    '0bc838c75': 'quantized MMVQ-MMQ dispatch / RDNA2',
    '8e821c729': 'wave prefix sum / HIP DPP',
    'fda623ac3': 'MMVQ-MMQ dispatch / Vega20',
    'ec3dac264': 'sum reduction / HIP DPP',
    '8d19519d4': 'MMQ WMMA / RDNA3.5',
}


def git(repo, *args, env=None, data=None):
    return subprocess.run(['git', '-C', str(repo), *args], input=data,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, env=env).stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(repo):
    cpu = platform.processor()
    if not cpu:
        cpu = next((line.split(':', 1)[1].strip() for line in
                    Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), 'unknown')
    return {'gpu_arch': 'gfx90a', 'gpu_arch_status': 'target, not detected',
            'rocm_hip_version': 'not collected (offline)', 'host_cpu': cpu,
            'git_base_sha': git(repo, 'rev-parse', 'HEAD').decode().strip()}


def validate_pair(repo, package, solution):
    """Check patch identity and applicability; no GPU or numerical parity is claimed."""
    result = {'diff': 'fail', 'syntax': 'fail', 'parity': 'not_run',
              'execution': 'not_run', 'regression': 'unknown', 'errors': []}
    try:
        gold = base64.b64decode(package['gold_diff_base64'], validate=True)
        if digest(gold) != package['diff_sha256']:
            raise ValueError('gold diff digest mismatch')
        if not gold.startswith(b'diff --git ') or b'\n@@ ' not in gold:
            raise ValueError('invalid or empty unified diff')
        result['diff'] = 'pass' if solution == gold else 'fail'
        if result['diff'] == 'fail':
            result['errors'].append('solution differs from frozen gold')
        # A temporary index verifies patch syntax and source applicability without
        # altering either the production working tree or its index.
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
            git(repo, 'read-tree', package['parent_sha'], env=env)
            git(repo, 'apply', '--cached', '--check', '--', env=env, data=solution)
        result['syntax'] = 'pass'
    except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.decode(errors='replace').strip() if isinstance(
            exc, subprocess.CalledProcessError) else str(exc)
        result['errors'].append(detail)
    return result


def isolation_guard(iterations, cache_mode, flush_before_each):
    """Validate supplied allocation/output identities and cache policy receipts."""
    errors = []
    if len(iterations) < 2:
        errors.append('at least two iterations required')
    for key in ('input_id', 'output_id'):
        values = [row.get(key) for row in iterations]
        if any(value is None for value in values) or len(set(values)) != len(values):
            errors.append(f'{key} missing or reused')
    if any(row.get('output_cached') is not False for row in iterations):
        errors.append('cached or unverified output')
    if cache_mode not in ('cold', 'warm'):
        errors.append('unknown cache mode')
    elif cache_mode == 'cold' and (len(flush_before_each) != len(iterations)
                                    or not all(v is True for v in flush_before_each)):
        errors.append('cold mode requires a flush before each iteration')
    elif cache_mode == 'warm' and any(flush_before_each):
        errors.append('warm mode must not flush between iterations')
    return errors


def mine(repo, candidates=CANDIDATES):
    rows = []
    for ref, category in candidates.items():
        row = {'requested_ref': ref, 'target_kernel_category': category,
               'extraction': 'fail', 'validation': {'execution': 'not_run',
                                                     'regression': 'unknown'}}
        try:
            sha, parent, subject = git(repo, 'show', '-s', '--format=%H%n%P%n%s', ref).decode().splitlines()
            parents = parent.split()
            match = re.search(r'\(#(\d+)\)$', subject)
            if len(parents) != 1 or not match:
                raise ValueError('expected squash-merged PR commit with one parent')
            patch = git(repo, 'diff', '--binary', '--full-index', parents[0], sha, '--')
            files = git(repo, 'diff', '--name-only', parents[0], sha, '--').decode().splitlines()
            if not any(f.startswith('ggml/src/ggml-cuda/') for f in files):
                raise ValueError('no ggml CUDA/HIP files touched')
            row.update(commit_sha=sha, parent_sha=parents[0], pr_number=int(match[1]),
                       subject=subject, touched_files=files, diff_sha256=digest(patch),
                       gold_diff_base64=base64.b64encode(patch).decode(),
                       source={'git_revision': parents[0]}, gold={'git_revision': sha},
                       extraction='pass')
            row['validation'] = validate_pair(repo, row, patch)
        except (ValueError, subprocess.CalledProcessError, UnicodeError) as exc:
            row['error'] = (exc.stderr.decode(errors='replace').strip()
                            if isinstance(exc, subprocess.CalledProcessError) else str(exc))
        rows.append(row)
    return {'schema_version': 1, 'fingerprint': fingerprint(repo),
            'runner': 'IBM swe-kernel-bench-harness declined: NVIDIA/CUDA-only; no ROCm runner established',
            'limitations': ['Historical PR gold is not a gfx90a speed claim.',
                            'Offline patch identity and applicability do not establish numerical parity, compilation, execution or performance.',
                            'Public PRs and patches expose answers; no held-out cohort.',
                            'Source snapshots require the referenced git object database.'],
            'tasks': rows, 'accounting': account(rows)}


def account(rows):
    return {'total': len(rows), 'extraction_failures': sum(r['extraction'] != 'pass' for r in rows),
            'validation_failures': sum(r['extraction'] == 'pass' and
                                       (r['validation']['diff'] != 'pass' or
                                        r['validation']['syntax'] != 'pass') for r in rows),
            'execution_not_run': sum(r['validation'].get('execution') == 'not_run' for r in rows),
            'regressions': sum(r['validation'].get('regression') is True for r in rows),
            'regression_unknown': sum(r['validation'].get('regression') == 'unknown' for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(mine(args.repo), indent=2) + '\n')


if __name__ == '__main__':
    main()
