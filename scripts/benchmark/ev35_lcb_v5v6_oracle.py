#!/usr/bin/env python3
"""Validate the offline LCB v5/v6 hard slice and trusted synthetic scorer controls.

Private cases in the audited cache are base64(zlib(protocol-4 pickle(JSON string))).
Only the observed literal-string pickle opcode sequence is accepted; no pickle is
executed. Dataset cases are validated and counted, never executed by this script.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import pickletools
import zlib

try:
    from scripts.benchmark.code_exec_scorer import score_code, score_functional
except ModuleNotFoundError:
    from code_exec_scorer import score_code, score_functional

DATA = Path('/mnt/raid0/llm/datasets/livecodebench_v5_v6')
CUTOFF = date(2024, 4, 1)
HASHES = {
    'test5.jsonl': '7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214',
    'test6.jsonl': 'bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5',
}


def decode_cases(value, *, private=False):
    """Decode JSON cases or the cache's strictly literal pickle, without unpickling."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            if not private:
                raise ValueError('invalid public JSON') from None
            try:
                packed = base64.b64decode(value, validate=True)
                stream = zlib.decompressobj()
                raw = stream.decompress(packed, 256 * 1024 * 1024 + 1)
                if len(raw) > 256 * 1024 * 1024 or not stream.eof or stream.unused_data:
                    raise ValueError('invalid or oversized compressed data')
                ops = list(pickletools.genops(raw))
                names = [op.name for op, _, _ in ops]
                if names not in ([ 'PROTO', string_op, 'MEMOIZE', 'STOP']
                                 for string_op in ('BINUNICODE', 'SHORT_BINUNICODE')) and names not in (
                                     ['PROTO', 'FRAME', string_op, 'MEMOIZE', 'STOP']
                                     for string_op in ('BINUNICODE', 'SHORT_BINUNICODE')):
                    raise ValueError('unsupported pickle shape')
                if ops[0][1] != 4 or ops[-1][2] != len(raw) - 1:
                    raise ValueError('invalid pickle framing')
                if 'FRAME' in names and ops[1][1] != len(raw) - 11:
                    raise ValueError('invalid pickle frame')
                value = json.loads(next(arg for op, arg, _ in ops if op.name in ('BINUNICODE', 'SHORT_BINUNICODE')))
            except (ValueError, TypeError, binascii.Error, zlib.error, UnicodeError) as exc:
                raise ValueError('invalid private cases') from exc
    if not isinstance(value, list) or not value:
        raise ValueError('cases must be a nonempty list')
    for case in value:
        if (not isinstance(case, dict) or not isinstance(case.get('input'), str)
                or not isinstance(case.get('output'), str)
                or case.get('testtype') not in ('stdin', 'functional')):
            raise ValueError('invalid test case')
    return value


def selected_row(row):
    if not isinstance(row, dict) or not isinstance(row.get('difficulty'), str):
        raise ValueError('missing difficulty')
    if row['difficulty'] != 'hard':
        return None
    try:
        day = date.fromisoformat(row['contest_date'][:10])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('invalid hard contest_date') from exc
    if day < CUTOFF:
        return None
    for key in ('question_id', 'question_title'):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f'missing {key}')
    if not isinstance(row.get('starter_code'), str):
        raise ValueError('missing starter_code')
    public = decode_cases(row.get('public_test_cases'))
    private = decode_cases(row.get('private_test_cases'), private=True)
    types = {case['testtype'] for case in public + private}
    if len(types) != 1:
        raise ValueError('mixed test types')
    kind = types.pop()
    if bool(row['starter_code'].strip()) != (kind == 'functional'):
        raise ValueError('starter_code and testtype disagree')
    if kind == 'functional':
        try:
            metadata = json.loads(row['metadata'])
            if not isinstance(metadata.get('func_name'), str) or not metadata['func_name'].strip():
                raise ValueError('missing func_name')
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError('invalid functional metadata') from exc
    return kind, len(public), len(private)


def inspect_file(path):
    digest = hashlib.sha256()
    kinds = Counter()
    counts = Counter()
    ids = set()
    with path.open('rb') as f:
        for number, line in enumerate(f, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                result = selected_row(row)
                if result is None:
                    continue
                if row['question_id'] in ids:
                    raise ValueError('duplicate question_id')
                ids.add(row['question_id'])
                kind, public, private = result
                kinds[kind] += 1
                counts['public'] += public
                counts['private'] += private
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc
    return {'path': str(path), 'sha256': digest.hexdigest(),
            'hard_count': len(ids), 'testtype': {k: kinds[k] for k in ('stdin', 'functional')},
            'test_cases': {'public': counts['public'], 'private': counts['private'],
                           'total': counts['public'] + counts['private']},
            'decoded_problems': len(ids), 'decode_success_rate': 1.0 if ids else None}


def oracle_controls():
    tests = [{'input': 'hello\n', 'output': 'hello\n'}, {'input': '42\n', 'output': '42\n'}]
    opts = {'timeout': 3, 'cpu_s': 2, 'mem_mb': 256}
    good = score_code('import sys\nprint(sys.stdin.read(), end="")', tests, **opts)
    bad = score_code('print("wrong")', tests, **opts)
    check = 'def check(candidate):\n    assert candidate(42) == 42\n    assert candidate("x") == "x"'
    fg = score_functional('def identity(x):\n    return x', check, 'identity', **opts)
    fb = score_functional('def identity(x):\n    return None', check, 'identity', **opts)
    result = {'stdin_positive': good['correct'], 'stdin_negative_rejected': not bad['correct'],
              'stdin_negative_passed_cases': bad['passed'], 'stdin_negative_total_cases': bad['total'],
              'functional_positive': fg, 'functional_negative_rejected': not fb,
              'false_positive_rate': (bad['passed'] + int(fb)) / (bad['total'] + 1)}
    if not all((good['correct'], bad['passed'] == 0, fg, not fb)):
        raise RuntimeError(f'oracle controls failed: {result}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    files = [inspect_file(DATA / name) for name in HASHES]
    for item in files:
        name = Path(item['path']).name
        item['sha256_verified_against_window_audit'] = item['sha256'] == HASHES[name]
        if not item['sha256_verified_against_window_audit']:
            raise ValueError(f'{name}: SHA-256 mismatch')
    receipt = {'schema': 'ev35-lcb-v5v6-oracle-validation/1', 'cutoff_inclusive': CUTOFF.isoformat(),
               'private_encoding': 'base64 + zlib + protocol-4 literal-string pickle + JSON; parsed without unpickling',
               'files': files, 'synthetic_controls': oracle_controls(),
               'scope': 'Dataset cases decoded and validated only; no dataset solutions executed.'}
    args.out.write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
