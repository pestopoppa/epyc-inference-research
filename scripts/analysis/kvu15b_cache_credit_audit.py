#!/usr/bin/env python3
"""Offline audit of admission cache credits against server cache counters."""
import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


def debug_record(record):
    """Recognize explicit debug flags and population labels."""
    def flagged(value):
        if isinstance(value, dict):
            return any((str(k).lower() == 'slots_debug' and bool(v)) or flagged(v)
                       for k, v in value.items())
        if isinstance(value, list):
            return any(flagged(v) for v in value)
        return isinstance(value, str) and value.upper() == 'SLOTS_DEBUG'
    return flagged(record)


def load_records(paths):
    records, seen = [], set()
    counts = Counter()
    for path in paths:
        with open(path, encoding='utf-8') as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                counts['input_lines'] += 1
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc
                key = r.get('record_id') or r.get('record_sha256')
                if key and key in seen:
                    counts['duplicates'] += 1
                    continue
                if key:
                    seen.add(key)
                else:
                    counts['without_identity'] += 1
                if debug_record(r):
                    counts['slots_debug_excluded'] += 1
                    continue
                records.append(r)
    counts['included'] = len(records)
    return records, dict(counts)


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def cached_tokens(r):
    value = (r.get('timings') or {}).get('cache_n')
    return value if value is not None else (r.get('result') or {}).get('cached_prompt_tokens')


def summarize(records):
    credited = [r for r in records if (r.get('kv_admission') or {}).get('cache_credited') is True]
    valid = [r for r in credited if isinstance(cached_tokens(r), (int, float))
             and isinstance((r.get('kv_admission') or {}).get('cache_credited_tokens'), (int, float))
             and r['kv_admission']['cache_credited_tokens'] > 0]
    misses = [r for r in valid if cached_tokens(r) < r['kv_admission']['cache_credited_tokens']]
    shortfalls = [r['kv_admission']['cache_credited_tokens'] - cached_tokens(r) for r in misses]
    ratios = [s / r['kv_admission']['cache_credited_tokens'] for s, r in zip(shortfalls, misses)]
    reasons, sources = Counter(), Counter()
    for r in records:
        a = r.get('kv_admission') or {}
        unavailable = a.get('cache_credit_unavailable')
        if isinstance(unavailable, dict):
            reasons.update(f'{k}: {v}' for k, v in unavailable.items() if v is not None)
        elif unavailable:
            reasons[str(unavailable)] += 1
        if a.get('cache_credited') is True:
            sources[str(a.get('cache_credit_source') or 'unknown')] += 1
    return {'total_calls': len(records), 'credited_calls': len(credited),
            'comparable_credited_calls': len(valid), 'uncomparable_credited_calls': len(credited)-len(valid),
            'miss_count': len(misses), 'miss_rate': len(misses)/len(valid) if valid else None,
            'exact_zero_cache_misses': sum(cached_tokens(r) == 0 for r in misses),
            'shortfall_tokens_median': median(shortfalls) if shortfalls else None,
            'shortfall_tokens_p90': percentile(shortfalls, .9),
            'shortfall_ratio_median': median(ratios) if ratios else None,
            'shortfall_ratio_p90': percentile(ratios, .9),
            'unavailability_reasons': dict(sorted(reasons.items())),
            'credit_sources': dict(sorted(sources.items()))}


def windows(records):
    credited = [r for r in records if (r.get('kv_admission') or {}).get('cache_credited') is True]
    def timestamp(r):
        value = r.get('ts_start') or r.get('ts_end')
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
        except (ValueError, TypeError, AttributeError, OSError):
            return None
    ordered = sorted(((timestamp(r), i, r) for i, r in enumerate(credited) if timestamp(r) is not None),
                     key=lambda x: (x[0], x[1]))
    half = len(ordered) // 2
    # For odd populations, omit the middle call to keep equal, chronological windows.
    groups = [ordered[:half], ordered[len(ordered)-half:] if half else []]
    result = []
    for group in groups:
        stats = summarize([item[2] for item in group])
        stats['start'] = (group[0][2].get('ts_start') or group[0][2].get('ts_end')) if group else None
        stats['end'] = (group[-1][2].get('ts_start') or group[-1][2].get('ts_end')) if group else None
        result.append(stats)
    return {'windows': result, 'missing_timestamp': len(credited)-len(ordered),
            'middle_call_omitted': len(ordered) % 2}


def audit(paths):
    records, counts = load_records(paths)
    ports, roles = defaultdict(list), defaultdict(list)
    for r in records:
        ports[str((r.get('server') or {}).get('port', 'unknown'))].append(r)
        roles[str(r.get('role') or (r.get('caller') or {}).get('role') or 'unknown')].append(r)
    for port in ('8070', '8083', '8074'):
        ports[port]  # Ensure requested ports appear even without records.
    by_port = {p: {**summarize(rs), **windows(rs)} for p, rs in sorted(ports.items())}
    by_role = {role: {**summarize(rs), **windows(rs)} for role, rs in sorted(roles.items())}
    verdict = {}
    for port in ('8083', '8070'):
        stats = by_port[port]
        ws = stats['windows']
        persistent = all(w['miss_rate'] is not None and w['miss_rate'] > .05 for w in ws)
        sufficient = stats['credited_calls'] >= 200 and all(w['comparable_credited_calls'] > 0 for w in ws)
        verdict[port] = {'meets_200_credited_calls': stats['credited_calls'] >= 200,
                         'two_window_persistence_above_5_percent': persistent,
                         'sufficient_for_verdict': sufficient,
                         'recommendation': ('Consider narrowing or removing fp_history credit' if sufficient and persistent
                                            else 'Insufficient evidence for a persistent-threshold recommendation' if not sufficient
                                            else 'Two-window threshold not exceeded')}
    return {'inputs': [str(p) for p in paths], 'counts': counts, 'overall': summarize(records),
            'by_port': by_port, 'by_role': by_role, 'verdict': verdict,
            'method': 'Miss rate uses comparable credited calls; shortfalls and ratios summarize misses. P90 uses linear interpolation. Equal chronological windows omit the middle call when odd and exclude missing timestamps.'}


def markdown(report):
    lines = ['# KVU-15b cache-credit miss audit', '', report['method'], '',
             f"Included {report['counts']['included']} records; duplicates {report['counts'].get('duplicates', 0)}; SLOTS_DEBUG excluded {report['counts'].get('slots_debug_excluded', 0)}.", '',
             '| Port | Calls | Credited | Comparable | Misses | Miss rate | Zero-cache misses | Window miss rates |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    def pct(v):
        return f'{v:.1%}' if v is not None else 'n/a'
    for port in ('8070', '8083', '8074'):
        s = report['by_port'][port]
        w = ' / '.join(pct(x['miss_rate']) for x in s['windows'])
        lines.append(f"| :{port} | {s['total_calls']} | {s['credited_calls']} | {s['comparable_credited_calls']} | {s['miss_count']} | {pct(s['miss_rate'])} | {s['exact_zero_cache_misses']} | {w} |")
    lines += ['', '## Verdict', '']
    for port, v in report['verdict'].items():
        lines.append(f"- :{port}: >=200 credited calls: {'yes' if v['meets_200_credited_calls'] else 'no'}; both windows >5%: {'yes' if v['two_window_persistence_above_5_percent'] else 'no'}; {v['recommendation']}.")
    lines += ['', 'Detailed port and role statistics, shortfalls, sources, unavailability reasons, and window counts are in the JSON report.', '']
    return '\n'.join(lines)


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            name = f.name
            f.write(content)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--json', required=True, type=Path)
    parser.add_argument('--markdown', required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.inputs)
    atomic_write(args.json, json.dumps(report, indent=2, sort_keys=True) + '\n')
    atomic_write(args.markdown, markdown(report))


if __name__ == '__main__':
    main()
