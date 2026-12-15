#!/usr/bin/env python3
"""Offline AP-29b replay. No inference and no production writes.

Specification (closes apr2 ranking ambiguity): gates are inclusive and jointly
mandatory; selection abstains if no survivor. Pareto layers minimize recorded
cost and maximize speed; within each layer order by quality descending, cost
ascending, speed descending, reliability descending, then source-line identity.
Gate failures appear only in diagnostic full permutations, never selections.
Chapter-08 uses clamp(q-lambda*max(0,ratio-1),-1,1) for q>0,
otherwise clamp(q,-1,1). Legacy quality is normalized from 0..3 to 0..1;
metric-v2 quality is already 0..1. Legacy ratio=seed median speed / speed
is ONLY a trial speed proxy, not measured role cost. The original replay's
1-speed/baseline penalty is retained as a separately named diagnostic.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path('/mnt/raid0/llm/epyc-orchestrator')
LAMBDAS = (0, 0.05, 0.15, 0.3, 0.5, 1.0)


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def era(row):
    e = row.get('eval_details')
    e = e if isinstance(e, dict) else {}
    return (row.get('metric_schema_version'), e.get('objective_policy_live'),
            e.get('speed_metric_mode'))


def role_priced_ratio(e):
    """sum(actual role elapsed)/sum(tokens/baseline_tps) over roles with a positive
    numeric baseline. Roles lacking a baseline are unpriced and excluded; returns
    (ratio|None, unpriced_roles)."""
    t, s, b = (e.get(k) for k in ('per_role_tokens', 'per_role_elapsed_s', 'baseline_tps'))
    if not all(isinstance(x, dict) for x in (t, s, b)):
        return None, []
    priced = [k for k in sorted(t) if number(t[k]) and t[k] > 0 and number(s.get(k))
              and s[k] >= 0 and number(b.get(k)) and b[k] > 0]
    unpriced = [k for k in sorted(t) if k not in priced and number(t[k]) and t[k] > 0]
    exp = sum(t[k]/b[k] for k in priced)
    return (sum(s[k] for k in priced)/exp if exp > 0 else None), unpriced


def quantile(values, p):
    a = sorted(values)
    x = (len(a)-1)*p
    lo = int(x)
    return a[lo] + (a[min(lo+1, len(a)-1)]-a[lo])*(x-lo)


def scalarized(q, ratio, lam):
    return max(-1, min(1, q-lam*max(0, ratio-1) if q > 0 else q))


def passes(r, q, rel):
    return r['quality'] >= q and r['reliability'] >= rel


def lexicographic(rows, q, rel):
    remaining = [r for r in rows if passes(r, q, rel)]
    result = []
    while remaining:
        front = [a for a in remaining if not any(
            b['cost'] <= a['cost'] and b['speed'] >= a['speed']
            and (b['cost'] < a['cost'] or b['speed'] > a['speed'])
            for b in remaining)]
        result.extend(sorted(front, key=lambda r: (
            -r['quality'], r['cost'], -r['speed'], -r['reliability'], r['id'])))
        ids = {r['id'] for r in front}
        remaining = [r for r in remaining if r['id'] not in ids]
    return result


def agreement(a, b):
    if len(a) != len(b) or set(a) != set(b) or len(set(a)) != len(a):
        raise ValueError('rankings must be permutations of unique identities')
    n = len(a)
    pos = {v: i for i, v in enumerate(b)}
    inv = sum(pos[a[i]] > pos[a[j]] for i in range(n) for j in range(i+1, n))
    return {'kendall_tau': 1-4*inv/(n*(n-1)) if n > 1 else None,
            'spearman_rho': 1-6*sum((i-pos[v])**2 for i, v in enumerate(a))
            /(n*(n*n-1)) if n > 1 else None,
            'overlap': {str(k): {'count': len(set(a[:k]) & set(b[:k])),
                                  'denominator': min(k, n)} for k in (1, 5, 10)}}


def audit(paths):
    counts = Counter()
    shard_counts = defaultdict(Counter)
    groups = defaultdict(list)
    sources = []
    v2 = []
    for path in paths:
        raw = path.read_bytes()
        sources.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
                        'lines': len(raw.splitlines())})
        for line_no, line in enumerate(raw.splitlines(), 1):
            identity = f'{path.name}:{line_no}'
            try:
                r = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                counts[('invalid_json', 'null')] += 1
                continue
            if not isinstance(r, dict):
                counts[('non_object', 'null')] += 1
                continue
            e = r.get('eval_details') or {}
            e = e if isinstance(e, dict) else {}
            ver = r.get('metric_schema_version')
            if number(ver) and ver >= 2:
                v2.append({'id': identity, 'era': era(r),
                           'cost_fields': {k: r.get(k, e.get(k)) for k in
                                           ('cost', 'cost_ratio', 'actual_elapsed',
                                            'expected_elapsed', 'role_cost')}})
            status = 'valid'
            if r.get('bug_corrupted_by'):
                status = 'corrupted'
            elif not isinstance(e, dict) or not e:
                status = 'missing_evaluation'
            elif not all(number(r.get(k)) for k in ('quality', 'reliability', 'speed', 'cost')):
                status = 'invalid_metrics'
            elif r['speed'] <= 0 or r['cost'] < 0:
                status = 'nonpositive_speed_or_negative_cost'
            elif not number(ver) or ver < 1 or not all(era(r)[1:]):
                status = 'unknown_era'
            counts[(status, json.dumps(era(r)))] += 1
            shard_counts[str(path)][(status, json.dumps(era(r)))] += 1
            if status != 'valid':
                continue
            r = dict(r, id=identity)
            r['quality'] /= 3 if ver == 1 else 1
            # metric-v2 quality is unclamped (observed >1); Chapter-08 clamps the scalar.
            if r['quality'] < 0 or (ver == 1 and r['quality'] > 1) or not 0 <= r['reliability'] <= 1:
                counts[('out_of_range', json.dumps(era(r)))] += 1
                counts[(status, json.dumps(era(r)))] -= 1
                continue
            groups[era(r)].append(r)
    for source in sources:
        source['partitions'] = [dict(status=s, era=json.loads(e), count=n)
                                for (s, e), n in sorted(shard_counts[source['path']].items())]
    return groups, [{'status': s, 'era': json.loads(e), 'count': n}
                    for (s, e), n in sorted(counts.items()) if n], sources, v2


def replay(groups):
    output = []
    for key, rows in sorted(groups.items(), key=lambda x: str(x[0])):
        rows.sort(key=lambda r: (r.get('timestamp') or '', r['id']))
        seed = rows[:5]
        baseline = statistics.median(r['speed'] for r in seed)
        for gate in ('median', 'p75', 'p90', 'era_baseline'):
            sample = seed if gate == 'era_baseline' else rows
            p = {'median': .5, 'p75': .75, 'p90': .9, 'era_baseline': .5}[gate]
            q, rel = (quantile([r[k] for r in sample], p)
                      for k in ('quality', 'reliability'))
            lexi = lexicographic(rows, q, rel)
            failed = sorted([r for r in rows if not passes(r, q, rel)],
                            key=lambda r: (-r['quality'], -r['reliability'], r['id']))
            full = lexi+failed
            for lam in LAMBDAS:
                ratios = {}
                for r in rows:
                    e = r['eval_details']
                    if key[0] == 1:
                        ratio = baseline/r['speed']
                    else:
                        actual = r.get('actual_elapsed', e.get('actual_elapsed'))
                        expected = r.get('expected_elapsed', e.get('expected_elapsed'))
                        ratio = actual/expected if (number(actual) and actual >= 0
                                                    and number(expected) and expected > 0) else None
                        if ratio is None:
                            ratio = role_priced_ratio(e)[0]
                    ratios[r['id']] = ratio
                if any(v is None for v in ratios.values()):
                    output.append({'era': key, 'gate': gate, 'lambda': lam,
                                   'status': 'unmeasured_cost_abstain'})
                    continue
                scalar = sorted(rows, key=lambda r: (
                    -scalarized(r['quality'], ratios[r['id']], lam), r['id']))
                metric = agreement([r['id'] for r in full], [r['id'] for r in scalar])
                # Selection overlap uses eligible trials only, not diagnostic failures.
                metric['eligible_top_overlap'] = {
                    str(k): len({r['id'] for r in lexi[:k]} &
                                {r['id'] for r in scalar[:k]}) for k in (1, 5, 10)}
                regret = {}
                for name, order in (('lexicographic', lexi), ('scalarized', scalar)):
                    regret[name] = ({'quality': max(r['quality'] for r in rows)-order[0]['quality'],
                                     'speed': max(r['speed'] for r in rows)-order[0]['speed'],
                                     'cost': order[0]['cost']-min(r['cost'] for r in rows)}
                                    if order else None)
                output.append(dict(era=key, n=len(rows), gate=gate, gate_quality=q,
                                   gate_reliability=rel, baseline_speed=baseline,
                                   cost_instrument='trial_speed_proxy' if key[0] == 1
                                   else 'role_priced_elapsed_over_tokens_per_baseline_tps',
                                   distinct_recorded_costs=len({r['cost'] for r in rows}),
                                   survivors=len(lexi), **{'lambda': lam}, **metric,
                                   scalar_top10_gate_violations=sum(
                                       not passes(r, q, rel) for r in scalar[:10]),
                                   scalar_top1_gate_violation=not passes(scalar[0], q, rel),
                                   regret=regret,
                                   scalar_top10=[r['id'] for r in scalar[:10]],
                                   lexi_top10=[r['id'] for r in lexi[:10]],
                                   original_proxy_top1=min(rows, key=lambda r: (
                                       -(r['quality']-lam*max(0, 1-r['speed']/baseline)),
                                       r['id']))['id']))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    shards = [args.root/'orchestration'/n for n in
              ('autopilot_journal.jsonl', 'autopilot_journal_1.jsonl')]
    groups, counts, sources, v2 = audit(shards)
    # Inspect all log files, including non-json extensions, for schema declarations.
    log_hits = []
    log_inventory = []
    for path in sorted((args.root/'logs').rglob('*')):
        if not path.is_file():
            continue
        raw = path.read_bytes()
        log_inventory.append({'path': str(path), 'bytes': len(raw),
                              'sha256': hashlib.sha256(raw).hexdigest()})
        if b'metric_schema_version' in raw:
            for i, line in enumerate(raw.splitlines(), 1):
                if b'metric_schema_version' not in line:
                    continue
                import re
                if re.search(rb'metric_schema_version["\'\s:=]+(?:[2-9]|[1-9][0-9]+)(?![0-9])', line):
                    log_hits.append({'path': str(path), 'line': i,
                                     'text': line.decode(errors='replace')})
    results = replay(groups)
    unsafe = any(r.get('scalar_top10_gate_violations', 0) for r in results)
    verdict = 'KEEP_LEXICOGRAPHIC' if unsafe or v2 or log_hits else (
        'EQUIVALENT_LEGACY_AWAITS_METRIC_V2')
    receipt = {'task': 'AP-29b', 'specification': __doc__, 'sources': sources,
               'audit': counts, 'metric_v2_rows': v2, 'log_v2_declarations': log_hits,
               'logs_scanned': len(log_inventory),
               'log_inventory_sha256': hashlib.sha256(json.dumps(log_inventory,
                                                                sort_keys=True).encode()).hexdigest(),
               'verdict': verdict,
               'reason': 'Retain hard gates if any scalar top-10 violates them; no promotion '
               'on unmeasured cost. No v2 means measured cost axis awaits post-hold trials. '
               'Legacy equivalence label means insufficient measured-cost evidence, not rank identity.',
               'regret_definition': 'Top-1 marginal opportunity loss vs era ideal; quality normalized, '
               'speed native era units, cost recorded journal units (legacy placeholder, not role cost).',
               'limitations': 'Descriptive in-sample quantile sensitivity, not causal validation; '
               'baseline is first five valid positive-speed era rows. Log declarations are candidates '
               'and never pooled into trial rankings. No KEEP_SCALARIZED promotion without measured '
               'cost and operator review. Full-rank overlaps include gate failures; eligible overlaps do not.',
               'results': results}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'verdict': verdict, 'v2_rows': len(v2), 'log_hits': len(log_hits),
                      'comparisons': len(results), 'audit': counts}))


if __name__ == '__main__':
    main()
