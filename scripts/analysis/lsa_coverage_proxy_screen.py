#!/usr/bin/env python3
"""Offline scorer coverage screen; synthetic diagnostics never authorize deployment.

Compatible NPZ: selected_lse, all_lse and error arrays of identical [step, head]
shape; error is a paired dense-vs-sparse error. Threshold is explicit CLI policy.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOTS = (Path('/mnt/raid0/llm/tmp/lsa_rehab_20261211'),
         Path('/mnt/raid0/llm/tmp/qsa_topk_traces_20261212'))


def coverage(selected_lse, all_lse):
    selected, total = np.broadcast_arrays(np.asarray(selected_lse, dtype=float),
                                          np.asarray(all_lse, dtype=float))
    if not np.all(np.isfinite(selected)) or not np.all(np.isfinite(total)):
        raise ValueError('LSE values must be finite')
    if np.any(selected > total + 1e-12):
        raise ValueError('selected LSE exceeds all LSE')
    return np.exp(np.minimum(selected - total, 0))


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.exp(x - m).sum(axis=axis))


def auroc(labels, scores):
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.size != scores.size or not np.all(np.isfinite(scores)):
        raise ValueError('invalid labels or scores')
    n = labels.sum()
    if not n or n == len(labels):
        return None
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[labels].sum() - n * (n + 1) / 2) / (n * (len(labels) - n)))


def metrics(c, error, error_threshold, thresholds=(0.9, 0.95, 0.99)):
    c, error = np.asarray(c).ravel(), np.asarray(error).ravel()
    if c.size != error.size or not c.size or not np.all(np.isfinite(error)):
        raise ValueError('invalid paired error')
    bad = error > error_threshold
    return {'samples': int(c.size), 'bad_samples': int(bad.sum()),
            'error_threshold': error_threshold, 'auroc_bad_vs_one_minus_coverage': auroc(bad, 1-c),
            'thresholds': {str(t): {'accepted': int((c >= t).sum()),
                'false_accept_rate_among_bad': float(np.mean(c[bad] >= t)) if bad.any() else None,
                'bad_fraction_among_accepted': float(np.mean(bad[c >= t])) if (c >= t).any() else None}
                for t in thresholds}}


def timing(n=32768, heads=8, repeats=15):
    rng = np.random.default_rng(42)
    q = rng.normal(size=(heads, 32))
    keys = rng.normal(size=(n, 32))
    scores = q @ keys.T
    selected = lse(scores[:, :max(1, n // 8)])
    total = lse(scores)
    def measure(fn):
        fn()
        times = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            times.append(time.perf_counter_ns() - start)
        return float(np.median(times))
    full = measure(lambda: q @ keys.T)
    extra = measure(lambda: coverage(selected, total))
    return {'full_score_pass_median_ns': full, 'coverage_from_precomputed_lse_median_ns': extra,
            'overhead_percent': 100 * extra / full, 'repeats': repeats,
            'scope': 'NumPy CPU microbenchmark; excludes computing both LSEs and production integration'}


def inspect(roots=ROOTS, error_threshold=0.01):
    files, compatible = [], []
    for root in map(Path, roots):
        if not root.exists():
            files.append({'path': str(root), 'status': 'missing'})
            continue
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix not in ('.npz', '.json', '.jsonl', '.bin'):
                continue
            item = {'path': str(path), 'bytes': path.stat().st_size}
            if path.suffix == '.npz':
                try:
                    with np.load(path, allow_pickle=False) as d:
                        item['arrays'] = {k: list(d[k].shape) for k in d.files}
                        if {'selected_lse', 'all_lse', 'error'} <= set(d.files):
                            a, b, e = (d[k] for k in ('selected_lse', 'all_lse', 'error'))
                            if a.ndim != 2 or a.shape != b.shape or a.shape != e.shape:
                                raise ValueError('expected matching [step, head] arrays')
                            compatible.append({'path': str(path), **metrics(coverage(a, b), e, error_threshold)})
                except (ValueError, OSError) as exc:
                    item['error'] = str(exc)
            elif path.suffix == '.jsonl':
                with path.open() as f:
                    rows = [json.loads(line) for line in f if line.strip()]
                item['record_types'] = sorted({str(r.get('record_type')) for r in rows})
                item['keys'] = sorted(set().union(*(r.keys() for r in rows)))
                item['records'] = len(rows)
            elif path.suffix == '.json':
                try:
                    obj = json.loads(path.read_text())
                    item['top_level_keys'] = sorted(obj) if isinstance(obj, dict) else None
                except (ValueError, OSError) as exc:
                    item['error'] = str(exc)
            else:
                item['schema'] = 'QSA top-k int32 indices, no scores' if 'topk' in path.name else 'binary map, no paired head logits'
            files.append(item)
    return {'files': files, 'compatible': compatible,
            'verdict': 'EVALUATED' if compatible else 'BLOCKED_MISSING_HEAD_LOGITS'}


def synthetic():
    rng = np.random.default_rng(20261215)
    result = []
    for n in (32768, 65536):
        for kind in ('spike', 'flat', 'heavy_tail'):
            # Eight heads, top 1/8 selected by a noisy scorer; attention and scorer differ.
            att = rng.normal(0, {'spike': 1.0, 'flat': 0.1, 'heavy_tail': 1.8}[kind], (8, n))
            if kind == 'spike':
                att[:, :64] += 8
            scorer = att + rng.normal(0, 0.7, att.shape)
            idx = np.argpartition(scorer, -n // 8, axis=1)[:, -n // 8:]
            proxy = coverage(lse(np.take_along_axis(scorer, idx, axis=1)), lse(scorer))
            true = coverage(lse(np.take_along_axis(att, idx, axis=1)), lse(att))
            result.append({'context': n, 'heads': 8, 'distribution': kind,
                           'proxy_coverage': proxy.tolist(), 'attention_coverage': true.tolist(),
                           **metrics(proxy, 1-true, 0.5)})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--dump-dir', action='append', help='additional captured NPZ directory')
    p.add_argument('--error-threshold', type=float, default=0.01,
                   help='bad error threshold; must be calibrated for the captured error metric')
    args = p.parse_args()
    real = inspect((*ROOTS, *(args.dump_dir or [])), args.error_threshold)
    bench = timing()
    # Each compatible capture must independently satisfy both conditions.
    if real['compatible']:
        real['verdict'] = 'GO' if all(x['auroc_bad_vs_one_minus_coverage'] is not None and
            x['auroc_bad_vs_one_minus_coverage'] >= 0.85 for x in real['compatible']) and bench['overhead_percent'] <= 2 else 'DROP'
    receipt = {'id': 'LSA-COVERAGE-PROXY-SCREEN-1', 'real_dumps': real,
               'synthetic_diagnostics': synthetic(), 'timing': bench,
               'gate': {'auroc_min': 0.85, 'overhead_percent_max': 2},
               'limitations': 'Synthetic omitted attention mass is an error proxy, not KLD. Timing excludes LSE production; GO requires production overhead validation. Qwen head-level over-accept risk requires paired captures.',
               'capture_needed': 'Capture per-step per-head scorer selected/all LSE and aligned dense-vs-sparse error, with error metric and threshold calibrated, before LSA-CPU-COVERAGE-GATE-1.'}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'verdict': real['verdict'], 'compatible': len(real['compatible']), 'overhead_percent': bench['overhead_percent']}))


if __name__ == '__main__':
    main()
