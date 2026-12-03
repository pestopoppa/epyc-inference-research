#!/usr/bin/env python3
"""Offline, descriptive MoE placement replay; policies are simplified surrogates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROW = np.dtype([('sample_id', '<u4'), ('pos', '<u4'), ('step', '<u4'),
                ('spec_block', '<u2'), ('phase', 'u1'), ('acc', 'u1')])


def load_trace(path, ref_experts):
    """Return row-major IDs and row metadata, preserving actual expert IDs."""
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            ids = np.asarray(data['experts']).transpose(1, 0, 2).copy()
            rows = np.zeros(len(ids), dtype=ROW)
            for name in ('sample_id', 'pos', 'step', 'phase'):
                if name in data:
                    rows[name] = data[name]
            if 'step' not in data:
                rows['step'] = np.arange(len(ids))
    else:
        manifest = path / 'routing_trace.json'
        if not manifest.exists():
            manifest = path / 'manifest.json'
        meta = json.loads(manifest.read_text())
        layers = meta['layers']
        rows_path = path / 'routing_trace.rows.bin'
        if rows_path.stat().st_size % ROW.itemsize:
            raise ValueError('incomplete row record')
        rows = np.fromfile(rows_path, dtype=ROW)
        ids = np.fromfile(path / 'routing_trace.ids.i16', dtype='<i2')
        ids = ids.reshape(len(rows), len(layers), max(x['top_k'] for x in layers))
        for layer, info in enumerate(layers):
            if np.any(ids[:, layer, :info['top_k']] < 0) or np.any(
                ids[:, layer, :info['top_k']] >= info['n_experts']
            ) or np.any(ids[:, layer, info['top_k']:] != -1):
                raise ValueError('invalid expert IDs or padding')
    if not len(rows) or np.any(ids < -1) or np.any(ids >= ref_experts):
        raise ValueError('empty trace or expert ID outside --ref-experts')
    return ids, rows


def int_list(value):
    result = [int(x) for x in value.split(',')]
    if not result or min(result) <= 0:
        raise argparse.ArgumentTypeError('values must be positive')
    return result


def groups(rows, phase, size):
    """Chunk consecutive rows without crossing sample or phase boundaries."""
    out = []
    start = 0
    while start < len(rows):
        end = start + 1
        while (end < len(rows) and rows['sample_id'][end] == rows['sample_id'][start]
               and rows['phase'][end] == rows['phase'][start]):
            end += 1
        if rows['phase'][start] == phase:
            out.extend((i, min(i + size, end)) for i in range(start, end, size))
        start = end
    return out


def counts(ids, spans, experts):
    result = np.zeros((len(spans), ids.shape[1], experts), dtype=np.int64)
    for i, (start, end) in enumerate(spans):
        for layer in range(ids.shape[1]):
            values = ids[start:end, layer].ravel()
            result[i, layer] = np.bincount(values[values >= 0], minlength=experts)
    return result


def placement(weights, bins, replicas=0):
    copies = np.ones(len(weights), dtype=int)
    for _ in range(replicas):
        eligible = np.where(copies < bins, weights / copies, -1)
        if eligible.max() < 0:
            raise ValueError('too many replicas for distinct bins')
        copies[int(np.argmax(eligible))] += 1
    loads = np.zeros(bins)
    result = [[] for _ in weights]
    items = sorted(((weights[e] / copies[e], e) for e in range(len(weights))
                    for _ in range(copies[e])), reverse=True)
    for weight, e in items:
        available = [b for b in range(bins) if b not in result[e]]
        b = min(available, key=lambda x: (loads[x], x))
        result[e].append(b)
        loads[b] += weight
    return result


def score(x, mapping, bins):
    loads = np.zeros(bins)
    for expert in np.argsort(-x, kind='stable'):
        for _ in range(int(x[expert])):
            choices = mapping[expert]
            b = min(choices, key=lambda j: (loads[j], j))
            loads[b] += 1
    return float(loads.max() * bins / x.sum()) if x.sum() else None


def replay(X, bins, replicas, expert_bytes, window):
    rng = np.random.default_rng(42)
    names = ('deepinfer_windowed', 'eplb_global', 'oracle_exact',
             'moonep_rank_greedy', 'lplb_lp_floor', 'null_model')
    scores = {name: [] for name in names}
    for layer in range(X.shape[1]):
        steps = X[:, layer, :]
        global_map = placement(steps.sum(axis=0), bins, replicas)
        random_map = [[int(b)] for b in rng.integers(bins, size=X.shape[2])]
        for i, x in enumerate(steps):
            if not x.sum():
                continue
            history = steps[max(0, i - window):i]
            peak = history.max(axis=0) if len(history) else np.ones(len(x))
            oracle = placement(x, bins)
            # Rank greedy balances the co-activated expert loads of this step.
            rank = placement(x, bins)
            values = (score(x, placement(peak, bins), bins), score(x, global_map, bins),
                      score(x, oracle, bins), score(x, rank, bins),
                      max(1.0, float(x.max() * bins / x.sum())),
                      score(x, random_map, bins))
            for name, value in zip(names, values):
                scores[name].append(value)
    result = {name: {'per_step_max_over_mean': float(np.mean(values)) if values else None,
                     'replication_copied_bytes': int(replicas * X.shape[1] * expert_bytes)
                     if name == 'eplb_global' else 0,
                     'observations': len(values)} for name, values in scores.items()}
    practical = [result[n]['per_step_max_over_mean'] for n in
                 ('deepinfer_windowed', 'eplb_global', 'moonep_rank_greedy')
                 if result[n]['per_step_max_over_mean'] is not None]
    best = min(practical) if practical else None
    return {'arms': result, 'best_max_over_mean': best,
            'decision_ratio': 1.65 / best if best else None,
            'decision': 1.65 / best >= 1.10 if best else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', nargs='+')
    parser.add_argument('--ref-experts', type=int, required=True)
    parser.add_argument('--bins', type=int_list, default=[4, 12])
    parser.add_argument('--decode-T', type=int_list, default=[1, 3])
    parser.add_argument('--prefill-chunk', type=int, default=512)
    parser.add_argument('--window-steps', type=int, default=128)
    parser.add_argument('--replicas-per-layer', type=int, default=0)
    parser.add_argument('--expert-bytes', type=int, default=0)
    parser.add_argument('--json-out', required=True)
    a = parser.parse_args()
    if min(a.ref_experts, a.prefill_chunk, a.window_steps) <= 0 or min(a.replicas_per_layer, a.expert_bytes) < 0:
        parser.error('invalid geometry or cost')
    traces = [load_trace(p, a.ref_experts) for p in a.traces]
    results = {}
    for phase, sizes, label in ((1, a.decode_T, 'decode'), (0, [a.prefill_chunk], 'prefill')):
        for size in sizes:
            arrays = [counts(ids, groups(rows, phase, size), a.ref_experts) for ids, rows in traces]
            if len({x.shape[1] for x in arrays}) != 1:
                parser.error('traces must have the same number of layers')
            X = np.concatenate(arrays)
            results[f'{label}_{size}'] = {str(b): replay(X, b, a.replicas_per_layer,
                                                        a.expert_bytes, a.window_steps) for b in a.bins}
    Path(a.json_out).write_text(json.dumps({'ref_experts': a.ref_experts, 'results': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
