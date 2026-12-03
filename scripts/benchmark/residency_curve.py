#!/usr/bin/env python3
"""Offline cross-domain static expert residency and window stationarity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from placement_replay import int_list, load_trace


def frequency(ids, experts):
    out = np.zeros((ids.shape[1], experts), dtype=np.int64)
    for layer in range(ids.shape[1]):
        values = ids[:, layer].ravel()
        out[layer] = np.bincount(values[values >= 0], minlength=experts)
    return out


def ordered(freq):
    return np.argsort(-freq.ravel(), kind='stable')


def calculate(train, evaluation, eval_rows, experts, ks, window):
    train_freq = frequency(train, experts)
    eval_freq = frequency(evaluation, experts)
    if not eval_freq.sum():
        raise ValueError('evaluation contains no expert selections')
    n_layers = train.shape[1]
    ranking = ordered(train_freq)
    curve = {
        str(k): float(eval_freq.ravel()[ranking[:min(k * n_layers, eval_freq.size)]].sum() / eval_freq.sum())
        for k in ks
    }
    boundaries = np.r_[0, np.flatnonzero(
        (eval_rows['sample_id'][1:] != eval_rows['sample_id'][:-1]) |
        (eval_rows['step'][1:] != eval_rows['step'][:-1]) |
        (eval_rows['phase'][1:] != eval_rows['phase'][:-1])) + 1, len(eval_rows)]
    windows = [frequency(evaluation[boundaries[i]:boundaries[min(i + window, len(boundaries) - 1)]],
                         experts) for i in range(0, len(boundaries) - 1, window)]
    stationarity = {}
    for k in ks:
        budget = min(k * n_layers, eval_freq.size)
        sets = [set(ordered(w)[:budget]) for w in windows]
        pairs = []
        for left, right in zip(sets, sets[1:]):
            overlap = len(left & right)
            pairs.append({'jaccard': overlap / len(left | right), 'recall_at_k': overlap / len(left)})
        stationarity[str(k)] = {'pairs': pairs,
                                'jaccard': float(np.mean([p['jaccard'] for p in pairs])) if pairs else None,
                                'recall_at_k': float(np.mean([p['recall_at_k'] for p in pairs])) if pairs else None}
    h53 = float(eval_freq.ravel()[ranking[:min(53 * n_layers, eval_freq.size)]].sum() / eval_freq.sum())
    decision = 'OPEN_CAFE7' if h53 >= 0.30 else 'CLOSE_CAFE7' if h53 < 0.23 else 'BORDERLINE'
    return {'ref_experts': experts, 'n_layers': n_layers, 'h': curve, 'h_53': h53,
            'stationarity_jaccard': stationarity, 'decision': decision,
            'train_rows': len(train), 'eval_rows': len(evaluation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-trace', required=True)
    parser.add_argument('--eval-trace')
    parser.add_argument('--k-list', type=int_list, default=[39, 53, 63])
    parser.add_argument('--ref-experts', type=int, required=True)
    parser.add_argument('--window-steps', type=int, default=1000)
    parser.add_argument('--json-out', required=True)
    a = parser.parse_args()
    if min(a.ref_experts, a.window_steps) <= 0:
        parser.error('ref-experts and window-steps must be positive')
    train, train_rows = load_trace(a.train_trace, a.ref_experts)
    if a.eval_trace:
        evaluation, eval_rows = load_trace(a.eval_trace, a.ref_experts)
    else:
        boundaries = np.r_[0, np.flatnonzero(
            (train_rows['sample_id'][1:] != train_rows['sample_id'][:-1]) |
            (train_rows['step'][1:] != train_rows['step'][:-1]) |
            (train_rows['phase'][1:] != train_rows['phase'][:-1])) + 1, len(train_rows)]
        split = boundaries[(len(boundaries) - 1) // 2]
        evaluation, eval_rows = train[split:], train_rows[split:]
        train = train[:split]
    if not len(train) or not len(evaluation) or train.shape[1] != evaluation.shape[1]:
        parser.error('both domains need rows and matching layer counts')
    result = calculate(train, evaluation, eval_rows, a.ref_experts, a.k_list, a.window_steps)
    Path(a.json_out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
