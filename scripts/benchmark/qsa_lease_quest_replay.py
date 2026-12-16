#!/usr/bin/env python3
"""CPU-only reference algorithms and inventory for the QSA offline screen."""
import argparse
import json
from pathlib import Path

import numpy as np


def scores(q, keys, weights):
    return np.maximum(np.asarray(keys) @ np.asarray(q).T, 0) @ np.asarray(weights)


def lease_certificate(q0, q1, keys, w0, w1, selected):
    """Strict certificate for a frozen prefix; ties are conservatively rejected."""
    keys, q0, q1 = map(lambda x: np.asarray(x, dtype=np.float64), (keys, q0, q1))
    w0, w1 = np.asarray(w0, dtype=np.float64), np.asarray(w1, dtype=np.float64)
    selected = np.asarray(selected, dtype=int)
    if len(selected) == 0 or len(np.unique(selected)) != len(selected):
        raise ValueError("selected must be nonempty and unique")
    anchor = scores(q0, keys, w0)
    current = scores(q1, keys, w1)
    # Product difference: w1*(relu(q1.k)-relu(q0.k)) + (w1-w0)*relu(q0.k).
    drift = np.linalg.norm(q1 - q0, axis=1)
    upper = anchor + np.linalg.norm(keys, axis=1) * (np.abs(w1) @ drift)
    upper += np.maximum(keys @ q0.T, 0) @ np.abs(w1 - w0)
    omitted = np.ones(len(keys), dtype=bool)
    omitted[selected] = False
    threshold = float(np.min(current[selected]))
    envelope = float(np.max(upper[omitted])) if omitted.any() else float('-inf')
    return bool(envelope < threshold), envelope, threshold


def lease_fraction(certificates):
    values = list(certificates)
    if not values:
        return {'fraction': None, 'verdict': 'BLOCKED_NO_STEPS'}
    fraction = sum(values) / len(values)
    return {'fraction': fraction, 'verdict': 'DROP' if fraction < 0.30 else 'GO'}


def page_bounds(query, keys, page_size, mask):
    query, keys, mask = np.asarray(query), np.asarray(keys), np.asarray(mask, dtype=bool)
    if page_size <= 0 or len(keys) != len(mask):
        raise ValueError('invalid page size or mask')
    result = []
    for start in range(0, len(keys), page_size):
        page = keys[start:start + page_size][mask[start:start + page_size]]
        result.append(float(np.maximum(query * page.min(axis=0), query * page.max(axis=0)).sum()) if len(page) else float('-inf'))
    return np.asarray(result)


def screen(query, keys, values, qsa_scores, lsa_scores, page_size, budget, mask,
           sink=0, window=0, bytes_per_token=None, metadata_bytes_per_scalar=4):
    """Compare selectors under a common retrieved-token cap; report actual traffic."""
    query, keys, values = map(np.asarray, (query, keys, values))
    mask = np.asarray(mask, dtype=bool)
    n = len(keys)
    if len(mask) != n or not mask.any() or budget <= 0 or page_size <= 0:
        raise ValueError('invalid mask or budget')
    valid = np.flatnonzero(mask)
    mandatory = set(valid[valid < sink]) | set(valid[valid >= max(0, valid[-1] + 1 - window)])
    if len(mandatory) > budget:
        raise ValueError('mandatory tokens exceed budget')
    dense_scores = keys @ query
    def rank(a):
        return sorted(valid, key=lambda i: (-a[i], i))
    target = set(rank(dense_scores)[:min(budget, len(valid))])
    bounds = page_bounds(query, keys, page_size, mask)
    pages = sorted(range(len(bounds)), key=lambda p: (-bounds[p], p))
    chosen_pages = {int(i) // page_size for i in mandatory}
    def page_tokens(p):
        return set(valid[(valid >= p * page_size) & (valid < (p + 1) * page_size)])
    selected = set().union(*(page_tokens(p) for p in chosen_pages)) if chosen_pages else set()
    if len(selected) > budget:
        raise ValueError('mandatory page overfetch exceeds budget')
    for p in pages:
        tokens = page_tokens(p)
        if tokens and len(selected | tokens) <= budget:
            selected |= tokens
            chosen_pages.add(p)
    def token_select(a):
        picked = set(mandatory)
        for i in rank(np.asarray(a)):
            if len(picked) >= min(budget, len(valid)):
                break
            picked.add(int(i))
        return picked
    def attention(indices):
        ids = np.array(sorted(indices), dtype=int)
        logits = dense_scores[ids]
        weights = np.exp(logits - logits.max())
        return weights @ values[ids] / weights.sum()
    dense = attention(valid)
    logits = dense_scores[valid]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    token_bytes = bytes_per_token if bytes_per_token is not None else keys.shape[1] * keys.dtype.itemsize + values.shape[1] * values.dtype.itemsize
    table = {}
    for name, ids in [('dense', set(valid)), ('qsa', token_select(qsa_scores)), ('lsa', token_select(lsa_scores)), ('quest', selected)]:
        out = attention(ids)
        denom = np.linalg.norm(out) * np.linalg.norm(dense)
        table[name] = {'selected_tokens': sorted(map(int, ids)), 'retrieved_tokens': len(ids),
                       'kv_bytes': len(ids) * int(token_bytes),
                       'metadata_bytes': int(len(bounds) * 2 * keys.shape[1] * metadata_bytes_per_scalar) if name == 'quest' else None,
                       'topk_recall': len(ids & target) / len(target),
                       'attention_mass_recall': float(sum(probs[j] for j, i in enumerate(valid) if i in ids)),
                       'output_l2_error': float(np.linalg.norm(out - dense)),
                       'output_cosine_error': float(1 - np.dot(out, dense) / denom) if denom else None}
    table['quest']['selected_pages'] = sorted(chosen_pages)
    return table


def inventory(root):
    files = []
    for path in sorted(root.glob('*')):
        if path.suffix != '.bin':
            continue
        raw = np.fromfile(path, dtype='<i4')
        item = {'file': path.name, 'bytes': path.stat().st_size, 'fields': ['layer:int32', 'k:int32', 'selected_cell_ids:int32[k]']}
        if len(raw) % 2053 == 0:
            rows = raw.reshape(-1, 2053)
            item.update(records=len(rows), k_values=sorted(map(int, np.unique(rows[:, 1]))), layers=sorted(map(int, np.unique(rows[:, 0]))))
        files.append(item)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=Path('/mnt/raid0/llm/tmp/qsa_topk_traces_20261212'))
    parser.add_argument('--output', type=Path, default=Path('data/intake-20261216/qsa_lease_quest_offline_screen_20261216.json'))
    args = parser.parse_args()
    if not args.traces.is_dir():
        parser.error('trace directory does not exist')
    receipt = {'schema': 'epyc.qsa_lease_quest_offline_screen.v1', 'verdict': 'PARTIAL_BLOCKED',
               'DATA_COVERAGE': {'trace_directory': str(args.traces), 'files': inventory(args.traces),
                   'interpretation': 'Selected IDs only; no scores or vectors. Existing stage0 simulation is synthetic; roofline is analytical.',
                   'lease': {str(n): {'status': 'BLOCKED_MISSING_TENSORS', 'certified_fraction': None,
                       'missing': ['per-step indexer Q_ind and w', 'frozen K_ind for all eligible keys', 'causal mask and appended-key identity'],
                       'trace_present': n == 32768} for n in (32768, 262144, 720896)},
                   'quest': {'status': 'BLOCKED_MISSING_TENSORS', 'missing': ['full attention Q, K, V per query', 'causal masks and token positions', 'QSA and LSA per-token scores or selections', 'key/value precision and byte accounting', 'prompt/context split']},
                   'other_trace_depth': 131072},
               'notes': ['704K means 720896 tokens.', 'No synthetic results are model telemetry.', 'No real certified fraction or attention quality can be inferred from selected IDs.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
