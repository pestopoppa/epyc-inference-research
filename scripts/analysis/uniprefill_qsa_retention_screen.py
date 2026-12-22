#!/usr/bin/env python3
"""Offline QSA retention feasibility screen; no inference or deployment."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

TRACE_DIR = Path('/mnt/raid0/llm/tmp/qsa_topk_traces_20261212')
BLOCKED = 'BLOCKED_MISSING_QSA_GVR_TOPK_SCORE_DUMPS'
LAYERS = tuple(range(3, 40, 4))
THRESHOLDS = (0.98, 0.99)


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    value = h.hexdigest()
    return ':'.join(value[i:i + 8] for i in range(0, len(value), 8))


def _read_scores(path):
    """Accept explicitly identified, self-describing score records only.

    The supplied capture record does not specify the binary header or manifest
    schema. Binary files therefore remain unverified until that schema exists.
    """
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            if not {'scores', 'task_id', 'request_id', 'layer_idx'} <= set(data.files):
                raise ValueError('missing score metadata')
            record = {key: data[key].tolist() for key in ('task_id', 'request_id', 'layer_idx')}
            record['scores'] = data['scores']
            return [record]
    if path.suffix in ('.json', '.jsonl'):
        content = path.read_text()
        records = [json.loads(line) for line in content.splitlines() if line.strip()] if path.suffix == '.jsonl' else [json.loads(content)]
        if any(not isinstance(x, dict) or not {'scores', 'task_id', 'request_id', 'layer_idx'} <= x.keys() for x in records):
            raise ValueError('missing score metadata')
        return records
    raise ValueError('unverified binary schema')


def inspect_qsa_dump_readiness(dump_dir=None):
    paths = [TRACE_DIR]
    if dump_dir is not None and Path(dump_dir) not in paths:
        paths.append(Path(dump_dir))
    result = {'status': BLOCKED, 'candidate_directories': [str(p) for p in paths],
              'ids_only_files': [], 'score_dump_manifest': [], 'unverified_files': [],
              'binary_schema_status': 'UNSPECIFIED_IN_SUPPLIED_INPUTS'}
    for directory in paths:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob('*')):
            if not path.is_file():
                continue
            if path.name.endswith('_topk.bin'):
                result['ids_only_files'].append(str(path))
                continue
            if path.suffix not in ('.npz', '.json', '.jsonl', '.bin'):
                continue
            try:
                records = _read_scores(path)
                if not records or any(r['task_id'] != 'QSA-GVR-TOPK-1' or np.asarray(r['scores']).ndim != 2 for r in records):
                    raise ValueError('not identified two-dimensional QSA scores')
                result['score_dump_manifest'].append({'path': str(path), 'sha256': _digest(path), 'records': len(records)})
            except (ValueError, TypeError, OSError, KeyError, json.JSONDecodeError):
                result['unverified_files'].append(str(path))
    if result['score_dump_manifest']:
        result['status'] = 'SCORE_DUMPS_FOUND_REVIEW_REQUIRED'
    return result


def compute_layer_block_retention(scores, top_p=0.98, last_q=128, block_size=64, sink_tokens=128):
    s = np.asarray(scores, dtype=np.float32)
    if s.ndim != 2 or not s.shape[0] or not s.shape[1] or not 0 < top_p <= 1:
        raise ValueError('invalid score shape or threshold')
    s = s[-last_q:]
    valid = np.isfinite(s).all(axis=1)
    if not valid.any():
        raise ValueError('no finite score rows')
    x = s[valid].astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    mass = np.exp(x)
    mass /= mass.sum(axis=1, keepdims=True)
    pooled = np.add.reduceat(mass.mean(axis=0), np.arange(0, s.shape[1], block_size))
    n_blocks = len(pooled)
    n_sink = min(n_blocks, math.ceil(sink_tokens / block_size))
    mask = np.zeros(n_blocks, dtype=bool)
    mask[:n_sink] = True
    remaining = np.argsort(-pooled[n_sink:], kind='stable') + n_sink
    needed = max(0.0, top_p - pooled[:n_sink].sum())
    if needed > 0 and len(remaining):
        count = min(len(remaining), int(np.searchsorted(np.cumsum(pooled[remaining]), needed, side='left')) + 1)
        mask[remaining[:count]] = True
    sizes = np.minimum(block_size, s.shape[1] - np.arange(n_blocks) * block_size)
    return {'n_q_actual': len(s), 'n_q_valid': int(valid.sum()), 'n_q_invalid': int((~valid).sum()),
            'n_k': s.shape[1], 'block_mass': pooled.tolist(), 'retained_blocks': mask.tolist(),
            'retained_token_fraction': float(sizes[mask].sum() / s.shape[1])}


def compute_hybrid_flops_bound(retained_fraction, layer_idx, n_layers=40):
    if not 0 <= retained_fraction <= 1 or not 0 <= layer_idx < n_layers:
        raise ValueError('invalid retention or layer depth')
    # Upper bound assumes every post-trigger GDN/MoE token FLOP is skippable;
    # attention, trigger layer, retained sink, and earlier layers are excluded.
    later = (n_layers - layer_idx - 1) / n_layers
    skipped = (1 - retained_fraction) * later * 0.75
    return {'skippable_flops_fraction_upper_bound': skipped,
            'idealized_ttft_speedup_upper_bound': 1 / (1 - skipped),
            'hybrid_reference_ttft_128k_speedup': 1.68,
            'hybrid_reference_throughput_gain_pct': 68,
            'dense_llama_claim_rejected': 2.1,
            'assumptions': 'Uniform layer FLOPs, 3:1 GDN:QSA; ideal zero overhead; theoretical ceiling, not a measured prediction.'}


def decide_uniprefill_gate(medians):
    if any(medians.get(str(p)) is None for p in THRESHOLDS):
        return {'verdict': 'BLOCKED_INVALID_OR_MISSING_DATA', 'reason': 'INCOMPLETE_DENOMINATOR'}
    if any(medians[str(p)] >= 0.70 for p in THRESHOLDS):
        return {'verdict': 'DROP', 'reason': 'MEDIAN_RETENTION_GE_70_PCT'}
    return {'verdict': 'BOUND_REPORTED_FOR_GATED_IMPL', 'reason': 'MEDIAN_RETENTION_LT_70_PCT'}


def run_retention_screen(requests, expected_layers=LAYERS, n_layers=40):
    results = []
    valid_requests = 0
    for request in requests:
        layers = request.get('layers', {})
        request_valid = True
        for layer in expected_layers:
            entry = {'request_id': str(request.get('request_id', 'missing')), 'layer_idx': layer}
            try:
                values = layers.get(layer, layers.get(str(layer)))
                if values is None:
                    raise ValueError('missing layer')
                entry['thresholds'] = {str(p): compute_layer_block_retention(values, p) for p in THRESHOLDS}
                if any(v['n_q_invalid'] for v in entry['thresholds'].values()):
                    raise ValueError('invalid score rows')
                entry['status'] = 'VALID'
            except (ValueError, TypeError, OverflowError) as exc:
                entry['status'] = 'INVALID_OR_MISSING'
                entry['reason'] = str(exc)
                request_valid = False
            results.append(entry)
        valid_requests += int(request_valid)
    complete = bool(requests) and valid_requests == len(requests) and bool(expected_layers)
    summaries = {}
    for p in THRESHOLDS:
        vals = [r['thresholds'][str(p)]['retained_token_fraction'] for r in results if r['status'] == 'VALID']
        summaries[str(p)] = {'median': float(np.median(vals)) if vals else None,
                             'mean': float(np.mean(vals)) if vals else None,
                             'p90': float(np.percentile(vals, 90)) if vals else None,
                             'n_valid_layer_requests': len(vals), 'n_total_layer_requests': len(results)}
    gate = decide_uniprefill_gate({p: v['median'] if complete else None for p, v in summaries.items()})
    bounds = []
    if gate['verdict'] == 'BOUND_REPORTED_FOR_GATED_IMPL':
        bounds = [{'request_id': r['request_id'], 'layer_idx': r['layer_idx'], 'top_p': p,
                   **compute_hybrid_flops_bound(r['thresholds'][str(p)]['retained_token_fraction'], r['layer_idx'], n_layers)}
                  for r in results for p in THRESHOLDS]
    return {'n_requests_total': len(requests), 'n_requests_valid': valid_requests,
            'n_requests_invalid_or_missing': len(requests) - valid_requests,
            'layer_results': results, 'summaries': summaries, 'gate': gate, 'bounds': bounds}


def load_cap_a_requests(cap_dir, ctx):
    """Load CAP-A per-layer npz dumps (uniprefill/layer_{L}_{ctx}.npz) for one context."""
    layers, ids = {}, set()
    for layer in LAYERS:
        path = Path(cap_dir) / 'uniprefill' / f'layer_{layer}_{ctx}.npz'
        if not path.is_file():
            continue
        record = _read_scores(path)[0]
        if record['task_id'] != 'QSA-GVR-TOPK-1' or int(record['layer_idx']) != layer:
            continue
        layers[layer] = record['scores']
        ids.add(str(record['request_id']))
    return [{'request_id': '/'.join(sorted(ids)) or f'cap_a_{ctx}', 'layers': layers}]


def run_cap_a_screen(cap_dir, ctxs=('32k', '256k')):
    out = {}
    for ctx in ctxs:
        screen = run_retention_screen(load_cap_a_requests(cap_dir, ctx))
        for r in screen['layer_results']:  # keep receipt concise: drop per-block arrays
            for v in r.get('thresholds', {}).values():
                v.pop('block_mass', None)
                v.pop('retained_blocks', None)
        out[ctx] = screen
    return out


def _rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _main_cap_a(args):
    screens = run_cap_a_screen(args.cap_a_dir)
    artifact = _rounded({'task_id': 'UNIPREFILL-QSA-INDEXER-RETENTION-SCREEN-1', 'source': 'S4-Colab Wave-6 CAP-A',
                         'colab_g4h_spent': 0.0, 'screens': screens,
                         'overall_verdict': 'DROP' if any(x['gate']['verdict'] == 'DROP' for x in screens.values())
                         else ('BLOCKED_INVALID_OR_MISSING_DATA' if any(x['gate']['verdict'].startswith('BLOCKED') for x in screens.values())
                               else 'BOUND_REPORTED_FOR_GATED_IMPL')})
    Path(args.output_json).write_text(json.dumps(artifact, indent=2, allow_nan=False) + '\n')
    lines = ['# UNIPREFILL-QSA-INDEXER-RETENTION-SCREEN-1 (CAP-A real Qwen4-35B-A3B)', '',
             f"Overall verdict: **{artifact['overall_verdict']}** (fail-closed DROP if median retention >= 70% at either top-p).", '']
    for ctx, sc in screens.items():
        m = sc['summaries']
        lines.append(f"- {ctx}: {sc['gate']['verdict']}; valid {m['0.98']['n_valid_layer_requests']}/{m['0.98']['n_total_layer_requests']}; "
                     f"median retention 0.98 / 0.99: {m['0.98']['median']} / {m['0.99']['median']}.")
    lines += ['', 'Hybrid 3:1 reference 1.68x TTFT at 128K; bounds are idealized ceilings, not measurements.']
    Path(args.output_md).write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dump-dir')
    parser.add_argument('--cap-a-dir')
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--output-md', required=True)
    args = parser.parse_args()
    if args.cap_a_dir:
        _main_cap_a(args)
        return
    readiness = inspect_qsa_dump_readiness(args.dump_dir)
    sparse = np.full((130, 1024), -15, dtype=np.float32)
    sparse[:, 128:192] = 10
    diffuse = np.zeros((130, 1024), dtype=np.float32)
    synthetic = {name: run_retention_screen([{'request_id': name, 'layers': {3: scores}}], (3,))
                 for name, scores in (('sparse_concentrated', sparse), ('diffuse_high_retention', diffuse))}
    artifact = _rounded({'task_id': 'UNIPREFILL-QSA-INDEXER-RETENTION-SCREEN-1', 'colab_g4h_spent': 0.0,
                         'real_disk_audit': readiness, 'real_model_screen': {'status': BLOCKED if not readiness['score_dump_manifest'] else 'NOT_RUN_REVIEW_REQUIRED'},
                         'synthetic_harness_validation': synthetic,
                         'hybrid_reference_ttft_128k_speedup': 1.68, 'hybrid_reference_throughput_gain_pct': 68,
                         'dense_llama_claim_rejected': 2.1})
    Path(args.output_json).write_text(json.dumps(artifact, indent=2, allow_nan=False) + '\n')
    lines = ['# QSA indexer retention screen', '', f"Real model status: **{artifact['real_model_screen']['status']}**.",
             'The local top-k trace files contain selected IDs, not raw indexer scores.',
             'The supplied capture record does not specify a binary header; binary score files remain unverified.',
             'Colab G4 hours: 0.0. Hybrid 3:1 reference: 1.68x TTFT at 128K, +68% throughput; dense LLaMA 2.1x is rejected as a transfer.',
             '', '## Synthetic harness validation', '']
    for name, screen in synthetic.items():
        lines.append(f"- {name}: {screen['gate']['verdict']}; median retention at 0.98 / 0.99: {screen['summaries']['0.98']['median']:.6f} / {screen['summaries']['0.99']['median']:.6f}.")
    lines.extend(['', 'Bounds are idealized ceilings under uniform layer FLOPs and zero overhead, not measured speedups.',
                  'Full block masks, denominator ledgers, manifest and per-layer bounds are in the JSON artifact.'])
    Path(args.output_md).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
