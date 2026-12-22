#!/usr/bin/env python3
"""Sample Q8_0 MoE experts and compare Hill tail ranks with controls."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "/mnt/raid0/llm/llama.cpp/gguf-py")

import gguf  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

MODEL = Path('/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf')


def dequantize_q8_0(blocks):
    """Decode packed little-endian fp16 scale and 32 signed int8 values."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, 34)
    scales = blocks[:, :2].copy().view('<f2').astype(np.float32).reshape(-1, 1)
    return (scales * blocks[:, 2:].view(np.int8)).reshape(-1)


def farms(matrix, seed=0, size=256):
    """Uniform random row/column submatrix, without replacement."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(matrix.shape[0], size, replace=False))
    cols = np.sort(rng.choice(matrix.shape[1], size, replace=False))
    return matrix[np.ix_(rows, cols)]


def hill_estimator(eigenvalues, tail_fraction=0.2, floor_relative=1e-12):
    """Continuous Pareto density exponent, alpha = 1 + inverse Hill index."""
    eig = np.asarray(eigenvalues, dtype=np.float64)
    if eig.ndim != 1 or len(eig) < 10 or not np.all(np.isfinite(eig)) or eig.max() <= 0:
        raise ValueError('Need at least ten finite eigenvalues and a positive maximum')
    floor = eig.max() * floor_relative
    values = np.sort(np.maximum(eig, floor))
    k = max(5, int(len(values) * tail_fraction))
    if k >= len(values):
        raise ValueError('tail_fraction must leave observations below the tail')
    tail = values[-k:]
    xmin = values[-k - 1]
    hill = np.mean(np.log(tail / xmin))
    if hill <= 0:
        raise ValueError('Degenerate tail')
    alpha = 1 + 1 / hill
    fitted = 1 - (tail / xmin) ** (1 - alpha)
    ecdf = np.arange(1, k + 1) / k
    ks = max(np.max(np.abs(ecdf - fitted)), np.max(np.abs((ecdf - 1 / k) - fitted)))
    return {'alpha': float(alpha), 'ks_distance': float(ks), 'xmin': float(xmin),
            'tail_count': k, 'eigenvalue_floor': float(floor),
            'floored_count': int(np.sum(eig < floor))}


def correlation(x, y):
    result = spearmanr(x, y)
    return {'rho': float(result.statistic), 'pvalue': float(result.pvalue)}


def imatrix_correlation(records, path=None):
    """Compare alpha with mean activation square per called token and column."""
    if path is None:
        return 'MISSING_MATCHING_IMATRIX', None
    with Path(path).open() as source:
        data = json.load(source)
    if data.get('format') != 'imatrix_sumsq_v1' or not isinstance(data.get('tensors'), dict):
        raise ValueError('Unsupported imatrix format')
    alpha, sensitivity = [], []
    for record in records:
        entry = data['tensors'].get(record['tensor'])
        expert = record['expert']
        if entry is None or expert >= entry['n_expert']:
            continue
        calls = entry['ncall'][expert]
        values = np.asarray(entry['sum_sq'][expert], dtype=np.float64)
        if calls <= 0 or values.size != entry['ncols'] or not np.all(np.isfinite(values)) or np.any(values < 0):
            continue
        alpha.append(record['fit']['alpha'])
        sensitivity.append(float(values.mean() / calls))
    if len(alpha) < 3 or len(set(alpha)) < 2 or len(set(sensitivity)) < 2:
        return 'INSUFFICIENT_MATCHING_IMATRIX', None
    result = correlation(alpha, sensitivity)
    result['n_matched'] = len(alpha)
    result['metric'] = 'mean(sum_sq / ncall) across input columns per expert'
    return 'MATCHED', result


def profile(model=MODEL, imatrix=None):
    start = time.monotonic()
    reader = gguf.GGUFReader(str(model))
    tensors = {t.name: t for t in reader.tensors}
    layers = sorted({int(n.split('.')[1]) for n in tensors if '.ffn_down_exps.weight' in n})
    selected_layers = [layers[i] for i in np.linspace(0, len(layers) - 1, 3, dtype=int)]
    records = []
    for layer in selected_layers:
        for kind in ('down', 'gate', 'up'):
            name = f'blk.{layer}.ffn_{kind}_exps.weight'
            tensor = tensors[name]
            if tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0:
                raise ValueError(f'{name} is not Q8_0')
            for expert in (0, 127, 255):
                # Slice rows before dequantization; columns are sampled after decoding.
                rng = np.random.default_rng(20261215 + layer * 1000 + expert)
                rows = np.sort(rng.choice(tensor.data.shape[1], 256, replace=False))
                cols = np.sort(rng.choice(int(tensor.shape[0]), 256, replace=False))
                packed = tensor.data[expert, rows, :]
                matrix = dequantize_q8_0(packed).reshape(256, -1)[:, cols]
                singular = np.linalg.svd(matrix, compute_uv=False)
                fit = hill_estimator(singular ** 2)
                # Synthetic column activations weight an illustrative 4-bit error.
                step = np.max(np.abs(matrix)) / 7
                error = matrix - np.clip(np.round(matrix / step), -7, 7) * step
                weights = np.random.default_rng(42).lognormal(size=256)
                synthetic_error = np.mean(error ** 2 * weights)
                records.append({'tensor': name, 'expert': expert, 'fit': fit,
                                'synthetic_weighted_quant_error': float(synthetic_error),
                                'frobenius_norm': float(np.linalg.norm(matrix)),
                                'spectral_norm': float(singular[0])})
    alpha = [r['fit']['alpha'] for r in records]
    # Smaller alpha denotes higher predicted importance; norm controls are larger-is-higher.
    importance = [-a for a in alpha]
    for rank, index in enumerate(np.argsort(alpha), 1):
        records[int(index)]['importance_rank'] = rank
    synthetic = np.arange(len(records), dtype=float)
    synthetic_calibration = correlation(synthetic, synthetic ** 2)
    imatrix_status, imatrix_spearman = imatrix_correlation(records, imatrix)
    return {'model': str(model.resolve()), 'model_size_bytes': model.stat().st_size,
            'sampling': {'layers': selected_layers, 'experts': [0, 127, 255],
                         'submatrix': [256, 256], 'method': 'uniform random without replacement',
                         'seed_formula': '20261215 + layer * 1000 + expert',
                         'tail_fraction': 0.2, 'alpha_convention': 'Pareto density exponent'},
            'imatrix_status': imatrix_status, 'imatrix_spearman': imatrix_spearman,
            'imatrix_path': str(imatrix.resolve()) if imatrix is not None else None,
            'controls': {'frobenius': correlation(importance, [r['frobenius_norm'] for r in records]),
                         'spectral': correlation(importance, [r['spectral_norm'] for r in records]),
                         'synthetic_weighted_quant_error': correlation(
                             importance, [r['synthetic_weighted_quant_error'] for r in records]),
                         'synthetic_imatrix_calibration': synthetic_calibration},
            'records': records, 'elapsed_seconds': time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--imatrix', type=Path)
    args = parser.parse_args()
    result = profile(imatrix=args.imatrix)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"profiled {len(result['records'])} experts in {result['elapsed_seconds']:.2f}s")


if __name__ == '__main__':
    main()
