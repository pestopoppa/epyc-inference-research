#!/usr/bin/env python3
"""Offline far-field attention primitives and fail-closed capture receipt."""
import argparse
from argparse import Namespace
import json
import math
from pathlib import Path

import numpy as np

LAYERS = tuple(range(3, 64, 4))
MAX_P2_BOOST = 1.5
REFERENCE = Path('data/wave40-20261209/LOD-OFFLINE-FRONTIER-AND-PAGEMEAN-1.json')


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - np.max(x))
    return e / e.sum()


def exact_attention(q, k, v):
    p = softmax(k @ q / math.sqrt(k.shape[1]))
    return p, p @ v


def metrics(p, p_approx, out, out_approx):
    # Dropped tokens receive a probability floor, as in the LOD reference.
    kl = np.sum(p * (np.log(np.maximum(p, 1e-300)) -
                     np.log(np.maximum(p_approx, 1e-30))))
    return {'kl': float(kl), 'rel_l2': float(np.linalg.norm(out - out_approx) /
                                             max(np.linalg.norm(out), 1e-30))}


def p2(node, q, m_ref=0.0):
    s = float(q @ node['mu'])
    c = node['U'] @ q
    sigma = math.sqrt(max(float(np.dot(node['lam'], c * c)), 0.0))
    boost = (sigma - math.log(2) if sigma > 10 else
             sigma + math.log1p(math.exp(-2 * sigma)) - math.log(2))
    damp = min(1.0, MAX_P2_BOOST / boost) if boost > 1e-12 else 1.0
    tilt = damp * (math.tanh(sigma) / sigma if sigma > 1e-6 else 1.0)
    z = node['n'] * math.exp(s + min(boost, MAX_P2_BOOST) - m_ref)
    return z, z * (node['S0'] / node['n'] + tilt * (node['W'].T @ c))


def moments(k, v, rank=4):
    if not 0 <= rank <= 4:
        raise ValueError('rank must be between 0 and 4')
    mu = k.mean(axis=0)
    dk, dv = k - mu, v - v.mean(axis=0)
    _, s, vt = np.linalg.svd(dk, full_matrices=False)
    r = min(rank, len(s))
    u = vt[:r]
    return {'n': len(k), 'mu': mu, 'S0': v.sum(axis=0), 'U': u,
            'lam': s[:r] ** 2 / len(k), 'W': (dk @ u.T).T @ dv / len(k)}


def byte_budget(n_tokens, d, exact_tokens, p0_nodes=0, p2_nodes=0, rank=4):
    if min(n_tokens, d) <= 0 or not 0 <= exact_tokens <= n_tokens or min(p0_nodes, p2_nodes) < 0 or not 0 <= rank <= 4:
        raise ValueError('invalid byte budget')
    full = n_tokens * 2 * d * 2
    exact = exact_tokens * 2 * d * 2
    summaries = (p0_nodes + p2_nodes) * (2 * d * 2 + 4)
    quadrupoles = p2_nodes * (2 * rank * d + rank) * 2
    total = exact + summaries + quadrupoles
    return {'full_bytes': full, 'exact_bytes': exact, 'summary_bytes': summaries,
            'quadrupole_bytes': quadrupoles, 'total_bytes': total,
            'fraction': total / full, 'in_target': 0.08 <= total / full <= 0.12}


def evaluate_gate(hard_kl, candidate_kl, hard_bytes, candidate_bytes, full_bytes):
    if not all(math.isfinite(x) for x in (hard_kl, candidate_kl, hard_bytes, candidate_bytes, full_bytes)) or hard_kl < 0 or candidate_kl < 0 or min(hard_bytes, candidate_bytes) < 0 or full_bytes <= 0:
        raise ValueError('invalid gate inputs')
    reduction = hard_kl / candidate_kl if candidate_kl else (math.inf if hard_kl else 1.0)
    overhead = (candidate_bytes - hard_bytes) / full_bytes
    return {'kl_reduction_vs_hard_prune': reduction, 'extra_byte_overhead': overhead,
            'verdict': 'GO' if reduction >= 5 and overhead <= 0.02 else 'DROP'}


def evaluate_arm(q, k, v, groups, opened, mode, exact_indices=(), nodes=None):
    """Evaluate a partition of the middle; closed groups distribute mass uniformly.

    Groups and exact_indices must partition all tokens, with opened indexing groups.
    Probabilities use the same uniform-within-summary convention as chunk means.
    """
    if mode not in ('drop', 'p0', 'hp', 'lux'):
        raise ValueError('unknown arm')
    groups = [np.asarray(g, dtype=int) for g in groups]
    exact_indices = np.asarray(exact_indices, dtype=int)
    all_indices = np.concatenate([exact_indices, *groups])
    if sorted(all_indices.tolist()) != list(range(len(k))) or any(len(g) == 0 for g in groups):
        raise ValueError('groups and exact indices must partition tokens')
    opened = set(opened)
    if not opened.issubset(range(len(groups))):
        raise ValueError('invalid opened group')
    qt = q / math.sqrt(k.shape[1])
    m_ref = float(np.max(k @ qt))
    weights = np.zeros(len(k))
    numerator = np.zeros(v.shape[1])
    for idx in [exact_indices] + [g for i, g in enumerate(groups) if i in opened]:
        w = np.exp(k[idx] @ qt - m_ref)
        weights[idx] = w
        numerator += w @ v[idx]
    for i, idx in enumerate(groups):
        if i in opened or mode == 'drop':
            continue
        node = nodes[i] if mode == 'hp' and nodes is not None else moments(k[idx], v[idx], 4 if mode == 'hp' else 0)
        if mode == 'hp':
            z, u = p2(node, qt, m_ref)
        else:
            e = math.exp(float(node['mu'] @ qt) - m_ref)
            z, u = len(idx) * e, e * node['S0']
        weights[idx] = z / len(idx)
        numerator += u
    total = weights.sum()
    if total == 0:
        raise ValueError('arm retained no attention mass')
    return weights / total, numerator / total


def ucb_open(q, k, v, groups, tau, beta=1.0):
    """Reference leaf error proxy and threshold, including its beta=0 fallback."""
    qt = q / math.sqrt(k.shape[1])
    nodes = [moments(k[g], v[g]) for g in groups]
    scores = np.array([n['mu'] @ qt for n in nodes])
    sigmas = np.array([math.sqrt(max(float(np.dot(n['lam'], (n['U'] @ qt) ** 2)), 0)) for n in nodes])
    boost = np.minimum(beta * sigmas, 9.0)
    w = np.array([n['n'] for n in nodes]) * np.exp(scores - np.max(scores + boost))
    error = w * np.expm1(boost) if beta > 0 else w
    return np.flatnonzero(error >= tau * max(float(error.sum()), 1e-30)).tolist()


def hard_prune(q, k, v, budget_bytes, exact_indices=()):
    """Oracle top-k among the remaining keys under a physical KV-byte budget."""
    exact = np.unique(np.asarray(exact_indices, dtype=int))
    capacity = min(len(k), budget_bytes // (2 * k.shape[1] * 2))
    if capacity < len(exact):
        raise ValueError('budget cannot retain mandatory exact tokens')
    remaining = np.setdiff1d(np.arange(len(k)), exact)
    order = np.argsort(k[remaining] @ q)[::-1]
    chosen = np.concatenate([exact, remaining[order[:capacity - len(exact)]]])
    p = np.zeros(len(k))
    p[chosen] = softmax(k[chosen] @ q / math.sqrt(k.shape[1]))
    return p, p @ v


def expected_paths(root, layers=LAYERS):
    return [root / f'dump_32k_{case}' / name for case in ('p0', 'p1')
            for name in ['meta.json'] + [f'{kind}_{layer}.bin' for layer in layers for kind in 'qkv']]


DTYPES = {'f32': (4, '<f4'), 'f16': (2, '<f2'), 'bf16': (2, '<u2')}


def to_f32(a, dtype):
    a = np.asarray(a)
    if dtype == 'bf16':
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def load_dumps(root, layers=LAYERS):
    paths = expected_paths(root, layers)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        return None, missing
    captures = {}
    for case in ('p0', 'p1'):
        directory = root / f'dump_32k_{case}'
        meta = json.loads((directory / 'meta.json').read_text())
        try:
            t, nq, hq, hkv, d = (int(meta[x]) for x in ('T', 'NQ', 'n_head_q', 'n_head_kv', 'head_dim'))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid capture metadata: {directory}') from exc
        dtype = meta.get('dtype')
        if (dtype not in DTYPES or list(meta.get('layers', [])) != list(layers) or
                min(t, nq, hq, hkv, d) <= 0 or hq % hkv):
            raise ValueError(f'invalid capture metadata: {directory}')
        size, np_dtype = DTYPES[dtype]
        captures[case] = {'meta': {'T': t, 'NQ': nq, 'n_head_q': hq, 'n_head_kv': hkv,
                                   'head_dim': d, 'dtype': dtype}}
        for layer in layers:
            for kind, shape in [('q', (nq, hq, d)), ('k', (t, hkv, d)), ('v', (t, hkv, d))]:
                path = directory / f'{kind}_{layer}.bin'
                if path.stat().st_size != math.prod(shape) * size:
                    raise ValueError(f'invalid capture size: {path}')
                captures[case][kind, layer] = np.memmap(path, dtype=np_dtype, mode='r', shape=shape)
    return captures, []


def birch_leaves(k, n_leaves, iters=3):
    """Deterministic BIRCH-style leaf clustering: strided seeds + Lloyd refinement."""
    n_leaves = max(1, min(n_leaves, len(k)))
    cent = k[np.linspace(0, len(k) - 1, n_leaves).astype(int)].astype(np.float64)
    for _ in range(iters + 1):
        dist = (k * k).sum(1)[:, None] - 2 * k @ cent.T + (cent * cent).sum(1)[None]
        label = dist.argmin(1)
        for c in range(n_leaves):
            m = label == c
            if m.any():
                cent[c] = k[m].mean(0)
    return [np.flatnonzero(label == c) for c in range(n_leaves) if (label == c).any()]


def page_leaves(n, n_leaves):
    return [g for g in np.array_split(np.arange(n), max(1, min(n_leaves, n))) if len(g)]


def ucb_rank(qt, nodes, beta=1.0):
    scores = np.array([n['mu'] @ qt for n in nodes])
    sigmas = np.array([math.sqrt(max(float(np.dot(n['lam'], (n['U'] @ qt) ** 2)), 0)) for n in nodes])
    boost = np.minimum(beta * sigmas, 9.0)
    w = np.array([n['n'] for n in nodes]) * np.exp(scores - np.max(scores + boost))
    return np.argsort(-(w * np.expm1(boost)), kind='stable')


def precompute_kv_tree(k, v, args, d):
    t = len(k)
    tok = 4 * d
    budget = args.target_fraction * t * tok
    sink, local = min(args.sink, t), min(args.local, t)
    exact = np.unique(np.concatenate([np.arange(sink), np.arange(max(sink, t - local), t)]))
    mid = np.setdiff1d(np.arange(t), exact)
    base_bytes = len(exact) * tok
    node_hp = (2 * d * 2 + 4) + (2 * 4 * d + 4) * 2
    if len(mid) == 0 or budget - base_bytes < node_hp:
        raise ValueError('byte budget cannot cover exact prefix/suffix plus summaries')
    n_leaves = int(max(1, min(len(mid), args.node_share * (budget - base_bytes) / node_hp)))
    groups = [mid[g] for g in birch_leaves(k[mid], n_leaves)]
    pages = [mid[g] for g in page_leaves(len(mid), len(groups))]
    nodes = [moments(k[g], v[g]) for g in groups]
    return exact, mid, groups, pages, nodes


def screen_head(q, k, v, args, d, precomputed=None):
    """Run all five arms for one query; returns {arm: (kl, rel_l2, bytes)}."""
    t = len(k)
    tok = 4 * d
    budget = args.target_fraction * t * tok
    exact, mid, groups, pages, nodes = (precompute_kv_tree(k, v, args, d)
                                       if precomputed is None else precomputed)
    base_bytes = len(exact) * tok
    node_hp = (2 * d * 2 + 4) + (2 * 4 * d + 4) * 2
    qt = q / math.sqrt(d)

    def open_set(grps, cost):
        spare = budget - base_bytes - len(grps) * cost
        opened = []
        for i in (ucb_rank(qt, nodes, args.beta) if grps is groups else range(len(grps))):
            delta = len(grps[i]) * tok - cost
            if delta <= spare:
                opened.append(int(i))
                spare -= delta
        return opened
    cost_hp = node_hp
    cost_p0 = 2 * d * 2 + 4
    opened = open_set(groups, cost_hp)
    opened_pages = open_set(pages, cost_p0)
    p, out = exact_attention(q, k, v)
    res = {}

    def record(name, pa, oa, nbytes):
        m = metrics(p, pa, out, oa)
        res[name] = (m['kl'], m['rel_l2'], float(nbytes))

    def tokens(grps, op):
        return len(exact) + sum(len(grps[i]) for i in op)
    ph, oh = hard_prune(q, k, v, int(budget), exact)
    record('hard_prune', ph, oh, min(len(k), int(budget) // tok) * tok)
    pl, ol = evaluate_arm(q, k, v, pages, opened_pages, 'lux', exact)
    record('lux', pl, ol, byte_budget(t, d, tokens(pages, opened_pages), len(pages) - len(opened_pages))['total_bytes'])
    for name, mode, p0n, p2n in (('birch_drop', 'drop', 0, 0), ('birch_p0', 'p0', len(groups) - len(opened), 0),
                                 ('birch_hp', 'hp', 0, len(groups) - len(opened))):
        pa, oa = evaluate_arm(q, k, v, groups, opened, mode, exact, nodes=nodes)
        record(name, pa, oa, byte_budget(t, d, tokens(groups, opened), p0n, p2n)['total_bytes'])
    res['_n_leaves'] = (len(groups), 0.0, 0.0)
    return res


ARMS = ('hard_prune', 'lux', 'birch_drop', 'birch_p0', 'birch_hp')


def _layer_result(captures, layer, args):
    acc = {a: [] for a in ARMS}
    full = None
    for case in ('p0', 'p1'):
        c = captures[case]
        m = c['meta']
        dt, d, gqa = m['dtype'], m['head_dim'], m['n_head_q'] // m['n_head_kv']
        full = m['T'] * 2 * d * 2
        rows = np.unique(np.linspace(0, m['NQ'] - 1, min(args.max_queries, m['NQ'])).astype(int))
        heads = range(0, m['n_head_q'], max(1, args.head_stride))
        kv = {}
        for h in heads:
            g = h // gqa
            if g not in kv:
                k = to_f32(c['k', layer][:, g, :], dt).astype(np.float64)
                v = to_f32(c['v', layer][:, g, :], dt).astype(np.float64)
                kv[g] = (k, v, precompute_kv_tree(k, v, args, d))
            for r in rows:
                qv = to_f32(c['q', layer][r, h, :], dt).astype(np.float64)
                res = screen_head(qv, kv[g][0], kv[g][1], args, d, precomputed=kv[g][2])
                for a in ARMS:
                    acc[a].append(res[a])
    arms = {a: {'kl': float(np.mean([x[0] for x in acc[a]])),
                'rel_l2': float(np.mean([x[1] for x in acc[a]])),
                'bytes': float(np.mean([x[2] for x in acc[a]])),
                'byte_ratio': float(np.mean([x[2] for x in acc[a]]) / full),
                'n_samples': len(acc[a])} for a in ARMS}
    return {'layer': layer, 'full_bytes': full, 'arms': arms}


def _screen_layer(dump_dir, layer, all_layers, args_dict):
    captures, missing = load_dumps(Path(dump_dir), tuple(all_layers))
    if missing:
        raise ValueError(f'missing dumps: {missing}')
    return _layer_result(captures, layer, Namespace(**args_dict))


def screen(captures, layers, args, dump_dir=None, workers=1):
    if workers > 1 and len(layers) > 1 and dump_dir is not None:
        from concurrent.futures import ProcessPoolExecutor
        args_dict = dict(vars(args))
        with ProcessPoolExecutor(max_workers=min(workers, len(layers))) as ex:
            futs = [ex.submit(_screen_layer, str(dump_dir), layer, tuple(layers), args_dict)
                    for layer in layers]
            per_layer = [f.result() for f in futs]
    else:
        per_layer = [_layer_result(captures, layer, args) for layer in layers]
    mean = {a: {k2: float(np.mean([pl['arms'][a][k2] for pl in per_layer]))
                for k2 in ('kl', 'rel_l2', 'bytes', 'byte_ratio')} for a in ARMS}
    full = float(np.mean([pl['full_bytes'] for pl in per_layer]))
    gates = {}
    for a in ARMS[1:]:
        gate_layers = [evaluate_gate(pl['arms']['hard_prune']['kl'], pl['arms'][a]['kl'],
                                     pl['arms']['hard_prune']['bytes'], pl['arms'][a]['bytes'],
                                     pl['full_bytes']) for pl in per_layer]
        for pl, g in zip(per_layer, gate_layers):
            pl['arms'][a].update(g)
        gates[a] = evaluate_gate(mean['hard_prune']['kl'], mean[a]['kl'], mean['hard_prune']['bytes'],
                                 mean[a]['bytes'], full)
        mean[a].update(gates[a])
    in_target = all(0.08 <= mean[a]['byte_ratio'] <= 0.12 for a in ARMS)
    verdict = mean_verdict(gates['birch_hp'], in_target)
    return {'verdict': verdict, 'budget_in_target_8_12pct': in_target, 'per_layer': per_layer,
            'mean': mean, 'candidate_arm': 'birch_hp'}


def mean_verdict(gate, in_target):
    return gate['verdict'] if in_target else 'DROP'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dump-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layers', default=','.join(map(str, LAYERS)))
    parser.add_argument('--sink', type=int, default=4)
    parser.add_argument('--local', type=int, default=256)
    parser.add_argument('--target-fraction', type=float, default=0.10)
    parser.add_argument('--node-share', type=float, default=0.5)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--max-queries', type=int, default=4)
    parser.add_argument('--head-stride', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    args = parser.parse_args(argv)
    layers = tuple(int(x) for x in args.layers.split(','))
    ref = json.loads(args.reference.read_text())
    result = {}
    try:
        captures, missing = load_dumps(args.dump_dir, layers)
        if missing:
            verdict, reason = 'BLOCKED_MISSING_KV_DUMPS', None
        else:
            result = screen(captures, layers, args, dump_dir=args.dump_dir, workers=args.workers)
            verdict, reason = result['verdict'], None
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        missing, verdict, reason = [], 'BLOCKED_INVALID_KV_DUMPS', str(exc)
    receipt = {'task': 'BIRCH-FARFIELD-OFFLINE-ARM-1', 'verdict': verdict, 'reason': reason,
               'missing_paths': missing, 'reference': str(REFERENCE),
               'lod_baselines': ref['screen_1']['verdict'],
               'recapture_command': 'photon_capture --model <Qwen3.8-27B-Q8_0.gguf> --prompt-file <prompt-p0-or-p1> --out-dir <dump_32k_p0-or-p1> -T 32768 --nq 256',
               'recapture_source': 'scripts/colab_prep/photon_qkv_capture/photon_capture.cpp'}
    if result:
        receipt.update({k: v for k, v in result.items() if k != 'verdict'})
        receipt['config'] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(verdict)


if __name__ == '__main__':
    main()
