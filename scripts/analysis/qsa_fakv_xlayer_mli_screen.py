#!/usr/bin/env python3
"""QSA-FAKV-XLAYER-AND-MLI-SCREEN-1: 0-CU offline CPU screens (no inference, no GPU).

(a) FAKV-XLAYER-ALIGN (intake-4511, w0g-A2): Complex RRR rank-1 per-RoPE-plane singular-value
    retention over multi-layer windows M in {1,2,4} of the retained CAP-B Qwen3.8-27B dense
    32K global-FA key dumps, plus head-preserving page recall@128 of the rank-1 latent keys.
    Gates the M2 dense-27B FlashAdapter-KV Colab Mass-KL pilot.
(b) QSA-MLI-XLAYER-OVERLAP-SCREEN-1 (intake-4533, w1l-A1): per-step Jaccard / recall@k between
    adjacent QSA layers (depth 1, 2) and same-layer previous step on the retained Qwen4-35B-A3B
    raw top-k traces. Gates M3 QSA-MLI-STREAM-1.

Complex RRR rank-1 with the window's own keys as both regressor and target reduces to the
rank-1 truncated complex SVD, so retention = sigma_1^2 / sum_i sigma_i^2 of the per-plane
complex key matrix Z_p in C^{T x (M*H_kv)} (columns = layer x kv-head).  The MLI evaluator and
the retention/Jaccard cores are stdlib-only; numpy is used only for the multi-GB real-dump path.
"""
import argparse
import cmath
import hashlib
import json
import math
from array import array
from pathlib import Path

TRACE_DIR = Path('/mnt/raid0/llm/tmp/qsa_topk_traces_20261212')
TRACE_FILES = {'32k': 'qwen4_q4km_d32768_n64_topk.bin', '130k': 'qwen4_q4km_d131072_n64_topk.bin'}
CAPB_DIR = Path('/mnt/raid0/llm/tmp/colab_results/qwen38_27b_32k_kv_wave6')
CAPB_CASES = ('p0', 'p1')
WINDOWS = (1, 2, 4)
MLI_JACCARD_GATE = 0.26           # w1l-A1: GO if mean depth-1 Jaccard >= 0.26 at both contexts
FAKV_RETENTION_GATE = 0.80        # linear alignment must keep >=80% sv energy at M=2 (head-preserving)
FAKV_RECALL_GATE = 0.90           # worst-head page recall@128 at M=2 (LSA oracle top-k ~= 1.0 reference)
PAGE = 16
TOP_PAGES = 128
DEFAULT_OUT = Path('data/qsa-fakv-mli-screen-20261224/screen_receipt.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


# ----------------------------------------------------------------------------- (a) FAKV
def rank1_retention_from_gram(gram, iters=200):
    """lambda_max / trace of a Hermitian PSD matrix (nested lists of complex) via power iteration."""
    n = len(gram)
    tr = sum(gram[i][i].real for i in range(n))
    if n == 0 or tr <= 0:
        return 0.0
    v = [complex(1.0 + 0.01 * i, 0.0) for i in range(n)]
    lam = 0.0
    for _ in range(iters):
        w = [sum(gram[i][j] * v[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(abs(x) ** 2 for x in w))
        if norm == 0:
            return 0.0
        v = [x / norm for x in w]
        new = sum((v[i].conjugate() * sum(gram[i][j] * v[j] for j in range(n))).real for i in range(n))
        if abs(new - lam) <= 1e-13 * max(1.0, abs(new)):
            lam = new
            break
        lam = new
    return min(1.0, max(0.0, lam / tr))


def plane_complex(keys_t, plane, head_dim):
    """HF rotate_half pairing: RoPE plane p = (dim p, dim p + head_dim/2) -> complex scalar."""
    return complex(keys_t[plane], keys_t[plane + head_dim // 2])


def window_plane_retention_py(window, head_preserving=False):
    """Pure-python reference. window: [M][T][H][D] nested lists (real keys).

    Returns per-plane rank-1 retention list (collapsed: one latent shared by all M*H columns;
    head_preserving: one latent per kv head shared across M layers, energy-weighted over heads).
    """
    m, t, h, d = len(window), len(window[0]), len(window[0][0]), len(window[0][0][0])
    out = []
    for p in range(d // 2):
        groups = [[(li, hi) for li in range(m) for hi in range(h)]] if not head_preserving else \
            [[(li, hi) for li in range(m)] for hi in range(h)]
        lam_sum, tr_sum = 0.0, 0.0
        for cols in groups:
            z = [[plane_complex(window[li][ti][hi], p, d) for (li, hi) in cols] for ti in range(t)]
            n = len(cols)
            gram = [[sum(z[ti][a].conjugate() * z[ti][b] for ti in range(t)) for b in range(n)] for a in range(n)]
            tr = sum(gram[i][i].real for i in range(n))
            lam_sum += rank1_retention_from_gram(gram) * tr
            tr_sum += tr
        out.append(lam_sum / tr_sum if tr_sum > 0 else 0.0)
    return out


def window_plane_retention_np(window, head_preserving=False):
    """numpy fast path. window: float array [M, T, H, D]. Returns per-plane retention array [D/2]."""
    import numpy as np
    w = np.asarray(window, dtype=np.float32)
    m, t, h, d = w.shape
    z = (w[..., : d // 2] + 1j * w[..., d // 2:]).astype(np.complex64)        # [M,T,H,P]
    z = np.transpose(z, (3, 1, 0, 2))                                            # [P,T,M,H]
    if head_preserving:
        z = np.transpose(z, (0, 3, 1, 2)).reshape(d // 2 * h, t, m)              # [P*H,T,M]
    else:
        z = z.reshape(d // 2, t, m * h)                                          # [P,T,M*H]
    gram = np.einsum('btc,bte->bce', z.conj(), z, optimize=True).astype(np.complex128)
    ev = np.linalg.eigvalsh(gram)                                                # ascending
    lam, tr = ev[:, -1].clip(min=0), ev.sum(1).clip(min=0)
    if head_preserving:
        lam, tr = lam.reshape(d // 2, h).sum(1), tr.reshape(d // 2, h).sum(1)
    return np.where(tr > 0, lam / np.maximum(tr, 1e-30), 0.0)


def rank1_reconstruct_np(window, head_preserving=True):
    """Rank-1 complex latent reconstruction of keys. window [M,T,H,D] -> same shape float32."""
    import numpy as np
    w = np.asarray(window, dtype=np.float32)
    m, t, h, d = w.shape
    z = np.transpose((w[..., : d // 2] + 1j * w[..., d // 2:]).astype(np.complex64), (3, 1, 0, 2))
    zg = np.transpose(z, (0, 3, 1, 2)).reshape(d // 2 * h, t, m) if head_preserving else z.reshape(d // 2, t, m * h)
    gram = np.einsum('btc,bte->bce', zg.conj(), zg, optimize=True).astype(np.complex128)
    _, vec = np.linalg.eigh(gram)
    v1 = vec[:, :, -1].astype(np.complex64)                                       # [B,C]
    u = np.einsum('btc,bc->bt', zg, v1.conj())                                    # latent per token
    rec = u[:, :, None] * v1[:, None, :]                                          # [B,T,C]
    if head_preserving:
        rec = np.transpose(rec.reshape(d // 2, h, t, m), (0, 2, 3, 1))           # [P,T,M,H]
    else:
        rec = rec.reshape(d // 2, t, m, h)
    rec = np.transpose(rec, (2, 1, 3, 0))                                         # [M,T,H,P]
    return np.concatenate([rec.real, rec.imag], axis=-1).astype(np.float32)


def page_recall_np(q, k_exact, k_approx, page=PAGE, top_pages=TOP_PAGES):
    """q [NQ,Hq,D], k [T,Hkv,D]. Page score = max token logit in page (per q head).

    Returns (per-q-head mean set recall@top_pages [Hq], per-q-head mean attention-mass recall [Hq]).
    """
    import numpy as np
    nq, hq, d = q.shape
    t, hkv, _ = k_exact.shape
    g = hq // hkv
    npg = t // page
    tp = min(top_pages, npg)
    rec, mass = np.zeros(hq), np.zeros(hq)
    for hh in range(hq):
        kv = hh // g
        le = (q[:, hh] @ k_exact[: npg * page, kv].T) / math.sqrt(d)               # [NQ,T]
        la = (q[:, hh] @ k_approx[: npg * page, kv].T) / math.sqrt(d)
        pe = le.reshape(nq, npg, page).max(-1)
        pa = la.reshape(nq, npg, page).max(-1)
        se = np.argpartition(-pe, tp - 1, axis=1)[:, :tp]
        sa = np.argpartition(-pa, tp - 1, axis=1)[:, :tp]
        me = np.zeros((nq, npg), bool)
        ma = np.zeros((nq, npg), bool)
        np.put_along_axis(me, se, True, 1)
        np.put_along_axis(ma, sa, True, 1)
        rec[hh] = ((me & ma).sum(1) / tp).mean()
        p = np.exp(le - le.max(1, keepdims=True))
        pm = p.reshape(nq, npg, page).sum(-1)
        mass[hh] = ((pm * ma).sum(1) / np.maximum((pm * me).sum(1), 1e-30)).mean()
    return rec, mass


def load_bf16(path, shape):
    import numpy as np
    bits = np.fromfile(path, dtype='<u2')
    if bits.size != int(np.prod(shape)):
        raise ValueError(f'{path}: size {bits.size} != {shape}')
    return (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def run_fakv_real(capb_dir=CAPB_DIR, cases=CAPB_CASES, query_stride=8, recall_layers=4):
    """Real-dump FAKV screen. Hashes every file it reads (SHA-256, full)."""
    import numpy as np
    capb_dir = Path(capb_dir)
    manifest, per_case = [], {}
    sums = {}
    if (capb_dir / 'SHA256SUMS').is_file():
        for line in (capb_dir / 'SHA256SUMS').read_text().splitlines():
            if line.strip():
                s, name = line.split(maxsplit=1)
                sums[name.strip()] = s
    for case in cases:
        ddir = capb_dir / f'dump_32k_{case}'
        meta = json.loads((ddir / 'meta.json').read_text())
        t, nq, hq, hkv, d = (meta[x] for x in ('T', 'NQ', 'n_head_q', 'n_head_kv', 'head_dim'))
        layers = list(meta['layers'])
        keys = {}
        for layer in layers:
            path = ddir / f'k_{layer}.bin'
            digest = sha256(path)
            rel = f'dump_32k_{case}/k_{layer}.bin'
            manifest.append({'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size,
                             'sha256sums_match': sums.get(rel) == digest if rel in sums else None})
            keys[layer] = load_bf16(path, (t, hkv, d))
        res = {'T': t, 'n_head_kv': hkv, 'head_dim': d, 'layers': layers, 'windows': {}}
        for m in WINDOWS:
            wins = [layers[i:i + m] for i in range(0, len(layers) - m + 1, m)]
            coll, hp = [], []
            for win in wins:
                stack = np.stack([keys[layer] for layer in win])
                coll.append(window_plane_retention_np(stack, head_preserving=False))
                hp.append(window_plane_retention_np(stack, head_preserving=True))
            coll, hp = np.stack(coll), np.stack(hp)                                # [W,P]
            res['windows'][str(m)] = {
                'n_windows': len(wins),
                'collapsed_mean_retention': _r(coll.mean()), 'collapsed_p10_plane': _r(np.percentile(coll, 10)),
                'head_preserving_mean_retention': _r(hp.mean()), 'head_preserving_p10_plane': _r(np.percentile(hp, 10)),
                'head_preserving_min_window_mean': _r(hp.mean(1).min()),
                'per_window_head_preserving_mean': [_r(x) for x in hp.mean(1)],
                'index_bytes_per_tok_per_layer_fp8': {'collapsed': d // 2 * 2 / m, 'head_preserving': d // 2 * 2 * hkv / m},
            }
        # head-preserving page recall@128 for the first `recall_layers` layers, rank-1 window latent
        rec_rows = {}
        for m in WINDOWS:
            worst, means, mass_means = [], [], []
            for i in range(0, min(recall_layers, len(layers)) - m + 1 if m <= recall_layers else 0, m):
                win = layers[i:i + m]
                approx = rank1_reconstruct_np(np.stack([keys[layer] for layer in win]), head_preserving=True)
                for j, layer in enumerate(win):
                    q = load_bf16(ddir / f'q_{layer}.bin', (nq, hq, d))[::query_stride]
                    r, ms = page_recall_np(q, keys[layer], approx[j])
                    worst.append(r.min())
                    means.append(r.mean())
                    mass_means.append(ms.mean())
            rec_rows[str(m)] = {'layers_scored': layers[:recall_layers], 'queries_per_layer': len(range(0, nq, query_stride)),
                                'mean_recall_at_128_pages': _r(_mean(means)), 'worst_head_recall_at_128_pages': _r(min(worst)),
                                'mean_attention_mass_recall_vs_exact_topk': _r(_mean(mass_means))}
        res['head_preserving_page_recall'] = rec_rows
        per_case[case] = res
        del keys
    return {'manifest': manifest, 'cases': per_case}


def fakv_gate(real):
    cases = real['cases'].values()
    ret = min(c['windows']['2']['head_preserving_mean_retention'] for c in cases)
    rec = min(c['head_preserving_page_recall']['2']['worst_head_recall_at_128_pages'] for c in cases)
    go = ret >= FAKV_RETENTION_GATE and rec >= FAKV_RECALL_GATE
    return {'verdict': 'GO' if go else 'NO-GO',
            'rule': f'GO iff min-case head-preserving M=2 rank-1 retention >= {FAKV_RETENTION_GATE} AND '
                    f'worst-head page recall@{TOP_PAGES} (M=2) >= {FAKV_RECALL_GATE}',
            'm2_head_preserving_retention_min_case': ret, 'm2_worst_head_recall_min_case': rec,
            'gates': 'M2 FlashAdapter-KV dense-27B Colab Mass-KL pilot (w0g-A3)'}


def synthetic_window(m, t, h, d, snr, seed=0):
    """Calibrated synthetic: every (layer, head) column of plane p = a_c * u_t + noise.

    Expected rank-1 retention ~= snr / (snr + 1) per plane for unit-norm column gains.
    """
    import random
    rng = random.Random(seed)
    sig = math.sqrt(snr)
    gains = [[cmath.exp(1j * rng.uniform(0, 2 * math.pi)) for _ in range(m * h)] for _ in range(d // 2)]
    win = [[[[0.0] * d for _ in range(h)] for _ in range(t)] for _ in range(m)]
    for p in range(d // 2):
        for ti in range(t):
            u = complex(rng.gauss(0, 1), rng.gauss(0, 1)) / math.sqrt(2) * sig
            for li in range(m):
                for hi in range(h):
                    n = complex(rng.gauss(0, 1), rng.gauss(0, 1)) / math.sqrt(2)
                    z = gains[p][li * h + hi] * u + n
                    win[li][ti][hi][p] = z.real
                    win[li][ti][hi][p + d // 2] = z.imag
    return win


def run_fakv_synthetic(seed=0):
    rows = []
    for snr in (0.25, 1.0, 9.0):
        for m in WINDOWS:
            r = _mean(window_plane_retention_py(synthetic_window(m, 96, 2, 4, snr, seed), head_preserving=False))
            n = 2 * m
            rows.append({'snr': snr, 'M': m, 'retention': _r(r), 'expected_approx': _r((n * snr + 1) / (n * snr + n))})
    return rows


# ----------------------------------------------------------------------------- (b) MLI
def parse_topk_trace(path):
    """Records <int32 layer><int32 n_idx><int32[n_idx]>. Returns (layer order, {layer: [set per step]})."""
    raw = array('i')
    raw.frombytes(Path(path).read_bytes())
    if raw.itemsize != 4:
        raise RuntimeError('int32 array expected')
    import sys
    if sys.byteorder != 'little':
        raw.byteswap()
    per_layer, order, pos = {}, [], 0
    while pos < len(raw):
        layer, n = raw[pos], raw[pos + 1]
        if n <= 0 or pos + 2 + n > len(raw):
            raise ValueError(f'{path}: corrupt record at int {pos}')
        if layer not in per_layer:
            per_layer[layer] = []
            order.append(layer)
        per_layer[layer].append(frozenset(raw[pos + 2: pos + 2 + n]))
        pos += 2 + n
    return order, per_layer


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def recall_at_k(reused, target):
    """Fraction of the target layer's true selection covered by the reused (earlier) selection."""
    return len(reused & target) / len(target) if target else 1.0


def forced_region(sets):
    """Data-driven sink+local band shared by every layer at one step: leading run from 0 and
    trailing contiguous run at the max index, minimised over layers."""
    lead, trail, hi = None, None, None
    for s in sets:
        a = 0
        while a in s:
            a += 1
        top = max(s)
        b = 0
        while top - b in s:
            b += 1
        lead = a if lead is None else min(lead, a)
        trail = b if trail is None else min(trail, b)
        hi = top if hi is None else min(hi, top)
    return frozenset(range(lead)) | frozenset(range(hi - trail + 1, hi + 1))


def mli_overlap(order, per_layer):
    steps = min(len(per_layer[x]) for x in order)
    out = {}
    for variant in ('raw', 'content_only'):
        acc = {'depth1_jaccard': [], 'depth1_recall': [], 'depth2_jaccard': [], 'depth2_recall': [],
               'prev_step_same_layer_jaccard': [], 'prev_step_same_layer_recall': []}
        per_pair = {}
        for t in range(steps):
            sets = [per_layer[x][t] for x in order]
            if variant == 'content_only':
                f = forced_region(sets)
                sets = [s - f for s in sets]
                prev = [per_layer[x][t - 1] - f for x in order] if t else None
            else:
                prev = [per_layer[x][t - 1] for x in order] if t else None
            for j in range(1, len(order)):
                jac = jaccard(sets[j - 1], sets[j])
                acc['depth1_jaccard'].append(jac)
                acc['depth1_recall'].append(recall_at_k(sets[j - 1], sets[j]))
                per_pair.setdefault(f'{order[j - 1]}->{order[j]}', []).append(jac)
                if j >= 2:
                    acc['depth2_jaccard'].append(jaccard(sets[j - 2], sets[j]))
                    acc['depth2_recall'].append(recall_at_k(sets[j - 2], sets[j]))
            if prev is not None:
                for j in range(len(order)):
                    acc['prev_step_same_layer_jaccard'].append(jaccard(prev[j], sets[j]))
                    acc['prev_step_same_layer_recall'].append(recall_at_k(prev[j], sets[j]))
        row = {f'mean_{k}': _r(_mean(v)) for k, v in acc.items()}
        row['min_step_depth1_jaccard'] = _r(min(acc['depth1_jaccard']))
        row['per_pair_mean_depth1_jaccard'] = {k: _r(_mean(v)) for k, v in per_pair.items()}
        out[variant] = row
    out['steps'] = steps
    out['layers'] = order
    out['k'] = len(per_layer[order[0]][0])
    return out


def mli_gate(results):
    vals = {ctx: r['overlap']['raw']['mean_depth1_jaccard'] for ctx, r in results.items()}
    go = bool(vals) and all(v >= MLI_JACCARD_GATE for v in vals.values())
    return {'verdict': 'GO' if go else 'NO-GO',
            'rule': f'GO iff raw mean depth-1 Jaccard >= {MLI_JACCARD_GATE} at both contexts (w1l-A1)',
            'mean_depth1_jaccard': vals,
            'content_only_mean_depth1_jaccard': {c: r['overlap']['content_only']['mean_depth1_jaccard'] for c, r in results.items()},
            'gates': 'M3 QSA-MLI-STREAM-1 dual-stream overlap (w1l-A2)'}


def run_mli(trace_dir=TRACE_DIR, files=None):
    files = files or TRACE_FILES
    results = {}
    for ctx, name in files.items():
        path = Path(trace_dir) / name
        order, per_layer = parse_topk_trace(path)
        results[ctx] = {'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size,
                        'overlap': mli_overlap(order, per_layer)}
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--trace-dir', type=Path, default=TRACE_DIR)
    ap.add_argument('--capb-dir', type=Path, default=CAPB_DIR)
    ap.add_argument('--skip-fakv-real', action='store_true')
    ap.add_argument('--query-stride', type=int, default=8)
    ap.add_argument('--recall-layers', type=int, default=4)
    args = ap.parse_args(argv)
    mli = run_mli(args.trace_dir)
    receipt = {'task_id': 'QSA-FAKV-XLAYER-AND-MLI-SCREEN-1', 'cu': 0, 'gpu': False,
               'screen_b_mli': {'intake': 'intake-4533', 'traces': mli, 'gate': mli_gate(mli)}}
    fakv = {'intake': 'intake-4511', 'method': 'Complex RRR rank-1 (== rank-1 complex SVD of per-RoPE-plane '
            'key matrix, rotate_half pairing d,d+D/2); non-overlapping windows of consecutive global-FA layers '
            '(layers 4 apart); collapsed = 1 latent for M*H_kv columns, head_preserving = 1 latent per kv head',
            'synthetic_calibration': run_fakv_synthetic()}
    if args.skip_fakv_real:
        fakv['real'] = None
        fakv['gate'] = {'verdict': 'NO-GO', 'reason': 'real CAP-B dumps not evaluated (--skip-fakv-real)'}
    else:
        real = run_fakv_real(args.capb_dir, query_stride=args.query_stride, recall_layers=args.recall_layers)
        fakv['real'] = real
        fakv['gate'] = fakv_gate(real)
    receipt['screen_a_fakv'] = fakv
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1, sort_keys=False) + '\n')
    print(json.dumps({'fakv': fakv['gate'], 'mli': receipt['screen_b_mli']['gate']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
