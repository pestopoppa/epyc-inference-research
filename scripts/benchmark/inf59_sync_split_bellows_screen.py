#!/usr/bin/env python3
"""INF59 saved-capture screen; CPU reference only, no serving/runtime changes.

Bellows-style restricted diagonal complex-band regression, not a reproduction of
its residual-state encoder. Norms precede captured RoPE and remain explicit:
undo only RoPE, fit normalized K, restore RoPE; never absorb q_norm/k_norm.
Output KL means KL(softmax(dense attention output), softmax(candidate output)),
NOT vocabulary KL or key-token KL. C3 is the actual zero-up initialization
of the PHOTON rank-22 residual, NOT a trained PHOTON checkpoint.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

TASK = 'INF59-SYNC-SPLIT-AND-BELLOWS-SCREEN-1'
LAYERS = tuple(range(3, 64, 4))
ROOT = Path('/mnt/raid0/llm/tmp/lod_offline_screen_20261209')
THETA = 1e7
SINK, LOCAL = 64, 512


def rope(x, positions, inverse=False):
    """Text IMRoPE: split-half pairs (i,i+32); nonrotary 64:256 exact.

    Text uses identical t/h/w positions, so [11,11,10,0] section routing
    reduces to this frequency sequence. No YaRN extension in capture config.
    """
    y = np.array(x, dtype=np.float32, copy=True)
    # Match ggml_mrope_cache_init's float32 theta recurrence, rather than
    # independently exponentiating each frequency in double precision.
    angle = np.empty((len(positions), 32), np.float32)
    angle[:, 0] = positions
    step = np.float32(THETA ** (-2 / 64))
    for band in range(1, 32):
        angle[:, band] = angle[:, band-1] * step
    if inverse:
        angle = -angle
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = y[..., :32].copy(), y[..., 32:64].copy()
    y[..., :32], y[..., 32:64] = a * c - b * s, a * s + b * c
    return y


def band_fit(source, target, key):
    """Least squares per head/frequency, complex for rotary K; real elsewhere."""
    a = np.ones(source.shape[::2], np.complex64)  # [heads, dim]
    if key:
        x = source[..., :32] + 1j * source[..., 32:64]
        y = target[..., :32] + 1j * target[..., 32:64]
        a[:, :32] = (x.conj() * y).sum(1) / np.maximum((abs(x)**2).sum(1), 1e-12)
    start = 64 if key else 0
    x, y = source[..., start:], target[..., start:]
    a[:, start:] = (x * y).sum(1) / np.maximum((x*x).sum(1), 1e-12)
    return a


def band_apply(x, a, key):
    y = np.array(x, np.float32, copy=True)
    start = 0
    if key:
        z = (x[..., :32] + 1j*x[..., 32:64]) * a[:, None, :32]
        y[..., :32], y[..., 32:64] = z.real, z.imag
        start = 64
    y[..., start:] *= a[:, None, start:].real
    return y


def consensus_weights(arrays, key):
    """Rank-one reduced-rank regression per head/band over a layer group.

    For captured normalized KV, the optimal consensus subspace is the top
    eigenvector of X^H X. Complex rotary bands never mix distinct frequencies;
    real nonrotary coordinates are fit separately. This restricts sharing to
    corresponding heads/coordinates, instead of assuming a residual encoder.
    """
    count, heads, _, dim = np.shape(arrays)
    enc = [np.zeros((heads, dim), np.complex64) for _ in range(count)]
    ranges = [(0, 32, True), (64, 256, False)] if key else [(0, 256, False)]
    for lo, hi, complex_band in ranges:
        x = np.stack([a[..., lo:hi] + 1j*a[..., 32:64] if complex_band else a[..., lo:hi] for a in arrays], -1)
        gram = np.einsum('htdg,htde->hdge', x.conj(), x, optimize=True)
        _, vectors = np.linalg.eigh(gram)
        top = vectors[..., -1]
        for i in range(count):
            enc[i][:, lo:hi] = top[..., i]
    return enc


def encode(arrays, weights, key):
    return sum(band_apply(a, w, key) for a, w in zip(arrays, weights))


def pack4(x):
    """Actually pack symmetric int4, fp16 scale per 32 coordinates; return bytes."""
    b = np.asarray(x, np.float32).reshape(-1, 32)
    scale = (np.max(abs(b), axis=1) / 7).astype(np.float16)
    q = np.clip(np.rint(b / np.where(scale[:, None] == 0, 1, scale[:, None])), -7, 7)
    u = (q.astype(np.int8) + 8).astype(np.uint8)
    packed = u[:, ::2] | (u[:, 1::2] << 4)
    return packed, scale


def unpack4(record, shape):
    p, s = record
    u = np.empty((len(s), 32), np.uint8)
    u[:, ::2], u[:, 1::2] = p & 15, p >> 4
    return ((u.astype(np.float32)-8)*s[:, None]).reshape(shape)


def codec(x):
    p = pack4(x)
    return unpack4(p, x.shape), sum(v.nbytes for v in p)


def pooled(x, cells):
    groups = np.array_split(np.arange(x.shape[1]), cells)
    return np.stack([x[:, g].mean(1) for g in groups], 1), np.array([len(g) for g in groups])


def softmax(x):
    x = np.asarray(x, np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    safe = np.where(np.isfinite(m), m, 0)
    e = np.exp(x-safe)
    return e / np.maximum(e.sum(-1, keepdims=True), 1e-300)


def partial(z, v):
    m = np.max(z, axis=-1, keepdims=True) if z.shape[-1] else np.full((len(z), 1), -np.inf)
    w = np.exp(z-np.where(np.isfinite(m), m, 0))
    total = w.sum(-1, keepdims=True)
    out = w @ v / np.maximum(total, 1e-300)
    lse = np.where(total > 0, m + np.log(np.maximum(total, 1e-300)), -np.inf)
    return out, lse


def merge(a, b):
    oa, la = a
    ob, lb = b
    m = np.maximum(la, lb)
    m = np.where(np.isfinite(m), m, 0)
    wa, wb = np.exp(la-m), np.exp(lb-m)
    return (wa*oa+wb*ob) / np.maximum(wa+wb, 1e-300)


def metrics(ref, out):
    p, q = softmax(ref), softmax(out)
    return dict(output_kl=float(np.maximum((p*np.log(np.maximum(p, 1e-300)/np.maximum(q, 1e-300))).sum(-1), 0).mean()),
                cosine=float(np.mean(np.sum(ref*out, -1) / np.maximum(np.linalg.norm(ref, axis=-1)*np.linalg.norm(out, axis=-1), 1e-30))),
                relative_l2=float(np.mean(np.linalg.norm(ref-out, axis=-1)/np.maximum(np.linalg.norm(ref, axis=-1), 1e-30))),
                max_abs=float(np.max(abs(ref-out))))


def output(q, k, v, positions, qpos, bias=None):
    # Captured learned q_norm/k_norm already applied; do not normalize twice.
    z = q.astype(np.float64) @ k.astype(np.float64).T / math.sqrt(k.shape[-1])
    if bias is not None:
        z += bias
    z = np.where(positions[None, :] <= qpos[:, None], z, -np.inf)
    return softmax(z) @ v.astype(np.float64), z


def photon(k, v, cells, rung, bias=0.):
    """C0 plain means; C1 log count; C2 adds calibrated scalar; C3 zero up."""
    n = k.shape[1]
    kp, counts = pooled(k[:, SINK:n-LOCAL], cells)
    vp, _ = pooled(v[:, SINK:n-LOCAL], cells)
    # Physical fp16 records, exactly as charged by accounting.
    kp, vp = kp.astype(np.float16).astype(np.float32), vp.astype(np.float16).astype(np.float32)
    groups = np.array_split(np.arange(SINK, n-LOCAL), cells)
    pos = np.r_[np.arange(SINK), [g[-1] for g in groups], np.arange(n-LOCAL, n)]
    b = np.r_[np.zeros(SINK), np.zeros(cells) if rung == 'C0' else np.log(counts)+bias, np.zeros(LOCAL)]
    return np.concatenate([k[:, :SINK], kp, k[:, n-LOCAL:]], 1), np.concatenate([v[:, :SINK], vp, v[:, n-LOCAL:]], 1), pos, b


def accounting(n):
    """Whole 16-layer allocation; bytearray padding makes all arms identical.

    Shared groups of four global layers; K/V full-width int4 + per32 fp16
    scales. Per-layer arm pools by four before int4. All maps float32,
    including separate real/imag coefficients. fp16 exact sink+window.
    PHOTON rank22 down/up/slot matrices included even when up is zero.
    """
    cold = n-SINK-LOCAL
    exact = 16*4*(SINK+LOCAL)*256*2*2
    # band_fit stores two actual complex64 [4,256] arrays per layer,
    # including unused imaginary/nonrotary entries. Charge all of them.
    maps = 16*4*2*256*8
    record = 4*4*cold*2*(256//2+256//32*2)
    budget = exact+2*maps+record+16*64
    result = {}
    for arm in ('consensus', 'per_layer', 'C0', 'C1', 'C2', 'C3'):
        model = 2*maps if arm == 'consensus' else maps if arm == 'per_layer' else (16*4*4 if arm == 'C2' else 0)
        if arm in ('consensus', 'per_layer'):
            cells, payload, meta = cold if arm == 'consensus' else math.ceil(cold/4), record, 16*64
        else:
            if arm == 'C3':
                # The deterministic array_split grouping has max width
                # ceil(cold/cells); charge its rank22 slot matrix exactly.
                model = 16*2*(2*256*22+22)*4
                for _ in range(10):
                    cells = (budget-exact-model-16*64)//(16*(4*2*256*2+8))
                    updated = 16*2*(2*256*22+math.ceil(cold/cells)*22)*4
                    if updated == model:
                        break
                    model = updated
            # Four KV heads; K+V fp16 + int32 end position + int32 count.
            cells = (budget-exact-model-16*64)//(16*(4*2*256*2+8))
            payload, meta = cells*16*4*2*256*2, 16*64+cells*16*8
        used = exact+model+payload+meta
        assert used <= budget
        pad = np.zeros(budget-used, np.uint8)
        result[arm] = dict(cells=int(cells), exact_bytes=exact, map_bytes=model,
                           packed_kv_bytes=payload, metadata_bytes=meta,
                           padding_bytes=pad.nbytes, physical_bytes=used+pad.nbytes)
    return result


def latency_model(qwen4=None):
    cfgpath = Path('/mnt/raid0/llm/models/Qwen/Qwen4-35B-A3B-meta/config.json')
    cfg = qwen4 if qwen4 is not None else json.loads(cfgpath.read_text())['text_config']
    shapes = [('Qwen3.8-27B', 16, 4, 24), ('Qwen4-35B-A3B', cfg['layer_types'].count('full_attention'), cfg['num_key_value_heads'], cfg['num_attention_heads'])]
    rows = []
    for model, layers, heads, qheads in shapes:
        for n in (32768, 65536, 131072, 262144):
            for k in (512, 1024, 2048, 4096):
                for bw in (539.3, 134.8):
                    for floor in (20, 50):
                        scan = layers*heads*(n-SINK-LOCAL)*256*2
                        transfer = layers*heads*k*256*2*2
                        query = layers*qheads*256*4
                        # Two independent links may ideally shard heads evenly.
                        search_ms = scan/(bw*1e6)
                        h2d_ms = transfer/(2*28.9e6)
                        d2h_ms = query/(2*24e6)
                        join_ms = layers*2*floor/1000
                        total = search_ms+h2d_ms+d2h_ms+join_ms
                        rows.append(dict(model=model, context=n, k=k, host_GBs=bw, launch_sync_us=floor,
                                         key_scan_bytes=scan, kv_transfer_bytes=transfer,
                                         search_lower_bound_ms=search_ms, h2d_ms=h2d_ms, d2h_ms=d2h_ms,
                                         launch_sync_ms=join_ms, required_token_slack_ms=total,
                                         fits_hypothetical_slack_ms={str(s): total <= s for s in (1, 5, 10, 20, 50)}))
    return dict(verdict='DROP', reason='No measured MI210 token slack supplied; synchronous current-query joins cannot use next-token overlap without changing semantics. Bounds exclude dot products, top-k, gathers and index maintenance.',
                two_MI210_links='optimistic perfect head sharding; no PCIe full-duplex contention',
                measured_token_slack_ms=None, qwen4_config=str(cfgpath),
                alternatives='CPU attention can return O+LSE rather than selected KV: replace H2D with layers*qheads*(256+1)*4 bytes; CPU score/reduction cost still required.', rows=rows)


def load(case, layer):
    return [np.load(ROOT/f'dump_32k_{case}'/f'{c}_{layer}.npy', mmap_mode='r') for c in 'QKV']


def fit_group(layers, prefix):
    ks, vs = [], []
    for layer in layers:
        _, k, v = load('p0', layer)
        ks.append(rope(k[:, :prefix], np.arange(prefix), True))
        vs.append(v[:, :prefix].astype(np.float32))
    ek, ev = consensus_weights(ks, True), consensus_weights(vs, False)
    ck, _ = codec(encode(ks, ek, True))
    cv, _ = codec(encode(vs, ev, False))
    fits = {}
    for i, layer in enumerate(layers):
        fits[layer] = {'consensus': (band_fit(ck, ks[i], True), band_fit(cv, vs[i], False)),
                       'per_layer': (band_fit(ks[i], ks[i], True), band_fit(vs[i], vs[i], False)),
                       'encoders': (ek, ev)}
    return fits


def candidates(case, layers, fits, ledger):
    raw = {layer: load(case, layer) for layer in layers}
    n = raw[layers[0]][1].shape[1]
    mid = slice(SINK, n-LOCAL)
    pos = np.arange(SINK, n-LOCAL)
    ek, ev = fits[layers[0]]['encoders']
    ck = encode([rope(raw[layer_id][1][:, mid], pos, True) for layer_id in layers], ek, True)
    cv = encode([raw[layer_id][2][:, mid].astype(np.float32) for layer_id in layers], ev, False)
    ck, _ = codec(ck)
    cv, _ = codec(cv)
    for layer in layers:
        q, k, v = raw[layer]
        out = {}
        for name in ('consensus', 'per_layer'):
            ak, av = fits[layer][name]
            if name == 'consensus':
                kk, vv = ck, cv
            else:
                kk = rope(k[:, mid], pos, True)
                kk, _ = pooled(kk, ledger[name]['cells'])
                vv, _ = pooled(v[:, mid].astype(np.float32), ledger[name]['cells'])
                kk, _ = codec(kk)
                vv, _ = codec(vv)
                groups = np.array_split(np.arange(len(pos)), ledger[name]['cells'])
                kk = np.repeat(kk, [len(g) for g in groups], axis=1)
                vv = np.repeat(vv, [len(g) for g in groups], axis=1)
            kk = rope(band_apply(kk, ak, True), pos)
            vv = band_apply(vv, av, False)
            out[name] = (np.concatenate([k[:, :SINK], kk, k[:, n-LOCAL:]], 1), np.concatenate([v[:, :SINK], vv, v[:, n-LOCAL:]], 1), np.arange(n), None)
        yield layer, q, k, v, out


def evaluate_layer(q, k, v, arms, queries, calibrate=False, c2=None):
    n, nq = k.shape[1], q.shape[1]
    qi = np.arange(0, min(queries, nq)) if calibrate else np.arange(nq-queries, nq)
    qpos = n-nq+qi
    refs, outputs = [], {name: [] for name in arms}
    sparse = {str(b): [] for b in (512, 1024, 2048, 4096)}
    heads, errors, biases = [], [], []
    for h in range(4):
        qq = q[h*6:(h+1)*6, qi].reshape(-1, 256)
        qp = np.tile(qpos, 6)
        ref, z = output(qq, k[h], v[h], np.arange(n), qp)
        if calibrate:
            trial = []
            a = arms['C2']
            for b in (-4., -2., -1., 0., 1., 2., 4.):
                bias = a[3].copy()
                bias[SINK:-LOCAL] += b
                o, _ = output(qq, a[0][h], a[1][h], a[2], qp, bias)
                trial.append((metrics(ref, o)['output_kl'], b))
            biases.append(min(trial)[1])
            continue
        refs.append(ref)
        cold = np.arange(SINK, n-LOCAL)
        hot = np.r_[np.arange(SINK), np.arange(n-LOCAL, n)]
        merged = merge(partial(z[:, cold], v[h, cold]), partial(z[:, hot], v[h, hot]))
        errors.append(float(np.max(abs(ref-merged))))
        for budget in (512, 1024, 2048, 4096):
            sel = np.argpartition(z[:, cold], -min(budget, len(cold)), axis=1)[:, -min(budget, len(cold)):]
            zz = np.take_along_axis(z[:, cold], sel, axis=1)
            weights = softmax(np.c_[z[:, hot], zz])
            oo = weights[:, :len(hot)] @ v[h, hot] + np.einsum('rk,rkd->rd', weights[:, len(hot):], v[h, cold[sel]])
            sparse[str(budget)].append(oo)
            for group_head in range(6):
                sl = slice(group_head*queries, (group_head+1)*queries)
                heads.append(dict(kv_head=h, query_head=h*6+group_head,
                                  k=budget, **metrics(ref[sl], oo[sl])))
        for name, a in arms.items():
            bias = a[3]
            if name == 'C2':
                bias = bias.copy()
                bias[SINK:-LOCAL] += c2[h]
            oo, _ = output(qq, a[0][h], a[1][h], a[2], qp, bias)
            outputs[name].append(oo)
    if calibrate:
        return biases
    ref = np.concatenate(refs)
    return dict(exact_merge_max_abs=max(errors), samples=len(ref), query_indices=qi.tolist(),
                sparse={b: metrics(ref, np.concatenate(o)) for b, o in sparse.items()}, sparse_per_kv_head=heads,
                arms={name: metrics(ref, np.concatenate(o)) for name, o in outputs.items()})


def verdict(rows):
    wins = []
    for layer in LAYERS:
        cases = [r for r in rows if r['layer'] == layer]
        # Must beat the strongest PHOTON control on BOTH independent holdouts.
        wins.append(all(r['arms']['consensus']['output_kl'] <= .7*min(r['arms'][c]['output_kl'] for c in ('C0', 'C1', 'C2', 'C3')) for r in cases))
    return dict(verdict='GO' if sum(wins) >= 12 else 'DROP', qualifying_layers=sum(wins), required_layers=12,
                threshold_reduction=.30, layer_pass=dict(zip(map(str, LAYERS), wins)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--queries', type=int, default=8)
    ap.add_argument('--prefix', type=int, default=16384)
    ap.add_argument('--out', type=Path, default=Path('data/p2-cpu-probes')/f'{TASK}.json')
    args = ap.parse_args()
    if not 1 <= args.queries <= 128 or not 1 <= args.prefix <= 16384:
        ap.error('queries must be 1..128 and calibration prefix 1..16384')
    started = time.time()
    ledger = accounting(32768)
    rows = []
    for start in range(0, 16, 4):
        group = LAYERS[start:start+4]
        fits = fit_group(group, args.prefix)
        c2 = {}
        for case in ('p0', 'p1'):
            for layer, q, k, v, arms in candidates(case, group, fits, ledger):
                for rung in ('C0', 'C1', 'C2', 'C3'):
                    arms[rung] = photon(k, v, ledger[rung]['cells'], rung)
                if case == 'p0':
                    c2[layer] = evaluate_layer(q, k, v, arms, args.queries, True)
                r = evaluate_layer(q, k, v, arms, args.queries, c2=c2[layer])
                rows.append(dict(case=case, layer=layer, calibrated_c2=c2[layer], **r))
                print(f'{case} layer={layer} merge={r["exact_merge_max_abs"]:.3g} consensus_KL={r["arms"]["consensus"]["output_kl"]:.6g}', flush=True)
    a = latency_model()
    a['exact_merge_max_abs'] = max(r['exact_merge_max_abs'] for r in rows)
    a['exact_merge_tolerance'] = 1e-10
    a['exact_merge_pass'] = a['exact_merge_max_abs'] <= a['exact_merge_tolerance']
    if not a['exact_merge_pass']:
        a['reason'] = 'Exact partition discrepancy exceeds A/A tolerance'
    result = dict(task=TASK, part_a=a, part_b=verdict(rows), per_layer=rows, byte_ledger=ledger,
                  elapsed_seconds=time.time()-started,
                  protocol=dict(geometry='24Q/4KV/d256; 16 full-attention layers 3,7,...,63; 48 GDN layers never read or changed',
                                capture='Q float32 [24,256,256], K/V float16 [4,32768,256]; Q/K post learned RMS norms and post RoPE',
                                rope=dict(theta=THETA, rotary_dims=64, pairs='(i,i+32)', nonrotary_dims=192, positions='text t=h=w=0..32767', freq_scale=1., extension=0.),
                                norm_placement='saved Q,K include learned q_norm/k_norm; inverse RoPE preserves these; no normalization absorbed or refit',
                                calibration=f'p0 K/V prefix [0,{args.prefix}); C2 first {args.queries} captured query positions; evaluation last queries disjoint',
                                holdout=f'p0 causal suffix and independent p1; last {args.queries} query positions, all 24 heads, all 16 layers',
                                consensus='rank-one cross-layer covariance encoder over four global layers per KV head/band; complex rotary K, real nonrotary K/V; quantize consensus before LS decoder fit; no residual-state encoder, no key whisper, no gradients',
                                photon='C0 plain pool; C1 log(cell count); C2 grid-calibrated per-layer/KV-head scalar; C3 rank22 zero-up initialization, same C1 output with maps charged; trained checkpoint unavailable',
                                landmarks='none; shared exact sink64/window512 policy; plain post-RoPE PHOTON pooling, center alignment off',
                                metric='attention-output softmax KL nats at temperature1; cosine/relative L2; not full-vocabulary KLD',
                                numerical='float64 reference/merge; codec arithmetic float32, int4 packed with fp16 block scales; no device execution',
                                bytes='persistent whole-model packed allocation including maps, scales, cell counts/positions, 64-byte per-layer headers and explicit zero padding; maps are complex64 including unused entries; reconstructed scratch excluded from cache and not claimed runtime resident',
                                limitations=['C3 is zero training initialization, not trained reference', 'Q/K/V proxy cannot evaluate recurrent propagation, retrieval accuracy, protected spans or vocabulary KL', 'Latency is analytical lower bounds, not hardware benchmark']),
                  provenance={})
    for path in (Path(__file__), ROOT/'capture_qkv.cpp', ROOT/'run_lod_screen.py', ROOT/'prompt_smoke.log', Path('/mnt/raid0/llm/models/Qwen/Qwen4-35B-A3B-meta/config.json'),
                 Path('/mnt/raid0/llm/tmp/dive-20261211/repos/BellowsKV/bellowskv/fit.py'), Path('/mnt/raid0/llm/tmp/dive-20261211/repos/BellowsKV/LICENSE')):
        result['provenance'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for case in ('p0', 'p1'):
        for layer in LAYERS:
            for kind in 'QKV':
                path = ROOT/f'dump_32k_{case}'/f'{kind}_{layer}.npy'
                h = hashlib.sha256()
                with path.open('rb') as f:
                    for chunk in iter(lambda: f.read(8*1024*1024), b''):
                        h.update(chunk)
                result['provenance'][str(path)] = h.hexdigest()
    payload = json.dumps(result, indent=2, allow_nan=False)+'\n'
    for dest in (args.out, Path('/mnt/raid0/llm/tmp/dec11_s2')/f'{TASK}.json'):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload)
    print(json.dumps(dict(part_a=a['verdict'], merge=a['exact_merge_max_abs'], part_b=result['part_b'], seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
