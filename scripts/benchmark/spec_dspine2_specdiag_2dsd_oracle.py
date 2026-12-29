#!/usr/bin/env python3
"""Offline oracle for SPEC-DSPINE2-SPECDIAG-AND-2DSD-ORACLE-1 (pure Python, zero GPU).

Three independent gates: SpecDiag L3 classifier, CascadeVerify/Looped early-loop
analyzer, TALA absorbed-vs-reference parity checker + Polyphase K-state harness.
"""
import json
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'data/c26-campaign-20261130/SPEC-DSPINE2-SPECDIAG-AND-2DSD-ORACLE-1-OFFLINE.json'
WINDOW = 2048
H_HI, H_LO = 1.20, 0.35
RULES = ('R1_beyond_window_retrieval', 'R2_in_window_retrieval_low_H', 'R3_in_window_retrieval_mid_H',
         'R4_in_window_retrieval_high_H', 'R5_no_source_low_H', 'R6_no_source_mid_H', 'R7_no_source_high_H')


# ---------------------------------------------------------------- SpecDiag
def retrieval_distances(tokens):
    """Per token: distance to most recent earlier >=4-gram (fallback 3-gram) ending in the same tokens, else None."""
    last = {3: {}, 4: {}}
    out = []
    for i, t in enumerate(tokens):
        d = None
        for n in (4, 3):
            if i >= n - 1:
                key = tuple(tokens[i - n + 1:i + 1])
                j = last[n].get(key)
                if d is None and j is not None:
                    d = i - j
                last[n][key] = i
        out.append(d)
    return out


def classify_first_rejection(distance, entropy, window=WINDOW):
    """Seven exhaustive deterministic rules (clean-room approximation of the paper's SpecDiag buckets)."""
    if distance is not None and distance > window:
        return RULES[0]
    band = 0 if entropy <= H_LO else (2 if entropy >= H_HI else 1)
    return RULES[(1 if distance is not None else 4) + band]


def specdiag(logs, window=WINDOW):
    """logs: [{'id', 'tokens', 'rejections': [{'pos', 'entropy'}]}] -> counts per rule and retrieval stats."""
    counts = dict.fromkeys(RULES, 0)
    total_tokens = retrieved = beyond = 0
    for log in logs:
        dist = retrieval_distances(log['tokens'])
        total_tokens += len(dist)
        retrieved += sum(d is not None for d in dist)
        beyond += sum(d is not None and d > window for d in dist)
        for r in log['rejections']:
            counts[classify_first_rejection(dist[r['pos']], r['entropy'], window)] += 1
    n_rej = sum(counts.values())
    per_k = {k: round(1000 * v / total_tokens, 3) if total_tokens else 0.0 for k, v in counts.items()}
    return {'n_logs': len(logs), 'n_tokens': total_tokens, 'n_rejections': n_rej, 'rule_counts': counts,
            'rejections_per_1k_tokens': per_k, 'retrievable_token_frac': round(retrieved / max(1, total_tokens), 4),
            'beyond_window_token_frac': round(beyond / max(1, total_tokens), 4)}


def synthetic_logs(n_logs=64, length=8192, seed=1229):
    rng = random.Random(seed)
    logs = []
    for k in range(n_logs):
        toks = [rng.randrange(50000) for _ in range(length)]
        for _ in range(6):  # planted copies: near (<window) and far (>window)
            span = rng.randrange(8, 24)
            gap = rng.choice((300, 900, 3000, 5000))
            dst = rng.randrange(gap + span, length - span)
            toks[dst:dst + span] = toks[dst - gap:dst - gap + span]
        rej = [{'pos': rng.randrange(8, length), 'entropy': rng.choice((0.1, 0.8, 2.0))} for _ in range(40)]
        logs.append({'id': f'synthetic-{k}', 'tokens': toks, 'rejections': rej})
    return logs


def scan_archived_logs(roots, max_files=4000):
    """Inventory data/ and benchmarks/ for token-level spec logs (tokens + rejections keys)."""
    found, scanned = [], 0
    for root in roots:
        for p in Path(root).rglob('*.jsonl'):
            scanned += 1
            if scanned > max_files:
                break
            try:
                with p.open() as f:
                    row = json.loads(f.readline() or '{}')
            except (OSError, ValueError):
                continue
            if isinstance(row, dict) and 'tokens' in row and 'rejections' in row:
                found.append(str(p))
    return {'jsonl_scanned': scanned, 'token_level_logs': found}


# ---------------------------------------------------------------- CascadeVerify
def cascade_output_dist(P, stages):
    """Exact output marginal of the cascade. stages: [(Q_drawn, Q_claimed)] in order main, frozen, fork.

    Candidate is drawn from Q_drawn; verifier accepts with min(1, P/Q_claimed); on reject P <- (P-Q_claimed)+ normalised.
    Lossless iff Q_claimed == Q_drawn (recorded marginal) at every stage (Equation 5 induction).
    """
    n = len(P)
    out = [0.0] * n
    reach = 1.0
    cur = list(P)
    for qd, qc in stages:
        rej = 0.0
        for y in range(n):
            a = qd[y] * (min(1.0, cur[y] / qc[y]) if qc[y] > 0 else 1.0)
            out[y] += reach * a
            rej += qd[y] - a
        res = [max(cur[y] - qc[y], 0.0) for y in range(n)]
        z = sum(res)
        reach *= rej
        cur = [r / z for r in res] if z > 1e-15 else list(cur)
    return [out[y] + reach * cur[y] for y in range(n)]


def cascade_sample(P, stages, rng):
    """Sampling implementation (stages: [Q]) used for seeded empirical cross-check."""
    cur = list(P)
    n = len(P)
    for q in stages:
        y = rng.choices(range(n), q)[0]
        if rng.random() < min(1.0, cur[y] / q[y]):
            return y
        res = [max(cur[i] - q[i], 0.0) for i in range(n)]
        z = sum(res)
        if z > 1e-15:
            cur = [r / z for r in res]
    return rng.choices(range(n), cur)[0]


def rand_dist(rng, n):
    w = [rng.random() ** 2 + 1e-3 for _ in range(n)]
    s = sum(w)
    return [x / s for x in w]


def cascade_oracle(trials=200, vocab=6, seed=7):
    rng = random.Random(seed)
    worst = worst_bad = 0.0
    for _ in range(trials):
        P = rand_dist(rng, vocab)
        qs = [rand_dist(rng, vocab) for _ in range(3)]
        hot = rng.randrange(vocab)
        if rng.random() < .3:
            qs[0] = [1.0 if i == hot else 0.0 for i in range(vocab)]
        lossless = cascade_output_dist(P, [(q, q) for q in qs])
        worst = max(worst, max(abs(a - b) for a, b in zip(lossless, P, strict=True)))
        wrong = [(q, rand_dist(rng, vocab)) for q in qs]  # drafter logits recorded instead of marginals
        bad = cascade_output_dist(P, wrong)
        worst_bad = max(worst_bad, max(abs(a - b) for a, b in zip(bad, P, strict=True)))
    # empirical seeded sampler vs P
    P = rand_dist(rng, vocab)
    qs = [rand_dist(rng, vocab) for _ in range(3)]
    N = 20000
    cnt = [0] * vocab
    for _ in range(N):
        cnt[cascade_sample(P, qs, rng)] += 1
    emp = max(abs(c / N - p) for c, p in zip(cnt, P, strict=True))
    return {'trials': trials, 'max_abs_err_lossless': worst, 'max_abs_err_wrong_marginal': worst_bad,
            'empirical_max_dev_N20000': round(emp, 4),
            'pass': worst < 1e-12 and worst_bad > 1e-3 and emp < 0.02}


def looped_agreement(loops):
    """loops: [[argmax per position] for loop 1..T]; agreement of loops 1..T-1 with final loop."""
    final = loops[-1]
    return [sum(a == b for a, b in zip(lp, final, strict=True)) / len(final) for lp in loops[:-1]]


def looped_gate(loops, go1=0.90, go2=0.96):
    ag = looped_agreement(loops)
    go = ag[0] >= go1 or (len(ag) > 1 and ag[1] >= go2)
    return {'T': len(loops), 'agreement_vs_final': [round(a, 4) for a in ag], 'verdict': 'GO' if go else 'NO-GO'}


def synthetic_loops(T, n=4096, a1=0.93, a2=0.97, seed=3):
    rng = random.Random(seed)
    final = [rng.randrange(1000) for _ in range(n)]
    probs = [a1, a2] + [0.99] * 8
    return [[t if rng.random() < probs[i] else -1 for t in final] for i in range(T - 1)] + [final]


# ---------------------------------------------------------------- TALA / Polyphase
def _mat(rng, r, c):
    return [[rng.gauss(0, 1 / math.sqrt(r)) for _ in range(c)] for _ in range(r)]


def _mv(v, M):  # v (r) x M (r,c)
    return [sum(v[i] * M[i][j] for i in range(len(v))) for j in range(len(M[0]))]


def _softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def tala_parity(steps=8, d=16, dl=4, vocab=32, seed=11):
    """Reference (expanded K/V per step) vs absorbed (W_uk folded into q, W_uv after) shared-latent attention,
    greedy incremental decode; gate: argmax 8/8 and max |logit diff| <= 1e-3."""
    rng = random.Random(seed)
    Wq, Wdkv, Wuk, Wuv, Wo, E = (_mat(rng, d, d), _mat(rng, d, dl), _mat(rng, dl, d), _mat(rng, dl, d),
                                 _mat(rng, d, d), _mat(rng, vocab, d))
    cache, tok, ref_toks, abs_toks, maxdiff = [], 0, [], [], 0.0
    # shared growing latent cache; both paths decode from the same greedy token stream (reference-driven)
    for _ in range(steps):
        x = E[tok]
        cache.append(_mv(x, Wdkv))
        q = _mv(x, Wq)
        sc = [sum(a * b for a, b in zip(q, _mv(c, Wuk), strict=True)) / math.sqrt(d) for c in cache]
        w = _softmax(sc)
        ref_ctx = [sum(w[i] * _mv(cache[i], Wuv)[j] for i in range(len(cache))) for j in range(d)]
        qa = [sum(Wuk[k][j] * q[j] for j in range(d)) for k in range(dl)]
        wa = _softmax([sum(a * b for a, b in zip(qa, c, strict=True)) / math.sqrt(d) for c in cache])
        lat = [sum(wa[i] * cache[i][k] for i in range(len(cache))) for k in range(dl)]
        abs_ctx = _mv(lat, Wuv)
        lr = [sum(a * b for a, b in zip(_mv(ref_ctx, Wo), e, strict=True)) for e in E]
        la = [sum(a * b for a, b in zip(_mv(abs_ctx, Wo), e, strict=True)) for e in E]
        maxdiff = max(maxdiff, max(abs(a - b) for a, b in zip(lr, la, strict=True)))
        ref_toks.append(lr.index(max(lr)))
        abs_toks.append(la.index(max(la)))
        tok = ref_toks[-1]
    match = sum(a == b for a, b in zip(ref_toks, abs_toks, strict=True))
    return {'steps': steps, 'greedy_parity': f'{match}/{steps}', 'max_abs_logit_diff': maxdiff,
            'pass': match == steps and maxdiff <= 1e-3}


def polyphase_harness(kstate_fn, k1_fn, reps=5):
    """Timing harness for POLYPHASE-770M-ZEN5-KSTATE-LATENCY-1 (run post-AutoPilot, 48T Zen 5)."""
    def med(fn):
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return sorted(ts)[len(ts) // 2]
    a, b = med(kstate_fn), med(k1_fn)
    return {'kstate_s': a, 'k1_s': b, 'ratio': a / b if b else None}


def build_receipt():
    inv = scan_archived_logs([ROOT / 'data', ROOT / 'benchmarks'])
    real = inv['token_level_logs']
    logs = []
    for p in real[:64]:
        with open(p) as f:
            logs += [json.loads(line) for line in f if line.strip()]
    fixture = synthetic_logs()
    ck = Path('/mnt/raid0/llm/models/sliderforthewin/Looped-Qwen3.8-27B/v3.1')
    lq = {'checkpoint_dir_present': ck.exists(), 'ckpt': sorted(x.name for x in ck.glob('*')) if ck.exists() else [],
          'logit_dumps_on_disk': [], 'torch_available': False}
    casc = cascade_oracle()
    tala = tala_parity()
    ok_sd = specdiag(fixture)
    return {
        'brief': 'SPEC-DSPINE2-SPECDIAG-AND-2DSD-ORACLE-1', 'gpu': 0, 'colab_cu': 0.0, 'cores': '31 only',
        'gate_specdiag': {
            'archived_inventory': inv | {'qwen4_aggregate_only_files': [
                'data/gpu-showcase-matrix/gpu_qwen4_35b_a3b_q8_0_dflash2_v14.json',
                'data/gpu-showcase-matrix/gpu_qwen4_35b_a3b_q4_k_m_dflash2_v14.json',
                'data/c26-campaign-20261204/INF50-QWEN4-DFLASH2-AND-SPECFIT-CONTROLLER-1.json']},
            'real_artifact_logs_run': len(logs),
            'real_result': specdiag(logs) if len(logs) >= 64 else None,
            'synthetic_fixture': ok_sd,
            'status': 'ORACLE_READY; REAL_LOGS_AWAITING (no >=64 x >=8K token-level MTP-1207/DFlash2 logs on disk; aggregate counters only)',
            'ran_on_real_artifacts': False, 'verdict': 'PASS_ORACLE_SYNTHETIC / DEFER_REAL'},
        'gate_2dsd_looped': {
            'cascade_verify': casc | {'upstream': 'SqueezeAILab/2DSD not cached locally; CLEAN-ROOM from paper Eq.5; upstream pytest oracle unverified'},
            'looped_qwen38_v31': lq | {'status': 'checkpoint present, no logit dumps and no torch/numpy; analyzer awaiting dumps',
                                       'ran_on_real_artifacts': False},
            'looped_synthetic_T3': looped_gate(synthetic_loops(3)),
            'looped_synthetic_T4': looped_gate(synthetic_loops(4)),
            'go_threshold': 'loop1>=90% or loop2>=96%',
            'verdict': 'PASS_CASCADE_ORACLE (clean-room) / DEFER_LOOPED_REAL' if casc['pass'] else 'FAIL'},
        'gate_tala_polyphase': {
            'tala_parity_pure_python': tala,
            'tala_repo': '/tmp/dec29_p9_tala absent; ddshif/TALA not cloned; no torch -> clean-room shared-latent verifier only',
            'polyphase_770m_kstate_vs_k1': 'AWAITING post-AutoPilot 48T Zen 5 timing (harness polyphase_harness ready)',
            'ran_on_real_artifacts': False,
            'verdict': 'PASS_CLEAN_ROOM_PARITY / DEFER_TALA_REPO_AND_POLYPHASE' if tala['pass'] else 'FAIL'},
    }


def main():
    r = build_receipt()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(r, indent=1, default=str) + '\n')
    print(json.dumps({k: v.get('verdict') for k, v in r.items() if isinstance(v, dict)}))


if __name__ == '__main__':
    main()
