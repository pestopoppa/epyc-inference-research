"""CPU-only synthetic preparation for the Platonic recall screen.

The generated facts are fixtures, not a real factual-recall benchmark. Live capture,
model-specific chat templates and eligibility approval remain separate prerequisites.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

CONTROLS = ("chat_0shot", "chat_3shot", "mean_shift", "identity", "shuffled_pairs", "rank_64", "full_rotation")
ADAPTER = Path('/mnt/raid0/llm/llama.cpp/src/llama-adapter.cpp')
LIVE_STATUS = 'BLOCKED_AWAITING_LIVE_ACTIVATIONS_AND_ELIGIBILITY_SIGN_OFF'


def build_frozen_disjoint_dataset():
    """Return deterministic synthetic fixture facts and their canonical digest."""
    splits = {}
    for split in ('cal', 'eval'):
        splits[split] = [dict(id=f'{split}-{i:03d}', relation=f'{split}-relation-{i // 10:02d}',
                              subject=f'{split}-subject-{i:03d}', answer=f'{split}-answer-{i:03d}',
                              rare=True, unique=True) for i in range(200)]
    payload = json.dumps(splits, sort_keys=True, separators=(',', ':')).encode()
    return {**splits, 'sha256': hashlib.sha256(payload).hexdigest(), 'kind': 'synthetic_fixture'}


def validate_disjoint_splits(dataset):
    cal, ev = dataset['cal'], dataset['eval']
    if len(cal) != 200 or len(ev) != 200:
        raise ValueError('expected 200 facts per split')
    for key in ('relation', 'subject'):
        if {x[key] for x in cal} & {x[key] for x in ev}:
            raise ValueError(f'overlapping {key}')
    for split in (cal, ev):
        if len({x['id'] for x in split}) != len(split):
            raise ValueError('duplicate ids')
        counts = {x['answer']: sum(y['answer'] == x['answer'] for y in split) for x in split}
        if any(not isinstance(x['rare'], bool) or x['unique'] != (counts[x['answer']] == 1) for x in split):
            raise ValueError('invalid answer metadata')
    payload = json.dumps({'cal': cal, 'eval': ev}, sort_keys=True, separators=(',', ':')).encode()
    if dataset.get('sha256') != hashlib.sha256(payload).hexdigest():
        raise ValueError('dataset digest mismatch')
    return True


def format_chat_prompt(fact, demos=()):
    """Return model-neutral chat messages; caller must apply the model's chat template."""
    if len(demos) not in (0, 3):
        raise ValueError('provide zero or three demonstrations')
    if any(d['relation'] != fact['relation'] or d['subject'] == fact['subject'] for d in demos):
        raise ValueError('demonstrations must share relation and exclude target subject')
    if len({d['subject'] for d in demos}) != len(demos):
        raise ValueError('demonstration subjects must be distinct')
    messages = []
    for item in demos:
        messages.extend([{'role': 'user', 'content': f"{item['relation']}: {item['subject']}"},
                         {'role': 'assistant', 'content': item['answer']}])
    messages.append({'role': 'user', 'content': f"{fact['relation']}: {fact['subject']}"})
    return messages


def fit_procrustes_rotation(A, B, *, correct=None, rank=None, scale='unit'):
    A, B = np.asarray(A, dtype=np.float32), np.asarray(B, dtype=np.float32)
    if A.ndim != 2 or A.shape != B.shape or not len(A) or not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('finite paired matrices required')
    if correct is not None:
        mask = np.asarray(correct, dtype=bool)
        if mask.shape != (len(A),) or not mask.any():
            raise ValueError('invalid ICL-correct mask')
        A, B = A[mask], B[mask]
    mu0, mu1 = A.mean(axis=0), B.mean(axis=0)
    ac, bc = A - mu0, B - mu1
    u, _, vt = np.linalg.svd(bc.T @ ac, full_matrices=True)
    d = A.shape[1]
    if rank is not None and not 1 <= rank <= d:
        raise ValueError('invalid rank')
    k = d if rank is None else rank
    R = u[:, :k] @ vt[:k, :]
    if scale not in ('unit', 'norm_ratio'):
        raise ValueError('invalid scale')
    denom = float(np.linalg.norm(ac))
    if scale == 'norm_ratio' and denom == 0:
        raise ValueError('zero calibration norm')
    s = 1.0 if scale == 'unit' else float(np.linalg.norm(bc)) / denom
    return {'mu_0': mu0, 'mu_ICL': mu1, 'R': R, 'scale': s}


def apply_procrustes_patch(h, fit):
    return fit['mu_ICL'] + fit['scale'] * (np.asarray(h, dtype=np.float32) - fit['mu_0']) @ fit['R'].T


def build_control_activations(A, B, evaluation, *, correct, seed=42):
    """Fit calibration-only controls and return patched evaluation activations.

    Chat baselines require separate model forwards and are intentionally excluded.
    """
    a, b = np.asarray(A, np.float32), np.asarray(B, np.float32)
    mask = np.asarray(correct, dtype=bool)
    if mask.shape != (len(a),) or not mask.any():
        raise ValueError('invalid ICL-correct mask')
    a, b = a[mask], b[mask]
    h = np.asarray(evaluation, np.float32)
    full = fit_procrustes_rotation(a, b)
    shuffled = fit_procrustes_rotation(a, b[np.random.default_rng(seed).permutation(len(b))])
    rank = fit_procrustes_rotation(a, b, rank=min(64, a.shape[1]))
    identity = {'mu_0': np.zeros(a.shape[1], np.float32), 'mu_ICL': np.zeros(a.shape[1], np.float32),
                'R': np.eye(a.shape[1], dtype=np.float32), 'scale': 1.0}
    return {'mean_shift': h + full['mu_ICL'] - full['mu_0'],
            'identity': apply_procrustes_patch(h, identity),
            'shuffled_pairs': apply_procrustes_patch(h, shuffled),
            'rank_64': apply_procrustes_patch(h, rank),
            'full_rotation': apply_procrustes_patch(h, full)}


def paired_bootstrap_ci(base, treatment, *, seed=42, samples=10000):
    a, b = np.asarray(base, dtype=float), np.asarray(treatment, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('finite paired observations required')
    rng = np.random.default_rng(seed)
    differences = b - a
    means = np.mean(differences[rng.integers(0, len(a), size=(samples, len(a)))], axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def exact_mcnemar_test(base, treatment):
    a, b = np.asarray(base, dtype=bool), np.asarray(treatment, dtype=bool)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError('paired observations required')
    rescue, corruption = int((~a & b).sum()), int((a & ~b).sum())
    n = rescue + corruption
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(rescue, corruption) + 1)) / (2 ** n)) if n else 1.0
    return {'rescues': rescue, 'corruptions': corruption, 'p_value': p}


def evaluate_screen_controls(outputs, *, rare=None, unique=None, full_answer=None, identity_max_abs_diff=None, seed=42):
    """Evaluate paired boolean correctness arrays; fail closed on missing evidence."""
    reasons, results = [], {}
    try:
        arrays = {k: np.asarray(outputs[k], dtype=float) for k in CONTROLS}
        n = len(arrays['chat_0shot'])
        if not n or any(v.shape != (n,) or not np.isfinite(v).all() or not np.isin(v, [0, 1]).all() for v in arrays.values()):
            raise ValueError('nonfinite or invalid outputs')
    except (KeyError, ValueError, TypeError):
        return {'passed': False, 'stop_reasons': ['nonfinite_or_invalid_outputs'], 'controls': {}}
    base = arrays['chat_0shot']
    if identity_max_abs_diff is None or not np.isfinite(identity_max_abs_diff) or identity_max_abs_diff >= 1e-6 or not np.array_equal(arrays['identity'], base):
        reasons.append('identity_mismatch')
    if arrays['chat_3shot'].mean() <= base.mean():
        reasons.append('no_positive_icl_headroom')
    for name, values in arrays.items():
        ci = paired_bootstrap_ci(base, values, seed=seed)
        row = {'accuracy': float(values.mean()), 'delta': float((values - base).mean()), 'paired_ci': ci,
               **exact_mcnemar_test(base, values)}
        for label, mask in (('rare', rare), ('unique', unique)):
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
                if mask.shape != (n,):
                    raise ValueError('invalid metadata mask')
                row[label + '_accuracy'] = float(values[mask].mean()) if mask.any() else None
        if full_answer is not None:
            full = np.asarray(full_answer[name], dtype=float)
            if full.shape != (n,) or not np.isfinite(full).all() or not np.isin(full, [0, 1]).all():
                return {'passed': False, 'stop_reasons': ['nonfinite_or_invalid_outputs'], 'controls': {}}
            row['full_answer_accuracy'] = float(full.mean())
            row['full_answer_first_token_agreement'] = float((full == values).mean())
        results[name] = row
    if results['full_rotation']['paired_ci'][0] <= 0:
        reasons.append('held_out_non_improvement')
    return {'passed': not reasons, 'stop_reasons': reasons, 'controls': results}


def estimate_llamacpp_matrix_patch_cost(*, live_full_rotation_lower_ci_pp=None, real_model_activations=False, d=4096):
    source = '\n'.join(ADAPTER.read_text().splitlines()[:90])
    audited = 'ggml_add(ctx, cur, layer_dir)' in source and 'ggml_new_tensor_1d' in source
    enabled = audited and real_model_activations and live_full_rotation_lower_ci_pp is not None and math.isfinite(live_full_rotation_lower_ci_pp) and live_full_rotation_lower_ci_pp > 0
    return {'status': 'ELIGIBLE_FOR_COSTING' if enabled else 'NOT_COSTED_GATE_NOT_MET', 'adapter_add_1d_audited': audited,
            'matrix_f32_mib': d * d * 4 / (1024 * 1024), 'note': 'Storage only; implementation and runtime costs remain unmeasured.'}


def run_isolated_reference_parity():
    rng = np.random.default_rng(7)
    d, n = 16, 200
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    q = q.astype(np.float32)
    A = rng.normal(size=(n, d)).astype(np.float32)
    B = A @ q.T
    fit = fit_procrustes_rotation(A, B)
    shuffled = fit_procrustes_rotation(A, B[rng.permutation(n)])
    h = rng.normal(size=(n, 4, d)).astype(np.float32)
    # Tokenwise residual blocks make layer placement and final-token isolation explicit.
    w = rng.normal(scale=0.1, size=(d, d)).astype(np.float32)
    layer = h + np.tanh(h @ w)
    direct = layer.copy()
    direct[:, -1] = apply_procrustes_patch(layer[:, -1], fit)
    hooked = layer.copy()
    hooked[:, -1, :] = apply_procrustes_patch(hooked[:, -1, :], fit)
    logits = layer @ w
    identity = {'mu_0': np.zeros(d, np.float32), 'mu_ICL': np.zeros(d, np.float32), 'R': np.eye(d, dtype=np.float32), 'scale': 1.0}
    identity_logits = apply_procrustes_patch(layer, identity) @ w
    # Synthetic recall: a hit means the recovered vector is within a fixed tolerance.
    full = np.linalg.norm(apply_procrustes_patch(A, fit) - B, axis=1) < 0.01
    base = np.linalg.norm(A - B, axis=1) < 0.01
    shuf = np.linalg.norm(apply_procrustes_patch(A, shuffled) - B, axis=1) < 0.01
    mean = np.linalg.norm(A + fit['mu_ICL'] - fit['mu_0'] - B, axis=1) < 0.01
    start = time.perf_counter()
    x = rng.normal(size=(200, 512)).astype(np.float32)
    y = rng.normal(size=(200, 512)).astype(np.float32)
    fit_procrustes_rotation(x, y)
    elapsed = time.perf_counter() - start
    return {'mode': 'synthetic_reference_validation', 'earlier_token_max_abs_diff': float(np.max(np.abs(direct[:, :-1] - layer[:, :-1]))),
            'hook_max_abs_diff': float(np.max(np.abs(hooked - direct))), 'identity_logit_max_abs_diff': float(np.max(np.abs(identity_logits - logits))),
            'orthogonality_max_abs_diff': float(np.max(np.abs(fit['R'].T @ fit['R'] - np.eye(d)))),
            'full_rotation_ci': paired_bootstrap_ci(base, full), 'full_hits': int(full.sum()), 'shuffled_hits': int(shuf.sum()), 'mean_shift_hits': int(mean.sum()),
            'micro_fit_seconds': elapsed, 'micro_fit_under_one_second': elapsed < 1.0, 'complexity': 'O(N d^2 + d^3)', 'micro_fit_shape': [200, 512]}


def build_eligibility_preflight():
    return {'colab_g4h_spent': 0.0, 'optional_colab_budget_cap_g4h': 0.5, 'tsuki_exemption_transfers': False,
            'harness_adapter_local_pilot_exempts': False, 'eligibility_review_status': 'REQUIRED_BEFORE_ANY_COLAB_SPEND',
            'live_model_screen_status': LIVE_STATUS, 'mode': 'synthetic_reference_validation',
            'plan': 'Freeze real facts, model, tokenizer, chat template, layer and input hashes; review eligibility and separately measure activation extraction cost. Capture paired final-prompt-token activations only after approval; fit and evaluate on CPU. Stop before the optional cap.'}


def _rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return value


def main():
    out = Path('data/s2-dec18-intake-20261218')
    dataset = build_frozen_disjoint_dataset()
    validate_disjoint_splits(dataset)
    preflight = build_eligibility_preflight()
    receipt = {'dataset': dataset, 'preflight': preflight, 'reference_parity': run_isolated_reference_parity(),
               'matrix_patch': estimate_llamacpp_matrix_patch_cost()}
    (out / 'COLAB-PLATONIC-RECALL-SCREEN-1.json').write_text(json.dumps(_rounded(receipt), indent=2) + '\n')
    (out / 'COLAB-PLATONIC-RECALL-ELIGIBILITY-PREFLIGHT.md').write_text(
        '# Eligibility and extraction-cost preflight\n\n'
        'Status: REQUIRED_BEFORE_ANY_COLAB_SPEND. Live screen: ' + LIVE_STATUS + '.\n\n'
        'Colab G4-h spent: 0.0. Optional cap: 0.5 G4-h, subject to eligibility sign-off. '
        'Tsuki exemption transfers: false. Harness adapter local pilot exempts: false.\n\n'
        + preflight['plan'] + '\n\n'
        'Extraction throughput and cost are unmeasured. Synthetic facts and reference results are fixtures, '
        'not real-model accuracy. Matrix integration is not costed until a positive live paired confidence bound.\n')


if __name__ == '__main__':
    main()
