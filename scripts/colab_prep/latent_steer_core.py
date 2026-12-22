"""CPU mathematics, safety guards and lazy hooks for latent steering."""
import math

import numpy as np
import colab_common as cc

TASK_ID = "COLAB-LATENT-ROTATION-STEER-SCREEN-1"
MODEL_ID = "Qwen/Qwen4-35B-A3B"
MAX_BUDGET_G4H = 1.5
CANDIDATE_LAYERS = (16, 20, 24, 28, 36)
ALPHA_MULTIPLIERS = (2.0, 4.0, 8.0)
ARMS = ("T0", "T1", "L1", "L2", "L3", "L4", "L5", "F")
FORBIDDEN_MECHANISMS = ("soft_prefix", "llama_batch_embd", "embd_prefix")


def enforce_phase0a_config(cfg):
    budget = cfg.get("budget_g4h")
    if type(budget) not in (int, float) or not math.isfinite(budget) or not 0 < budget <= MAX_BUDGET_G4H:
        raise cc.GateError("invalid budget")
    if any(cfg.get(k, False) for k in FORBIDDEN_MECHANISMS):
        raise cc.GateError("forbidden mechanism")
    layers = cfg.get("layers", ())
    if not layers or any(type(x) is not int or x not in range(1, 40) for x in layers):
        raise cc.GateError("invalid layers")
    if not {"T0", "T1", "L1", "L3", "L4"} <= set(cfg.get("arms", ())):
        raise cc.GateError("missing required controls")


def check_kill_switch(elapsed_s, budget_g4h=1.5, nonfinite=False, identity_mismatch=False):
    if (not math.isfinite(elapsed_s) or elapsed_s < 0 or not math.isfinite(budget_g4h)
            or not 0 < budget_g4h <= MAX_BUDGET_G4H or elapsed_s >= budget_g4h * 3600
            or nonfinite or identity_mismatch):
        raise cc.GateError("kill switch: budget, nonfinite output, or identity mismatch")


def compute_contrast_vectors(h_with_trace, h_task_only):
    a, b = np.asarray(h_with_trace, dtype=np.float32), np.asarray(h_task_only, dtype=np.float32)
    if a.ndim != 2 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise cc.GateError("invalid hidden states")
    return a - b


def compute_layer_sigma(h_cal):
    h = np.asarray(h_cal, dtype=np.float64)
    sigma = float(np.sqrt(np.mean(h * h)))
    if not math.isfinite(sigma) or sigma <= 0:
        raise cc.GateError("invalid layer sigma")
    return sigma


def normalize_to_sigma(vec, alpha, sigma_layer):
    """Scale a direction to norm alpha times the layer RMS."""
    v = np.asarray(vec, dtype=np.float32)
    if not np.isfinite(v).all() or not math.isfinite(alpha) or not math.isfinite(sigma_layer) or sigma_layer <= 0:
        raise cc.GateError("invalid steering vector")
    return v * (alpha * sigma_layer / max(float(np.linalg.norm(v)), 1e-12))


def make_derangement_indices(n, seed):
    if n < 2:
        raise cc.GateError("derangement requires at least two rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    result = np.empty(n, dtype=int)
    result[order] = np.roll(order, 1)
    return result.tolist()


def make_shuffled_vectors(d_eval, seed):
    d = np.asarray(d_eval, dtype=np.float32)
    perm = make_derangement_indices(len(d), seed)
    source = d[perm]
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    sn = np.linalg.norm(source, axis=1, keepdims=True)
    if np.any((sn == 0) & (norms != 0)):
        raise cc.GateError("zero shuffled direction cannot match nonzero norm")
    return source * np.divide(norms, sn, out=np.zeros_like(norms), where=sn != 0), perm


def make_norm_matched_random(d_eval, seed):
    d = np.asarray(d_eval, dtype=np.float32)
    r = np.random.default_rng(seed).standard_normal(d.shape).astype(np.float32)
    return r * (np.linalg.norm(d, axis=1, keepdims=True) / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12))


def compute_procrustes_rotation(X_src, Y_tgt):
    x, y = np.asarray(X_src, dtype=np.float64), np.asarray(Y_tgt, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise cc.GateError("invalid Procrustes inputs")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x - mx).T @ (y - my), full_matrices=False)
    r = u @ vt
    residual = np.linalg.norm((x - mx) @ r - (y - my)) / max(np.linalg.norm(y - my), 1e-12)
    return {"R": r, "mu_src": mx, "mu_tgt": my, "residual_rel_l2": float(residual)}


def paired_bootstrap_ci(a, b, n_boot=2000, seed=42):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or n_boot < 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise cc.GateError("invalid paired samples")
    d = a - b
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"diff_mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def exact_mcnemar_pvalue(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise cc.GateError("invalid binary pairs")
    x, y = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n = x + y
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / (2 ** n))


def evaluate_phase0a_gates(arm_records, corruption_records, n_boot=2000, seed=42):
    """Records map arm names to aligned lists of per-example metric dictionaries."""
    def vals(records, arm, key):
        return [r[key] for r in records[arm]]
    try:
        t0, l1, l3 = (vals(arm_records, a, "dead_end_rep") for a in ("T0", "L1", "L3"))
        ci0 = paired_bootstrap_ci(t0, l1, n_boot, seed)
        ci3 = paired_bootstrap_ci(l3, l1, n_boot, seed)
        g1 = ci0["diff_mean"] >= .15 - 1e-12 and ci3["diff_mean"] >= .10 - 1e-12 and ci3["ci_low"] > 0
        text = {}
        for arm in ("L1", "L5"):
            dead = paired_bootstrap_ci(vals(arm_records, arm, "dead_end_rep"), vals(arm_records, "T1", "dead_end_rep"), n_boot, seed)
            passed = paired_bootstrap_ci(vals(arm_records, arm, "pass_at_1"), vals(arm_records, "T1", "pass_at_1"), n_boot, seed)
            tokens = np.mean(vals(arm_records, arm, "total_tokens"))
            base_tokens = np.mean(vals(arm_records, "T1", "total_tokens"))
            text[arm] = bool(dead["diff_mean"] <= 0 and passed["diff_mean"] >= -.02 - 1e-12 and (tokens <= .9 * base_tokens or (arm == "L5" and passed["ci_low"] > 0)))
        g2 = any(text.values())
        corr = paired_bootstrap_ci(vals(corruption_records, "L1", "pass_at_1"), vals(corruption_records, "T0", "pass_at_1"), n_boot, seed)
        g3 = corr["diff_mean"] >= -.03 - 1e-12
        gates = {"gate1_instance_signal": bool(g1), "gate2_beat_text": bool(g2), "gate3_corruption": bool(g3)}
        return {**gates, "verdict": "GO_PHASE_0B" if all(gates.values()) else "DROP", "failing_reasons": [k for k, v in gates.items() if not v], "t0_vs_l1": ci0, "l3_vs_l1": ci3, "mcnemar_pvalue": exact_mcnemar_pvalue(t0, l1), "text_arms": text, "corruption": corr}
    except (KeyError, TypeError, ValueError, cc.GateError) as exc:
        return {"gate1_instance_signal": False, "gate2_beat_text": False, "gate3_corruption": False, "verdict": "DROP", "failing_reasons": [f"invalid records: {exc}"]}


def build_qwen4_steer_hook(layer_vec_fn, get_alpha_fn):
    def hook(module, inputs, output):
        import torch
        alpha = get_alpha_fn()
        if alpha == 0:
            return output
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor.ndim not in (3, 4):
            raise cc.GateError("unexpected residual shape")
        vec = torch.as_tensor(layer_vec_fn(), device=tensor.device, dtype=tensor.dtype)
        if vec.ndim == 1:
            vec = vec.unsqueeze(0)
        vec = vec.reshape(vec.shape[0], *([1] * (tensor.ndim - 2)), vec.shape[-1])
        result = tensor.clone()
        result[:, -1:, ...] += alpha * vec
        return (result, *output[1:]) if isinstance(output, tuple) else result
    return hook


def build_qwen4_capture_hook(store_list):
    def hook(module, inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor.ndim == 4:
            tensor = tensor.mean(dim=2)
        if tensor.ndim != 3:
            raise cc.GateError("unexpected residual shape")
        store_list.append(tensor[:, -1, :].detach().cpu())
    return hook
