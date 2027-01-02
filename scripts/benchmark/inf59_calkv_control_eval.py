"""CPU-friendly INF-59 controls. KLD is KL(full || candidate), in nats.

The 94% constant-control gain is a paper observation, never an assumed local result.
Calibration and evaluation must use disjoint requests. Bootstrap units should be
independent requests (supply unit_ids for correlated tokens within a request).
"""
from __future__ import annotations

import math
from collections.abc import Mapping

RUNGS = ("C0", "C1", "C2", "C3")


def token_kld(full_logits, candidate_logits):
    import torch
    full = torch.as_tensor(full_logits).double()
    candidate = torch.as_tensor(candidate_logits, device=full.device).double()
    if full.shape != candidate.shape or full.ndim < 2 or full.shape[-1] < 2:
        raise ValueError("matched token/vocabulary dimensions required")
    if not torch.isfinite(full).all() or not torch.isfinite(candidate).all():
        raise ValueError("non-finite logits")
    logp, logq = full.log_softmax(-1), candidate.log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1).clamp_min(0)


def key_token_mask(full_logits, short_window_logits, *, threshold=0.1, top_p=None):
    """Select teacher-dependent tokens, never candidate-dependent tokens.

    threshold selects strictly greater KLD; top_p instead selects the highest
    ceil(p*N) divergences (a fraction of tokens, not probability mass).
    """
    import torch
    scores = token_kld(full_logits, short_window_logits)
    if top_p is not None:
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        mask = torch.zeros_like(scores, dtype=torch.bool).flatten()
        indices = torch.argsort(scores.flatten(), descending=True, stable=True)
        mask[indices[:math.ceil(top_p * scores.numel())]] = True
        return mask.reshape(scores.shape) & (scores > 0)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    return scores > threshold


def stratify_kld(full_logits, candidate_logits, key_mask, *, token_ids=None, unit_ids=None):
    import torch
    values = token_kld(full_logits, candidate_logits).detach().cpu().flatten()
    mask = torch.as_tensor(key_mask, dtype=torch.bool).cpu().flatten()
    if mask.numel() != values.numel() or not values.numel():
        raise ValueError("nonempty matched mask required")
    ids = list(range(len(values))) if token_ids is None else list(token_ids)
    units = ids if unit_ids is None else list(unit_ids)
    if len(ids) != len(values) or len(set(ids)) != len(ids) or len(units) != len(ids):
        raise ValueError("unique token IDs and matched bootstrap units required")
    return {"token_ids": ids, "unit_ids": units, "key_mask": mask.tolist(),
            "per_token_kld": values.tolist(), "full_kld": values.mean().item(),
            "key_kld": values[mask].mean().item() if mask.any() else None,
            "non_key_kld": values[~mask].mean().item() if (~mask).any() else None,
            "key_count": int(mask.sum()), "token_count": len(values)}


def merged_attention(scores, values, cluster_sizes, *, rung="C0", constant_bias=None):
    """scores [heads, queries, cells], values [heads, cells, dim].

    C2 adds one learned scalar per head to merged cells only: adding the same
    scalar to every cell would cancel in softmax and is not a useful control.
    """
    import torch
    if rung not in ("C0", "C1", "C2"):
        raise ValueError("learned C3 outputs must come from the candidate compressor")
    sizes = torch.as_tensor(cluster_sizes, device=scores.device, dtype=scores.dtype)
    if sizes.shape != (scores.shape[-1],) or not torch.isfinite(sizes).all() or (sizes < 1).any():
        raise ValueError("positive cluster counts required")
    z = scores
    if rung != "C0":
        z = z + sizes.log()
    if rung == "C2":
        if constant_bias is None or constant_bias.shape != (scores.shape[0],):
            raise ValueError("one constant per head required")
        z = z + constant_bias[:, None, None] * (sizes > 1)
    return torch.einsum("hqc,hcd->hqd", z.softmax(-1), values)


def calibrate_constant_bias(loss_fn, shape, *, steps=100, lr=0.05, device="cpu"):
    """Joint KL optimization of all layer/head constants through a frozen replay.

    loss_fn(constants) returns full-vocabulary calibration KL, not held-out KL.
    No candidate/trunk parameters are passed to the optimizer.
    """
    import torch
    if steps < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("positive calibration steps and learning rate required")
    constants = torch.zeros(shape, device=device, requires_grad=True)
    opt = torch.optim.Adam([constants], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(constants)
        if loss.ndim or not torch.isfinite(loss):
            raise ValueError("finite scalar joint calibration KL required")
        constants.grad, = torch.autograd.grad(loss, constants)
        opt.step()
    return constants.detach()


def evaluate_calkv_ladder_gate(rungs, *, margin=0.0, bootstrap_samples=2000,
                               confidence=0.95, seed=59):
    """Fail closed; paired request bootstrap upper CI(C3-C2) must be < -margin."""
    import torch
    def invalid(reason):
        return {"decision": "INVALID_MISSING_RUNG", "reason": reason}
    if not isinstance(rungs, dict) or set(rungs) != set(RUNGS):
        return invalid("all four rungs required")
    if (type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0
            or type(confidence) not in (int, float) or type(bootstrap_samples) is not int
            or bootstrap_samples < 100 or not 0 < confidence < 1):
        return invalid("invalid gate configuration")
    try:
        ref = rungs["C0"]
        ids, mask, units = ref["token_ids"], ref["key_mask"], ref["unit_ids"]
        if (not ids or len(set(ids)) != len(ids) or len(mask) != len(ids)
                or len(units) != len(ids) or not any(mask)
                or any(type(x) is not bool for x in mask)):
            return invalid("empty or invalid key-token set")
        values = {}
        for name in RUNGS:
            row = rungs[name]
            if any(row[k] != ref[k] for k in ("token_ids", "key_mask", "unit_ids")):
                return invalid("unmatched token sets or bootstrap units")
            v = torch.tensor(row["per_token_kld"], dtype=torch.float64)
            if v.shape != (len(ids),) or not torch.isfinite(v).all() or (v < 0).any():
                return invalid("invalid token KLD")
            values[name] = v
        selected = torch.tensor(mask)
        delta = values["C3"] - values["C2"]
        key_delta = delta[selected].mean().item()
        # Resample independent units, retaining token weighting inside each unit.
        groups = list(dict.fromkeys(u for u, keep in zip(units, mask) if keep))
        if len(groups) < 2:
            return invalid("at least two independent key-token bootstrap units required")
        sums, counts = [], []
        for unit in groups:
            take = selected & torch.tensor([u == unit for u in units])
            sums.append(delta[take].sum())
            counts.append(int(take.sum()))
        sums, counts = torch.stack(sums), torch.tensor(counts)
        g = torch.Generator().manual_seed(seed)
        draws = []
        for _ in range(bootstrap_samples):
            ix = torch.randint(len(groups), (len(groups),), generator=g)
            draws.append((sums[ix].sum() / counts[ix].sum()).item())
        ci = torch.tensor(draws, dtype=torch.float64).quantile(
            torch.tensor([(1-confidence)/2, (1+confidence)/2], dtype=torch.float64)).tolist()
        full_delta = delta.mean().item()
        won = key_delta < -margin and ci[1] < -margin and full_delta <= 0
        return {"decision": "GO" if won else "STOP_C2_NOT_BEATEN", "key_delta_c3_minus_c2": key_delta,
                "key_delta_ci": ci, "full_delta_c3_minus_c2": full_delta, "margin": margin,
                "confidence": confidence, "bootstrap_samples": bootstrap_samples, "seed": seed,
                "bootstrap_units": len(groups)}
    except (KeyError, TypeError, ValueError, RuntimeError):
        return invalid("malformed rung measurements")


def evaluate_logits_ladder(full_logits, short_window_logits, rung_logits, *, threshold=0.1,
                           top_p=None, token_ids=None, unit_ids=None, **gate_options):
    mask = key_token_mask(full_logits, short_window_logits, threshold=threshold, top_p=top_p)
    rows = {name: stratify_kld(full_logits, logits, mask, token_ids=token_ids, unit_ids=unit_ids)
            for name, logits in rung_logits.items()}
    return {"rungs": rows, "gate": evaluate_calkv_ladder_gate(rows, **gate_options),
            "selection": {"threshold": threshold, "top_p": top_p, "direction": "KL(full||short)"}}


def evaluate_rii_prescreen(pairs, *, threshold=0.5):
    """Apply the AryaFayyazi/RII role-gap screen (intake-5321/5356).

    Each pair supplies user_logprobs and assistant_logprobs for the same study
    tokens in order, excluding template and question tokens. Input logprobs are
    natural logs. Weight texts equally and retain their observed first scores.
    A flag identifies a high role gap for review before using RII.
    """
    import numpy as np

    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    threshold = float(threshold)
    result = {
        "threshold": threshold,
        "first_token": "as_scored",
        "flagged": False,
        "surprisal_gap": None,
        "user_surprisal": None,
        "assistant_surprisal": None,
    }
    try:
        studies = iter(pairs)
    except TypeError:
        return {**result, "valid": False, "reason": "study pairs must be iterable"}

    rows = []
    release_gaps = []
    for index, pair in enumerate(studies):
        reason = f"pair {index} requires matched nonempty finite study logprobs <= 0"
        try:
            if not isinstance(pair, Mapping):
                raise TypeError
            user = np.asarray(pair["user_logprobs"], dtype=np.float64)
            assistant = np.asarray(pair["assistant_logprobs"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError):
            return {**result, "valid": False, "reason": reason}
        if (user.ndim != 1 or user.shape != assistant.shape or user.size == 0
                or not np.isfinite(user).all() or not np.isfinite(assistant).all()
                or (user > 0).any() or (assistant > 0).any()):
            return {**result, "valid": False, "reason": reason}

        gap = assistant - user
        with np.errstate(over="ignore", invalid="ignore"):
            rows.append((-user.mean(), -assistant.mean(), gap.mean()))
            # mark_stats.py copies the user first-token score to the other role.
            gap[0] = 0.0
            release_gaps.append(gap.mean())

    if not rows:
        return {**result, "valid": False, "reason": "at least one study pair required"}
    with np.errstate(over="ignore", invalid="ignore"):
        user_mean, assistant_mean, gap_mean = np.mean(rows, axis=0)
        release_gap = np.mean(release_gaps)
    if not np.isfinite([user_mean, assistant_mean, gap_mean, release_gap]).all():
        return {**result, "valid": False, "reason": "non-finite aggregate surprisal"}

    flagged = bool(gap_mean > threshold)
    result.update(valid=True, flagged=flagged, text_count=len(rows),
                  user_surprisal=float(user_mean), assistant_surprisal=float(assistant_mean),
                  surprisal_gap=float(gap_mean))
    release_flagged = bool(release_gap > threshold)
    if release_flagged != flagged:
        result["release_first_token"] = {
            "surprisal_gap": float(release_gap),
            "flagged": release_flagged,
        }
    return result


def evaluate_kv_attention_oracle(scores, keep_mask, retrieval_mask):
    """Compare dense and pruned softmax over recorded or synthetic attention logits.

    Scores have shape [..., keys], with -inf marking unavailable keys (e.g.
    causal masking). Boolean masks broadcast to that shape. keep_mask selects
    surviving keys and retrieval_mask marks target positions. Row metrics retain
    the leading shape of scores. Top-1 ties use the first key in trace order.
    """
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    if not scores.ndim or not scores.size or not (np.isfinite(scores) | np.isneginf(scores)).all():
        raise ValueError("nonempty attention logits with only finite or -inf entries required")
    keep_mask = np.asarray(keep_mask)
    retrieval_mask = np.asarray(retrieval_mask)
    if keep_mask.dtype.kind != "b" or retrieval_mask.dtype.kind != "b":
        raise ValueError("keep_mask and retrieval_mask must be boolean")
    keep = np.broadcast_to(keep_mask, scores.shape) & np.isfinite(scores)
    targets = np.broadcast_to(retrieval_mask, scores.shape)
    if not keep.any(axis=-1).all():
        raise ValueError("each attention row must retain at least one available key")

    def softmax(logits):
        # A finite row maximum is guaranteed by the retained-key check.
        with np.errstate(over="ignore"):
            weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return weights / weights.sum(axis=-1, keepdims=True)

    sparse_scores = np.where(keep, scores, -np.inf)
    dense = softmax(scores)
    sparse = softmax(sparse_scores)
    dense_target_mass = np.sum(dense, axis=-1, where=targets)
    sparse_target_mass = np.sum(sparse, axis=-1, where=targets)
    dense_top = scores.argmax(axis=-1)
    sparse_top = sparse_scores.argmax(axis=-1)
    dense_hit = np.take_along_axis(targets, dense_top[..., None], axis=-1)[..., 0]
    sparse_hit = np.take_along_axis(targets, sparse_top[..., None], axis=-1)[..., 0]
    return {
        "dense_retained_mass": np.sum(dense, axis=-1, where=keep).tolist(),
        "total_variation": (0.5 * np.abs(dense - sparse).sum(axis=-1)).tolist(),
        "dense_retrieval_mass": dense_target_mass.tolist(),
        "sparse_retrieval_mass": sparse_target_mass.tolist(),
        "retrieval_mass_delta": (sparse_target_mass - dense_target_mass).tolist(),
        "dense_top1_key": dense_top.tolist(),
        "sparse_top1_key": sparse_top.tolist(),
        "dense_top1_hit": dense_hit.tolist(),
        "sparse_top1_hit": sparse_hit.tolist(),
        "dense_top1_hit_rate": float(dense_hit.mean()),
        "sparse_top1_hit_rate": float(sparse_hit.mean()),
    }


def main(argv=None):
    """Evaluate offline JSON traces. A valid role-gap flag is a reported finding."""
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help=(
        "JSON ladder inputs (full_logits, short_window_logits, rung_logits), "
        "rii_prescreen and/or kv_attention_oracle"
    ))
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    payload = json.loads(args.input.read_text())
    result = {}
    if "rii_prescreen" in payload:
        result["rii_prescreen"] = evaluate_rii_prescreen(**payload.pop("rii_prescreen"))
    if "kv_attention_oracle" in payload:
        result["kv_attention_oracle"] = evaluate_kv_attention_oracle(
            **payload.pop("kv_attention_oracle")
        )
    if payload or not result:
        result.update(evaluate_logits_ladder(**payload))
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    ladder_ok = "gate" not in result or result["gate"]["decision"] == "GO"
    prescreen_valid = "rii_prescreen" not in result or result["rii_prescreen"]["valid"]
    return 0 if ladder_ok and prescreen_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
