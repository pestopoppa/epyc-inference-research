"""DraftPort cross-tokenizer bridge (W0L-A3): character-end token alignment + deterministic one-hot residual verifier.

Stdlib only (no torch / numpy) so it imports anywhere. Nothing here touches a GPU or spends Colab CU.
"""
from __future__ import annotations

import random
from typing import Callable, Sequence

_EPS = 1e-12


# ------------------------------------------------------------------------------------------- alignment
def align_tokens_by_char_end(src_spans: Sequence[tuple[int, int]], tgt_spans: Sequence[tuple[int, int]]) -> dict:
    """Pair (src_idx, tgt_idx) whose char `end` offsets coincide (end > 0); starts may differ. When several
    tokens share one end offset only the first on each side is paired; the rest are reported unmatched."""
    def first_by_end(spans):
        m: dict[int, int] = {}
        for i, (_, e) in enumerate(spans):
            if e > 0 and e not in m:
                m[e] = i
        return m

    se, te = first_by_end(src_spans), first_by_end(tgt_spans)
    pairs = sorted((se[e], te[e]) for e in se if e in te)
    ps, pt = {a for a, _ in pairs}, {b for _, b in pairs}
    un_s = [i for i in range(len(src_spans)) if i not in ps]
    un_t = [i for i in range(len(tgt_spans)) if i not in pt]
    return {"pairs": pairs,
            "src_match_rate": len(pairs) / len(src_spans) if src_spans else 0.0,
            "tgt_match_rate": len(pairs) / len(tgt_spans) if tgt_spans else 0.0,
            "unmatched_src": un_s, "unmatched_tgt": un_t}


def _mean_vec(vs):
    n = len(vs)
    return [sum(c) / n for c in zip(*vs)]


def align_chat_messages_with_template_means(src_messages, tgt_messages, src_template_features=None) -> dict:
    """Per-message alignment with char offsets restarting at each message.

    A message is a dict: {"spans": [(s, e), ...] content-token spans (message-local offsets),
    "template_spans": [(s, e), ...] template tokens (role header / separators), message-local}.
    Flat token order per message = template tokens then content tokens; flat indices run across messages.
    Content pairs by char end; only the LAST template token of each corresponding section is paired directly.
    Other source template positions are filled with the mean of that message's source template features
    (`src_template_features`: dict or list keyed by flat src index -> vector)."""
    if len(src_messages) != len(tgt_messages):
        raise ValueError("message count mismatch")
    pairs, filled, so, to = [], {}, 0, 0
    un_s, un_t = [], []
    n_s = n_t = 0
    for sm, tm in zip(src_messages, tgt_messages):
        st, tt = list(sm.get("template_spans", [])), list(tm.get("template_spans", []))
        sc, tc = list(sm.get("spans", [])), list(tm.get("spans", []))
        if st and tt:
            pairs.append((so + len(st) - 1, to + len(tt) - 1))
        a = align_tokens_by_char_end(sc, tc)
        pairs += [(so + len(st) + i, to + len(tt) + j) for i, j in a["pairs"]]
        un_s += [so + len(st) + i for i in a["unmatched_src"]]
        un_t += [to + len(tt) + j for j in a["unmatched_tgt"]]
        paired_tpl = {so + len(st) - 1} if (st and tt) else set()
        if src_template_features is not None and st:
            vecs = [src_template_features[so + k] for k in range(len(st))]
            mean = _mean_vec(vecs)
            for k in range(len(st)):
                if so + k not in paired_tpl:
                    filled[so + k] = list(mean)
        un_s += [so + k for k in range(len(st)) if so + k not in paired_tpl]
        un_t += [to + k for k in range(len(tt)) if to + k not in paired_tpl]
        so += len(st) + len(sc)
        to += len(tt) + len(tc)
        n_s, n_t = so, to
    return {"pairs": sorted(pairs), "template_mean_features": filled,
            "src_match_rate": len(pairs) / n_s if n_s else 0.0,
            "tgt_match_rate": len(pairs) / n_t if n_t else 0.0,
            "unmatched_src": sorted(un_s), "unmatched_tgt": sorted(un_t)}


# ------------------------------------------------------------------------------------------- verifier
def residual_distribution(probs: Sequence[float], proposed_id: int) -> list[float]:
    """q(v) = 0 if v == proposed else p(v) / (1 - p(proposed)); if 1 - p(proposed) <= 1e-12, q = p restricted
    away from the proposal is undefined, so the proposal is always accepted and q is returned as one-hot."""
    rest = 1.0 - probs[proposed_id]
    if rest <= _EPS:
        q = [0.0] * len(probs)
        q[proposed_id] = 1.0
        return q
    return [0.0 if v == proposed_id else p / rest for v, p in enumerate(probs)]


def exact_step_marginal_probs(probs: Sequence[float], proposed_id: int) -> list[float]:
    """Analytic output distribution of one step: p(acc) e_proposed + (1 - p(acc)) q  ==  probs."""
    pa = probs[proposed_id]
    if 1.0 - pa <= _EPS:
        pa = 1.0
    q = residual_distribution(probs, proposed_id)
    return [(pa if v == proposed_id else 0.0) + (1.0 - pa) * q[v] for v in range(len(probs))]


def _argmax(p):
    return max(range(len(p)), key=lambda i: (p[i], -i))


def _sample(p, rng):
    u, c = rng.random() * sum(p), 0.0
    for i, x in enumerate(p):
        c += x
        if u < c:
            return i
    return max(i for i, x in enumerate(p) if x > 0)


def verify_cross_tokenizer_block(proposed_target_tokens, target_probs_seq, *, greedy: bool = False,
                                 rng: random.Random | None = None) -> dict:
    """Deterministic one-hot proposal verification. target_probs_seq has k step distributions (+1 bonus)."""
    rng = rng or random.Random(0)
    k = len(proposed_target_tokens)
    if len(target_probs_seq) < k:
        raise ValueError("need one target distribution per proposed token")
    out, n_acc = [], 0
    for j, t in enumerate(proposed_target_tokens):
        p = target_probs_seq[j]
        if greedy:
            top = _argmax(p)
            if t != top:
                return {"tokens": out + [top], "n_accepted": n_acc, "bonus": False, "rejected_at": j}
        else:
            pa = p[t]
            if 1.0 - pa > _EPS and rng.random() >= pa:
                return {"tokens": out + [_sample(residual_distribution(p, t), rng)], "n_accepted": n_acc,
                        "bonus": False, "rejected_at": j}
        out.append(t)
        n_acc += 1
    bonus = len(target_probs_seq) > k
    if bonus:
        out.append(_argmax(target_probs_seq[k]) if greedy else _sample(target_probs_seq[k], rng))
    return {"tokens": out, "n_accepted": n_acc, "bonus": bonus, "rejected_at": None}


# ------------------------------------------------------------------------------------------- caches
def compact_cross_tokenizer_caches(accepted_text: str, src_tokenize: Callable[[str], list[int]],
                                   tgt_tokenize: Callable[[str], list[int]], src_cache_len: int,
                                   tgt_cache_len: int, paired_features=()) -> dict:
    """Retokenize the full committed text (accepted tokens + bonus) in both vocabs, roll each KV cache back
    independently to the committed prefix (all but the final anchor token), keep paired features that still
    point at committed positions, and return the anchors for the next round.

    paired_features: iterable of (src_idx, tgt_idx, feature)."""
    s_ids, t_ids = list(src_tokenize(accepted_text)), list(tgt_tokenize(accepted_text))
    if not s_ids or not t_ids:
        raise ValueError("accepted_text tokenizes to nothing")
    s_keep, t_keep = min(src_cache_len, len(s_ids) - 1), min(tgt_cache_len, len(t_ids) - 1)
    kept = [(a, b, f) for a, b, f in paired_features if a < s_keep and b < t_keep]
    return {"src_cache_len": s_keep, "tgt_cache_len": t_keep,
            "src_prefill": len(s_ids) - 1 - s_keep, "tgt_prefill": len(t_ids) - 1 - t_keep,
            "paired_features": kept, "anchor_src": s_ids[-1], "anchor_tgt": t_ids[-1],
            "src_ids": s_ids, "tgt_ids": t_ids}


__all__ = ["align_tokens_by_char_end", "align_chat_messages_with_template_means", "residual_distribution",
           "exact_step_marginal_probs", "verify_cross_tokenizer_block", "compact_cross_tokenizer_caches"]
