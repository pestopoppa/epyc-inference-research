"""Offline CPU OPSD diagnostics (COLAB-OPSD-LOOPDETECT-AND-NONSENSE-PREP-1).

* Terminal-loop detector (arXiv:2609.38995, Table 2): period 2..50, mature repetition =
  >=3 consecutive periods and >=30 tokens, terminal = reaches EOS / truncation / sequence end.
* Disagreement diagnostics (arXiv:2612.50068): K0, trigger rate at tau, G_sup, top-20%-entropy share.
  Definitions (reconstructed from the intake notes): per position, vocabulary term
  t_i = q_i*log(q_i/p_i) (p student, q teacher); clipped set B = {i: t_i > tau}; K0 = mean
  per-position KL(q||p); trigger = position with non-empty B; suppression strength
  = 2*p(A)*p(B) (A = complement), the paper's Gini upper bound; G_sup = mean strength per
  position; top-20% share = fraction of total strength at the top-20% student-entropy positions.
* 227-token nonsense teacher control + 106-word lexical shift scorer (arXiv:2611.38946).
  The paper's Table-11 lexicon is not archived here; LEXICON is a fixed 106-word reconstruction.
"""
from __future__ import annotations

import math
import random
import re

PERIOD_MIN, PERIOD_MAX = 2, 50
MIN_PERIODS, MIN_TOKENS = 3, 30
TAU = 0.05
NONSENSE_TOKENS = 227
_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def text_tokens(text: str) -> list[str]:
    """Regex fallback tokenisation (words and punctuation) when only text is archived."""
    return _WORD_RE.findall(text)


def _terminal_for_period(tokens, p):
    n = len(tokens)
    t = 0
    while n - 1 - t - p >= 0 and tokens[n - 1 - t] == tokens[n - 1 - t - p]:
        t += 1
    span = t + p
    return span, span // p


def detect_terminal_loop(tokens, reaches_end=True, period_min=PERIOD_MIN, period_max=PERIOD_MAX,
                         min_periods=MIN_PERIODS, min_tokens=MIN_TOKENS) -> dict:
    """Mature repetition that runs to the last token; requires reaches_end (EOS/truncation)."""
    tokens = list(tokens)
    best = None
    if reaches_end:
        for p in range(max(2, period_min), period_max + 1):
            span, periods = _terminal_for_period(tokens, p)
            if periods >= min_periods and span >= min_tokens and (best is None or span > best["span"]):
                best = {"period": p, "span": span, "periods": periods, "start": len(tokens) - span}
    return {"terminal_loop": best is not None, **(best or {})}


def detect_mature_repetition(tokens, period_min=PERIOD_MIN, period_max=PERIOD_MAX,
                             min_periods=MIN_PERIODS, min_tokens=MIN_TOKENS) -> dict:
    """Mature repetition anywhere in the sequence (not necessarily terminal)."""
    tokens = list(tokens)
    n = len(tokens)
    best = None
    for p in range(max(2, period_min), period_max + 1):
        i = p
        while i < n:
            if tokens[i] != tokens[i - p]:
                i += 1
                continue
            j = i
            while j < n and tokens[j] == tokens[j - p]:
                j += 1
            span = j - i + p
            if span // p >= min_periods and span >= min_tokens and (best is None or span > best["span"]):
                best = {"period": p, "span": span, "periods": span // p, "start": i - p,
                        "terminal": j == n}
            i = j
    return {"mature_repetition": best is not None, **(best or {})}


def terminal_loop_rate(samples, period_min=PERIOD_MIN, period_max=PERIOD_MAX) -> dict:
    """samples: dicts with 'tokens' (ids) or 'text', optional 'eos'/'truncated'; 'eos' defaults True; truncation also counts as reaching the end."""
    hits, total, by_source = 0, 0, {"token_ids": 0, "text_regex": 0}
    for s in samples:
        if s.get("tokens") is not None:
            toks, src = s["tokens"], "token_ids"
        else:
            toks, src = text_tokens(s.get("text", "")), "text_regex"
        by_source[src] += 1
        total += 1
        ends = bool(s.get("eos", True) or s.get("truncated", False))
        hits += detect_terminal_loop(toks, ends, period_min, period_max)["terminal_loop"]
    return {"n": total, "terminal_loops": hits, "rate": hits / total if total else None,
            "tokenization": by_source}


def _softmax(logits):
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    z = sum(e)
    return [x / z for x in e]


def _probs(row, is_logits):
    return _softmax(row) if is_logits else list(row)


def position_stats(p, q, tau=TAU):
    """p, q: student/teacher probability vectors. Returns KL, trigger, strength, entropy."""
    kl, clipped_mass, trig = 0.0, 0.0, False
    for pi, qi in zip(p, q):
        if qi > 0 and pi > 0:
            t = qi * math.log(qi / pi)
            kl += t
            if t > tau:
                trig, clipped_mass = True, clipped_mass + pi
    strength = 2 * (1 - clipped_mass) * clipped_mass
    entropy = -sum(pi * math.log(pi) for pi in p if pi > 0)
    return {"kl": kl, "trigger": trig, "strength": strength, "entropy": entropy}


def disagreement_diagnostics(student, teacher, tau=TAU, logits=False, top_frac=0.2) -> dict:
    stats = [position_stats(_probs(a, logits), _probs(b, logits), tau) for a, b in zip(student, teacher)]
    n = len(stats)
    if not n:
        return {"positions": 0, "K0": None, "trigger_rate": None, "G_sup": None,
                "top20_entropy_share": None, "tau": tau}
    total = sum(s["strength"] for s in stats)
    k = max(1, math.ceil(top_frac * n))
    top = sorted(stats, key=lambda s: -s["entropy"])[:k]
    top_set = {id(s) for s in top}
    rest = [s for s in stats if id(s) not in top_set]
    return {"positions": n, "tau": tau, "K0": sum(s["kl"] for s in stats) / n,
            "trigger_rate": sum(s["trigger"] for s in stats) / n, "G_sup": total / n,
            "top20_entropy_share": (sum(s["strength"] for s in top) / total) if total else None,
            "trigger_rate_top20": sum(s["trigger"] for s in top) / len(top),
            "trigger_rate_rest": (sum(s["trigger"] for s in rest) / len(rest)) if rest else None}


_SYLL = ["ba", "ko", "ri", "zu", "me", "tal", "vor", "nix", "pel", "dra", "sun", "quo", "fen", "lim"]


def nonsense_teacher_text(seed: int = 0, n_tokens: int = NONSENSE_TOKENS) -> str:
    """Deterministic nonsense context of exactly n_tokens whitespace tokens."""
    rng = random.Random(f"nonsense-teacher-{seed}")
    return " ".join("".join(rng.choice(_SYLL) for _ in range(rng.randint(1, 3)))
                    for _ in range(n_tokens))


def nonsense_teacher_content(question: str, suffix: str = "", seed: int = 0) -> str:
    return (question + suffix + "\n\n(Privileged context, unrelated to the task: "
            + nonsense_teacher_text(seed) + ")")


_LEXICON_CATS = {
    "exploration": "maybe perhaps alternatively another try suppose explore consider possibly might could "
                   "otherwise instead hypothesis guess imagine whatif option approach possibility",
    "reflection": "wait hmm actually hold reconsider mistake oops however but rethink recheck realize "
                  "notice correction wrong unless again hesitate doubt reflect revisit backtrack",
    "verification": "verify check confirm validate doublecheck test substitute plug ensure correct "
                    "indeed satisfies consistent proof prove sanity compare match holds matches",
    "inference": "therefore thus hence so because since implies conclude follows then consequently "
                 "deduce derive infer given yields gives results leads thereby accordingly ergo "
                 "must means equals determine",
}
LEXICON = {w: c for c, ws in _LEXICON_CATS.items() for w in ws.split()}
# pad/trim deterministically to exactly 106 words
_EXTRA = ["let", "alright", "okay", "first", "next", "finally", "similarly", "recall", "note",
          "observe", "clearly", "now", "evidently", "obviously", "apparently", "assume", "suggests", "presumably"]
for _w in _EXTRA:
    if len(LEXICON) >= 106:
        break
    LEXICON.setdefault(_w, "inference")
assert len(LEXICON) == 106, len(LEXICON)


def lexical_shift(logprobs_base, logprobs_ctx, words) -> dict:
    """Mean per-category log-likelihood shift (ctx - base) over lexicon words.
    logprobs_*: per-position sequences aligned with `words` (log p of the emitted token)."""
    sums, cnt = {}, {}
    for w, a, b in zip(words, logprobs_base, logprobs_ctx):
        cat = LEXICON.get(w.lower())
        if cat is None:
            continue
        sums[cat] = sums.get(cat, 0.0) + (b - a)
        cnt[cat] = cnt.get(cat, 0) + 1
    return {c: {"mean_shift": sums[c] / cnt[c], "n": cnt[c]} for c in sums}


def lexicon_frequency(text: str) -> dict:
    """Text-only telemetry (no logprobs): lexicon words per 1k regex tokens, per category."""
    toks = [t.lower() for t in text_tokens(text)]
    out = {c: 0 for c in _LEXICON_CATS}
    for t in toks:
        if t in LEXICON:
            out[LEXICON[t]] += 1
    return {"tokens": len(toks), "counts": out,
            "per_1k": {c: (1000 * v / len(toks) if toks else 0.0) for c, v in out.items()}}
