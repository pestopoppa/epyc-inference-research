"""Clean-room quantization diagnostics.

Concept provenance: MIT-licensed Tundra@ae38e0d2 companion diagnostics
and textbook information theory. This implementation was written independently.
"""

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def _probabilities(row: Sequence[float]) -> None:
    if len(row) < 2 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in row):
        raise ValueError("expected at least two finite probabilities in [0, 1]")
    if not math.isclose(math.fsum(row), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("probabilities must sum to one")


def score_positions(
    reference: Iterable[Sequence[float]],
    candidate: Iterable[Sequence[float]],
    *,
    margin_threshold: float,
) -> dict:
    """Score paired full-vocabulary rows in the same token order.

    Argmax ties resolve to the first token index. Flip rates use all positions
    unless explicitly labeled as conditional on high margin.
    """
    if not math.isfinite(margin_threshold) or not 0 <= margin_threshold <= 1:
        raise ValueError("margin_threshold must be finite and in [0, 1]")

    losses = []
    flips = high_margin = high_margin_flips = 0
    for p, q in zip(reference, candidate, strict=True):
        _probabilities(p)
        _probabilities(q)
        if len(p) != len(q):
            raise ValueError("paired vocabularies must have equal size")
        losses.append(0.5 * math.fsum(abs(a - b) for a, b in zip(p, q)))
        top = max(range(len(p)), key=p.__getitem__)
        runner_up = max(value for index, value in enumerate(p) if index != top)
        flipped = top != max(range(len(q)), key=q.__getitem__)
        confident = p[top] - runner_up >= margin_threshold
        flips += flipped
        high_margin += confident
        high_margin_flips += confident and flipped

    count = len(losses)
    if not count:
        raise ValueError("at least one position is required")
    ranked = sorted(losses, reverse=True)
    decile = (count + 9) // 10
    percentile = (count + 99) // 100
    return {
        "positions": count,
        "tv_by_position": losses,
        "mean_tv": math.fsum(losses) / count,
        "cvar_90": math.fsum(ranked[:decile]) / decile,
        "cvar_99": math.fsum(ranked[:percentile]) / percentile,
        "cvar_90_positions": decile,
        "cvar_99_positions": percentile,
        "argmax_flips": flips,
        "argmax_flip_rate": flips / count,
        "margin_threshold": margin_threshold,
        "high_margin_positions": high_margin,
        "high_margin_flips": high_margin_flips,
        "high_margin_flip_rate": high_margin_flips / count,
        "high_margin_conditional_flip_rate": high_margin_flips / high_margin if high_margin else None,
    }


def truncated_kl(
    reference: Mapping[int, float], candidate: Mapping[int, float]
) -> dict:
    """Compute reference-to-candidate KL in nats on shared top-K token IDs.

    Use original natural-log probabilities on the same IDs (for example
    reference top-K, with candidate values gathered at those IDs). The
    complement is a single bucket. Log-sum bounds its contribution by the
    full tail contribution, even when the tail contribution is negative.
    """
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("expected matching, nonempty top-K token IDs")
    for row in (reference, candidate):
        if any(not math.isfinite(logp) or logp > 0 for logp in row.values()):
            raise ValueError("expected finite, nonpositive log probabilities")

    p_mass = [math.exp(logp) for logp in reference.values()]
    q_mass = [math.exp(logp) for logp in candidate.values()]
    p_tail = math.fsum([1.0, *(-probability for probability in p_mass)])
    q_tail = math.fsum([1.0, *(-probability for probability in q_mass)])
    if min(p_tail, q_tail) < -1e-15:
        raise ValueError("top-K probability mass exceeds one")
    if p_tail > 0 and q_tail <= 0:
        raise ValueError("KL is infinite when candidate tail mass is zero")

    terms = [
        mass * (logp - candidate[token])
        for (token, logp), mass in zip(reference.items(), p_mass)
    ]
    if p_tail > 0:
        terms.append(p_tail * (math.log(p_tail) - math.log(q_tail)))
    kl = math.fsum(terms)
    if not math.isfinite(kl):
        raise ValueError("non-finite KL")
    return {"kl_nats": max(0.0, kl), "lower_bound": True, "top_k": len(reference)}


def synthetic_validation() -> dict:
    """Run a deterministic 1,000-position probability fixture."""
    original = (0.75, 0.25)
    swapped = original[::-1]
    result = score_positions(
        [original] * 1000, [swapped] * 10 + [original] * 990, margin_threshold=0.5
    )
    del result["tv_by_position"]
    result.update(
        fixture="synthetic_1000_positions",
        planted_flips=10,
        truncated_kl_on_flipped_position=truncated_kl(
            {0: math.log(original[0])}, {0: math.log(swapped[0])}
        ),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=synthetic_validation.__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(synthetic_validation(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
