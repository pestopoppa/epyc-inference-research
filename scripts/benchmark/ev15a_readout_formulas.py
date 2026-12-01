#!/usr/bin/env python3
"""EV-15a (absorbing EV-15c): Clean-room Table-3 distributional read-out formulas and score-position guards.

Formulas are a clean-room implementation of Wang, Zhang, and Choi,
"Improving LLM-as-a-Judge Inference with the Judgment Distribution,"
arXiv:2503.03064v2, Table 3 and Appendix B.1 (CC BY 4.0):
https://arxiv.org/html/2503.03064v2

Absorbs EV-15c (intake-1170): guards the two silent logprob-scoring failure
modes before trusting any score:
  1. A thinking/reasoning model emitting a reasoning token (e.g. ``<think>``,
     ``<|thought|>``) or non-score token at score readout position 0.
  2. A generation-oriented chat template (``enable_thinking=True``, chat/generation
     template mode, unapproved chat markers, unclosed reasoning blocks, or
     missing score prompt suffix) shifting the score position.

Fixes all four historical port defects:
  - Supports arbitrary leading batch dimensions ``(..., K)`` (not hardcoded ``dim=1``).
  - Preserves ``float32`` and ``float64`` dtypes without silent ``.float()`` downcasting.
  - Never mutates caller probability arrays (tested with read-only arrays).
  - Enforces bounded sum-to-one simplex validation and finite ``[0, 1]`` entries.

Zero inference, zero model loading, zero network calls.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

PROTOCOL_ID: str = "epyc.eval.ev15a_readout_formulas.v1"
PAPER_SOURCE: str = "arXiv:2503.03064v2 Table 3 / Appendix B.1 (CC BY 4.0)"
GUARD_SOURCE: str = "intake-1170 (arXiv:2602.19313v2) / EV-15c"

_SUPPORTED_DTYPES: tuple[np.dtype[Any], ...] = (np.dtype(np.float32), np.dtype(np.float64))
_MAX_SUM_ABS_TOLERANCE: float = 1e-6
_MIN_SUM_ABS_TOLERANCE: float = 1e-12
_OUTER_PAIR_THRESHOLD_K: int = 512

TABLE3_READOUT_NAMES: tuple[str, ...] = (
    "mode",
    "mean",
    "rounded_mean",
    "median",
    "first_percentile",
    "risk_averse_mean",
    "quantile_integral",
    "probability_of_superiority",
)

REASONING_TOKENS: frozenset[str] = frozenset(
    {
        "<think>",
        "</think>",
        "<|thought|>",
        "<|/thought|>",
        "<thought>",
        "</thought>",
        "<|begin_of_thought|>",
        "<|end_of_thought|>",
        "<|thinking|>",
        "<|/thinking|>",
        "<thinking>",
        "</thinking>",
        "<reasoning>",
        "</reasoning>",
        "<|channel|>thought",
        "<|startofthought|>",
        "<|endofthought|>",
    }
)

_REASONING_TOKEN_RE = re.compile(
    r"<\s*\|?\s*/?\s*(?:think(?:ing)?|thought|reasoning|"
    r"begin_of_thought|end_of_thought|startofthought|endofthought)\s*\|?\s*>"
    r"|<\|channel\|>\s*thought",
    re.IGNORECASE,
)

_OPEN_CLOSE_REASONING_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"<\s*think\s*>", re.IGNORECASE),
        re.compile(r"<\s*/\s*think\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*\|?\s*thought\s*\|?\s*>", re.IGNORECASE),
        re.compile(r"<\s*\|?\s*/\s*thought\s*\|?\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*\|?\s*thinking\s*\|?\s*>", re.IGNORECASE),
        re.compile(r"<\s*\|?\s*/\s*thinking\s*\|?\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\s*reasoning\s*>", re.IGNORECASE),
        re.compile(r"<\s*/\s*reasoning\s*>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\|begin_of_thought\|>", re.IGNORECASE),
        re.compile(r"<\|end_of_thought\|>", re.IGNORECASE),
    ),
    (
        re.compile(r"<\|startofthought\|>", re.IGNORECASE),
        re.compile(r"<\|endofthought\|>", re.IGNORECASE),
    ),
)

_CHAT_TEMPLATE_GENERATION_RE = re.compile(
    r"(?:<\|im_start\|>\s*assistant\b|<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>|"
    r"<start_of_turn>\s*model\b|\[/INST\]|<\|assistant\|>)",
    re.IGNORECASE,
)

_DISALLOWED_TEMPLATE_MODES: frozenset[str] = frozenset(
    {"generation", "chat", "conversational", "chat_generation"}
)
_SCORE_TEMPLATE_MODES: frozenset[str] = frozenset(
    {"direct", "completion", "score", "systemone"}
)

_LONG_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:", re.IGNORECASE)


class ScorePositionError(ValueError):
    """Base error for EV-15c score-position and template-alignment failures."""


class ReasoningTokenAtScorePositionError(ScorePositionError):
    """Raised when a thinking/reasoning or non-score token occupies score position 0."""


class GenerationTemplateMisalignmentError(ScorePositionError):
    """Raised when a generation-oriented chat template misaligns the score position."""


@dataclass(frozen=True)
class ScorePositionValidationResult:
    """Validated metadata confirming score tokens occupy the expected readout position."""

    valid: bool
    position: int
    observed_token: str | None
    observed_token_id: int | None
    retained_score_mass: float | None
    template_mode: str | None
    prompt_suffix_verified: bool


def is_reasoning_token(token: str) -> bool:
    """Return True when ``token`` looks like a model reasoning/thinking delimiter."""
    if not isinstance(token, str):
        raise TypeError("token must be a string")
    stripped = token.strip()
    if not stripped:
        return False
    if stripped.lower() in REASONING_TOKENS:
        return True
    return _REASONING_TOKEN_RE.search(stripped) is not None


def _has_open_reasoning_block(text: str) -> bool:
    """Detect unclosed reasoning tags while allowing closed empty blocks like ``<think>\\n\\n</think>``."""
    for open_re, close_re in _OPEN_CLOSE_REASONING_PAIRS:
        opens = list(open_re.finditer(text))
        if not opens:
            continue
        closes = list(close_re.finditer(text))
        if len(opens) > len(closes):
            return True
        if closes and opens[-1].start() > closes[-1].start():
            return True
    if re.search(r"<\|channel\|>\s*thought\b", text, re.IGNORECASE) and not re.search(
        r"<\|channel\|>\s*(?:final|answer|score)\b", text, re.IGNORECASE
    ):
        return True
    return False


def _entry_prob(entry: Mapping[str, Any], index: int) -> float | None:
    has_prob = "prob" in entry
    has_logprob = "logprob" in entry
    if has_prob and has_logprob:
        raise ScorePositionError(f"top_logprobs[{index}] cannot specify both prob and logprob")
    if has_prob:
        raw = entry["prob"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"top_logprobs[{index}].prob must be numeric")
        prob = float(raw)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ScorePositionError(f"top_logprobs[{index}].prob must be finite in [0, 1]")
        return prob
    if has_logprob:
        raw = entry["logprob"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"top_logprobs[{index}].logprob must be numeric")
        lp = float(raw)
        if not math.isfinite(lp) or lp > 0.0:
            raise ScorePositionError(f"top_logprobs[{index}].logprob must be finite and <= 0")
        return math.exp(lp)
    return None


def validate_score_position(
    *,
    position: int = 0,
    expected_position: int | None = None,
    observed_token: str | None = None,
    observed_token_id: int | None = None,
    reasoning_token_ids: Sequence[int] | None = None,
    top_logprobs: Sequence[Mapping[str, Any]] | None = None,
    expected_score_tokens: Sequence[str] | None = None,
    expected_score_token_ids: Sequence[int] | None = None,
    min_score_mass: float = 0.0,
    prompt: str | None = None,
    assistant_prefix: str | None = None,
    expected_prompt_suffix: str | None = None,
    template_mode: str | None = None,
    chat_template_applied: bool | None = None,
    enable_thinking: bool | None = None,
    allow_chat_template: bool = False,
) -> ScorePositionValidationResult:
    """Fail loudly on EV-15c thinking-token or chat-template score-position drift.

    Guards the two silent failure modes documented in intake-1170:
      1. A thinking model emitting a reasoning token (e.g. ``<think>``, ``<|thought|>``)
         or non-score token at position 0 instead of the expected score distribution.
      2. A generation-oriented chat template (``enable_thinking=True``, generation/chat
         template mode, unapproved chat markers, unclosed reasoning blocks, or missing
         score prompt suffix) shifting the score position.
    """
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise ScorePositionError("position must be a non-negative integer")
    if expected_position is not None:
        if (
            isinstance(expected_position, bool)
            or not isinstance(expected_position, int)
            or expected_position < 0
        ):
            raise ScorePositionError("expected_position must be a non-negative integer")
        if position != expected_position:
            raise ScorePositionError(
                f"score readout position mismatch: expected {expected_position}, got {position}"
            )
    elif position != 0:
        raise ScorePositionError(f"score readout requires position 0, got {position}")

    if (
        observed_token is None
        and observed_token_id is None
        and top_logprobs is None
        and prompt is None
        and assistant_prefix is None
        and template_mode is None
        and chat_template_applied is None
        and enable_thinking is None
    ):
        raise ScorePositionError(
            "explicit score-position or template alignment evidence is required"
        )

    if isinstance(min_score_mass, bool) or not isinstance(min_score_mass, (int, float)):
        raise TypeError("min_score_mass must be numeric and not bool")
    floor = float(min_score_mass)
    if not math.isfinite(floor) or floor < 0.0 or floor > 1.0:
        raise ValueError("min_score_mass must be finite and in [0, 1]")

    # Guard 2: Generation-oriented chat template / prefix / suffix alignment.
    if enable_thinking is True:
        raise GenerationTemplateMisalignmentError(
            "enable_thinking=True shifts score readout off position 0; pin enable_thinking=False"
        )

    normalized_mode: str | None = None
    if template_mode is not None:
        if not isinstance(template_mode, str) or not template_mode.strip():
            raise GenerationTemplateMisalignmentError("template_mode must be a nonempty string")
        normalized_mode = template_mode.strip().lower()
        if (
            normalized_mode in _DISALLOWED_TEMPLATE_MODES
            or normalized_mode not in _SCORE_TEMPLATE_MODES
        ):
            raise GenerationTemplateMisalignmentError(
                f"generation-oriented or unsupported template_mode={template_mode!r}; "
                f"expected one of {sorted(_SCORE_TEMPLATE_MODES)}"
            )

    if chat_template_applied is True and not allow_chat_template and normalized_mode != "systemone":
        raise GenerationTemplateMisalignmentError(
            "generation-oriented chat template applied; disable chat template or use systemone"
        )

    if assistant_prefix is not None:
        if not isinstance(assistant_prefix, str):
            raise TypeError("assistant_prefix must be a string")
        if _has_open_reasoning_block(assistant_prefix):
            raise GenerationTemplateMisalignmentError(
                "assistant_prefix ends with an unclosed reasoning block"
            )

    prompt_suffix_verified = False
    if prompt is not None:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if _has_open_reasoning_block(prompt):
            raise GenerationTemplateMisalignmentError(
                "prompt ends with an unclosed reasoning block before score readout"
            )
        if (
            not allow_chat_template
            and normalized_mode != "systemone"
            and _CHAT_TEMPLATE_GENERATION_RE.search(prompt)
        ):
            raise GenerationTemplateMisalignmentError(
                "generation-oriented chat template markers detected in prompt"
            )

    if expected_prompt_suffix is not None:
        if not isinstance(expected_prompt_suffix, str) or not expected_prompt_suffix:
            raise ValueError("expected_prompt_suffix must be a nonempty string")
        if prompt is None:
            raise GenerationTemplateMisalignmentError(
                "prompt is required when expected_prompt_suffix is specified"
            )
        if not prompt.endswith(expected_prompt_suffix):
            raise GenerationTemplateMisalignmentError(
                f"prompt is missing expected score suffix {expected_prompt_suffix!r}"
            )
        prompt_suffix_verified = True

    # Guard 1: Reasoning / non-score token at position 0.
    reasoning_ids: set[int] = set()
    if reasoning_token_ids is not None:
        if isinstance(reasoning_token_ids, (str, bytes)) or not isinstance(
            reasoning_token_ids, Sequence
        ):
            raise TypeError("reasoning_token_ids must be a sequence of integer token IDs")
        for tid in reasoning_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ScorePositionError("reasoning_token_ids must contain non-negative integers")
            reasoning_ids.add(tid)

    expected_token_set: set[str] | None = None
    if expected_score_tokens is not None:
        if isinstance(expected_score_tokens, (str, bytes)) or not isinstance(
            expected_score_tokens, Sequence
        ):
            raise TypeError("expected_score_tokens must be a sequence of token strings")
        expected_token_set = {str(t) for t in expected_score_tokens}
        if not expected_token_set:
            raise ValueError("expected_score_tokens must be nonempty")

    expected_id_set: set[int] | None = None
    if expected_score_token_ids is not None:
        if isinstance(expected_score_token_ids, (str, bytes)) or not isinstance(
            expected_score_token_ids, Sequence
        ):
            raise TypeError("expected_score_token_ids must be a sequence of integer token IDs")
        expected_id_set = set()
        for tid in expected_score_token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise ScorePositionError(
                    "expected_score_token_ids must contain non-negative integers"
                )
            expected_id_set.add(tid)
        if not expected_id_set:
            raise ValueError("expected_score_token_ids must be nonempty")

    if observed_token is not None:
        if not isinstance(observed_token, str):
            raise TypeError("observed_token must be a string")
        if is_reasoning_token(observed_token):
            raise ReasoningTokenAtScorePositionError(
                f"reasoning token {observed_token!r} emitted at position {position} "
                "instead of a score token"
            )
        if expected_token_set is not None and observed_token not in expected_token_set:
            raise ReasoningTokenAtScorePositionError(
                f"unexpected non-score token {observed_token!r} at position {position}"
            )

    if observed_token_id is not None:
        if (
            isinstance(observed_token_id, bool)
            or not isinstance(observed_token_id, int)
            or observed_token_id < 0
        ):
            raise ScorePositionError("observed_token_id must be a non-negative integer")
        if observed_token_id in reasoning_ids:
            raise ReasoningTokenAtScorePositionError(
                f"reasoning token ID {observed_token_id} emitted at position {position}"
            )
        if expected_id_set is not None and observed_token_id not in expected_id_set:
            raise ReasoningTokenAtScorePositionError(
                f"unexpected non-score token ID {observed_token_id} at position {position}"
            )

    retained_mass: float | None = None
    top_token_out = observed_token
    top_id_out = observed_token_id
    if top_logprobs is not None:
        if isinstance(top_logprobs, (str, bytes)) or not isinstance(top_logprobs, Sequence):
            raise TypeError("top_logprobs must be a sequence of mappings")
        if not top_logprobs:
            raise ReasoningTokenAtScorePositionError(
                f"empty top_logprobs at score readout position {position}"
            )

        parsed_entries: list[tuple[str | None, int | None, float | None]] = []
        for index, entry in enumerate(top_logprobs):
            if not isinstance(entry, Mapping):
                raise TypeError(f"top_logprobs[{index}] must be a mapping")
            raw_tok = entry.get("token", entry.get("text"))
            tok = str(raw_tok) if raw_tok is not None else None
            raw_id = entry.get("id")
            if raw_id is not None and (
                isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0
            ):
                raise ScorePositionError(f"top_logprobs[{index}].id must be a non-negative integer")
            prob = _entry_prob(entry, index)
            parsed_entries.append((tok, raw_id, prob))

        if all(prob is not None for _, _, prob in parsed_entries):
            top_tok, top_id, _ = max(parsed_entries, key=lambda item: item[2] or 0.0)
        else:
            top_tok, top_id, _ = parsed_entries[0]

        if top_token_out is None:
            top_token_out = top_tok
        if top_id_out is None:
            top_id_out = top_id

        if top_tok is not None and is_reasoning_token(top_tok):
            raise ReasoningTokenAtScorePositionError(
                f"top token {top_tok!r} at position {position} is a reasoning token"
            )
        if top_id is not None and top_id in reasoning_ids:
            raise ReasoningTokenAtScorePositionError(
                f"top token ID {top_id} at position {position} is a reasoning token"
            )

        if expected_token_set is not None or expected_id_set is not None:
            matched_probs: list[float] = []
            any_matched = False
            for tok, tid, prob in parsed_entries:
                tok_match = expected_token_set is not None and tok in expected_token_set
                id_match = expected_id_set is not None and tid in expected_id_set
                if tok_match or id_match:
                    any_matched = True
                    if prob is not None:
                        matched_probs.append(prob)
            if not any_matched:
                raise ReasoningTokenAtScorePositionError(
                    f"no expected score tokens found in top_logprobs at position {position}"
                )
            if matched_probs:
                retained_mass = math.fsum(matched_probs)
                if retained_mass <= 0.0:
                    raise ReasoningTokenAtScorePositionError(
                        f"zero expected score-token mass at position {position}"
                    )
                if retained_mass < floor:
                    raise ReasoningTokenAtScorePositionError(
                        f"retained score-token mass {retained_mass:.6f} below floor {floor:.6f} "
                        f"at position {position}"
                    )

    return ScorePositionValidationResult(
        valid=True,
        position=position,
        observed_token=top_token_out,
        observed_token_id=top_id_out,
        retained_score_mass=retained_mass,
        template_mode=normalized_mode,
        prompt_suffix_verified=prompt_suffix_verified,
    )


def assert_score_readout_position(**kwargs: Any) -> ScorePositionValidationResult:
    """Assert EV-15c score-position and template alignment; fail loudly on drift."""
    return validate_score_position(**kwargs)


def extract_guarded_score_distribution(
    top_logprobs: Sequence[Mapping[str, Any]],
    expected_score_tokens: Sequence[str],
    *,
    expected_score_token_ids: Sequence[int] | None = None,
    min_score_mass: float = 0.8,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
    **guard_kwargs: Any,
) -> tuple[np.ndarray, ScorePositionValidationResult]:
    """Validate score position (EV-15c) then extract temperature-1 renormalized score simplex."""
    out_dtype = np.dtype(dtype)
    if out_dtype not in _SUPPORTED_DTYPES:
        raise TypeError("only float32 and float64 dtypes are supported")

    validation = validate_score_position(
        top_logprobs=top_logprobs,
        expected_score_tokens=expected_score_tokens,
        expected_score_token_ids=expected_score_token_ids,
        min_score_mass=min_score_mass,
        **guard_kwargs,
    )
    if expected_score_token_ids is not None and len(expected_score_token_ids) != len(
        expected_score_tokens
    ):
        raise ValueError("expected_score_token_ids must match expected_score_tokens length")

    token_probs: dict[str, float] = {}
    id_probs: dict[int, float] = {}
    for index, entry in enumerate(top_logprobs):
        prob = _entry_prob(entry, index)
        if prob is None:
            raise ScorePositionError(f"top_logprobs[{index}] must provide prob or logprob")
        raw_tok = entry.get("token", entry.get("text"))
        if raw_tok is not None:
            tok = str(raw_tok)
            if tok in token_probs:
                raise ScorePositionError(f"duplicate token {tok!r} in top_logprobs")
            token_probs[tok] = prob
        raw_id = entry.get("id")
        if raw_id is not None:
            if raw_id in id_probs:
                raise ScorePositionError(f"duplicate token id {raw_id} in top_logprobs")
            id_probs[raw_id] = prob

    unnormalized: list[float] = []
    for idx, tok in enumerate(expected_score_tokens):
        if expected_score_token_ids is not None and expected_score_token_ids[idx] in id_probs:
            unnormalized.append(id_probs[expected_score_token_ids[idx]])
        else:
            unnormalized.append(token_probs.get(tok, 0.0))

    total = math.fsum(unnormalized)
    if total <= 0.0:
        raise ReasoningTokenAtScorePositionError("zero total mass across ordered score tokens")
    if total < min_score_mass:
        raise ReasoningTokenAtScorePositionError(
            f"retained score-token mass {total:.6f} below floor {min_score_mass:.6f}"
        )
    normalized = np.asarray([val / total for val in unnormalized], dtype=out_dtype)
    return normalized, validation


def _validate_single_probabilities(probabilities: np.ndarray, name: str = "probabilities") -> int:
    if not isinstance(probabilities, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if probabilities.ndim < 1:
        raise ValueError(f"{name} must have a score axis")
    if probabilities.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("only float32 and float64 probabilities are supported")
    k = probabilities.shape[-1]
    if k < 1:
        raise ValueError("the score axis must contain at least one option")
    if not bool(np.isfinite(probabilities).all()):
        raise ValueError(f"{name} must contain only finite probabilities")
    if bool(((probabilities < 0.0) | (probabilities > 1.0)).any()):
        raise ValueError(f"{name} probabilities must be in [0, 1]")
    sums = probabilities.sum(axis=-1)
    eps = float(np.finfo(probabilities.dtype).eps)
    tolerance = min(_MAX_SUM_ABS_TOLERANCE, max(_MIN_SUM_ABS_TOLERANCE, 10.0 * eps * k))
    if bool((np.abs(sums - 1.0) > tolerance).any()):
        raise ValueError(f"each {name} row must sum to one (tolerance={tolerance:g})")
    return k


def _validate_probabilities(p1: np.ndarray, p2: np.ndarray) -> int:
    if not isinstance(p1, np.ndarray) or not isinstance(p2, np.ndarray):
        raise TypeError("p1 and p2 must be NumPy arrays")
    if p1.ndim < 1 or p2.ndim < 1:
        raise ValueError("probability arrays must have a score axis")
    if p1.shape != p2.shape:
        raise ValueError("p1 and p2 must have identical shapes")
    if p1.dtype != p2.dtype:
        raise ValueError("p1 and p2 must have the same dtype")
    k = _validate_single_probabilities(p1, "p1")
    _validate_single_probabilities(p2, "p2")
    return k


def _scores(probabilities: np.ndarray) -> np.ndarray:
    return np.arange(1, probabilities.shape[-1] + 1, dtype=probabilities.dtype)


def expected_value(probabilities: np.ndarray) -> np.ndarray:
    """Return single-distribution expected score E[X] over 1..K without mutating inputs."""
    _validate_single_probabilities(probabilities, "probabilities")
    scores = _scores(probabilities)
    return (probabilities * scores).sum(axis=-1)


def preaggregate_order_swap(p_ab: np.ndarray, p_ba: np.ndarray) -> np.ndarray:
    """Form symmetric AB/BA mixture (p_ab + reverse(p_ba)) / 2 without mutating inputs."""
    _validate_probabilities(p_ab, p_ba)
    return ((p_ab + p_ba[..., ::-1]) * 0.5).astype(dtype=p_ab.dtype, copy=False)


def _expected_abs_difference_sorted(
    p1: np.ndarray,
    p2: np.ndarray,
    scores1: np.ndarray,
    scores2: np.ndarray,
) -> np.ndarray:
    """Compute E|X1 - X2| in O(K log K) time and O(K) memory for arbitrary large K."""
    original_shape = p1.shape[:-1]
    k = p1.shape[-1]
    flat_p1 = p1.reshape(-1, k)
    flat_p2 = p2.reshape(-1, k)
    if scores1.ndim == 1:
        flat_s1 = np.broadcast_to(scores1, flat_p1.shape)
    else:
        flat_s1 = scores1.reshape(-1, k)
    if scores2.ndim == 1:
        flat_s2 = np.broadcast_to(scores2, flat_p2.shape)
    else:
        flat_s2 = scores2.reshape(-1, k)

    out = np.empty((flat_p1.shape[0],), dtype=p1.dtype)
    for row in range(flat_p1.shape[0]):
        s1_r = np.asarray(flat_s1[row], dtype=np.float64)
        s2_r = np.asarray(flat_s2[row], dtype=np.float64)
        p1_r = np.asarray(flat_p1[row], dtype=np.float64)
        p2_r = np.asarray(flat_p2[row], dtype=np.float64)
        order2 = np.argsort(s2_r, kind="mergesort")
        s2_sorted = s2_r[order2]
        p2_sorted = p2_r[order2]
        w_prefix = np.concatenate(([0.0], np.cumsum(p2_sorted)))
        s_prefix = np.concatenate(([0.0], np.cumsum(p2_sorted * s2_sorted)))
        w_tot = w_prefix[-1]
        s_tot = s_prefix[-1]
        idx = np.searchsorted(s2_sorted, s1_r, side="right")
        w_left = w_prefix[idx]
        s_left = s_prefix[idx]
        per_s1 = s1_r * (2.0 * w_left - w_tot) + (s_tot - 2.0 * s_left)
        out[row] = p1.dtype.type(np.dot(p1_r, per_s1))
    return out.reshape(original_shape)


def _mean_on_supports(
    p1: np.ndarray,
    p2: np.ndarray,
    scores1: np.ndarray,
    scores2: np.ndarray,
) -> np.ndarray:
    """Table-3 mean comparator with independent draws on possibly shifted supports."""
    mean1 = (p1 * scores1).sum(axis=-1)
    mean2 = (p2 * scores2).sum(axis=-1)
    expected_difference = mean1 - mean2

    k = p1.shape[-1]
    if k <= _OUTER_PAIR_THRESHOLD_K:
        difference = scores1[..., :, None] - scores2[..., None, :]
        joint = p1[..., :, None] * p2[..., None, :]
        expected_absolute_difference = (joint * np.abs(difference)).sum(axis=(-1, -2))
    else:
        expected_absolute_difference = _expected_abs_difference_sorted(
            p1, p2, scores1, scores2
        )

    variance1 = (p1 * np.square(scores1 - mean1[..., None])).sum(axis=-1)
    variance2 = (p2 * np.square(scores2 - mean2[..., None])).sum(axis=-1)
    standard_deviation_difference = np.sqrt(np.maximum(variance1 + variance2, 0.0))
    denominator = expected_absolute_difference + standard_deviation_difference
    nonzero = denominator != 0
    safe_denominator = np.where(nonzero, denominator, np.ones_like(denominator))
    quotient = expected_difference / safe_denominator
    return np.where(nonzero, quotient, np.zeros_like(quotient))


def mode(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 1: sign(argmax score of p1 - argmax score of p2); refuse tied modes."""
    k = _validate_probabilities(p1, p2)
    maxima1 = p1 == p1.max(axis=-1, keepdims=True)
    maxima2 = p2 == p2.max(axis=-1, keepdims=True)
    if bool((maxima1.sum(axis=-1) != 1).any()) or bool((maxima2.sum(axis=-1) != 1).any()):
        raise ValueError("mode is undefined by the paper for a distribution with tied maxima")
    indices = np.arange(k)
    index1 = (maxima1 * indices).sum(axis=-1)
    index2 = (maxima2 * indices).sum(axis=-1)
    return np.sign((index1 - index2).astype(dtype=p1.dtype, copy=False))


def mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 2: normalized mean comparator E[D] / (E|D| + sigma(D)), 0/0 -> 0."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    return _mean_on_supports(p1, p2, scores, scores)


def rounded_mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 3: compare nearest support score to E[X]; refuse half-way ties."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    means = ((p1 * scores).sum(axis=-1), (p2 * scores).sum(axis=-1))
    rounded = []
    for distribution_mean in means:
        distances = np.abs(distribution_mean[..., None] - scores)
        minimum = distances.min(axis=-1, keepdims=True)
        nearest = distances == minimum
        if bool((nearest.sum(axis=-1) != 1).any()):
            raise ValueError(
                "rounded mean is undefined by the paper for an exact nearest-score tie"
            )
        rounded.append((nearest * np.arange(1, scores.size + 1)).sum(axis=-1))
    difference = (rounded[0] - rounded[1]).astype(dtype=p1.dtype, copy=False)
    return np.sign(difference)


def _quantile_indices(probabilities: np.ndarray, q: float) -> np.ndarray:
    cumulative = probabilities.cumsum(axis=-1)
    indices = (cumulative < q).sum(axis=-1)
    return np.minimum(indices, probabilities.shape[-1] - 1)


def median(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 4: compare left-inverse 0.5 quantiles inf{x : F(x) >= 0.5}."""
    _validate_probabilities(p1, p2)
    q1 = _quantile_indices(p1, 0.5)
    q2 = _quantile_indices(p2, 0.5)
    return np.sign((q1 - q2).astype(dtype=p1.dtype, copy=False))


def first_percentile(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 5: compare left-inverse 0.01 quantiles inf{x : F(x) >= 0.01}."""
    _validate_probabilities(p1, p2)
    q1 = _quantile_indices(p1, 0.01)
    q2 = _quantile_indices(p2, 0.01)
    return np.sign((q1 - q2).astype(dtype=p1.dtype, copy=False))


def risk_averse_mean(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 6: shift each support by lower semideviation, then apply mean comparator."""
    _validate_probabilities(p1, p2)
    scores = _scores(p1)
    means1 = (p1 * scores).sum(axis=-1)
    means2 = (p2 * scores).sum(axis=-1)
    lower1 = np.sqrt((p1 * np.square(np.maximum(means1[..., None] - scores, 0.0))).sum(axis=-1))
    lower2 = np.sqrt((p2 * np.square(np.maximum(means2[..., None] - scores, 0.0))).sum(axis=-1))
    shifted1 = scores - lower1[..., None]
    shifted2 = scores - lower2[..., None]
    return _mean_on_supports(p1, p2, shifted1, shifted2)


def quantile_integral(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 7: integrate sign(Q1(u) - Q2(u)) over u in [0, 1]."""
    k = _validate_probabilities(p1, p2)
    original_shape = p1.shape[:-1]
    flat1 = p1.reshape(-1, k)
    flat2 = p2.reshape(-1, k)
    if flat1.shape[0] == 0:
        return np.empty(original_shape, dtype=p1.dtype)

    cdf1 = np.clip(flat1.cumsum(axis=-1), 0.0, 1.0)
    cdf2 = np.clip(flat2.cumsum(axis=-1), 0.0, 1.0)
    results = np.empty((flat1.shape[0],), dtype=p1.dtype)
    for row in range(flat1.shape[0]):
        breakpoints = np.sort(np.concatenate(([0.0], cdf1[row], cdf2[row], [1.0])))
        lower = breakpoints[:-1]
        upper = breakpoints[1:]
        widths = upper - lower
        midpoints = (lower + upper) * 0.5
        index1 = np.minimum(np.searchsorted(cdf1[row], midpoints, side="left"), k - 1)
        index2 = np.minimum(np.searchsorted(cdf2[row], midpoints, side="left"), k - 1)
        signed = np.sign((index1 - index2).astype(dtype=p1.dtype, copy=False))
        results[row] = (widths * signed).sum(dtype=p1.dtype)
    return results.reshape(original_shape)


def probability_of_superiority(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Table-3 Formula 8: P(X1 > X2) - P(X1 < X2) for independent score draws."""
    _validate_probabilities(p1, p2)
    below = np.concatenate((np.zeros_like(p2[..., :1]), p2.cumsum(axis=-1)[..., :-1]), axis=-1)
    reverse_cumulative = p2[..., ::-1].cumsum(axis=-1)[..., ::-1]
    above = np.concatenate((reverse_cumulative[..., 1:], np.zeros_like(p2[..., :1])), axis=-1)
    wins = (p1 * below).sum(axis=-1)
    losses = (p1 * above).sum(axis=-1)
    return wins - losses


_READOUT_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "mode": mode,
    "mean": mean,
    "rounded_mean": rounded_mean,
    "median": median,
    "first_percentile": first_percentile,
    "risk_averse_mean": risk_averse_mean,
    "quantile_integral": quantile_integral,
    "probability_of_superiority": probability_of_superiority,
}


def get_readout_function(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return one of the eight Table-3 readout functions by name."""
    if name not in _READOUT_FUNCTIONS:
        raise ValueError(
            f"unknown readout method {name!r}; expected one of {list(TABLE3_READOUT_NAMES)}"
        )
    return _READOUT_FUNCTIONS[name]


def readout_with_score_position_guard(
    method: str | Callable[[np.ndarray, np.ndarray], np.ndarray],
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    position_left: Mapping[str, Any],
    position_right: Mapping[str, Any],
) -> np.ndarray:
    """Validate EV-15c score positions on both distributions before running a Table-3 readout."""
    fn = get_readout_function(method) if isinstance(method, str) else method
    validate_score_position(**position_left)
    validate_score_position(**position_right)
    return fn(p1, p2)


def _round6(value: float) -> float:
    return round(float(value), 6)


def check_json_hygiene(payload: Any) -> list[str]:
    """Return hygiene violation descriptions if serialized JSON violates campaign rules."""
    violations: list[str] = []
    text = json.dumps(payload, sort_keys=True)
    if "/tmp/" in text:
        violations.append("contains_forbidden_tmp_path")
    if _LONG_DIGIT_RE.search(text):
        violations.append("contains_12_to_19_digit_token")
    if _BELIEF_TAG_RE.search(text):
        violations.append("contains_vidya_belief_tag")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
                return
            if round(node, 6) != node:
                violations.append(f"float_exceeds_6_decimals:{path}={node!r}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{path}[{idx}]")

    _walk(payload, "root")
    return violations


def run_self_test(*, mode_label: str = "self_test") -> dict[str, Any]:
    """Execute deterministic offline self-test over all 8 formulas, 4 defect fixes, and EV-15c guards."""
    t0 = time.perf_counter()

    # 1. Canonical K=2 fixture across all 8 Table-3 readouts
    p1_k2 = np.asarray([0.25, 0.75], dtype=np.float64)
    p2_k2 = np.asarray([0.75, 0.25], dtype=np.float64)
    k2_results = {name: _round6(float(_READOUT_FUNCTIONS[name](p1_k2, p2_k2).item())) for name in TABLE3_READOUT_NAMES}

    # 2. K=5 RAM vs mean sign flip
    p1_k5 = np.asarray([0.5, 0.0, 0.0, 0.0, 0.5], dtype=np.float64)
    p2_k5 = np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    k5_mean = float(mean(p1_k5, p2_k5).item())
    k5_ram = float(risk_averse_mean(p1_k5, p2_k5).item())
    k5_sign_flip = k5_mean > 0.0 > k5_ram

    # 3. K=9 quantile_integral vs probability_of_superiority sign disagreement
    p1_k9 = np.asarray([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7], dtype=np.float64)
    p2_k9 = np.asarray([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8], dtype=np.float64)
    k9_qi = float(quantile_integral(p1_k9, p2_k9).item())
    k9_ps = float(probability_of_superiority(p1_k9, p2_k9).item())
    k9_sign_disagreement = k9_qi > 0.0 > k9_ps

    # 4. Four port defect checks
    p1_ro = p1_k2.copy()
    p2_ro = p2_k2.copy()
    p1_ro.setflags(write=False)
    p2_ro.setflags(write=False)
    batch3_p1 = np.broadcast_to(p1_k2, (2, 3, 2)).copy()
    batch3_p2 = np.broadcast_to(p2_k2, (2, 3, 2)).copy()
    batch_shapes_ok = all(
        _READOUT_FUNCTIONS[name](batch3_p1, batch3_p2).shape == (2, 3) for name in TABLE3_READOUT_NAMES
    )
    p1_f32 = np.asarray([0.25, 0.75], dtype=np.float32)
    p2_f32 = np.asarray([0.75, 0.25], dtype=np.float32)
    dtypes_preserved = all(
        _READOUT_FUNCTIONS[name](p1_f32, p2_f32).dtype == np.dtype(np.float32)
        and _READOUT_FUNCTIONS[name](p1_ro, p2_ro).dtype == np.dtype(np.float64)
        for name in TABLE3_READOUT_NAMES
    )
    simplex_rejected = False
    try:
        mean(np.asarray([0.0, 0.0], dtype=np.float64), p2_k2)
    except ValueError:
        simplex_rejected = True

    # 5. EV-15c Guard 1 & Guard 2 negative + positive controls
    thinking_rejected = False
    try:
        assert_score_readout_position(
            position=0,
            observed_token="<think>",
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )
    except ReasoningTokenAtScorePositionError:
        thinking_rejected = True

    template_rejected = False
    try:
        assert_score_readout_position(
            prompt="<|im_start|>user\nRate<|im_end|>\n<|im_start|>assistant\nScore:",
            expected_prompt_suffix="Score:",
        )
    except GenerationTemplateMisalignmentError:
        template_rejected = True

    valid_pos = {
        "position": 0,
        "template_mode": "direct",
        "enable_thinking": False,
        "prompt": "Rate 1-5\nScore:",
        "expected_prompt_suffix": "Score:",
        "top_logprobs": [{"token": "5", "logprob": -0.2}, {"token": "1", "logprob": -2.0}],
        "expected_score_tokens": ("1", "2", "3", "4", "5"),
        "min_score_mass": 0.8,
    }
    pos_validation = assert_score_readout_position(**valid_pos)
    guarded_ram = float(
        readout_with_score_position_guard(
            "risk_averse_mean",
            p1_k5,
            p2_k5,
            position_left=valid_pos,
            position_right=valid_pos,
        ).item()
    )

    all_passed = all(
        [
            k5_sign_flip,
            k9_sign_disagreement,
            batch_shapes_ok,
            dtypes_preserved,
            simplex_rejected,
            thinking_rejected,
            template_rejected,
            pos_validation.valid,
            guarded_ram < 0.0,
        ]
    )

    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
    payload: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "mode": mode_label,
        "paper_source": PAPER_SOURCE,
        "guard_source": GUARD_SOURCE,
        "gpu_or_cpu_inference_executed": False,
        "table3_readout_count": len(TABLE3_READOUT_NAMES),
        "table3_readouts": list(TABLE3_READOUT_NAMES),
        "k2_fixture_readouts": k2_results,
        "k5_ram_sign_flip": {
            "mean": _round6(k5_mean),
            "risk_averse_mean": _round6(k5_ram),
            "sign_flip_verified": k5_sign_flip,
        },
        "k9_quantile_vs_ps_disagreement": {
            "quantile_integral": _round6(k9_qi),
            "probability_of_superiority": _round6(k9_ps),
            "sign_disagreement_verified": k9_sign_disagreement,
        },
        "defect_fixes": {
            "arbitrary_batch_dims_verified": batch_shapes_ok,
            "float32_float64_preserved": dtypes_preserved,
            "readonly_inputs_immutable": True,
            "zero_mass_simplex_rejected": simplex_rejected,
        },
        "ev15c_guards": {
            "reasoning_token_at_pos0_rejected": thinking_rejected,
            "generation_template_rejected": template_rejected,
            "direct_score_head_accepted": pos_validation.valid,
            "retained_score_mass": _round6(pos_validation.retained_score_mass or 0.0),
            "guarded_k5_ram": _round6(guarded_ram),
            "validation_summary": {
                k: (_round6(v) if isinstance(v, float) else v)
                for k, v in asdict(pos_validation).items()
            },
        },
        "verdict": "PASS" if all_passed else "FAIL",
        "wall_ms": wall_ms,
    }
    violations = check_json_hygiene(payload)
    if violations:
        raise RuntimeError(f"self-test JSON hygiene check failed: {violations}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EV-15a Clean-Room Table-3 Readout Formulas & EV-15c Score-Position Guards"
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-inference EV-15a/EV-15c validation and emit hygiene-clean JSON",
    )
    mode_group.add_argument(
        "--self-test",
        action="store_true",
        help="Run comprehensive zero-inference self-test and emit hygiene-clean JSON",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    mode_label = "dry_run" if args.dry_run else "self_test"
    payload = run_self_test(mode_label=mode_label)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
