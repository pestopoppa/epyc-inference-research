#!/usr/bin/env python3
"""Clean-room streaming LoopCatalystDetector & 4-metric reasoning quantization gate.

Implements `INF-80` `QUANT-LOOPCHK-AND-GATE-1` (zero-GPU host-Python post-processing
and inline streaming loop/catalyst/overthinking gate) combining:
  - `arXiv:2512.12895v3` (`S3C-04`): exact `(n=30, k=20)` verbatim-loop standard
    (forbidding `(10, 10)` in production gates due to ~45 pp benign math false positives),
    rolling-200 `p_top1 > 0.95` & `30-gram >= 3` early-onset catalyst tracker, and
    dual-temperature (`T=0.0` greedy + `T=0.6-0.8` serving) evaluation.
  - `microsoft/llm-looping` (`S4C-01`): EOS-skip probability discipline and
    `min_trace_frac = 0.05` right-tail truncation for cohort curve aggregation.
  - `arXiv:2606.00206v1` (`S2D-02`): `KLD_H80` (top-20% highest-entropy tokens KLD)
    and thinking-length inflation ratio `R_len <= 1.10` (`> 1.25` fail).
  - `arXiv:2611.37751v1` (`A-02` RTAQ) & `RikiyaT/lm_understand-logs` (`S4C-02` `p50c`):
    `</think>` termination rate, `accuracy_when_terminated`, `whitespace_tail_cut`,
    and `originally_finished` / `originally_cut` paired transition strata.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from scripts.benchmark import answer_scoring as _answer_scoring
except ImportError:
    try:
        import answer_scoring as _answer_scoring  # type: ignore[no-redef]
    except ImportError:
        _as_path = Path(__file__).resolve().with_name("answer_scoring.py")
        _as_spec = importlib.util.spec_from_file_location("answer_scoring", _as_path)
        if _as_spec is None or _as_spec.loader is None:
            raise ImportError(f"Unable to load sibling answer_scoring from {_as_path}")
        _answer_scoring = importlib.util.module_from_spec(_as_spec)
        _as_spec.loader.exec_module(_answer_scoring)

SCHEMA_VERSION = "epyc.quant_loopchk.v1"

DEFAULT_MAX_TOKENS = 8192
DEFAULT_NGRAM_N = 30
DEFAULT_HARD_LOOP_K = 20
DEFAULT_CATALYST_WINDOW = 200
DEFAULT_CATALYST_P_TOP1 = 0.95
DEFAULT_CATALYST_REPEAT_K = 3
DEFAULT_MIN_TRACE_FRAC = 0.05
DEFAULT_WHITESPACE_TAIL_CHARS = 400
DEFAULT_THINK_CLOSE_TAG = "</think>"

DEFAULT_EOS_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
        "<eos>",
        "<|eot_id|>",
        "<|end|>",
    }
)

# Representative hesitation/branching markers from S2D-02 (arXiv:2606.00206v1 Table 8)
DEFAULT_HESITATION_MARKERS: frozenset[str] = frozenset(
    {
        "wait",
        "but",
        "however",
        "alternatively",
        "maybe",
        "perhaps",
        "hmm",
        "hold",
        "verify",
        "recheck",
        "check",
        "actually",
        "wait,",
        "let's",
        "think",
        "double",
        "again",
        "instead",
        "unless",
        "sorry",
    }
)

TokenKey = int | str


@dataclass(frozen=True)
class GateThresholds:
    """Thresholds for the INF-80 4-metric reasoning quantization gate."""

    kld_max: float = 0.03
    kld_h80_ratio_warn: float = 4.0
    kld_h80_max: float | None = None
    r_len_pass: float = 1.10
    r_len_fail: float = 1.25
    think_close_drop_max_pp: float = 3.0
    hard_loop_rate_max: float = 0.02
    paired_ratio_max: float = 2.0
    ref_cutoff_futility_max: float = 0.20
    whitespace_tail_delta_max: float = 0.01
    min_trace_frac: float = DEFAULT_MIN_TRACE_FRAC
    # QUANT-LOOPCHK-QWER-ACC-1 (arXiv:2612.01177): <=3.5-bit arms need a reasoning-accuracy check.
    low_bit_bpw_threshold: float = 3.5
    accuracy_drop_flag_pp: float = 5.0
    accuracy_drop_fail_pp: float = 10.0


_ACCURACY_KEYS = ("correct", "passed", "is_correct", "score")


def _record_correctness(rec: dict[str, Any]) -> bool | None:
    """Return optional correctness label (`correct`/`passed`/`is_correct`/`score` in {0,1})."""
    for key in _ACCURACY_KEYS:
        if key not in rec:
            continue
        val = rec[key]
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and val in (0, 1):
            return bool(val)
    return None


def evaluate_reasoning_accuracy_guard(
    ref_records: Sequence[dict[str, Any]],
    cand_records: Sequence[dict[str, Any]],
    *,
    candidate_bpw: float | None = None,
    thresholds: GateThresholds | None = None,
    stratified: bool = False,
) -> dict[str, Any]:
    """Check legacy labeled accuracy or require the full paired deep-reasoning panel."""
    th = thresholds or GateThresholds()
    if stratified:
        return evaluate_stratified_reasoning_accuracy(ref_records, cand_records, thresholds=th)
    requires = candidate_bpw is not None and candidate_bpw <= th.low_bit_bpw_threshold

    cand_by_id = {
        str(r["id"]): r for r in cand_records if isinstance(r, dict) and r.get("id") is not None
    }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if cand_by_id and all(isinstance(r, dict) and r.get("id") is not None for r in ref_records):
        pairs = [(r, cand_by_id[str(r["id"])]) for r in ref_records if str(r["id"]) in cand_by_id]
    else:
        pairs = list(zip(ref_records, cand_records))

    ref_ok = 0
    cand_ok = 0
    n_scored = 0
    for r, c in pairs:
        rl = _record_correctness(r)
        cl = _record_correctness(c)
        if rl is None or cl is None:
            continue
        n_scored += 1
        ref_ok += int(rl)
        cand_ok += int(cl)

    ref_acc = 100.0 * ref_ok / n_scored if n_scored else None
    cand_acc = 100.0 * cand_ok / n_scored if n_scored else None
    drop = (ref_acc - cand_acc) if n_scored else None

    if requires and n_scored == 0:
        status, reason = "FAIL", "missing_reasoning_accuracy_check_for_low_bit_arm"
    elif n_scored > 0 and drop >= th.accuracy_drop_fail_pp:
        status, reason = "FAIL", "reasoning_accuracy_collapse_at_flat_length"
    elif n_scored > 0 and drop >= th.accuracy_drop_flag_pp:
        status, reason = "FLAG", "reasoning_accuracy_drop_flagged"
    elif n_scored > 0:
        status, reason = "PASS", "ok"
    else:
        status, reason = "NOT_CHECKED", "not_required_above_3_5_bpw"

    return {
        "status": status,
        "reason": reason,
        "candidate_bpw": candidate_bpw,
        "requires_accuracy_check": requires,
        "n_scored": n_scored,
        "ref_accuracy_pct": ref_acc,
        "cand_accuracy_pct": cand_acc,
        "accuracy_drop_pp": drop,
        "flag_pp": th.accuracy_drop_flag_pp,
        "fail_pp": th.accuracy_drop_fail_pp,
    }


def make_qwer_flat_length_collapse_fixture(
    n: int = 20, *, drop_pp: float = 22.5
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthetic QWER case: +3.1% tokens, 0 loops, 0 cut-offs, `drop_pp` accuracy collapse.

    `n` is raised to the smallest size at which `drop_pp` is exactly representable
    (n=20 -> 40 for 22.5 pp).
    """
    n_eff = max(1, int(n))
    while abs(round(drop_pp / 100.0 * n_eff) / n_eff * 100.0 - drop_pp) > 1e-9:
        n_eff += 1
        if n_eff > 10000:
            raise ValueError(f"cannot represent drop_pp={drop_pp}")
    flips = round(drop_pp / 100.0 * n_eff)
    ref_len, cand_len = 1000, 1031

    def _rec(i: int, tag: str, total: int, correct: bool) -> dict[str, Any]:
        body = " ".join(f"{tag}_{i}_{j}" for j in range(60))
        return {
            "id": f"q{i}",
            "text": f"<think>{body}</think> final_{tag}_{i}",
            "finish_reason": "stop",
            "think_tokens": total,
            "total_tokens": total + 10,
            "correct": correct,
        }

    ref = [_rec(i, "ref", ref_len, True) for i in range(n_eff)]
    cand = [_rec(i, "cand", cand_len, i >= flips) for i in range(n_eff)]
    return ref, cand


class LoopCatalystDetector:
    """Clean-room streaming `(n, k)` n-gram loop & rolling-window `p_top1` catalyst detector."""

    def __init__(
        self,
        *,
        ngram_n: int = DEFAULT_NGRAM_N,
        hard_loop_k: int = DEFAULT_HARD_LOOP_K,
        catalyst_window: int = DEFAULT_CATALYST_WINDOW,
        catalyst_p_top1: float = DEFAULT_CATALYST_P_TOP1,
        catalyst_repeat_k: int = DEFAULT_CATALYST_REPEAT_K,
        eos_tokens: Iterable[str] = DEFAULT_EOS_TOKENS,
        eos_token_ids: Iterable[int] = (),
    ) -> None:
        if ngram_n < 1:
            raise ValueError("ngram_n must be >= 1")
        if hard_loop_k < 2:
            raise ValueError("hard_loop_k must be >= 2")
        if catalyst_window < 1:
            raise ValueError("catalyst_window must be >= 1")
        if not 0.0 <= catalyst_p_top1 <= 1.0:
            raise ValueError("catalyst_p_top1 must be in [0, 1]")
        if catalyst_repeat_k < 2:
            raise ValueError("catalyst_repeat_k must be >= 2")

        self.ngram_n = int(ngram_n)
        self.hard_loop_k = int(hard_loop_k)
        self.catalyst_window = int(catalyst_window)
        self.catalyst_p_top1 = float(catalyst_p_top1)
        self.catalyst_repeat_k = int(catalyst_repeat_k)
        self.eos_tokens: frozenset[str] = frozenset(eos_tokens)
        self.eos_token_ids: frozenset[int] = frozenset(eos_token_ids)

        self._window: deque[TokenKey] = deque(maxlen=self.ngram_n)
        self._counts: dict[tuple[TokenKey, ...], int] = {}
        self._p_top1_buf: deque[float] = deque(maxlen=self.catalyst_window)
        self._p_top1_sum: float = 0.0
        self._p_updates: int = 0

        self.step: int = 0
        self.total_ngrams: int = 0
        self.max_ngram_count: int = 0
        self.hard_loop: bool = False
        self.hard_loop_step: int | None = None
        self.first_repeat3_step: int | None = None
        self.catalyst_onset_step: int | None = None
        self.eos_skipped_steps: int = 0
        self.max_rolling_p_top1: float | None = None
        self.p_top1_trace: list[float] = []
        self.rolling_p_top1_trace: list[float] = []

    def _is_eos_step(
        self, token: TokenKey, *, is_eos: bool, token_text: str | None
    ) -> bool:
        if is_eos:
            return True
        if isinstance(token, int) and token in self.eos_token_ids:
            return True
        if isinstance(token, str) and token in self.eos_tokens:
            return True
        if token_text is not None and token_text in self.eos_tokens:
            return True
        return False

    def update(
        self,
        token: TokenKey,
        p_top1: float | None = None,
        *,
        is_eos: bool = False,
        token_text: str | None = None,
    ) -> dict[str, Any]:
        """Ingest one generated token and optional `p_top1`, returning live telemetry."""
        self.step += 1
        self._window.append(token)
        if len(self._window) == self.ngram_n:
            gram = tuple(self._window)
            cnt = self._counts.get(gram, 0) + 1
            self._counts[gram] = cnt
            self.total_ngrams += 1
            if cnt > self.max_ngram_count:
                self.max_ngram_count = cnt
            if self.first_repeat3_step is None and cnt >= self.catalyst_repeat_k:
                self.first_repeat3_step = self.step
            if not self.hard_loop and cnt >= self.hard_loop_k:
                self.hard_loop = True
                self.hard_loop_step = self.step

        rolling_mean: float | None = None
        if self._is_eos_step(token, is_eos=is_eos, token_text=token_text):
            self.eos_skipped_steps += 1
        elif p_top1 is not None:
            p = min(1.0, max(0.0, float(p_top1)))
            if len(self._p_top1_buf) == self.catalyst_window:
                self._p_top1_sum -= self._p_top1_buf[0]
            self._p_top1_buf.append(p)
            self._p_top1_sum += p
            self._p_updates += 1
            if self._p_updates % 1024 == 0:
                self._p_top1_sum = math.fsum(self._p_top1_buf)
            rolling_mean = self._p_top1_sum / len(self._p_top1_buf)
            self.p_top1_trace.append(p)
            self.rolling_p_top1_trace.append(rolling_mean)
            if len(self._p_top1_buf) >= self.catalyst_window:
                if self.max_rolling_p_top1 is None or rolling_mean > self.max_rolling_p_top1:
                    self.max_rolling_p_top1 = rolling_mean

        if len(self._p_top1_buf) >= self.catalyst_window:
            cur_rolling = self._p_top1_sum / len(self._p_top1_buf)
            if (
                self.catalyst_onset_step is None
                and cur_rolling > self.catalyst_p_top1
                and self.max_ngram_count >= self.catalyst_repeat_k
            ):
                self.catalyst_onset_step = self.step

        unique_ratio = (
            len(self._counts) / self.total_ngrams if self.total_ngrams > 0 else 1.0
        )
        return {
            "step": self.step,
            "max_ngram_count": self.max_ngram_count,
            "unique_ngram_ratio": unique_ratio,
            "rolling_p_top1": rolling_mean,
            "catalyst_triggered": self.catalyst_onset_step is not None,
            "hard_loop": self.hard_loop,
        }

    def feed_completion_probabilities(
        self, entries: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """Stream a `llama-server` `completion_probabilities` sequence through the detector."""
        for idx, entry in enumerate(entries):
            dist, tok_key, tok_text, best_is_eos = extract_token_distribution(
                entry, eos_tokens=self.eos_tokens, eos_token_ids=self.eos_token_ids
            )
            token: TokenKey = tok_key if tok_key is not None else f"__pos_{idx}"
            p_top1 = max(dist.values()) if dist else extract_chosen_prob(entry)
            self.update(
                token,
                p_top1=p_top1,
                is_eos=best_is_eos,
                token_text=tok_text,
            )
        return self.summary()

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of detector state."""
        unique_ratio = (
            len(self._counts) / self.total_ngrams if self.total_ngrams > 0 else 1.0
        )
        mean_p = (
            math.fsum(self.p_top1_trace) / len(self.p_top1_trace)
            if self.p_top1_trace
            else None
        )
        final_rolling = (
            self.rolling_p_top1_trace[-1] if self.rolling_p_top1_trace else None
        )
        return {
            "ngram_n": self.ngram_n,
            "hard_loop_k": self.hard_loop_k,
            "standard_nk": (
                self.ngram_n == DEFAULT_NGRAM_N
                and self.hard_loop_k == DEFAULT_HARD_LOOP_K
            ),
            "catalyst_window": self.catalyst_window,
            "catalyst_p_top1_threshold": self.catalyst_p_top1,
            "catalyst_repeat_k": self.catalyst_repeat_k,
            "tokens_seen": self.step,
            "total_ngrams": self.total_ngrams,
            "unique_ngrams": len(self._counts),
            "unique_ngram_ratio": unique_ratio,
            "max_ngram_count": self.max_ngram_count,
            "hard_loop": self.hard_loop,
            "hard_loop_step": self.hard_loop_step,
            "first_repeat3_step": self.first_repeat3_step,
            "catalyst_triggered": self.catalyst_onset_step is not None,
            "catalyst_onset_step": self.catalyst_onset_step,
            "eos_skipped_steps": self.eos_skipped_steps,
            "mean_p_top1": mean_p,
            "final_rolling_p_top1": final_rolling,
            "max_rolling_p_top1": self.max_rolling_p_top1,
        }


# ---------------------------------------------------------------------------
# llama-server completion_probabilities & response payload parsing
# ---------------------------------------------------------------------------


def _prob_from_item(item: dict[str, Any]) -> float | None:
    if item.get("prob") is not None:
        return min(1.0, max(0.0, float(item["prob"])))
    if item.get("logprob") is not None:
        lp = float(item["logprob"])
        if math.isnan(lp):
            return None
        if lp >= 0.0:
            return 1.0
        return min(1.0, max(0.0, math.exp(lp)))
    return None


def _item_token_text(item: dict[str, Any]) -> str | None:
    if "token" in item and item["token"] is not None:
        return str(item["token"])
    if "tok_str" in item and item["tok_str"] is not None:
        return str(item["tok_str"])
    if "content" in item and isinstance(item["content"], str):
        return item["content"]
    return None


def _item_token_key(item: dict[str, Any], *, prefer_text: bool = False) -> TokenKey | None:
    if not prefer_text and item.get("id") is not None:
        return int(item["id"])
    text = _item_token_text(item)
    if text is not None:
        return text
    if item.get("id") is not None:
        return int(item["id"])
    return None


def extract_chosen_prob(entry: dict[str, Any]) -> float | None:
    """Extract chosen-token probability from a single `completion_probabilities` entry."""
    direct = _prob_from_item(entry)
    if direct is not None:
        return direct
    chosen_key = _item_token_key(entry)
    top_list = (
        entry.get("top_probs")
        or entry.get("top_logprobs")
        or entry.get("probs")
        or []
    )
    if isinstance(top_list, list):
        for item in top_list:
            if not isinstance(item, dict):
                continue
            if chosen_key is not None and _item_token_key(item) == chosen_key:
                p = _prob_from_item(item)
                if p is not None:
                    return p
    return None


def extract_token_distribution(
    entry: dict[str, Any],
    *,
    prefer_text: bool = False,
    eos_tokens: Iterable[str] = DEFAULT_EOS_TOKENS,
    eos_token_ids: Iterable[int] = (),
) -> tuple[dict[TokenKey, float], TokenKey | None, str | None, bool]:
    """Extract `(top_k_probs, chosen_key, chosen_text, best_is_eos)` from one step entry."""
    eos_str_set = eos_tokens if isinstance(eos_tokens, frozenset) else frozenset(eos_tokens)
    eos_id_set = eos_token_ids if isinstance(eos_token_ids, frozenset) else frozenset(eos_token_ids)

    chosen_key = _item_token_key(entry, prefer_text=prefer_text)
    chosen_text = _item_token_text(entry)

    dist: dict[TokenKey, float] = {}
    best_prob = -1.0
    best_key: TokenKey | None = None
    best_text: str | None = None

    top_list = (
        entry.get("top_probs")
        or entry.get("top_logprobs")
        or entry.get("probs")
    )
    if isinstance(top_list, list) and top_list:
        for item in top_list:
            if not isinstance(item, dict):
                continue
            p = _prob_from_item(item)
            k = _item_token_key(item, prefer_text=prefer_text)
            if p is None or k is None:
                continue
            # Keep max if duplicate key appears in malformed input.
            if k not in dist or p > dist[k]:
                dist[k] = p
            if p > best_prob:
                best_prob = p
                best_key = k
                best_text = _item_token_text(item)
    else:
        p = _prob_from_item(entry)
        if p is not None and chosen_key is not None:
            dist[chosen_key] = p
            best_prob = p
            best_key = chosen_key
            best_text = chosen_text

    # Per plot_root_visit_probs.py:148-150: omit step when greedy next token is EOS.
    best_is_eos = False
    if best_text is not None and best_text in eos_str_set:
        best_is_eos = True
    elif isinstance(best_key, int) and best_key in eos_id_set:
        best_is_eos = True
    elif isinstance(best_key, str) and best_key in eos_str_set:
        best_is_eos = True

    return dist, chosen_key, chosen_text, best_is_eos


def extract_completion_probabilities(
    payload: dict[str, Any] | Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Locate per-token probability entries inside a `llama-server` or OpenAI payload."""
    if isinstance(payload, list):
        return [e for e in payload if isinstance(e, dict)], "list"
    if not isinstance(payload, dict):
        return [], None

    # Allow wrapper records with nested raw response object.
    if isinstance(payload.get("response"), dict):
        nested, src = extract_completion_probabilities(payload["response"])
        if nested:
            return nested, f"response.{src}"

    cp = payload.get("completion_probabilities")
    if isinstance(cp, list):
        return [e for e in cp if isinstance(e, dict)], "completion_probabilities"

    verbose = payload.get("__verbose")
    if isinstance(verbose, dict) and isinstance(verbose.get("completion_probabilities"), list):
        return (
            [e for e in verbose["completion_probabilities"] if isinstance(e, dict)],
            "__verbose.completion_probabilities",
        )

    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        logprobs = choices[0].get("logprobs")
        if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list):
            return (
                [e for e in logprobs["content"] if isinstance(e, dict)],
                "choices[0].logprobs.content",
            )

    probs = payload.get("probs")
    if isinstance(probs, list):
        return [e for e in probs if isinstance(e, dict)], "probs"

    return [], None


def extract_response_text(payload: dict[str, Any]) -> str:
    """Extract full completion text (including reasoning content if split) from payload."""
    if (
        isinstance(payload.get("response"), dict)
        and "text" not in payload
        and "completion" not in payload
        and "content" not in payload
    ):
        return extract_response_text(payload["response"])
    if isinstance(payload.get("text"), str):
        return payload["text"]
    if isinstance(payload.get("completion"), str):
        return payload["completion"]
    if isinstance(payload.get("content"), str):
        return payload["content"]
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            reasoning = msg.get("reasoning_content")
            content = msg.get("content") or ""
            if isinstance(reasoning, str) and reasoning:
                if DEFAULT_THINK_CLOSE_TAG in reasoning or DEFAULT_THINK_CLOSE_TAG in content:
                    return reasoning + content
                return f"<think>{reasoning}</think>{content}"
            if isinstance(content, str):
                return content
        if isinstance(choices[0].get("text"), str):
            return choices[0]["text"]
    entries, _ = extract_completion_probabilities(payload)
    if entries:
        pieces = [t for e in entries if (t := _item_token_text(e)) is not None]
        if pieces:
            return "".join(pieces)
    return ""


def extract_cut_off(payload: dict[str, Any]) -> bool:
    """Determine whether generation hit the token cap (`finish_reason == 'length'` or `stop_type == 'limit'`)."""
    if isinstance(payload.get("cut_off"), bool):
        return payload["cut_off"]
    for key in ("stop_reason", "finish_reason"):
        reason = payload.get(key)
        if isinstance(reason, str) and reason.lower() in ("length", "max_tokens", "limit"):
            return True
    if payload.get("stop_type") == "limit" or payload.get("stopped_limit") is True:
        return True
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        for key in ("stop_reason", "finish_reason"):
            reason = choices[0].get(key)
            if isinstance(reason, str) and reason.lower() in ("length", "max_tokens", "limit"):
                return True
    if isinstance(payload.get("response"), dict):
        return extract_cut_off(payload["response"])
    return False


def is_whitespace_tail_cut(
    text: str, cut_off: bool, *, tail_chars: int = DEFAULT_WHITESPACE_TAIL_CHARS
) -> bool:
    """Detect `S4C-02` `p50c` whitespace-degeneration truncation (`len >= 400` blank tail)."""
    return bool(cut_off and len(text) >= tail_chars and not text[-tail_chars:].strip())


def count_think_tokens(
    entries: Sequence[dict[str, Any]],
    text: str,
    *,
    tokens: Sequence[TokenKey] | None = None,
    explicit_think_tokens: int | None = None,
    explicit_total_tokens: int | None = None,
    think_close_tag: str = DEFAULT_THINK_CLOSE_TAG,
) -> tuple[int, int, bool]:
    """Return `(think_tokens, total_tokens, think_closed)` for a completion trace."""
    total_tokens = (
        int(explicit_total_tokens)
        if explicit_total_tokens is not None
        else (
            len(entries)
            if entries
            else (
                len(tokens)
                if tokens is not None
                else len(re.findall(r"\w+|[^\w\s]", text))
            )
        )
    )

    # Check exact token stream when token strings are available in completion_probabilities.
    if entries:
        acc_parts: list[str] = []
        any_text = False
        tail_window = max(4, len(think_close_tag))
        for i, entry in enumerate(entries, start=1):
            piece = _item_token_text(entry)
            if piece is not None:
                any_text = True
                acc_parts.append(piece)
                if think_close_tag in "".join(acc_parts[-tail_window:]):
                    think_tok = explicit_think_tokens if explicit_think_tokens is not None else i
                    return int(think_tok), total_tokens, True
        if any_text:
            full_stream = "".join(acc_parts)
            if think_close_tag in full_stream:
                idx = full_stream.index(think_close_tag) + len(think_close_tag)
                running = 0
                for i, part in enumerate(acc_parts, start=1):
                    running += len(part)
                    if running >= idx:
                        think_tok = explicit_think_tokens if explicit_think_tokens is not None else i
                        return int(think_tok), total_tokens, True

    think_closed = think_close_tag in text
    if explicit_think_tokens is not None:
        return int(explicit_think_tokens), total_tokens, think_closed

    if think_closed:
        prefix = text[: text.index(think_close_tag) + len(think_close_tag)]
        if total_tokens > 0 and len(text) > 0:
            if entries or tokens is not None:
                est = max(1, int(round(total_tokens * (len(prefix) / len(text)))))
                return min(total_tokens, est), total_tokens, True
            return len(re.findall(r"\w+|[^\w\s]", prefix)), total_tokens, True
        return 0, total_tokens, True

    return total_tokens, total_tokens, False


# ---------------------------------------------------------------------------
# KLD_H80 (top-20% highest-entropy tokens KLD) & distribution math
# ---------------------------------------------------------------------------


def _normalize_if_over_one(dist: dict[TokenKey, float]) -> dict[TokenKey, float]:
    total = math.fsum(dist.values())
    if total > 1.0:
        return {k: v / total for k, v in dist.items()}
    return dist


def shannon_entropy_nats(dist: dict[TokenKey, float]) -> float:
    """Compute Shannon entropy H(P) in nats (including residual tail bucket if truncated)."""
    if not dist:
        return 0.0
    clean = _normalize_if_over_one(dist)
    h = 0.0
    listed = 0.0
    for p in clean.values():
        if p > 0.0:
            listed += p
            h -= p * math.log(p)
    tail = max(0.0, 1.0 - listed)
    if tail > 1e-12:
        h -= tail * math.log(tail)
    return max(0.0, h)


def _fill_topk_tail(
    dist: dict[TokenKey, float], union_keys: set[TokenKey], eps: float
) -> tuple[dict[TokenKey, float], float]:
    """Impute missing union-set mass from a truncated top-k tail (kpf18_gate.py convention)."""
    clean = _normalize_if_over_one(dist)
    listed = math.fsum(clean.values())
    tail = max(0.0, 1.0 - listed)
    missing = [k for k in union_keys if k not in clean]
    if missing and tail > 1e-12:
        kth = min(clean.values()) if clean else 0.0
        per = min(kth, tail / len(missing))
    else:
        per = 0.0
    filled = {k: clean.get(k, per) for k in union_keys}
    rest = max(0.0, 1.0 - math.fsum(filled.values()))
    if rest < eps:
        rest = 0.0
    return filled, rest


def token_kld_nats(
    p_dist: dict[TokenKey, float],
    q_dist: dict[TokenKey, float],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute KL(P || Q) in nats over exact full distributions or truncated top-k distributions."""
    if not p_dist or not q_dist:
        return 0.0
    union = set(p_dist) | set(q_dist)
    pv, pr = _fill_topk_tail(p_dist, union, eps)
    qv, qr = _fill_topk_tail(q_dist, union, eps)

    kl = 0.0
    for k in union:
        p = pv[k]
        if p > 0.0:
            q = max(qv[k], eps)
            kl += p * math.log(p / q)
    if pr > 0.0:
        kl += pr * math.log(pr / max(qr, eps))
    return max(0.0, kl)


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile matching numpy.quantile(..., method='linear')."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _rankdata(values: Sequence[float]) -> list[float]:
    """Assign 1-based average ranks with tie handling for Spearman correlation."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _rankdata(xs)
    ry = _rankdata(ys)
    mx = math.fsum(rx) / len(rx)
    my = math.fsum(ry) / len(ry)
    cov = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.fsum((a - mx) ** 2 for a in rx)
    vy = math.fsum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    if denom <= 0.0:
        return None
    return max(-1.0, min(1.0, cov / denom))


def _entry_has_hesitation(
    entry: dict[str, Any], markers: frozenset[str], top_k: int = 20
) -> tuple[bool, bool]:
    """Return `(has_text_tokens, contains_hesitation_marker)` over top-k entries."""
    top_list = (
        entry.get("top_probs")
        or entry.get("top_logprobs")
        or entry.get("probs")
        or []
    )
    if not isinstance(top_list, list) or not top_list:
        txt = _item_token_text(entry)
        if txt is None:
            return False, False
        norm = txt.strip().lower()
        return True, norm in markers
    has_text = False
    for item in top_list[:top_k]:
        if not isinstance(item, dict):
            continue
        txt = _item_token_text(item)
        if txt is not None:
            has_text = True
            if txt.strip().lower() in markers:
                return True, True
    return has_text, False


def _entries_have_ids(entries: Sequence[dict[str, Any]]) -> bool:
    for entry in entries:
        top_list = (
            entry.get("top_probs")
            or entry.get("top_logprobs")
            or entry.get("probs")
            or []
        )
        if isinstance(top_list, list) and top_list:
            return any(isinstance(t, dict) and t.get("id") is not None for t in top_list)
        if entry.get("id") is not None:
            return True
    return False


def compute_kld_h80(
    ref_entries: Sequence[dict[str, Any]],
    cand_entries: Sequence[dict[str, Any]],
    *,
    quantile: float = 0.80,
    eps: float = 1e-12,
    hesitation_markers: Iterable[str] = DEFAULT_HESITATION_MARKERS,
) -> dict[str, Any]:
    """Compute overall KLD and `KLD_H80` (top-20% highest ref-entropy tokens KLD).

    Accepts aligned teacher-forced `completion_probabilities` entries from reference
    (BF16/Q8_0) and candidate (quantized) `llama-server` runs.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly in (0, 1)")
    n_ref = len(ref_entries)
    n_cand = len(cand_entries)
    n_pairs = min(n_ref, n_cand)
    if n_pairs == 0:
        return {
            "measured": False,
            "quantile": quantile,
            "n_ref": n_ref,
            "n_cand": n_cand,
            "n_aligned": 0,
            "n_h80": 0,
            "h80_frac": 0.0,
            "length_mismatch": n_ref != n_cand,
            "kld_overall": None,
            "kld_h80": None,
            "kld_low80": None,
            "kld_h80_ratio": None,
            "h80_threshold_nats": None,
            "mean_entropy_nats": None,
            "entropy_kld_spearman": None,
            "hesitation_top20_rate_h80_ref": None,
            "hesitation_top20_rate_h80_cand": None,
        }

    prefer_text = not (_entries_have_ids(ref_entries) and _entries_have_ids(cand_entries))
    markers = (
        hesitation_markers
        if isinstance(hesitation_markers, frozenset)
        else frozenset(m.strip().lower() for m in hesitation_markers)
    )

    entropies: list[float] = []
    kls: list[float] = []
    aligned_indices: list[int] = []
    for idx in range(n_pairs):
        p_dist, _, _, _ = extract_token_distribution(ref_entries[idx], prefer_text=prefer_text)
        q_dist, _, _, _ = extract_token_distribution(cand_entries[idx], prefer_text=prefer_text)
        if not p_dist or not q_dist:
            continue
        entropies.append(shannon_entropy_nats(p_dist))
        kls.append(token_kld_nats(p_dist, q_dist, eps=eps))
        aligned_indices.append(idx)

    if not entropies:
        return {
            "measured": False,
            "quantile": quantile,
            "n_ref": n_ref,
            "n_cand": n_cand,
            "n_aligned": 0,
            "n_h80": 0,
            "h80_frac": 0.0,
            "length_mismatch": n_ref != n_cand,
            "kld_overall": None,
            "kld_h80": None,
            "kld_low80": None,
            "kld_h80_ratio": None,
            "h80_threshold_nats": None,
            "mean_entropy_nats": None,
            "entropy_kld_spearman": None,
            "hesitation_top20_rate_h80_ref": None,
            "hesitation_top20_rate_h80_cand": None,
        }

    h80_thresh = _quantile(entropies, quantile)
    h80_pos = [i for i, h in enumerate(entropies) if h >= h80_thresh]
    low80_pos = [i for i, h in enumerate(entropies) if h < h80_thresh]

    kld_overall = math.fsum(kls) / len(kls)
    kld_h80 = math.fsum(kls[i] for i in h80_pos) / len(h80_pos)
    kld_low80 = (
        math.fsum(kls[i] for i in low80_pos) / len(low80_pos) if low80_pos else None
    )
    if kld_overall > 0.0:
        kld_ratio: float | None = kld_h80 / kld_overall
    elif kld_h80 == 0.0:
        kld_ratio = 0.0
    else:
        kld_ratio = None

    ref_hes_hits = 0
    ref_hes_n = 0
    cand_hes_hits = 0
    cand_hes_n = 0
    for pos in h80_pos:
        orig_idx = aligned_indices[pos]
        has_r, hit_r = _entry_has_hesitation(ref_entries[orig_idx], markers)
        if has_r:
            ref_hes_n += 1
            if hit_r:
                ref_hes_hits += 1
        has_c, hit_c = _entry_has_hesitation(cand_entries[orig_idx], markers)
        if has_c:
            cand_hes_n += 1
            if hit_c:
                cand_hes_hits += 1

    return {
        "measured": True,
        "quantile": quantile,
        "n_ref": n_ref,
        "n_cand": n_cand,
        "n_aligned": len(entropies),
        "n_h80": len(h80_pos),
        "h80_frac": len(h80_pos) / len(entropies),
        "length_mismatch": n_ref != n_cand,
        "kld_overall": kld_overall,
        "kld_h80": kld_h80,
        "kld_low80": kld_low80,
        "kld_h80_ratio": kld_ratio,
        "h80_threshold_nats": h80_thresh,
        "mean_entropy_nats": math.fsum(entropies) / len(entropies),
        "entropy_kld_spearman": _spearman_rho(entropies, kls),
        "hesitation_top20_rate_h80_ref": (
            ref_hes_hits / ref_hes_n if ref_hes_n > 0 else None
        ),
        "hesitation_top20_rate_h80_cand": (
            cand_hes_hits / cand_hes_n if cand_hes_n > 0 else None
        ),
    }


def compute_cohort_kld_h80(
    paired_payloads: Sequence[tuple[dict[str, Any] | list[dict[str, Any]], dict[str, Any] | list[dict[str, Any]]]],
    *,
    quantile: float = 0.80,
    eps: float = 1e-12,
    hesitation_markers: Iterable[str] = DEFAULT_HESITATION_MARKERS,
) -> dict[str, Any]:
    """Pool aligned `completion_probabilities` across paired traces and compute cohort `KLD_H80`."""
    pooled_ref: list[dict[str, Any]] = []
    pooled_cand: list[dict[str, Any]] = []
    per_pair_aligned: list[int] = []
    for ref_obj, cand_obj in paired_payloads:
        ref_entries, _ = extract_completion_probabilities(ref_obj)
        cand_entries, _ = extract_completion_probabilities(cand_obj)
        n = min(len(ref_entries), len(cand_entries))
        per_pair_aligned.append(n)
        pooled_ref.extend(ref_entries[:n])
        pooled_cand.extend(cand_entries[:n])
    res = compute_kld_h80(
        pooled_ref,
        pooled_cand,
        quantile=quantile,
        eps=eps,
        hesitation_markers=hesitation_markers,
    )
    res["n_pairs"] = len(paired_payloads)
    res["per_pair_aligned"] = per_pair_aligned
    return res


# ---------------------------------------------------------------------------
# min_trace_frac = 0.05 safe cohort curve aggregation (S4C-01 plot discipline)
# ---------------------------------------------------------------------------


def aggregate_catalyst_curves(
    traces: Sequence[Sequence[float]],
    *,
    min_trace_frac: float = DEFAULT_MIN_TRACE_FRAC,
) -> dict[str, Any]:
    """Aggregate per-step probability trajectories with right-tail truncation.

    Drops any step where fewer than `ceil(min_trace_frac * n_traces)` traces remain
    active so 1-2 outlier runaway traces cannot dominate the plot tail
    (`microsoft/llm-looping` `plotting/plot_root_visit_probs.py:215-234`).
    """
    if not 0.0 <= min_trace_frac <= 1.0:
        raise ValueError("min_trace_frac must be in [0, 1]")

    nonempty = [list(seq) for seq in traces if len(seq) > 0]
    n_total = len(traces)
    if not nonempty:
        return {
            "min_trace_frac": min_trace_frac,
            "n_traces_input": n_total,
            "n_traces": 0,
            "min_count": 0,
            "max_raw_steps": 0,
            "plotted_steps": 0,
            "truncated_tail_steps": 0,
            "steps": [],
            "mean": [],
            "median": [],
            "p25": [],
            "p75": [],
            "counts": [],
            "active_frac": [],
        }

    n_traces = len(nonempty)
    min_count = (
        1
        if min_trace_frac == 0.0
        else min(n_traces, max(1, math.ceil(min_trace_frac * n_traces - 1e-12)))
    )
    max_len = max(len(seq) for seq in nonempty)

    steps: list[int] = []
    means: list[float] = []
    medians: list[float] = []
    p25s: list[float] = []
    p75s: list[float] = []
    counts: list[int] = []
    active_fracs: list[float] = []

    for i in range(max_len):
        vals = [seq[i] for seq in nonempty if len(seq) > i]
        if len(vals) < min_count:
            break
        steps.append(i + 1)
        means.append(math.fsum(vals) / len(vals))
        medians.append(_quantile(vals, 0.50))
        p25s.append(_quantile(vals, 0.25))
        p75s.append(_quantile(vals, 0.75))
        counts.append(len(vals))
        active_fracs.append(len(vals) / n_traces)

    return {
        "min_trace_frac": min_trace_frac,
        "n_traces_input": n_total,
        "n_traces": n_traces,
        "min_count": min_count,
        "max_raw_steps": max_len,
        "plotted_steps": len(steps),
        "truncated_tail_steps": max_len - len(steps),
        "steps": steps,
        "mean": means,
        "median": medians,
        "p25": p25s,
        "p75": p75s,
        "counts": counts,
        "active_frac": active_fracs,
    }


# ---------------------------------------------------------------------------
# Per-trace analysis, single-T arm scoring & dual-T 4-metric quant gate
# ---------------------------------------------------------------------------


def analyze_trace(
    payload: dict[str, Any],
    *,
    prompt_id: str | None = None,
    difficulty: str | None = None,
    wrong: bool | None = None,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    catalyst_window: int = DEFAULT_CATALYST_WINDOW,
    catalyst_p_top1: float = DEFAULT_CATALYST_P_TOP1,
    catalyst_repeat_k: int = DEFAULT_CATALYST_REPEAT_K,
    eos_tokens: Iterable[str] = DEFAULT_EOS_TOKENS,
    eos_token_ids: Iterable[int] = (),
    think_close_tag: str = DEFAULT_THINK_CLOSE_TAG,
    whitespace_tail_chars: int = DEFAULT_WHITESPACE_TAIL_CHARS,
) -> dict[str, Any]:
    """Analyze a single `llama-server` response or capture record."""
    pid = prompt_id if prompt_id is not None else payload.get("id")
    diff = difficulty if difficulty is not None else payload.get("difficulty")
    wrong_val = wrong if wrong is not None else payload.get("wrong")
    if wrong_val is not None and not isinstance(wrong_val, bool):
        raise ValueError(f"prompt {pid!r}: wrong must be bool or None, got {type(wrong_val).__name__}")

    entries, prob_source = extract_completion_probabilities(payload)
    text = extract_response_text(payload)
    cut_off = extract_cut_off(payload)

    raw_tokens = payload.get("tokens")
    if raw_tokens is None and isinstance(payload.get("response"), dict):
        raw_tokens = payload["response"].get("tokens")

    detector = LoopCatalystDetector(
        ngram_n=ngram_n,
        hard_loop_k=hard_loop_k,
        catalyst_window=catalyst_window,
        catalyst_p_top1=catalyst_p_top1,
        catalyst_repeat_k=catalyst_repeat_k,
        eos_tokens=eos_tokens,
        eos_token_ids=eos_token_ids,
    )

    token_source: str
    if entries:
        detector.feed_completion_probabilities(entries)
        token_source = prob_source or "completion_probabilities"
    elif isinstance(raw_tokens, list) and raw_tokens:
        for tok in raw_tokens:
            detector.update(tok)
        token_source = "tokens"
    else:
        for tok in re.findall(r"\w+|[^\w\s]", text):
            detector.update(tok)
        token_source = "text_fallback"

    explicit_think = payload.get("think_tokens")
    explicit_total = payload.get("total_tokens") or payload.get("completion_tokens")
    think_tokens, total_tokens, think_closed = count_think_tokens(
        entries,
        text,
        tokens=raw_tokens if isinstance(raw_tokens, list) else None,
        explicit_think_tokens=explicit_think,
        explicit_total_tokens=explicit_total,
        think_close_tag=think_close_tag,
    )
    ws_tail_cut = is_whitespace_tail_cut(text, cut_off, tail_chars=whitespace_tail_chars)
    det_summary = detector.summary()

    return {
        "id": pid,
        "difficulty": diff,
        "token_source": token_source,
        "wrong": wrong_val,
        "hard_loop": det_summary["hard_loop"],
        "hard_loop_step": det_summary["hard_loop_step"],
        "catalyst_triggered": det_summary["catalyst_triggered"],
        "catalyst_onset_step": det_summary["catalyst_onset_step"],
        "first_repeat3_step": det_summary["first_repeat3_step"],
        "max_ngram_count": det_summary["max_ngram_count"],
        "unique_ngram_ratio": det_summary["unique_ngram_ratio"],
        "cut_off": cut_off,
        "whitespace_tail_cut": ws_tail_cut,
        "think_closed": think_closed,
        "think_tokens": think_tokens,
        "total_tokens": total_tokens,
        "eos_skipped_steps": det_summary["eos_skipped_steps"],
        "detector": det_summary,
        "p_top1_trace": detector.p_top1_trace,
        "rolling_p_top1_trace": detector.rolling_p_top1_trace,
    }


def _summarize_arm(
    analyzed: Sequence[dict[str, Any]], *, min_trace_frac: float
) -> dict[str, Any]:
    n = len(analyzed)
    hard_loops = sum(1 for r in analyzed if r["hard_loop"])
    catalysts = sum(1 for r in analyzed if r["catalyst_triggered"])
    cut_offs = sum(1 for r in analyzed if r["cut_off"])
    ws_cuts = sum(1 for r in analyzed if r["whitespace_tail_cut"])
    think_closed = sum(1 for r in analyzed if r["think_closed"])

    mean_think = math.fsum(r["think_tokens"] for r in analyzed) / n if n else 0.0
    mean_total = math.fsum(r["total_tokens"] for r in analyzed) / n if n else 0.0

    reviewed = [r for r in analyzed if r["wrong"] is not None]
    wrong_count = sum(1 for r in reviewed if r["wrong"]) if reviewed else None
    accuracy = (
        (len(reviewed) - wrong_count) / len(reviewed)
        if reviewed and wrong_count is not None
        else None
    )
    terminated_reviewed = [
        r for r in reviewed if (not r["cut_off"]) and r["think_closed"]
    ]
    acc_when_term = (
        sum(1 for r in terminated_reviewed if not r["wrong"]) / len(terminated_reviewed)
        if terminated_reviewed
        else None
    )

    # Difficulty strata breakdown (e.g., hard vs easy per S3C-04 §4.2)
    strata: dict[str, dict[str, Any]] = {}
    diff_buckets: dict[str, list[dict[str, Any]]] = {}
    for r in analyzed:
        d = r.get("difficulty")
        if d is not None:
            diff_buckets.setdefault(str(d), []).append(r)
    for d_name, items in sorted(diff_buckets.items()):
        m = len(items)
        strata[d_name] = {
            "n": m,
            "hard_loop_count": sum(1 for r in items if r["hard_loop"]),
            "hard_loop_rate": sum(1 for r in items if r["hard_loop"]) / m,
            "catalyst_onset_count": sum(1 for r in items if r["catalyst_triggered"]),
            "catalyst_onset_rate": sum(1 for r in items if r["catalyst_triggered"]) / m,
            "cut_off_count": sum(1 for r in items if r["cut_off"]),
            "cut_off_rate": sum(1 for r in items if r["cut_off"]) / m,
            "think_closed_rate": sum(1 for r in items if r["think_closed"]) / m,
            "mean_think_tokens": math.fsum(r["think_tokens"] for r in items) / m,
        }

    p_top1_curve = aggregate_catalyst_curves(
        [r["p_top1_trace"] for r in analyzed], min_trace_frac=min_trace_frac
    )
    rolling_curve = aggregate_catalyst_curves(
        [r["rolling_p_top1_trace"] for r in analyzed], min_trace_frac=min_trace_frac
    )

    labels = [
        {k: v for k, v in r.items() if k not in ("p_top1_trace", "rolling_p_top1_trace")}
        for r in analyzed
    ]
    return {
        "n_prompts": n,
        "hard_loop_count": hard_loops,
        "hard_loop_rate": hard_loops / n if n else 0.0,
        "catalyst_onset_count": catalysts,
        "catalyst_onset_rate": catalysts / n if n else 0.0,
        "cut_off_count": cut_offs,
        "cut_off_rate": cut_offs / n if n else 0.0,
        "whitespace_tail_cut_count": ws_cuts,
        "whitespace_tail_cut_rate": ws_cuts / n if n else 0.0,
        "think_closed_count": think_closed,
        "think_closed_rate": think_closed / n if n else 0.0,
        "mean_think_tokens": mean_think,
        "mean_total_tokens": mean_total,
        "n_reviewed": len(reviewed),
        "wrong_count": wrong_count,
        "accuracy": accuracy,
        "accuracy_when_terminated": acc_when_term,
        "difficulty_strata": strata,
        "plots": {
            "p_top1_curve": p_top1_curve,
            "rolling_p_top1_curve": rolling_curve,
        },
        "labels": labels,
    }


def _transition_strata(
    ref_by_id: dict[str, dict[str, Any]], cand_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compute `S4C-02` (`p50c`) `originally_finished` and `originally_cut` paired strata."""
    orig_fin_ids = [pid for pid, r in ref_by_id.items() if not r["cut_off"]]
    orig_cut_ids = [pid for pid, r in ref_by_id.items() if r["cut_off"]]

    def _bucket(pids: list[str]) -> dict[str, Any]:
        n = len(pids)
        cand_finished = sum(1 for pid in pids if not cand_by_id[pid]["cut_off"])
        cand_cut = n - cand_finished
        rescues = 0
        losses = 0
        paired_reviewed = 0
        for pid in pids:
            rw = ref_by_id[pid]["wrong"]
            cw = cand_by_id[pid]["wrong"]
            if rw is not None and cw is not None:
                paired_reviewed += 1
                if rw and not cw:
                    rescues += 1
                elif (not rw) and cw:
                    losses += 1
        return {
            "n": n,
            "cand_finished": cand_finished,
            "cand_cut_off": cand_cut,
            "cand_finished_rate": cand_finished / n if n else None,
            "paired_reviewed": paired_reviewed,
            "rescues": rescues if paired_reviewed > 0 else None,
            "losses": losses if paired_reviewed > 0 else None,
        }

    return {
        "originally_finished": _bucket(orig_fin_ids),
        "originally_cut": _bucket(orig_cut_ids),
    }


def _validate_and_pair_records(
    ref_records: Sequence[dict[str, Any]],
    cand_records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    if not ref_records or not cand_records:
        raise ValueError("reference and candidate record lists must be non-empty")

    def _ids(recs: Sequence[dict[str, Any]], arm: str) -> list[str]:
        out: list[str] = []
        for idx, r in enumerate(recs):
            pid = r.get("id")
            if pid is None or str(pid) == "":
                raise ValueError(f"{arm}[{idx}]: missing prompt id")
            out.append(str(pid))
        if len(out) != len(set(out)):
            raise ValueError(f"{arm}: duplicate prompt ids")
        return out

    ref_ids = _ids(ref_records, "reference")
    cand_ids = _ids(cand_records, "candidate")
    if set(ref_ids) != set(cand_ids):
        raise ValueError("reference/candidate prompt coverage mismatch")

    ref_map = {str(r["id"]): r for r in ref_records}
    cand_map = {str(r["id"]): r for r in cand_records}
    return [ref_map[pid] for pid in ref_ids], [cand_map[pid] for pid in ref_ids], ref_ids


def evaluate_arm_pair(
    ref_records: Sequence[dict[str, Any]],
    cand_records: Sequence[dict[str, Any]],
    *,
    temperature: float | None = None,
    thresholds: GateThresholds | None = None,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    catalyst_window: int = DEFAULT_CATALYST_WINDOW,
    catalyst_p_top1: float = DEFAULT_CATALYST_P_TOP1,
    catalyst_repeat_k: int = DEFAULT_CATALYST_REPEAT_K,
    eos_tokens: Iterable[str] = DEFAULT_EOS_TOKENS,
    eos_token_ids: Iterable[int] = (),
    think_close_tag: str = DEFAULT_THINK_CLOSE_TAG,
    whitespace_tail_chars: int = DEFAULT_WHITESPACE_TAIL_CHARS,
    external_kld: float | None = None,
    teacher_forced_pairs: Sequence[tuple[dict[str, Any] | list[dict[str, Any]], dict[str, Any] | list[dict[str, Any]]]] | None = None,
    records_are_teacher_forced: bool = False,
    allow_nonstandard_nk: bool = False,
    candidate_bpw: float | None = None,
) -> dict[str, Any]:
    """Evaluate a paired `(reference, candidate)` cohort against the 4-metric quant gate."""
    if not allow_nonstandard_nk and (ngram_n != DEFAULT_NGRAM_N or hard_loop_k != DEFAULT_HARD_LOOP_K):
        raise ValueError(
            f"Non-standard (n={ngram_n}, k={hard_loop_k}) forbidden in gate mode; "
            f"use (n=30, k=20) or pass allow_nonstandard_nk=True for diagnostic fixtures."
        )

    th = thresholds or GateThresholds()
    ref_ordered, cand_ordered, prompt_ids = _validate_and_pair_records(ref_records, cand_records)

    ref_analyzed = [
        analyze_trace(
            r,
            ngram_n=ngram_n,
            hard_loop_k=hard_loop_k,
            catalyst_window=catalyst_window,
            catalyst_p_top1=catalyst_p_top1,
            catalyst_repeat_k=catalyst_repeat_k,
            eos_tokens=eos_tokens,
            eos_token_ids=eos_token_ids,
            think_close_tag=think_close_tag,
            whitespace_tail_chars=whitespace_tail_chars,
        )
        for r in ref_ordered
    ]
    cand_analyzed = [
        analyze_trace(
            r,
            ngram_n=ngram_n,
            hard_loop_k=hard_loop_k,
            catalyst_window=catalyst_window,
            catalyst_p_top1=catalyst_p_top1,
            catalyst_repeat_k=catalyst_repeat_k,
            eos_tokens=eos_tokens,
            eos_token_ids=eos_token_ids,
            think_close_tag=think_close_tag,
            whitespace_tail_chars=whitespace_tail_chars,
        )
        for r in cand_ordered
    ]

    ref_sum = _summarize_arm(ref_analyzed, min_trace_frac=th.min_trace_frac)
    cand_sum = _summarize_arm(cand_analyzed, min_trace_frac=th.min_trace_frac)
    ref_by_id = {str(r["id"]): r for r in ref_analyzed}
    cand_by_id = {str(r["id"]): r for r in cand_analyzed}
    transitions = _transition_strata(ref_by_id, cand_by_id)

    # Metric 1 & 2: KLD and KLD_H80
    tf_pairs = teacher_forced_pairs
    if tf_pairs is None and records_are_teacher_forced:
        tf_pairs = list(zip(ref_ordered, cand_ordered))

    kld_h80_detail = (
        compute_cohort_kld_h80(tf_pairs)
        if tf_pairs is not None
        else compute_cohort_kld_h80([])
    )

    kld_value = (
        float(external_kld)
        if external_kld is not None
        else kld_h80_detail["kld_overall"]
    )
    kld_source = (
        "external_16chunk"
        if external_kld is not None
        else ("completion_probabilities" if kld_h80_detail["measured"] else None)
    )
    low_bit = candidate_bpw is not None and candidate_bpw <= th.low_bit_bpw_threshold
    missing_kld_low_bit = bool(low_bit and kld_value is None)
    if missing_kld_low_bit:
        m1_status = "FAIL"  # fail-closed: <=3.5-bit arms cannot pass without KLD
    elif kld_value is None:
        m1_status = "NOT_MEASURED"
    elif kld_value <= th.kld_max:
        m1_status = "PASS"
    else:
        m1_status = "FAIL"

    if not kld_h80_detail["measured"]:
        m2_status = "NOT_MEASURED"
    elif th.kld_h80_max is not None and kld_h80_detail["kld_h80"] > th.kld_h80_max:
        m2_status = "FAIL"
    elif (
        kld_h80_detail["kld_h80_ratio"] is not None
        and kld_h80_detail["kld_h80_ratio"] > th.kld_h80_ratio_warn
    ):
        m2_status = "WARN"
    else:
        m2_status = "PASS"

    # Metric 3: R_len (thinking length inflation ratio)
    r_len_think = (
        cand_sum["mean_think_tokens"] / ref_sum["mean_think_tokens"]
        if ref_sum["mean_think_tokens"] > 0.0
        else None
    )
    r_len_total = (
        cand_sum["mean_total_tokens"] / ref_sum["mean_total_tokens"]
        if ref_sum["mean_total_tokens"] > 0.0
        else None
    )
    has_think_signal = any(
        r["think_closed"] or "<think>" in extract_response_text(raw)
        for r, raw in zip(ref_analyzed + cand_analyzed, ref_ordered + cand_ordered)
    )
    r_len = r_len_think if (has_think_signal and r_len_think is not None) else r_len_total
    r_len_basis = "think_tokens" if (has_think_signal and r_len_think is not None) else "total_tokens"

    if r_len is None:
        m3_status = "NOT_MEASURED"
    elif r_len <= th.r_len_pass:
        m3_status = "PASS"
    elif r_len <= th.r_len_fail:
        m3_status = "WARN"
    else:
        m3_status = "FAIL"

    # Metric 4: </think> termination rate, verbatim (30,20) loop rate, cut-off & whitespace tail
    ref_futility = ref_sum["cut_off_rate"] > th.ref_cutoff_futility_max
    think_drop_pp = (ref_sum["think_closed_rate"] - cand_sum["think_closed_rate"]) * 100.0
    paired_loop_flag = cand_sum["hard_loop_count"] > th.paired_ratio_max * ref_sum["hard_loop_count"]
    paired_cutoff_flag = cand_sum["cut_off_count"] > th.paired_ratio_max * ref_sum["cut_off_count"]
    abs_loop_flag = cand_sum["hard_loop_rate"] > th.hard_loop_rate_max
    think_drop_flag = think_drop_pp > th.think_close_drop_max_pp
    ws_tail_flag = (
        cand_sum["whitespace_tail_cut_rate"]
        > ref_sum["whitespace_tail_cut_rate"] + th.whitespace_tail_delta_max
    )
    catalyst_warn = (
        cand_sum["catalyst_onset_count"] > 0
        and cand_sum["catalyst_onset_count"] > th.paired_ratio_max * ref_sum["catalyst_onset_count"]
    )

    m4_reasons: list[str] = []
    if ref_futility:
        m4_status = "REDECLARE_CAP"
        m4_reasons.append(
            f"reference cut_off_rate={ref_sum['cut_off_rate']:.3f} > {th.ref_cutoff_futility_max:.2f}"
        )
    else:
        if think_drop_flag:
            m4_reasons.append(
                f"think_close_drop={think_drop_pp:.2f}pp > {th.think_close_drop_max_pp:.2f}pp"
            )
        if abs_loop_flag:
            m4_reasons.append(
                f"cand_hard_loop_rate={cand_sum['hard_loop_rate']:.3f} > {th.hard_loop_rate_max:.3f}"
            )
        if paired_loop_flag:
            m4_reasons.append(
                f"cand_hard_loop_count={cand_sum['hard_loop_count']} > {th.paired_ratio_max}x ref={ref_sum['hard_loop_count']}"
            )
        if paired_cutoff_flag:
            m4_reasons.append(
                f"cand_cut_off_count={cand_sum['cut_off_count']} > {th.paired_ratio_max}x ref={ref_sum['cut_off_count']}"
            )
        if ws_tail_flag:
            m4_reasons.append(
                f"cand_ws_tail_cut_rate={cand_sum['whitespace_tail_cut_rate']:.3f} > ref+0.01"
            )
        if m4_reasons:
            m4_status = "FAIL"
        elif catalyst_warn:
            m4_status = "WARN"
            m4_reasons.append(
                f"cand_catalyst_onset_count={cand_sum['catalyst_onset_count']} > {th.paired_ratio_max}x ref={ref_sum['catalyst_onset_count']}"
            )
        else:
            m4_status = "PASS"

    reasons: list[str] = []
    if missing_kld_low_bit:
        reasons.append("missing_kld_for_low_bit_arm")
    elif m1_status == "FAIL":
        reasons.append(f"metric_1_kld={kld_value:.5f} > {th.kld_max:.5f}")
    if m2_status in ("WARN", "FAIL"):
        ratio_str = (
            f"{kld_h80_detail['kld_h80_ratio']:.2f}x"
            if kld_h80_detail["kld_h80_ratio"] is not None
            else "n/a"
        )
        reasons.append(
            f"metric_2_kld_h80: kld_h80={kld_h80_detail['kld_h80']:.5f}, "
            f"ratio={ratio_str}"
        )
    if m3_status in ("WARN", "FAIL"):
        reasons.append(f"metric_3_r_len={r_len:.3f} ({m3_status})")
    reasons.extend(m4_reasons)

    # QWER reasoning-accuracy guard (optional; NOT_CHECKED never changes the verdict).
    acc_result: dict[str, Any] | None = None
    if candidate_bpw is not None or any(
        _record_correctness(r) is not None for r in list(ref_ordered) + list(cand_ordered)
    ):
        acc_result = evaluate_reasoning_accuracy_guard(
            ref_ordered, cand_ordered, candidate_bpw=candidate_bpw, thresholds=th
        )
        if acc_result["status"] == "FAIL":
            if acc_result["reason"].startswith("missing_"):
                reasons.append("missing_reasoning_accuracy_check_for_low_bit_arm")
            else:
                reasons.append(
                    f"reasoning_accuracy_collapse: drop={acc_result['accuracy_drop_pp']:.2f}pp "
                    f">= {th.accuracy_drop_fail_pp:.2f}pp"
                )
        elif acc_result["status"] == "FLAG":
            reasons.append(
                f"reasoning_accuracy_collapse: drop={acc_result['accuracy_drop_pp']:.2f}pp "
                f">= {th.accuracy_drop_flag_pp:.2f}pp (FLAG)"
            )

    statuses = [m1_status, m2_status, m3_status, m4_status]
    complete_4_metric = all(s != "NOT_MEASURED" for s in statuses)
    if acc_result is not None and acc_result["status"] in ("FLAG", "FAIL"):
        statuses.append("WARN" if acc_result["status"] == "FLAG" else "FAIL")
    if ref_futility:
        verdict = "redeclare-cap"
    elif "FAIL" in statuses:
        verdict = "FAIL"
    elif "WARN" in statuses:
        verdict = "WARN"
    else:
        verdict = "PASS"

    prompt_digest = hashlib.sha256(
        json.dumps(prompt_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    extra: dict[str, Any] = (
        {"reasoning_accuracy_guard": acc_result} if acc_result is not None else {}
    )
    return {
        **extra,
        "schema_version": SCHEMA_VERSION,
        "temperature": temperature,
        "prompt_ids_sha256": prompt_digest,
        "n_prompts": len(prompt_ids),
        "detector_config": {
            "ngram_n": ngram_n,
            "hard_loop_k": hard_loop_k,
            "standard_nk": (ngram_n == DEFAULT_NGRAM_N and hard_loop_k == DEFAULT_HARD_LOOP_K),
            "catalyst_window": catalyst_window,
            "catalyst_p_top1_threshold": catalyst_p_top1,
            "catalyst_repeat_k": catalyst_repeat_k,
        },
        "thresholds": asdict(th),
        "metrics": {
            "metric_1_kld": {
                "status": m1_status,
                "kld": kld_value,
                "kld_source": kld_source,
                "threshold_max": th.kld_max,
            },
            "metric_2_kld_h80": {
                "status": m2_status,
                "ratio_warn_threshold": th.kld_h80_ratio_warn,
                "kld_h80_max": th.kld_h80_max,
                **kld_h80_detail,
            },
            "metric_3_r_len": {
                "status": m3_status,
                "r_len": r_len,
                "r_len_think": r_len_think,
                "r_len_total": r_len_total,
                "basis": r_len_basis,
                "ref_mean_think_tokens": ref_sum["mean_think_tokens"],
                "cand_mean_think_tokens": cand_sum["mean_think_tokens"],
                "ref_mean_total_tokens": ref_sum["mean_total_tokens"],
                "cand_mean_total_tokens": cand_sum["mean_total_tokens"],
                "pass_max": th.r_len_pass,
                "fail_above": th.r_len_fail,
            },
            "metric_4_termination_and_loop": {
                "status": m4_status,
                "reference_futility": ref_futility,
                "ref_think_closed_rate": ref_sum["think_closed_rate"],
                "cand_think_closed_rate": cand_sum["think_closed_rate"],
                "think_close_drop_pp": think_drop_pp,
                "ref_hard_loop_rate": ref_sum["hard_loop_rate"],
                "cand_hard_loop_rate": cand_sum["hard_loop_rate"],
                "ref_catalyst_onset_rate": ref_sum["catalyst_onset_rate"],
                "cand_catalyst_onset_rate": cand_sum["catalyst_onset_rate"],
                "ref_cut_off_rate": ref_sum["cut_off_rate"],
                "cand_cut_off_rate": cand_sum["cut_off_rate"],
                "ref_whitespace_tail_cut_rate": ref_sum["whitespace_tail_cut_rate"],
                "cand_whitespace_tail_cut_rate": cand_sum["whitespace_tail_cut_rate"],
                "flags": {
                    "reference_futility": ref_futility,
                    "think_close_drop": think_drop_flag,
                    "hard_loop_rate": abs_loop_flag,
                    "paired_hard_loop": paired_loop_flag,
                    "paired_cut_off": paired_cutoff_flag,
                    "whitespace_tail_cut": ws_tail_flag,
                    "catalyst_onset_warn": catalyst_warn,
                },
            },
        },
        "arms": {
            "reference": ref_sum,
            "candidate": cand_sum,
        },
        "transition_strata": transitions,
        "plots": {
            "reference": ref_sum["plots"],
            "candidate": cand_sum["plots"],
        },
        "verdict": verdict,
        "passed": verdict == "PASS",
        "complete_4_metric": complete_4_metric,
        "reasons": reasons,
    }


def _combine_status(statuses: Sequence[str]) -> str:
    if "REDECLARE_CAP" in statuses:
        return "REDECLARE_CAP"
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    if all(s == "NOT_MEASURED" for s in statuses):
        return "NOT_MEASURED"
    return "PASS"


def evaluate_dual_temperature_gate(
    *,
    greedy_ref: Sequence[dict[str, Any]],
    greedy_cand: Sequence[dict[str, Any]],
    serving_ref: Sequence[dict[str, Any]],
    serving_cand: Sequence[dict[str, Any]],
    greedy_temp: float = 0.0,
    serving_temp: float = 0.7,
    teacher_forced_pairs: Sequence[tuple[dict[str, Any] | list[dict[str, Any]], dict[str, Any] | list[dict[str, Any]]]] | None = None,
    external_kld: float | None = None,
    thresholds: GateThresholds | None = None,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    catalyst_window: int = DEFAULT_CATALYST_WINDOW,
    catalyst_p_top1: float = DEFAULT_CATALYST_P_TOP1,
    catalyst_repeat_k: int = DEFAULT_CATALYST_REPEAT_K,
    eos_tokens: Iterable[str] = DEFAULT_EOS_TOKENS,
    eos_token_ids: Iterable[int] = (),
    think_close_tag: str = DEFAULT_THINK_CLOSE_TAG,
    whitespace_tail_chars: int = DEFAULT_WHITESPACE_TAIL_CHARS,
    allow_nonstandard_nk: bool = False,
) -> dict[str, Any]:
    """Run the full INF-80 dual-temperature (`T=0.0` + `T=0.6-0.8`) 4-metric quant gate."""
    th = thresholds or GateThresholds()
    common_kwargs: dict[str, Any] = {
        "thresholds": th,
        "ngram_n": ngram_n,
        "hard_loop_k": hard_loop_k,
        "catalyst_window": catalyst_window,
        "catalyst_p_top1": catalyst_p_top1,
        "catalyst_repeat_k": catalyst_repeat_k,
        "eos_tokens": eos_tokens,
        "eos_token_ids": eos_token_ids,
        "think_close_tag": think_close_tag,
        "whitespace_tail_chars": whitespace_tail_chars,
        "allow_nonstandard_nk": allow_nonstandard_nk,
    }

    arm_greedy = evaluate_arm_pair(
        greedy_ref,
        greedy_cand,
        temperature=greedy_temp,
        **common_kwargs,
    )
    arm_serving = evaluate_arm_pair(
        serving_ref,
        serving_cand,
        temperature=serving_temp,
        external_kld=external_kld,
        teacher_forced_pairs=teacher_forced_pairs,
        **common_kwargs,
    )

    m1 = arm_serving["metrics"]["metric_1_kld"]
    m2 = arm_serving["metrics"]["metric_2_kld_h80"]
    m3_g = arm_greedy["metrics"]["metric_3_r_len"]
    m3_s = arm_serving["metrics"]["metric_3_r_len"]
    m4_g = arm_greedy["metrics"]["metric_4_termination_and_loop"]
    m4_s = arm_serving["metrics"]["metric_4_termination_and_loop"]

    r_vals = [v for v in (m3_g["r_len"], m3_s["r_len"]) if v is not None]
    r_len_max = max(r_vals) if r_vals else None
    m3_status = _combine_status([m3_g["status"], m3_s["status"]])
    m4_status = _combine_status([m4_g["status"], m4_s["status"]])

    # S3C-04 §3.3 diagnostic: temperature suppressed verbatim loops but left CoT bloat.
    hidden_cot_bloat = bool(
        (m3_s["r_len"] is not None and m3_s["r_len"] > th.r_len_pass)
        and (m4_s["cand_hard_loop_rate"] <= th.hard_loop_rate_max)
    )

    reasons: list[str] = []
    if m1["status"] == "FAIL":
        reasons.append(f"metric_1_kld={m1['kld']:.5f} > {th.kld_max:.5f}")
    if m2["status"] in ("WARN", "FAIL"):
        ratio_str = (
            f"{m2['kld_h80_ratio']:.2f}x" if m2["kld_h80_ratio"] is not None else "n/a"
        )
        reasons.append(f"metric_2_kld_h80={m2['kld_h80']:.5f} (ratio={ratio_str})")
    if m3_g["status"] in ("WARN", "FAIL"):
        reasons.append(f"greedy_t{greedy_temp}_r_len={m3_g['r_len']:.3f} ({m3_g['status']})")
    if m3_s["status"] in ("WARN", "FAIL"):
        reasons.append(f"serving_t{serving_temp}_r_len={m3_s['r_len']:.3f} ({m3_s['status']})")
    for r in arm_greedy["reasons"]:
        if not r.startswith("metric_3_r_len"):
            reasons.append(f"greedy_t{greedy_temp}: {r}")
    for r in arm_serving["reasons"]:
        if not r.startswith(("metric_1_kld", "metric_2_kld_h80", "metric_3_r_len")):
            reasons.append(f"serving_t{serving_temp}: {r}")

    overall_statuses = [m1["status"], m2["status"], m3_status, m4_status]
    overall_status = _combine_status(overall_statuses)
    verdict = "redeclare-cap" if overall_status == "REDECLARE_CAP" else overall_status
    complete_4_metric = all(s != "NOT_MEASURED" for s in overall_statuses)

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "dual_temperature",
        "temperatures": {"greedy": greedy_temp, "serving": serving_temp},
        "detector_config": arm_greedy["detector_config"],
        "thresholds": asdict(th),
        "metrics": {
            "metric_1_kld": m1,
            "metric_2_kld_h80": m2,
            "metric_3_r_len": {
                "status": m3_status,
                "r_len_max": r_len_max,
                "r_len_greedy": m3_g["r_len"],
                "r_len_serving": m3_s["r_len"],
                "pass_max": th.r_len_pass,
                "fail_above": th.r_len_fail,
                "hidden_cot_bloat_detected": hidden_cot_bloat,
            },
            "metric_4_termination_and_loop": {
                "status": m4_status,
                "reference_futility": bool(m4_g["reference_futility"] or m4_s["reference_futility"]),
                "greedy": m4_g,
                "serving": m4_s,
            },
        },
        "arms": {
            "greedy_t0": arm_greedy,
            "serving_t": arm_serving,
        },
        "plots": {
            "greedy_t0": arm_greedy["plots"],
            "serving_t": arm_serving["plots"],
        },
        "verdict": verdict,
        "passed": verdict == "PASS",
        "complete_4_metric": complete_4_metric,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Deterministic synthetic canary & fixture builders (zero-GPU self-checks)
# ---------------------------------------------------------------------------


def build_llama_completion_payload(
    tokens: Sequence[tuple[int, str]],
    *,
    p_top1_schedule: Sequence[float] | None = None,
    top_k_dists: Sequence[list[tuple[int, str, float]]] | None = None,
    finish_reason: str = "stop",
    stop_type: str | None = None,
    eos_token: tuple[int, str] | None = None,
    prompt_id: str | None = None,
    difficulty: str | None = None,
    wrong: bool | None = None,
    format_style: str = "top_logprobs",
    content: str | None = None,
) -> dict[str, Any]:
    """Build a realistic `llama-server` `/completion` JSON payload with `completion_probabilities`."""
    if format_style not in ("top_logprobs", "top_probs"):
        raise ValueError("format_style must be 'top_logprobs' or 'top_probs'")

    cp: list[dict[str, Any]] = []
    text_parts: list[str] = []
    token_ids: list[int] = []

    for idx, (tid, tstr) in enumerate(tokens):
        text_parts.append(tstr)
        token_ids.append(tid)
        if top_k_dists is not None:
            dist_items = top_k_dists[idx]
        else:
            p1 = float(p_top1_schedule[idx]) if p_top1_schedule is not None else 0.78
            p1 = min(0.999999, max(0.05, p1))
            rem = max(1e-6, 1.0 - p1)
            dist_items = [
                (tid, tstr, p1),
                (tid + 100001, " alt1", rem * 0.6),
                (tid + 100002, " alt2", rem * 0.4),
            ]
        chosen_p = next((p for i, _, p in dist_items if i == tid), dist_items[0][2])
        if format_style == "top_logprobs":
            entry: dict[str, Any] = {
                "id": tid,
                "token": tstr,
                "logprob": math.log(max(chosen_p, 1e-12)),
                "top_logprobs": [
                    {"id": i, "token": s, "logprob": math.log(max(p, 1e-12))}
                    for i, s, p in dist_items
                ],
            }
        else:
            entry = {
                "id": tid,
                "token": tstr,
                "prob": chosen_p,
                "top_probs": [
                    {"id": i, "token": s, "prob": p} for i, s, p in dist_items
                ],
            }
        cp.append(entry)

    if eos_token is not None:
        eos_id, eos_str = eos_token
        token_ids.append(eos_id)
        if format_style == "top_logprobs":
            cp.append(
                {
                    "id": eos_id,
                    "token": eos_str,
                    "logprob": -1e-6,
                    "top_logprobs": [{"id": eos_id, "token": eos_str, "logprob": -1e-6}],
                }
            )
        else:
            cp.append(
                {
                    "id": eos_id,
                    "token": eos_str,
                    "prob": 0.999999,
                    "top_probs": [{"id": eos_id, "token": eos_str, "prob": 0.999999}],
                }
            )

    payload: dict[str, Any] = {
        "content": content if content is not None else "".join(text_parts),
        "tokens": token_ids,
        "completion_probabilities": cp,
        "finish_reason": finish_reason,
        "stop_type": stop_type if stop_type is not None else ("limit" if finish_reason == "length" else "eos"),
        "stopped_limit": finish_reason == "length",
    }
    if prompt_id is not None:
        payload["id"] = prompt_id
    if difficulty is not None:
        payload["difficulty"] = difficulty
    if wrong is not None:
        payload["wrong"] = wrong
    return payload


def make_synthetic_looping_canary(
    *,
    prompt_id: str = "canary_loop",
    phrase_len: int = 30,
    repeats: int = 25,
    prefix_len: int = 50,
    baseline_p_top1: float = 0.72,
    catalyst_p_top1: float = 0.985,
    ramp_after_repeats: int = 2,
    finish_reason: str = "length",
    include_think_close: bool = False,
    difficulty: str = "hard",
    wrong: bool = True,
) -> dict[str, Any]:
    """Create a deterministic synthetic looping `llama-server` canary payload."""
    tokens: list[tuple[int, str]] = [(151667, "<think>")]
    p_sched: list[float] = [baseline_p_top1]

    for i in range(prefix_len):
        tokens.append((1000 + i, f" step{i}"))
        p_sched.append(baseline_p_top1)

    phrase = [(5000 + j, f" wait_tok_{j}") for j in range(phrase_len)]
    for rep in range(repeats):
        p_val = catalyst_p_top1 if rep >= ramp_after_repeats else baseline_p_top1 + 0.05 * rep
        for tid, tstr in phrase:
            tokens.append((tid, tstr))
            p_sched.append(min(0.999, p_val))

    if include_think_close:
        tokens.append((151668, "</think>"))
        p_sched.append(0.92)
        tokens.append((9000, " Answer: 42"))
        p_sched.append(0.90)

    eos = (151645, "<|im_end|>") if finish_reason == "stop" else None
    return build_llama_completion_payload(
        tokens,
        p_top1_schedule=p_sched,
        finish_reason=finish_reason,
        eos_token=eos,
        prompt_id=prompt_id,
        difficulty=difficulty,
        wrong=wrong,
    )


def make_benign_math_fixture(
    *,
    prompt_id: str = "benign_math",
    motif_len: int = 10,
    motif_repeats: int = 15,
    spacer_len: int = 25,
    p_top1: float = 0.84,
    difficulty: str = "hard",
    wrong: bool = False,
) -> dict[str, Any]:
    """Create a benign multi-step math derivation with repeated 10-token equation motifs.

    Demonstrates Pipis et al. (`arXiv:2512.12895v3` App. A.3 Table 2): `(n=10, k=10)`
    triggers a false positive while the standard `(n=30, k=20)` detector remains clean.
    """
    tokens: list[tuple[int, str]] = [(151667, "<think>")]
    motif = [(2000 + j, f" eq_tok_{j}") for j in range(motif_len)]
    unique_id = 10000
    for r in range(motif_repeats):
        tokens.extend(motif)
        for s in range(spacer_len):
            tokens.append((unique_id, f" term_{r}_{s}"))
            unique_id += 1
    tokens.append((151668, "</think>"))
    tokens.append((9999, " \\boxed{42}"))
    p_sched = [p_top1] * len(tokens)
    return build_llama_completion_payload(
        tokens,
        p_top1_schedule=p_sched,
        finish_reason="stop",
        eos_token=(151645, "<|im_end|>"),
        prompt_id=prompt_id,
        difficulty=difficulty,
        wrong=wrong,
    )


def make_kld_h80_fixture(
    *,
    n_tokens: int = 100,
    high_ent_frac: float = 0.20,
    low_ent_p: tuple[float, float] = (0.99, 0.01),
    low_ent_q: tuple[float, float] = (0.99, 0.01),
    high_ent_p: tuple[float, float] = (0.50, 0.50),
    high_ent_q: tuple[float, float] = (0.85, 0.15),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build aligned `(ref, cand)` `llama-server` payloads isolating high-entropy KLD amplification."""
    n_high = max(1, int(round(n_tokens * high_ent_frac)))
    n_low = max(0, n_tokens - n_high)

    ref_tokens: list[tuple[int, str]] = []
    ref_dists: list[list[tuple[int, str, float]]] = []
    cand_dists: list[list[tuple[int, str, float]]] = []

    for i in range(n_low):
        tid = 3000 + i
        ref_tokens.append((tid, f" x{i}"))
        ref_dists.append([(tid, f" x{i}", low_ent_p[0]), (tid + 50000, " y", low_ent_p[1])])
        cand_dists.append([(tid, f" x{i}", low_ent_q[0]), (tid + 50000, " y", low_ent_q[1])])

    for j in range(n_high):
        tid = 4000 + j
        ref_tokens.append((tid, " Wait"))
        ref_dists.append([(tid, " Wait", high_ent_p[0]), (tid + 50000, " Therefore", high_ent_p[1])])
        cand_dists.append([(tid, " Wait", high_ent_q[0]), (tid + 50000, " Therefore", high_ent_q[1])])

    ref_payload = build_llama_completion_payload(
        ref_tokens, top_k_dists=ref_dists, finish_reason="stop", prompt_id="tf_kld_h80"
    )
    cand_payload = build_llama_completion_payload(
        ref_tokens, top_k_dists=cand_dists, finish_reason="stop", prompt_id="tf_kld_h80"
    )
    return ref_payload, cand_payload


# ---------------------------------------------------------------------------
# QUANT-LOOPCHK-1 / QUANT-LOOPCHK-2: Per-prompt loop, truncation & wrong gate
# ---------------------------------------------------------------------------

_STOP_FINAL_REASONS = frozenset({"stop", "eos", "eos_token", "end_turn"})
_CAP_STOP_REASONS = frozenset({"length", "max_tokens", "limit"})
_MC_GOLD_RE = re.compile(r"^\(?([A-Ja-j])\)?$")
_THINK_OPEN_TAG = "<think>"


def _extract_prompt_id(record: dict[str, Any], index: int | None = None) -> str:
    for key in ("prompt_id", "id"):
        val = record.get(key)
        if val is not None and str(val).strip() != "":
            return str(val)
    if index is not None:
        raise ValueError(f"record[{index}]: missing prompt_id / id")
    raise ValueError("record missing prompt_id / id")


def _extract_stop_reason(record: dict[str, Any]) -> str | None:
    for key in ("stop_reason", "finish_reason", "stop_type"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    choices = record.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        for key in ("stop_reason", "finish_reason"):
            val = choices[0].get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    if isinstance(record.get("response"), dict):
        return _extract_stop_reason(record["response"])
    return None


def _extract_n_tokens(record: dict[str, Any], text: str) -> int:
    for key in ("n_tokens", "total_tokens", "completion_tokens"):
        val = record.get(key)
        if val is not None and not isinstance(val, bool):
            n = int(val)
            if n < 0:
                raise ValueError(f"{key} must be non-negative, got {n}")
            return n
    usage = record.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        return max(0, int(usage["completion_tokens"]))
    if isinstance(record.get("response"), dict):
        for key in ("n_tokens", "total_tokens", "completion_tokens"):
            val = record["response"].get(key)
            if val is not None and not isinstance(val, bool):
                return max(0, int(val))
    raw_tokens = record.get("tokens")
    if isinstance(raw_tokens, list):
        return len(raw_tokens)
    entries, _ = extract_completion_probabilities(record)
    if entries:
        return len(entries)
    return len(re.findall(r"\w+|[^\w\s]", text))


def _resolve_record_max_tokens(
    record: dict[str, Any], cli_max_tokens: int | None
) -> int | None:
    if cli_max_tokens is not None:
        if cli_max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {cli_max_tokens}")
        return int(cli_max_tokens)
    for key in ("max_tokens", "cap"):
        val = record.get(key)
        if val is not None and not isinstance(val, bool):
            cap = int(val)
            if cap <= 0:
                raise ValueError(f"{key} must be positive, got {cap}")
            return cap
    return None


def _is_record_cut_off(
    record: dict[str, Any],
    *,
    n_tokens: int,
    stop_reason: str | None,
    max_tokens: int | None,
) -> bool:
    if extract_cut_off(record):
        return True
    if stop_reason in _CAP_STOP_REASONS:
        return True
    if max_tokens is not None:
        if n_tokens > max_tokens:
            return True
        if n_tokens >= max_tokens and stop_reason not in _STOP_FINAL_REASONS:
            return True
    return False


def _detect_word_cycles(
    words: Sequence[str], *, max_period: int = 128
) -> dict[str, Any]:
    """Detect exact primitive periodic tail cycles and internal adjacent repeats."""
    n = len(words)
    if n < 12:
        return {
            "tail_period": None,
            "tail_repeats": 0.0,
            "tail_tokens": 0,
            "cycle_length": None,
            "cycle_repeats": 0.0,
            "cycle_tokens": 0,
            "cycle_phrase": None,
        }

    upper_p = min(max_period, n // 4)
    tail_hit: tuple[int, float, int, str] | None = None
    internal_hit: tuple[int, float, int, str] | None = None

    for p in range(1, max(1, upper_p) + 1):
        min_repeats = 10.0 if p <= 2 else 4.0
        min_tokens = 16 if p <= 2 else max(12, 4 * p)
        if n < min_tokens:
            continue

        # 1. Exact suffix cycle check (allows partial cycle at truncation end).
        suffix_matches = 0
        for i in range(n - 1, p - 1, -1):
            if words[i] == words[i - p]:
                suffix_matches += 1
            else:
                break
        if suffix_matches > 0:
            tail_tokens = suffix_matches + p
            tail_repeats = tail_tokens / p
            if tail_tokens >= min_tokens and tail_repeats >= min_repeats:
                phrase = " ".join(words[n - tail_tokens : n - tail_tokens + min(p, 30)])
                tail_hit = (p, round(tail_repeats, 3), tail_tokens, phrase)
                break

        # 2. Internal adjacent repeat check (single O(n) pass per period p).
        if internal_hit is None:
            streak = 0
            best_streak = 0
            best_end = -1
            for i in range(p, n):
                if words[i] == words[i - p]:
                    streak += 1
                    if streak > best_streak:
                        best_streak = streak
                        best_end = i
                else:
                    streak = 0
            span = best_streak + p if best_streak > 0 else 0
            repeats = span / p
            if span >= min_tokens and repeats >= min_repeats:
                start = best_end - span + 1
                phrase = " ".join(words[start : start + min(p, 30)])
                internal_hit = (p, round(repeats, 3), span, phrase)

    if tail_hit is not None:
        p, rep, tok_cnt, phrase = tail_hit
        return {
            "tail_period": p,
            "tail_repeats": rep,
            "tail_tokens": tok_cnt,
            "cycle_length": p,
            "cycle_repeats": rep,
            "cycle_tokens": tok_cnt,
            "cycle_phrase": phrase,
        }
    if internal_hit is not None:
        p, rep, tok_cnt, phrase = internal_hit
        return {
            "tail_period": None,
            "tail_repeats": 0.0,
            "tail_tokens": 0,
            "cycle_length": p,
            "cycle_repeats": rep,
            "cycle_tokens": tok_cnt,
            "cycle_phrase": phrase,
        }
    return {
        "tail_period": None,
        "tail_repeats": 0.0,
        "tail_tokens": 0,
        "cycle_length": None,
        "cycle_repeats": 0.0,
        "cycle_tokens": 0,
        "cycle_phrase": None,
    }


def detect_loop_detail(
    record: dict[str, Any],
    text: str,
    *,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    max_period: int = 128,
) -> dict[str, Any]:
    """Run `(30, 20)` streaming n-gram + tail/adjacent cycle detection and emit `loop_detail`."""
    entries, _ = extract_completion_probabilities(record)
    raw_tokens = record.get("tokens")
    if raw_tokens is None and isinstance(record.get("response"), dict):
        raw_tokens = record["response"].get("tokens")

    word_tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
    det = LoopCatalystDetector(ngram_n=ngram_n, hard_loop_k=hard_loop_k)
    if entries:
        det.feed_completion_probabilities(entries)
    elif isinstance(raw_tokens, list) and raw_tokens:
        for tok in raw_tokens:
            det.update(tok)
    else:
        for tok in word_tokens:
            det.update(tok)

    det_summary = det.summary()
    top_ngram_str: str | None = None
    if det._counts:
        top_gram, _ = max(det._counts.items(), key=lambda kv: kv[1])
        if det.max_ngram_count >= 2:
            top_ngram_str = " ".join(str(t) for t in top_gram[:30])

    cycle = _detect_word_cycles(word_tokens, max_period=max_period)
    methods: list[str] = []
    if det_summary["hard_loop"]:
        methods.append(f"ngram_{ngram_n}_{hard_loop_k}")
    if cycle["tail_period"] is not None:
        methods.append("tail_cycle")
    elif cycle["cycle_length"] is not None:
        methods.append("adjacent_cycle")

    repeated_ngram = cycle["cycle_phrase"] if cycle["cycle_phrase"] is not None else top_ngram_str
    if repeated_ngram is not None and len(repeated_ngram) > 200:
        repeated_ngram = repeated_ngram[:197] + "..."

    loop_tokens = cycle["cycle_tokens"]
    if det_summary["hard_loop"] and loop_tokens == 0:
        loop_tokens = det_summary["max_ngram_count"] * ngram_n

    return {
        "detected": bool(methods),
        "methods": methods,
        "ngram_n": ngram_n,
        "hard_loop_k": hard_loop_k,
        "max_ngram_count": det_summary["max_ngram_count"],
        "repeated_ngram": repeated_ngram if methods else None,
        "tail_period": cycle["tail_period"],
        "cycle_length": cycle["cycle_length"],
        "tail_repeats": cycle["tail_repeats"],
        "cycle_repeats": cycle["cycle_repeats"],
        "loop_tokens": loop_tokens,
    }


def _extract_answer_region(text: str) -> str:
    if DEFAULT_THINK_CLOSE_TAG in text:
        return text.rsplit(DEFAULT_THINK_CLOSE_TAG, 1)[-1].strip()
    if _THINK_OPEN_TAG in text:
        # Unclosed reasoning block: never extract a mid-thought number as final answer.
        return ""
    return text.strip()


def _extract_candidate_answer_str(ans_region: str) -> str:
    if not ans_region:
        return ""
    ans_tags = re.findall(r"<answer>(.*?)</answer>", ans_region, re.DOTALL | re.IGNORECASE)
    if ans_tags:
        return ans_tags[-1].strip()
    hashes = re.findall(r"####\s*([^\n]+)", ans_region)
    if hashes:
        return hashes[-1].strip()
    boxed = _answer_scoring.extract_boxed(ans_region)
    if boxed and boxed != ans_region.splitlines()[-1].strip():
        return boxed
    final_m = re.findall(
        r"(?:final answer|answer)\s*(?:is|:|=)\s*\**\s*([^\n]+)",
        ans_region,
        re.IGNORECASE,
    )
    if final_m:
        return final_m[-1].strip().rstrip(".*").strip()
    return boxed


def _norm_answer_text(s: str) -> str:
    cleaned = re.sub(r"[\s$,]", "", s.strip()).rstrip(".")
    return cleaned.casefold()


def evaluate_gold_answer(text: str, gold_answer: Any) -> tuple[bool, str | None]:
    """Deterministically check `text` against `gold_answer`, returning `(is_wrong, extracted)`."""
    gold_str = str(gold_answer).strip()
    ans_region = _extract_answer_region(text)
    if not ans_region:
        return True, None

    mc_match = _MC_GOLD_RE.fullmatch(gold_str)
    if mc_match:
        letter = _answer_scoring.extract_letter_answer(ans_region)
        extracted = letter if letter else None
        return (letter != mc_match.group(1).upper()), extracted

    extracted = _extract_candidate_answer_str(ans_region)
    if not extracted:
        return True, None

    cand_num = _answer_scoring.parse_math_number(extracted)
    gold_num = _answer_scoring.parse_math_number(gold_str)
    if cand_num is not None and gold_num is not None:
        ok = abs(cand_num - gold_num) <= 1e-4 * max(1.0, abs(gold_num))
        return (not ok), extracted

    if "\\boxed" in ans_region and _answer_scoring.score_math_symbolic(ans_region, gold_str):
        return False, extracted

    ok = _norm_answer_text(extracted) == _norm_answer_text(gold_str)
    return (not ok), extracted


def _resolve_wrong_flag(
    record: dict[str, Any], text: str, gold_answer: Any
) -> tuple[bool, bool, str | None]:
    if isinstance(record.get("wrong"), bool):
        return record["wrong"], True, None
    if isinstance(record.get("is_wrong"), bool):
        return record["is_wrong"], True, None
    if isinstance(record.get("correct"), bool):
        return (not record["correct"]), True, None
    if gold_answer is not None and str(gold_answer).strip() != "":
        is_wrong, extracted = evaluate_gold_answer(text, gold_answer)
        return is_wrong, True, extracted
    return False, False, None


def score_prompt_record(
    record: dict[str, Any],
    *,
    max_tokens: int | None = None,
    ref_n_tokens: int | None = None,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    index: int | None = None,
) -> dict[str, Any]:
    """Score one generation record into deterministic `ok|wrong|looped|cut_off` labels."""
    pid = _extract_prompt_id(record, index=index)
    text = extract_response_text(record)
    n_tokens = _extract_n_tokens(record, text)
    stop_reason = _extract_stop_reason(record)
    eff_max_tokens = _resolve_record_max_tokens(record, max_tokens)

    is_cut_off = _is_record_cut_off(
        record, n_tokens=n_tokens, stop_reason=stop_reason, max_tokens=eff_max_tokens
    )
    loop_detail = detect_loop_detail(
        record, text, ngram_n=ngram_n, hard_loop_k=hard_loop_k
    )
    is_looped = bool(loop_detail["detected"])

    gold_answer = record.get("gold_answer")
    if gold_answer is None:
        gold_answer = record.get("expected")
    is_wrong, answer_checked, extracted_answer = _resolve_wrong_flag(
        record, text, gold_answer
    )

    if is_looped:
        label = "looped"
    elif is_cut_off:
        label = "cut_off"
    elif is_wrong:
        label = "wrong"
    else:
        label = "ok"

    r_len = (
        round(n_tokens / ref_n_tokens, 6)
        if ref_n_tokens is not None and ref_n_tokens > 0
        else None
    )

    return {
        "prompt_id": pid,
        "n_tokens": n_tokens,
        "max_tokens": eff_max_tokens,
        "stop_reason": stop_reason,
        "label": label,
        "is_looped": is_looped,
        "is_cut_off": is_cut_off,
        "is_wrong": is_wrong,
        "answer_checked": answer_checked,
        "extracted_answer": extracted_answer,
        "gold_answer": gold_answer,
        "r_len": r_len,
        "loop_detail": loop_detail,
    }


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator > 0:
        return round(numerator / denominator, 6)
    if numerator == 0:
        return 0.0
    return None


_REASONING_OUTCOMES = (
    "exact_match", "incorrect", "runaway_repetition", "ceiling_truncation",
    "malformed_output", "abstention",
)
_REQUIRED_REASONING_STRATA = ("short", "medium", "extended", "deep_chain")


def _measured_reasoning_depth(record: dict[str, Any]) -> int | None:
    usage = record.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    for value in (
        record.get("reasoning_tokens"),
        details.get("reasoning_tokens"),
        record.get("completion_tokens"),
        usage.get("completion_tokens"),
        record.get("n_tokens"),
    ):
        if type(value) is int and value >= 0:
            return value
    response = record.get("response")
    if isinstance(response, dict):
        return _measured_reasoning_depth(response)
    tokens = record.get("tokens")
    return len(tokens) if isinstance(tokens, list) else None


def _reasoning_ceiling_bin(cap: int | None) -> str:
    if cap is None:
        return "other"
    if cap <= 8192:
        return "short"
    if 32000 <= cap < 65000:
        return "medium"
    if cap >= 65000:
        return "extended"
    return "other"


def _reasoning_outcome(record: dict[str, Any], gold: Any, cap: int | None) -> str:
    text = extract_response_text(record)
    stop = _extract_stop_reason(record)
    outcome = record.get("outcome")
    if outcome == "runaway_repetition" or detect_loop_detail(record, text)["detected"]:
        return "runaway_repetition"
    if outcome == "ceiling_truncation" or _is_record_cut_off(
        record, n_tokens=_extract_n_tokens(record, text), stop_reason=stop, max_tokens=cap
    ):
        return "ceiling_truncation"
    if outcome in ("abstention", "malformed_output"):
        return outcome
    if record.get("abstained") is True or stop == "abstention":
        return "abstention"
    if _THINK_OPEN_TAG in text and not _extract_answer_region(text):
        return "malformed_output"
    if outcome in ("exact_match", "incorrect"):
        return outcome
    correct = _record_correctness(record)
    if correct is not None:
        return "exact_match" if correct else "incorrect"
    for key in ("wrong", "is_wrong"):
        if isinstance(record.get(key), bool):
            return "incorrect" if record[key] else "exact_match"
    if gold is not None and str(gold).strip():
        wrong, extracted = evaluate_gold_answer(text, gold)
        if extracted is not None:
            return "incorrect" if wrong else "exact_match"
    return "malformed_output"


def _summarize_reasoning_pairs(
    pairs: Sequence[dict[str, Any]], thresholds: GateThresholds,
) -> dict[str, Any]:
    ref_counts = dict.fromkeys(_REASONING_OUTCOMES, 0)
    cand_counts = dict.fromkeys(_REASONING_OUTCOMES, 0)
    deltas = []
    for pair in pairs:
        ref, cand = pair["ref_outcome"], pair["cand_outcome"]
        ref_counts[ref] += 1
        cand_counts[cand] += 1
        deltas.append(int(cand == "exact_match") - int(ref == "exact_match"))
    n = len(deltas)
    delta = sum(deltas) / n if n else None
    se = None
    if n > 1:
        se = 100 * math.sqrt(sum((d - delta) ** 2 for d in deltas) / (n * (n - 1)))
    drop = -100 * delta if delta is not None else None
    terminal = ("runaway_repetition", "ceiling_truncation")
    terminal_increase = (
        100 * sum(cand_counts[k] - ref_counts[k] for k in terminal) / n if n else None
    )
    if not n:
        status = "NOT_CHECKED"
    elif max(drop, terminal_increase) >= thresholds.accuracy_drop_fail_pp:
        status = "FAIL"
    elif max(drop, terminal_increase) >= thresholds.accuracy_drop_flag_pp:
        status = "FLAG"
    else:
        status = "PASS"
    return {
        "status": status,
        "n_scored": n,
        "ref_outcomes": ref_counts,
        "cand_outcomes": cand_counts,
        "ref_accuracy_pct": 100 * ref_counts["exact_match"] / n if n else None,
        "cand_accuracy_pct": 100 * cand_counts["exact_match"] / n if n else None,
        "accuracy_delta_pp": 100 * delta if delta is not None else None,
        "accuracy_drop_pp": drop,
        "paired_se_pp": se,
        "terminal_failure_increase_pp": terminal_increase,
    }


def evaluate_stratified_reasoning_accuracy(
    ref_records: Sequence[dict[str, Any]],
    cand_records: Sequence[dict[str, Any]],
    *,
    thresholds: GateThresholds | None = None,
) -> dict[str, Any]:
    """Pair by prompt ID and stratify by reference cap plus an overlapping actual-depth bin.

    Reference caps use max_tokens or cap. Actual depth uses recorded reasoning or completion
    token counts (or a token list). The deep_chain stratum spans 20,000–60,000 tokens inclusive.
    Overall counts each reference prompt once. Missing candidates count as malformed and any
    prompt coverage or declared ceiling mismatch fails the panel. Required strata must each
    contain a usable reference answer. Accuracy loss and excess loop/cutoff rates use the
    same percentage-point thresholds. Paired SE uses sample variance and is null for n < 2.
    """
    th = thresholds or GateThresholds()
    ref_by_id = {_extract_prompt_id(record): record for record in ref_records}
    cand_by_id = {_extract_prompt_id(record): record for record in cand_records}
    if len(ref_by_id) != len(ref_records) or len(cand_by_id) != len(cand_records):
        raise ValueError("duplicate reasoning prompt IDs")

    per_prompt = []
    cap_mismatches = []
    for pid, ref in ref_by_id.items():
        cand = cand_by_id.get(pid, {})
        ref_cap = _resolve_record_max_tokens(ref, None)
        cand_cap = _resolve_record_max_tokens(cand, None)
        if ref_cap is not None and cand_cap is not None and cand_cap != ref_cap:
            cap_mismatches.append(pid)
        depth = _measured_reasoning_depth(ref)
        gold = ref.get("gold_answer", ref.get("expected"))
        per_prompt.append({
            "prompt_id": pid,
            "ceiling_bin": _reasoning_ceiling_bin(ref_cap),
            "deep_chain": depth is not None and 20000 <= depth <= 60000,
            "ref_max_tokens": ref_cap,
            "ref_depth_tokens": depth,
            "cand_depth_tokens": _measured_reasoning_depth(cand),
            "ref_outcome": _reasoning_outcome(ref, gold, ref_cap),
            "cand_outcome": _reasoning_outcome(cand, gold, cand_cap or ref_cap),
        })

    strata = {
        name: _summarize_reasoning_pairs(
            [pair for pair in per_prompt if pair["ceiling_bin"] == name], th
        )
        for name in ("short", "medium", "extended", "other")
    }
    strata["deep_chain"] = _summarize_reasoning_pairs(
        [pair for pair in per_prompt if pair["deep_chain"]], th
    )
    missing = [
        name for name in _REQUIRED_REASONING_STRATA
        if not (strata[name]["ref_outcomes"]["exact_match"]
                + strata[name]["ref_outcomes"]["incorrect"])
    ]
    overall = _summarize_reasoning_pairs(per_prompt, th)
    failed = [name for name, result in {"overall": overall, **strata}.items()
              if result["status"] == "FAIL"]
    missing_ids = sorted(ref_by_id.keys() - cand_by_id.keys())
    extra_ids = sorted(cand_by_id.keys() - ref_by_id.keys())
    if missing:
        status, reason = "FAIL", "missing_required_reasoning_strata"
    elif missing_ids or extra_ids or cap_mismatches:
        status, reason = "FAIL", "reasoning_pair_coverage_or_ceiling_mismatch"
    elif failed:
        status, reason = "FAIL", "stratified_reasoning_collapse"
    elif any(result["status"] == "FLAG" for result in (overall, *strata.values())):
        status, reason = "FLAG", "stratified_reasoning_drop_flagged"
    else:
        status, reason = "PASS", "ok"
    return {
        **overall,
        "status": status,
        "reason": reason,
        "flag_pp": th.accuracy_drop_flag_pp,
        "fail_pp": th.accuracy_drop_fail_pp,
        "strata": strata,
        "missing_required_strata": missing,
        "failed_strata": failed,
        "missing_candidate_ids": missing_ids,
        "unexpected_candidate_ids": extra_ids,
        "ceiling_mismatch_ids": cap_mismatches,
        "per_prompt": per_prompt,
    }


def summarize_loopchk_arm(
    per_prompt: Sequence[dict[str, Any]],
    *,
    ref_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute arm-level loop, cut-off, wrong counts, rates, and vs-reference ratios."""
    n = len(per_prompt)
    n_looped = sum(1 for r in per_prompt if r["is_looped"])
    n_cut_off = sum(1 for r in per_prompt if r["is_cut_off"])
    n_wrong = sum(1 for r in per_prompt if r["is_wrong"])
    n_ok = sum(1 for r in per_prompt if r["label"] == "ok")
    n_checked = sum(1 for r in per_prompt if r["answer_checked"])
    total_tokens = sum(int(r["n_tokens"]) for r in per_prompt)

    cut_off_ratio_vs_ref = (
        _safe_ratio(n_cut_off, ref_summary["n_cut_off"])
        if ref_summary is not None
        else None
    )
    loop_ratio_vs_ref = (
        _safe_ratio(n_looped, ref_summary["n_looped"])
        if ref_summary is not None
        else None
    )
    r_len_mean = (
        round(total_tokens / ref_summary["total_n_tokens"], 6)
        if ref_summary is not None and ref_summary["total_n_tokens"] > 0
        else None
    )

    return {
        "n_prompts": n,
        "n_looped": n_looped,
        "n_cut_off": n_cut_off,
        "n_wrong": n_wrong,
        "n_ok": n_ok,
        "n_answer_checked": n_checked,
        "loop_rate": round(n_looped / n, 6) if n else 0.0,
        "cutoff_rate": round(n_cut_off / n, 6) if n else 0.0,
        "wrong_rate": round(n_wrong / n, 6) if n else 0.0,
        "ok_rate": round(n_ok / n, 6) if n else 0.0,
        "total_n_tokens": total_tokens,
        "mean_n_tokens": round(total_tokens / n, 3) if n else 0.0,
        "cut_off_ratio_vs_ref": cut_off_ratio_vs_ref,
        "loop_ratio_vs_ref": loop_ratio_vs_ref,
        "r_len_mean": r_len_mean,
    }


def evaluate_quant_loopchk(
    candidate_records: Sequence[dict[str, Any]],
    reference_records: Sequence[dict[str, Any]] | None = None,
    *,
    max_tokens: int | None = None,
    ngram_n: int = DEFAULT_NGRAM_N,
    hard_loop_k: int = DEFAULT_HARD_LOOP_K,
    paired_ratio_max: float = 2.0,
    ref_cutoff_futility_max: float = 0.20,
) -> dict[str, Any]:
    """Score a candidate arm (single-arm or paired vs Q8_0/BF16 reference) under QUANT-LOOPCHK-1/2."""
    if not candidate_records:
        raise ValueError("candidate_records must be non-empty")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    cand_ids = [_extract_prompt_id(r, index=i) for i, r in enumerate(candidate_records)]
    if len(cand_ids) != len(set(cand_ids)):
        raise ValueError("candidate: duplicate prompt_id / id")

    if reference_records is None:
        per_prompt = [
            score_prompt_record(
                rec,
                max_tokens=max_tokens,
                ngram_n=ngram_n,
                hard_loop_k=hard_loop_k,
                index=i,
            )
            for i, rec in enumerate(candidate_records)
        ]
        summary = summarize_loopchk_arm(per_prompt)
        caps = {r["max_tokens"] for r in per_prompt if r["max_tokens"] is not None}
        eff_cap = max_tokens if max_tokens is not None else (next(iter(caps)) if len(caps) == 1 else None)
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": "single_arm",
            "max_tokens": eff_cap,
            "verdict": "SINGLE_ARM",
            "flagged": False,
            "flags": {
                "cut_off_gt_2x_ref": None,
                "loop_gt_2x_ref": None,
                "reference_futility": None,
            },
            "futility_warning": None,
            "summary": summary,
            "reference_summary": None,
            "per_prompt": per_prompt,
            "reference_per_prompt": None,
        }

    if not reference_records:
        raise ValueError("reference_records must be non-empty when provided")
    ref_ids = [_extract_prompt_id(r, index=i) for i, r in enumerate(reference_records)]
    if len(ref_ids) != len(set(ref_ids)):
        raise ValueError("reference: duplicate prompt_id / id")
    if set(cand_ids) != set(ref_ids):
        raise ValueError("reference/candidate prompt coverage mismatch")

    ref_by_id = {_extract_prompt_id(r): r for r in reference_records}
    cand_by_id = {_extract_prompt_id(r): r for r in candidate_records}

    ref_per_prompt: list[dict[str, Any]] = []
    cand_per_prompt: list[dict[str, Any]] = []
    for pid in ref_ids:
        ref_scored = score_prompt_record(
            ref_by_id[pid],
            max_tokens=max_tokens,
            ngram_n=ngram_n,
            hard_loop_k=hard_loop_k,
        )
        # Inherit gold_answer from reference record when candidate omits it.
        cand_rec = dict(cand_by_id[pid])
        if cand_rec.get("gold_answer") is None and ref_by_id[pid].get("gold_answer") is not None:
            cand_rec["gold_answer"] = ref_by_id[pid]["gold_answer"]
        cand_scored = score_prompt_record(
            cand_rec,
            max_tokens=max_tokens,
            ref_n_tokens=ref_scored["n_tokens"],
            ngram_n=ngram_n,
            hard_loop_k=hard_loop_k,
        )
        ref_per_prompt.append(ref_scored)
        cand_per_prompt.append(cand_scored)

    ref_summary = summarize_loopchk_arm(ref_per_prompt)
    cand_summary = summarize_loopchk_arm(cand_per_prompt, ref_summary=ref_summary)

    ref_futility = ref_summary["cutoff_rate"] > ref_cutoff_futility_max
    cut_off_flag = cand_summary["n_cut_off"] > paired_ratio_max * ref_summary["n_cut_off"]
    loop_flag = cand_summary["n_looped"] > paired_ratio_max * ref_summary["n_looped"]
    flagged = cut_off_flag or loop_flag

    caps = {r["max_tokens"] for r in cand_per_prompt if r["max_tokens"] is not None}
    eff_cap = max_tokens if max_tokens is not None else (next(iter(caps)) if len(caps) == 1 else None)

    futility_warning: str | None = None
    if ref_futility:
        verdict = "REDECLARE_CAP"
        futility_warning = (
            f"Reference truncated on {ref_summary['cutoff_rate']:.1%} of prompts "
            f"(> {ref_cutoff_futility_max:.0%}); cap ({eff_cap}) is too low — re-declare cap."
        )
    elif flagged:
        verdict = "FLAG"
    else:
        verdict = "PASS"

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "paired",
        "max_tokens": eff_cap,
        "verdict": verdict,
        "flagged": flagged,
        "flags": {
            "cut_off_gt_2x_ref": cut_off_flag,
            "loop_gt_2x_ref": loop_flag,
            "reference_futility": ref_futility,
        },
        "futility_warning": futility_warning,
        "summary": cand_summary,
        "reference_summary": ref_summary,
        "per_prompt": cand_per_prompt,
        "reference_per_prompt": ref_per_prompt,
    }


def load_generation_records(path: Path | str) -> list[dict[str, Any]]:
    """Load generation records from a JSONL file or JSON list/object."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"{p}: empty input file")
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("records", "prompts", "items"):
            if isinstance(parsed.get(key), list):
                return parsed[key]
    raise ValueError(f"{p}: expected JSONL records, JSON list, or dict with records/prompts/items")


def load_loopchk_inputs(
    candidate_path: Path | str,
    reference_path: Path | str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load candidate (and optional reference) records, supporting paired JSON bundles."""
    if reference_path is not None:
        return load_generation_records(candidate_path), load_generation_records(reference_path)
    p = Path(candidate_path)
    raw = p.read_text(encoding="utf-8").strip()
    if p.suffix.lower() not in (".jsonl", ".ndjson"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "candidate" in parsed and "reference" in parsed:
            return list(parsed["candidate"]), list(parsed["reference"])
    return load_generation_records(p), None


def make_quant_loopchk_dry_fixture(
    *, max_tokens: int = DEFAULT_MAX_TOKENS
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic `(reference, candidate)` fixture covering looped, cut_off, wrong, ok."""
    loop_phrase = " ".join(f"check_step_{i}" for i in range(1, 31))
    loop_text = "<think>Initial setup x = 1. " + (" ".join([loop_phrase] * 21))

    reference = [
        {
            "prompt_id": "dry_loop",
            "prompt": "Compute the invariant value for system A.",
            "text": "<think>Solve system A cleanly.</think>\n\\boxed{42}",
            "n_tokens": 180,
            "stop_reason": "stop",
            "gold_answer": "42",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_cutoff",
            "prompt": "Find the minimal positive integer k satisfying P(k).",
            "text": "<think>Check small values k=1,2,3; pattern yields k=17.</think>\n\\boxed{17}",
            "n_tokens": 210,
            "stop_reason": "stop",
            "gold_answer": "17",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_wrong",
            "prompt": "Evaluate 2^8.",
            "text": "<think>2^8 = 16 * 16 = 256.</think>\n\\boxed{256}",
            "n_tokens": 160,
            "stop_reason": "stop",
            "gold_answer": "256",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_ok_math",
            "prompt": "Compute 10 * 10.",
            "text": "<think>10 * 10 = 100.</think>\n\\boxed{100}",
            "n_tokens": 150,
            "stop_reason": "stop",
            "gold_answer": "100",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_ok_mc",
            "prompt": "Which option is prime? (A) 4 (B) 9 (C) 11 (D) 15",
            "text": "<think>11 has no divisors other than 1 and 11.</think>\nANSWER: C",
            "n_tokens": 140,
            "stop_reason": "stop",
            "gold_answer": "C",
            "max_tokens": max_tokens,
        },
    ]

    candidate = [
        {
            "prompt_id": "dry_loop",
            "prompt": reference[0]["prompt"],
            "completion": loop_text,
            "n_tokens": max_tokens,
            "finish_reason": "length",
            "gold_answer": "42",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_cutoff",
            "prompt": reference[1]["prompt"],
            "completion": (
                "<think>"
                + " ".join(
                    f"Case {i}: testing remainder {i * 7 % 19} does not resolve."
                    for i in range(1, 35)
                )
            ),
            "n_tokens": max_tokens,
            "finish_reason": "length",
            "gold_answer": "17",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_wrong",
            "prompt": reference[2]["prompt"],
            "completion": "<think>2^8 = 16 * 16 = 255.</think>\n\\boxed{255}",
            "n_tokens": 195,
            "finish_reason": "stop",
            "gold_answer": "256",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_ok_math",
            "prompt": reference[3]["prompt"],
            "completion": "<think>Multiply 10 by 10 to get 100.</think>\n\\boxed{100}",
            "n_tokens": 165,
            "finish_reason": "stop",
            "gold_answer": "100",
            "max_tokens": max_tokens,
        },
        {
            "prompt_id": "dry_ok_mc",
            "prompt": reference[4]["prompt"],
            "completion": "<think>Only 11 is prime.</think>\n\\boxed{C}",
            "n_tokens": 148,
            "finish_reason": "stop",
            "gold_answer": "C",
            "max_tokens": max_tokens,
        },
    ]
    return reference, candidate


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_canary_demo() -> dict[str, Any]:
    ref_g = [
        make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=12, spacer_len=25, wrong=False)
        for i in range(5)
    ]
    cand_g = [
        make_synthetic_looping_canary(prompt_id="p0", repeats=22, wrong=True),
        *[
            make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=12, spacer_len=25, wrong=False)
            for i in range(1, 5)
        ],
    ]
    ref_s = [
        make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=10, spacer_len=20, wrong=False)
        for i in range(5)
    ]
    cand_s = [
        make_benign_math_fixture(prompt_id=f"p{i}", motif_repeats=14, spacer_len=20, wrong=False)
        for i in range(5)
    ]
    tf_ref, tf_cand = make_kld_h80_fixture(n_tokens=100)
    return evaluate_dual_temperature_gate(
        greedy_ref=ref_g,
        greedy_cand=cand_g,
        serving_ref=ref_s,
        serving_cand=cand_s,
        teacher_forced_pairs=[(tf_ref, tf_cand)],
    )


def _add_score_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--candidate",
        "--input",
        dest="candidate",
        type=Path,
        default=None,
        help="Candidate generation JSONL/JSON (or paired JSON with reference & candidate)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference (Q8_0/BF16) generation JSONL/JSON",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"Fixed generation cap (defaults to record cap, or {DEFAULT_MAX_TOKENS} in --dry-fixture)",
    )
    parser.add_argument(
        "--dry-fixture",
        action="store_true",
        help="Run deterministic zero-inference dry fixture covering looped/cut_off/wrong/ok",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional output receipt JSON path")
    parser.add_argument(
        "--fail-on-flag",
        action="store_true",
        help="Exit with code 2 if verdict is FLAG or REDECLARE_CAP",
    )


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Score a single-T or dual-T JSON capture file")
    p_an.add_argument("input_json", type=Path, help="Input capture JSON file")
    p_an.add_argument("--out", type=Path, default=None, help="Optional output receipt JSON path")
    p_an.add_argument("--kld-max", type=float, default=0.03)
    p_an.add_argument("--external-kld", type=float, default=None)
    p_an.add_argument("--min-trace-frac", type=float, default=DEFAULT_MIN_TRACE_FRAC)

    p_demo = sub.add_parser("canary-demo", help="Run zero-GPU synthetic canary demo and emit receipt")
    p_demo.add_argument("--out", type=Path, default=None)

    p_score = sub.add_parser(
        "score",
        help="Score candidate (and optional reference) JSONL/JSON generation records (QUANT-LOOPCHK-1)",
    )
    _add_score_arguments(p_score)

    p_guard = sub.add_parser(
        "reasoning-guard", help="Require paired 8K/32K/65K+ and actual-depth reasoning coverage"
    )
    p_guard.add_argument("--candidate", type=Path, required=True, help="Candidate JSON/JSONL")
    p_guard.add_argument("--reference", type=Path, help="High-precision reference JSON/JSONL")
    p_guard.add_argument("--out", type=Path, help="Optional output receipt JSON path")

    if raw_argv and raw_argv[0] not in (
        "analyze", "canary-demo", "score", "reasoning-guard", "-h", "--help"
    ):
        raw_argv = ["score", *raw_argv]

    args = ap.parse_args(raw_argv)
    exit_code = 0

    if args.cmd == "canary-demo":
        receipt = _run_canary_demo()
    elif args.cmd == "reasoning-guard":
        cand_recs, ref_recs = load_loopchk_inputs(args.candidate, args.reference)
        receipt = evaluate_reasoning_accuracy_guard(ref_recs or [], cand_recs, stratified=True)
        if receipt["status"] == "FAIL":
            exit_code = 2
    elif args.cmd == "score":
        if args.dry_fixture:
            cap = args.max_tokens if args.max_tokens is not None else DEFAULT_MAX_TOKENS
            ref_recs, cand_recs = make_quant_loopchk_dry_fixture(max_tokens=cap)
            receipt = evaluate_quant_loopchk(cand_recs, ref_recs, max_tokens=cap)
        elif args.candidate is not None:
            cand_recs, ref_recs = load_loopchk_inputs(args.candidate, args.reference)
            receipt = evaluate_quant_loopchk(
                cand_recs, ref_recs, max_tokens=args.max_tokens
            )
        else:
            ap.error("score requires either --dry-fixture or --candidate <path>")
            return 2
        if args.fail_on_flag and receipt.get("verdict") in ("FLAG", "REDECLARE_CAP"):
            exit_code = 2
    else:
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        th = GateThresholds(kld_max=args.kld_max, min_trace_frac=args.min_trace_frac)
        if "greedy" in data and "serving" in data:
            tf = data.get("teacher_forced_pairs")
            tf_pairs = [(p["reference"], p["candidate"]) for p in tf] if tf else None
            receipt = evaluate_dual_temperature_gate(
                greedy_ref=data["greedy"]["reference"],
                greedy_cand=data["greedy"]["candidate"],
                serving_ref=data["serving"]["reference"],
                serving_cand=data["serving"]["candidate"],
                greedy_temp=float(data["greedy"].get("temperature", 0.0)),
                serving_temp=float(data["serving"].get("temperature", 0.7)),
                teacher_forced_pairs=tf_pairs,
                external_kld=args.external_kld if args.external_kld is not None else data.get("external_kld"),
                thresholds=th,
            )
        else:
            tf = data.get("teacher_forced_pairs")
            tf_pairs = [(p["reference"], p["candidate"]) for p in tf] if tf else None
            receipt = evaluate_arm_pair(
                data["reference"],
                data["candidate"],
                temperature=data.get("temperature"),
                teacher_forced_pairs=tf_pairs,
                external_kld=args.external_kld if args.external_kld is not None else data.get("external_kld"),
                thresholds=th,
            )

    rendered = json.dumps(receipt, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
