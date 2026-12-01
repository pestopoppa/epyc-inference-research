#!/usr/bin/env python3
"""Deterministic, non-inference offline evaluator for STT3 (acceptance gate) & STT7 (latency/RTF model).

Implements the offline verification slice for ``handoffs/active/speech-and-multimodal.md``
(``INF-79``, ``CS-8.STT3``, ``P-STT-1``, ``P-STT-2``, ``P-STT-REL-1``):

1. **STT3 Acceptance & Parity Gate** (``evaluate_stt3_gate``):
   - Reuses pinned ``stt_norm/v1`` / ``stt_norm/v2`` partner-blind normalization and
     exact Levenshtein alignment from ``scripts/speech/stt_bakeoff/``.
   - Pooled corpus WER (with utterance-level 95% percentile bootstrap CI) and pooled
     corpus CER (never unweighted per-utterance averages).
   - Categorical failure refusal: zero ``empty`` transcripts, zero ``decode_error``
     rows, zero ``repetition_loop`` / n-gram hallucination loops, and zero silent
     tail drops on pause-rich clips (``CS-8.STT3``).
   - Speed gate: audio-weighted aggregate RTF, p95 RTF, p95 latency (ms), and
     per-duration-stratum speed reporting (``<5s``, ``5-10s``, ``10-20s``, ``>=20s``)
     subject to lexicographic correctness-first gating (``P-STT-REL-1``).
   - Frozen ``whisper.cpp`` ``production-speech-v1`` parity gate: verifies frozen
     branch/commit/ggml pin, computes per-language paired ΔWER 95% bootstrap CI
     (requiring 0 inside CI in every language), and tracks token-identical fraction.

2. **STT7 Duration-to-Latency & RTF Prediction Verifier** (``evaluate_stt7_model``):
   - Analytical or OLS-fitted linear latency model ``wall_s = a + b * audio_s`` and
     derived hyperbolic RTF curve ``rtf(audio_s) = a / audio_s + b`` (``P-STT-2``).
   - Computes MAE, RMSE, MAPE, R^2, p95/max absolute error, and bias for both
     latency (seconds) and RTF, overall and per duration stratum.
   - Out-of-distribution (OOD) duration detection against the calibration duration
     range and single-window ceiling, plus OLS slope-drift and intercept-drift checks.

Zero inference, zero live server calls, zero writes to frozen speech trees.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.kernel_rnd.autokernel import schemas as _ak_schemas  # noqa: E402
from scripts.kernel_rnd.autokernel.adapters import whisper_stt  # noqa: E402
from scripts.speech.stt_bakeoff import align, scorer, stt_norm  # noqa: E402

CONTRACT_VERSION = "epyc.stt3_stt7_offline_eval.v1"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
MAX_FLOAT_DECIMALS = 6

FROZEN_WHISPER_BRANCH = whisper_stt.FROZEN_BRANCH
FROZEN_WHISPER_COMMIT = whisper_stt.FROZEN_COMMIT
FROZEN_WHISPER_GGML_VERSION = whisper_stt.GGML_GENERATION
FROZEN_WHISPER_STABLE_PATH = whisper_stt.STABLE_PATH

REQUIRED_PARITY_LANGUAGES: tuple[str, ...] = ("en", "it", "de", "fr")
SUPPORTED_NORMALISERS: tuple[str, ...] = (stt_norm.NORMALISER_ID, stt_norm.V2_CANDIDATE_ID)
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 42

DURATION_STRATA: tuple[tuple[str, float, float], ...] = (
    ("<5s", 0.0, 5.0),
    ("5-10s", 5.0, 10.0),
    ("10-20s", 10.0, 20.0),
    (">=20s", 20.0, math.inf),
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LONG_DIGIT_RE = re.compile(r"(?<![0-9a-fA-F])\d{12,19}(?![0-9a-fA-F])")
_RAW_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_STANDALONE_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_VIDYA_BELIEF_RE = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)


class STT3STT7EvalError(ValueError):
    """Fail-closed error raised on malformed, degenerate, or non-finite inputs."""


# ---------------------------------------------------------------------------
# Hygiene, numeric guards & deterministic hashing
# ---------------------------------------------------------------------------


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise STT3STT7EvalError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise STT3STT7EvalError(f"{name} must be finite, got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise STT3STT7EvalError(f"{name} must be > 0, got {fval!r}")
    if min_value is not None and fval < min_value:
        raise STT3STT7EvalError(f"{name} must be >= {min_value}, got {fval!r}")
    return fval


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise STT3STT7EvalError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise STT3STT7EvalError(f"{name} must be a bool, got {value!r}")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise STT3STT7EvalError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def _validate_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise STT3STT7EvalError(f"{name} must be a 64-char lowercase hex sha256, got {value!r}")
    if _ak_schemas.is_placeholder_digest(value):
        raise STT3STT7EvalError(f"{name} is a placeholder digest: {value!r}")
    return value


def round_floats(obj: Any, ndigits: int = MAX_FLOAT_DECIMALS) -> Any:
    """Recursively round finite floats to <= ndigits decimals and normalize -0.0."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise STT3STT7EvalError(f"Non-finite float encountered during serialization: {obj!r}")
        rounded = round(obj, ndigits)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, dict):
        return {str(k): round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(item, ndigits) for item in obj]
    return obj


def check_json_hygiene(payload: Any) -> list[str]:
    """Verify receipt hygiene: finite <=6dp floats, zero /tmp/, zero belief tags, zero 12-19d."""
    violations: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
            elif abs(node - round(node, MAX_FLOAT_DECIMALS)) > 1e-12:
                violations.append(f"float_exceeds_{MAX_FLOAT_DECIMALS}_decimals:{path}={node!r}")
        elif isinstance(node, int):
            if 10**11 <= abs(node) < 10**19:
                violations.append(f"contains_12_to_19_digit_int:{path}")
        elif isinstance(node, str):
            is_hex64 = bool(_SHA256_RE.match(node))
            if not is_hex64 and (
                _RAW_LONG_DIGIT_RE.search(node) or _STANDALONE_DIGIT_RE.search(node)
            ):
                violations.append(f"contains_12_to_19_digit_str:{path}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")
    serialized = json.dumps(payload, sort_keys=True)
    if "/tmp/" in serialized:
        violations.append("forbidden_tmp_path")
    if _VIDYA_BELIEF_RE.search(serialized):
        violations.append("forbidden_vidya_belief_tag")
    if _LONG_DIGIT_RE.search(serialized):
        violations.append("contains_12_to_19_digit_token")
    return sorted(set(violations))


def deterministic_sha256(obj: Any) -> str:
    """Return canonical JSON SHA-256 digest."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile over sorted values (q in [0, 100])."""
    if not sorted_vals:
        raise STT3STT7EvalError("percentile of empty sequence")
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _duration_stratum(audio_duration_s: float) -> str:
    for label, lo, hi in DURATION_STRATA:
        if lo <= audio_duration_s < hi:
            return label
    return ">=20s"


# ---------------------------------------------------------------------------
# STT3 Data Structures & Gate Logic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmIdentity:
    """Pinned STT runner/arm metadata for candidate or frozen reference."""

    arm_id: str
    runner_id: str
    runner_commit: str
    branch: str
    ggml_version: str
    model_id: str = "whisper-large-v3-turbo"
    quant: str = "f16"
    device: str = "cpu"
    kv_dtype: str = "f16"
    temperature: float = 0.0
    beam_size: int = 1
    best_of: int = 1
    vad_enabled: bool = False
    prompt_enabled: bool = False
    served_from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "runner_id": self.runner_id,
            "runner_commit": self.runner_commit,
            "branch": self.branch,
            "ggml_version": self.ggml_version,
            "model_id": self.model_id,
            "quant": self.quant,
            "device": self.device,
            "kv_dtype": self.kv_dtype,
            "temperature": self.temperature,
            "beam_size": self.beam_size,
            "best_of": self.best_of,
            "vad_enabled": self.vad_enabled,
            "prompt_enabled": self.prompt_enabled,
            "served_from_cache": self.served_from_cache,
        }


@dataclass(frozen=True)
class STT3UtteranceRecord:
    """Single STT utterance observation for offline STT3 gating."""

    utterance_id: str
    language: str
    reference_raw: str
    hypothesis_raw: str
    audio_duration_s: float
    wall_time_s: float
    pcm_sha256: str
    decode_status: str = "ok"
    is_pause_clip: bool = False
    tail_reference_raw: str = ""
    token_ids: tuple[int, ...] | None = None
    rewritten_with_reference: bool = False


@dataclass(frozen=True)
class STT3Thresholds:
    """Predeclared acceptance gate thresholds for STT3."""

    max_wer_pct: float = 10.0
    max_cer_pct: float = 5.0
    max_rtf: float = 0.50
    max_p95_rtf: float = 0.50
    max_p95_latency_ms: float = 2000.0
    max_empty_count: int = 0
    max_repetition_loop_count: int = 0
    max_decode_error_count: int = 0
    max_silent_tail_drop_count: int = 0
    max_consecutive_unigram_repeat: int = 5
    max_ngram_repeat_count: int = 4
    envelope_margin: float = 1.0
    require_frozen_reference_pin: bool = True
    require_paired_ci_contains_zero: bool = True
    require_all_parity_languages: bool = False
    min_token_identical_fraction: float = 0.0
    max_abs_cer_delta_pp: float = 2.0
    normaliser_id: str = stt_norm.NORMALISER_ID
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_wer_pct": self.max_wer_pct,
            "max_cer_pct": self.max_cer_pct,
            "max_rtf": self.max_rtf,
            "max_p95_rtf": self.max_p95_rtf,
            "max_p95_latency_ms": self.max_p95_latency_ms,
            "max_empty_count": self.max_empty_count,
            "max_repetition_loop_count": self.max_repetition_loop_count,
            "max_decode_error_count": self.max_decode_error_count,
            "max_silent_tail_drop_count": self.max_silent_tail_drop_count,
            "max_consecutive_unigram_repeat": self.max_consecutive_unigram_repeat,
            "max_ngram_repeat_count": self.max_ngram_repeat_count,
            "envelope_margin": self.envelope_margin,
            "require_frozen_reference_pin": self.require_frozen_reference_pin,
            "require_paired_ci_contains_zero": self.require_paired_ci_contains_zero,
            "require_all_parity_languages": self.require_all_parity_languages,
            "min_token_identical_fraction": self.min_token_identical_fraction,
            "max_abs_cer_delta_pp": self.max_abs_cer_delta_pp,
            "normaliser_id": self.normaliser_id,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": self.bootstrap_seed,
        }


def parse_arm_identity(raw: Mapping[str, Any], *, label: str = "arm") -> ArmIdentity:
    """Parse and validate an ArmIdentity mapping fail-closed."""
    if not isinstance(raw, Mapping):
        raise STT3STT7EvalError(f"{label} must be a mapping")
    return ArmIdentity(
        arm_id=_require_nonempty_str(raw.get("arm_id"), f"{label}.arm_id"),
        runner_id=_require_nonempty_str(raw.get("runner_id"), f"{label}.runner_id"),
        runner_commit=_require_nonempty_str(raw.get("runner_commit"), f"{label}.runner_commit"),
        branch=_require_nonempty_str(raw.get("branch"), f"{label}.branch"),
        ggml_version=_require_nonempty_str(raw.get("ggml_version"), f"{label}.ggml_version"),
        model_id=_require_nonempty_str(
            raw.get("model_id", "whisper-large-v3-turbo"), f"{label}.model_id"
        ),
        quant=_require_nonempty_str(raw.get("quant", "f16"), f"{label}.quant"),
        device=_require_nonempty_str(raw.get("device", "cpu"), f"{label}.device"),
        kv_dtype=_require_nonempty_str(raw.get("kv_dtype", "f16"), f"{label}.kv_dtype"),
        temperature=_require_finite_float(
            raw.get("temperature", 0.0), f"{label}.temperature", min_value=0.0
        ),
        beam_size=_require_int(raw.get("beam_size", 1), f"{label}.beam_size", minimum=1),
        best_of=_require_int(raw.get("best_of", 1), f"{label}.best_of", minimum=1),
        vad_enabled=_require_bool(raw.get("vad_enabled", False), f"{label}.vad_enabled"),
        prompt_enabled=_require_bool(raw.get("prompt_enabled", False), f"{label}.prompt_enabled"),
        served_from_cache=_require_bool(
            raw.get("served_from_cache", False), f"{label}.served_from_cache"
        ),
    )


def parse_stt3_utterance(raw: Mapping[str, Any], *, idx: int = 0) -> STT3UtteranceRecord:
    """Parse and validate a single STT3 utterance record fail-closed."""
    if not isinstance(raw, Mapping):
        raise STT3STT7EvalError(f"utterance[{idx}] must be a mapping")
    uid = _require_nonempty_str(raw.get("utterance_id"), f"utterance[{idx}].utterance_id")
    lang = _require_nonempty_str(raw.get("language"), f"utterance[{idx}].language")
    ref_raw = raw.get("reference_raw")
    if not isinstance(ref_raw, str) or not ref_raw.strip():
        raise STT3STT7EvalError(f"utterance[{uid}].reference_raw must be a non-empty string")
    hyp_raw = raw.get("hypothesis_raw")
    if not isinstance(hyp_raw, str):
        raise STT3STT7EvalError(f"utterance[{uid}].hypothesis_raw must be a str")
    rewritten = _require_bool(
        raw.get("rewritten_with_reference", False),
        f"utterance[{uid}].rewritten_with_reference",
    )
    if rewritten:
        raise scorer.ReferenceAwareRewriteRefused(
            f"utterance {uid!r} declares rewritten_with_reference=True and is refused"
        )
    decode_status = raw.get("decode_status", "ok")
    if decode_status not in scorer.DECODE_STATUSES:
        raise STT3STT7EvalError(
            f"utterance[{uid}].decode_status must be in {scorer.DECODE_STATUSES}, "
            f"got {decode_status!r}"
        )
    audio_dur = _require_finite_float(
        raw.get("audio_duration_s"), f"utterance[{uid}].audio_duration_s", strictly_positive=True
    )
    wall_s = _require_finite_float(
        raw.get("wall_time_s"), f"utterance[{uid}].wall_time_s", min_value=0.0
    )
    pcm_sha = _validate_sha256(raw.get("pcm_sha256"), f"utterance[{uid}].pcm_sha256")
    is_pause = _require_bool(raw.get("is_pause_clip", False), f"utterance[{uid}].is_pause_clip")
    tail_ref = raw.get("tail_reference_raw", "")
    if not isinstance(tail_ref, str):
        raise STT3STT7EvalError(f"utterance[{uid}].tail_reference_raw must be a str")
    raw_tids = raw.get("token_ids")
    token_ids: tuple[int, ...] | None = None
    if raw_tids is not None:
        if not isinstance(raw_tids, (list, tuple)):
            raise STT3STT7EvalError(f"utterance[{uid}].token_ids must be a list/tuple of ints")
        token_ids = tuple(
            _require_int(t, f"utterance[{uid}].token_ids[{ti}]", minimum=0)
            for ti, t in enumerate(raw_tids)
        )
    return STT3UtteranceRecord(
        utterance_id=uid,
        language=lang,
        reference_raw=ref_raw,
        hypothesis_raw=hyp_raw,
        audio_duration_s=audio_dur,
        wall_time_s=wall_s,
        pcm_sha256=pcm_sha,
        decode_status=decode_status,
        is_pause_clip=is_pause,
        tail_reference_raw=tail_ref,
        token_ids=token_ids,
        rewritten_with_reference=rewritten,
    )


def parse_stt3_thresholds(raw: Mapping[str, Any] | None) -> STT3Thresholds:
    """Parse optional STT3 threshold overrides fail-closed."""
    if raw is None:
        return STT3Thresholds()
    if not isinstance(raw, Mapping):
        raise STT3STT7EvalError("stt3.thresholds must be a mapping")
    defaults = STT3Thresholds()
    norm_id = raw.get("normaliser_id", defaults.normaliser_id)
    if norm_id not in SUPPORTED_NORMALISERS:
        raise STT3STT7EvalError(
            f"normaliser_id must be one of {SUPPORTED_NORMALISERS}, got {norm_id!r}"
        )
    return STT3Thresholds(
        max_wer_pct=_require_finite_float(
            raw.get("max_wer_pct", defaults.max_wer_pct), "max_wer_pct", min_value=0.0
        ),
        max_cer_pct=_require_finite_float(
            raw.get("max_cer_pct", defaults.max_cer_pct), "max_cer_pct", min_value=0.0
        ),
        max_rtf=_require_finite_float(
            raw.get("max_rtf", defaults.max_rtf), "max_rtf", strictly_positive=True
        ),
        max_p95_rtf=_require_finite_float(
            raw.get("max_p95_rtf", defaults.max_p95_rtf), "max_p95_rtf", strictly_positive=True
        ),
        max_p95_latency_ms=_require_finite_float(
            raw.get("max_p95_latency_ms", defaults.max_p95_latency_ms),
            "max_p95_latency_ms",
            strictly_positive=True,
        ),
        max_empty_count=_require_int(
            raw.get("max_empty_count", defaults.max_empty_count), "max_empty_count", minimum=0
        ),
        max_repetition_loop_count=_require_int(
            raw.get("max_repetition_loop_count", defaults.max_repetition_loop_count),
            "max_repetition_loop_count",
            minimum=0,
        ),
        max_decode_error_count=_require_int(
            raw.get("max_decode_error_count", defaults.max_decode_error_count),
            "max_decode_error_count",
            minimum=0,
        ),
        max_silent_tail_drop_count=_require_int(
            raw.get("max_silent_tail_drop_count", defaults.max_silent_tail_drop_count),
            "max_silent_tail_drop_count",
            minimum=0,
        ),
        max_consecutive_unigram_repeat=_require_int(
            raw.get("max_consecutive_unigram_repeat", defaults.max_consecutive_unigram_repeat),
            "max_consecutive_unigram_repeat",
            minimum=2,
        ),
        max_ngram_repeat_count=_require_int(
            raw.get("max_ngram_repeat_count", defaults.max_ngram_repeat_count),
            "max_ngram_repeat_count",
            minimum=2,
        ),
        envelope_margin=_require_finite_float(
            raw.get("envelope_margin", defaults.envelope_margin),
            "envelope_margin",
            strictly_positive=True,
        ),
        require_frozen_reference_pin=_require_bool(
            raw.get("require_frozen_reference_pin", defaults.require_frozen_reference_pin),
            "require_frozen_reference_pin",
        ),
        require_paired_ci_contains_zero=_require_bool(
            raw.get("require_paired_ci_contains_zero", defaults.require_paired_ci_contains_zero),
            "require_paired_ci_contains_zero",
        ),
        require_all_parity_languages=_require_bool(
            raw.get("require_all_parity_languages", defaults.require_all_parity_languages),
            "require_all_parity_languages",
        ),
        min_token_identical_fraction=_require_finite_float(
            raw.get("min_token_identical_fraction", defaults.min_token_identical_fraction),
            "min_token_identical_fraction",
            min_value=0.0,
        ),
        max_abs_cer_delta_pp=_require_finite_float(
            raw.get("max_abs_cer_delta_pp", defaults.max_abs_cer_delta_pp),
            "max_abs_cer_delta_pp",
            min_value=0.0,
        ),
        normaliser_id=norm_id,
        bootstrap_resamples=_require_int(
            raw.get("bootstrap_resamples", defaults.bootstrap_resamples),
            "bootstrap_resamples",
            minimum=10,
        ),
        bootstrap_seed=_require_int(
            raw.get("bootstrap_seed", defaults.bootstrap_seed), "bootstrap_seed", minimum=0
        ),
    )


def verify_frozen_whisper_reference_pin(ref_arm: ArmIdentity) -> dict[str, Any]:
    """Verify frozen whisper.cpp production-speech-v1 identity and no-cache rule."""
    reasons: list[str] = []
    if ref_arm.branch != FROZEN_WHISPER_BRANCH:
        reasons.append(
            f"reference branch {ref_arm.branch!r} != frozen {FROZEN_WHISPER_BRANCH!r}"
        )
    if ref_arm.runner_commit != FROZEN_WHISPER_COMMIT:
        reasons.append(
            f"reference commit {ref_arm.runner_commit!r} != frozen {FROZEN_WHISPER_COMMIT!r}"
        )
    if ref_arm.ggml_version != FROZEN_WHISPER_GGML_VERSION:
        reasons.append(
            f"reference ggml_version {ref_arm.ggml_version!r} != frozen "
            f"{FROZEN_WHISPER_GGML_VERSION!r}"
        )
    if ref_arm.served_from_cache:
        reasons.append("reference arm served_from_cache=True is forbidden (P-STT-1 §1.6)")
    return {
        "passed": len(reasons) == 0,
        "expected_branch": FROZEN_WHISPER_BRANCH,
        "expected_commit": FROZEN_WHISPER_COMMIT,
        "expected_ggml_version": FROZEN_WHISPER_GGML_VERSION,
        "expected_stable_path": FROZEN_WHISPER_STABLE_PATH,
        "observed_branch": ref_arm.branch,
        "observed_commit": ref_arm.runner_commit,
        "observed_ggml_version": ref_arm.ggml_version,
        "served_from_cache": ref_arm.served_from_cache,
        "reasons": reasons,
    }


def detect_hallucination_loop(
    hyp_tokens: Sequence[str],
    ref_tokens: Sequence[str],
    *,
    anchor_envelope: float | None = None,
    max_consecutive_unigram_repeat: int = 5,
    max_ngram_repeat_count: int = 4,
) -> tuple[bool, str | None]:
    """Detect token-ratio blowup (P-STT-1 §1.5) or consecutive/dominant n-gram loops."""
    if not hyp_tokens:
        return False, None

    if anchor_envelope is not None and ref_tokens:
        ratio = len(hyp_tokens) / len(ref_tokens)
        if ratio > anchor_envelope:
            return True, f"hyp_to_ref_ratio_exceeds_envelope:{ratio:.4f}>{anchor_envelope:.4f}"

    # Consecutive identical unigram run.
    run_len = 1
    for i in range(1, len(hyp_tokens)):
        if hyp_tokens[i] == hyp_tokens[i - 1]:
            run_len += 1
            if run_len >= max_consecutive_unigram_repeat:
                return True, f"consecutive_unigram_repeat:{hyp_tokens[i]!r}x{run_len}"
        else:
            run_len = 1

    # Consecutive multi-token n-gram loop (n in 2..6).
    n_hyp = len(hyp_tokens)
    for n in range(2, min(6, n_hyp // max_ngram_repeat_count) + 1):
        for start in range(0, n_hyp - n * max_ngram_repeat_count + 1):
            gram = tuple(hyp_tokens[start : start + n])
            reps = 1
            pos = start + n
            while pos + n <= n_hyp and tuple(hyp_tokens[pos : pos + n]) == gram:
                reps += 1
                pos += n
            if reps >= max_ngram_repeat_count:
                return True, f"consecutive_{n}gram_repeat:{' '.join(gram)!r}x{reps}"

    # Dominant non-adjacent n-gram repetition on longer hallucinations.
    if n_hyp >= 8:
        for n in (2, 3):
            counts: dict[tuple[str, ...], int] = {}
            for start in range(0, n_hyp - n + 1):
                gram = tuple(hyp_tokens[start : start + n])
                counts[gram] = counts.get(gram, 0) + 1
            if counts:
                top_gram, top_cnt = max(counts.items(), key=lambda kv: kv[1])
                if top_cnt >= max_ngram_repeat_count and (top_cnt * n) / n_hyp >= 0.60:
                    return True, f"dominant_{n}gram_hallucination:{' '.join(top_gram)!r}x{top_cnt}"

    return False, None


def detect_silent_tail_drop(
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
    *,
    is_pause_clip: bool,
    tail_ref_tokens: Sequence[str] | None = None,
) -> tuple[bool, str | None]:
    """Detect CS-8.STT3 silent tail drops on pause-rich clips (issue-89 class)."""
    if not is_pause_clip or not ref_tokens:
        return False, None
    if not hyp_tokens:
        return True, "empty_hypothesis_on_pause_clip"

    al = align.align(ref_tokens, hyp_tokens)
    if tail_ref_tokens:
        k = len(tail_ref_tokens)
        if k > len(ref_tokens):
            raise STT3STT7EvalError("tail_reference_raw exceeds reference token length")
        if list(ref_tokens[-k:]) != list(tail_ref_tokens):
            raise STT3STT7EvalError(
                "tail_reference_raw normalized tokens do not match suffix of reference_raw"
            )
        tail_start_idx = len(ref_tokens) - k
        tail_ops = [
            p.op
            for p in al.pairs
            if p.ref_idx is not None and p.ref_idx >= tail_start_idx
        ]
        if tail_ops and all(op == align.DEL for op in tail_ops):
            return True, f"silent_tail_drop:all_{k}_post_pause_tokens_deleted"
        return False, None

    # Fallback heuristic when explicit tail_reference_raw is not supplied:
    # trailing contiguous deletions of >= 2 tokens and >= 25% of reference.
    trailing_del = 0
    for p in reversed(al.pairs):
        if p.op == align.DEL:
            trailing_del += 1
        else:
            break
    if trailing_del >= 2 and trailing_del / len(ref_tokens) >= 0.25:
        return True, f"silent_tail_drop:trailing_deletions={trailing_del}/{len(ref_tokens)}"
    return False, None


def _score_stt3_arm(
    utterances: Sequence[STT3UtteranceRecord],
    *,
    thresholds: STT3Thresholds,
    anchor_envelope: float | None,
) -> dict[str, Any]:
    """Score one arm's utterance records for WER, CER, taxonomy, tail drops, and speed."""
    spec = stt_norm.get_normaliser(thresholds.normaliser_id)
    taxonomy = {c: 0 for c in whisper_stt.FAILURE_CLASSES}
    per_utt: list[dict[str, Any]] = []

    for u in utterances:
        ref = spec.normalise(u.reference_raw, u.language, side=stt_norm.REFERENCE)
        if not ref.tokens:
            raise STT3STT7EvalError(
                f"utterance {u.utterance_id!r} normalizes reference to empty tokens"
            )
        hyp = spec.normalise(u.hypothesis_raw, u.language, side=stt_norm.HYPOTHESIS)
        al = align.align(ref.tokens, hyp.tokens)

        ref_chars = list(ref.text)
        hyp_chars = list(hyp.text)
        char_errors = align.edit_distance(ref_chars, hyp_chars)
        if not ref_chars:
            raise STT3STT7EvalError(f"utterance {u.utterance_id!r} has empty normalized chars")

        ratio = len(hyp.tokens) / len(ref.tokens)
        loop_detected, loop_reason = detect_hallucination_loop(
            hyp.tokens,
            ref.tokens,
            anchor_envelope=anchor_envelope,
            max_consecutive_unigram_repeat=thresholds.max_consecutive_unigram_repeat,
            max_ngram_repeat_count=thresholds.max_ngram_repeat_count,
        )
        tail_tokens: list[str] | None = None
        if u.tail_reference_raw:
            tail_norm = spec.normalise(u.tail_reference_raw, u.language, side=stt_norm.REFERENCE)
            tail_tokens = list(tail_norm.tokens)
        tail_drop, tail_reason = detect_silent_tail_drop(
            ref.tokens,
            hyp.tokens,
            is_pause_clip=u.is_pause_clip,
            tail_ref_tokens=tail_tokens,
        )

        unknown_markers = list(ref.unknown_markers + hyp.unknown_markers)
        numeral_uncovered = list(ref.numeral_uncovered + hyp.numeral_uncovered)
        if u.decode_status != "ok":
            cls = "decode_error"
        elif unknown_markers:
            cls = "unknown_marker"
        elif numeral_uncovered:
            cls = "numeral_uncovered"
        elif not hyp.tokens:
            cls = "empty"
        elif loop_detected:
            cls = "repetition_loop"
        else:
            cls = "ok"
        taxonomy[cls] += 1

        rtf = u.wall_time_s / u.audio_duration_s
        latency_ms = u.wall_time_s * 1000.0
        per_utt.append(
            {
                "utterance_id": u.utterance_id,
                "pcm_sha256": u.pcm_sha256,
                "language": u.language,
                "class": cls,
                "errors": al.errors,
                "substitutions": al.substitutions,
                "deletions": al.deletions,
                "insertions": al.insertions,
                "reference_tokens": len(ref.tokens),
                "hypothesis_tokens": len(hyp.tokens),
                "char_errors": char_errors,
                "reference_chars": len(ref_chars),
                "hyp_to_ref_ratio": ratio,
                "hallucination_loop_detected": loop_detected,
                "hallucination_reason": loop_reason,
                "is_pause_clip": u.is_pause_clip,
                "silent_tail_drop": tail_drop,
                "silent_tail_drop_reason": tail_reason,
                "audio_duration_s": u.audio_duration_s,
                "wall_time_s": u.wall_time_s,
                "latency_ms": latency_ms,
                "rtf": rtf,
                "duration_stratum": _duration_stratum(u.audio_duration_s),
                "normalised_ref_tokens": tuple(ref.tokens),
                "normalised_hyp_tokens": tuple(hyp.tokens),
                "token_ids": u.token_ids,
            }
        )

    ok_utts = [u for u in per_utt if u["class"] == "ok"]
    if ok_utts:
        errs = [u["errors"] for u in ok_utts]
        refs = [u["reference_tokens"] for u in ok_utts]
        pooled_wer_pct = whisper_stt.pooled_corpus_wer(errs, refs)
        wer_ci = list(
            scorer.bootstrap_pooled_wer(
                errs,
                refs,
                resamples=thresholds.bootstrap_resamples,
                seed=thresholds.bootstrap_seed,
            )
        )
        pooled_cer_pct = (
            100.0 * sum(u["char_errors"] for u in ok_utts) / sum(u["reference_chars"] for u in ok_utts)
        )
    else:
        pooled_wer_pct = None
        wer_ci = None
        pooled_cer_pct = None

    total_audio_s = sum(u["audio_duration_s"] for u in per_utt)
    total_wall_s = sum(u["wall_time_s"] for u in per_utt)
    aggregate_rtf = total_wall_s / total_audio_s
    rtfs = sorted(u["rtf"] for u in per_utt)
    lat_ms = sorted(u["latency_ms"] for u in per_utt)

    per_stratum: dict[str, Any] = {}
    for label, _, _ in DURATION_STRATA:
        sub = [u for u in per_utt if u["duration_stratum"] == label]
        if not sub:
            continue
        sub_rtfs = sorted(u["rtf"] for u in sub)
        sub_lats = sorted(u["latency_ms"] for u in sub)
        per_stratum[label] = {
            "n": len(sub),
            "aggregate_rtf": sum(u["wall_time_s"] for u in sub) / sum(u["audio_duration_s"] for u in sub),
            "rtf_p50": _percentile(sub_rtfs, 50.0),
            "rtf_p95": _percentile(sub_rtfs, 95.0),
            "latency_p50_ms": _percentile(sub_lats, 50.0),
            "latency_p95_ms": _percentile(sub_lats, 95.0),
        }

    return {
        "n_utterances": len(per_utt),
        "n_ok": len(ok_utts),
        "pooled_wer_pct": pooled_wer_pct,
        "pooled_wer_ci95_pct": wer_ci,
        "pooled_cer_pct": pooled_cer_pct,
        "taxonomy": taxonomy,
        "silent_tail_drop_count": sum(1 for u in per_utt if u["silent_tail_drop"]),
        "hallucination_loop_count": sum(1 for u in per_utt if u["hallucination_loop_detected"]),
        "total_audio_s": total_audio_s,
        "total_wall_s": total_wall_s,
        "aggregate_rtf": aggregate_rtf,
        "rtf_p50": _percentile(rtfs, 50.0),
        "rtf_p95": _percentile(rtfs, 95.0),
        "rtf_max": rtfs[-1],
        "latency_p50_ms": _percentile(lat_ms, 50.0),
        "latency_p95_ms": _percentile(lat_ms, 95.0),
        "latency_max_ms": lat_ms[-1],
        "per_duration_stratum": per_stratum,
        "per_utterance": per_utt,
    }


def evaluate_stt3_gate(
    *,
    candidate_arm: ArmIdentity,
    reference_arm: ArmIdentity,
    candidate_utterances: Sequence[STT3UtteranceRecord],
    reference_utterances: Sequence[STT3UtteranceRecord],
    thresholds: STT3Thresholds | None = None,
) -> dict[str, Any]:
    """Run deterministic offline STT3 acceptance + frozen whisper.cpp parity gate."""
    cfg = thresholds or STT3Thresholds()
    if not candidate_utterances or not reference_utterances:
        raise STT3STT7EvalError("STT3 requires non-empty candidate and reference utterances")
    if candidate_arm.served_from_cache:
        raise STT3STT7EvalError("candidate_arm.served_from_cache=True is forbidden (P-STT-1 §1.6)")

    cand_map = {u.utterance_id: u for u in candidate_utterances}
    ref_map = {u.utterance_id: u for u in reference_utterances}
    if len(cand_map) != len(candidate_utterances):
        raise STT3STT7EvalError("duplicate utterance_id in candidate_utterances")
    if len(ref_map) != len(reference_utterances):
        raise STT3STT7EvalError("duplicate utterance_id in reference_utterances")
    if set(cand_map) != set(ref_map):
        raise scorer.CorpusMismatch(
            f"candidate and reference utterance_id sets differ: "
            f"missing={sorted(set(ref_map) - set(cand_map))[:4]}, "
            f"extra={sorted(set(cand_map) - set(ref_map))[:4]}"
        )

    for uid in sorted(cand_map):
        cu, ru = cand_map[uid], ref_map[uid]
        if cu.pcm_sha256 != ru.pcm_sha256:
            raise scorer.CorpusMismatch(f"pcm_sha256 differs for utterance {uid!r}")
        if cu.language != ru.language:
            raise scorer.CorpusMismatch(f"language differs for utterance {uid!r}")
        if cu.reference_raw != ru.reference_raw:
            raise scorer.CorpusMismatch(f"reference_raw differs for utterance {uid!r}")

    # Verify normaliser contract and properties in-run (P-STT-1 §1.3).
    spec = stt_norm.get_normaliser(cfg.normaliser_id)
    if cfg.normaliser_id == stt_norm.NORMALISER_ID:
        contract = stt_norm.contract_check(cfg.normaliser_id)
        if contract.outcome != whisper_stt.schemas.PASS:
            raise scorer.WindowVoid(f"normaliser contract failed: {contract.reasons}")
    prop_texts: list[tuple[str, str]] = []
    for uid in sorted(cand_map):
        prop_texts.append((cand_map[uid].reference_raw, cand_map[uid].language))
        prop_texts.append((cand_map[uid].hypothesis_raw, cand_map[uid].language))
        prop_texts.append((ref_map[uid].hypothesis_raw, ref_map[uid].language))
    props = stt_norm.check_properties(prop_texts, cfg.normaliser_id)
    if props.check.outcome != whisper_stt.schemas.PASS:
        raise scorer.WindowVoid(f"normaliser properties failed: {props.check.reasons}")

    # Score frozen reference arm first without envelope, then derive anchor envelope.
    ordered_refs = [ref_map[uid] for uid in sorted(ref_map)]
    ordered_cands = [cand_map[uid] for uid in sorted(cand_map)]
    ref_summary_raw = _score_stt3_arm(ordered_refs, thresholds=cfg, anchor_envelope=None)
    anchor_ratios = [
        u["hyp_to_ref_ratio"]
        for u in ref_summary_raw["per_utterance"]
        if u["class"] == "ok" and u["hyp_to_ref_ratio"] > 0.0
    ]
    if anchor_ratios:
        derived_envelope = whisper_stt.derive_repetition_envelope(anchor_ratios) * cfg.envelope_margin
    else:
        derived_envelope = None

    ref_summary = _score_stt3_arm(ordered_refs, thresholds=cfg, anchor_envelope=derived_envelope)
    cand_summary = _score_stt3_arm(ordered_cands, thresholds=cfg, anchor_envelope=derived_envelope)

    pin_check = verify_frozen_whisper_reference_pin(reference_arm)

    # Per-language paired parity analysis (CS-8.STT3).
    cand_by_uid = {u["utterance_id"]: u for u in cand_summary["per_utterance"]}
    ref_by_uid = {u["utterance_id"]: u for u in ref_summary["per_utterance"]}
    languages = sorted({u.language for u in ordered_cands})
    per_language: dict[str, Any] = {}
    all_langs_ci_zero = True
    all_langs_cer_within_delta = True

    for lang in languages:
        lang_uids = [u.utterance_id for u in ordered_cands if u.language == lang]
        paired_uids = [
            uid
            for uid in lang_uids
            if cand_by_uid[uid]["class"] == "ok" and ref_by_uid[uid]["class"] == "ok"
        ]
        token_identical_uids = [
            uid
            for uid in lang_uids
            if cand_by_uid[uid]["normalised_hyp_tokens"] == ref_by_uid[uid]["normalised_hyp_tokens"]
        ]
        differing_uids = [uid for uid in lang_uids if uid not in set(token_identical_uids)]
        raw_id_pairs = [
            (cand_by_uid[uid]["token_ids"], ref_by_uid[uid]["token_ids"])
            for uid in lang_uids
            if cand_by_uid[uid]["token_ids"] is not None and ref_by_uid[uid]["token_ids"] is not None
        ]
        raw_tid_frac = (
            sum(1 for a, b in raw_id_pairs if a == b) / len(raw_id_pairs) if raw_id_pairs else None
        )

        if paired_uids:
            paired = scorer.paired_bootstrap_delta(
                [ref_by_uid[uid]["errors"] for uid in paired_uids],
                [cand_by_uid[uid]["errors"] for uid in paired_uids],
                [ref_by_uid[uid]["reference_tokens"] for uid in paired_uids],
                resamples=cfg.bootstrap_resamples,
                seed=cfg.bootstrap_seed,
            )
            ci_lo, ci_hi = paired["interval_pp"]
            ci_contains_zero = ci_lo <= 0.0 <= ci_hi
            cand_wer_lang = whisper_stt.pooled_corpus_wer(
                [cand_by_uid[uid]["errors"] for uid in paired_uids],
                [cand_by_uid[uid]["reference_tokens"] for uid in paired_uids],
            )
            ref_wer_lang = whisper_stt.pooled_corpus_wer(
                [ref_by_uid[uid]["errors"] for uid in paired_uids],
                [ref_by_uid[uid]["reference_tokens"] for uid in paired_uids],
            )
            cand_cer_lang = (
                100.0
                * sum(cand_by_uid[uid]["char_errors"] for uid in paired_uids)
                / sum(cand_by_uid[uid]["reference_chars"] for uid in paired_uids)
            )
            ref_cer_lang = (
                100.0
                * sum(ref_by_uid[uid]["char_errors"] for uid in paired_uids)
                / sum(ref_by_uid[uid]["reference_chars"] for uid in paired_uids)
            )
            cer_delta_pp = cand_cer_lang - ref_cer_lang
            if abs(cer_delta_pp) > cfg.max_abs_cer_delta_pp:
                all_langs_cer_within_delta = False
        else:
            paired = None
            ci_contains_zero = False
            cand_wer_lang = None
            ref_wer_lang = None
            cand_cer_lang = None
            ref_cer_lang = None
            cer_delta_pp = None
            all_langs_cer_within_delta = False

        if not ci_contains_zero:
            all_langs_ci_zero = False

        per_language[lang] = {
            "n_utterances": len(lang_uids),
            "n_paired_ok": len(paired_uids),
            "n_unpaired_excluded": len(lang_uids) - len(paired_uids),
            "candidate_wer_pct": cand_wer_lang,
            "reference_wer_pct": ref_wer_lang,
            "candidate_cer_pct": cand_cer_lang,
            "reference_cer_pct": ref_cer_lang,
            "cer_delta_pp": cer_delta_pp,
            "paired_wer_delta": paired,
            "ci95_contains_zero": ci_contains_zero,
            "token_identical_count": len(token_identical_uids),
            "token_identical_fraction": len(token_identical_uids) / len(lang_uids),
            "raw_token_id_identical_fraction": raw_tid_frac,
            "differing_utterance_ids": differing_uids[:25],
            "differing_utterance_count": len(differing_uids),
        }

    missing_required_langs = [lang for lang in REQUIRED_PARITY_LANGUAGES if lang not in per_language]
    overall_token_identical = sum(
        v["token_identical_count"] for v in per_language.values()
    ) / len(ordered_cands)

    tax = cand_summary["taxonomy"]
    empty_ok = tax["empty"] <= cfg.max_empty_count
    loop_ok = (
        tax["repetition_loop"] <= cfg.max_repetition_loop_count
        and cand_summary["hallucination_loop_count"] <= cfg.max_repetition_loop_count
    )
    decode_ok = tax["decode_error"] <= cfg.max_decode_error_count
    tail_ok = cand_summary["silent_tail_drop_count"] <= cfg.max_silent_tail_drop_count
    wer_ok = (
        cand_summary["pooled_wer_pct"] is not None
        and cand_summary["pooled_wer_pct"] <= cfg.max_wer_pct
    )
    cer_ok = (
        cand_summary["pooled_cer_pct"] is not None
        and cand_summary["pooled_cer_pct"] <= cfg.max_cer_pct
    )
    correctness_passed = empty_ok and loop_ok and decode_ok and tail_ok and wer_ok and cer_ok

    # Lexicographic rule (P-STT-REL-1 §4.3): correctness is prior to speed.
    speed_rank_eligible = correctness_passed
    rtf_ok = speed_rank_eligible and (cand_summary["aggregate_rtf"] <= cfg.max_rtf)
    p95_rtf_ok = speed_rank_eligible and (cand_summary["rtf_p95"] <= cfg.max_p95_rtf)
    p95_lat_ok = speed_rank_eligible and (cand_summary["latency_p95_ms"] <= cfg.max_p95_latency_ms)
    speed_passed = rtf_ok and p95_rtf_ok and p95_lat_ok

    pin_ok = (not cfg.require_frozen_reference_pin) or pin_check["passed"]
    langs_coverage_ok = (not cfg.require_all_parity_languages) or (len(missing_required_langs) == 0)
    ci_zero_ok = (not cfg.require_paired_ci_contains_zero) or all_langs_ci_zero
    token_id_ok = overall_token_identical >= cfg.min_token_identical_fraction
    parity_passed = (
        pin_ok
        and langs_coverage_ok
        and ci_zero_ok
        and all_langs_cer_within_delta
        and token_id_ok
    )

    gate_checks = {
        "frozen_reference_pin_valid": pin_ok,
        "required_parity_languages_present": langs_coverage_ok,
        "empty_transcript_refusal": empty_ok,
        "hallucination_loop_refusal": loop_ok,
        "decode_error_refusal": decode_ok,
        "silent_tail_drop_refusal": tail_ok,
        "wer_within_threshold": wer_ok,
        "cer_within_threshold": cer_ok,
        "aggregate_rtf_within_threshold": rtf_ok,
        "p95_rtf_within_threshold": p95_rtf_ok,
        "p95_latency_within_threshold": p95_lat_ok,
        "paired_wer_ci_contains_zero_all_languages": ci_zero_ok,
        "cer_parity_within_threshold": all_langs_cer_within_delta,
        "token_identity_above_floor": token_id_ok,
    }
    failure_reasons = [name for name, passed in gate_checks.items() if not passed]
    if not pin_check["passed"] and cfg.require_frozen_reference_pin:
        failure_reasons.extend(pin_check["reasons"])
    overall_passed = len(failure_reasons) == 0

    return round_floats(
        {
            "gate": "STT3",
            "verdict": "PASS" if overall_passed else "FAIL",
            "passed": overall_passed,
            "correctness_passed": correctness_passed,
            "speed_rank_eligible": speed_rank_eligible,
            "speed_passed": speed_passed,
            "parity_passed": parity_passed,
            "failure_reasons": failure_reasons,
            "gate_checks": gate_checks,
            "normaliser_id": cfg.normaliser_id,
            "normaliser_sha256": spec.sha256(),
            "derived_repetition_envelope": derived_envelope,
            "candidate_arm": candidate_arm.to_dict(),
            "reference_arm": reference_arm.to_dict(),
            "frozen_reference_pin_audit": pin_check,
            "thresholds": cfg.to_dict(),
            "missing_required_parity_languages": missing_required_langs,
            "overall_token_identical_fraction": overall_token_identical,
            "candidate_summary": {k: v for k, v in cand_summary.items() if k != "per_utterance"},
            "reference_summary": {k: v for k, v in ref_summary.items() if k != "per_utterance"},
            "per_language_parity": per_language,
            "decode_options_comparison": {
                "temperature_match": candidate_arm.temperature == reference_arm.temperature,
                "beam_size_match": candidate_arm.beam_size == reference_arm.beam_size,
                "best_of_match": candidate_arm.best_of == reference_arm.best_of,
                "kv_dtype_candidate": candidate_arm.kv_dtype,
                "kv_dtype_reference": reference_arm.kv_dtype,
                "vad_match": candidate_arm.vad_enabled == reference_arm.vad_enabled,
                "prompt_match": candidate_arm.prompt_enabled == reference_arm.prompt_enabled,
            },
        }
    )


# ---------------------------------------------------------------------------
# STT7 Data Structures & Duration-to-Latency / RTF Predictor Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class STT7Sample:
    """Single duration/latency observation for STT7 modeling and drift verification."""

    sample_id: str
    audio_duration_s: float
    wall_time_s: float
    observed_rtf: float | None = None
    split: str = "eval"


@dataclass(frozen=True)
class STT7Thresholds:
    """Predeclared accuracy, OOD, and slope/intercept drift gates for STT7."""

    max_latency_mae_s: float = 0.15
    max_latency_mape_pct: float = 10.0
    min_latency_r2: float = 0.90
    max_rtf_mae: float = 0.05
    max_rtf_mape_pct: float = 10.0
    min_rtf_r2: float = 0.85
    max_slope_abs_drift: float = 0.05
    max_slope_rel_drift: float = 0.25
    max_intercept_abs_drift_s: float = 0.25
    max_intercept_rel_drift: float = 0.20
    max_ood_fraction: float = 0.0
    max_supported_duration_s: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_latency_mae_s": self.max_latency_mae_s,
            "max_latency_mape_pct": self.max_latency_mape_pct,
            "min_latency_r2": self.min_latency_r2,
            "max_rtf_mae": self.max_rtf_mae,
            "max_rtf_mape_pct": self.max_rtf_mape_pct,
            "min_rtf_r2": self.min_rtf_r2,
            "max_slope_abs_drift": self.max_slope_abs_drift,
            "max_slope_rel_drift": self.max_slope_rel_drift,
            "max_intercept_abs_drift_s": self.max_intercept_abs_drift_s,
            "max_intercept_rel_drift": self.max_intercept_rel_drift,
            "max_ood_fraction": self.max_ood_fraction,
            "max_supported_duration_s": self.max_supported_duration_s,
        }


def parse_stt7_sample(raw: Mapping[str, Any], *, idx: int = 0) -> STT7Sample:
    """Parse and validate a single STT7 sample fail-closed."""
    if not isinstance(raw, Mapping):
        raise STT3STT7EvalError(f"stt7_sample[{idx}] must be a mapping")
    sid = _require_nonempty_str(raw.get("sample_id"), f"stt7_sample[{idx}].sample_id")
    dur = _require_finite_float(
        raw.get("audio_duration_s"), f"stt7_sample[{sid}].audio_duration_s", strictly_positive=True
    )
    wall = _require_finite_float(
        raw.get("wall_time_s"), f"stt7_sample[{sid}].wall_time_s", min_value=0.0
    )
    obs_rtf_raw = raw.get("observed_rtf")
    obs_rtf: float | None = None
    if obs_rtf_raw is not None:
        obs_rtf = _require_finite_float(
            obs_rtf_raw, f"stt7_sample[{sid}].observed_rtf", min_value=0.0
        )
        computed_rtf = wall / dur
        if abs(obs_rtf - computed_rtf) > 1e-4:
            raise STT3STT7EvalError(
                f"stt7_sample[{sid}].observed_rtf={obs_rtf} disagrees with wall/dur={computed_rtf}"
            )
    split = _require_nonempty_str(raw.get("split", "eval"), f"stt7_sample[{sid}].split")
    return STT7Sample(
        sample_id=sid,
        audio_duration_s=dur,
        wall_time_s=wall,
        observed_rtf=obs_rtf,
        split=split,
    )


def parse_stt7_thresholds(raw: Mapping[str, Any] | None) -> STT7Thresholds:
    """Parse optional STT7 thresholds fail-closed."""
    if raw is None:
        return STT7Thresholds()
    if not isinstance(raw, Mapping):
        raise STT3STT7EvalError("stt7.thresholds must be a mapping")
    d = STT7Thresholds()
    return STT7Thresholds(
        max_latency_mae_s=_require_finite_float(
            raw.get("max_latency_mae_s", d.max_latency_mae_s),
            "max_latency_mae_s",
            strictly_positive=True,
        ),
        max_latency_mape_pct=_require_finite_float(
            raw.get("max_latency_mape_pct", d.max_latency_mape_pct),
            "max_latency_mape_pct",
            strictly_positive=True,
        ),
        min_latency_r2=_require_finite_float(
            raw.get("min_latency_r2", d.min_latency_r2), "min_latency_r2"
        ),
        max_rtf_mae=_require_finite_float(
            raw.get("max_rtf_mae", d.max_rtf_mae), "max_rtf_mae", strictly_positive=True
        ),
        max_rtf_mape_pct=_require_finite_float(
            raw.get("max_rtf_mape_pct", d.max_rtf_mape_pct),
            "max_rtf_mape_pct",
            strictly_positive=True,
        ),
        min_rtf_r2=_require_finite_float(raw.get("min_rtf_r2", d.min_rtf_r2), "min_rtf_r2"),
        max_slope_abs_drift=_require_finite_float(
            raw.get("max_slope_abs_drift", d.max_slope_abs_drift),
            "max_slope_abs_drift",
            min_value=0.0,
        ),
        max_slope_rel_drift=_require_finite_float(
            raw.get("max_slope_rel_drift", d.max_slope_rel_drift),
            "max_slope_rel_drift",
            min_value=0.0,
        ),
        max_intercept_abs_drift_s=_require_finite_float(
            raw.get("max_intercept_abs_drift_s", d.max_intercept_abs_drift_s),
            "max_intercept_abs_drift_s",
            min_value=0.0,
        ),
        max_intercept_rel_drift=_require_finite_float(
            raw.get("max_intercept_rel_drift", d.max_intercept_rel_drift),
            "max_intercept_rel_drift",
            min_value=0.0,
        ),
        max_ood_fraction=_require_finite_float(
            raw.get("max_ood_fraction", d.max_ood_fraction), "max_ood_fraction", min_value=0.0
        ),
        max_supported_duration_s=_require_finite_float(
            raw.get("max_supported_duration_s", d.max_supported_duration_s),
            "max_supported_duration_s",
            strictly_positive=True,
        ),
    )


def fit_linear_latency_model(samples: Sequence[STT7Sample]) -> dict[str, Any]:
    """Fit P-STT-2 linear wall latency model: wall_s = intercept_s + slope * audio_duration_s."""
    n = len(samples)
    if n < 2:
        raise STT3STT7EvalError(f"OLS latency fit requires >= 2 samples, got {n}")
    durs = [s.audio_duration_s for s in samples]
    walls = [s.wall_time_s for s in samples]
    mean_d = sum(durs) / n
    mean_w = sum(walls) / n
    s_dd = sum((d - mean_d) ** 2 for d in durs)
    if s_dd <= 1e-12:
        raise STT3STT7EvalError("OLS latency fit impossible: zero duration variance")
    s_dw = sum((d - mean_d) * (w - mean_w) for d, w in zip(durs, walls))
    slope = s_dw / s_dd
    intercept_s = mean_w - slope * mean_d
    residuals = [w - (intercept_s + slope * d) for d, w in zip(durs, walls)]
    sse = sum(r * r for r in residuals)
    if n > 2:
        s2 = sse / (n - 2)
        se_slope = math.sqrt(s2 / s_dd)
        se_intercept_s = math.sqrt(s2 * (1.0 / n + (mean_d * mean_d) / s_dd))
        residual_std_s = math.sqrt(s2)
    else:
        se_slope = 0.0
        se_intercept_s = 0.0
        residual_std_s = 0.0
    return {
        "n": n,
        "intercept_s": intercept_s,
        "slope": slope,
        "se_intercept_s": se_intercept_s,
        "se_slope": se_slope,
        "residual_std_s": residual_std_s,
        "duration_min_s": min(durs),
        "duration_max_s": max(durs),
    }


def predict_latency_and_rtf(
    audio_duration_s: float, *, intercept_s: float, slope: float
) -> tuple[float, float]:
    """Compute (predicted_wall_s, predicted_rtf) from P-STT-2 model."""
    dur = _require_finite_float(audio_duration_s, "audio_duration_s", strictly_positive=True)
    a = _require_finite_float(intercept_s, "intercept_s")
    b = _require_finite_float(slope, "slope")
    wall_hat = a + b * dur
    rtf_hat = a / dur + b
    return wall_hat, rtf_hat


def compute_regression_metrics(
    actuals: Sequence[float], preds: Sequence[float]
) -> dict[str, Any]:
    """Compute MAE, RMSE, MAPE (%), max/p95 abs error, signed bias, and R^2."""
    n = len(actuals)
    if n == 0 or len(preds) != n:
        raise STT3STT7EvalError(
            f"actuals and preds must be non-empty and equal length, got {n} vs {len(preds)}"
        )
    abs_errs = [abs(a - p) for a, p in zip(actuals, preds)]
    sq_errs = [(a - p) ** 2 for a, p in zip(actuals, preds)]
    signed_errs = [p - a for a, p in zip(actuals, preds)]

    if any(a <= 0.0 for a in actuals):
        raise STT3STT7EvalError("MAPE requires strictly positive actual targets")
    pct_errs = [100.0 * abs(a - p) / abs(a) for a, p in zip(actuals, preds)]

    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(sq_errs) / n)
    mape_pct = sum(pct_errs) / n
    mean_actual = sum(actuals) / n
    ss_tot = sum((a - mean_actual) ** 2 for a in actuals)
    ss_res = sum(sq_errs)
    if ss_tot <= 1e-12:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)
    sorted_abs = sorted(abs_errs)
    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape_pct,
        "max_abs_error": sorted_abs[-1],
        "p95_abs_error": _percentile(sorted_abs, 95.0),
        "mean_signed_error": sum(signed_errs) / n,
        "r2": r2,
    }


def evaluate_stt7_model(
    eval_samples: Sequence[STT7Sample],
    *,
    calibration_samples: Sequence[STT7Sample] | None = None,
    analytical_intercept_s: float | None = None,
    analytical_slope: float | None = None,
    calibration_duration_range_s: tuple[float, float] | None = None,
    thresholds: STT7Thresholds | None = None,
) -> dict[str, Any]:
    """Verify STT7 duration-to-latency & RTF prediction accuracy, OOD, and slope drift."""
    cfg = thresholds or STT7Thresholds()
    if not eval_samples:
        raise STT3STT7EvalError("STT7 requires non-empty eval_samples")

    eval_ids = [s.sample_id for s in eval_samples]
    if len(eval_ids) != len(set(eval_ids)):
        raise STT3STT7EvalError("duplicate sample_id in eval_samples")

    if calibration_samples is not None:
        cal_ids = [s.sample_id for s in calibration_samples]
        if len(cal_ids) != len(set(cal_ids)):
            raise STT3STT7EvalError("duplicate sample_id in calibration_samples")
        cal_fit = fit_linear_latency_model(calibration_samples)
        model_source = "fitted_ols"
        ref_a = cal_fit["intercept_s"]
        ref_b = cal_fit["slope"]
        cal_min_d = cal_fit["duration_min_s"]
        cal_max_d = cal_fit["duration_max_s"]
        if analytical_intercept_s is not None:
            ref_a = _require_finite_float(analytical_intercept_s, "analytical_intercept_s")
            model_source = "analytical_over_calibration_envelope"
        if analytical_slope is not None:
            ref_b = _require_finite_float(analytical_slope, "analytical_slope")
            model_source = "analytical_over_calibration_envelope"
    elif analytical_intercept_s is not None and analytical_slope is not None:
        if calibration_duration_range_s is None or len(calibration_duration_range_s) != 2:
            raise STT3STT7EvalError(
                "analytical STT7 mode requires calibration_duration_range_s=(min_s, max_s)"
            )
        cal_min_d = _require_finite_float(
            calibration_duration_range_s[0], "calibration_duration_range_s[0]", strictly_positive=True
        )
        cal_max_d = _require_finite_float(
            calibration_duration_range_s[1], "calibration_duration_range_s[1]", strictly_positive=True
        )
        if cal_min_d >= cal_max_d:
            raise STT3STT7EvalError("calibration_duration_range_s requires min_s < max_s")
        ref_a = _require_finite_float(analytical_intercept_s, "analytical_intercept_s")
        ref_b = _require_finite_float(analytical_slope, "analytical_slope")
        cal_fit = None
        model_source = "analytical"
    else:
        raise STT3STT7EvalError(
            "STT7 requires either calibration_samples or analytical_intercept_s + analytical_slope"
        )

    rows: list[dict[str, Any]] = []
    for s in eval_samples:
        wall_hat, rtf_hat = predict_latency_and_rtf(
            s.audio_duration_s, intercept_s=ref_a, slope=ref_b
        )
        obs_rtf = s.wall_time_s / s.audio_duration_s
        below_min = s.audio_duration_s < cal_min_d
        above_max = s.audio_duration_s > cal_max_d
        above_window = s.audio_duration_s > cfg.max_supported_duration_s
        is_ood = below_min or above_max or above_window
        ood_reasons: list[str] = []
        if below_min:
            ood_reasons.append(f"below_cal_min:{s.audio_duration_s:.3f}<{cal_min_d:.3f}")
        if above_max:
            ood_reasons.append(f"above_cal_max:{s.audio_duration_s:.3f}>{cal_max_d:.3f}")
        if above_window:
            ood_reasons.append(
                f"exceeds_window_ceiling:{s.audio_duration_s:.3f}>{cfg.max_supported_duration_s:.3f}"
            )
        rows.append(
            {
                "sample_id": s.sample_id,
                "audio_duration_s": s.audio_duration_s,
                "duration_stratum": _duration_stratum(s.audio_duration_s),
                "actual_wall_s": s.wall_time_s,
                "predicted_wall_s": wall_hat,
                "wall_abs_error_s": abs(s.wall_time_s - wall_hat),
                "actual_rtf": obs_rtf,
                "predicted_rtf": rtf_hat,
                "rtf_abs_error": abs(obs_rtf - rtf_hat),
                "is_ood": is_ood,
                "ood_reasons": ood_reasons,
            }
        )

    lat_metrics = compute_regression_metrics(
        [r["actual_wall_s"] for r in rows], [r["predicted_wall_s"] for r in rows]
    )
    rtf_metrics = compute_regression_metrics(
        [r["actual_rtf"] for r in rows], [r["predicted_rtf"] for r in rows]
    )

    in_dist_samples = [s for s, r in zip(eval_samples, rows) if not r["is_ood"]]
    in_dist_rows = [r for r in rows if not r["is_ood"]]
    ood_rows = [r for r in rows if r["is_ood"]]
    in_dist_lat_metrics = (
        compute_regression_metrics(
            [r["actual_wall_s"] for r in in_dist_rows],
            [r["predicted_wall_s"] for r in in_dist_rows],
        )
        if in_dist_rows
        else None
    )

    per_stratum: dict[str, Any] = {}
    for label, _, _ in DURATION_STRATA:
        sub = [r for r in rows if r["duration_stratum"] == label]
        if not sub:
            continue
        per_stratum[label] = {
            "n": len(sub),
            "latency_mae_s": sum(r["wall_abs_error_s"] for r in sub) / len(sub),
            "rtf_mae": sum(r["rtf_abs_error"] for r in sub) / len(sub),
            "ood_count": sum(1 for r in sub if r["is_ood"]),
        }

    # Refit OLS on eval samples (and in-dist subset) to quantify slope/intercept drift.
    eval_fit = fit_linear_latency_model(eval_samples)
    drift_source = eval_fit
    if len(in_dist_samples) >= 2:
        durs_id = [s.audio_duration_s for s in in_dist_samples]
        mean_id = sum(durs_id) / len(durs_id)
        if sum((d - mean_id) ** 2 for d in durs_id) > 1e-12:
            in_dist_fit = fit_linear_latency_model(in_dist_samples)
        else:
            in_dist_fit = None
    else:
        in_dist_fit = None

    eps = 1e-9
    slope_abs_drift = abs(drift_source["slope"] - ref_b)
    slope_rel_drift = slope_abs_drift / max(abs(ref_b), eps)
    intercept_abs_drift_s = abs(drift_source["intercept_s"] - ref_a)
    intercept_rel_drift = intercept_abs_drift_s / max(abs(ref_a), eps)

    ood_fraction = len(ood_rows) / len(rows)

    gate_checks = {
        "latency_mae_within_threshold": lat_metrics["mae"] <= cfg.max_latency_mae_s,
        "latency_mape_within_threshold": lat_metrics["mape_pct"] <= cfg.max_latency_mape_pct,
        "latency_r2_above_floor": lat_metrics["r2"] >= cfg.min_latency_r2,
        "rtf_mae_within_threshold": rtf_metrics["mae"] <= cfg.max_rtf_mae,
        "rtf_mape_within_threshold": rtf_metrics["mape_pct"] <= cfg.max_rtf_mape_pct,
        "rtf_r2_above_floor": rtf_metrics["r2"] >= cfg.min_rtf_r2,
        "ood_fraction_within_threshold": ood_fraction <= cfg.max_ood_fraction,
        "slope_drift_within_threshold": (
            slope_abs_drift <= cfg.max_slope_abs_drift
            and slope_rel_drift <= cfg.max_slope_rel_drift
        ),
        "intercept_drift_within_threshold": (
            intercept_abs_drift_s <= cfg.max_intercept_abs_drift_s
            and intercept_rel_drift <= cfg.max_intercept_rel_drift
        ),
    }
    failure_reasons = [name for name, passed in gate_checks.items() if not passed]
    overall_passed = len(failure_reasons) == 0

    return round_floats(
        {
            "gate": "STT7",
            "verdict": "PASS" if overall_passed else "FAIL",
            "passed": overall_passed,
            "failure_reasons": failure_reasons,
            "gate_checks": gate_checks,
            "model": {
                "formula": "wall_s = intercept_s + slope * audio_duration_s; rtf = intercept_s / audio_duration_s + slope",
                "source": model_source,
                "intercept_s": ref_a,
                "slope": ref_b,
                "calibration_duration_range_s": [cal_min_d, cal_max_d],
                "calibration_fit": cal_fit,
            },
            "eval_fit": eval_fit,
            "in_distribution_fit": in_dist_fit,
            "latency_metrics": lat_metrics,
            "rtf_metrics": rtf_metrics,
            "in_distribution_latency_metrics": in_dist_lat_metrics,
            "ood_summary": {
                "n_total": len(rows),
                "n_in_distribution": len(in_dist_rows),
                "n_ood": len(ood_rows),
                "ood_fraction": ood_fraction,
                "ood_detected": len(ood_rows) > 0,
                "ood_sample_ids": [r["sample_id"] for r in ood_rows[:25]],
            },
            "drift_summary": {
                "slope_abs_drift": slope_abs_drift,
                "slope_rel_drift": slope_rel_drift,
                "intercept_abs_drift_s": intercept_abs_drift_s,
                "intercept_rel_drift": intercept_rel_drift,
                "slope_drift_detected": not gate_checks["slope_drift_within_threshold"],
                "intercept_drift_detected": not gate_checks["intercept_drift_within_threshold"],
            },
            "per_duration_stratum": per_stratum,
            "thresholds": cfg.to_dict(),
        }
    )


# ---------------------------------------------------------------------------
# Replay Bundle Loader
# ---------------------------------------------------------------------------


def evaluate_replay_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate a replay bundle containing ``stt3`` and/or ``stt7`` sections."""
    if not isinstance(bundle, Mapping):
        raise STT3STT7EvalError("replay bundle must be a JSON object")
    if "stt3" not in bundle and "stt7" not in bundle:
        raise STT3STT7EvalError("replay bundle must contain at least one of 'stt3' or 'stt7'")

    stt3_result: dict[str, Any] | None = None
    stt7_result: dict[str, Any] | None = None

    if "stt3" in bundle and bundle["stt3"] is not None:
        sec3 = bundle["stt3"]
        if not isinstance(sec3, Mapping):
            raise STT3STT7EvalError("bundle.stt3 must be a mapping")
        cand_arm = parse_arm_identity(sec3.get("candidate_arm"), label="stt3.candidate_arm")
        ref_arm = parse_arm_identity(sec3.get("reference_arm"), label="stt3.reference_arm")
        raw_cands = sec3.get("candidate_utterances")
        raw_refs = sec3.get("reference_utterances")
        if not isinstance(raw_cands, list) or not isinstance(raw_refs, list):
            raise STT3STT7EvalError(
                "stt3.candidate_utterances and stt3.reference_utterances must be lists"
            )
        cand_utts = [parse_stt3_utterance(r, idx=i) for i, r in enumerate(raw_cands)]
        ref_utts = [parse_stt3_utterance(r, idx=i) for i, r in enumerate(raw_refs)]
        thr3 = parse_stt3_thresholds(sec3.get("thresholds"))
        stt3_result = evaluate_stt3_gate(
            candidate_arm=cand_arm,
            reference_arm=ref_arm,
            candidate_utterances=cand_utts,
            reference_utterances=ref_utts,
            thresholds=thr3,
        )

    if "stt7" in bundle and bundle["stt7"] is not None:
        sec7 = bundle["stt7"]
        if not isinstance(sec7, Mapping):
            raise STT3STT7EvalError("bundle.stt7 must be a mapping")
        raw_eval = sec7.get("eval_samples")
        if not isinstance(raw_eval, list):
            raise STT3STT7EvalError("stt7.eval_samples must be a list")
        eval_samples = [parse_stt7_sample(r, idx=i) for i, r in enumerate(raw_eval)]
        raw_cal = sec7.get("calibration_samples")
        cal_samples = (
            [parse_stt7_sample(r, idx=i) for i, r in enumerate(raw_cal)]
            if raw_cal is not None
            else None
        )
        cal_range_raw = sec7.get("calibration_duration_range_s")
        cal_range: tuple[float, float] | None = None
        if cal_range_raw is not None:
            if not isinstance(cal_range_raw, (list, tuple)) or len(cal_range_raw) != 2:
                raise STT3STT7EvalError("stt7.calibration_duration_range_s must have length 2")
            cal_range = (float(cal_range_raw[0]), float(cal_range_raw[1]))
        thr7 = parse_stt7_thresholds(sec7.get("thresholds"))
        stt7_result = evaluate_stt7_model(
            eval_samples,
            calibration_samples=cal_samples,
            analytical_intercept_s=sec7.get("analytical_intercept_s"),
            analytical_slope=sec7.get("analytical_slope"),
            calibration_duration_range_s=cal_range,
            thresholds=thr7,
        )

    checks_passed = [
        res["passed"] for res in (stt3_result, stt7_result) if res is not None
    ]
    overall_passed = bool(checks_passed) and all(checks_passed)
    payload = round_floats(
        {
            "contract_version": CONTRACT_VERSION,
            "era": ERA_ID,
            "task_class": "non-inference",
            "mode": "replay_json",
            "inference_executed": False,
            "overall_verdict": "PASS" if overall_passed else "FAIL",
            "overall_passed": overall_passed,
            "stt3": stt3_result,
            "stt7": stt7_result,
            "hygiene_violations": [],
        }
    )
    violations = check_json_hygiene(payload)
    if violations:
        raise STT3STT7EvalError(f"Replay output failed JSON hygiene: {violations}")
    return payload


def replay_json_file(path: Path) -> dict[str, Any]:
    """Read a JSON replay bundle from disk (read-only) and evaluate STT3/STT7."""
    if not path.is_file():
        raise STT3STT7EvalError(f"Replay JSON file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = evaluate_replay_bundle(raw)
    result["replay_source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


# ---------------------------------------------------------------------------
# Deterministic Self-Test Fixtures & Negative Probes
# ---------------------------------------------------------------------------


def _synthetic_pcm_sha(seed_key: str) -> str:
    """Generate a deterministic 64-hex non-placeholder SHA-256 without 12-digit runs."""
    digest = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
    # Guard against accidental 12-digit decimal run in hex digest (very rare, deterministic fix).
    if _RAW_LONG_DIGIT_RE.search(digest):
        digest = hashlib.sha256(f"{seed_key}:nodigitrun".encode("utf-8")).hexdigest()
    return digest


def _frozen_whisper_arm() -> ArmIdentity:
    return ArmIdentity(
        arm_id="whisper_cpp_production_speech_v1",
        runner_id="whisper.cpp",
        runner_commit=FROZEN_WHISPER_COMMIT,
        branch=FROZEN_WHISPER_BRANCH,
        ggml_version=FROZEN_WHISPER_GGML_VERSION,
        model_id="whisper-large-v3-turbo",
        quant="f16",
        device="cpu",
        kv_dtype="f16",
        temperature=0.0,
        beam_size=1,
        best_of=1,
        vad_enabled=False,
        prompt_enabled=False,
        served_from_cache=False,
    )


def _candidate_arm() -> ArmIdentity:
    return ArmIdentity(
        arm_id="crispasr_whisper_large_v3_turbo_f16",
        runner_id="crispasr",
        runner_commit="2aa8d76600000000000000000000000000000000",
        branch="experimental-stt3",
        ggml_version="0.26.0",
        model_id="whisper-large-v3-turbo",
        quant="f16",
        device="cpu",
        kv_dtype="f16",
        temperature=0.0,
        beam_size=1,
        best_of=1,
        vad_enabled=False,
        prompt_enabled=False,
        served_from_cache=False,
    )


def build_passing_stt3_fixture() -> dict[str, Any]:
    """Build deterministic 4-language + pause-rich fixture anchored to production-speech-v1."""
    base_corpus: list[dict[str, Any]] = [
        # English (6 clips across duration strata)
        {
            "uid": "en_01",
            "lang": "en",
            "ref": "the quick brown fox jumps over the lazy dog",
            "ref_hyp": "the quick brown fox jumps over the lazy dog",
            "cand_hyp": "the quick brown fox jumps over the lazy dog",
            "dur": 3.2,
            "ref_wall": 0.48,
            "cand_wall": 0.46,
            "pause": False,
        },
        {
            "uid": "en_02",
            "lang": "en",
            "ref": "server latency remained well below the target threshold",
            "ref_hyp": "server latency remained well below the target threshold",
            "cand_hyp": "server latency remained well below the target threshold",
            "dur": 6.4,
            "ref_wall": 0.72,
            "cand_wall": 0.69,
            "pause": False,
        },
        {
            "uid": "en_03",
            "lang": "en",
            "ref": "please confirm the memory bandwidth reading before running benchmarks",
            "ref_hyp": "please confirm the memory bandwidth reading before running benchmark",
            "cand_hyp": "please confirm the memory bandwidth reading before running benchmark",
            "dur": 11.5,
            "ref_wall": 1.05,
            "cand_wall": 1.02,
            "pause": False,
        },
        {
            "uid": "en_04",
            "lang": "en",
            "ref": "we need twenty four threads pinned to one socket",
            "ref_hyp": "we need 24 threads pinned to 1 socket",
            "cand_hyp": "we need 24 threads pinned to 1 socket",
            "dur": 4.8,
            "ref_wall": 0.56,
            "cand_wall": 0.54,
            "pause": False,
        },
        {
            "uid": "en_05",
            "lang": "en",
            "ref": "Wait for the tone then state your final answer clearly",
            "ref_hyp": "Wait for the tone then state your final answer clearly",
            "cand_hyp": "Wait for the tone then state your final answer clearly",
            "dur": 5.5,
            "ref_wall": 0.64,
            "cand_wall": 0.62,
            "pause": True,
            "tail": "state your final answer clearly",
        },
        {
            "uid": "en_06",
            "lang": "en",
            "ref": "after the long pause continue reading the calibration report",
            "ref_hyp": "after the long pause continue reading the calibration report",
            "cand_hyp": "after the long pause continue reading the calibration report",
            "dur": 7.1,
            "ref_wall": 0.80,
            "cand_wall": 0.78,
            "pause": True,
            "tail": "continue reading the calibration report",
        },
        # Italian (4 clips)
        {
            "uid": "it_01",
            "lang": "it",
            "ref": "il sistema vocale risponde entro i limiti previsti",
            "ref_hyp": "il sistema vocale risponde entro i limiti previsti",
            "cand_hyp": "il sistema vocale risponde entro i limiti previsti",
            "dur": 4.2,
            "ref_wall": 0.52,
            "cand_wall": 0.50,
            "pause": False,
        },
        {
            "uid": "it_02",
            "lang": "it",
            "ref": "la latenza media resta stabile durante tutto il test",
            "ref_hyp": "la latenza media resta stabile durante tutto il test",
            "cand_hyp": "la latenza media resta stabile durante tutto il test",
            "dur": 8.0,
            "ref_wall": 0.85,
            "cand_wall": 0.82,
            "pause": False,
        },
        {
            "uid": "it_03",
            "lang": "it",
            "ref": "verifica il profilo di memoria prima di procedere",
            "ref_hyp": "verifica il profilo di memoria prima di procedere",
            "cand_hyp": "verifica il profilo di memoria prima di procedere",
            "dur": 6.0,
            "ref_wall": 0.70,
            "cand_wall": 0.68,
            "pause": True,
            "tail": "prima di procedere",
        },
        {
            "uid": "it_04",
            "lang": "it",
            "ref": "controlla i risultati finali sul nodo principale",
            "ref_hyp": "controlla i risultati finali sul nodo principale",
            "cand_hyp": "controlla i risultati finali sul nodo principale",
            "dur": 21.0,
            "ref_wall": 1.65,
            "cand_wall": 1.58,
            "pause": False,
        },
        # German (4 clips)
        {
            "uid": "de_01",
            "lang": "de",
            "ref": "die speicherbandbreite wurde nach dem neustart gemessen",
            "ref_hyp": "die speicherbandbreite wurde nach dem neustart gemessen",
            "cand_hyp": "die speicherbandbreite wurde nach dem neustart gemessen",
            "dur": 4.6,
            "ref_wall": 0.58,
            "cand_wall": 0.56,
            "pause": False,
        },
        {
            "uid": "de_02",
            "lang": "de",
            "ref": "bitte starten sie den offline vergleich ohne server",
            "ref_hyp": "bitte starten sie den offline vergleich ohne server",
            "cand_hyp": "bitte starten sie den offline vergleich ohne server",
            "dur": 9.2,
            "ref_wall": 0.92,
            "cand_wall": 0.90,
            "pause": False,
        },
        {
            "uid": "de_03",
            "lang": "de",
            "ref": "nach einer kurzen pause folgen die letzten woerter",
            "ref_hyp": "nach einer kurzen pause folgen die letzten woerter",
            "cand_hyp": "nach einer kurzen pause folgen die letzten woerter",
            "dur": 6.2,
            "ref_wall": 0.74,
            "cand_wall": 0.72,
            "pause": True,
            "tail": "folgen die letzten woerter",
        },
        {
            "uid": "de_04",
            "lang": "de",
            "ref": "alle vier sprachen bleiben innerhalb der toleranz",
            "ref_hyp": "alle vier sprachen bleiben innerhalb der toleranz",
            "cand_hyp": "alle vier sprachen bleiben innerhalb der toleranz",
            "dur": 12.4,
            "ref_wall": 1.12,
            "cand_wall": 1.08,
            "pause": False,
        },
        # French (4 clips)
        {
            "uid": "fr_01",
            "lang": "fr",
            "ref": "le temps de reponse reste inferieur au seuil prevu",
            "ref_hyp": "le temps de reponse reste inferieur au seuil prevu",
            "cand_hyp": "le temps de reponse reste inferieur au seuil prevu",
            "dur": 4.0,
            "ref_wall": 0.50,
            "cand_wall": 0.49,
            "pause": False,
        },
        {
            "uid": "fr_02",
            "lang": "fr",
            "ref": "aucune boucle de repetition ne doit apparaitre ici",
            "ref_hyp": "aucune boucle de repetition ne doit apparaitre ici",
            "cand_hyp": "aucune boucle de repetition ne doit apparaitre ici",
            "dur": 7.5,
            "ref_wall": 0.79,
            "cand_wall": 0.77,
            "pause": False,
        },
        {
            "uid": "fr_03",
            "lang": "fr",
            "ref": "apres la pause continuez la lecture jusqu a la fin",
            "ref_hyp": "apres la pause continuez la lecture jusqu a la fin",
            "cand_hyp": "apres la pause continuez la lecture jusqu a la fin",
            "dur": 5.8,
            "ref_wall": 0.67,
            "cand_wall": 0.66,
            "pause": True,
            "tail": "jusqu a la fin",
        },
        {
            "uid": "fr_04",
            "lang": "fr",
            "ref": "les quatre langues passent le controle de parite",
            "ref_hyp": "les quatre langues passent le controle de parite",
            "cand_hyp": "les quatre langues passent le controle de parite",
            "dur": 14.0,
            "ref_wall": 1.24,
            "cand_wall": 1.20,
            "pause": False,
        },
    ]

    ref_utts: list[STT3UtteranceRecord] = []
    cand_utts: list[STT3UtteranceRecord] = []
    for item in base_corpus:
        pcm_sha = _synthetic_pcm_sha(f"stt3:{item['uid']}")
        ref_utts.append(
            STT3UtteranceRecord(
                utterance_id=item["uid"],
                language=item["lang"],
                reference_raw=item["ref"],
                hypothesis_raw=item["ref_hyp"],
                audio_duration_s=item["dur"],
                wall_time_s=item["ref_wall"],
                pcm_sha256=pcm_sha,
                is_pause_clip=item["pause"],
                tail_reference_raw=item.get("tail", ""),
            )
        )
        cand_utts.append(
            STT3UtteranceRecord(
                utterance_id=item["uid"],
                language=item["lang"],
                reference_raw=item["ref"],
                hypothesis_raw=item["cand_hyp"],
                audio_duration_s=item["dur"],
                wall_time_s=item["cand_wall"],
                pcm_sha256=pcm_sha,
                is_pause_clip=item["pause"],
                tail_reference_raw=item.get("tail", ""),
            )
        )
    return {
        "candidate_arm": _candidate_arm(),
        "reference_arm": _frozen_whisper_arm(),
        "candidate_utterances": cand_utts,
        "reference_utterances": ref_utts,
        "thresholds": STT3Thresholds(
            max_wer_pct=5.0,
            max_cer_pct=3.0,
            max_rtf=0.35,
            max_p95_rtf=0.35,
            max_p95_latency_ms=1500.0,
            require_all_parity_languages=True,
            min_token_identical_fraction=0.95,
            bootstrap_resamples=400,
            bootstrap_seed=42,
        ),
    }


def build_passing_stt7_fixture() -> dict[str, Any]:
    """Build deterministic STT7 fixture modeled on P-STT-2 linear wall + RTF curves."""
    # Realistic GPU-like / fast-CPU STT curve: wall_s = 0.140 + 0.045 * audio_s
    true_a = 0.140
    true_b = 0.045
    cal_durations = [1.5, 2.5, 4.0, 6.0, 8.5, 11.0, 14.5, 18.0, 22.0, 26.0]
    eval_durations = [2.0, 3.2, 5.0, 7.2, 9.5, 12.5, 16.0, 19.5, 24.0, 25.5]
    # Small deterministic bounded jitter (+/- 4 ms) so fit is non-trivial yet accurate.
    cal_jitters = [0.002, -0.003, 0.004, -0.002, 0.001, -0.004, 0.003, -0.001, 0.002, -0.002]
    eval_jitters = [-0.002, 0.003, -0.001, 0.004, -0.003, 0.002, -0.002, 0.001, -0.003, 0.002]

    cal_samples = [
        STT7Sample(
            sample_id=f"cal_{i:02d}",
            audio_duration_s=d,
            wall_time_s=true_a + true_b * d + j,
            split="calibration",
        )
        for i, (d, j) in enumerate(zip(cal_durations, cal_jitters))
    ]
    eval_samples = [
        STT7Sample(
            sample_id=f"eval_{i:02d}",
            audio_duration_s=d,
            wall_time_s=true_a + true_b * d + j,
            split="eval",
        )
        for i, (d, j) in enumerate(zip(eval_durations, eval_jitters))
    ]
    return {
        "calibration_samples": cal_samples,
        "eval_samples": eval_samples,
        "thresholds": STT7Thresholds(
            max_latency_mae_s=0.05,
            max_latency_mape_pct=5.0,
            min_latency_r2=0.98,
            max_rtf_mae=0.01,
            max_rtf_mape_pct=5.0,
            min_rtf_r2=0.95,
            max_slope_abs_drift=0.01,
            max_slope_rel_drift=0.10,
            max_intercept_abs_drift_s=0.03,
            max_intercept_rel_drift=0.10,
            max_ood_fraction=0.0,
            max_supported_duration_s=30.0,
        ),
    }


def _replace_utt(
    utts: Sequence[STT3UtteranceRecord], uid: str, **updates: Any
) -> list[STT3UtteranceRecord]:
    out: list[STT3UtteranceRecord] = []
    for u in utts:
        if u.utterance_id == uid:
            out.append(
                STT3UtteranceRecord(
                    utterance_id=u.utterance_id,
                    language=updates.get("language", u.language),
                    reference_raw=updates.get("reference_raw", u.reference_raw),
                    hypothesis_raw=updates.get("hypothesis_raw", u.hypothesis_raw),
                    audio_duration_s=updates.get("audio_duration_s", u.audio_duration_s),
                    wall_time_s=updates.get("wall_time_s", u.wall_time_s),
                    pcm_sha256=updates.get("pcm_sha256", u.pcm_sha256),
                    decode_status=updates.get("decode_status", u.decode_status),
                    is_pause_clip=updates.get("is_pause_clip", u.is_pause_clip),
                    tail_reference_raw=updates.get("tail_reference_raw", u.tail_reference_raw),
                    token_ids=updates.get("token_ids", u.token_ids),
                    rewritten_with_reference=u.rewritten_with_reference,
                )
            )
        else:
            out.append(u)
    return out


def _run_negative_probes() -> dict[str, Any]:
    probes: dict[str, Any] = {}

    def _expect_fail(name: str, fn: Any) -> None:
        try:
            fn()
        except STT3STT7EvalError as exc:
            probes[name] = {"refused": True, "reason": str(exc)}
        except scorer.ScorerError as exc:
            probes[name] = {"refused": True, "reason": str(exc)}
        else:
            raise AssertionError(f"Negative probe {name!r} was not refused")

    fix3 = build_passing_stt3_fixture()
    _expect_fail(
        "empty_stt3_utterances",
        lambda: evaluate_stt3_gate(
            candidate_arm=fix3["candidate_arm"],
            reference_arm=fix3["reference_arm"],
            candidate_utterances=[],
            reference_utterances=fix3["reference_utterances"],
        ),
    )
    _expect_fail(
        "nan_duration_utt",
        lambda: parse_stt3_utterance(
            {
                "utterance_id": "bad_nan",
                "language": "en",
                "reference_raw": "hello world",
                "hypothesis_raw": "hello world",
                "audio_duration_s": float("nan"),
                "wall_time_s": 0.1,
                "pcm_sha256": _synthetic_pcm_sha("bad_nan"),
            }
        ),
    )
    _expect_fail(
        "placeholder_pcm_sha256",
        lambda: parse_stt3_utterance(
            {
                "utterance_id": "bad_sha",
                "language": "en",
                "reference_raw": "hello world",
                "hypothesis_raw": "hello world",
                "audio_duration_s": 1.0,
                "wall_time_s": 0.1,
                "pcm_sha256": "0" * 64,
            }
        ),
    )
    _expect_fail(
        "rewritten_with_reference_refused",
        lambda: parse_stt3_utterance(
            {
                "utterance_id": "bad_rw",
                "language": "en",
                "reference_raw": "hello world",
                "hypothesis_raw": "hello world",
                "audio_duration_s": 1.0,
                "wall_time_s": 0.1,
                "pcm_sha256": _synthetic_pcm_sha("bad_rw"),
                "rewritten_with_reference": True,
            }
        ),
    )
    _expect_fail(
        "empty_stt7_eval_samples",
        lambda: evaluate_stt7_model(
            [],
            analytical_intercept_s=0.14,
            analytical_slope=0.045,
            calibration_duration_range_s=(1.0, 25.0),
        ),
    )
    _expect_fail(
        "zero_variance_stt7_ols",
        lambda: fit_linear_latency_model(
            [
                STT7Sample("s1", audio_duration_s=5.0, wall_time_s=0.35),
                STT7Sample("s2", audio_duration_s=5.0, wall_time_s=0.36),
            ]
        ),
    )
    return probes


def run_self_test() -> dict[str, Any]:
    """Run comprehensive deterministic offline verification for STT3 and STT7."""
    # 1. Passing STT3 acceptance + frozen whisper.cpp production-speech-v1 parity
    fix3 = build_passing_stt3_fixture()
    stt3_pass = evaluate_stt3_gate(**fix3)

    # 2. Planted STT3 regressions
    # (a) WER / CER failure + paired parity CI divergence (5/6 en clips degraded -> CI > 0)
    bad_wer_cands = fix3["candidate_utterances"]
    for uid in ("en_01", "en_02", "en_03", "en_04", "en_06"):
        bad_wer_cands = _replace_utt(
            bad_wer_cands,
            uid,
            hypothesis_raw="completely wrong unrelated sentence words here now",
        )
    stt3_planted_wer = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=fix3["reference_arm"],
        candidate_utterances=bad_wer_cands,
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # (b) RTF & p95 latency failure
    bad_rtf_cands = _replace_utt(fix3["candidate_utterances"], "en_01", wall_time_s=2.40)
    bad_rtf_cands = _replace_utt(bad_rtf_cands, "en_04", wall_time_s=3.10)
    stt3_planted_rtf = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=fix3["reference_arm"],
        candidate_utterances=bad_rtf_cands,
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # (c) Empty transcript refusal
    bad_empty_cands = _replace_utt(fix3["candidate_utterances"], "it_01", hypothesis_raw="   ")
    stt3_planted_empty = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=fix3["reference_arm"],
        candidate_utterances=bad_empty_cands,
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # (d) Hallucination loop refusal
    bad_loop_cands = _replace_utt(
        fix3["candidate_utterances"],
        "fr_02",
        hypothesis_raw=" ".join(["merci beaucoup"] * 8),
    )
    stt3_planted_loop = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=fix3["reference_arm"],
        candidate_utterances=bad_loop_cands,
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # (e) Silent tail drop on pause-rich clip
    bad_tail_cands = _replace_utt(
        fix3["candidate_utterances"],
        "en_05",
        hypothesis_raw="Wait for the tone then",
    )
    stt3_planted_tail = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=fix3["reference_arm"],
        candidate_utterances=bad_tail_cands,
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # (f) Frozen whisper.cpp production-speech-v1 pin mismatch
    bad_ref_arm = ArmIdentity(
        arm_id="whisper_wrong_branch",
        runner_id="whisper.cpp",
        runner_commit="deadbeef" * 5,
        branch="main-unfrozen",
        ggml_version="0.18.0",
    )
    stt3_planted_pin = evaluate_stt3_gate(
        candidate_arm=fix3["candidate_arm"],
        reference_arm=bad_ref_arm,
        candidate_utterances=fix3["candidate_utterances"],
        reference_utterances=fix3["reference_utterances"],
        thresholds=fix3["thresholds"],
    )

    # 3. Passing STT7 fitted + analytical verification
    fix7 = build_passing_stt7_fixture()
    stt7_fitted_pass = evaluate_stt7_model(**fix7)
    stt7_analytical_pass = evaluate_stt7_model(
        fix7["eval_samples"],
        analytical_intercept_s=0.140,
        analytical_slope=0.045,
        calibration_duration_range_s=(1.5, 26.0),
        thresholds=fix7["thresholds"],
    )

    # 4. Planted STT7 regressions
    # (a) Slope drift (marginal slope jumps 0.045 -> 0.110)
    slope_drift_eval = [
        STT7Sample(
            sample_id=s.sample_id,
            audio_duration_s=s.audio_duration_s,
            wall_time_s=0.140 + 0.110 * s.audio_duration_s,
        )
        for s in fix7["eval_samples"]
    ]
    stt7_planted_slope_drift = evaluate_stt7_model(
        slope_drift_eval,
        calibration_samples=fix7["calibration_samples"],
        thresholds=fix7["thresholds"],
    )

    # (b) Out-of-distribution duration (> 30s mel-padding boundary with chunking spike)
    ood_eval = list(fix7["eval_samples"]) + [
        STT7Sample("ood_38s", audio_duration_s=38.0, wall_time_s=0.140 + 0.045 * 38.0 + 0.42),
        STT7Sample("ood_45s", audio_duration_s=45.0, wall_time_s=0.140 + 0.045 * 45.0 + 0.55),
    ]
    stt7_planted_ood = evaluate_stt7_model(
        ood_eval,
        calibration_samples=fix7["calibration_samples"],
        thresholds=fix7["thresholds"],
    )

    negative_probes = _run_negative_probes()

    checks = {
        "stt3_baseline_pass": stt3_pass["passed"] is True,
        "stt3_planted_wer_cer_failed": (
            not stt3_planted_wer["passed"]
            and not stt3_planted_wer["gate_checks"]["wer_within_threshold"]
            and not stt3_planted_wer["gate_checks"]["paired_wer_ci_contains_zero_all_languages"]
        ),
        "stt3_planted_rtf_latency_failed": (
            not stt3_planted_rtf["passed"]
            and not stt3_planted_rtf["gate_checks"]["p95_rtf_within_threshold"]
            and not stt3_planted_rtf["gate_checks"]["p95_latency_within_threshold"]
        ),
        "stt3_planted_empty_refused": (
            not stt3_planted_empty["passed"]
            and not stt3_planted_empty["gate_checks"]["empty_transcript_refusal"]
            and not stt3_planted_empty["speed_rank_eligible"]
        ),
        "stt3_planted_hallucination_loop_refused": (
            not stt3_planted_loop["passed"]
            and not stt3_planted_loop["gate_checks"]["hallucination_loop_refusal"]
            and not stt3_planted_loop["speed_rank_eligible"]
        ),
        "stt3_planted_silent_tail_drop_refused": (
            not stt3_planted_tail["passed"]
            and not stt3_planted_tail["gate_checks"]["silent_tail_drop_refusal"]
            and not stt3_planted_tail["speed_rank_eligible"]
        ),
        "stt3_planted_frozen_pin_refused": (
            not stt3_planted_pin["passed"]
            and not stt3_planted_pin["gate_checks"]["frozen_reference_pin_valid"]
        ),
        "stt7_fitted_pass": stt7_fitted_pass["passed"] is True,
        "stt7_analytical_pass": stt7_analytical_pass["passed"] is True,
        "stt7_planted_slope_drift_detected": (
            not stt7_planted_slope_drift["passed"]
            and stt7_planted_slope_drift["drift_summary"]["slope_drift_detected"]
        ),
        "stt7_planted_ood_detected": (
            not stt7_planted_ood["passed"]
            and stt7_planted_ood["ood_summary"]["ood_detected"]
            and not stt7_planted_ood["gate_checks"]["ood_fraction_within_threshold"]
        ),
        "all_negative_probes_refused": all(v["refused"] for v in negative_probes.values()),
    }
    if not all(checks.values()):
        raise STT3STT7EvalError(f"Self-test invariant failed: {checks}")

    payload = round_floats(
        {
            "contract_version": CONTRACT_VERSION,
            "era": ERA_ID,
            "task_class": "non-inference",
            "mode": "self_test",
            "inference_executed": False,
            "self_test_passed": True,
            "checks": checks,
            "stt3_passing_eval": stt3_pass,
            "stt3_planted_regressions": {
                "wer_cer": {
                    "verdict": stt3_planted_wer["verdict"],
                    "failure_reasons": stt3_planted_wer["failure_reasons"],
                    "pooled_wer_pct": stt3_planted_wer["candidate_summary"]["pooled_wer_pct"],
                    "pooled_cer_pct": stt3_planted_wer["candidate_summary"]["pooled_cer_pct"],
                },
                "rtf_latency": {
                    "verdict": stt3_planted_rtf["verdict"],
                    "failure_reasons": stt3_planted_rtf["failure_reasons"],
                    "rtf_p95": stt3_planted_rtf["candidate_summary"]["rtf_p95"],
                    "latency_p95_ms": stt3_planted_rtf["candidate_summary"]["latency_p95_ms"],
                },
                "empty_transcript": {
                    "verdict": stt3_planted_empty["verdict"],
                    "failure_reasons": stt3_planted_empty["failure_reasons"],
                    "speed_rank_eligible": stt3_planted_empty["speed_rank_eligible"],
                },
                "hallucination_loop": {
                    "verdict": stt3_planted_loop["verdict"],
                    "failure_reasons": stt3_planted_loop["failure_reasons"],
                    "speed_rank_eligible": stt3_planted_loop["speed_rank_eligible"],
                },
                "silent_tail_drop": {
                    "verdict": stt3_planted_tail["verdict"],
                    "failure_reasons": stt3_planted_tail["failure_reasons"],
                    "speed_rank_eligible": stt3_planted_tail["speed_rank_eligible"],
                },
                "frozen_pin_mismatch": {
                    "verdict": stt3_planted_pin["verdict"],
                    "failure_reasons": stt3_planted_pin["failure_reasons"],
                },
            },
            "stt7_fitted_eval": stt7_fitted_pass,
            "stt7_analytical_eval": stt7_analytical_pass,
            "stt7_planted_regressions": {
                "slope_drift": {
                    "verdict": stt7_planted_slope_drift["verdict"],
                    "failure_reasons": stt7_planted_slope_drift["failure_reasons"],
                    "drift_summary": stt7_planted_slope_drift["drift_summary"],
                },
                "ood_duration": {
                    "verdict": stt7_planted_ood["verdict"],
                    "failure_reasons": stt7_planted_ood["failure_reasons"],
                    "ood_summary": stt7_planted_ood["ood_summary"],
                },
            },
            "negative_guard_probes": negative_probes,
            "hygiene_violations": [],
        }
    )
    violations = check_json_hygiene(payload)
    if violations:
        raise STT3STT7EvalError(f"Self-test output failed JSON hygiene: {violations}")
    return payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic offline evaluator for STT3 acceptance gate & STT7 latency/RTF model"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic offline STT3+STT7 verification suite and emit hygiene-clean JSON.",
    )
    mode.add_argument(
        "--replay-json",
        type=Path,
        help="Path to an offline JSON bundle containing stt3 and/or stt7 evaluation inputs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write hygiene-checked JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.self_test:
            payload = run_self_test()
        else:
            payload = replay_json_file(args.replay_json)
    except (STT3STT7EvalError, scorer.ScorerError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2

    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
