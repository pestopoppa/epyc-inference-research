#!/usr/bin/env python3
"""CS-4 Annex S Voice Evaluation Corpus Schema, Verifier & Deterministic Generator.

Implements strict fail-closed corpus validation and deterministic text-script /
manifest generation for ``handoffs/active/speech-and-multimodal.md`` (``CS-4``)
under ``measurement/protocols/speech.md`` (Annex S):
  1. Language set (``en``, ``it`` mandatory; ``de``, ``fr`` optional)
  2. Paralinguistic set (``neutral``, ``quiet``, ``whisper``, ``hesitation``,
     ``sarcasm``, ``laughter``, ``frustration``, ``noise`` in ``en`` and ``it``)
     with fail-closed non-synthetic real-human-recording enforcement
  3. Routing set (balanced ``LOCAL`` vs ``ORCH`` across all 8 subcategories)
  4. Exact-value fidelity set (``number``, ``proper_noun``, ``command``, ``url``)
  5. Multi-turn referent & interruption scripts

Also provides a read-only on-disk fixture audit covering existing speech assets
under ``epyc-inference-research/data/`` and ``/mnt/raid0/llm/data/``.

Zero GPU touches, zero live inference, zero synthetic audio fabrication for
human-recording slots.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping
import wave

DEFAULT_RESEARCH_ROOT = Path("/workspace/repos/epyc-inference-research")
DEFAULT_RAID_DATA_ROOT = Path("/mnt/raid0/llm/data")
DEFAULT_WHISPER_MODELS_ROOT = Path("/mnt/raid0/llm/whisper.cpp/models")
DEFAULT_OUTPUT_MANIFEST = (
    DEFAULT_RESEARCH_ROOT
    / "data"
    / "c26-campaign-20261130"
    / "CS-4-VOICE-CORPUS-MANIFEST.json"
)

SCHEMA_ID = "epyc.cs4_voice_corpus_manifest.v1"
CORPUS_ID = "cs4-voice-eval-corpus-v1"
ANNEX_PROTOCOL = "Annex S (P-STT-1 / CS-4)"

REQUIRED_SETS: tuple[str, ...] = (
    "language",
    "paralinguistic",
    "routing",
    "exact_value_fidelity",
    "multi_turn_referent_interruption",
)
MANDATORY_LANGUAGES: tuple[str, ...] = ("en", "it")
OPTIONAL_LANGUAGES: tuple[str, ...] = ("de", "fr")
VALID_SPLITS: tuple[str, ...] = ("selection", "confirmation")

PARALINGUISTIC_CLASSES: tuple[str, ...] = (
    "neutral",
    "quiet",
    "whisper",
    "hesitation",
    "sarcasm",
    "laughter",
    "frustration",
    "noise",
)
ROUTING_LOCAL_SUBCATEGORIES: tuple[str, ...] = ("social", "backchannel", "control")
ROUTING_ORCH_SUBCATEGORIES: tuple[str, ...] = (
    "factual",
    "reasoning",
    "code",
    "memory",
    "current_events",
)
EXACT_VALUE_CATEGORIES: tuple[str, ...] = ("number", "proper_noun", "command", "url")
SCRIPT_KINDS: tuple[str, ...] = (
    "referent_resolution",
    "barge_in_interruption",
    "self_correction_overlap",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
URL_RE = re.compile(r"^https?://[^\s]+$")
NUMBER_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:%|ms|s|Hz|kHz|GB|GiB)?$")
LONG_NUMERIC_RUN_RE = re.compile(r"(?<![0-9A-Za-z])\d{12,19}(?![0-9A-Za-z])")

SYNTHETIC_SOURCE_TOKENS: tuple[str, ...] = (
    "synthetic",
    "synthetic_tts",
    "tts",
    "qwentts",
    "qwen-tts",
    "kokoro",
    "piper",
    "coqui",
    "elevenlabs",
    "vits",
    "bark",
    "synth-",
    "synth_",
)

AWAITING_HUMAN_STATUS = "AWAITING_HUMAN_PCM_RECORDING"
RECORDED_STATUS = "RECORDED"


class CS4CorpusError(ValueError):
    """Fail-closed typed validation error with machine-readable reason code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass(frozen=True)
class PCMVerificationResult:
    """Verified decoded-PCM identity and Annex S duration metadata."""

    pcm_sha256: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    sample_count: int
    duration_s: float


def sha256_text(text: str) -> str:
    """Deterministic UTF-8 SHA-256 of normalized whitespace-stripped text."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """SHA-256 of canonical manifest JSON excluding ``frozen_manifest_sha256``."""
    body = {k: v for k, v in manifest.items() if k != "frozen_manifest_sha256"}
    blob = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_pcm_sha256(
    source: bytes | bytearray | Path | str,
    expected_sha256: str | None,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width_bytes: int = 2,
    is_wav: bool | None = None,
) -> PCMVerificationResult:
    """Verify SHA-256 over decoded PCM samples (never container file bytes).

    Annex S §1.2: every utterance is bound to the SHA-256 of its decoded PCM
    samples, with duration derived strictly from decoded sample_count / sample_rate.
    """
    if not isinstance(expected_sha256, str) or not HEX64_RE.match(expected_sha256):
        raise CS4CorpusError(
            "invalid_pcm_sha256",
            f"expected 64-char lowercase hex sha256, got {expected_sha256!r}",
        )

    raw_bytes: bytes
    treat_as_wav: bool
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.is_file():
            raise CS4CorpusError("missing_pcm_source", f"file not found: {path}")
        raw_bytes = path.read_bytes()
        treat_as_wav = (
            path.suffix.lower() == ".wav" if is_wav is None else bool(is_wav)
        )
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        treat_as_wav = (
            raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE"
            if is_wav is None
            else bool(is_wav)
        )
    else:
        raise CS4CorpusError("invalid_pcm_source", type(source).__name__)

    if not raw_bytes:
        raise CS4CorpusError("missing_pcm_bytes", "empty PCM/audio payload")

    if treat_as_wav:
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                actual_channels = wf.getnchannels()
                actual_width = wf.getsampwidth()
                actual_rate = wf.getframerate()
                n_frames = wf.getnframes()
                pcm_frames = wf.readframes(n_frames)
        except wave.Error as exc:
            raise CS4CorpusError("unreadable_wav", str(exc)) from exc
        if actual_rate != sample_rate or actual_channels != channels or actual_width != sample_width_bytes:
            raise CS4CorpusError(
                "pcm_format_mismatch",
                (
                    f"expected {sample_rate}Hz/{channels}ch/{sample_width_bytes}B, "
                    f"got {actual_rate}Hz/{actual_channels}ch/{actual_width}B"
                ),
            )
    else:
        pcm_frames = raw_bytes
        frame_bytes = channels * sample_width_bytes
        if frame_bytes <= 0 or len(pcm_frames) % frame_bytes != 0:
            raise CS4CorpusError(
                "pcm_frame_alignment_error",
                f"byte length {len(pcm_frames)} not divisible by frame size {frame_bytes}",
            )
        n_frames = len(pcm_frames) // frame_bytes

    if n_frames <= 0 or not pcm_frames:
        raise CS4CorpusError("empty_pcm_frames", "decoded PCM frame count is zero")

    actual_sha256 = hashlib.sha256(pcm_frames).hexdigest()
    if actual_sha256 != expected_sha256:
        raise CS4CorpusError(
            "pcm_sha256_mismatch",
            f"expected {expected_sha256}, actual {actual_sha256}",
        )

    return PCMVerificationResult(
        pcm_sha256=actual_sha256,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width_bytes,
        sample_count=n_frames,
        duration_s=round(n_frames / float(sample_rate), 6),
    )


def _contains_synthetic_marker(item: Mapping[str, Any]) -> str | None:
    """Return matching synthetic marker if item metadata indicates synthetic TTS."""
    if item.get("is_synthetic") is True:
        return "is_synthetic=True"
    fields_to_check = (
        "audio_source_kind",
        "origin",
        "generator",
        "tts_engine",
        "speaker_id",
        "provenance",
    )
    for key in fields_to_check:
        val = item.get(key)
        if not isinstance(val, str):
            continue
        low = val.lower()
        for tok in SYNTHETIC_SOURCE_TOKENS:
            if tok in low:
                return f"{key}={val!r}"
    return None


def verify_split_disjointness(items: Iterable[Mapping[str, Any]]) -> None:
    """Enforce strict disjointness between selection and confirmation splits."""
    buckets: dict[str, dict[str, set[str]]] = {
        split: {
            "item_id": set(),
            "speaker_id": set(),
            "dialogue_id": set(),
            "text_sha256": set(),
            "pcm_sha256": set(),
        }
        for split in VALID_SPLITS
    }
    seen_ids: set[str] = set()

    for idx, item in enumerate(items):
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise CS4CorpusError("missing_item_id", f"index {idx}")
        if item_id in seen_ids:
            raise CS4CorpusError("duplicate_item_id", item_id)
        seen_ids.add(item_id)

        split = item.get("split")
        if split not in VALID_SPLITS:
            raise CS4CorpusError("invalid_split", f"{item_id}: {split!r}")

        speaker_id = item.get("speaker_id")
        if not isinstance(speaker_id, str) or not speaker_id:
            raise CS4CorpusError("missing_speaker_id", item_id)

        text_sha = item.get("text_sha256")
        if not isinstance(text_sha, str) or not HEX64_RE.match(text_sha):
            raise CS4CorpusError("invalid_text_sha256", f"{item_id}: {text_sha!r}")

        buckets[split]["item_id"].add(item_id)
        buckets[split]["speaker_id"].add(speaker_id)
        buckets[split]["text_sha256"].add(text_sha)

        dlg = item.get("dialogue_id")
        if isinstance(dlg, str) and dlg:
            buckets[split]["dialogue_id"].add(dlg)

        pcm_sha = item.get("pcm_sha256")
        if isinstance(pcm_sha, str) and pcm_sha:
            buckets[split]["pcm_sha256"].add(pcm_sha)

    sel = buckets["selection"]
    conf = buckets["confirmation"]

    for field, reason in (
        ("speaker_id", "speaker_split_leak"),
        ("dialogue_id", "dialogue_split_leak"),
        ("text_sha256", "text_split_leak"),
        ("pcm_sha256", "pcm_split_leak"),
    ):
        overlap = sel[field] & conf[field]
        if overlap:
            sample = sorted(overlap)[0]
            raise CS4CorpusError(
                reason, f"{field} {sample!r} appears in both selection and confirmation"
            )


def _verify_exact_value_item(item: Mapping[str, Any]) -> set[str]:
    """Verify exact-value tokens appear verbatim in reference_answer_text."""
    item_id = str(item.get("item_id"))
    answer_text = item.get("reference_answer_text")
    if not isinstance(answer_text, str) or not answer_text.strip():
        raise CS4CorpusError("missing_reference_answer_text", item_id)

    tokens = item.get("exact_value_tokens")
    if not isinstance(tokens, list) or not tokens:
        raise CS4CorpusError("missing_exact_value_tokens", item_id)

    seen_categories: set[str] = set()
    for tok in tokens:
        if not isinstance(tok, Mapping):
            raise CS4CorpusError("invalid_exact_value_token", item_id)
        cat = tok.get("category")
        val = tok.get("value")
        if cat not in EXACT_VALUE_CATEGORIES:
            raise CS4CorpusError("invalid_exact_value_category", f"{item_id}: {cat!r}")
        if not isinstance(val, str) or not val:
            raise CS4CorpusError("empty_exact_value", item_id)
        if val not in answer_text:
            raise CS4CorpusError(
                "exact_value_missing_from_answer",
                f"{item_id}: {val!r} not in reference_answer_text",
            )
        if cat == "url" and not URL_RE.match(val):
            raise CS4CorpusError("invalid_url_exact_value", f"{item_id}: {val!r}")
        if cat == "number" and not NUMBER_RE.match(val):
            raise CS4CorpusError("invalid_number_exact_value", f"{item_id}: {val!r}")
        seen_categories.add(cat)
    return seen_categories


def _verify_multiturn_item(item: Mapping[str, Any]) -> None:
    """Verify multi-turn referent / interruption script structure."""
    item_id = str(item.get("item_id"))
    kind = item.get("script_kind")
    if kind not in SCRIPT_KINDS:
        raise CS4CorpusError("invalid_script_kind", f"{item_id}: {kind!r}")
    turns = item.get("turns")
    if not isinstance(turns, list) or len(turns) < 3:
        raise CS4CorpusError("insufficient_script_turns", f"{item_id}: need >= 3 turns")
    roles: set[str] = set()
    has_marker = False
    for expected_idx, turn in enumerate(turns, start=1):
        if not isinstance(turn, Mapping):
            raise CS4CorpusError("invalid_turn_entry", item_id)
        if turn.get("turn_index") != expected_idx:
            raise CS4CorpusError("non_sequential_turn_index", f"{item_id}: {turn.get('turn_index')}")
        role = turn.get("speaker_role")
        if role not in ("user", "assistant"):
            raise CS4CorpusError("invalid_turn_speaker_role", f"{item_id}: {role!r}")
        roles.add(role)
        text = turn.get("text")
        if not isinstance(text, str) or not text.strip():
            raise CS4CorpusError("empty_turn_text", item_id)
        if turn.get("text_sha256") != sha256_text(text):
            raise CS4CorpusError("turn_text_sha256_mismatch", f"{item_id} turn {expected_idx}")
        if turn.get("interruption_event") or turn.get("referent_target"):
            has_marker = True
    if roles != {"user", "assistant"}:
        raise CS4CorpusError("missing_dialogue_roles", f"{item_id}: {sorted(roles)}")
    if not has_marker:
        raise CS4CorpusError("missing_referent_or_interruption_marker", item_id)


def verify_corpus_manifest(
    manifest: Mapping[str, Any],
    *,
    verify_recorded_pcm_files: bool = False,
) -> dict[str, Any]:
    """Strictly validate a CS-4 voice evaluation corpus manifest fail-closed."""
    if not isinstance(manifest, Mapping):
        raise CS4CorpusError("unreadable_manifest", "manifest must be a mapping")
    if manifest.get("schema") != SCHEMA_ID:
        raise CS4CorpusError("invalid_schema", repr(manifest.get("schema")))

    raw_blob = json.dumps(manifest, sort_keys=True)
    if "/tmp/" in raw_blob:
        raise CS4CorpusError("ephemeral_tmp_path_forbidden", "manifest contains '/tmp/'")
    if LONG_NUMERIC_RUN_RE.search(raw_blob):
        raise CS4CorpusError(
            "standalone_long_numeric_string",
            "manifest contains standalone 12-19 digit numeric string",
        )

    if "frozen_manifest_sha256" in manifest and manifest["frozen_manifest_sha256"] is not None:
        expected_freeze = manifest["frozen_manifest_sha256"]
        if expected_freeze != canonical_manifest_sha256(manifest):
            raise CS4CorpusError(
                "frozen_manifest_sha256_mismatch",
                f"expected {expected_freeze}, computed {canonical_manifest_sha256(manifest)}",
            )

    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise CS4CorpusError("missing_items", "items must be a non-empty list")

    verify_split_disjointness(items)

    by_set: dict[str, list[Mapping[str, Any]]] = {s: [] for s in REQUIRED_SETS}
    for item in items:
        set_name = item.get("set_name")
        if set_name not in by_set:
            raise CS4CorpusError("unknown_set_name", f"{item.get('item_id')}: {set_name!r}")

        lang = item.get("language")
        allowed_langs = (
            set(MANDATORY_LANGUAGES) | set(OPTIONAL_LANGUAGES)
            if set_name == "language"
            else set(MANDATORY_LANGUAGES)
        )
        if lang not in allowed_langs:
            raise CS4CorpusError("unsupported_language", f"{item.get('item_id')}: {lang!r}")

        # Verify text_sha256 matches prompt_text (or concatenated turn texts)
        if set_name == "multi_turn_referent_interruption":
            joined = " | ".join(t.get("text", "") for t in (item.get("turns") or []))
            if item.get("text_sha256") != sha256_text(joined):
                raise CS4CorpusError("text_sha256_mismatch", str(item.get("item_id")))
        else:
            prompt_text = item.get("prompt_text")
            if not isinstance(prompt_text, str) or not prompt_text.strip():
                raise CS4CorpusError("missing_prompt_text", str(item.get("item_id")))
            if item.get("text_sha256") != sha256_text(prompt_text):
                raise CS4CorpusError("text_sha256_mismatch", str(item.get("item_id")))

        # Recording status & PCM-SHA-256 contract
        status = item.get("recording_status")
        requires_human = bool(item.get("requires_human_recording"))
        if set_name in ("paralinguistic", "multi_turn_referent_interruption") and not requires_human:
            raise CS4CorpusError(
                "human_recording_required",
                f"{item.get('item_id')}: set {set_name} requires requires_human_recording=True",
            )

        if requires_human or set_name == "paralinguistic":
            synth_hit = _contains_synthetic_marker(item)
            if synth_hit is not None:
                raise CS4CorpusError(
                    "synthetic_tts_in_paralinguistic_set",
                    f"{item.get('item_id')}: synthetic marker {synth_hit}",
                )
            if item.get("audio_source_kind") != "real_human_recording":
                raise CS4CorpusError(
                    "non_human_audio_source",
                    f"{item.get('item_id')}: audio_source_kind={item.get('audio_source_kind')!r}",
                )

        if status == AWAITING_HUMAN_STATUS:
            if item.get("pcm_sha256") is not None:
                raise CS4CorpusError(
                    "awaiting_slot_must_not_have_pcm_sha256",
                    str(item.get("item_id")),
                )
        elif status == RECORDED_STATUS:
            pcm_sha = item.get("pcm_sha256")
            if not isinstance(pcm_sha, str) or not HEX64_RE.match(pcm_sha):
                raise CS4CorpusError("missing_or_invalid_pcm_sha256", str(item.get("item_id")))
            sr = item.get("sample_rate")
            ch = item.get("channels")
            sc = item.get("sample_count")
            dur = item.get("duration_s")
            if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (sr, ch, sc)):
                raise CS4CorpusError("invalid_pcm_metadata", str(item.get("item_id")))
            if not isinstance(dur, (int, float)) or dur <= 0:
                raise CS4CorpusError("invalid_pcm_duration", str(item.get("item_id")))
            if verify_recorded_pcm_files:
                pcm_path = item.get("pcm_path")
                if not isinstance(pcm_path, str) or not pcm_path:
                    raise CS4CorpusError("missing_pcm_path", str(item.get("item_id")))
                verify_pcm_sha256(
                    Path(pcm_path),
                    pcm_sha,
                    sample_rate=sr,
                    channels=ch,
                    sample_width_bytes=int(item.get("sample_width_bytes", 2)),
                )
        else:
            raise CS4CorpusError("invalid_recording_status", f"{item.get('item_id')}: {status!r}")

        by_set[set_name].append(item)

    # Set-level completeness and balance assertions
    for set_name, set_items in by_set.items():
        splits_present = {i["split"] for i in set_items}
        if splits_present != set(VALID_SPLITS):
            raise CS4CorpusError(
                "missing_split_in_set",
                f"{set_name}: splits present={sorted(splits_present)}",
            )
        for split in VALID_SPLITS:
            langs_in_split = {i["language"] for i in set_items if i["split"] == split}
            if not set(MANDATORY_LANGUAGES).issubset(langs_in_split):
                raise CS4CorpusError(
                    "missing_mandatory_language",
                    f"{set_name}/{split}: langs={sorted(langs_in_split)}",
                )

    # Set 2: paralinguistic class coverage across both en and it in both splits
    para_items = by_set["paralinguistic"]
    for split in VALID_SPLITS:
        for lang in MANDATORY_LANGUAGES:
            classes = {
                i.get("paralinguistic_class")
                for i in para_items
                if i["split"] == split and i["language"] == lang
            }
            missing = set(PARALINGUISTIC_CLASSES) - classes
            if missing:
                raise CS4CorpusError(
                    "incomplete_paralinguistic_coverage",
                    f"{split}/{lang} missing {sorted(missing)}",
                )

    # Set 3: routing balance LOCAL vs ORCH + subcategory coverage
    routing_items = by_set["routing"]
    seen_subcats: set[str] = set()
    for split in VALID_SPLITS:
        split_items = [i for i in routing_items if i["split"] == split]
        local_n = sum(1 for i in split_items if i.get("routing_label") == "LOCAL")
        orch_n = sum(1 for i in split_items if i.get("routing_label") == "ORCH")
        if local_n == 0 or orch_n == 0 or local_n != orch_n:
            raise CS4CorpusError(
                "unbalanced_routing_labels",
                f"{split}: LOCAL={local_n}, ORCH={orch_n}",
            )
    for item in routing_items:
        lbl = item.get("routing_label")
        sub = item.get("routing_subcategory")
        if lbl == "LOCAL" and sub not in ROUTING_LOCAL_SUBCATEGORIES:
            raise CS4CorpusError("invalid_routing_subcategory", f"{item['item_id']}: {lbl}/{sub}")
        if lbl == "ORCH" and sub not in ROUTING_ORCH_SUBCATEGORIES:
            raise CS4CorpusError("invalid_routing_subcategory", f"{item['item_id']}: {lbl}/{sub}")
        if lbl not in ("LOCAL", "ORCH"):
            raise CS4CorpusError("invalid_routing_label", f"{item['item_id']}: {lbl!r}")
        seen_subcats.add(f"{lbl}:{sub}")
    expected_subcats = {f"LOCAL:{s}" for s in ROUTING_LOCAL_SUBCATEGORIES} | {
        f"ORCH:{s}" for s in ROUTING_ORCH_SUBCATEGORIES
    }
    if seen_subcats != expected_subcats:
        raise CS4CorpusError(
            "incomplete_routing_subcategories",
            f"missing {sorted(expected_subcats - seen_subcats)}",
        )

    # Set 4: exact_value_fidelity
    fidelity_items = by_set["exact_value_fidelity"]
    for split in VALID_SPLITS:
        split_cats: set[str] = set()
        for item in fidelity_items:
            if item["split"] == split:
                split_cats |= _verify_exact_value_item(item)
        if split_cats != set(EXACT_VALUE_CATEGORIES):
            raise CS4CorpusError(
                "incomplete_exact_value_categories",
                f"{split} missing {sorted(set(EXACT_VALUE_CATEGORIES) - split_cats)}",
            )

    # Set 5: multi_turn_referent_interruption
    mt_items = by_set["multi_turn_referent_interruption"]
    for item in mt_items:
        _verify_multiturn_item(item)

    return {
        "valid": True,
        "total_items": len(items),
        "per_set_counts": {k: len(v) for k, v in by_set.items()},
        "awaiting_human_recording_count": sum(
            1 for i in items if i["recording_status"] == AWAITING_HUMAN_STATUS
        ),
        "recorded_count": sum(
            1 for i in items if i["recording_status"] == RECORDED_STATUS
        ),
    }


def _speaker_for(split: str, set_code: str, lang: str, idx: int) -> str:
    prefix = "human-sel" if split == "selection" else "human-conf"
    return f"{prefix}-{set_code}-{lang}-spk{idx:02d}"


def build_cs4_template_items() -> list[dict[str, Any]]:
    """Build deterministic, disjoint text-script + human-slot template covering all 5 CS-4 sets."""
    items: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Set 1: language (en, it mandatory; de, fr optional)
    # ------------------------------------------------------------------
    lang_scripts: dict[str, dict[str, list[str]]] = {
        "en": {
            "selection": [
                "Read back the current memory bandwidth baseline from the November preflight check.",
                "List the three candidate kernel patches queued for tonight's validation window.",
            ],
            "confirmation": [
                "Confirm whether the fallback voice route returns HTTP 503 before lease acquisition.",
                "Summarize the differences between the deterministic stubbing arm and raw tail retention.",
            ],
        },
        "it": {
            "selection": [
                "Controlla se il canale vocale italiano applica la normalizzazione numerica prima della sintesi.",
                "Elenca i nodi disponibili sul server locale prima di avviare la coda di test.",
            ],
            "confirmation": [
                "Verifica che la latenza di cancellazione resti sotto la soglia dei cinquanta millisecondi.",
                "Conferma quale modello di trascrizione gestisce i turni brevi senza tagli prematuri.",
            ],
        },
        "de": {
            "selection": [
                "Pruefe bitte die aktuelle Speicherbandbreite vor dem naechsten CPU-Lauf.",
            ],
            "confirmation": [
                "Bestaetige die aktive Modellkonfiguration auf Port achttausenddreiundachtzig.",
            ],
        },
        "fr": {
            "selection": [
                "Verifie si la file vocale interrompt correctement le flux audio en cours.",
            ],
            "confirmation": [
                "Indique le nombre de segments conserves apres la derniere compaction.",
            ],
        },
    }
    for lang, split_map in lang_scripts.items():
        tier = "mandatory" if lang in MANDATORY_LANGUAGES else "optional"
        for split, prompts in split_map.items():
            for idx, prompt in enumerate(prompts, start=1):
                items.append(
                    {
                        "item_id": f"cs4-s1-lang-{lang}-{split[:3]}-{idx:02d}",
                        "set_name": "language",
                        "split": split,
                        "language": lang,
                        "language_tier": tier,
                        "speaker_id": _speaker_for(split, "s1", lang, idx),
                        "dialogue_id": None,
                        "prompt_text": prompt,
                        "text_sha256": sha256_text(prompt),
                        "requires_human_recording": True,
                        "audio_source_kind": "real_human_recording",
                        "recording_status": AWAITING_HUMAN_STATUS,
                        "pcm_sha256": None,
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_width_bytes": 2,
                    }
                )

    # ------------------------------------------------------------------
    # Set 2: paralinguistic (8 classes x 2 mandatory langs x 2 splits = 32)
    # ------------------------------------------------------------------
    para_templates: dict[str, dict[str, tuple[str, str]]] = {
        "neutral": {
            "en": (
                "Set the sampling temperature to zero point two and run the check.",
                "Open the session index and verify the last checkpoint timestamp.",
            ),
            "it": (
                "Imposta la temperatura a zero virgola due ed esegui il controllo.",
                "Apri l'indice della sessione e verifica l'ultimo salvataggio.",
            ),
        },
        "quiet": {
            "en": (
                "Keep your voice low, tell me if the background build finished cleanly.",
                "Speak softly and check whether the night run left any warning logs.",
            ),
            "it": (
                "Parla piano, dimmi se la compilazione in coda e terminata bene.",
                "Con voce bassa, controlla se il turno notturno ha lasciato avvisi.",
            ),
        },
        "whisper": {
            "en": (
                "Whispering now, can you still catch the exact port number four zero four?",
                "Just between us, pause the outgoing broadcast and confirm mute state.",
            ),
            "it": (
                "Sussurrando adesso, riesci comunque a capire la porta quattro zero quattro?",
                "A bassa voce, metti in pausa l'audio in uscita e conferma il silenzio.",
            ),
        },
        "hesitation": {
            "en": (
                "Wait, um, let me check which branch... no, hold on, keep the stable one.",
                "So, uh, maybe run the small test first, or... wait, check the diff.",
            ),
            "it": (
                "Aspetta, ehm, fammi vedere quale ramo... no, fermo, tieni quello stabile.",
                "Allora, cioe, prova prima il test corto, oppure... aspetta, guarda il diff.",
            ),
        },
        "sarcasm": {
            "en": (
                "Oh wonderful, another silent fallback, that is definitely what we wanted.",
                "Great job losing the only identifier right before the final turn.",
            ),
            "it": (
                "Fantastico, un altro fallback silenzioso, era proprio quello che ci serviva.",
                "Ottima mossa cancellare l'unico identificatore proprio prima della risposta.",
            ),
        },
        "laughter": {
            "en": (
                "Haha, okay, that retry loop ran six times for a one-line typo!",
                "Hahaha, seriously, it guessed the port number on the very first try!",
            ),
            "it": (
                "Haha, va bene, quel ciclo ha riprovato sei volte per una virgola!",
                "Hahaha, davvero, ha indovinato il numero di porta al primo colpo!",
            ),
        },
        "frustration": {
            "en": (
                "Stop repeating the disclaimer, just give me the file path and line number.",
                "No, I already told you twice, do not truncate the error trace!",
            ),
            "it": (
                "Smetti di ripetere la premessa, dammi subito il file e la riga esatta.",
                "No, te l'ho gia detto due volte, non troncare il messaggio di errore!",
            ),
        },
        "noise": {
            "en": (
                "With fan noise behind me, confirm the two-hundred-ten GPU card temperature.",
                "Over keyboard clatter here, read the status of worker slot three.",
            ),
            "it": (
                "Con il rumore della ventola dietro, conferma la temperatura della scheda.",
                "Sopra il rumore della tastiera, leggi lo stato dello slot tre.",
            ),
        },
    }
    for cls_idx, pclass in enumerate(PARALINGUISTIC_CLASSES, start=1):
        for lang in MANDATORY_LANGUAGES:
            sel_text, conf_text = para_templates[pclass][lang]
            for split, text in (("selection", sel_text), ("confirmation", conf_text)):
                items.append(
                    {
                        "item_id": f"cs4-s2-para-{pclass}-{lang}-{split[:3]}",
                        "set_name": "paralinguistic",
                        "split": split,
                        "language": lang,
                        "paralinguistic_class": pclass,
                        "speaker_id": _speaker_for(split, "s2", lang, cls_idx),
                        "dialogue_id": None,
                        "prompt_text": text,
                        "text_sha256": sha256_text(text),
                        "requires_human_recording": True,
                        "audio_source_kind": "real_human_recording",
                        "recording_status": AWAITING_HUMAN_STATUS,
                        "pcm_sha256": None,
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_width_bytes": 2,
                    }
                )

    # ------------------------------------------------------------------
    # Set 3: routing (LOCAL vs ORCH balanced: 10 LOCAL + 10 ORCH per split = 40)
    # ------------------------------------------------------------------
    routing_spec: list[tuple[str, str, str, str, str]] = [
        # (routing_label, subcat, lang, selection_text, confirmation_text)
        ("LOCAL", "social", "en", "Good morning, ready to start?", "Thanks, appreciate the quick check."),
        ("LOCAL", "social", "it", "Buongiorno, sei pronto per iniziare?", "Grazie, perfetto cosi per adesso."),
        ("LOCAL", "backchannel", "en", "Uh huh, go ahead.", "Right, keep going."),
        ("LOCAL", "backchannel", "it", "Si si, continua pure.", "Certo, ti seguo."),
        ("LOCAL", "control", "en", "Stop playback right now.", "Repeat the last sentence slower."),
        ("LOCAL", "control", "it", "Ferma subito la riproduzione.", "Ripeti l'ultima frase piu piano."),
        ("LOCAL", "social", "en", "Hey, can you hear me clearly?", "All good, talk to you soon."),
        ("LOCAL", "backchannel", "it", "Va bene, dimmi.", "Capito, avanti."),
        ("LOCAL", "control", "en", "Mute the microphone feed.", "Pause for five seconds."),
        ("LOCAL", "control", "it", "Silenzia il microfono adesso.", "Salta al punto successivo."),
        ("ORCH", "factual", "en", "What kernel commit is production v10 frozen at?", "Which port serves the 27B architect critic model?"),
        ("ORCH", "factual", "it", "A quale commit e congelato il kernel v10 di produzione?", "Su quale porta risponde il modello critico 27B?"),
        ("ORCH", "reasoning", "en", "Why does enabling compaction_shadow still require two_level_condensation?", "Compare the tradeoffs between raw_tail and fifo at boundary turns."),
        ("ORCH", "reasoning", "it", "Perche compaction_shadow richiede comunque two_level_condensation attivo?", "Confronta i compromessi tra raw_tail e fifo ai punti di compattazione."),
        ("ORCH", "code", "en", "Find the line in session_summary.py that constructs CompactionQualityMonitor.", "Write a pytest assertion for split disjointness on speaker_id."),
        ("ORCH", "code", "it", "Trova la riga in routing_config.py che solleva HTTP 503 fail-closed.", "Scrivi un controllo Python che verifichi l'hash PCM decodificato."),
        ("ORCH", "memory", "en", "What decision did we record last week for private STT custody?", "Recall the exact reason CS-22 rejected the test Silero weights."),
        ("ORCH", "memory", "it", "Che decisione avevamo preso per la custodia privata dei dati STT?", "Ricorda perche CS-22 ha rifiutato i pesi Silero di test."),
        ("ORCH", "current_events", "en", "Check today's git status on epyc-inference-research and summarize open work.", "Inspect the latest c26 campaign receipts written today."),
        ("ORCH", "current_events", "it", "Controlla lo stato git odierno del repository di ricerca.", "Esamina gli ultimi ricevuti della campagna salvati oggi."),
    ]
    for r_idx, (r_label, subcat, lang, sel_txt, conf_txt) in enumerate(routing_spec, start=1):
        for split, txt in (("selection", sel_txt), ("confirmation", conf_txt)):
            items.append(
                {
                    "item_id": f"cs4-s3-route-{r_label.lower()}-{subcat}-{lang}-{split[:3]}-{r_idx:02d}",
                    "set_name": "routing",
                    "split": split,
                    "language": lang,
                    "routing_label": r_label,
                    "routing_subcategory": subcat,
                    "speaker_id": _speaker_for(split, "s3", lang, r_idx),
                    "dialogue_id": None,
                    "prompt_text": txt,
                    "text_sha256": sha256_text(txt),
                    "requires_human_recording": True,
                    "audio_source_kind": "real_human_recording",
                    "recording_status": AWAITING_HUMAN_STATUS,
                    "pcm_sha256": None,
                    "sample_rate": 16000,
                    "channels": 1,
                    "sample_width_bytes": 2,
                }
            )

    # ------------------------------------------------------------------
    # Set 4: exact_value_fidelity (4 categories x 2 langs x 2 splits = 16)
    # ------------------------------------------------------------------
    fidelity_cases: list[tuple[str, str, str, str, str, str]] = [
        # (cat, lang, split, prompt, answer, exact_value)
        ("number", "en", "selection", "What is the 96-thread STREAM read bandwidth?", "Measured 96-thread STREAM read is 539.3 GB/s.", "539.3"),
        ("number", "en", "confirmation", "What is the production llama-server version number?", "Frozen v10 reports binary build 10303.", "10303"),
        ("number", "it", "selection", "Qual e il limite di latenza per il primo token vocale?", "La soglia massima accettata e 50 ms.", "50"),
        ("number", "it", "confirmation", "Qual e la frequenza di campionamento richiesta da Annex S?", "Il corpus usa audio mono a 16000 Hz.", "16000"),
        ("proper_noun", "en", "selection", "Which module computes helpfulness scoring?", "Helpfulness scoring runs in CompactionQualityMonitor.", "CompactionQualityMonitor"),
        ("proper_noun", "en", "confirmation", "Which dataset repository hosts Earnings22 cleaned?", "The upstream repository is ArtificialAnalysis.", "ArtificialAnalysis"),
        ("proper_noun", "it", "selection", "Quale architettura GPU ospita il modello critico?", "Il modello gira su scheda AMD Instinct MI210.", "MI210"),
        ("proper_noun", "it", "confirmation", "Quale modello vocale fornisce la sintesi di fallback?", "Il fallback vocale usa Qwen3-TTS sulla porta locale.", "Qwen3-TTS"),
        ("command", "en", "selection", "How do I run the preflight bandwidth check?", "Execute scripts/session/preflight_membw.sh before benchmarking.", "scripts/session/preflight_membw.sh"),
        ("command", "en", "confirmation", "How do I verify runtime flag drift strictly?", "Run python3 scripts/validate/runtime_flags_drift.py --strict in repo root.", "runtime_flags_drift.py"),
        ("command", "it", "selection", "Quale comando verifica la firma del corpus turn-taking?", "Esegui tt_verify.py verify sul manifest del corpus.", "tt_verify.py"),
        ("command", "it", "confirmation", "Quale comando controlla il collegamento ggml?", "Lancia verify_ggml_linkage.sh prima della misura.", "verify_ggml_linkage.sh"),
        ("url", "en", "selection", "Where is the private STT custody repository hosted?", "Clone from https://github.com/pestopoppa/epyc-stt-corpus-private for private strata.", "https://github.com/pestopoppa/epyc-stt-corpus-private"),
        ("url", "en", "confirmation", "What local endpoint serves OpenAI-compatible chat?", "Send chat requests to http://127.0.0.1:8000/v1/chat/completions.", "http://127.0.0.1:8000/v1/chat/completions"),
        ("url", "it", "selection", "Qual e l'endpoint locale per i turni vocali?", "Invia le richieste a http://127.0.0.1:8000/v1/voice/turn.", "http://127.0.0.1:8000/v1/voice/turn"),
        ("url", "it", "confirmation", "Qual e l'endpoint di stato del servizio vocale?", "Controlla lo stato su http://127.0.0.1:9000/inference.", "http://127.0.0.1:9000/inference"),
    ]
    for f_idx, (cat, lang, split, prompt, answer, exact_val) in enumerate(fidelity_cases, start=1):
        items.append(
            {
                "item_id": f"cs4-s4-exact-{cat}-{lang}-{split[:3]}",
                "set_name": "exact_value_fidelity",
                "split": split,
                "language": lang,
                "exact_value_category": cat,
                "speaker_id": _speaker_for(split, "s4", lang, f_idx),
                "dialogue_id": None,
                "prompt_text": prompt,
                "reference_answer_text": answer,
                "exact_value_tokens": [{"category": cat, "value": exact_val}],
                "text_sha256": sha256_text(prompt),
                "requires_human_recording": True,
                "audio_source_kind": "real_human_recording",
                "recording_status": AWAITING_HUMAN_STATUS,
                "pcm_sha256": None,
                "sample_rate": 16000,
                "channels": 1,
                "sample_width_bytes": 2,
            }
        )

    # ------------------------------------------------------------------
    # Set 5: multi_turn_referent_interruption (3 kinds x 2 langs x 2 splits = 12)
    # ------------------------------------------------------------------
    mt_scripts: list[tuple[str, str, str, list[tuple[str, str, str | None, str | None]]]] = [
        (
            "referent_resolution",
            "en",
            "selection",
            [
                ("user", "Check the latency of port 8083 and port 9002.", None, "ports_8083_9002"),
                ("assistant", "Port 8083 is 42 tok/s; port 9002 is the TTS vocoder.", None, None),
                ("user", "Switch the default voice target to the first one.", None, "port_8083"),
            ],
        ),
        (
            "referent_resolution",
            "en",
            "confirmation",
            [
                ("user", "Compare raw_tail against fifo on the early boundary.", None, "arms_raw_tail_fifo"),
                ("assistant", "Raw tail had 0.08 blocked actions per step; fifo had 0.19.", None, None),
                ("user", "Keep the lower one and archive the other.", None, "arm_raw_tail"),
            ],
        ),
        (
            "referent_resolution",
            "it",
            "selection",
            [
                ("user", "Controlla i due file manifest_validator.py e routing_config.py.", None, "files_pair"),
                ("assistant", "Entrambi passano i controlli statici senza errori.", None, None),
                ("user", "Apri il secondo e leggi la soglia HTTP.", None, "routing_config.py"),
            ],
        ),
        (
            "referent_resolution",
            "it",
            "confirmation",
            [
                ("user", "Confronta il ramo principale con quello di shadow.", None, "branches_pair"),
                ("assistant", "Il ramo shadow non riscrive seg.consolidated.", None, None),
                ("user", "Esatto, prepara la decisione per quello.", None, "shadow_branch"),
            ],
        ),
        (
            "barge_in_interruption",
            "en",
            "selection",
            [
                ("user", "Give me a full walkthrough of every runtime flag in features.py.", None, None),
                ("assistant", "Starting with memrl, tools, scripts, streaming, openai_compat...", "assistant_monologue", None),
                ("user", "Stop there, only read the six compaction flags.", "barge_in_stop", "compaction_flags"),
            ],
        ),
        (
            "barge_in_interruption",
            "en",
            "confirmation",
            [
                ("user", "List all archived runs from October.", None, None),
                ("assistant", "October first had stt-cs4, October twentieth had speech-testsets...", "assistant_monologue", None),
                ("user", "Wait, skip October and jump straight to November 29.", "barge_in_redirect", "november_29"),
            ],
        ),
        (
            "barge_in_interruption",
            "it",
            "selection",
            [
                ("user", "Leggimi tutta la lista dei dataset pubblici disponibili.", None, None),
                ("assistant", "Abbiamo LibriSpeech, FLEURS in quattro lingue, Earnings22...", "assistant_monologue", None),
                ("user", "Basta cosi, dimmi solo quanti clip italiani ci sono.", "barge_in_stop", "it_clip_count"),
            ],
        ),
        (
            "barge_in_interruption",
            "it",
            "confirmation",
            [
                ("user", "Spiegami tutte le opzioni del pacchetto decisionale.", None, None),
                ("assistant", "L'opzione A mantiene tutto spento, l'opzione B accende...", "assistant_monologue", None),
                ("user", "Fermati sull'opzione C e dimmi il rollback.", "barge_in_redirect", "option_c_rollback"),
            ],
        ),
        (
            "self_correction_overlap",
            "en",
            "selection",
            [
                ("user", "Run the suite on card zero — actually no, card two — and pin threads.", "self_correction", "card_two"),
                ("assistant", "Understood, targeting card two with pinned host threads.", None, None),
                ("user", "And log the decoded PCM hash.", None, "pcm_hash"),
            ],
        ),
        (
            "self_correction_overlap",
            "en",
            "confirmation",
            [
                ("user", "Use French... sorry, Italian, for the paralinguistic take.", "self_correction", "lang_it"),
                ("assistant", "Switching the paralinguistic recording slot to Italian.", None, None),
                ("user", "Thank you, start when ready.", None, None),
            ],
        ),
        (
            "self_correction_overlap",
            "it",
            "selection",
            [
                ("user", "Imposta la soglia a quattrocento — no, cinquecento millisecondi.", "self_correction", "500ms"),
                ("assistant", "Soglia di silenzio impostata a 500 millisecondi.", None, None),
                ("user", "Perfetto, salva il profilo.", None, None),
            ],
        ),
        (
            "self_correction_overlap",
            "it",
            "confirmation",
            [
                ("user", "Invia a ottomila — intendevo ottomilaottantatre — il turno vocale.", "self_correction", "port_8083"),
                ("assistant", "Confermo il target sulla porta 8083.", None, None),
                ("user", "Procedi pure.", None, None),
            ],
        ),
    ]
    for m_idx, (kind, lang, split, raw_turns) in enumerate(mt_scripts, start=1):
        turns_payload = []
        joined_texts = []
        for t_idx, (role, txt, intr, ref) in enumerate(raw_turns, start=1):
            joined_texts.append(txt)
            turns_payload.append(
                {
                    "turn_index": t_idx,
                    "speaker_role": role,
                    "text": txt,
                    "text_sha256": sha256_text(txt),
                    "interruption_event": intr,
                    "referent_target": ref,
                }
            )
        dlg_id = f"cs4-s5-dlg-{kind[:5]}-{lang}-{split[:3]}-{m_idx:02d}"
        items.append(
            {
                "item_id": f"cs4-s5-mt-{kind[:5]}-{lang}-{split[:3]}-{m_idx:02d}",
                "set_name": "multi_turn_referent_interruption",
                "split": split,
                "language": lang,
                "script_kind": kind,
                "speaker_id": _speaker_for(split, "s5", lang, m_idx),
                "dialogue_id": dlg_id,
                "turns": turns_payload,
                "text_sha256": sha256_text(" | ".join(joined_texts)),
                "requires_human_recording": True,
                "audio_source_kind": "real_human_recording",
                "recording_status": AWAITING_HUMAN_STATUS,
                "pcm_sha256": None,
                "sample_rate": 16000,
                "channels": 1,
                "sample_width_bytes": 2,
            }
        )

    return items


def audit_existing_voice_fixtures(
    *,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    raid_data_root: Path = DEFAULT_RAID_DATA_ROOT,
    whisper_models_root: Path = DEFAULT_WHISPER_MODELS_ROOT,
) -> dict[str, Any]:
    """Read-only audit of speech/voice fixtures and corpora already on disk."""
    data_dir = research_root / "data"

    # 1. turn-taking-cs45-v1
    tt_dir = data_dir / "turn-taking-cs45-v1"
    tt_summary: dict[str, Any] = {"path": str(tt_dir), "present": tt_dir.is_dir()}
    if (tt_dir / "corpus.json").is_file():
        tt_corpus = json.loads((tt_dir / "corpus.json").read_text(encoding="utf-8"))
        hr_path = tt_dir / "manifest" / "human_recorded.jsonl"
        hr_bytes = hr_path.stat().st_size if hr_path.is_file() else -1
        tt_summary.update(
            {
                "corpus_id": tt_corpus.get("corpus_id"),
                "counts": tt_corpus.get("counts"),
                "advance_eligible_strata": tt_corpus.get("advance_eligible_strata"),
                "human_recorded_jsonl_bytes": hr_bytes,
                "audio_origin": "qwentts_synthesized_only",
            }
        )

    # 2. turn-taking-cs45-1-tail-v1
    tail_dir = data_dir / "turn-taking-cs45-1-tail-v1"
    tail_summary: dict[str, Any] = {"path": str(tail_dir), "present": tail_dir.is_dir()}
    if (tail_dir / "tail_stratum.json").is_file():
        tail_raw = json.loads((tail_dir / "tail_stratum.json").read_text(encoding="utf-8"))
        tail_summary.update(
            {
                "counts": tail_raw.get("counts"),
                "families": tail_raw.get("families"),
                "advance_eligible_strata": tail_raw.get("advance_eligible_strata"),
            }
        )

    # 3. stt-cs4
    stt_cs4_dir = data_dir / "stt-cs4"
    stt_cs4_summary: dict[str, Any] = {
        "path": str(stt_cs4_dir),
        "present": stt_cs4_dir.is_dir(),
        "files": sorted(p.name for p in stt_cs4_dir.iterdir()) if stt_cs4_dir.is_dir() else [],
    }
    if (stt_cs4_dir / "private_custody.json").is_file():
        stt_cs4_summary["private_custody"] = json.loads(
            (stt_cs4_dir / "private_custody.json").read_text(encoding="utf-8")
        )

    # 4. speech_kernel_freeze_20260731
    skf_dir = data_dir / "speech_kernel_freeze_20260731"
    skf_summary: dict[str, Any] = {
        "path": str(skf_dir),
        "present": skf_dir.is_dir(),
        "files": sorted(p.name for p in skf_dir.iterdir()) if skf_dir.is_dir() else [],
    }

    # 5. FLEURS validation PCM (stt-cs8-public-20261030/fleurs-validation-pcm)
    fleurs_dir = raid_data_root / "stt-cs8-public-20261030" / "fleurs-validation-pcm"
    fleurs_summary: dict[str, Any] = {"path": str(fleurs_dir), "present": fleurs_dir.is_dir()}
    fleurs_manifest = fleurs_dir / "manifest.json"
    if fleurs_manifest.is_file():
        f_raw = json.loads(fleurs_manifest.read_text(encoding="utf-8"))
        lang_counts: dict[str, int] = {}
        for rec in f_raw.get("records", []):
            lg = str(rec.get("language", "unknown"))
            lang_counts[lg] = lang_counts.get(lg, 0) + 1
        fleurs_summary.update(
            {
                "schema": f_raw.get("schema"),
                "conversion": f_raw.get("conversion"),
                "total_records": len(f_raw.get("records", [])),
                "language_counts": dict(sorted(lang_counts.items())),
                "cs4_stratum": "public-anchor (eligible for Set 1 language sanity only; NEVER private confirmation or Set 2 paralinguistic)",
            }
        )

    # 6. Public speech testsets (crema-d, cv17-it-test-shard0, emovo, fleurs, ravdess)
    testsets_dir = raid_data_root / "speech-testsets-20261020"
    testsets_summary: dict[str, Any] = {"path": str(testsets_dir), "present": testsets_dir.is_dir()}
    if testsets_dir.is_dir():
        subdirs: dict[str, list[str]] = {}
        for sub in sorted(testsets_dir.iterdir()):
            if sub.is_dir():
                subdirs[sub.name] = sorted(
                    p.name for p in sub.iterdir() if p.name != ".cache"
                )
        testsets_summary["datasets"] = subdirs
        testsets_summary["paralinguistic_candidate_note"] = (
            "crema-d (en), emovo (it), and ravdess (en) archives exist on disk unextracted; "
            "usable as public supplementary paralinguistic material ONLY after licence check "
            "and never pooled with private operator recordings."
        )

    # 7. Private STT custody repo clone
    priv_dir = raid_data_root / "stt-corpus-private"
    priv_files = (
        sorted(p.name for p in priv_dir.iterdir() if p.name != ".git")
        if priv_dir.is_dir()
        else []
    )
    priv_summary = {
        "path": str(priv_dir),
        "present": priv_dir.is_dir(),
        "non_git_entries": priv_files,
        "audio_file_count": (
            sum(1 for p in priv_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".pcm", ".flac"))
            if priv_dir.is_dir()
            else 0
        ),
    }

    # 8. Additional RAID speech datasets (asr-eval, contextual-earnings22, stt-cs4-sealed)
    asr_eval_dir = raid_data_root / "asr-eval"
    e22_dir = raid_data_root / "contextual-earnings22-59d7f947"
    sealed_dir = raid_data_root / "stt-cs4-sealed"

    def _wav_count(d: Path) -> int:
        return sum(1 for _ in d.rglob("*.wav")) if d.is_dir() else 0

    silero_fixture = whisper_models_root / "for-tests-silero-v6.2.0-ggml.bin"

    return {
        "in_repo_data": {
            "turn_taking_cs45_v1": tt_summary,
            "turn_taking_cs45_1_tail_v1": tail_summary,
            "stt_cs4": stt_cs4_summary,
            "speech_kernel_freeze_20260731": skf_summary,
        },
        "raid_data": {
            "fleurs_validation_pcm": fleurs_summary,
            "speech_testsets_20261020": testsets_summary,
            "stt_corpus_private": priv_summary,
            "asr_eval": {"path": str(asr_eval_dir), "present": asr_eval_dir.is_dir(), "wav_count": _wav_count(asr_eval_dir)},
            "contextual_earnings22": {"path": str(e22_dir), "present": e22_dir.is_dir(), "wav_count": _wav_count(e22_dir)},
            "stt_cs4_sealed": {
                "path": str(sealed_dir),
                "present": sealed_dir.is_dir(),
                "entry_count": len(list(sealed_dir.iterdir())) if sealed_dir.is_dir() else 0,
            },
        },
        "vad_weight_audit": {
            "path": str(silero_fixture),
            "present": silero_fixture.is_file(),
            "is_test_fixture": True,
            "production_pinned": False,
        },
        "real_human_cs4_recordings_captured": 0,
    }


def generate_cs4_manifest(
    *,
    research_root: Path = DEFAULT_RESEARCH_ROOT,
    raid_data_root: Path = DEFAULT_RAID_DATA_ROOT,
    whisper_models_root: Path = DEFAULT_WHISPER_MODELS_ROOT,
) -> dict[str, Any]:
    """Generate and self-verify the complete CS-4 Annex S corpus manifest template."""
    items = build_cs4_template_items()
    disk_audit = audit_existing_voice_fixtures(
        research_root=research_root,
        raid_data_root=raid_data_root,
        whisper_models_root=whisper_models_root,
    )

    per_set_counts: dict[str, dict[str, int]] = {}
    for s in REQUIRED_SETS:
        subset = [i for i in items if i["set_name"] == s]
        per_set_counts[s] = {
            "total": len(subset),
            "selection": sum(1 for i in subset if i["split"] == "selection"),
            "confirmation": sum(1 for i in subset if i["split"] == "confirmation"),
            "en": sum(1 for i in subset if i["language"] == "en"),
            "it": sum(1 for i in subset if i["language"] == "it"),
            "awaiting_human_recording": sum(
                1 for i in subset if i["recording_status"] == AWAITING_HUMAN_STATUS
            ),
        }

    manifest: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "corpus_id": CORPUS_ID,
        "version": 1,
        "annex_protocol": ANNEX_PROTOCOL,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "custody_policy": (
            "Public repo holds text-script template and PCM-SHA-256 slots only; "
            "recorded human PCM files belong under /mnt/raid0/llm/data/stt-corpus-private "
            "and never inside public git worktrees."
        ),
        "selection_confirmation_rule": (
            "Disjoint across item_id, speaker_id, dialogue_id, text_sha256, and pcm_sha256; "
            "confirmation utterances must never enter planner context."
        ),
        "sets": {
            "language": {
                "mandatory_languages": list(MANDATORY_LANGUAGES),
                "optional_languages": list(OPTIONAL_LANGUAGES),
            },
            "paralinguistic": {
                "classes": list(PARALINGUISTIC_CLASSES),
                "mandatory_languages": list(MANDATORY_LANGUAGES),
                "requires_human_recording": True,
                "synthetic_tts_forbidden": True,
            },
            "routing": {
                "labels": ["LOCAL", "ORCH"],
                "local_subcategories": list(ROUTING_LOCAL_SUBCATEGORIES),
                "orch_subcategories": list(ROUTING_ORCH_SUBCATEGORIES),
            },
            "exact_value_fidelity": {
                "categories": list(EXACT_VALUE_CATEGORIES),
            },
            "multi_turn_referent_interruption": {
                "script_kinds": list(SCRIPT_KINDS),
                "requires_human_recording": True,
                "synthetic_tts_forbidden": True,
            },
        },
        "summary_counts": {
            "total_items": len(items),
            "selection_items": sum(1 for i in items if i["split"] == "selection"),
            "confirmation_items": sum(1 for i in items if i["split"] == "confirmation"),
            "awaiting_human_recording_items": sum(
                1 for i in items if i["recording_status"] == AWAITING_HUMAN_STATUS
            ),
            "per_set": per_set_counts,
        },
        "disk_audit": disk_audit,
        "items": items,
    }
    manifest["frozen_manifest_sha256"] = canonical_manifest_sha256(manifest)
    verify_corpus_manifest(manifest, verify_recorded_pcm_files=False)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CS-4 Annex S voice corpus verifier and manifest generator."
    )
    subparsers = parser.add_subparsers(dest="command")

    gen_p = subparsers.add_parser("generate", help="Generate and verify CS-4 manifest JSON")
    gen_p.add_argument("--research-root", type=Path, default=DEFAULT_RESEARCH_ROOT)
    gen_p.add_argument("--raid-data-root", type=Path, default=DEFAULT_RAID_DATA_ROOT)
    gen_p.add_argument("--whisper-models-root", type=Path, default=DEFAULT_WHISPER_MODELS_ROOT)
    gen_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_MANIFEST)

    ver_p = subparsers.add_parser("verify", help="Verify an existing CS-4 manifest JSON")
    ver_p.add_argument("manifest", type=Path)
    ver_p.add_argument("--verify-audio-files", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "verify":
        try:
            raw = json.loads(args.manifest.read_text(encoding="utf-8"))
            summary = verify_corpus_manifest(
                raw, verify_recorded_pcm_files=args.verify_audio_files
            )
        except (OSError, ValueError, CS4CorpusError) as exc:
            sys.stderr.write(f"REFUSED: {exc}\n")
            return 2
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0

    # Default or 'generate'
    research_root = getattr(args, "research_root", DEFAULT_RESEARCH_ROOT)
    raid_data_root = getattr(args, "raid_data_root", DEFAULT_RAID_DATA_ROOT)
    whisper_models_root = getattr(args, "whisper_models_root", DEFAULT_WHISPER_MODELS_ROOT)
    out_path = getattr(args, "out", DEFAULT_OUTPUT_MANIFEST)

    manifest = generate_cs4_manifest(
        research_root=research_root,
        raid_data_root=raid_data_root,
        whisper_models_root=whisper_models_root,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
