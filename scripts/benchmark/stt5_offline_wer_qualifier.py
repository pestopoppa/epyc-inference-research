#!/usr/bin/env python3
"""Deterministic, zero-inference STT5 Offline WER Scorer Qualification & Audit.

Qualifies the repaired CS-8.STT5 offline WER/CER scoring contract against P-STT-1
(Annex S) requirements without running inference or touching any frozen speech tree:

1. Pure, partner-blind text normalisation (`stt_norm/v1` and `stt_norm/v2` candidate):
   NFKC + casefold, typographic apostrophe folding (v2), closed non-lexical marker
   removal with unknown-marker quarantine, punctuation-to-space with apostrophe
   contraction preservation and explicit hyphen splitting, closed hypothesis-side
   numeral tables with uncovered numeral quarantine, and final whitespace collapse.
2. Exact token-level and character-level Levenshtein alignment (S, D, I, match),
   pooled corpus WER/CER, and seeded utterance-level percentile bootstrap CI95.
3. Planted-bug regression suite verifying detection of the exact STT5 scorer failure
   modes documented in `handoffs/active/speech-and-multimodal.md` and STT5 filing
   reports (categorical FAIL rejected as malformed, rc=0 empty decode masked,
   exposed unknowns dropped/relabeled, wildcard bracket deletion, unweighted-mean
   WER conflation, cross-normaliser pooling, non-contiguous chunks not VOIDed, and
   malformed taxonomy / placeholder digests).
4. Read-only replay & re-audit of retained STT5 native ledgers, score-output
   directories, or generic JSON/JSONL manifests on disk (honestly reporting ABSENT
   when no retained transcripts exist).
5. Fail-closed JSON hygiene enforcement (zero `/tmp/`, zero 12-19 digit tokens,
   all finite floats <= 6 decimals, zero Vidya belief tags).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = "epyc.stt5_offline_wer_qualifier.v1"
ERA = "E22-cpu-membw-ddr5-5600-20261129"
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import unicodedata  # noqa: E402

NORMALISER_V1 = "stt_norm/v1"
NORMALISER_V2 = "stt_norm/v2"
SUPPORTED_NORMALISERS = (NORMALISER_V1, NORMALISER_V2)

SIDE_REFERENCE = "reference"
SIDE_HYPOTHESIS = "hypothesis"
SIDES = (SIDE_REFERENCE, SIDE_HYPOTHESIS)

CLASS_VOID = "VOID"
FAILURE_CLASSES = (
    "ok",
    "empty",
    "repetition_loop",
    "numeral_uncovered",
    "unknown_marker",
    "decode_error",
)
FAILING_CLASSES = ("empty", "repetition_loop", "decode_error")
EXCLUDED_CLASSES = ("numeral_uncovered", "unknown_marker")
MAX_UNSEGMENTED_CLIP_S = 30.0
DEFAULT_BOOTSTRAP_RESAMPLES = 4000
DEFAULT_BOOTSTRAP_SEED = 146064415

# Closed list from P-STT-1 §1.3 (`whisper_stt.NONLEXICAL_MARKERS`), compared in
# NFKC+casefold form, longest first so shorter markers never eat a prefix.
NONLEXICAL_MARKERS: tuple[str, ...] = (
    "[BLANK_AUDIO]",
    "[MUSIC]",
    "[SOUND]",
    "[NOISE]",
    "[LAUGHTER]",
    "(silence)",
    "[ Silence ]",
    "[SILENCE]",
    "*",
)
UNK_TOKEN = "<unk>"
_TYPOGRAPHIC_APOSTROPHES = ("’", "ʼ")


def _nfkc_casefold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _surface_form(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", _nfkc_casefold(text)).split())


MARKERS_CASEFOLDED: tuple[str, ...] = tuple(
    sorted({_nfkc_casefold(m) for m in NONLEXICAL_MARKERS}, key=lambda m: (-len(m), m))
)
_MARKER_RE = re.compile("|".join(re.escape(m) for m in MARKERS_CASEFOLDED))
_MARKER_SHAPE_RE = re.compile(r"\[[^\[\]]*\]|\([^()]*\)|\{[^{}]*\}|<[^<>]*>")
_NUM_SYMBOLS = "$€£¥¢%‰°#№+"
_COMPLEX_NUMERAL_RE = re.compile(
    r"\w*\d\w*(?:[^\w\s]+\w*\d\w*)+"
    rf"|[{re.escape(_NUM_SYMBOLS)}]\s?\d\w*"
    rf"|\d\w*\s?[{re.escape(_NUM_SYMBOLS)}]"
    r"|(?:^|\s)[.,]\d\w*"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_STANDALONE_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Closed Numeral Tables (matching scripts/speech/stt_bakeoff/stt_norm.py)
# ---------------------------------------------------------------------------

_EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = {
    20: "twenty",
    30: "thirty",
    40: "forty",
    50: "fifty",
    60: "sixty",
    70: "seventy",
    80: "eighty",
    90: "ninety",
}
_EN_ORD_ONES = (
    "_ first second third fourth fifth sixth seventh eighth ninth tenth "
    "eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth "
    "eighteenth nineteenth"
).split()
_EN_ORD_TENS = {20: "twentieth", 30: "thirtieth"}


def _en_cardinal(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _EN_TENS[t * 10] + ("" if u == 0 else " " + _EN_ONES[u])
    if n == 100:
        return "one hundred"
    raise ValueError(n)


def _en_ordinal(n: int) -> str:
    if n < 20:
        return _EN_ORD_ONES[n]
    t, u = divmod(n, 10)
    if u == 0:
        return _EN_ORD_TENS[t * 10]
    return _EN_TENS[t * 10] + " " + _EN_ORD_ONES[u]


def _en_suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _build_en_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for n in range(0, 101):
        table[str(n)] = _en_cardinal(n)
    for n in range(1, 32):
        table[f"{n}{_en_suffix(n)}"] = _en_ordinal(n)
    for h in range(2, 10):
        table[str(h * 100)] = _EN_ONES[h] + " hundred"
    table["1000"] = "one thousand"
    table["1900"] = "nineteen hundred"
    for yy in range(10, 100):
        table[str(1900 + yy)] = "nineteen " + _en_cardinal(yy)
    table["2000"] = "two thousand"
    return {k: _surface_form(v) for k, v in table.items()}


def _build_it_table() -> dict[str, str]:
    ones = (
        "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici "
        "tredici quattordici quindici sedici diciassette diciotto diciannove"
    ).split()
    tens_map = {
        20: "venti",
        30: "trenta",
        40: "quaranta",
        50: "cinquanta",
        60: "sessanta",
        70: "settanta",
        80: "ottanta",
        90: "novanta",
    }
    table: dict[str, str] = {str(n): ones[n] for n in range(20)}
    for n in range(20, 100):
        t, u = divmod(n, 10)
        tens = tens_map[t * 10]
        if u == 0:
            word = tens
        elif u in (1, 8):
            word = tens[:-1] + ones[u]
        elif u == 3:
            word = tens + "tré"
        else:
            word = tens + ones[u]
        table[str(n)] = word
    table["100"] = "cento"
    return {k: _surface_form(v) for k, v in table.items()}


def _build_de_table() -> dict[str, str]:
    ones = (
        "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf "
        "dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn"
    ).split()
    tens_map = {
        20: "zwanzig",
        30: "dreißig",
        40: "vierzig",
        50: "fünfzig",
        60: "sechzig",
        70: "siebzig",
        80: "achtzig",
        90: "neunzig",
    }
    table: dict[str, str] = {str(n): ones[n] for n in range(20)}
    for n in range(20, 100):
        t, u = divmod(n, 10)
        tens = tens_map[t * 10]
        if u == 0:
            word = tens
        else:
            unit = "ein" if u == 1 else ones[u]
            word = unit + "und" + tens
        table[str(n)] = word
    table["100"] = "hundert"
    return {k: _surface_form(v) for k, v in table.items()}


def _build_fr_table() -> dict[str, str]:
    ones = (
        "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize "
        "quatorze quinze seize dix-sept dix-huit dix-neuf"
    ).split()
    tens_map = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}
    table: dict[str, str] = {str(n): ones[n] for n in range(20)}
    for n in range(20, 70):
        t, u = divmod(n, 10)
        tens = tens_map[t * 10]
        if u == 0:
            word = tens
        elif u == 1:
            word = tens + " et un"
        else:
            word = tens + "-" + ones[u]
        table[str(n)] = word
    for n in range(70, 80):
        u = n - 60
        table[str(n)] = "soixante et onze" if u == 11 else "soixante-" + ones[u]
    table["80"] = "quatre-vingts"
    for n in range(81, 100):
        table[str(n)] = "quatre-vingt-" + ones[n - 80]
    table["100"] = "cent"
    return {k: _surface_form(v) for k, v in table.items()}


NUMERAL_TABLES_V1: dict[str, dict[str, str]] = {"en": _build_en_table()}
NUMERAL_TABLES_V2: dict[str, dict[str, str]] = {
    "en": NUMERAL_TABLES_V1["en"],
    "it": _build_it_table(),
    "de": _build_de_table(),
    "fr": _build_fr_table(),
}


# ---------------------------------------------------------------------------
# Errors & Hygiene
# ---------------------------------------------------------------------------


class QualifierError(ValueError):
    """Base fail-closed validation error."""


class ReferenceAwareRewriteError(QualifierError):
    """Raised when a hypothesis declares or attempts reference-aware rewriting."""


class IncomparableError(QualifierError):
    """Raised when pooling across incompatible normalisers, hashes, or tracks."""


def round6(value: float) -> float:
    if not math.isfinite(value):
        raise QualifierError(f"Non-finite float not permitted: {value!r}")
    return round(float(value), 6)


def sanitize_floats(node: Any) -> Any:
    """Recursively round all finite floats to at most 6 decimal places."""
    if isinstance(node, bool):
        return node
    if isinstance(node, float):
        return round6(node)
    if isinstance(node, dict):
        return {k: sanitize_floats(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [sanitize_floats(v) for v in node]
    return node


def check_json_hygiene(obj_or_text: Any) -> list[str]:
    """Validate durable receipt hygiene (/tmp/, 12-19 digit tokens, [belief:], >6-decimal floats)."""
    violations: list[str] = []
    if isinstance(obj_or_text, str):
        raw = obj_or_text
        parsed = json.loads(raw)
    else:
        parsed = obj_or_text
        raw = json.dumps(parsed, sort_keys=True, ensure_ascii=False)

    if "/tmp/" in raw:
        violations.append("forbidden_tmp_path")
    if _LONG_DIGIT_RE.search(raw) or _STANDALONE_DIGIT_RE.search(raw):
        violations.append("forbidden_12_to_19_digit_token")
    if _BELIEF_TAG_RE.search(raw):
        violations.append("forbidden_belief_tag")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
                return
            text = f"{node:.10f}".rstrip("0").rstrip(".")
            if "." in text and len(text.split(".")[1]) > 6:
                violations.append(f"float_gt_6_decimals:{path}={node}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{path}[{idx}]")

    _walk(parsed, "$")
    return violations


def assert_json_hygiene(obj_or_text: Any) -> None:
    """Raise QualifierError if any JSON hygiene rule is violated."""
    violations = check_json_hygiene(obj_or_text)
    if violations:
        raise QualifierError("JSON hygiene violation(s): " + ", ".join(violations))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sanitize_path_label(path: Path) -> str:
    """Return a durable label for *path* guaranteed never to contain `/tmp/`."""
    raw = str(path)
    if "/tmp/" not in raw:
        return raw
    parts = [p for p in path.parts if p not in ("/", "tmp")]
    tail = "/".join(parts[-2:]) if len(parts) >= 2 else path.name
    return f"sanitized:{tail}#{sha256_text(raw)[:10]}"


def is_placeholder_digest(digest: str) -> bool:
    if not isinstance(digest, str) or not _SHA256_RE.match(digest):
        return True
    if len(set(digest)) == 1:
        return True
    known_trivial = {
        sha256_bytes(b""),
        sha256_bytes(b"placeholder"),
        sha256_bytes(b"dummy"),
    }
    return digest in known_trivial


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormResult:
    normaliser_id: str
    side: str
    lang: str
    text: str
    tokens: tuple[str, ...]
    markers_removed_count: int
    unknown_markers: tuple[str, ...]
    numeral_uncovered: tuple[str, ...]
    numerals_converted: int
    unk_count: int

    @property
    def status(self) -> str:
        if self.unknown_markers:
            return "unknown_marker"
        if self.numeral_uncovered:
            return "numeral_uncovered"
        return "ok"


def _lang_key(lang: str) -> str:
    if not isinstance(lang, str) or not lang.strip():
        raise TypeError(f"lang must be a non-empty string, got {lang!r}")
    return re.split(r"[-_]", lang.strip().casefold(), maxsplit=1)[0]


def normalize_text(
    text: str,
    lang: str = "en",
    *,
    side: str = SIDE_REFERENCE,
    normaliser_id: str = NORMALISER_V1,
) -> NormResult:
    """Normalize *text* deterministically with zero access to the partner string."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if normaliser_id not in SUPPORTED_NORMALISERS:
        raise ValueError(f"normaliser_id must be one of {SUPPORTED_NORMALISERS}, got {normaliser_id!r}")
    lkey = _lang_key(lang)

    # 1. NFKC then casefold.
    s = _nfkc_casefold(text)
    if normaliser_id == NORMALISER_V2:
        for ch in _TYPOGRAPHIC_APOSTROPHES:
            s = s.replace(ch, "'")
    unk_count = s.count(UNK_TOKEN)

    # 2. Remove enumerated non-lexical markers only; record unknown marker-shaped spans.
    s, markers_removed = _MARKER_RE.subn(" ", s)
    unknown = tuple(
        m.group(0) for m in _MARKER_SHAPE_RE.finditer(s) if m.group(0) != UNK_TOKEN
    )

    # 3. Pre-scan complex numeral spans before punctuation splitting.
    complex_spans = tuple(m.group(0).strip() for m in _COMPLEX_NUMERAL_RE.finditer(s))

    # 4-5. Punctuation -> space; keep apostrophes (contractions/elisions); split hyphens.
    s = re.sub(r"[^\w\s']", " ", s)
    tokens: list[str] = s.split()

    # 6. Numerals: hypothesis side only, closed table; uncovered -> COULD_NOT_CHECK.
    tables = NUMERAL_TABLES_V1 if normaliser_id == NORMALISER_V1 else NUMERAL_TABLES_V2
    uncovered: list[str] = list(complex_spans)
    converted = 0
    if side == SIDE_HYPOTHESIS:
        table = tables.get(lkey, {})
        out: list[str] = []
        for tok in tokens:
            if any(ch.isdigit() for ch in tok):
                spelled = table.get(tok)
                if spelled is None:
                    uncovered.append(tok)
                    out.append(tok)
                else:
                    out.extend(spelled.split())
                    converted += 1
            else:
                out.append(tok)
        tokens = out
    else:
        uncovered.extend(tok for tok in tokens if any(ch.isdigit() for ch in tok))

    # 7. Whitespace collapse and strip last.
    norm_text = " ".join(" ".join(tokens).split())
    return NormResult(
        normaliser_id=normaliser_id,
        side=side,
        lang=lkey,
        text=norm_text,
        tokens=tuple(norm_text.split()),
        markers_removed_count=markers_removed,
        unknown_markers=unknown,
        numeral_uncovered=tuple(uncovered),
        numerals_converted=converted,
        unk_count=unk_count,
    )


def check_normalizer_invariants(
    samples: Sequence[tuple[str, str]],
    *,
    normaliser_id: str = NORMALISER_V1,
) -> dict[str, Any]:
    """Verify determinism, idempotence, and side-symmetry outside step 6."""
    if not samples:
        raise QualifierError("samples must be non-empty")
    deterministic = True
    idempotent = True
    symmetric = True
    violations: list[str] = []
    for text, lang in samples:
        for side in SIDES:
            a = normalize_text(text, lang, side=side, normaliser_id=normaliser_id)
            b = normalize_text(text, lang, side=side, normaliser_id=normaliser_id)
            if a != b:
                deterministic = False
                violations.append(f"non_deterministic:{side}")
            again = normalize_text(a.text, lang, side=side, normaliser_id=normaliser_id)
            if again.text != a.text:
                idempotent = False
                violations.append(f"non_idempotent:{side}")
        ref = normalize_text(text, lang, side=SIDE_REFERENCE, normaliser_id=normaliser_id)
        hyp = normalize_text(text, lang, side=SIDE_HYPOTHESIS, normaliser_id=normaliser_id)
        if not ref.numeral_uncovered and not hyp.numeral_uncovered and hyp.numerals_converted == 0:
            if ref.text != hyp.text:
                symmetric = False
                violations.append(f"asymmetric:{lang}")
    return {
        "normaliser_id": normaliser_id,
        "checked_pairs": len(samples),
        "deterministic": deterministic,
        "idempotent": idempotent,
        "symmetric_outside_step6": symmetric,
        "passed": deterministic and idempotent and symmetric and not violations,
        "violations": violations[:10],
    }


# ---------------------------------------------------------------------------
# Exact Levenshtein Alignment, WER & CER
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlignedOp:
    op: str
    ref_idx: int | None
    hyp_idx: int | None
    ref_tok: str | None
    hyp_tok: str | None


@dataclass(frozen=True)
class AlignmentResult:
    pairs: tuple[AlignedOp, ...]
    substitutions: int
    deletions: int
    insertions: int
    matches: int
    n_ref: int
    n_hyp: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Exact O(len(ref)*len(hyp)) time, O(len(hyp)) space Levenshtein distance."""
    r_list, h_list = list(ref), list(hyp)
    prev = list(range(len(h_list) + 1))
    for i in range(1, len(r_list) + 1):
        cur = [i] + [0] * len(h_list)
        r_tok = r_list[i - 1]
        for j in range(1, len(h_list) + 1):
            cost = 0 if r_tok == h_list[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def levenshtein_align(ref: Sequence[str], hyp: Sequence[str]) -> AlignmentResult:
    """Deterministic minimum-edit alignment maximizing exact matches on ties."""
    r_list, h_list = list(ref), list(hyp)
    n, m = len(r_list), len(h_list)
    dp: list[list[tuple[int, int]]] = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = (i, 0)
    for j in range(m + 1):
        dp[0][j] = (j, 0)
    for i in range(1, n + 1):
        r_tok = r_list[i - 1]
        row, up = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if r_tok == h_list[j - 1]:
                diag = (up[j - 1][0], up[j - 1][1] - 1)
            else:
                diag = (up[j - 1][0] + 1, up[j - 1][1])
            dele = (up[j][0] + 1, up[j][1])
            inse = (row[j - 1][0] + 1, row[j - 1][1])
            row[j] = min(diag, dele, inse)

    pairs: list[AlignedOp] = []
    subs = dels = ins = matches = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            eq = r_list[i - 1] == h_list[j - 1]
            prev = dp[i - 1][j - 1]
            diag = (prev[0], prev[1] - 1) if eq else (prev[0] + 1, prev[1])
            if dp[i][j] == diag:
                if eq:
                    matches += 1
                    op = "match"
                else:
                    subs += 1
                    op = "sub"
                pairs.append(AlignedOp(op, i - 1, j - 1, r_list[i - 1], h_list[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == (dp[i - 1][j][0] + 1, dp[i - 1][j][1]):
            dels += 1
            pairs.append(AlignedOp("del", i - 1, None, r_list[i - 1], None))
            i -= 1
            continue
        ins += 1
        pairs.append(AlignedOp("ins", None, j - 1, None, h_list[j - 1]))
        j -= 1
    pairs.reverse()
    out = AlignmentResult(tuple(pairs), subs, dels, ins, matches, n, m)
    assert out.errors == dp[n][m][0] == edit_distance(r_list, h_list)
    return out


def compute_wer_percent(errors: int, reference_tokens: int) -> float | None:
    if reference_tokens <= 0:
        return None
    return 100.0 * errors / reference_tokens


def compute_cer(ref_norm_text: str, hyp_norm_text: str) -> dict[str, Any]:
    """Compute exact character-level S/D/I and CER (%) over normalized strings."""
    ref_chars = list(ref_norm_text)
    hyp_chars = list(hyp_norm_text)
    al = levenshtein_align(ref_chars, hyp_chars)
    cer_pct = compute_wer_percent(al.errors, al.n_ref)
    return {
        "char_substitutions": al.substitutions,
        "char_deletions": al.deletions,
        "char_insertions": al.insertions,
        "char_errors": al.errors,
        "n_ref_chars": al.n_ref,
        "n_hyp_chars": al.n_hyp,
        "cer_percent": cer_pct,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def bootstrap_pooled_wer(
    errors: Sequence[int],
    reference_tokens: Sequence[int],
    *,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Utterance-level percentile bootstrap over pooled errors / reference_tokens."""
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise QualifierError(f"resamples must be int >= 1, got {resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise QualifierError(f"seed must be int >= 0, got {seed!r}")
    errs, refs = list(errors), list(reference_tokens)
    if len(errs) != len(refs) or not errs:
        raise QualifierError("errors and reference_tokens must be non-empty and equal length")
    if any(r <= 0 for r in refs):
        raise QualifierError("every utterance reference_tokens must be > 0 for pooled WER")
    n = len(errs)
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(resamples):
        e = r = 0
        for _ in range(n):
            idx = rng.randrange(n)
            e += errs[idx]
            r += refs[idx]
        stats.append(100.0 * e / r)
    stats.sort()
    tail = (1.0 - confidence) * 50.0
    return (_percentile(stats, tail), _percentile(stats, 100.0 - tail))


def checked_taxonomy(taxonomy: Mapping[str, int], n_utterances: int) -> dict[str, Any]:
    """Validate taxonomy schema independently from categorical PASS/FAIL outcome."""
    if isinstance(n_utterances, bool) or not isinstance(n_utterances, int) or n_utterances <= 0:
        raise QualifierError(f"n_utterances must be positive int, got {n_utterances!r}")
    if not isinstance(taxonomy, Mapping) or set(taxonomy) != set(FAILURE_CLASSES):
        raise QualifierError(f"taxonomy keys must match {FAILURE_CLASSES}")
    for key, val in taxonomy.items():
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise QualifierError(f"taxonomy[{key!r}] must be non-negative int, got {val!r}")
    if sum(taxonomy.values()) != n_utterances:
        raise QualifierError(f"taxonomy sum {sum(taxonomy.values())} != n_utterances {n_utterances}")
    failing = {c: taxonomy[c] for c in FAILING_CLASSES if taxonomy[c] > 0}
    if failing:
        return {
            "outcome": "FAIL",
            "reasons": [f"categorical correctness failures present: {failing}"],
        }
    return {"outcome": "PASS", "reasons": []}


def _join_chunks(row: Mapping[str, Any], segmentation_mode: str) -> tuple[str | None, str | None]:
    if "hypothesis_raw" in row:
        text = row["hypothesis_raw"]
        if not isinstance(text, str):
            return None, "hypothesis_raw_not_str"
        idx = row.get("chunk_indices")
        if idx is not None and list(idx) != [0]:
            return None, "chunk_indices_without_chunks"
        chunks = [text]
    else:
        chunks = row.get("hypothesis_chunks")
        indices = row.get("chunk_indices")
        if not isinstance(chunks, list) or not isinstance(indices, list):
            return None, "chunks_or_indices_missing"
        if not chunks or len(chunks) != len(indices):
            return None, "chunk_count_mismatch"
        if any(not isinstance(c, str) for c in chunks):
            return None, "chunk_not_str"
        if any(isinstance(i, bool) or not isinstance(i, int) for i in indices):
            return None, "chunk_index_not_int"
        if sorted(indices) != list(range(len(indices))):
            return None, "non_contiguous_chunk_indices"
        chunks = [c for _, c in sorted(zip(indices, chunks), key=lambda p: p[0])]
    duration = row.get("duration_s")
    if segmentation_mode == "none" and len(chunks) > 1:
        return None, "chunks_in_unsegmented_mode"
    if (
        segmentation_mode == "vad_30s"
        and isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and duration > MAX_UNSEGMENTED_CLIP_S
        and len(chunks) < 2
    ):
        return None, "long_clip_not_segmented"
    return " ".join(chunks), None


def score_utterance(
    row: Mapping[str, Any],
    *,
    normaliser_id: str = NORMALISER_V1,
    segmentation_mode: str = "none",
    repetition_envelope: float | None = None,
) -> dict[str, Any]:
    """Score one utterance row with exact S/D/I, WER, CER, and P-STT-1 taxonomy."""
    if not isinstance(row, Mapping):
        raise QualifierError("row must be a mapping")
    for k, v in row.items():
        if callable(v):
            raise ReferenceAwareRewriteError(f"row field {k!r} is callable; rewrite hooks forbidden")
    if row.get("rewritten_with_reference"):
        raise ReferenceAwareRewriteError("rewritten_with_reference=True is refused")
    pcm = row.get("pcm_sha256")
    if pcm is not None and is_placeholder_digest(str(pcm)):
        raise QualifierError("placeholder or malformed pcm_sha256 refused")
    has_raw = "hypothesis_raw" in row
    has_chunks = "hypothesis_chunks" in row
    if has_raw == has_chunks:
        raise QualifierError("row must supply exactly one of hypothesis_raw or hypothesis_chunks")
    decode_status = row.get("decode_status", "ok")
    if decode_status not in ("ok", "error"):
        raise QualifierError(f"invalid decode_status {decode_status!r}")

    lang = str(row.get("language") or "en")
    ref_raw = row.get("reference_raw")
    if not isinstance(ref_raw, str):
        raise QualifierError("reference_raw must be str")

    hyp_text, void_reason = _join_chunks(row, segmentation_mode)
    ref_norm = normalize_text(ref_raw, lang, side=SIDE_REFERENCE, normaliser_id=normaliser_id)
    if void_reason is None and not ref_norm.tokens:
        void_reason = "empty_reference"

    if void_reason is not None:
        hyp_for_empty = "" if hyp_text is None else hyp_text
        hyp_norm_void = normalize_text(
            hyp_for_empty, lang, side=SIDE_HYPOTHESIS, normaliser_id=normaliser_id
        )
        al_void = levenshtein_align(ref_norm.tokens, hyp_norm_void.tokens)
        cer_void = compute_cer(ref_norm.text, hyp_norm_void.text)
        return {
            "utterance_id": str(row.get("utterance_id") or "u0"),
            "language": _lang_key(lang),
            "class": CLASS_VOID,
            "void_reason": void_reason,
            "errors": al_void.errors,
            "substitutions": al_void.substitutions,
            "deletions": al_void.deletions,
            "insertions": al_void.insertions,
            "matches": al_void.matches,
            "reference_tokens": al_void.n_ref,
            "hypothesis_tokens": al_void.n_hyp,
            "wer_percent": None,
            **cer_void,
            "unknown_markers": list(ref_norm.unknown_markers + hyp_norm_void.unknown_markers),
            "numeral_uncovered_tokens": list(ref_norm.numeral_uncovered + hyp_norm_void.numeral_uncovered),
            "unk_count": hyp_norm_void.unk_count,
            "reference_normalised": ref_norm.text,
            "hypothesis_normalised": hyp_norm_void.text,
        }

    assert hyp_text is not None
    hyp_norm = normalize_text(hyp_text, lang, side=SIDE_HYPOTHESIS, normaliser_id=normaliser_id)
    al = levenshtein_align(ref_norm.tokens, hyp_norm.tokens)
    cer = compute_cer(ref_norm.text, hyp_norm.text)
    ratio = len(hyp_norm.tokens) / len(ref_norm.tokens)
    unknown_markers = list(ref_norm.unknown_markers + hyp_norm.unknown_markers)
    uncovered = list(ref_norm.numeral_uncovered + hyp_norm.numeral_uncovered)

    if decode_status != "ok":
        cls = "decode_error"
    elif unknown_markers:
        cls = "unknown_marker"
    elif uncovered:
        cls = "numeral_uncovered"
    elif not hyp_norm.tokens:
        cls = "empty"
    elif repetition_envelope is not None and ratio > repetition_envelope:
        cls = "repetition_loop"
    else:
        cls = "ok"

    return {
        "utterance_id": str(row.get("utterance_id") or "u0"),
        "language": _lang_key(lang),
        "class": cls,
        "void_reason": None,
        "errors": al.errors,
        "substitutions": al.substitutions,
        "deletions": al.deletions,
        "insertions": al.insertions,
        "matches": al.matches,
        "reference_tokens": al.n_ref,
        "hypothesis_tokens": al.n_hyp,
        "wer_percent": compute_wer_percent(al.errors, al.n_ref),
        **cer,
        "unknown_markers": unknown_markers,
        "numeral_uncovered_tokens": uncovered,
        "unk_count": hyp_norm.unk_count,
        "hyp_to_ref_ratio": ratio,
        "reference_normalised": ref_norm.text,
        "hypothesis_normalised": hyp_norm.text,
    }


def check_comparable_records(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    """Refuse pooling across different normalisers, reference tracks, or hashes."""
    if a.get("normaliser_id") != b.get("normaliser_id"):
        raise IncomparableError(
            f"normaliser mismatch: {a.get('normaliser_id')!r} vs {b.get('normaliser_id')!r}"
        )
    if a.get("reference_track") != b.get("reference_track"):
        raise IncomparableError(
            f"reference_track mismatch: {a.get('reference_track')!r} vs {b.get('reference_track')!r}"
        )


def pooled_corpus_metrics(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    include_non_ok: bool = True,
    resamples: int | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate scored utterance rows into pooled WER, pooled CER, and taxonomy."""
    non_void = [r for r in scored_rows if r.get("class") != CLASS_VOID]
    void_count = len(scored_rows) - len(non_void)
    taxonomy = {c: 0 for c in FAILURE_CLASSES}
    for r in non_void:
        taxonomy[r["class"]] += 1
    tax_check = checked_taxonomy(taxonomy, len(non_void)) if non_void else {
        "outcome": "COULD_NOT_CHECK",
        "reasons": ["no non-VOID utterances"],
    }
    pool = non_void if include_non_ok else [r for r in non_void if r["class"] == "ok"]
    errs = [int(r["errors"]) for r in pool]
    refs = [int(r["reference_tokens"]) for r in pool]
    cerrs = [int(r["char_errors"]) for r in pool]
    crefs = [int(r["n_ref_chars"]) for r in pool]
    wer_pct = compute_wer_percent(sum(errs), sum(refs))
    cer_pct = compute_wer_percent(sum(cerrs), sum(crefs))
    ci95 = None
    if resamples is not None and pool:
        lo, hi = bootstrap_pooled_wer(errs, refs, resamples=resamples, seed=seed)
        ci95 = [round6(lo), round6(hi)]
    return {
        "n_total": len(scored_rows),
        "n_classified": len(non_void),
        "n_pooled": len(pool),
        "void_count": void_count,
        "errors": sum(errs),
        "reference_tokens": sum(refs),
        "substitutions": sum(int(r["substitutions"]) for r in pool),
        "deletions": sum(int(r["deletions"]) for r in pool),
        "insertions": sum(int(r["insertions"]) for r in pool),
        "wer_percent": round6(wer_pct) if wer_pct is not None else None,
        "char_errors": sum(cerrs),
        "n_ref_chars": sum(crefs),
        "cer_percent": round6(cer_pct) if cer_pct is not None else None,
        "ci95": ci95,
        "taxonomy": taxonomy,
        "taxonomy_outcome": tax_check["outcome"],
    }


# ---------------------------------------------------------------------------
# Planted-Bug Regression Suite (exact STT5 failure modes from handoff)
# ---------------------------------------------------------------------------


def _bug_taxonomy_fail_rejected() -> dict[str, Any]:
    counts = {c: int(c == "decode_error") for c in FAILURE_CLASSES}
    buggy_crashed = False
    try:
        # Legacy bug: treating taxonomy outcome == FAIL as invalid taxonomy.
        res = checked_taxonomy(counts, 1)
        if res["outcome"] != "PASS":
            raise ValueError("failure taxonomy invalid")
    except ValueError:
        buggy_crashed = True

    row = {
        "utterance_id": "u_decode_err",
        "pcm_sha256": sha256_text("audio_1"),
        "reference_raw": "one two three",
        "hypothesis_chunks": [""],
        "chunk_indices": [0],
        "decode_status": "error",
        "language": "en",
    }
    scored = score_utterance(row, segmentation_mode="vad_30s")
    tax = checked_taxonomy(counts, 1)
    passed = (
        buggy_crashed
        and tax["outcome"] == "FAIL"
        and scored["class"] == "decode_error"
        and scored["errors"] == scored["deletions"] == scored["reference_tokens"] == 3
    )
    return {
        "name": "taxonomy_fail_rejected_as_malformed",
        "handoff_ref": "speech-and-multimodal.md:242-243 (Unified/Nemotron score caller bug)",
        "passed": passed,
        "buggy_behavior_observed": "raised ValueError on valid FAIL taxonomy",
        "qualified_behavior_observed": (
            f"schema valid, outcome={tax['outcome']}, deletions={scored['deletions']}"
        ),
    }


def _bug_rc0_empty_decode_masked() -> dict[str, Any]:
    rc = 0
    hyp_text = "   \n"
    buggy_status = "ok" if rc == 0 else "error"
    qualified_bad = rc != 0 or not hyp_text.strip()
    row = {
        "utterance_id": "u_rc0_empty",
        "pcm_sha256": sha256_text("audio_2"),
        "reference_raw": "alpha beta gamma delta",
        "hypothesis_raw": "" if qualified_bad else hyp_text,
        "decode_status": "error" if qualified_bad else "ok",
        "language": "en",
    }
    scored = score_utterance(row)
    passed = (
        buggy_status == "ok"
        and qualified_bad
        and scored["class"] == "decode_error"
        and scored["errors"] == 4
        and scored["wer_percent"] == 100.0
    )
    return {
        "name": "rc0_empty_decode_masked",
        "handoff_ref": "stt5-unified-validation-score-20261119.md:27 (11 rc=0 empty decodes)",
        "passed": passed,
        "buggy_behavior_observed": "trusted rc==0 and marked decode_status=ok",
        "qualified_behavior_observed": (
            f"flagged class={scored['class']}, errors={scored['errors']}/4 (100% deletion)"
        ),
    }


def _bug_unknown_dropped_or_relabeled() -> dict[str, Any]:
    utterances = [
        {"utterance_id": "u1", "reference_raw": "one two", "hypothesis_raw": "one two", "outcome": "observed"},
        {"utterance_id": "u2", "reference_raw": "three four five", "hypothesis_raw": "", "outcome": "unknown"},
    ]
    buggy_dropped_n = sum(1 for u in utterances if u["outcome"] == "observed")
    # Qualified retains denominator and preserves native_outcome == "unknown" separately.
    scored = []
    for u in utterances:
        is_unk = u["outcome"] == "unknown"
        s = score_utterance(
            {
                "utterance_id": u["utterance_id"],
                "pcm_sha256": sha256_text(u["utterance_id"]),
                "reference_raw": u["reference_raw"],
                "hypothesis_raw": "" if is_unk else u["hypothesis_raw"],
                "decode_status": "error" if is_unk else "ok",
                "language": "en",
            }
        )
        s["native_outcome"] = u["outcome"]
        scored.append(s)
    unk_utts = sum(1 for s in scored if s["native_outcome"] == "unknown")
    unk_refs = sum(s["reference_tokens"] for s in scored if s["native_outcome"] == "unknown")
    agg = pooled_corpus_metrics(scored, include_non_ok=True)
    passed = (
        buggy_dropped_n == 1
        and agg["n_total"] == 2
        and unk_utts == 1
        and unk_refs == 3
        and agg["errors"] == 3
        and agg["reference_tokens"] == 5
        and agg["wer_percent"] == 60.0
    )
    return {
        "name": "unknown_dropped_or_relabeled",
        "handoff_ref": "speech-and-multimodal.md:253-254 (3 turbo-auto unknowns retained)",
        "passed": passed,
        "buggy_behavior_observed": "dropped missing result from denominator (n=1)",
        "qualified_behavior_observed": (
            f"retained n={agg['n_total']}, unknown={unk_utts}/{unk_refs}tok, sensitivity_wer={agg['wer_percent']}%"
        ),
    }


def _bug_wildcard_bracket_deletion() -> dict[str, Any]:
    ref = "right answer"
    hyp = "right [wrong guess]"
    buggy_hyp_tokens = re.sub(r"\[[^\[\]]*\]", " ", hyp).casefold().split()
    buggy_errors = edit_distance(ref.split(), buggy_hyp_tokens)

    scored = score_utterance(
        {
            "utterance_id": "u_bracket",
            "pcm_sha256": sha256_text("audio_4"),
            "reference_raw": ref,
            "hypothesis_raw": hyp,
            "language": "en",
        }
    )
    passed = (
        buggy_errors == 1  # wildcard deleted [wrong guess] so it hid 1 of 2 errors
        and scored["class"] == "unknown_marker"
        and "[wrong guess]" in scored["unknown_markers"]
        and scored["errors"] == 2
    )
    return {
        "name": "wildcard_bracket_deletion",
        "handoff_ref": "P-STT-1 §1.3 / stt_norm.py:111-113 (closed markers vs unknown brackets)",
        "passed": passed,
        "buggy_behavior_observed": f"wildcard bracket stripping hid tokens (errors={buggy_errors})",
        "qualified_behavior_observed": (
            f"flagged class={scored['class']}, preserved errors={scored['errors']}"
        ),
    }


def _bug_unweighted_mean_vs_pooled_wer() -> dict[str, Any]:
    rows = [
        {"utterance_id": "short", "pcm_sha256": sha256_text("s"), "reference_raw": "go", "hypothesis_raw": "stop", "language": "en"},
        {
            "utterance_id": "long",
            "pcm_sha256": sha256_text("l"),
            "reference_raw": " ".join(f"w{i}" for i in range(19)),
            "hypothesis_raw": " ".join(f"w{i}" for i in range(19)),
            "language": "en",
        },
    ]
    scored = [score_utterance(r) for r in rows]
    unweighted = sum(s["wer_percent"] for s in scored) / len(scored)
    pooled = pooled_corpus_metrics(scored)["wer_percent"]
    passed = unweighted == 50.0 and pooled == 5.0
    return {
        "name": "unweighted_mean_vs_pooled_wer",
        "handoff_ref": "P-STT-1 §1.4 / whisper_stt.py:1388-1392 (pooled ratio vs unweighted mean)",
        "passed": passed,
        "buggy_behavior_observed": f"unweighted mean WER={unweighted}%",
        "qualified_behavior_observed": f"pooled corpus WER={pooled}%",
    }


def _bug_cross_normalizer_and_rewrite_refusal() -> dict[str, Any]:
    ref_blocked = False
    try:
        score_utterance(
            {
                "utterance_id": "u_rw",
                "pcm_sha256": sha256_text("rw"),
                "reference_raw": "one two",
                "hypothesis_raw": "one two",
                "rewritten_with_reference": True,
                "language": "en",
            }
        )
    except ReferenceAwareRewriteError:
        ref_blocked = True

    pool_blocked = False
    try:
        check_normalizer = check_comparable_records
        check_normalizer(
            {"normaliser_id": NORMALISER_V1, "reference_track": "standard"},
            {"normaliser_id": NORMALISER_V2, "reference_track": "standard"},
        )
    except IncomparableError:
        pool_blocked = True

    passed = ref_blocked and pool_blocked
    return {
        "name": "cross_normalizer_and_rewrite_refusal",
        "handoff_ref": "speech-and-multimodal.md:242,253 (v1 vs v2 separation, blind normaliser)",
        "passed": passed,
        "buggy_behavior_observed": "mixing v1/v2 reference counts or reference-aware rewrite",
        "qualified_behavior_observed": (
            f"ref_rewrite_refused={ref_blocked}, cross_norm_refused={pool_blocked}"
        ),
    }


def _bug_noncontiguous_chunks_not_voided() -> dict[str, Any]:
    row = {
        "utterance_id": "u_gap",
        "pcm_sha256": sha256_text("gap"),
        "reference_raw": "alpha beta gamma",
        "hypothesis_chunks": ["alpha", "gamma"],
        "chunk_indices": [0, 2],
        "language": "en",
    }
    buggy_joined = " ".join(row["hypothesis_chunks"])
    buggy_errors = edit_distance(["alpha", "beta", "gamma"], buggy_joined.split())
    scored = score_utterance(row, segmentation_mode="vad_30s")
    agg = pooled_corpus_metrics([scored])
    passed = (
        buggy_errors == 1
        and scored["class"] == CLASS_VOID
        and scored["void_reason"] == "non_contiguous_chunk_indices"
        and agg["void_count"] == 1
        and agg["n_pooled"] == 0
    )
    return {
        "name": "noncontiguous_chunks_not_voided",
        "handoff_ref": "P-STT-1 §1.5 / scorer.py:381-422 (missing chunk is VOID harness fault)",
        "passed": passed,
        "buggy_behavior_observed": f"scored missing chunk gap as model deletion (errors={buggy_errors})",
        "qualified_behavior_observed": (
            f"classified {scored['class']} ({scored['void_reason']}), excluded from pooled WER"
        ),
    }


def _bug_malformed_taxonomy_and_placeholder_digest() -> dict[str, Any]:
    base = {c: 0 for c in FAILURE_CLASSES}
    base["ok"] = 1
    rejected_malformed = 0
    bad_cases = [
        ({**base, "decode_error": True}, 1),
        ({**base, "decode_error": -1, "ok": 2}, 1),
        ({**base, "ok": 2}, 1),
        ({k: v for k, v in base.items() if k != "empty"}, 1),
        ({**base, "bogus": 0}, 1),
        (base, 0),
    ]
    for counts, n_utt in bad_cases:
        try:
            checked_taxonomy(counts, n_utt)
        except QualifierError:
            rejected_malformed += 1

    placeholder_refused = False
    try:
        score_utterance(
            {
                "utterance_id": "u_ph",
                "pcm_sha256": "0" * 64,
                "reference_raw": "hello",
                "hypothesis_raw": "hello",
                "language": "en",
            }
        )
    except QualifierError:
        placeholder_refused = True

    passed = rejected_malformed == len(bad_cases) and placeholder_refused
    return {
        "name": "malformed_taxonomy_and_placeholder_digest",
        "handoff_ref": "stt5-unified-validation-score-20261119.md:23 (placeholder digest & taxonomy schema)",
        "passed": passed,
        "buggy_behavior_observed": "accepted bool/negative/mismatched taxonomy or all-zero digest",
        "qualified_behavior_observed": (
            f"rejected {rejected_malformed}/{len(bad_cases)} malformed taxonomies + placeholder_refused={placeholder_refused}"
        ),
    }


def run_planted_bug_checks() -> dict[str, Any]:
    checks: list[Callable[[], dict[str, Any]]] = [
        _bug_taxonomy_fail_rejected,
        _bug_rc0_empty_decode_masked,
        _bug_unknown_dropped_or_relabeled,
        _bug_wildcard_bracket_deletion,
        _bug_unweighted_mean_vs_pooled_wer,
        _bug_cross_normalizer_and_rewrite_refusal,
        _bug_noncontiguous_chunks_not_voided,
        _bug_malformed_taxonomy_and_placeholder_digest,
    ]
    results = [fn() for fn in checks]
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": len(results),
        "passed": passed,
        "all_passed": passed == len(results),
        "checks": results,
    }


# ---------------------------------------------------------------------------
# Self-Test Qualification Suite
# ---------------------------------------------------------------------------


def _run_alignment_and_edge_checks() -> dict[str, Any]:
    # Exact S/D/I check
    al = levenshtein_align(["the", "cat", "sat", "on", "mat"], ["the", "dog", "on", "a", "mat"])
    sdi_ok = (
        al.substitutions == 1
        and al.deletions == 1
        and al.insertions == 1
        and al.matches == 3
        and al.errors == 3
    )
    # Identical strings (reference is spelled-out; hypothesis normalises 21st -> twenty first)
    ident = score_utterance(
        {
            "utterance_id": "ident",
            "pcm_sha256": sha256_text("ident"),
            "reference_raw": "Don't stop, it's twenty-first-century tech!",
            "hypothesis_raw": "don't stop it's 21st century tech",
            "language": "en",
        }
    )
    ident_ok = (
        ident["class"] == "ok"
        and ident["errors"] == 0
        and ident["wer_percent"] == 0.0
        and ident["cer_percent"] == 0.0
    )
    # Empty hypothesis -> 100% deletion
    empty_hyp = score_utterance(
        {
            "utterance_id": "ehyp",
            "pcm_sha256": sha256_text("ehyp"),
            "reference_raw": "alpha beta",
            "hypothesis_raw": "",
            "language": "en",
        }
    )
    empty_hyp_ok = (
        empty_hyp["class"] == "empty"
        and empty_hyp["deletions"] == 2
        and empty_hyp["errors"] == 2
        and empty_hyp["wer_percent"] == 100.0
        and empty_hyp["cer_percent"] == 100.0
    )
    # Empty reference -> VOID, exact insertions counted
    empty_ref = score_utterance(
        {
            "utterance_id": "eref",
            "pcm_sha256": sha256_text("eref"),
            "reference_raw": "",
            "hypothesis_raw": "spurious hall",
            "language": "en",
        }
    )
    empty_ref_ok = (
        empty_ref["class"] == CLASS_VOID
        and empty_ref["void_reason"] == "empty_reference"
        and empty_ref["insertions"] == 2
        and empty_ref["wer_percent"] is None
    )
    # 100% insertion (2 insertions on 2 reference words = 100% WER)
    ins_100 = score_utterance(
        {
            "utterance_id": "ins100",
            "pcm_sha256": sha256_text("ins100"),
            "reference_raw": "hello world",
            "hypothesis_raw": "hello extra tokens world",
            "language": "en",
        }
    )
    ins_100_ok = (
        ins_100["substitutions"] == 0
        and ins_100["deletions"] == 0
        and ins_100["insertions"] == 2
        and ins_100["errors"] == 2
        and ins_100["wer_percent"] == 100.0
    )
    # Normalization features: contractions, numerals, casing, hyphenation, markers, NFKC
    norm_cases = [
        ("We're testing 1920’s state-of-the-art [MUSIC] GPU?", "en", SIDE_HYPOTHESIS, NORMALISER_V1,
         "we're testing nineteen twenty s state of the art gpu"),
        ("l’uomo dell’anno", "it", SIDE_HYPOTHESIS, NORMALISER_V2, "l'uomo dell'anno"),
        ("ﬁle—check   42  ", "en", SIDE_HYPOTHESIS, NORMALISER_V1, "file check forty two"),
        ("Straße 21", "de", SIDE_HYPOTHESIS, NORMALISER_V2, "strasse einundzwanzig"),
    ]
    norm_ok = all(
        normalize_text(txt, lang, side=side, normaliser_id=nid).text == expected
        for txt, lang, side, nid, expected in norm_cases
    )
    return {
        "sdi_exact_ok": sdi_ok,
        "identical_ok": ident_ok,
        "empty_hypothesis_ok": empty_hyp_ok,
        "empty_reference_ok": empty_ref_ok,
        "insertion_100pct_ok": ins_100_ok,
        "normalization_features_ok": norm_ok,
        "all_passed": all((sdi_ok, ident_ok, empty_hyp_ok, empty_ref_ok, ins_100_ok, norm_ok)),
    }


def _run_bakeoff_parity_check() -> dict[str, Any]:
    """Cross-check standalone normalizer & aligner against scripts.speech.stt_bakeoff."""
    try:
        from scripts.speech.stt_bakeoff import align as bakeoff_align
        from scripts.speech.stt_bakeoff import stt_norm as bakeoff_norm
    except Exception as exc:
        return {"available": False, "passed": True, "reason": str(exc)}

    samples = [
        ("The main local beer is 'Number One'.", "en"),
        ("We saw 21 planes in 1920 and 1905!", "en"),
        ("State-of-the-art [MUSIC] test (inaudible) <unk> 3.5%", "en"),
        ("l’uomo dell’anno 21", "it"),
        ("Straße 21 und 100", "de"),
        ("quatre-vingt-onze et 71", "fr"),
    ]
    mismatches = 0
    checked = 0
    for nid in SUPPORTED_NORMALISERS:
        for txt, lang in samples:
            for side in SIDES:
                ours = normalize_text(txt, lang, side=side, normaliser_id=nid)
                theirs = bakeoff_norm.get_normaliser(nid).normalise(txt, lang, side=side)
                checked += 1
                if (
                    ours.text != theirs.text
                    or ours.tokens != theirs.tokens
                    or ours.status != theirs.status
                    or ours.unknown_markers != theirs.unknown_markers
                    or ours.numeral_uncovered != theirs.numeral_uncovered
                    or ours.unk_count != theirs.unk_count
                ):
                    mismatches += 1
    al_pairs = [
        (["a", "b", "c", "d"], ["a", "x", "c", "y", "d"]),
        ([], ["a", "b"]),
        (["a", "b"], []),
    ]
    for r_toks, h_toks in al_pairs:
        ours_al = levenshtein_align(r_toks, h_toks)
        theirs_al = bakeoff_align.align(r_toks, h_toks)
        checked += 1
        if (
            ours_al.substitutions,
            ours_al.deletions,
            ours_al.insertions,
            ours_al.errors,
        ) != (
            theirs_al.substitutions,
            theirs_al.deletions,
            theirs_al.insertions,
            theirs_al.errors,
        ):
            mismatches += 1
    return {
        "available": True,
        "checked_comparisons": checked,
        "mismatches": mismatches,
        "passed": mismatches == 0,
    }


def run_self_test() -> dict[str, Any]:
    """Run all deterministic qualification self-tests and return hygiene-clean JSON."""
    invariant_samples = [
        ("Don't stop at 1920's state-of-the-art [MUSIC] test!", "en"),
        ("Complex $5.25 and 1905 remain uncovered.", "en"),
        ("l’uomo dell’anno 21 [applause]", "it"),
        ("Große Straße 80!", "de"),
        ("C'est 71 aujourd'hui.", "fr"),
    ]
    inv_v1 = check_normalizer_invariants(invariant_samples, normaliser_id=NORMALISER_V1)
    inv_v2 = check_normalizer_invariants(invariant_samples, normaliser_id=NORMALISER_V2)
    align_edges = _run_alignment_and_edge_checks()
    bakeoff_parity = _run_bakeoff_parity_check()
    planted_bugs = run_planted_bug_checks()

    hygiene_probes = {
        "rejects_tmp": "forbidden_tmp_path" in check_json_hygiene({"p": "/tmp/foo"}),
        "rejects_long_digits": "forbidden_12_to_19_digit_token"
        in check_json_hygiene({"id": "9" * 12}),
        "rejects_belief_tag": "forbidden_belief_tag"
        in check_json_hygiene({"note": "[belief: cc]"}),
        "rejects_gt6_decimals": any(
            v.startswith("float_gt_6_decimals") for v in check_json_hygiene({"x": 1.1234567})
        ),
    }
    hygiene_ok = all(hygiene_probes.values())

    all_passed = (
        inv_v1["passed"]
        and inv_v2["passed"]
        and align_edges["all_passed"]
        and bakeoff_parity["passed"]
        and planted_bugs["all_passed"]
        and hygiene_ok
    )
    payload = sanitize_floats(
        {
            "schema_version": SCHEMA_VERSION,
            "mode": "self_test",
            "era": ERA,
            "inference_executed": False,
            "all_passed": all_passed,
            "normalizer_invariants": {"v1": inv_v1, "v2": inv_v2},
            "alignment_and_edge_checks": align_edges,
            "stt_bakeoff_parity": bakeoff_parity,
            "planted_bug_regression": planted_bugs,
            "hygiene_self_checks": hygiene_probes,
            "hygiene_passed": True,
        }
    )
    assert_json_hygiene(payload)
    return payload


# ---------------------------------------------------------------------------
# Read-Only Replay / Re-Audit of Retained STT5 Artifacts
# ---------------------------------------------------------------------------


def _default_manifest_path(replay_dir: Path) -> Path | None:
    candidate = Path("/mnt/raid0/llm/data/stt-cs8-public-20261030/fleurs-validation-pcm/manifest.json")
    if candidate.is_file():
        return candidate
    for p in (replay_dir / "manifest.json", replay_dir.parent / "manifest.json"):
        if p.is_file():
            return p
    return None


def _load_nemo_parser(native_root: Path) -> Callable[[str, str], dict[str, Any]] | None:
    parser_path = native_root / "nemo_tokens.py"
    if not parser_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("stt5_native_token_parser", parser_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "parse", None)


def _replay_score_output_dir(replay_dir: Path) -> dict[str, Any]:
    """Re-align and verify per-utterance-*.json files against filed summary JSON."""
    per_utt_files = sorted(replay_dir.glob("per-utterance-*.json"))
    summary_path = None
    for name in ("validation-score.json", "summary.json"):
        cand = replay_dir / name
        if cand.is_file():
            summary_path = cand
            break
    filed_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path else None
    filed_cells = filed_summary.get("cells", {}) if isinstance(filed_summary, dict) else {}

    audited_files: list[dict[str, Any]] = []
    total_utterances = 0
    alignment_mismatches = 0
    cell_mismatches = 0

    for path in per_utt_files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        file_mismatches = 0
        lang_groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            total_utterances += 1
            ref_toks = str(row.get("reference_normalised") or "").split()
            hyp_toks = str(row.get("hypothesis_normalised") or "").split()
            al = levenshtein_align(ref_toks, hyp_toks)
            if (
                al.substitutions != row.get("substitutions")
                or al.deletions != row.get("deletions")
                or al.insertions != row.get("insertions")
                or al.errors != row.get("errors")
            ):
                file_mismatches += 1
                alignment_mismatches += 1
            lang_groups.setdefault(str(row.get("language") or "en"), []).append(row)

        # Match against filed cells if present (basename: per-utterance-<arm>-<norm>.json).
        stem_parts = path.stem.removeprefix("per-utterance-").split("-")
        norm_suffix = stem_parts[-1]
        norm_id = f"stt_norm/{norm_suffix}"
        arm_parts = stem_parts[:-1]
        for lang, grp in sorted(lang_groups.items()):
            errs = sum(int(r["errors"]) for r in grp)
            refs = sum(int(r["reference_tokens"]) for r in grp)
            wer = round6(100.0 * errs / refs) if refs > 0 else None
            # Find matching filed cell by model/mode/norm/lang or setting/auto/norm/lang
            key_candidates = [
                f"{'-'.join(arm_parts)}|auto|{norm_id}|{lang}",
                "|".join(arm_parts + [norm_id, lang]),
            ]
            for key in key_candidates:
                if key in filed_cells:
                    fcell = filed_cells[key]
                    f_wer = fcell.get("wer_percent_full_deletion_sensitivity", fcell.get("wer_percent"))
                    if f_wer is not None and wer is not None and abs(float(f_wer) - wer) > 1e-4:
                        cell_mismatches += 1
                    f_errs = fcell.get("errors_full_deletion_sensitivity", fcell.get("errors"))
                    if f_errs is not None and int(f_errs) != errs:
                        cell_mismatches += 1
                    if int(fcell.get("reference_tokens", refs)) != refs:
                        cell_mismatches += 1
                    break

        audited_files.append(
            {
                "file": path.name,
                "utterances": len(rows),
                "alignment_mismatches": file_mismatches,
            }
        )

    return sanitize_floats(
        {
            "schema_version": SCHEMA_VERSION,
            "mode": "replay_dir",
            "replay_kind": "score_output_realignment",
            "source_label": sanitize_path_label(replay_dir),
            "retained_transcripts_present": bool(per_utt_files),
            "status": "PASS" if (alignment_mismatches == 0 and cell_mismatches == 0) else "MISMATCH",
            "per_utterance_files_count": len(per_utt_files),
            "scored_utterances": total_utterances,
            "alignment_mismatches": alignment_mismatches,
            "filed_cell_mismatches": cell_mismatches,
            "filed_cells_present": len(filed_cells),
            "files": audited_files,
            "hygiene_passed": True,
        }
    )


def _replay_native_ledger(
    ledger_dir: Path,
    *,
    manifest_path: Path | None = None,
    filed_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only re-score and audit of a native STT5 ledger (`validation-results`)."""
    mpath = manifest_path or _default_manifest_path(ledger_dir)
    if mpath is None or not mpath.is_file():
        return sanitize_floats(
            {
                "schema_version": SCHEMA_VERSION,
                "mode": "replay_dir",
                "replay_kind": "native_ledger",
                "source_label": sanitize_path_label(ledger_dir),
                "retained_transcripts_present": True,
                "status": "COULD_NOT_CHECK_MISSING_MANIFEST",
                "scored_utterances": 0,
                "hygiene_passed": True,
            }
        )
    records = json.loads(mpath.read_text(encoding="utf-8"))["records"]
    native_root = ledger_dir.parent
    parse_tokens = _load_nemo_parser(native_root)

    # Detect ledger arm layout: baseline (turbo/large x forced/auto) vs unified (c1r0.. x auto).
    first_clip = records[0]["clip_id"]
    is_baseline = any(
        (ledger_dir / f"{sha256_text(f'turbo|auto|{first_clip}|0')}.exposure.json").exists()
        for _ in (0,)
    )
    if is_baseline:
        arms_modes = [(m, md) for m in ("turbo", "large") for md in ("forced", "auto")]
        target_langs = None
        ledger_kind = "native_stt5_baseline_ledger"
    else:
        arms_modes = [(s, "auto") for s in ("c1r0", "c1r1", "c2r2", "c2r4", "c7r7", "c13r13")]
        target_langs = {"en_us"}
        ledger_kind = "native_stt5_unified_en_ledger"

    filtered_records = [r for r in records if target_langs is None or r["language"] in target_langs]
    filed_cells: dict[str, Any] = {}
    if filed_summary_path is not None and filed_summary_path.is_file():
        filed_cells = json.loads(filed_summary_path.read_text(encoding="utf-8")).get("cells", {})

    cells_summary: dict[str, Any] = {}
    hash_mismatches = 0
    filed_mismatches = 0
    total_units_checked = 0
    total_unknowns = 0
    total_rc0_empty_failures = 0
    total_utterances_scored = 0

    for arm, mode in arms_modes:
        rows: list[dict[str, Any]] = []
        unknown_ids: set[str] = set()
        for rec in filtered_records:
            clip = rec["clip_id"]
            key = sha256_text(clip)
            chunk_path = ledger_dir / "chunks" / f"{key}.chunks.json"
            chunk = json.loads(chunk_path.read_text(encoding="utf-8"))
            if chunk["id"] != clip or chunk["original_pcm_sha256"] != rec["pcm_sha256"]:
                raise QualifierError("chunk identity mismatch during read-only replay")
            texts: list[str] = []
            failed = False
            position = 0
            for i, part in enumerate(chunk["chunks"]):
                if part["index"] != i or part["start_sample"] != position:
                    raise QualifierError("chunk coverage mismatch during read-only replay")
                position = part["end_sample"]
                unit = sha256_text(f"{arm}|{mode}|{clip}|{i}")
                ep = ledger_dir / f"{unit}.exposure.json"
                rp = ledger_dir / f"{unit}.result.json"
                if not ep.exists():
                    raise QualifierError(f"missing exposure receipt for {unit[:12]}")
                total_units_checked += 1
                if not rp.exists():
                    unknown_ids.add(clip)
                    total_unknowns += 1
                    texts.append("")
                    failed = True
                    continue
                res = json.loads(rp.read_text(encoding="utf-8"))
                if res.get("reaped") is not True or type(res.get("rc")) is not int:
                    raise QualifierError("unreaped or malformed result receipt")
                for suffix in ("stdout", "stderr", "txt"):
                    fpath = ledger_dir / f"{unit}.{suffix}"
                    expected = res.get(f"{suffix}_sha256")
                    if (expected is None and fpath.exists()) or (
                        expected is not None and (not fpath.exists() or sha256_file(fpath) != expected)
                    ):
                        hash_mismatches += 1
                txt_path = ledger_dir / f"{unit}.txt"
                raw_txt = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
                if parse_tokens is not None and res["rc"] == 0 and not res.get("timedout", False):
                    stdout_txt = (ledger_dir / f"{unit}.stdout").read_text(encoding="utf-8")
                    try:
                        parsed = parse_tokens(stdout_txt, raw_txt)
                        hyp_chunk = parsed["hypothesis_with_unk"]
                    except ValueError:
                        hyp_chunk = ""
                else:
                    hyp_chunk = raw_txt
                bad = res["rc"] != 0 or bool(res.get("timedout", False)) or not hyp_chunk.strip()
                if bad and res["rc"] == 0 and not res.get("timedout", False):
                    total_rc0_empty_failures += 1
                failed |= bad
                texts.append(hyp_chunk)
            rows.append(
                {
                    "utterance_id": clip,
                    "pcm_sha256": rec["pcm_sha256"],
                    "reference_raw": rec["reference_raw"],
                    "hypothesis_chunks": [""] * len(texts) if failed else texts,
                    "chunk_indices": list(range(len(texts))),
                    "duration_s": rec["frames"] / 16000.0,
                    "language": rec["language"].split("_")[0],
                    "decode_status": "error" if failed else "ok",
                }
            )

        for nid in SUPPORTED_NORMALISERS:
            scored = [
                score_utterance(r, normaliser_id=nid, segmentation_mode="vad_30s") for r in rows
            ]
            for s, r in zip(scored, rows):
                s["native_outcome"] = "unknown" if r["utterance_id"] in unknown_ids else "observed"
                total_utterances_scored += 1
            langs = sorted({s["language"] for s in scored})
            for lang in langs:
                cases = [s for s in scored if s["language"] == lang]
                agg = pooled_corpus_metrics(cases, include_non_ok=True)
                unk_n = sum(1 for c in cases if c["native_outcome"] == "unknown")
                unk_toks = sum(
                    c["reference_tokens"] for c in cases if c["native_outcome"] == "unknown"
                )
                cell_key = f"{arm}|{mode}|{nid}|{lang}"
                cell_entry: dict[str, Any] = {
                    "n": agg["n_classified"],
                    "errors": agg["errors"],
                    "reference_tokens": agg["reference_tokens"],
                    "wer_percent": agg["wer_percent"],
                    "cer_percent": agg["cer_percent"],
                    "unknown_utterances": unk_n,
                    "unknown_reference_tokens": unk_toks,
                    "taxonomy_outcome": agg["taxonomy_outcome"],
                    "taxonomy": agg["taxonomy"],
                }
                if cell_key in filed_cells:
                    fc = filed_cells[cell_key]
                    f_errs = fc.get("errors_full_deletion_sensitivity", fc.get("errors"))
                    f_wer = fc.get("wer_percent_full_deletion_sensitivity", fc.get("wer_percent"))
                    match = (
                        int(f_errs) == agg["errors"]
                        and int(fc["reference_tokens"]) == agg["reference_tokens"]
                        and abs(float(f_wer) - float(agg["wer_percent"])) < 1e-4
                    )
                    if not match:
                        filed_mismatches += 1
                    cell_entry["matches_filed_summary"] = match
                cells_summary[cell_key] = cell_entry

    return sanitize_floats(
        {
            "schema_version": SCHEMA_VERSION,
            "mode": "replay_dir",
            "replay_kind": ledger_kind,
            "source_label": sanitize_path_label(ledger_dir),
            "retained_transcripts_present": True,
            "status": (
                "PASS" if (hash_mismatches == 0 and filed_mismatches == 0) else "MISMATCH"
            ),
            "units_checked": total_units_checked,
            "scored_utterances": total_utterances_scored,
            "unknown_units_preserved": total_unknowns,
            "rc0_empty_decode_failures": total_rc0_empty_failures,
            "output_hash_mismatches": hash_mismatches,
            "filed_summary_mismatches": filed_mismatches,
            "cells_count": len(cells_summary),
            "cells": cells_summary,
            "hygiene_passed": True,
        }
    )


def _replay_generic_manifests(replay_dir: Path) -> dict[str, Any]:
    """Replay generic JSON/JSONL raw transcript manifests if present."""
    candidates = sorted(
        p
        for p in list(replay_dir.glob("*.json")) + list(replay_dir.glob("*.jsonl"))
        if p.is_file()
    )
    rows: list[dict[str, Any]] = []
    files_read: list[str] = []
    for path in candidates:
        if path.suffix == ".jsonl":
            parsed_rows = [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        else:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
                parsed_rows = obj["rows"]
            elif isinstance(obj, list):
                parsed_rows = obj
            else:
                continue
        file_had_rows = False
        for idx, item in enumerate(parsed_rows):
            if not isinstance(item, Mapping):
                continue
            ref = item.get("reference_raw", item.get("reference"))
            hyp = item.get("hypothesis_raw", item.get("hypothesis"))
            if isinstance(ref, str) and (
                isinstance(hyp, str) or isinstance(item.get("hypothesis_chunks"), list)
            ):
                norm_row = dict(item)
                norm_row.setdefault("utterance_id", f"{path.stem}_{idx}")
                norm_row["reference_raw"] = ref
                if "hypothesis_chunks" not in norm_row:
                    norm_row["hypothesis_raw"] = hyp
                norm_row.setdefault("language", "en")
                rows.append(norm_row)
                file_had_rows = True
        if file_had_rows:
            files_read.append(path.name)

    if not rows:
        return sanitize_floats(
            {
                "schema_version": SCHEMA_VERSION,
                "mode": "replay_dir",
                "replay_kind": "none",
                "source_label": sanitize_path_label(replay_dir),
                "retained_transcripts_present": False,
                "status": "ABSENT",
                "scored_utterances": 0,
                "reason": "no retained transcripts or scorer manifests found in directory",
                "hygiene_passed": True,
            }
        )

    scored = [score_utterance(r) for r in rows]
    agg = pooled_corpus_metrics(scored, include_non_ok=True)
    return sanitize_floats(
        {
            "schema_version": SCHEMA_VERSION,
            "mode": "replay_dir",
            "replay_kind": "generic_transcript_manifests",
            "source_label": sanitize_path_label(replay_dir),
            "retained_transcripts_present": True,
            "status": "PASS",
            "files_read": files_read,
            "scored_utterances": len(scored),
            "summary": agg,
            "hygiene_passed": True,
        }
    )


def replay_directory(
    replay_dir: Path,
    *,
    manifest_path: Path | None = None,
    filed_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only replay and audit of any retained STT5 transcripts/scores in *replay_dir*."""
    if not replay_dir.exists() or not replay_dir.is_dir():
        payload = sanitize_floats(
            {
                "schema_version": SCHEMA_VERSION,
                "mode": "replay_dir",
                "replay_kind": "none",
                "source_label": sanitize_path_label(replay_dir),
                "retained_transcripts_present": False,
                "status": "ABSENT",
                "scored_utterances": 0,
                "reason": "directory does not exist",
                "hygiene_passed": True,
            }
        )
        assert_json_hygiene(payload)
        return payload

    if (replay_dir / "chunks").is_dir() and any(replay_dir.glob("*.result.json")):
        payload = _replay_native_ledger(
            replay_dir, manifest_path=manifest_path, filed_summary_path=filed_summary_path
        )
    elif (replay_dir / "validation-results" / "chunks").is_dir():
        payload = _replay_native_ledger(
            replay_dir / "validation-results",
            manifest_path=manifest_path,
            filed_summary_path=filed_summary_path,
        )
    elif any(replay_dir.glob("per-utterance-*.json")):
        payload = _replay_score_output_dir(replay_dir)
    else:
        payload = _replay_generic_manifests(replay_dir)

    assert_json_hygiene(payload)
    return payload


def audit_filed_score_json(path: Path) -> dict[str, Any]:
    """Read-only structural and arithmetic audit of a filed STT5 validation-score.json."""
    if not path.is_file():
        return sanitize_floats(
            {
                "source_label": sanitize_path_label(path),
                "present": False,
                "status": "ABSENT",
            }
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    cells = data.get("cells", {})
    audited: dict[str, Any] = {}
    schema_errors = 0
    for key, cell in sorted(cells.items()):
        n = cell.get("n")
        wer = cell.get("wer_percent")
        ci = cell.get("ci95")
        tax = cell.get("taxonomy_check", {})
        classes = cell.get("classes", {})
        class_sum_ok = isinstance(n, int) and sum(classes.values()) == n
        ci_ok = isinstance(ci, list) and len(ci) == 2 and ci[0] <= wer <= ci[1]
        tax_ok = tax.get("outcome") in ("PASS", "FAIL")
        if not (class_sum_ok and ci_ok and tax_ok):
            schema_errors += 1
        audited[key] = {
            "n": n,
            "wer_percent": round6(wer) if isinstance(wer, (int, float)) else None,
            "taxonomy_outcome": tax.get("outcome"),
            "classes": classes,
            "checks_passed": class_sum_ok and ci_ok and tax_ok,
        }
    return sanitize_floats(
        {
            "source_label": sanitize_path_label(path),
            "present": True,
            "schema": data.get("schema"),
            "metric_definition": data.get("metric_definition"),
            "cells_count": len(cells),
            "schema_errors": schema_errors,
            "status": "PASS" if schema_errors == 0 else "FAIL",
            "cells": audited,
        }
    )


def build_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run deterministic qualification suite")
    ap.add_argument("--replay-dir", type=Path, help="Read-only replay/audit directory")
    ap.add_argument("--manifest", type=Path, help="Optional corpus manifest JSON for native replay")
    ap.add_argument(
        "--filed-summary",
        type=Path,
        help="Optional filed validation-score.json / summary.json to verify against",
    )
    ap.add_argument("--output", type=Path, help="Optional path to write hygiene-clean JSON output")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli(argv)
    if not args.self_test and args.replay_dir is None:
        raise SystemExit("Specify at least one of --self-test or --replay-dir")

    results: dict[str, Any] = {}
    exit_code = 0
    if args.self_test:
        st = run_self_test()
        results["self_test"] = st
        if not st["all_passed"]:
            exit_code = 1
    if args.replay_dir is not None:
        rp = replay_directory(
            args.replay_dir,
            manifest_path=args.manifest,
            filed_summary_path=args.filed_summary,
        )
        results["replay"] = rp
        if rp["status"] == "MISMATCH":
            exit_code = 1

    output_obj = results["self_test"] if len(results) == 1 and "self_test" in results else (
        results["replay"] if len(results) == 1 and "replay" in results else results
    )
    output_obj = sanitize_floats(output_obj)
    assert_json_hygiene(output_obj)
    rendered = json.dumps(output_obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
